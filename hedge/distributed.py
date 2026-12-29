"""Account for uneven, cross-rank groups with Gloo and ordinary DDP averaging.

All ranks must call distributed_loss in the same order. Only the selection
fingerprint, counts and reward totals communicate here. The model, generation,
sample identity and the DDP gradient reduction are the caller's responsibility.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict

import numpy as np
import torch
import torch.distributed as dist

from .estimator import Rule, Selection, coefficients, required
from .wire import check


def _prepare(logp, tickets, batch_id, version, prompts, selection, rule):
    check(isinstance(batch_id, str) and batch_id.strip(), "Expected a shared batch identifier")
    check(type(version) is int and version >= 0, "Invalid model version")
    ids = tuple(prompts)
    check(
        ids and all(type(i) is int and i >= 0 for i in ids) and len(set(ids)) == len(ids),
        "Expected unique nonnegative prompt IDs",
    )
    check(
        tickets.ndim == 2 and tickets.shape[1] == 4 and tickets.dtype.kind in "iu",
        "Expected an integer array with four columns",
    )
    check(
        logp.shape == (len(tickets),)
        and logp.is_floating_point()
        and logp.requires_grad
        and bool(torch.isfinite(logp).all()),
        "Expected a vector of finite differentiable sequence log probabilities",
    )
    check(
        selection.early.shape == selection.planned.shape == (len(ids), rule.n)
        and selection.audit.shape == (len(ids),)
        and all(x.dtype == bool for x in (selection.early, selection.planned, selection.audit))
        and np.all(selection.early.sum(1) == rule.k)
        and np.all(selection.planned.sum(1) == rule.k),
        "Invalid selection",
    )
    v, groups, slot, reward = tickets.T
    check((v == version).all(), "Stale completion")
    check(((slot >= 0) & (slot < rule.n)).all(), "Unknown logical slot")
    check(np.isin(reward, (0, 1)).all(), "Invalid reward")
    index = {i: row for row, i in enumerate(ids)}
    mapped = np.array([index.get(int(i), -1) for i in groups], dtype=np.int64)
    check((mapped >= 0).all(), "Unknown prompt ID")
    slot = slot.astype(np.int64, copy=False)
    config = json.dumps(
        [batch_id, version, ids, asdict(rule)],
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    fingerprint = hashlib.sha256(config.encode())
    for mask in (selection.early, selection.planned, selection.audit):
        fingerprint.update(np.packbits(mask).tobytes())
    tally = np.zeros((2, len(ids), rule.n), dtype=np.int64)
    # Advanced-index assignment alone loses duplicate local tickets.
    np.add.at(tally[0], (mapped, slot), 1)
    np.add.at(tally[1], (mapped, slot), reward.astype(np.int64, copy=False))
    return fingerprint.digest(), torch.from_numpy(tally), (mapped, slot)


def distributed_loss(
    logp: torch.Tensor,
    tickets: np.ndarray,
    *,
    batch_id: str,
    version: int,
    prompts: tuple[int, ...],
    selection: Selection,
    rule: Rule,
    group=None,
) -> torch.Tensor:
    """Return the learner's *local* loss for one global collection step.

    tickets is a rank-local [N,4] integer array. Columns are policy version,
    prompt ID, logical slot and binary reward, in exactly the order of logp.
    logp is a differentiable sum over the generated actions of each response.
    prompts lists the global prompt IDs in the same order as the rows of
    selection. batch_id should uniquely identify the run and collection step.
    All ranks use the same arguments except logp and tickets. Only accepted
    logical tickets may be present. Never divide this result by local N.

    Requires Gloo for metadata and standard, unmodified DDP averaging over
    the same ranks. The caller must issue a forward and backward on every
    rank, including those with an empty, graph-connected vector of logp.
    """
    if not dist.is_initialized() or dist.get_backend(group) != "gloo":
        raise RuntimeError("Initialize a Gloo process group on every rank")
    size = dist.get_world_size(group)
    if size < 1:
        raise RuntimeError("Rank is outside the process group")

    # Validate local data before any variable-shape collective. Report failure
    # collectively so a bad input on one participant does not strand its peers.
    failure = None
    envelope = torch.zeros(33, dtype=torch.uint8)
    try:
        fingerprint, tally, index = _prepare(
            logp, tickets, batch_id, version, prompts, selection, rule
        )
        envelope[1:] = torch.tensor(list(fingerprint), dtype=torch.uint8)
    except Exception as exc:
        failure = exc
        envelope[0] = 1
    received = [torch.empty_like(envelope) for _ in range(size)]
    dist.all_gather(received, envelope, group=group)
    rejected = [i for i, item in enumerate(received) if item[0]]
    if rejected:
        detail = "" if failure is None else f" ({failure})"
        raise ValueError(f"Invalid shard on ranks {rejected}{detail}") from failure
    check(
        all(torch.equal(item, envelope) for item in received),
        "Ranks disagree on policy, batch, rule or selected slots",
    )

    dist.all_reduce(tally, op=dist.ReduceOp.SUM, group=group)
    counts, rewards = tally.numpy()
    needed = required(selection, rule)
    check(np.array_equal(counts, needed), "Duplicate, missing or unrequested ticket")
    weights = coefficients(np.where(needed, rewards, -1), selection, rule)
    dtype = torch.float64 if logp.dtype == torch.float64 else torch.float32
    local = torch.as_tensor(weights[index], dtype=dtype, device=logp.device)
    return -(logp.to(dtype) * local).sum() * (size / len(weights))
