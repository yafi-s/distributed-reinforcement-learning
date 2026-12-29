"""Check sparse, uneven DDP gradients against the 24 recorded worker runs.

This is replay at each exact recorded policy, not a new training trajectory.
The receipt reader only needs NumPy. Use --measure to launch two CPU ranks.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from datetime import timedelta
from pathlib import Path

import numpy as np

from .estimator import Rule, Selection
from .trace import file_index, verify
from .wire import check, dump, equivalent, pack, read, sha, unpack


def partition(step):
    """Use the worker that actually returned the accepted response, including retries."""
    ranks = []
    for row in step["groups"]:
        owner = {}
        for event in row["events"]:
            if event.get("status") == "accepted":
                v, group, slot, _, worker = event["id"]
                check(
                    (v, group) == (row["version"], row["group"]) and slot not in owner,
                    "Inconsistent acceptance event",
                )
                owner[slot] = worker % 2
        check(sorted(owner) == row["accepted"], "Inconsistent logical order")
        ranks.extend(owner[i] for i in row["accepted"])
    return np.asarray(ranks)


def _inputs(step, rule):
    groups = step["groups"]

    def mask(key):
        return np.array([[i in r[key] for i in range(rule.n)] for r in groups])

    sel = Selection(mask("early"), mask("planned"), np.array([r["audit"] for r in groups]))
    prompts = tuple(r["group"] for r in groups)
    tokens, decisions, identity, weights = [], [], [], []
    for row in groups:
        for j, slot in enumerate(row["accepted"]):
            tokens.append(row["prompt"])
            decisions.append(row["actions"][j])
            identity.append([row["version"], row["group"], slot, row["rewards"][j]])
            weights.append(row["weights"][j])
    return (
        sel,
        prompts,
        np.array(tokens),
        np.array(decisions),
        np.array(identity),
        np.array(weights),
    )


def _rank(rank, init, root, evidence, destination, limit):
    import copy
    import hashlib
    import io

    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel

    from .decode import replay
    from .distributed import distributed_loss
    from .journal import snapshot
    from .model import configure
    from .records import load_policy, system
    from .train import optimizer

    def vec(xs):
        return torch.nn.utils.parameters_to_vector(xs).detach()

    @torch.no_grad()
    def load_vector(model, source):
        # Preserve Parameter identity, view layout and DDP reduction hooks.
        sizes = [p.numel() for p in model.parameters()]
        for p, flat in zip(model.parameters(), source.split(sizes), strict=True):
            p.copy_(flat.view_as(p))

    def forward(model, p, a):
        x = replay(model.module.task if hasattr(model, "module") else model.task, p, a)
        return model(torch.from_numpy(p), torch.from_numpy(a), torch.from_numpy(x.legal))

    def norm(x):
        return float(torch.linalg.vector_norm(x.double()))

    configure(852)
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        "gloo", init_method=init, rank=rank, world_size=2, timeout=timedelta(seconds=180)
    )
    try:
        study = read(root / "study.json")
        records = {}
        for i, (name, bundle) in enumerate(file_index(evidence / "live")):
            if limit and i >= limit:
                break
            verify(bundle)
            cfg = json.loads(bundle["settings"])
            rule = Rule(**cfg["rule"])
            task, seed = cfg["task"], cfg["seed"] - 40000
            warm = study["tasks"][task]["warm"]
            path = root / task / str(seed) / "warm" / f"step-{warm}.npz"
            check(sha(path) == cfg["initial"], "Wrong initial policy")
            model = load_policy(path)
            ddp = DistributedDataParallel(copy.deepcopy(model), broadcast_buffers=False)
            opt = optimizer(model, cfg["lr"]) if rank == 0 else None
            rows = []
            for version, line in enumerate(bundle["steps"]):
                step = json.loads(line)
                owner = partition(step)
                sel, ids, p, a, tickets, weights = _inputs(step, rule)
                state = vec(model.parameters())
                dist.broadcast(state, src=0)
                load_vector(ddp, state)
                ddp.zero_grad(set_to_none=True)
                mine = owner == rank
                if mine.any():
                    logp = forward(ddp, p[mine], a[mine])
                else:
                    logp = forward(ddp, p[:1], a[:1])[:0]
                loss = distributed_loss(
                    logp,
                    tickets[mine],
                    batch_id=f"{name}/{version}",
                    version=version,
                    prompts=ids,
                    selection=sel,
                    rule=rule,
                )
                loss.backward()
                if rank == 1:
                    continue
                actual = vec(p.grad for p in ddp.parameters())
                counts = np.bincount(owner, minlength=2)
                opt.zero_grad(set_to_none=True)
                lp = forward(model, p, a)
                w = torch.from_numpy(weights).to(lp.dtype)
                reference_loss = -(lp * w).sum() / cfg["batch"]
                if counts.min():
                    scale = len(owner) / (2 * counts[owner])
                    wrong_loss = (
                        -(lp * w * torch.from_numpy(scale).to(lp.dtype)).sum() / cfg["batch"]
                    )
                    wrong = vec(
                        torch.autograd.grad(
                            wrong_loss, tuple(model.parameters()), retain_graph=True
                        )
                    )
                else:
                    wrong = None
                reference_loss.backward()
                reference = vec(p.grad for p in model.parameters())
                original = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float("inf"), error_if_nonfinite=True
                )
                check(original.item() == step["grad_norm"], "Serial reference gradient changed")
                opt.step()
                with io.BytesIO() as buf:
                    snapshot(buf, model, opt)
                    state_sha = hashlib.sha256(buf.getbuffer()).hexdigest()
                check(state_sha == step["state_sha256"], "Serial replay diverged")
                row = dict(
                    step=version + 1,
                    state=state_sha,
                    counts=counts.tolist(),
                    norm=norm(reference),
                    difference=norm(actual.double() - reference.double()),
                    control=None if wrong is None else norm(wrong.double() - reference.double()),
                )
                check(row["difference"] <= 1e-5 * (1 + row["norm"]), "Distributed gradient drift")
                rows.append(row)
            if rank == 0:
                records[name] = dict(source=sha(evidence / "live" / name), rows=rows)
                print(name, f"max L2 error {max(x['difference'] for x in rows):.3g}", flush=True)
        if rank == 0:
            pack(destination / "gradients.json.gz", dict(runs=records, system=system(), ranks=2))
    finally:
        dist.destroy_process_group()


def measure(root, evidence, dest, limit=None):
    import torch.multiprocessing as mp

    dest.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        init = (Path(tmp) / "init").as_uri()
        mp.spawn(_rank, args=(init, root, evidence, dest, limit), nprocs=2)


def summarize(evidence, dest=None, *, limit=None):
    """Check measurement identities and aggregate the captured error norms."""
    dest = dest or (evidence / "distributed")
    info = unpack(dest / "gradients.json.gz")
    check(info["ranks"] == 2 and info["system"]["threads"] == 1, "Changed DDP execution")
    records = info["runs"]
    rows = []
    expected = []
    for i, (name, bundle) in enumerate(file_index(evidence / "live")):
        if limit and i >= limit:
            break
        expected.append(name)
        run = records[name]
        check(run["source"] == sha(evidence / "live" / name), "Changed trace")
        for number, (line, row) in enumerate(zip(bundle["steps"], run["rows"], strict=True), 1):
            step = json.loads(line)
            counts = np.bincount(partition(step), minlength=2)
            check(
                row["counts"] == counts.tolist()
                and row["step"] == number
                and row["state"] == step["state_sha256"]
                and np.isclose(row["norm"], step["grad_norm"], rtol=1e-5, atol=1e-10),
                "DDP receipt differs",
            )
            check(
                0 <= row["difference"] <= 1e-5 * (1 + row["norm"]),
                "Distributed gradient differs",
            )
            if counts.min():
                check(np.isfinite(row["control"]) and row["control"] >= 0, "Control missing")
                if counts[0] == counts[1]:
                    check(row["control"] <= 1e-7 * (1 + row["norm"]), "Balanced control changed")
            else:
                check(row["control"] is None, "Undefined rank normalization")
            rows.append(row)
    check(set(records) == set(expected), "Unexpected DDP records")

    def stats(key, values):
        y = [r for r in values if r[key] is not None]
        x = np.array([r["norm"] for r in y], dtype=float)
        errors = np.asarray([r[key] for r in y])
        positive = x > 0
        check(positive.any(), "Empty gradient comparison")
        relative = errors[positive] / x[positive]
        return dict(
            n=len(x),
            positive=int(positive.sum()),
            maximum=float(errors.max()),
            squared_ratio=float((errors @ errors) / (x @ x)),
            relative_quantiles=np.percentile(relative, [50, 95, 100]).tolist(),
        )

    uneven = [r for r in rows if r["counts"][0] != r["counts"][1]]
    return dict(
        runs=len(records),
        total=len(rows),
        unequal=len(uneven),
        empty=sum(min(r["counts"]) == 0 for r in rows),
        ddp=stats("difference", rows),
        local_mean=stats("control", rows),
        uneven_local_mean=stats("control", uneven),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--root", type=Path, default=Path("runs/main"))
    cli.add_argument("--measure", action="store_true")
    cli.add_argument("--smoke", action="store_true", help="Run one trace into a separate directory")
    args = cli.parse_args()
    path = args.out or (args.evidence / "distributed")
    if args.smoke:
        check(path.resolve() != (args.evidence / "distributed").resolve(), "Set --out for smoke")
    limit = 1 if args.smoke else None
    if args.measure:
        measure(args.root, args.evidence, path, limit)
    result = summarize(args.evidence, path, limit=limit)
    if args.measure:
        dump(path / "summary.json", result)
    else:
        check(equivalent(result, read(path / "summary.json")), "DDP summary changed")
    print(result)
