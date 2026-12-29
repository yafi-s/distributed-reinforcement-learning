"""Enumerate a finite policy tree and contract its exact probability Jacobian.

A batch of paths with common leading actions shares attention state. Each path
retains the full history even when different paths reach the same game state.
The enumeration and its independent semantic checks need no PyTorch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from .families import execute
from .race import contracts
from .wire import check


@dataclass(frozen=True)
class Leaves:
    actions: np.ndarray
    legal: np.ndarray
    lengths: np.ndarray
    rewards: np.ndarray

    def counts(self):
        table = np.zeros((self.actions.shape[1], 2), dtype=np.int64)
        np.add.at(table, (self.lengths - 1, self.rewards), 1)
        return table


def enumerate_paths(task, prompt):
    """All legal responses, sorted to group shared prefixes in contiguous ranges."""
    prompt = np.asarray(prompt, dtype=np.int64)
    check(prompt.shape == (task.prompt_size,), "Expected one prompt")
    state = task.initial(prompt[None])
    paths = np.full((1, task.horizon), -1, dtype=np.int8)
    masks = np.zeros_like(paths)
    leaves = []
    for t in range(task.horizon):
        if not len(state):
            break
        src, action = np.nonzero(task.legal[state[:, 0]])
        paths = paths[src]
        paths[:, t] = action
        masks = masks[src]
        masks[:, t] = state[src, 0]
        state = state[src]
        x = np.broadcast_to(prompt, (len(src), task.prompt_size))
        terminal, win = task.advance(x, state, action, t)
        if terminal.any():
            leaves.append((paths[terminal], masks[terminal], win[terminal]))
        paths, masks, state = (a[~terminal] for a in (paths, masks, state))
    check(len(state) == 0 and leaves, "Paths beyond the horizon")
    moves, legal, wins = (np.concatenate(a) for a in zip(*leaves, strict=True))
    order = np.lexsort(moves[:, ::-1].T)
    moves = moves[order]
    y = wins[order].astype(np.int64)
    outcome, length = execute(task.name, np.broadcast_to(prompt, (len(y), len(prompt))), moves)
    check((outcome == y).all(), "Two verifiers disagree on a terminal reward")
    check(np.any(moves[1:] != moves[:-1], axis=1).all(), "Duplicate leaves")
    return Leaves(moves, legal[order], length, y)


class Branch(NamedTuple):
    rows: np.ndarray
    parent: np.ndarray
    token: np.ndarray
    mask: np.ndarray
    group: np.ndarray
    action: np.ndarray


def _prefixes(tree, indices, task):
    """For each level, one neural-network query per unique active prefix."""
    action = tree.actions[indices].astype(np.int64)
    legal = tree.legal[indices].astype(np.int64)
    node = np.zeros(len(action), dtype=np.int64)
    levels = []
    for t in range(task.horizon):
        rows = np.flatnonzero(action[:, t] >= 0)
        if not len(rows):
            break
        masks = legal[rows, t]
        # Every five-operand program has a deterministic terminal stop.
        if t == task.horizon - 1 and (task.legal[masks].sum(1) == 1).all():
            break
        previous = action[rows, t - 1] + task.vocab if t else np.zeros_like(rows)
        parent = node[rows]
        first = np.r_[True, (previous[1:] != previous[:-1]) | (parent[1:] != parent[:-1])]
        group = np.cumsum(first) - 1
        node[rows] = group
        levels.append(
            Branch(rows, parent[first], previous[first], masks[first], group, action[rows, t])
        )
    return levels


def _probability(model, prompt, levels, count):
    import torch

    total = torch.zeros(count, dtype=torch.float64)
    cache = None
    for step, branch in enumerate(levels):
        if step:
            parent = torch.from_numpy(branch.parent)
            cache = [(k.index_select(0, parent), v.index_select(0, parent)) for k, v in cache]
            token = torch.from_numpy(branch.token)[:, None]
        else:
            token = torch.as_tensor(prompt, dtype=torch.long)[None]
        logits, cache = model.next(token, cache, torch.from_numpy(branch.mask))
        logp = torch.log_softmax(logits.double(), dim=1)
        selected = logp[torch.from_numpy(branch.group), torch.from_numpy(branch.action)]
        total = total.index_add(0, torch.from_numpy(branch.rows), selected)
    return total.exp()


def population(model, prompt, n=8, k=4, chunk=1024, *, tree=None):
    """Two forward passes, two reverse contractions. Never differentiate the weights."""
    import torch

    check(not model.training and chunk > 0, "Expected fixed evaluation policy and positive chunk")
    task = model.task
    tree = enumerate_paths(task, prompt) if tree is None else tree
    items = []
    for start in range(0, len(tree.rewards), chunk):
        sl = slice(start, start + chunk)
        levels = _prefixes(tree, sl, task)
        items.append((sl, levels, len(tree.rewards[sl])))
    with torch.no_grad():
        prob = np.concatenate(
            [_probability(model, prompt, a, size).numpy() for _, a, size in items]
        )
    check(np.isfinite(prob).all() and (prob >= 0).all(), "Invalid leaf probability")
    mass = np.zeros((task.horizon, 2))
    bins = (tree.lengths - 1, tree.rewards)
    np.add.at(mass, bins, prob)
    # The same prefix can occur in two differently sized float32 batches.
    # Their logits can differ in the last bits. Normalize the full leaf law
    # and include the derivative of that normalization in both contractions.
    raw_mass = float(mass.sum())
    check(abs(raw_mass - 1) < 1e-5, "Total probability drift exceeds tolerance")
    mass /= raw_mass
    c, counts = contracts(mass, n, k)
    center = np.sum(c * mass, axis=(1, 2))
    vec = torch.from_numpy((c[:, bins[0], bins[1]] - center[:, None]) / raw_mass)
    parameters = tuple(model.parameters())
    total = torch.zeros((2, sum(v.numel() for v in parameters)), dtype=torch.float64)
    for sl, levels, size in items:
        y = _probability(model, prompt, levels, size)
        check(np.array_equal(y.detach().numpy(), prob[sl]), "Inconsistent path likelihoods")
        objectives = vec[:, sl] @ y
        for j, objective in enumerate(objectives):
            gradient = torch.autograd.grad(objective, parameters, retain_graph=(j == 0))
            total[j].add_(torch.cat([g.reshape(-1) for g in gradient]))
    check(torch.isfinite(total).all(), "Nonfinite gradient")
    directions = total.numpy()
    row = dict(
        joint=mass,
        raw_mass=raw_mass,
        law=counts,
        contraction=c,
        counts=tree.counts(),
        gram=directions @ directions.T,
    )
    return row, directions
