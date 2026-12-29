"""Exact conditional error of gradient estimators using small score Gram matrices.

Given a bank of n scores s_i = grad log p(y_i|x), every estimator here is a
linear combination S^T w. Its squared error is a quadratic form in S S^T.
Only n-by-n matrices have to be saved, even for a million-parameter model.
"""

from __future__ import annotations

import argparse
import itertools
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .estimator import Rule, Selection, choose, coefficients


@lru_cache(maxsize=64)
def plans(n: int, k: int):
    if not 2 <= k <= n <= 12:
        raise ValueError("Exhaustive diagnostics require 2 <= k <= n <= 12")
    return np.array([np.isin(np.arange(n), x) for x in itertools.combinations(range(n), k)])


def _quadratic(delta, gram):
    return ((delta @ gram) * delta).sum(axis=-1)


def pool_errors(
    rewards: np.ndarray, head: np.ndarray, gram: np.ndarray, *, p: float = 0.5, beta: float = 0.5
) -> dict:
    """Integrate all planned subsets and both coin outcomes without Monte Carlo."""
    n = len(rewards)
    k = int(head.sum())
    subsets = plans(n, k)
    r = np.broadcast_to(rewards, subsets.shape)
    h = np.broadcast_to(head, subsets.shape)
    yes = Selection(h, subsets, np.ones(len(h), bool))
    no = Selection(h, subsets, np.zeros(len(h), bool))
    target = coefficients(r, yes, Rule("census", k, n))[0]
    out = dict(target=float(_quadratic(target, gram)))
    for method in ["uniform", "race", "mixture", "paired", "audit"]:
        rule = Rule(method, k, n, p, beta)
        full = coefficients(r, yes, rule) - target
        skip = coefficients(r, no, rule) - target
        loss = p * _quadratic(full, gram) + (1 - p) * _quadratic(skip, gram)
        bias = (p * full + (1 - p) * skip).mean(0)
        out[method] = float(loss.mean())
        out[method + "_bias2"] = float(_quadratic(bias, gram))
        if method in {"audit", "paired", "uniform"} and np.max(np.abs(bias)) > 1e-12:
            raise ArithmeticError("Conditional mean disagrees with the census")
    if out["audit"] > out["paired"] + 1e-7 * max(1, out["paired"]):
        raise ArithmeticError("Rao-Blackwell variance inequality failed")
    return out


def compact(x: np.ndarray, scores: np.ndarray, lengths: np.ndarray, rng, *, k=4):
    """One prompt's record. All outputs are numerical sufficient statistics."""
    n = len(x)
    if scores.ndim != 2 or len(scores) != n or lengths.shape != (n,):
        raise ValueError("Unexpected row dimensions")
    s = choose(lengths.reshape(1, -1), Rule("race", k, n), rng)
    w_fast = coefficients(x[None], s, Rule("race", k, n))[0]
    w_ref = coefficients(x[None], s, Rule("census", k, n))[0]
    # Accumulate dots in fp64 for reproducible quadratic forms. Accumulate
    # mean-gradient directions separately, not one gradient per file.
    v = scores.astype(np.float64, copy=False)
    return {"gram": v @ v.T, "rewards": x, "lengths": lengths, "early": s.early[0]}, np.stack(
        [w_ref, w_fast]
    ) @ v


def task_bank(start: Path, data: Path, out: Path, seed: int, count: int = 64):
    """All-parameter PyTorch scores at a supervised initialization."""
    import torch

    from .decode import sample
    from .model import configure
    from .records import checksum, load_policy
    from .tasks import load

    configure(seed)
    m = load_policy(start)
    # Disjoint from validation rows used to inspect learning curves.
    examples = load(data, m.task, "valid").prompts[2048 : 2048 + count]
    if len(examples) != count:
        raise ValueError("Not enough validation rows")
    rng = np.random.default_rng([seed, 31000])
    rows = []
    ssum = 0.0
    for prompt in examples:
        x = np.repeat(prompt[None], 8, axis=0)
        t = sample(m, x, rng.random((8, m.task.horizon)))
        values = m(torch.from_numpy(x), torch.from_numpy(t.actions), torch.from_numpy(t.legal))
        scores = []
        for i, val in enumerate(values):
            g = torch.autograd.grad(val, tuple(m.parameters()), retain_graph=i < 7)
            scores.append(torch.cat([u.flatten() for u in g]).numpy())
        row, direction = compact(t.rewards, np.stack(scores), t.lengths, rng)
        rows.append(row)
        ssum = ssum + direction
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(
            f,
            **{key: np.stack([row[key] for row in rows]) for key in rows[0]},
            mean_gram=ssum @ ssum.T / count**2,
            seed=seed,
            task=m.task.name,
            sha256=checksum(start),
        )
    out.with_suffix(".partial").replace(out)


def analyze(path: Path, *, p=0.5, beta=0.5):
    with np.load(path, allow_pickle=False) as f:
        x = f["rewards"]
        h = f["early"]
        grams = f["gram"]
        avg = f["mean_gram"]
    if not np.isfinite(grams).all():
        raise ValueError("Nonfinite gradients")
    rows = [pool_errors(y, a, g, p=p, beta=beta) for y, a, g in zip(x, h, grams, strict=True)]
    sums = {name: sum(r[name] for r in rows) for name in rows[0]}
    # Exclude all-constant groups only when a ratio would divide by zero.
    den = sums["target"]
    uniform = sums["uniform"]
    cosine_den = float(np.sqrt(avg[0, 0] * avg[1, 1]))
    return dict(
        prompts=len(x),
        mixed=int((x.max(1) != x.min(1)).sum()),
        cosine=float(avg[0, 1] / cosine_den) if cosine_den else None,
        mean_gram=avg.tolist(),
        totals=sums,
        relative_mse={name: val / den for name, val in sums.items() if den > 0},
        race_to_uniform=sums["race"] / uniform if uniform else None,
        rb_reduction=1 - sums["audit"] / sums["paired"] if sums["paired"] else None,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--count", type=int, default=64)
    cli.add_argument("--seeds", type=int, nargs="+")
    args = cli.parse_args()
    cfg = json.loads((args.root / "study.json").read_text())
    for seed in args.seeds or cfg["seeds"]:
        for task, params in cfg["tasks"].items():
            init = args.root / task / str(seed) / "warm" / f"step-{params['warm']}.npz"
            dest = args.out / task / f"{seed}.npz"
            if not dest.exists():
                task_bank(init, args.root / "data", dest, seed, count=args.count)
            print(task, seed, analyze(dest)["rb_reduction"], flush=True)
