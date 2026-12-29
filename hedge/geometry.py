"""Evaluate a continuum of audit designs from finite score Gram matrices.

All error formulas here integrate over the choice of the planned group and
the continuation coin. Conditional computations do not require PyTorch.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from .diagnostic import plans
from .estimator import Rule, Selection, coefficients
from .wire import check, dump, equivalent, read

N, K = 8, 4


def group_weights(reward, mask):
    """Ordinary four-subset estimator, computed independently of lookup tables."""
    mean = (reward * mask).sum(axis=-1, keepdims=True) / K
    std = np.sqrt(mean * (1 - mean))
    return mask * (reward - mean) / (K * np.where(std > 0, std, 1))


def moments(y, head, gram, length):
    """Return per-prompt second moments plus the exact projection null support."""
    m = len(y)
    check(
        y.shape == head.shape == length.shape == (m, N) and gram.shape == (m, N, N),
        "Bank dimensions",
    )
    check(np.isin(y, [0, 1]).all() and np.isfinite(gram).all(), "Malformed reward or Gram matrix")
    check(
        head.dtype == bool and (head.sum(1) == K).all() and (length > 0).all(), "Invalid fast set"
    )
    check(
        np.allclose(gram, gram.transpose(0, 2, 1))
        and np.all(
            np.linalg.eigvalsh(gram)[:, 0]
            >= -1e-9 * np.maximum(1, np.trace(gram, axis1=1, axis2=2))
        ),
        "Invalid score inner products",
    )
    t = (length * head).max(1)
    check(((length >= t[:, None]) | head).all(), "Winner behind an excluded completion")
    # U indexes every possible plan. R averages only plans with the same late set.
    subsets = plans(N, K)
    count = len(subsets)
    u = group_weights(y[:, None, :], subsets[None])
    fast = group_weights(y, head)
    target = u.mean(1)
    selection = Selection(
        np.repeat(head, count, axis=0), np.tile(subsets, (m, 1)), np.ones(m * count, bool)
    )
    r = coefficients(
        np.repeat(y, count, axis=0), selection, Rule("audit", K, N, p=1, beta=0)
    ).reshape(u.shape)
    check(np.max(np.abs(r.mean(1) - target)) < 1e-12, "Conditional mean mismatch")

    def variance(w):
        delta = w - target[:, None]
        return ((delta @ gram) * delta).sum(axis=2).mean(axis=1)

    v, d = variance(u), variance(r)
    check(np.all(d <= v + 1e-9 * np.maximum(1, v)), "Integration increased variance")
    z = (gram @ target[:, :, None])[:, :, 0]
    base = (z * target).sum(1)
    inner = (z * fast).sum(1)
    fast_sq = np.einsum("bi,bij,bj->b", fast, gram, fast)
    support = (u * z[:, None]).sum(2)
    check(np.allclose(support.mean(1), base), "Independent order has a nonzero expected shift")
    full = length.sum(1)
    work = np.minimum(length, t[:, None]).sum(1)
    planned_span = (length[:, None] * subsets[None]).max(axis=2).mean(axis=1)
    check((planned_span >= t).all(), "Invalid barrier")
    return dict(
        target=base,
        inner=inner,
        fast_sq=fast_sq,
        V=v,
        D=d,
        reference_span=planned_span,
        fast_span=t,
        full_span=length.max(1),
        fast_work=work,
        full_work=full,
        reference_work=full * K / N,
        mixed=(y.min(1) != y.max(1)).astype(int),
        correct=y.mean(1),
        fast_correct=(y * head).sum(1) / K,
    ), support


def residual(m, beta):
    return m["target"] - 2 * beta * m["inner"] + beta**2 * m["fast_sq"]


def fixed(m, p=0.5, beta=0.5):
    """Works on a single prompt, a sum across prompts, or bootstrap arrays."""
    if not 0 < p <= 1 or not math.isfinite(beta):
        raise ValueError("Invalid continuation or control")
    c = residual(m, beta)
    paired = m["V"] / p + (1 / p - 1) * c
    integrated = m["D"] / p + (1 / p - 1) * c
    race = residual(m, 1)
    return dict(
        projection=m["inner"] / m["target"],
        race_over_uniform=race / m["V"],
        mixture_over_uniform=(p * m["V"] + (1 - p) * race) / m["V"],
        paired_over_uniform=paired / m["V"],
        audit_over_uniform=integrated / m["V"],
        reduction=1 - integrated / paired,
        audit_span_over_uniform=p + (1 - p) * m["fast_span"] / m["reference_span"],
        audit_work_over_uniform=(m["fast_work"] + p * K / N * (m["full_work"] - m["fast_work"]))
        / m["reference_work"],
    )


def tune(m):
    """Empirical constant design matching calibration-set uniform error at minimum p."""
    beta = m["inner"] / m["fast_sq"] if m["fast_sq"] > 0 else 0.0
    c = max(0, residual(m, beta))
    p = (m["D"] + c) / (m["V"] + c) if m["V"] + c > 0 else 1.0
    return dict(beta=float(beta), p=float(np.clip(p, 0.05, 1)))


def _sum(m, idx=slice(None)):
    return {k: float(v[idx].sum()) for k, v in m.items()}


def _bootstrap(m, units, rounds=4000):
    count = len(m["V"])
    check(count % units == 0 and units > 1, "Invalid cluster count")
    keys = list(m)
    matrix = np.stack([m[k].reshape(units, -1).sum(1) for k in keys], axis=1)
    rng = np.random.default_rng(601)
    reps = []
    for i in range(0, rounds, 128):
        idx = rng.integers(units, size=(min(128, rounds - i), units))
        x = matrix[idx].sum(1)
        check((x[:, keys.index("target")] > 0).all(), "Zero target in bootstrap")
        reps.append(x)
    values = fixed(dict(zip(keys, np.concatenate(reps).T, strict=True)))
    return {k: np.percentile(val, [2.5, 97.5]).tolist() for k, val in values.items()}


def _null(support, total, rounds=9999):
    rng = np.random.default_rng(6927)
    rows = np.arange(len(support))
    sim = []
    for i in range(0, rounds, 128):
        idx = rng.integers(support.shape[1], size=(min(128, rounds - i), len(rows)))
        sim.append(support[rows, idx].sum(1) / total["target"])
    return np.percentile(np.concatenate(sim), [2.5, 97.5]).tolist()


def analyze(files, *, reward="rewards", matrix="gram", language=False):
    values = []
    support = []
    cosines = []
    for path in files:
        with np.load(path, allow_pickle=False) as f:
            y = f[reward]
            if not language:
                check(
                    int(f["seed"]) == int(path.stem) and str(f["task"]) == path.parent.name,
                    "Misidentified checkpoint",
                )
            else:
                check(len(np.unique(f["index"])) == len(y), "Repeated prompt")
            measurement, z = moments(y, f["early"], f[matrix], f["lengths"])
            values.append(measurement)
            support.append(z)
            g = f["mean_gram"]
            if reward == "rewards" and matrix == "gram" and g[0, 0] * g[1, 1] > 0:
                cosines.append(float(g[0, 1] / math.sqrt(g[0, 0] * g[1, 1])))
    m = {k: np.concatenate([v[k] for v in values]) for k in values[0]}
    count = len(m["V"])
    units = count if language else len(files)
    total = _sum(m)
    check(total["V"] > 0 and total["target"] > 0, "Degenerate bank")
    check(units % 2 == 0, "Expected even number of clusters")
    train = _sum(m, slice(0, count // 2))
    test = _sum(m, slice(count // 2, None))
    rule = tune(train)
    summary = dict(
        prompts=count,
        clusters=units,
        mixed=int(total["mixed"]),
        mean_cosines=cosines,
        totals=total,
        measures=fixed(total),
        paired_95pct=_bootstrap(m, units),
        projection_null_95pct=_null(np.concatenate(support), total),
        calibration=dict(**rule, heldout=fixed(test, **rule), original=fixed(test)),
        curve=[dict(p=p, **fixed(total, p=p)) for p in (0.1, 0.25, 0.5, 0.75, 1.0)],
    )
    return summary


def qwen(path: Path):
    protocol = read(path / "protocol.json")
    with np.load(path / "bank.npz", allow_pickle=False) as f:
        check(f["index"].tolist() == protocol["indices"], "Qwen ID mismatch")
        idx = np.random.default_rng(protocol["seed"]).permutation(1319)[: len(f["index"])]
        check(
            protocol["split"] == "test" and np.array_equal(idx, f["index"]),
            "Unexpected GSM8K split",
        )
        check(
            np.all(f["lengths"] <= protocol["cap"])
            and np.all(f["lengths"][f["truncated"]] == protocol["cap"]),
            "Unexpected stopping time",
        )
        check(np.all(f["rewards"] <= f["loose"]), "Strict successes missing in loose parser")
        result = dict(
            generated=int(f["lengths"].size),
            tokens=int(f["lengths"].sum()),
            truncated=int(f["truncated"].sum()),
            strict_wins=int(f["rewards"].sum()),
            loose_wins=int(f["loose"].sum()),
        )
    for name, reward, matrix in [
        ("strict", "rewards", "gram"),
        ("loose", "loose", "gram"),
        ("offset", "rewards", "bias_gram"),
    ]:
        result[name] = analyze([path / "bank.npz"], reward=reward, matrix=matrix, language=True)
    return result


def frozen(path: Path, config):
    return {
        name: analyze([path / name / f"{seed}.npz" for seed in config["seeds"]])
        for name in config["tasks"]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--qwen", action="store_true")
    parser.add_argument("--config", type=Path, default=Path("configs/main.json"))
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = qwen(args.path) if args.qwen else frozen(args.path, read(args.config))
    if args.write:
        dump(args.path / "summary.json", data)
    else:
        check(equivalent(read(args.path / "summary.json"), data), "Frozen measurements changed")
    for k, val in data.items():
        if isinstance(val, dict):
            print(k, val["mixed"], "mixed pools", val["measures"])


if __name__ == "__main__":
    main()
