"""Fit and evaluate nested designs using only score inner products.

The analysis is independent of the learner's coefficient lookup. It builds
all 70 groups explicitly and averages them by the observed set of late IDs.
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from .diagnostic import plans
from .geometry import group_weights
from .nested import AUDIT_COUNTS, Design, Fit, W, lottery, merged_audit
from .wire import check, dump, equivalent, read, sha

SOURCES = ("arithmetic", "grid", "qwen")


def moments(rewards, head, gram, lengths):
    """Return Q_d for each pool and the exact work, barrier and reference errors."""
    m = len(head)
    check(
        rewards.shape == head.shape == lengths.shape == (m, 8) and gram.shape == (m, 8, 8),
        "Incorrect pool shapes",
    )
    check(
        head.dtype == bool and (head.sum(1) == 4).all() and np.isin(rewards, [0, 1]).all(),
        "Invalid group",
    )
    # Put the four early tickets first. No assumption about ordering within a side.
    order = np.argsort(~head, axis=1, kind="stable")
    rows = np.arange(m)
    y = rewards[rows[:, None], order]
    L = lengths[rows[:, None], order]
    K = gram[rows[:, None, None], order[:, :, None], order[:, None, :]]
    cut = L[:, :4].max(1)
    check(np.all(L[:, 4:] >= cut[:, None]), "Late ticket preceded the first four")
    masks = plans(8, 4)
    all_weights = group_weights(y[:, None], masks[None])
    target = all_weights.mean(1)
    ref = np.einsum("mi,mij,mj->m", target, K, target)
    all_sq = np.sum((all_weights @ K) * all_weights, axis=2).mean(1)
    fast = group_weights(y, np.broadcast_to(np.arange(8) < 4, y.shape))
    race = np.einsum("mi,mij,mj->m", fast - target, K, fast - target)
    q = np.zeros((m, 5, 5, 5))
    span = np.empty((m, 5))
    work = np.empty((m, 5))
    check(np.all(L >= 1), "Zero duration")
    for d in range(5):
        # On revealing S, mix all groups using no unavailable late members
        # and exactly t members of S. Each row is an ordinary conditional mean.
        selected = []
        for c in combinations(range(4), d):
            selected.append([slot in c for slot in range(4)])
        select = np.array(selected)
        usable = ~(masks[None, :, 4:] & ~select[:, None, :]).any(2)
        choose = usable[:, None, :] & (
            masks[:, 4:].sum(1)[None, None, :] == np.arange(d + 1)[None, :, None]
        )
        mix = choose / choose.sum(2, keepdims=True)
        basis = (mix.reshape(-1, len(masks)) @ all_weights).reshape(m, len(select), d + 1, 8)
        Q = np.einsum("msti,mij,msuj->mtu", basis, K, basis, optimize=True) / len(select)
        q[:, d, : d + 1, : d + 1] = Q
        suffix = (L[:, 4:] - cut[:, None])[:, None, :] * select[None]
        span[:, d] = cut + suffix.max(2).mean(1)
        work[:, d] = np.minimum(L, cut[:, None]).sum(1) + suffix.sum(2).mean(1)
    # Full observation deterministically equals the weighted stratum census.
    check(np.allclose((q[:, 4] @ W) @ W, ref), "Stratum target differs from census")
    # The original audit leaves the d=0 branches distinct.
    branch = 2 * np.eye(5)
    branch[:, 0] -= 0.5
    audit = (
        0.5 * 0.25 * q[:, 0, 0, 0] + 0.5 * np.einsum("mdtu,dt,du,d->m", q, branch, branch, W) - ref
    )
    return dict(
        Q=q,
        span=span,
        work=work,
        ref=ref,
        uniform=all_sq - ref,
        race=race,
        audit=audit,
        reference_span=(L[:, None] * masks[None]).max(2).mean(1),
        reference_work=L.sum(1) * 0.5,
    )


def _values(path, sl=slice(None)):
    with np.load(path, allow_pickle=False) as f:
        return moments(*(f[k][sl] for k in ("rewards", "early", "gram", "lengths")))


def load_bank(root, name, cfg, calibration):
    if name == "qwen":
        path = root / "qwen/bank.npz"
        bank = _values(path, slice(0, 128) if calibration else slice(128, 256))
        check(len(bank["Q"]) == 128, "Incorrect language split")
        return bank, 128, [sha(path)]
    seeds = cfg["calibration" if calibration else "test"]
    sources = [root / "frozen" / name / f"{s}.npz" for s in seeds]
    parts = [_values(p) for p in sources]
    check(all(len(b["Q"]) == 64 for b in parts), "Incorrect task bank")
    return (
        {k: np.concatenate([b[k] for b in parts]) for k in parts[0]},
        len(seeds),
        [sha(p) for p in sources],
    )


def calibration(folder, name, cfg, *, write=False):
    bank, _, digests = load_bank(folder, name, cfg, True)
    problem = Fit(bank["Q"].mean(0), cfg["ridge"], cfg["min_full_share"])
    base = problem.fixed()
    dest = folder / "extension" / f"{name}.json"
    # Do not rerun the optimizer to verify a fitted solution. Check its objective,
    # feasibility, coefficient stationarity and first-order gap from the raw bank.
    if dest.exists():
        optimal = Design.from_record(read(dest)["allocation"])
    else:
        check(write, "Missing fit")
        optimal = problem.optimize()
    check(4 * optimal.q[4] >= cfg["min_full_share"] - 1e-12, "Insufficient full coverage")
    cert = problem.certificate(optimal)
    check(-1e-10 <= cert["gap"] <= 1e-6, "Allocation is not certified")
    record = dict(
        source=name,
        config=cfg,
        digests=digests,
        nested=base.record(),
        lottery=lottery().record(),
        allocation=optimal.record(),
        certificate=cert,
        fixed_objective=problem.solve(AUDIT_COUNTS)[0],
    )
    check(cert["regularized"] <= record["fixed_objective"] + 1e-7, "Tuning did not match fixed law")
    if dest.exists():
        check(equivalent(read(dest), record), "Fitted rule differs")
    elif write:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dump(dest, record)
    return record


def error(bank, design):
    second = np.einsum("mdtu,dt,du,d->m", bank["Q"], design.a, design.a, design.q)
    mse = second - bank["ref"]
    check(np.all(mse >= -1e-8 * np.maximum(1, second)), "Negative mean squared error")
    return np.maximum(0, mse)


def evaluate(bank, units, rules, draws=4000):
    result = {}
    design = {"merged": merged_audit(), **rules}
    baseline = bank["audit"]
    base_span = bank["span"] @ AUDIT_COUNTS
    base_work = bank["work"] @ AUDIT_COUNTS
    check(len(baseline) % units == 0, "Incomplete cluster")
    weights = np.random.default_rng(217).multinomial(units, np.ones(units) / units, size=draws)

    def ratio(a, b):
        av, bv = [x.reshape(units, -1).sum(1) for x in (a, b)]
        denom = weights @ bv
        check((denom > 0).all(), "Degenerate bootstrap")
        vals = (weights @ av) / denom
        return dict(
            mean=float(av.sum() / bv.sum()), paired_95pct=np.percentile(vals, [2.5, 97.5]).tolist()
        )

    for name, choice in design.items():
        mse = error(bank, choice)
        span = bank["span"] @ choice.q
        work = bank["work"] @ choice.q
        check(np.allclose(work, base_work, rtol=1e-12), "Different expected work")
        result[name] = dict(
            error_over_audit=ratio(mse, baseline),
            error_over_uniform=ratio(mse, bank["uniform"]),
            span_over_audit=ratio(span, base_span),
            span_over_uniform=ratio(span, bank["reference_span"]),
        )
    return dict(
        pools=len(baseline),
        clusters=units,
        methods=result,
        audit_over_uniform=ratio(baseline, bank["uniform"]),
        work_over_uniform=ratio(base_work, bank["reference_work"]),
        span_over_uniform=ratio(base_span, bank["reference_span"]),
    )


def conditioning(problem, designs):
    """2-norm sensitivity of the small linear solves, conditional on the fitted law."""
    # For the individual coefficient systems cond(K_d) = cond(inv(K_d)).
    # Only the leading (d+1) by (d+1) block is active. Its padded version
    # participates in the much smaller, constrained normal equation B(q).
    blocks = [float(np.linalg.cond(block[: d + 1, : d + 1])) for d, block in enumerate(problem.inv)]
    normal = {
        name: float(np.linalg.cond(np.einsum("d,dij->ij", rule.q, problem.inv)))
        for name, rule in designs.items()
        if name in {"nested", "allocation"}
    }
    check(np.isfinite([*blocks, *normal.values()]).all(), "Singular calibration system")
    return dict(blocks=blocks, normal=normal)


def summarize(root, cfg, write=False):
    result = {}
    for name in SOURCES:
        record = calibration(root, name, cfg, write=write)
        rules = {k: Design.from_record(record[k]) for k in cfg["methods"]}
        training, _, _ = load_bank(root, name, cfg, True)
        problem = Fit(training["Q"].mean(0), cfg["ridge"], cfg["min_full_share"])
        bank, units, digests = load_bank(root, name, cfg, False)
        result[name] = dict(
            digests=digests,
            conditioning=conditioning(problem, rules),
            **evaluate(bank, units, rules, cfg["bootstrap"]),
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/extension.json"))
    parser.add_argument("--write", action="store_true")
    parser.add_argument(
        "--fit-only", choices=SOURCES, nargs="+", help="Only calibrate the named rule tables"
    )
    args = parser.parse_args()
    cfg = read(args.config)
    if args.fit_only:
        for name in args.fit_only:
            proof = calibration(args.path, name, cfg, write=args.write)
            print(name, proof["allocation"]["q"], proof["certificate"])
    else:
        summary = summarize(args.path, cfg, args.write)
        path = args.path / "extension/summary.json"
        if args.write:
            dump(path, summary)
        else:
            check(equivalent(read(path), summary), "Extension summary differs")
        for name, t in summary.items():
            print(
                name, {k: round(v["error_over_audit"]["mean"], 4) for k, v in t["methods"].items()}
            )
