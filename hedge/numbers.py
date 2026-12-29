"""Order statistics and paired evaluation for the 100-answer grammar.

The read-only entry point needs NumPy and SciPy. See docs/numbers.md.
"""

from __future__ import annotations

import argparse
import hashlib
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from .estimator import Rule, choose, coefficients, required
from .race import multiplier, weight
from .report import PRIMARY, interval
from .wire import check, dump, equivalent, read, sha

SAMPLED = ("uniform", "race", "audit", "reverse")
MEANS = ("mean_uniform", "mean_race")
PAIRS = (*PRIMARY, ("reverse", "uniform"), ("mean_race", "mean_uniform"))


def streams(cfg, seed):
    """Independent prompt, response and scheduler streams shared across arms."""
    rng = [np.random.default_rng([seed, j]) for j in (1, 2, 3)]
    shape = (cfg["steps"], cfg["batch"])
    return (
        rng[0].integers(cfg["train_size"], size=shape),
        rng[1].random((*shape, cfg["rule"]["n"], 2)),
        rng[2],
    )


def credit(cfg, arm, answers, gold, schedule, trace):
    """Only accepted rewards enter the coefficients. Hash the recorded decisions."""
    rule = Rule("race" if arm == "reverse" else arm, **cfg["rule"])
    # One-digit answers take two steps including end. Reverse delays their
    # release by two more steps. Two-digit answers always take three.
    durations = np.where(answers < 10, 4 if arm == "reverse" else 2, 3)
    selection = choose(durations, rule, schedule)
    keep = required(selection, rule)
    rewards = np.where(keep, answers == gold[:, None], -1)
    w = coefficients(rewards, selection, rule)
    trace.update(keep.tobytes())
    trace.update(w.astype("<f8", copy=False).tobytes())
    return w


@lru_cache(maxsize=2)
def _polynomial(short: bool):
    """Expected total weights divided by bin mass, as degree-seven polynomials.

    The three possible cells are correct (C), short error (F) and long error
    (L). Within each timing class retained tickets form a uniform subset.
    A coefficient multiplies the probability derivative of a cell. Removing
    one power instead of dividing by the mass also handles zero-probability bins.
    """
    n, k = 8, 4
    terms = {}
    for c in range(n + 1):
        for f in range(n - c + 1):
            counts = (c, f, n - c - f)
            fast = f + c * short
            tied = fast if short else n - fast
            slots = min(fast, k) if short else max(0, k - fast)
            ways = math.comb(n, c) * math.comb(n - c, f)
            for j in range(max(0, slots - (tied - c)), min(slots, c) + 1):
                prob = math.comb(c, j) * math.comb(tied - c, slots - j) / math.comb(tied, slots)
                early_errors = min(fast, k) - j * short
                used = (j, early_errors, k - j - early_errors)
                for i, count in enumerate(used):
                    if count == 0:
                        continue
                    powers = list(counts)
                    powers[i] -= 1
                    term = terms.setdefault(tuple(powers), np.zeros(3))
                    term[i] += ways * prob * count * weight(j, k, int(i == 0))
    return np.array(list(terms)), np.stack(list(terms.values()))


def expected_coefficients(arm, mass, short):
    """Contract with dP(C), dP(F), dP(L) holding these coefficients fixed."""
    check(
        arm in MEANS
        and mass.shape == (len(short), 3)
        and short.dtype == bool
        and (mass >= 0).all()
        and np.allclose(mass.sum(1), 1, rtol=0, atol=1e-10),
        "Invalid three-cell answer law",
    )
    out = np.zeros_like(mass, dtype=np.float64)
    if arm == "mean_uniform":
        out[:, 0] = [multiplier(float(np.clip(q, 0, 1)), 4) for q in mass[:, 0]]
        return out
    for flag in (False, True):
        mask = short == flag
        powers, coef = _polynomial(flag)
        out[mask] = np.power(mass[mask, None, :], powers[None, :, :]).prod(2) @ coef
    return out


def filename(rate, seed, arm):
    return f"{rate}-{seed}-{arm}.npz"


def _metrics(record, gold):
    q, short, greedy = (record[k] for k in ("correct", "short", "greedy"))
    small = gold < 10
    check(
        q.shape == short.shape == greedy.shape == gold.shape
        and np.isfinite(q).all()
        and np.isfinite(short).all()
        and (q >= 0).all()
        and (short >= 0).all()
        and (short <= 1 + 1e-12).all()
        and (q <= np.where(small, short, 1 - short) + 1e-12).all()
        and greedy.dtype == np.uint8
        and (greedy < 100).all(),
        "Invalid evaluation marginals",
    )
    return q, dict(
        sampled=float(q.mean()),
        short=float(short.mean()),
        greedy=float((greedy == gold).mean()),
        one=float(q[small].mean()),
        two=float(q[~small].mean()),
    )


def _record(path, cfg, rate, seed, arm, train_gold, test_gold, bank):
    with np.load(path, allow_pickle=False) as r:
        check(
            str(r["bank"]) == bank
            and int(r["seed"]) == seed
            and str(r["arm"]) == arm
            and float(r["rate"]) == cfg["rates"][rate]
            and r["delta"].shape == (1024,)
            and r["delta"].dtype == np.float64
            and np.isfinite(r["delta"]).all()
            and np.linalg.norm(r["delta"]) > 0,
            "Invalid or misplaced final scales",
        )
        stats = r["steps"]
        check(
            stats.shape == (cfg["steps"], 3)
            and np.isfinite(stats).all()
            and (stats >= 0).all()
            and (stats[:, :2] <= 1 + 1e-12).all(),
            "Invalid update trace",
        )
        actions = r["answers"]
        trace = hashlib.sha256()
        if arm in SAMPLED:
            indices, _, schedule = streams(cfg, seed)
            check(
                actions.shape == (*indices.shape, cfg["rule"]["n"])
                and actions.dtype == np.uint8
                and (actions < 100).all(),
                "Invalid answer tape",
            )
            for y, g in zip(actions, train_gold[indices], strict=True):
                credit(cfg, arm, y, g, schedule, trace)
        else:
            check(actions.size == 0 and arm in MEANS, "Unexpected draws in exact control")
        check(str(r["trace"]) == trace.hexdigest(), "Per-step observation masks or weights differ")
        q, metrics = _metrics(r, test_gold)
        metrics.update(
            delta_l2=float(np.linalg.norm(r["delta"])), gradient=float(stats[:, 2].mean())
        )
    return q, metrics


def _paired(matrix, cfg):
    """Pair-aware tape and question bootstrap in bounded blocks."""
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    n, m = matrix.shape
    draws = []
    for i in range(0, cfg["resamples"], 128):
        size = min(128, cfg["resamples"] - i)
        a = rng.multinomial(n, np.full(n, 1 / n), size=size)
        b = rng.multinomial(m, np.full(m, 1 / m), size=size)
        draws.extend(((a @ matrix) * b).sum(1) / (n * m))
    return np.percentile(draws, [2.5, 97.5]).tolist()


def summarize(folder: Path, cfg):
    check(
        read(folder / "config.json") == cfg
        and cfg["methods"] == [*SAMPLED, *MEANS]
        and (cfg["rule"]["n"], cfg["rule"]["k"]) == (8, 4)
        and cfg["temperature"] == 1.0,
        "Different number study",
    )
    info = read(folder / "inputs.json")
    meta = info["rows"]
    train, test = (np.array(meta[s]["targets"]) for s in ("train", "test"))
    check(
        train.shape == (cfg["train_size"],)
        and test.shape == (cfg["test_size"],)
        and sum(test < 10) == 252
        and not set(meta["reserve"]["indices"]).intersection(meta["train"]["indices"]),
        "Wrong ranges or split",
    )
    for name, size in (("reserve", cfg["reserve"]), ("train", len(train)), ("test", len(test))):
        ids = meta[name]["indices"]
        cap = 1319 if name == "test" else 7473
        check(
            len(ids) == len(set(ids)) == size
            and min(ids) >= 0
            and max(ids) < cap
            and len(meta[name]["targets"]) == size
            and all(type(v) is int and 0 <= v < 100 for v in meta[name]["targets"]),
            "Bad number question",
        )
    bank = sha(folder / "inputs.json")
    with np.load(folder / "initial.npz", allow_pickle=False) as init:
        check(str(init["bank"]) == bank, "Incorrect baseline")
        _, initial = _metrics(init, test)
    records, means, effects = [], [], []
    cells = folder / "trials"
    for rate in cfg["rates"]:
        probabilities = {}
        for arm in cfg["methods"]:
            rows, values = [], []
            for seed in cfg["seeds"]:
                path = cells / filename(rate, seed, arm)
                q, metrics = _record(path, cfg, rate, seed, arm, train, test, bank)
                values.append(q)
                records.append(dict(seed=seed, rate=rate, arm=arm, **metrics))
                rows.append(metrics)
            probabilities[arm] = np.stack(values)
            means.append(
                dict(
                    rate=rate, arm=arm, **{k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
                )
            )
        for left, right in PAIRS:
            delta = 100 * (probabilities[left] - probabilities[right])
            adjusted = (left, right) in PRIMARY
            alpha = 0.05 / (len(cfg["rates"]) * len(PRIMARY)) if adjusted else 0.05
            effects.append(
                dict(
                    rate=rate,
                    pair=f"{left}-{right}",
                    alpha=alpha,
                    crossed=_paired(delta, cfg),
                    **interval(delta.mean(axis=1), alpha),
                )
            )
    return dict(
        initial=initial,
        means=means,
        contrasts_pp=effects,
        records=records,
        updates=cfg["steps"] * len(records),
        responses=cfg["steps"]
        * cfg["batch"]
        * cfg["rule"]["n"]
        * len(cfg["seeds"])
        * len(SAMPLED)
        * len(cfg["rates"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("evidence/numbers"))
    parser.add_argument("--config", type=Path, default=Path("configs/numbers.json"))
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = summarize(args.folder, read(args.config))
    output = args.folder / "summary.json"
    if args.write:
        dump(output, result)
    else:
        check(equivalent(result, read(output)), "Number intervention results changed")
    print("Verified", len(result["records"]), "scale-tuning runs and", result["responses"], "draws")
    for effect in result["contrasts_pp"]:
        print(effect["rate"], effect["pair"], f"{effect['mean']:+.3f} pp")
