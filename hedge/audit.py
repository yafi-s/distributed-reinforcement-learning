"""Exact length replay on uncensored groups. NumPy is the only dependency.

Each prompt row has N complete samples. Draw n of them uniformly without
replacement and keep the first k to finish. Break ties uniformly. Integrate
both randomizations exactly, without resampling candidate sets.
"""

from __future__ import annotations

import argparse
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

METRICS = ("correct", "mixed", "barrier", "work")


@lru_cache(maxsize=32768)
def events(total: int, n: int, k: int, earlier: int, tied: int):
    """Probability the kth response falls in this tie block, by count before it."""
    later = total - earlier - tied
    denom = math.comb(total, n)
    rows = []
    for u in range(max(0, k - tied), min(earlier, k - 1) + 1):
        # v in the block, n-u-v later. Only k-u of the v ties win.
        ways = sum(
            math.comb(tied, v) * math.comb(later, n - u - v)
            for v in range(max(k - u, n - u - later), min(tied, n - u) + 1)
        )
        if ways:
            rows.append((u, math.comb(earlier, u) * ways / denom))
    return rows


def _exact(lengths, rewards, n: int, k: int) -> np.ndarray:
    """Expected correct fraction, mixed-group indicator, steps and generated tokens."""
    size = len(lengths)
    if not 2 <= k <= n <= size or len(rewards) != size:
        raise ValueError("Need 2 <= keep <= launch <= available responses")
    pairs = sorted(zip(lengths, rewards, strict=True))
    win = mixed = steps = work = mass = 0.0
    b = good_b = sum_b = 0
    while b < size:
        duration = int(pairs[b][0])
        end = b
        good_t = 0
        while end < size and pairs[end][0] == pairs[b][0]:
            good_t += int(pairs[end][1])
            end += 1
        tied = end - b
        for u, prob in events(size, n, k, b, tied):
            t = k - u
            # Conditional on the cutoff, the winners are independent uniform
            # subsets of u earlier responses and t members of this tie block.
            den = math.comb(b, u) * math.comb(tied, t)
            all_win = math.comb(good_b, u) * math.comb(good_t, t)
            all_loss = math.comb(b - good_b, u) * math.comb(tied - good_t, t)
            win += prob * (u * good_b / max(1, b) + t * good_t / tied) / k
            mixed += prob * (den - all_win - all_loss) / den
            steps += prob * duration
            work += prob * (u * sum_b / max(1, b) + (n - u) * duration)
            mass += prob
        good_b += good_t
        sum_b += tied * duration
        b = end
    if not math.isclose(mass, 1.0, abs_tol=1e-12):
        raise ArithmeticError("Order probabilities do not sum to one")
    return np.array([win, mixed, steps, work])


def _check_group(lengths, rewards):
    if (
        np.ndim(lengths) != 1
        or np.shape(rewards) != np.shape(lengths)
        or not np.issubdtype(np.asarray(lengths).dtype, np.integer)
        or not np.all(np.asarray(lengths) > 0)
        or not np.isin(rewards, [0, 1]).all()
    ):
        raise ValueError("Expected aligned positive integer token counts and binary rewards")


def exact(lengths, rewards, n: int, k: int) -> np.ndarray:
    """Expected correctness, mixed probability, barrier and work, in that order."""
    _check_group(lengths, rewards)
    return _exact(lengths, rewards, n, k)


def compare(lengths, rewards, n, k):
    _check_group(lengths, rewards)
    return np.stack([_exact(lengths, rewards, k, k), _exact(lengths, rewards, n, k)])


def rows(path):
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as f:
            lengths, y = f["lengths"], f["rewards"]
            clusters = f["cluster"] if "cluster" in f else np.arange(len(lengths))
        yield from zip(clusters, lengths, y, strict=True)
    else:
        with path.open() as stream:
            for i, line in enumerate(stream, 1):
                try:
                    row = json.loads(line)
                    yield row["prompt_id"], row["lengths"], row["rewards"]
                except (TypeError, KeyError, json.JSONDecodeError) as exc:
                    raise ValueError(
                        f"Row {i} needs JSON fields prompt_id, lengths and rewards"
                    ) from exc


def summarize(values: np.ndarray, ids, *, draws=4000, seed=43):
    """Paired prompt-cluster bootstrap. Multiple rows per ID move together."""
    if len(ids) == 0 or draws < 1:
        raise ValueError("Provide a nonempty file and positive number of bootstrap draws")
    clusters, index = np.unique(ids, return_inverse=True)
    m = len(clusters)
    totals = np.zeros((m, len(METRICS) + 1))
    np.add.at(totals, index, np.column_stack([values[:, 1] - values[:, 0], np.ones(len(values))]))
    rng = np.random.default_rng(seed)
    reps = []
    for begin in range(0, draws, 64):
        block = rng.integers(m, size=(min(draws - begin, 64), m))
        z = totals[block].sum(axis=1)
        reps.append(z[:, :-1] / z[:, [-1]])
    lower, upper = np.percentile(np.concatenate(reps), [2.5, 97.5], axis=0)
    means = values.mean(axis=0)
    out = {"prompts": len(values), "clusters": m, "draws": draws, "seed": seed}
    for j, name in enumerate(METRICS):
        a, b = means[:, j]
        out[name] = dict(uniform=a, race=b, delta=b - a, paired_95pct=[lower[j], upper[j]])
    out["mixed_per_million_tokens"] = dict(
        zip(("uniform", "race"), 1e6 * means[:, 1] / means[:, 3], strict=True)
    )
    return out


def audit(path: Path, n: int, k: int, draws: int = 4000, seed: int = 43):
    ids = []
    estimates = []
    for i, (label, lengths, rewards) in enumerate(rows(path), 1):
        # Keep numeric and textual labels distinct while retaining lexical sort
        # order inside each type for deterministic cluster resampling.
        if isinstance(label, str) and label.strip():
            ids.append("s:" + label)
        elif isinstance(label, (int, np.integer)) and not isinstance(label, bool):
            ids.append("i:" + str(label))
        else:
            raise ValueError(f"Row {i} needs a nonempty string or integer prompt ID")
        try:
            estimates.append(compare(lengths, rewards, n, k))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Row {i} has invalid samples. {exc}") from exc
    return {"launch": n, "keep": k, **summarize(np.array(estimates), ids, draws=draws, seed=seed)}


def render(report):
    """Human-readable paired contrasts without exposing prompt IDs or answers."""
    lines = [
        f"{report['prompts']:,} groups / {report['clusters']:,} prompt IDs"
        f" / launch {report['launch']}, keep {report['keep']}",
        "",
        "Metric              Preselect       Race     Change    95% paired interval",
    ]
    for key, label, scale in (
        ("correct", "Correct (%)", 100),
        ("mixed", "Mixed (%)", 100),
        ("barrier", "Barrier (rounds)", 1),
        ("work", "Work (tokens)", 1),
    ):
        r = report[key]
        left, right = [v * scale for v in r["paired_95pct"]]
        lines.append(
            f"{label:18}{r['uniform'] * scale:11,.2f}{r['race'] * scale:11,.2f}"
            f"{r['delta'] * scale:+11,.2f}    [{left:+,.2f}, {right:+,.2f}]"
        )
    rate = report["mixed_per_million_tokens"]
    lines.extend(
        [
            f"Mixed / 1M tokens {rate['uniform']:11,.2f}{rate['race']:11,.2f}",
            "",
            "Changes are Race minus Preselect. The first two rows use percentage points.",
            "Mixed groups contain both rewards. Ties are averaged over exactly.",
            "Timing assumes one token per round. Canceled prefixes count toward work.",
            "Lengths and rewards alone cannot establish gradient alignment. See docs/field.md.",
        ]
    )
    if report["clusters"] == 1:
        lines.append("One cluster only. The interval cannot estimate between-prompt uncertainty.")
    return "\n".join(lines)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path)
    cli.add_argument("--launch", type=int, default=8)
    cli.add_argument("--keep", type=int, default=4)
    cli.add_argument("--draws", type=int, default=4000)
    cli.add_argument("--seed", type=int, default=43)
    cli.add_argument("--format", choices=["text", "json"], default="json")
    args = cli.parse_args()
    try:
        result = audit(args.path, args.launch, args.keep, args.draws, args.seed)
    except (OSError, KeyError, ValueError) as exc:
        cli.error(str(exc))
    print(
        render(result) if args.format == "text" else json.dumps(result, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
