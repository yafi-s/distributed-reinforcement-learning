"""Offline provenance and sensitivity checks for the two language-model banks."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .audit import audit
from .geometry import fixed, moments
from .wire import check, dump, equivalent, read, sha


def sweep(root):
    """Use only the public test split for this descriptive launch-width sweep."""
    path = root / "replay"
    results = []
    for n in (8, 10, 12, 14, 16, 20, 24, 32):
        result = audit(path / "test.npz", n, 8)
        if n == 16:
            check(equivalent(result, read(path / "test.json")), "Different public replay")
        results.append(result)
    return results


def retention(lengths, early, strict, loose, *, seed=49154, draws=4000):
    """Paired verifier check on identical pools. Integrate cutoff ties analytically."""
    rows = len(lengths)
    check(rows > 0 and lengths.shape == (rows, 8), "Expected pools of eight")
    check(
        early.dtype == bool and early.shape == lengths.shape and (early.sum(1) == 4).all(),
        "Expected four finishers",
    )
    cutoff = np.sort(lengths, axis=1)[:, 3, None]
    before, tied = lengths < cutoff, lengths == cutoff
    check((early | ~before).all() and (~early | before | tied).all(), "Inconsistent early set")
    fraction = (4 - before.sum(1)) / tied.sum(1)
    inclusion = before + fraction[:, None] * tied
    counts = np.random.default_rng(seed).multinomial(rows, np.full(rows, 1 / rows), size=draws)

    def summary(delta):
        values = (counts @ delta) / rows
        return dict(
            mean=float(delta.mean()), paired_95pct=np.percentile(values, [2.5, 97.5]).tolist()
        )

    def score(y):
        check(y.shape == lengths.shape and np.isin(y, [0, 1]).all(), "Invalid verifier outcomes")
        baseline = 100 * y.mean(1)
        observed = 25 * (y * early).sum(1)
        averaged = 25 * (y * inclusion).sum(1)
        delta = averaged - baseline
        return delta, dict(
            all_pct=float(baseline.mean()),
            recorded_pct=float(observed.mean()),
            recorded_change_pp=summary(observed - baseline),
            integrated_pct=float(averaged.mean()),
            integrated_change_pp=summary(delta),
        )

    a, x = score(strict)
    b, y = score(loose)
    return dict(
        prompts=rows,
        seed=seed,
        draws=draws,
        cutoff_ties=int((fraction < 1).sum()),
        strict=x,
        last_number=y,
        difference_in_changes_pp=summary(a - b),
    )


def sensitivity(root):
    path = root / "qwen/bank.npz"
    with np.load(path, allow_pickle=False) as bank:
        y, early, G, L, cap = (
            bank[k] for k in ("rewards", "early", "gram", "lengths", "truncated")
        )
        check(cap.dtype == bool, "Invalid stopping flags")
        complete = ~cap.any(1)

        def describe(label, reward, selected):
            m, _ = moments(reward[selected], early[selected], G[selected], L[selected])
            total = {key: v.sum() for key, v in m.items()}
            return dict(
                label=label,
                prompts=int(selected.sum()),
                success=float(reward[selected].mean()),
                mixed=int(total["mixed"]),
                **fixed(total),
            )

        all_rows = np.ones(len(y), bool)
        results = [
            describe("strict", y, all_rows),
            describe("zero_at_cap", np.where(cap, 0, y), all_rows),
        ]
        if complete.any():
            results.append(describe("all_eos", y, complete))
        return dict(
            retention=retention(L, early, y, bank["loose"]),
            capped_answers=int(cap.sum()),
            affected_prompts=int((~complete).sum()),
            strict_wins_at_cap=int(y[cap].sum()),
            loose_wins_at_cap=int(bank["loose"][cap].sum()),
            selected_at_cap=int((early & cap).sum()),
            variants=results,
        )


def _reference(folder, name):
    trial = read(folder / f"{name}.json")
    record = trial["reserved"].splitlines()
    path = folder / f"{name}.npz"
    check(
        len(record) == 2 and record[1] == f"Matched batch-0.npz {sha(path)}",
        "Reference comparison receipt differs",
    )
    check(trial["original"].split()[3:] == record[0].split()[3:], "Reference row differs")
    with np.load(path, allow_pickle=False) as data:
        expected = [
            "tokens",
            str(data["lengths"].sum()),
            "truncated",
            str(data["truncated"].sum()),
            "strict",
            str(data["rewards"].sum()),
            "loose",
            str(data["loose"].sum()),
        ]
        check(expected == record[0].split()[3:], "Reference counts differ")
    return sha(path)


def verify(root):
    folder = root / "qwen"
    cfg = read(folder / "protocol.json")
    indices = cfg["indices"]
    width = cfg["batch"]
    receipts = read(folder / "batches.json")
    check(
        len(indices) % width == 0 and len(receipts) == len(indices) // width,
        "Wrong number of generation batches",
    )
    _reference(folder / "reference", "train")
    check(
        _reference(folder / "reference", "test") == receipts["batch-0.npz"],
        "Different first test batch",
    )
    total = np.zeros((2, 1024))
    with np.load(folder / "bank.npz", allow_pickle=False) as bank:
        check(np.array_equal(bank["index"], indices), "Wrong question order")
        for index, lengths, mask in zip(indices, bank["lengths"], bank["early"], strict=True):
            # Rebuild the exact tie stream with a scalar ordering reference.
            tie = np.random.default_rng([cfg["seed"], int(index), 2]).permutation(8)
            kept = sorted(range(8), key=lambda j: (int(lengths[j]), int(tie[j])))[:4]
            check(sorted(kept) == np.flatnonzero(mask).tolist(), "Changed early identities")
        for i in range(0, len(indices), width):
            name = f"batch-{i}.npz"
            path = folder / "batches" / name
            check(sha(path) == receipts[name], "Different raw batch")
            with np.load(path, allow_pickle=False) as part:
                check(
                    set(part.files) == (set(bank.files) - {"mean_gram"}) | {"directions"},
                    "Incorrect batch contents",
                )
                check(
                    part["directions"].shape == total.shape, "Incorrect directional score dimension"
                )
                total += part["directions"]
                for key in part.files:
                    if key != "directions":
                        check(
                            np.array_equal(bank[key][i : i + width], part[key]),
                            "Combined bank differs",
                        )
        check(
            np.allclose(
                total @ total.T / len(indices) ** 2, bank["mean_gram"], rtol=1e-11, atol=1e-12
            ),
            "Inconsistent mean directions",
        )
    check(
        equivalent(sensitivity(root), read(folder / "sensitivity.json")),
        "Censoring analysis differs",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path, default=Path("evidence"), nargs="?")
    cli.add_argument("--write", action="store_true")
    cli.add_argument("--only", choices=["replay", "qwen"])
    args = cli.parse_args()
    if args.only != "qwen":
        values = sweep(args.root)
        path = args.root / "replay/sweep.json"
        if args.write:
            dump(path, values)
        else:
            check(equivalent(read(path), values), "Launch sweep differs")
        for row in values:
            print(row["launch"], row["mixed"]["delta"], row["work"]["race"])
    if args.only != "replay":
        if args.write:
            dump(args.root / "qwen/sensitivity.json", sensitivity(args.root))
        verify(args.root)
        print("Raw language batches and censoring analysis verified")
