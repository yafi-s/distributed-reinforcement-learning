"""Exact sensitivity to the price of discarded tokens, holding training pools fixed.

Run python -m scripts.qa_cost to reproduce the appendix without model weights.
The only inputs are the eight lengths in each recorded Preselect training pool.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

from .results import DATA

PLANS = np.array(list(combinations(range(8), 4)))


def sensitivity(lengths: np.ndarray) -> dict:
    """Count plans by finish time and charge for each integer price in percent.

    The first axis of cells is price, the next is (earlier, same tick), the
    last is (cheaper, equal cost, more expensive). The comparison is always
    Race relative to Preselect. Token lengths include EOS when generated.
    """
    if (
        lengths.ndim != 2
        or lengths.shape[1] != 8
        or not lengths.size
        or lengths.dtype.kind not in "iu"
        or lengths.min() < 1
        or lengths.max() > 20
    ):
        raise ValueError("Expected a nonempty array of eight integer lengths in [1, 20] per pool")

    ordered = np.sort(lengths, axis=1).astype(np.int64)
    cutoff = ordered[:, 3:4]
    winners = ordered[:, :4].sum(axis=1, keepdims=True)
    plans = lengths[:, PLANS]
    charge = plans.sum(axis=2, dtype=np.int64)
    same_tick = plans.max(axis=2) == cutoff

    # Each of the other four tickets writes exactly cutoff tokens. When ties
    # split the winners, assigning a different tied ID cannot change the bill.
    # Compress all comparisons once. A plan's excess over winning work is
    # between 0 and 4 * (20 - 1), so a small integer histogram suffices.
    gap = charge - winners
    stride = int(gap.max()) + 1
    key = (same_tick * 21 + cutoff) * stride + gap
    counts = np.bincount(key.ravel(), minlength=2 * 21 * stride).reshape(2, 21, stride)
    discarded = 4 * np.arange(21)[:, None]
    excess = 100 * np.arange(stride)[None, :]
    cells = []
    for percent in range(101):
        delta = percent * discarded - excess
        cells.append(
            [
                [int(group[mask].sum()) for mask in (delta < 0, delta == 0, delta > 0)]
                for group in counts
            ]
        )
    return dict(
        pools=len(lengths),
        plans=len(PLANS),
        comparisons=charge.size,
        preselect=int(charge.sum()),
        retained=int(winners.sum()) * len(PLANS),
        discarded=int(cutoff.sum()) * 4 * len(PLANS),
        cells=cells,
    )


def recorded(folder=DATA / "qa/train") -> dict:
    pools = []
    for seed in range(701, 721):
        with np.load(folder / f"{seed}-uniform.npz", allow_pickle=False) as data:
            lengths = data["lengths"]
        if lengths.shape != (192, 8, 8):
            raise ValueError(f"Unexpected training panel for seed {seed}")
        pools.append(lengths.reshape(-1, 8))
    return sensitivity(np.concatenate(pools))


def break_even(result: dict) -> float:
    """Price that equalizes total charges, in units of one retained token."""
    return (result["preselect"] - result["retained"]) / result["discarded"]


def main():
    r = recorded()
    print(f"{r['pools']:,} fixed pools × {r['plans']} plans = {r['comparisons']:,} comparisons")
    print("Race finish    Cheaper      Equal       More      Total")
    for label, row in zip(("Earlier", "Same tick"), r["cells"][100], strict=True):
        print(f"{label:10}" + "".join(f"{count:>11,}" for count in (*row, sum(row))))
    n = r["comparisons"]
    print(f"Preselect {r['preselect'] / n:.2f} tokens per question")
    print(f"Race {r['retained'] / n:.2f} retained + {r['discarded'] / n:.2f} discarded")
    print(f"Mean charges match at {break_even(r):.2%} of the retained-token price.")


if __name__ == "__main__":
    main()
