"""An unbiased raw update can reverse the expected first AdamW step.

This independent proof uses integer multiplicities. A single prompt has a
45-case compressed sample space, and every raw gradient lives in Q(sqrt(3)).
Only the final nonlinear transform uses directed rounding. See docs/adam.md.
"""

from __future__ import annotations

import argparse
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from .wire import check, dump, read

METHODS = ("uniform", "race", "paired", "audit")
PLANS = tuple(combinations(range(8), 4))
TYPES = (333, 333, 334)
MASS = sum(TYPES) ** 8 * len(PLANS) * 2
DEN = 144
SCALE = 10**18
TICKS = 10**10
EPS_INV = 10**8
ROOT = math.isqrt(3 * SCALE**2)
BATCHES = (1, 2, 4, 8, 16)


def group(actions, plan):
    """Return (u,v) for a gradient (u + v sqrt(3))/144. Actions are 0,1,2."""
    # The score common to all actions cancels. Failures have feature one.
    m = sum(actions[i] != 1 for i in plan)
    diff = sum(actions[i] - 1 for i in plan)
    return ((0, 0), (0, 36 * diff), (36 * diff, 0), (0, 12 * diff), (0, 0))[m]


def cases():
    """The length order sorts actions, and every tie is between identical marks."""
    for a in range(9):
        for b in range(9 - a):
            c = 8 - a - b
            actions = (0,) * a + (1,) * b + (2,) * c
            ways = math.comb(8, a) * math.comb(8 - a, b)
            weight = ways * TYPES[0] ** a * TYPES[1] ** b * TYPES[2] ** c
            yield actions, weight


def atoms(actions):
    """Enumerate 70 planned subsets twice, in coin-major order."""
    values = [group(actions, u) for u in PLANS]
    tails = [tuple(i for i in u if i >= 4) for u in PLANS]
    strata = defaultdict(list)
    for d, pair in zip(tails, values, strict=True):
        strata[d].append(pair)
    integrated = {}
    for d, rows in strata.items():
        total = tuple(map(sum, zip(*rows, strict=True)))
        check(all(t % len(rows) == 0 for t in total), "Coefficient grid too coarse")
        integrated[d] = tuple(t // len(rows) for t in total)
    fast = values[0]
    half = tuple(t // 2 for t in fast)

    def corrected(target):
        return tuple(2 * v - h for v, h in zip(target, half, strict=True))

    return {
        "uniform": values * 2,
        "race": [fast] * 140,
        "paired": [half] * 70 + [corrected(v) for v in values],
        "audit": [half] * 70 + [corrected(integrated[d]) for d in tails],
    }


def laws():
    distributions = {m: Counter() for m in METHODS}
    for x, weight in cases():
        for method, points in atoms(x).items():
            for point in points:
                distributions[method][point] += weight
    check(all(sum(v.values()) == MASS for v in distributions.values()), "Bad total weight")
    return distributions


def convolve(previous, one):
    """Add an independent prompt. Multiplicities remain exact Python integers."""
    result = defaultdict(int)
    for (i, j), w in previous.items():
        for (x, y), v in one.items():
            result[i + x, j + y] += w * v
    return result


def bound(points, batch, *, adam=True):
    """Enclose the mean in integer ticks, rounding each endpoint outwards."""
    lower = upper = 0
    total = MASS**batch
    check(sum(points.values()) == total, "Convolution lost mass")
    denominator = DEN * batch * SCALE
    for (x, y), w in points.items():
        center = x * SCALE + y * ROOT
        lo = center + min(y, 0)
        hi = center + max(y, 0)
        if adam:
            lo *= EPS_INV
            hi *= EPS_INV
        d0 = denominator + abs(lo) if adam else denominator
        d1 = denominator + abs(hi) if adam else denominator
        lower += w * ((TICKS * lo) // d0)
        upper -= w * ((-TICKS * hi) // d1)
    return [lower // total, -((-upper) // total)]


def calculate():
    result = {}
    for method, unit in laws().items():
        raw = bound(unit, 1, adam=False)
        history = []
        values = {(0, 0): 1}
        for n in range(1, max(BATCHES) + 1):
            values = convolve(values, unit)
            if n in BATCHES:
                history.append(dict(batch=n, support=len(values), step=bound(values, n)))
        result[method] = dict(raw=raw, batches=history)
    # The mean identity holds exactly in both rational coordinates.
    totals = {
        name: tuple(sum(x[j] * w for x, w in one.items()) for j in (0, 1))
        for name, one in laws().items()
    }
    check(totals["uniform"] == totals["paired"] == totals["audit"], "Wrong mean")
    check(result["audit"]["raw"][0] > 0, "Expected positive raw ascent")
    check(result["uniform"]["batches"][-1]["step"][0] > 0, "Expected positive preselection")
    check(result["audit"]["batches"][-1]["step"][1] < 0, "Expected negative corrected step")
    return dict(
        probabilities_per_thousand=list(TYPES),
        inverse_epsilon=EPS_INV,
        ticks_per_unit=TICKS,
        methods=result,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    result = calculate()
    if args.check:
        check(read(args.check) == result, "Optimizer example differs")
    if args.write:
        dump(args.write, result)
    print("Expected raw ascent and first-step displacement per learning rate (B = 16)")
    for name, row in result["methods"].items():

        def fmt(pair):
            return "[" + ", ".join(f"{x / TICKS:+.10f}" for x in pair) + "]"

        print(f"{name:10}", fmt(row["raw"]), fmt(row["batches"][-1]["step"]))


if __name__ == "__main__":
    main()
