"""Recompute the six planned intervals from scores.csv using only Python.

Use the individual integer counts, never the rounded percentages. This
checks pairing and interval arithmetic. Use make qa-verify to also check
the counts against the individual outcomes in the numeric evidence.
"""

import csv
import math
import statistics
import sys
from pathlib import Path

SEEDS = range(701, 721)
SAMPLES = 9889 * 4
CRITICAL = 2.9438951534415985  # t quantile at 1 - 0.05/12, 19 df
PAIRS = [("race", "uniform"), ("audit", "race"), ("audit", "uniform")]


def read_counts(rows):
    cells = {}
    for row in rows:
        arm = row["arm"]
        if arm not in {"uniform", "race", "audit"}:
            continue
        key = row["endpoint"], arm, int(row["seed"])
        hits = int(row["hits"])
        if key in cells or not 0 <= hits <= SAMPLES or int(row["samples"]) != SAMPLES:
            raise ValueError(f"Duplicate or invalid result for {key}")
        cells[key] = hits
    if len(cells) != 120:
        raise ValueError("Expected 3 rules × 2 budgets × 20 seeds")
    return cells


def estimates(cells):
    for budget in ("steps", "work"):
        for a, b in PAIRS:
            d = [100 * (cells[budget, a, s] - cells[budget, b, s]) / SAMPLES for s in SEEDS]
            mean = statistics.mean(d)
            half = CRITICAL * statistics.stdev(d) / math.sqrt(len(d))
            yield budget, a, b, mean, mean - half, mean + half


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("evidence/qa/scores.csv")
    with path.open(newline="") as f:
        counts = read_counts(csv.DictReader(f))
    print("Paired exact match differences in points, simultaneous 95% intervals")
    print("uniform = Preselect, steps = 192 updates, work = 23,700 token cap")
    for budget, a, b, mean, low, high in estimates(counts):
        print(f"{budget:5s}  {a:5s} - {b:7s}  {mean:+.3f}  [{low:+.3f}, {high:+.3f}]")
