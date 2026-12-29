"""Independent finite-task audit. Exhaustively check all generated answers and splits."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from itertools import combinations
from pathlib import Path

from .tasks import SPLITS, load, task_for
from .trace import _score
from .wire import check, dump, read, sha


def shortest_arithmetic(operands):
    """Dynamic programming over subsets, independently of the program generator."""
    states = {1 << i: {x} for i, x in enumerate(operands)}
    best = {}
    for size in range(2, len(operands) + 1):
        for indices in combinations(range(len(operands)), size):
            mask = sum(1 << i for i in indices)
            values = set()
            for i in indices:
                b = operands[i]
                for a in states[mask ^ (1 << i)]:
                    values.update((a + b, a - b, a * b))
            for target in values:
                if 1 <= target <= 50:
                    best.setdefault(target, size)
            states[mask] = values
    return best


def routes(board, start):
    """Breadth-first grid distances using (row,column) coordinates."""
    distance = {start: 0}
    queue = deque([start])
    while queue:
        slot = queue.popleft()
        r, c = divmod(slot, 4)
        for u, v in ((r, c - 1), (r, c + 1), (r - 1, c), (r + 1, c)):
            pos = 4 * u + v
            if 0 <= u < 4 and 0 <= v < 4 and board[pos] != 1 and pos not in distance:
                distance[pos] = distance[slot] + 1
                queue.append(pos)
    return {k: d for k, d in distance.items() if 2 <= d <= 10}


def audit(root: Path):
    result = {}
    for name in ("grid", "arithmetic"):
        task = task_for(name)
        seen = set()
        result[name] = {}
        for split in SPLITS:
            data = load(root, task, split)
            groups = defaultdict(dict)
            levels = Counter()
            for x, y, level in zip(data.prompts, data.demos, data.level, strict=True):
                prompt = x.tolist()
                length, won = _score(task, prompt, y.tolist())
                check(
                    won and length == int(level) + int(name == "arithmetic"),
                    "Incorrect demonstration",
                )
                if name == "arithmetic":
                    key, label = tuple(prompt[:5]), prompt[5]
                    check(
                        len(set(key)) == 5
                        and min(key) >= 1
                        and max(key) <= 19
                        and tuple(sorted(key)) == key,
                        "Bad operands",
                    )
                else:
                    key = tuple(int(t == 1) for t in prompt)
                    label = prompt.index(2)
                    check(
                        3 <= sum(key) <= 6 and prompt.count(3) == 1 and set(prompt) <= {0, 1, 2, 3},
                        "Bad grid",
                    )
                    check(routes(key, label).get(prompt.index(3)) == level, "Not a shortest route")
                check(label not in groups[key], "Duplicate prompt key")
                groups[key][label] = int(level)
                levels[str(level)] += 1
            check(not (seen & groups.keys()), "Training or evaluation leakage")
            seen.update(groups)
            for key, labels in groups.items():
                if name == "arithmetic":
                    check(
                        shortest_arithmetic(key) == labels, "Missing target or suboptimal program"
                    )
                else:
                    valid_starts = {i for i in range(16) if not key[i] and routes(key, i)}
                    check(valid_starts == labels.keys(), "Missing or extra starting position")
            result[name][split] = dict(
                prompts=len(data),
                families=len(groups),
                by_level=dict(levels),
                sha256=sha(root / f"{name}-{split}.npz"),
            )
        if name == "arithmetic":
            check(seen == set(combinations(range(1, 20), 5)), "Missing operand families")
        else:
            # A layout with no legal two-step route cannot contribute a prompt.
            for k in range(3, 7):
                for walls in combinations(range(16), k):
                    board = tuple(int(i in walls) for i in range(16))
                    if board not in seen:
                        check(
                            not any(routes(board, i) for i in range(16) if not board[i]),
                            "Missing layout",
                        )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("--output", type=Path, default=Path("evidence/tasks.json"))
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    report = audit(args.data)
    if args.write:
        dump(args.output, report)
    else:
        check(report == read(args.output), "Task report differs")
    for name, splits in report.items():
        print(name, {k: s["prompts"] for k, s in splits.items()})
