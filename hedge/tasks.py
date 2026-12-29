"""Two finite, verifiable environments. A row is a prompt, never a completion.

All state changes are vectorized over independent rows. The network only sees
the prompt and the actions it has produced, not the state of the verifier.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

SPLITS = ("train", "valid", "test")
DATA_SEED = 72533


@dataclass(frozen=True)
class Examples:
    prompts: np.ndarray  # [prompt, tokens]
    demos: np.ndarray  # [prompt, time], -1 marks padding
    level: np.ndarray  # shortest solution length

    def __len__(self) -> int:
        return len(self.prompts)

    def subset(self, indices: np.ndarray | slice) -> Examples:
        return Examples(self.prompts[indices], self.demos[indices], self.level[indices])


class Arithmetic:
    """Choose a left-to-right expression over a subset of five integers.

    Action 0 stops. Actions 1..5 select the first operand. The remaining
    actions select (operator, unused operand). Min two operands. No additional
    information about arithmetic validity is given by the grammar.
    """

    name = "arithmetic"
    prompt_size, horizon, vocab, actions = 6, 6, 51, 21

    def __init__(self) -> None:
        masks = np.zeros((32, self.actions), dtype=bool)
        masks[0, 1:6] = True
        for bits in range(1, 32):
            masks[bits, 0] = bits.bit_count() >= 2
            for action in range(6, self.actions):
                masks[bits, action] = (bits & (1 << ((action - 1) % 5))) == 0
        self.legal = masks

    @staticmethod
    def initial(prompts: np.ndarray) -> np.ndarray:
        # Bits used, running total.
        return np.zeros((len(prompts), 2), dtype=np.int64)

    @staticmethod
    def advance(prompts: np.ndarray, state: np.ndarray, action: np.ndarray, step: int):
        used, value = state.T
        slot = (action - 1) % 5
        other = prompts[np.arange(len(action)), slot]
        new = np.choose(
            (action - 1).clip(min=0) // 5, [other, value + other, value - other, value * other]
        )
        stop = action == 0
        reward = stop & (value == prompts[:, -1])
        state[:, 1] = np.where(stop, value, new)
        state[:, 0] |= np.where(stop, 0, 1 << slot)
        return stop, reward

    @staticmethod
    def build() -> dict[str, Examples]:
        """Exact search. Split by operand set before considering any target."""
        rng = np.random.default_rng(DATA_SEED)
        sets = np.asarray(list(combinations(range(1, 20), 5)), dtype=np.int32)
        rng.shuffle(sets)
        # Lexicographic first among shortest solutions. Vectorize across
        # operand sets. Values fit int32 even if all five numbers are multiplied.
        programs = np.full((len(sets), 51, 6), -1, np.int8)
        level = np.full((len(sets), 51), 6, np.int8)
        row_ids = np.arange(len(sets))

        def visit(prefix, free, value):
            depth = len(prefix)
            if depth >= 2:
                keep = (value > 0) & (value <= 50)
                rows, targets = row_ids[keep], value[keep]
                better = level[rows, targets] > depth
                r, t = rows[better], targets[better]
                if len(r):
                    level[r, t] = depth
                    programs[r, t] = prefix + (0,) + (-1,) * (5 - depth)
            for op, fn in enumerate([np.add, np.subtract, np.multiply], 1):
                for j in free:
                    visit(
                        prefix + (1 + op * 5 + j,),
                        tuple(i for i in free if i != j),
                        fn(value, sets[:, j]),
                    )

        for j in range(5):
            visit((j + 1,), tuple(i for i in range(5) if i != j), sets[:, j])

        out = {}
        for split, rows in zip(SPLITS, np.split(np.arange(len(sets)), [9600, 10600]), strict=True):
            i, t = np.nonzero(level[rows] <= 5)
            idx = rows[i]
            order = rng.permutation(len(idx))
            out[split] = Examples(
                np.column_stack([sets[idx], t]).astype(np.int64),
                programs[idx, t],
                level[idx, t],
            ).subset(order)
        return out


class Grid:
    """A 4x4 deterministic maze. Goal, wall or boundary ends the episode."""

    name = "grid"
    prompt_size, horizon, vocab, actions = 16, 10, 4, 4
    # Terrain codes: floor 0, wall 1, start 2, goal 3.
    # Actions: north, east, south, west.
    moves = np.array([-4, 1, 4, -1])

    def __init__(self) -> None:
        self.legal = np.ones((16, self.actions), dtype=bool)

    @staticmethod
    def initial(prompts: np.ndarray) -> np.ndarray:
        return (prompts == 2).argmax(1)[:, None]

    @staticmethod
    def advance(prompts: np.ndarray, state: np.ndarray, action: np.ndarray, step: int):
        old = state[:, 0]
        new = old + Grid.moves[action]
        edge = (new < 0) | (new > 15) | (np.abs(new % 4 - old % 4) > 1)
        terrain = prompts[np.arange(len(new)), new.clip(0, 15)]
        reward = ~edge & (terrain == 3)
        done = edge | (terrain == 1) | reward | (step + 1 == Grid.horizon)
        state[:, 0] = np.where(done, old, new)
        return done, reward

    @staticmethod
    def build() -> dict[str, Examples]:
        """Split by layout, hold start/goal variants of a layout together."""
        rng = np.random.default_rng(DATA_SEED + 1)
        walls = np.array([i for i in range(1 << 16) if 3 <= i.bit_count() <= 6])
        rng.shuffle(walls)
        out = {}
        for split, layouts in zip(SPLITS, np.split(walls, [12500, 14000]), strict=True):
            boards, demos, levels = [], [], []
            for wall in layouts:
                board = [int(wall >> i & 1) for i in range(16)]
                adj = {
                    i: [
                        (a, j)
                        for a, d in enumerate((-4, 1, 4, -1))
                        if 0 <= (j := i + d) < 16 and not board[j] and abs(j % 4 - i % 4) <= 1
                    ]
                    for i in range(16)
                    if not board[i]
                }
                # For each start, one uniformly chosen reachable goal at distance >= 2.
                for start in adj:
                    paths = {start: ()}
                    frontier = [start]
                    for i in frontier:
                        for a, j in adj[i]:
                            if j not in paths:
                                paths[j] = paths[i] + (a,)
                                frontier.append(j)
                    possible = [i for i, p in paths.items() if 2 <= len(p) <= Grid.horizon]
                    if not possible:
                        continue
                    goal = possible[int(rng.integers(len(possible)))]
                    path = paths[goal]
                    prompt = board.copy()
                    prompt[start], prompt[goal] = 2, 3
                    boards.append(prompt)
                    demos.append(path + (-1,) * (Grid.horizon - len(path)))
                    levels.append(len(path))
            out[split] = Examples(
                np.array(boards, dtype=np.int64),
                np.array(demos, dtype=np.int8),
                np.array(levels, dtype=np.int8),
            ).subset(rng.permutation(len(boards)))
        return out


Task = Grid | Arithmetic


def task_for(name: str) -> Task:
    return {"grid": Grid, "arithmetic": Arithmetic}[name]()


def load(root: Path, task: Task, split: str, limit: int | None = None) -> Examples:
    if split not in SPLITS:
        raise ValueError(split)
    with np.load(root / f"{task.name}-{split}.npz", allow_pickle=False) as data:
        return Examples(*(data[key][:limit] for key in ("prompts", "demos", "level")))


def prepare(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for task in (Arithmetic(), Grid()):
        for split, data in task.build().items():
            print(task.name, split, len(data), np.bincount(data.level), flush=True)
            np.savez_compressed(root / f"{task.name}-{split}.npz", **vars(data))


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description="Create both deterministic datasets")
    cli.add_argument("out", type=Path, nargs="?", default=Path("runs/data"))
    prepare(cli.parse_args().out)
