"""One trained grid policy, all 6,553 paths, two opposing ascent directions.

Run from the checkout. This example deliberately does not use the prefix tree,
incremental decoder, shared attention cache, grid simulator or quadrature code.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from hedge.blocks import cutoff
from hedge.model import configure
from hedge.records import load_policy
from hedge.wire import check, dump, read, sha

ROOT = Path(__file__).resolve().parents[1]
DIRECTIONS = ("preselect", "race")


def paths(board):
    """Depth-first traversal. Stop on a wall, boundary, goal or tenth action."""
    check(len(board) == 16 and board.count(2) == board.count(3) == 1, "Bad grid")
    steps = ((-1, 0), (0, 1), (1, 0), (0, -1))

    def walk(row, col, history):
        for action, (dr, dc) in enumerate(steps):
            r, c = row + dr, col + dc
            cell = board[4 * r + c] if 0 <= r < 4 and 0 <= c < 4 else 1
            answer = (*history, action)
            if cell in (1, 3) or len(answer) == 10:
                yield answer, int(cell == 3)
            else:
                yield from walk(r, c, answer)

    return walk(*divmod(board.index(2), 4), ())


class CompletePaths:
    def __init__(self, board, chunk):
        outcomes, y = zip(*paths(board), strict=True)
        self.x = torch.tensor(board)
        self.chunk = chunk
        self.action = torch.tensor([seq + (-1,) * (10 - len(seq)) for seq in outcomes])
        self.bins = (np.array([len(a) - 1 for a in outcomes]), np.array(y))
        self.moves = self.action[:, 0].numpy()

    def batches(self, model):
        # Grid has four valid actions everywhere, including at walls. A bad move
        # ends the episode. The legality index therefore has no effect on logits.
        check(bool(model.mask.all()), "This traversal requires an unmasked grid")
        for start in range(0, len(self.action), self.chunk):
            sl = slice(start, start + self.chunk)
            ids = self.action[sl]
            x = self.x.expand(len(ids), -1)
            yield sl, model(x, ids, torch.zeros_like(ids)).exp()

    @torch.no_grad()
    def measure(self, model):
        p = torch.cat([values for _, values in self.batches(model)]).numpy()
        check(abs(p.sum() - 1) < 1e-11 and (p >= 0).all(), "Incomplete probability mass")
        joint = np.zeros((10, 2))
        np.add.at(joint, self.bins, p)
        first = np.bincount(self.moves, weights=p, minlength=4)
        return dict(joint=joint.tolist(), first=first.tolist(), success=float(joint[:, 1].sum()))

    def derivatives(self, model, race):
        # Differentiate q directly. The expected Preselect update is a strictly
        # positive multiple of this derivative for a mixed population.
        weights = torch.from_numpy(np.stack([self.bins[1], race[self.bins]]))
        parameters = tuple(model.parameters())
        result = torch.zeros((2, sum(p.numel() for p in parameters)), dtype=torch.double)
        for sl, prob in self.batches(model):
            for j, objective in enumerate(weights[:, sl] @ prob):
                values = torch.autograd.grad(objective, parameters, retain_graph=(j == 0))
                result[j] += torch.cat([v.flatten() for v in values])
        return result


def displace(model, origin, displacement):
    with torch.no_grad():
        point = origin + displacement
        for p, part in zip(
            model.parameters(), point.split([q.numel() for q in model.parameters()]), strict=True
        ):
            p.copy_(part.view_as(p))


def calculate(
    cfg, verbose=False, *, records=ROOT / "evidence", model_path=ROOT / "examples/grid-101.npz"
):
    configure(101)
    ref = cfg["selected"]
    name = f"{ref['task']}-{ref['seed']}-{ref['arm']}.npz"
    base = model_path
    model = load_policy(base).double().eval()
    with np.load(records / "population" / name, allow_pickle=False) as bank:
        index = ref["row"] - read(ROOT / "configs/population.json")["validation_start"]
        check(str(bank["sha256"]) == sha(base), "Different model")
        board = bank["prompts"][index].tolist()
    options = CompletePaths(board, cfg["chunk"])
    before = options.measure(model)
    joint = np.array(before["joint"])
    race, law = cutoff(joint)
    derivative = options.derivatives(model, race)
    gram = (derivative @ derivative.T).tolist()
    normalized = derivative / derivative.norm(dim=1, keepdim=True)
    theta = torch.cat([p.detach().flatten() for p in model.parameters()])
    if verbose:
        print("Base evaluated. Gram of success derivative and Race", gram, flush=True)
    runs = {}
    for name, direction in zip(DIRECTIONS, normalized, strict=True):
        trials = []
        for distance in cfg["step_sizes"]:
            if distance == 0:
                point = before
            else:
                displace(model, theta, direction * distance)
                point = options.measure(model)
            trials.append(dict(distance=distance, **point))
            if verbose:
                print(name, distance, point["success"], flush=True)
        runs[name] = trials
    return dict(
        selected=ref,
        model=sha(base),
        board=board,
        paths=len(options.action),
        winning=int(options.bins[1].sum()),
        before=before,
        gram=gram,
        race=race.tolist(),
        retained=law.tolist(),
        curves=runs,
    )


def describe(data):
    g = np.array(data["gram"])
    text = "".join(".#SG"[v] for v in data["board"])
    print(f"Seed 101, validation row 2098. {data['paths']:,} terminal paths.\n")
    for i in range(0, 16, 4):
        print("  " + " ".join(text[i : i + 4]))
    print("\nS = start, G = goal, # = wall. Every path is scored in float64.")
    print(
        "Cosine of the success derivative and expected Race gradient",
        f"{g[0, 1] / np.sqrt(g[0, 0] * g[1, 1]):+.6f}",
    )
    print("\nDistance     Preselect      Race     (single-draw success)")
    for a, b in zip(*[data["curves"][m] for m in DIRECTIONS], strict=True):
        print(f"{a['distance']:+.4f}{a['success']:14.5%}{b['success']:12.5%}")
    print("\nEach step starts at the original policy and follows a unit vector.")
    print("Positive distance follows the expected raw update. No optimizer is involved.")
    print("This example was selected after measuring the validation bank.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=ROOT / "evidence")
    parser.add_argument("--model", type=Path, default=ROOT / "examples/grid-101.npz")
    parser.add_argument("--write", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = calculate(
        read(ROOT / "configs/reversals.json"),
        verbose=bool(args.write) and not args.json,
        records=args.records,
        model_path=args.model,
    )
    if args.write:
        dump(args.write, result)
    else:
        known = read(args.records / "reversal.json")
        for name in ("paths", "winning", "model", "board", "selected"):
            check(result[name] == known[name], "Different board, path set or model")
        for key in ("gram", "race", "retained"):
            np.testing.assert_allclose(result[key], known[key], atol=1e-10, rtol=1e-8)
        for m in DIRECTIONS:
            a, b = result["curves"][m], known["curves"][m]
            for v, w in zip(a, b, strict=True):
                np.testing.assert_allclose(v["joint"], w["joint"], atol=1e-11, rtol=1e-8)
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        describe(result)
