"""Compare a full or partial refit with the published QA traces and evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..wire import check, read, sha
from . import archive, validate


def _first_difference(actual, reference):
    check(actual.keys() == reference.keys(), "Different training log fields")
    for i in range(len(reference["actions"])):
        for k in ("actions", *[name for name in actual if name != "actions"]):
            if not np.array_equal(actual[k][i], reference[k][i]):
                return f"update {i + 1}, field {k}"
    return "scheduler accounting, metadata or file encoding"


def fits(actual, reference, cfg, seeds, arms):
    check(set(seeds) <= set(cfg["seeds"]) and set(arms) <= set(cfg["arms"]), "Unknown arm or seed")
    check(
        seeds and arms and len(set(seeds)) == len(seeds) and len(set(arms)) == len(arms),
        "Invalid selection",
    )
    keys = [*archive.frozen(cfg)]
    for seed in seeds:
        for arm in arms:
            current = archive.get_fit(actual, cfg, seed, arm, with_weights=True)
            baseline = archive.get_fit(reference, cfg, seed, arm)
            name = f"{seed}-{arm}"
            file = Path("train") / (name + ".npz")
            traces = archive.arrays(actual / file)
            validate.replay(traces, seed, arm, cfg)
            if current != baseline:
                where = _first_difference(traces, archive.arrays(reference / file))
                raise ValueError(f"{name} differs at {where}")
            keys.extend(archive.key(seed, arm, b) for _, b in archive.endpoints([arm]))
    return keys


def _read_shard(directory, idx, number):
    path = directory / f"{number:04d}.npz"
    meta = read(path.with_suffix(".json"))
    check(
        meta["number"] == number
        and meta["design"] == archive.ident(idx)
        and meta["sha256"] == sha(path),
        "Shard receipt mismatch",
    )
    return archive.arrays(path)


def compare(actual, reference, cfg, seeds, arms, shards=None, fit_only=False):
    keys = fits(actual, reference, cfg, seeds, arms)
    summary = dict(
        fits=len(arms) * len(seeds),
        updates=len(arms) * len(seeds) * cfg["updates"],
        adapters=len(keys) - len(archive.frozen(cfg)),
    )
    if fit_only:
        return summary
    a, b = actual / "eval", reference / "eval"
    idx, orig = read(a / "index.json"), read(b / "index.json")
    for field in ("config", "bank", "questions", "panel", "shards", "constants"):
        check(idx[field] == orig[field], f"Evaluation {field} differs")
    check(
        idx["config"] == archive.ident(cfg)
        and idx["panel"] == sha(a / "panel.npz") == sha(b / "panel.npz"),
        "Different questions",
    )
    for name in keys:
        if name not in archive.frozen(cfg):
            check(idx["models"][name] == orig["models"][name], "Evaluation checkpoint differs")
    left, right = ([catalog["order"].index(name) for name in keys] for catalog in (idx, orig))
    available = archive.shards(cfg, idx["shards"])
    parts = available if shards is None else shards
    check(
        len(parts) > 0 and len(set(parts)) == len(parts) and set(parts) <= set(available),
        "Invalid shard selection",
    )
    n = 0
    for part in parts:
        x, y = _read_shard(a, idx, part), _read_shard(b, orig, part)
        check(x.keys() == y.keys(), "Missing evaluation field")
        for key in x:
            check(np.array_equal(x[key][left], y[key][right]), f"Shard {part} differs in {key}")
        n += x["flags"][left].size
    return dict(summary, shards=len(parts), settings=len(keys), answers=n)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actual", type=Path)
    parser.add_argument("--reference", type=Path, default=Path("evidence/qa"))
    parser.add_argument("--config", type=Path, default=Path("configs/qa.json"))
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--arms", nargs="+")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--shards", type=int, nargs="+")
    choice.add_argument("--fit-only", action="store_true")
    args = parser.parse_args()
    config = read(args.config)
    result = compare(
        args.actual,
        args.reference,
        config,
        args.seeds or config["seeds"],
        args.arms or config["arms"],
        args.shards,
        args.fit_only,
    )
    print("QA reproduction matched", result)
