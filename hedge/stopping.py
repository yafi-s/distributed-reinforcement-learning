"""Swap the conditional stopping laws of two trained arithmetic policies.

The path sampler never uses the target to choose when to stop. The offline
reader executes the four possible terminations of each sampled path and
integrates the stop decisions out. See docs/stopping.md.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .families import execute
from .report import interval
from .tasks import Arithmetic, load
from .wire import check, dump, equivalent, read, sha, unpack

# Rows choose the conditional non-stop distribution. Columns choose the hazard.
CELLS = ("PP", "PR", "RP", "RR")
SPLIT = "arithmetic-valid.npz"


def forced(models, prompts, draws, source):
    """Use one model for content and read both hazards on the same path."""
    import torch

    from .decode import pick

    check(len(models) == 2 and source in (0, 1), "Expected a pair of source policies")
    check(all(isinstance(m.task, Arithmetic) for m in models), "Arithmetic models required")
    n = len(prompts)
    check(
        draws.shape == (n, 5) and ((draws >= 0) & (draws < 1)).all(),
        "Expected five uniforms per forced path",
    )
    hazard = np.empty((2, n, 3), dtype=np.float32)
    actions = np.empty((n, 5), dtype=np.int8)
    cache = [None, None]
    task = models[0].task
    state = task.initial(prompts)
    tokens = torch.from_numpy(prompts)
    with torch.inference_mode():
        for t in range(5):
            scores = []
            legal = torch.from_numpy(state[:, 0])
            for j, model in enumerate(models):
                logits, cache[j] = model.next(tokens, cache[j], legal)
                if t >= 2:
                    hazard[j, :, t - 2] = torch.softmax(logits.double(), dim=-1)[:, 0].numpy()
                scores.append(logits)
            # Normalize the allowed logits directly, even when h rounds to 1.
            choice = 1 + pick(scores[source][:, 1:], draws[:, t])
            actions[:, t] = choice
            task.advance(prompts, state, choice, t)
            tokens = torch.from_numpy(choice[:, None] + task.vocab)
    return actions, hazard


def terminations(prompts, actions):
    """Verify every allowed stopping prefix with the independent arithmetic engine."""
    n = len(prompts)
    check(actions.shape == (n, 5) and actions.dtype == np.int8, "Invalid forced path")
    out = np.empty((n, 4), dtype=bool)
    for t in range(2, 6):
        a = np.full((n, 6), -1, dtype=np.int8)
        a[:, :t], a[:, t] = actions[:, :t], 0
        out[:, t - 2], _ = execute("arithmetic", prompts, a)
    return out


def integrate(wins, hazard):
    """Return conditional success, length and failure after a correct prefix."""
    check(
        wins.ndim == 2 and wins.shape[1] == 4 and wins.dtype == bool,
        "Need four prefix outcomes per program",
    )
    h = np.asarray(hazard, dtype=np.float64)
    check(
        h.shape == (len(wins), 3) and ((h >= 0) & (h <= 1)).all(),
        "Invalid stopping probabilities",
    )
    # The last stop is mandatory. Work with the remaining probability mass
    # directly, without estimating any ratios on rare prefixes.
    risk = np.column_stack((np.ones(len(h)), (1 - h).cumprod(axis=1)))
    weight = risk.copy()
    weight[:, :3] *= h
    check(np.max(abs(weight.sum(1) - 1)) < 1e-12, "Incomplete stopping law")
    lost = np.logical_or.accumulate(wins, axis=1) & ~wins
    return {
        "success_pp": 100 * (wins * weight).sum(1),
        "actions": weight @ np.arange(3.0, 7.0),
        "missed_pp": 100 * (lost * weight).sum(1),
    }


def contrasts(y):
    pp, pr, rp, rr = (y[cell] for cell in CELLS)
    return {
        "gap": rr - pp,
        "content": ((rp - pp) + (rr - pr)) / 2,
        "stop": ((pr - pp) + (rr - rp)) / 2,
        "interaction": (rr - rp) - (pr - pp),
    }


def _examples(folder, cfg):
    check(cfg["split"] == "valid" and cfg["arms"] == ["uniform", "race"], "Wrong intervention")
    start = cfg["start"]
    data = load(folder, Arithmetic(), "valid").subset(slice(start, start + cfg["prompts"]))
    check(len(data) == cfg["prompts"] and cfg["paths"] > 0, "Incomplete prompt window")
    return np.repeat(data.prompts, cfg["paths"], axis=0), np.repeat(data.level, cfg["paths"])


def _files(root, cfg, steps, seed):
    return [root / "arithmetic" / str(seed) / a / f"step-{steps}.npz" for a in cfg["arms"]]


def _generate(job):
    from .model import configure
    from .records import load_policy

    root, folder, cfg, steps, seed = job
    configure(seed)
    dest = folder / f"{seed}.npz"
    if dest.exists():
        return seed
    prompts, _ = _examples(folder, cfg)
    paths = _files(root, cfg, steps, seed)
    models = [load_policy(path).eval() for path in paths]
    draws = np.random.default_rng(seed + cfg["tape_offset"]).random((len(prompts), 5))
    actions, hazards = [], []
    for i in range(2):
        chunks = [
            forced(models, prompts[s : s + 256], draws[s : s + 256], i)
            for s in range(0, len(prompts), 256)
        ]
        actions.append(np.concatenate([a for a, _ in chunks]))
        hazards.append(np.concatenate([h for _, h in chunks], axis=1))
    temp = dest.with_suffix(".partial")
    with temp.open("wb") as stream:
        np.savez_compressed(
            stream,
            actions=np.stack(actions),
            hazard=np.stack(hazards),
            models=[sha(path) for path in paths],
            split=sha(folder / SPLIT),
            seed=seed,
        )
    temp.replace(dest)
    return seed


def generate(root, archive, cfg, jobs):
    from .records import system

    spec = read(archive / "study/study.json")
    folder = archive / "stopping"
    folder.mkdir(exist_ok=True)
    check(read(root / "study.json") == spec, "Training design differs")
    if (folder / "config.json").exists():
        check(read(folder / "config.json") == cfg, "Stopping design changed")
    else:
        shutil.copyfile(root / "data" / SPLIT, folder / SPLIT)
        dump(folder / "system.json", system())
        dump(folder / "config.json", cfg)
    tasks = [(root, folder, cfg, spec["steps"], seed) for seed in spec["seeds"]]
    with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("spawn")) as ex:
        for seed in ex.map(_generate, tasks):
            print("integrated", seed, flush=True)


def _per_seed(folder, seed, expected, prompts, level, split):
    strata = {
        "all": np.ones(len(prompts), bool),
        "2": level == 2,
        "3": level == 3,
        "4+": level >= 4,
    }
    out = {label: {} for label in strata}
    n = len(prompts)
    with np.load(folder / f"{seed}.npz", allow_pickle=False) as data:
        actions, hazard = data["actions"], data["hazard"]
        check(
            actions.shape == (2, n, 5)
            and hazard.shape == (2, 2, n, 3)
            and hazard.dtype == np.float32
            and data["models"].tolist() == expected
            and str(data["split"]) == split
            and int(data["seed"]) == seed,
            "Wrong source, dimensions or precision",
        )
        for i in range(2):
            wins = terminations(prompts, actions[i])
            for j in range(2):
                cell = CELLS[2 * i + j]
                for measure, vals in integrate(wins, hazard[i, j]).items():
                    for label, mask in strata.items():
                        check(mask.any(), "Empty shortest-solution stratum")
                        out[label].setdefault(measure, {})[cell] = float(vals[mask].mean())
    return out


def summarize(archive, cfg):
    study = archive / "study"
    folder = archive / "stopping"
    spec = read(study / "study.json")
    split = read(study / "data.json")[SPLIT]
    check(sha(folder / SPLIT) == split and read(folder / "config.json") == cfg, "Wrong inputs")
    prompts, level = _examples(folder, cfg)
    rows = {}
    for seed in spec["seeds"]:
        record = unpack(study / f"arithmetic-{seed}.json.gz")
        expected = [
            json.loads(record[a]["fit"]["finished.json"])[f"step-{spec['steps']}.npz"]
            for a in cfg["arms"]
        ]
        rows[str(seed)] = _per_seed(folder, seed, expected, prompts, level, split)
    groups = {}
    for label, metrics in next(iter(rows.values())).items():
        groups[label] = {}
        for metric in metrics:
            estimates = [r[label][metric] for r in rows.values()]
            means = {c: float(np.mean([x[c] for x in estimates])) for c in CELLS}
            effects = [contrasts(x) for x in estimates]
            check(
                all(abs(x["gap"] - x["content"] - x["stop"]) < 1e-10 for x in effects),
                "Components do not sum to total change",
            )
            groups[label][metric] = {
                "cells": means,
                "differences": {k: interval([x[k] for x in effects]) for k in effects[0]},
            }
    return dict(paths=2 * len(rows) * len(prompts), groups=groups, seeds=rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--config", type=Path, default=Path("configs/stopping.json"))
    cli.add_argument("--generate", action="store_true")
    cli.add_argument("--root", type=Path, default=Path("runs/main"))
    cli.add_argument("--jobs", type=int, default=1)
    args = cli.parse_args()
    cfg = read(args.config)
    if args.generate:
        generate(args.root, args.archive, cfg, args.jobs)
    analysis = summarize(args.archive, cfg)
    dest = args.archive / "stopping/summary.json"
    if args.generate:
        dump(dest, analysis)
    else:
        check(equivalent(analysis, read(dest)), "Stopping analysis changed")
    print(analysis["paths"], "paths, two stopping laws")
    for name, stats in analysis["groups"]["all"].items():
        print(name, stats)


if __name__ == "__main__":
    main()
