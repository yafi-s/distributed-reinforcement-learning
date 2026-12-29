"""Cross target and prefix and calibrate one stop logit offset per trained pair.

The length fit can read only the old validation hazards. The second pass
binds a frozen fit to untouched test rows and the original policy digests.
See docs/stop-control.md.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .families import execute
from .report import interval
from .stopping import forced, integrate, terminations
from .tasks import Arithmetic, load
from .wire import check, dump, equivalent, read, sha, unpack

TEST = "arithmetic-test.npz"
VALID = "arithmetic-valid.npz"


def shift(h, offset):
    """Multiply stop odds by exp(offset) with both absorbing endpoints fixed."""
    h = np.asarray(h, dtype=np.float64)
    check(np.isfinite(offset) and abs(offset) <= 100, "Invalid log odds shift")
    check(((h >= 0) & (h <= 1)).all(), "Invalid stop probability")
    a = h * np.exp(offset)
    return a / ((1 - h) + a)


def mean_length(h):
    # At least three actions. Surviving each optional stop adds one action.
    h = np.asarray(h, dtype=np.float64)
    check(h.ndim == 2 and h.shape[1] == 3 and len(h), "Expected three optional stops")
    survival = 1.0 - h
    a, b, c = survival.T
    return float(3.0 + (a * (1 + b * (1 + c))).mean())


def calibrate(preselect, race, bracket, iterations):
    target = mean_length(shift(preselect, 0))
    lo, hi = -float(bracket), float(bracket)
    check(
        mean_length(shift(race, lo)) > target > mean_length(shift(race, hi)),
        "No unique bracketed calibration",
    )
    for _ in range(iterations):
        c = (lo + hi) / 2
        if mean_length(shift(race, c)) > target:
            lo = c
        else:
            hi = c
    c = (lo + hi) / 2
    error = abs(mean_length(shift(race, c)) - target)
    check(error < 1e-10, "Length match failed")
    return dict(offset=c, preselect=target, race=mean_length(race), residual=error)


def fit(archive, cfg, spec):
    records = {}
    for seed in spec["seeds"]:
        source = archive / "stopping" / f"{seed}.npz"
        with np.load(source, allow_pickle=False) as z:
            # No prompts, actions, solutions, levels or rewards enter this fit.
            h = z["hazard"]
            check(int(z["seed"]) == seed and h.shape[:2] == (2, 2), "Invalid fit bank")
            match = calibrate(h[0, 0], h[1, 1], cfg["bracket"], cfg["iterations"])
        records[str(seed)] = dict(source=sha(source), **match)
    return dict(config=cfg, seeds=records)


def pairs(data, cfg):
    """One pair per operand set and solution size. Each target has one row."""
    strata = defaultdict(list)
    rows = data.prompts
    for i in range(cfg["match_start"], len(rows)):
        d = int(data.level[i])
        if d in cfg["levels"]:
            strata[(*rows[i, :5], d)].append(i)
    rng = np.random.default_rng(cfg["match_seed"])
    selected = np.stack(
        [
            rng.choice(ids, size=2, replace=False)
            for _, ids in sorted(strata.items())
            if len(ids) >= 2
        ]
    )
    levels = data.level[selected[:, 0]]
    check((levels == data.level[selected[:, 1]]).all(), "Different solution sizes")
    check(
        (rows[selected[:, 0], :5] == rows[selected[:, 1], :5]).all()
        and (rows[selected[:, 0], 5] != rows[selected[:, 1], 5]).all(),
        "Unmatched operand sets or duplicate targets",
    )
    x = rows[selected[:, [0, 0, 1, 1]].reshape(-1)]
    y = data.demos[selected[:, [0, 1, 0, 1]].reshape(-1)]
    wins, length = execute("arithmetic", x, y)
    check((length == np.repeat(levels, 4) + 1).all(), "Demonstration length differs")
    check((wins.reshape(-1, 4) == [True, False, False, True]).all(), "Invalid crossed targets")
    return selected, levels, x, y


def log_odds(model, x, y):
    """Read the optional stop on a complete, teacher-forced history."""
    import torch

    from .decode import replay

    ids = replay(model.task, x, y).legal
    decision = np.flatnonzero(y == 0) % y.shape[1]
    check(len(decision) == len(x) and np.all((decision >= 2) & (decision <= 4)), "Invalid stop")
    out = np.empty(len(x), dtype=np.float32)
    with torch.inference_mode():
        for s in range(0, len(x), 256):
            group = slice(s, s + 256)
            logits = model.logits(
                torch.as_tensor(x[group]),
                torch.as_tensor(y[group], dtype=torch.long),
                torch.as_tensor(ids[group]),
            )
            idx = decision[group]
            z = logits[torch.arange(len(idx)), torch.as_tensor(idx)].double()
            out[group] = (z[:, 0] - torch.logsumexp(z[:, 1:], dim=-1)).numpy()
    check(np.isfinite(out).all(), "Degenerate log odds")
    return out.reshape(-1, 4)


def effects(logits):
    v = np.asarray(logits, dtype=np.float64)
    check(v.ndim == 2 and v.shape[1] == 4 and np.isfinite(v).all(), "Invalid crossed data")
    p = np.exp(-np.logaddexp(0, -v))
    return dict(
        average=float(v.mean()),
        match=float(v[:, [0, 3]].mean() - v[:, [1, 2]].mean()),
        correct=float(100 * p[:, [0, 3]].mean()),
        wrong=float(100 * p[:, [1, 2]].mean()),
    )


def _inputs(archive, cfg):
    digests = read(archive / "study/data.json")
    check(sha(archive / "stopping" / VALID) == digests[VALID], "Changed validation data")
    check(sha(archive / "families" / TEST) == digests[TEST], "Changed test data")
    valid = load(archive / "stopping", Arithmetic(), "valid")
    ids, levels, x, y = pairs(valid, cfg)
    n, start = cfg["test_size"], cfg["test_start"]
    test = load(archive / "families", Arithmetic(), "test").subset(slice(start, start + n))
    check(len(test) == n, "Missing test prompts")
    prompts = np.repeat(test.prompts, cfg["paths"], axis=0)
    return ids, levels, x, y, prompts, np.repeat(test.level, cfg["paths"])


def _policies(archive, cfg, spec, seed):
    record = unpack(archive / "study" / f"arithmetic-{seed}.json.gz")
    out = {}
    for arm in cfg["arms"]:
        steps = spec["tasks"]["arithmetic"]["warm"] if arm == "warm" else spec["steps"]
        file = f"step-{steps}.npz"
        out[Path("arithmetic") / str(seed) / arm / file] = json.loads(
            record[arm]["fit"]["finished.json"]
        )[file]
    return out


def _collect(job):
    from .model import configure
    from .records import load_policy

    root, archive, cfg, spec, seed = job
    configure(seed)
    folder = archive / "stop_control"
    dest = folder / f"{seed}.npz"
    if dest.exists():
        return seed
    ids, _, x, y, prompts, _ = _inputs(archive, cfg)
    refs = _policies(archive, cfg, spec, seed)
    check(all(sha(root / path) == h for path, h in refs.items()), "Changed policy")
    models = [load_policy(root / path).eval() for path in refs]
    odds = np.stack([log_odds(m, x, y) for m in models])
    tape = np.random.default_rng(seed + cfg["tape_offset"]).random((len(prompts), 5))
    actions, hazards = [], []
    for i in range(2):
        chunks = [
            forced(models[1:3], prompts[s : s + 256], tape[s : s + 256], i)
            for s in range(0, len(prompts), 256)
        ]
        actions.append(np.concatenate([a for a, _ in chunks]))
        hazards.append(np.concatenate([h[i] for _, h in chunks]))
    tmp = dest.with_suffix(".partial")
    with tmp.open("wb") as stream:
        np.savez_compressed(
            stream,
            seed=seed,
            models=list(refs.values()),
            fit=sha(folder / "fit.json"),
            ids=ids,
            odds=odds,
            actions=np.stack(actions),
            hazard=np.stack(hazards),
        )
    tmp.replace(dest)
    return seed


def _reduce(file, cfg, seed, models, signature, offset, inputs):
    ids, levels, _, _, prompts, sizes = inputs
    with np.load(file, allow_pickle=False) as z:
        check(
            int(z["seed"]) == seed
            and z["models"].tolist() == models
            and str(z["fit"]) == signature,
            "Policy, seed or offset source differs",
        )
        a, h, odds = z["actions"], z["hazard"], z["odds"]
        check(
            a.shape == (2, len(prompts), 5)
            and h.shape == (2, len(prompts), 3)
            and a.dtype == np.int8
            and h.dtype == np.float32
            and odds.dtype == np.float32
            and np.array_equal(z["ids"], ids)
            and odds.shape == (4, len(ids), 4),
            "Unexpected stopping record",
        )
    by_depth = {
        str(d): {arm: effects(odds[j, levels == d]) for j, arm in enumerate(cfg["arms"])}
        for d in cfg["levels"]
    }
    wins = [terminations(prompts, seq) for seq in a]
    rows = {
        "uniform": integrate(wins[0], h[0]),
        "race": integrate(wins[1], h[1]),
        "adjusted": integrate(wins[1], shift(h[1], offset)),
    }
    test = {}
    for group, mask in {
        "all": sizes > 0,
        "2": sizes == 2,
        "3": sizes == 3,
        "4+": sizes >= 4,
    }.items():
        test[group] = {
            arm: {key: float(value[mask].mean()) for key, value in data.items()}
            for arm, data in rows.items()
        }
    return dict(crossed=by_depth, test=test)


def _aggregate(records, area, contrasts):
    first = records[0][area]
    out = {}
    for label, sample in first.items():
        out[label] = {}
        for metric in next(iter(sample.values())):
            vals = {a: np.array([r[area][label][a][metric] for r in records]) for a in sample}
            out[label][metric] = dict(
                means={a: float(v.mean()) for a, v in vals.items()},
                differences={f"{i}-{j}": interval(vals[i] - vals[j]) for i, j in contrasts},
            )
    return out


def summarize(archive, cfg):
    spec = read(archive / "study/study.json")
    folder = archive / "stop_control"
    fitted = read(folder / "fit.json")
    check(equivalent(fitted, fit(archive, cfg, spec)), "Validation calibration changed")
    signature = sha(folder / "fit.json")
    inputs = _inputs(archive, cfg)
    records = {}
    for seed in spec["seeds"]:
        models = list(_policies(archive, cfg, spec, seed).values())
        records[str(seed)] = _reduce(
            folder / f"{seed}.npz",
            cfg,
            seed,
            models,
            signature,
            fitted["seeds"][str(seed)]["offset"],
            inputs,
        )
    rows = list(records.values())
    shifts = [f["offset"] for f in fitted["seeds"].values()]
    return dict(
        log_odds=4 * len(cfg["arms"]) * len(inputs[0]) * len(rows),
        paths=2 * len(inputs[4]) * len(rows),
        pairs={str(d): int((inputs[1] == d).sum()) for d in cfg["levels"]},
        offset=dict(mean=float(np.mean(shifts)), low=min(shifts), high=max(shifts)),
        crossed=_aggregate(rows, "crossed", [("race", "uniform")]),
        test=_aggregate(rows, "test", [("adjusted", "race"), ("adjusted", "uniform")]),
        seeds=records,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--config", type=Path, default=Path("configs/stop_control.json"))
    cli.add_argument("--root", type=Path, default=Path("runs/main"))
    cli.add_argument("--jobs", type=int, default=1)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--fit", action="store_true")
    mode.add_argument("--generate", action="store_true")
    args = cli.parse_args()
    cfg = read(args.config)
    folder = args.archive / "stop_control"
    spec = read(args.archive / "study/study.json")
    if args.fit:
        record = fit(args.archive, cfg, spec)
        folder.mkdir(exist_ok=True)
        path = folder / "fit.json"
        if path.exists():
            check(equivalent(record, read(path)), "Changed fit")
        else:
            dump(path, record)
        print("Frozen length-only fits", len(record["seeds"]), sha(path))
        return
    if args.generate:
        from .records import system

        check(
            equivalent(fit(args.archive, cfg, spec), read(folder / "fit.json")), "Need a frozen fit"
        )
        if not (folder / "system.json").exists():
            dump(folder / "system.json", system())
        jobs = [(args.root, args.archive, cfg, spec, s) for s in spec["seeds"]]
        with ProcessPoolExecutor(
            max_workers=args.jobs, mp_context=mp.get_context("spawn")
        ) as executor:
            for seed in executor.map(_collect, jobs):
                print("verified inputs and wrote", seed, flush=True)
    results = summarize(args.archive, cfg)
    if args.generate:
        dump(folder / "summary.json", results)
    else:
        check(equivalent(results, read(folder / "summary.json")), "Changed analysis")
    print(results["pairs"], results["offset"])
    print(results["test"]["all"])


if __name__ == "__main__":
    main()
