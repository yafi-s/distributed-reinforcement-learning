"""Matched-deadline training on four live workers. See docs/wall.md."""

from __future__ import annotations

import argparse
import hashlib
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .bench import ARMS
from .estimator import Rule
from .report import interval
from .tasks import load, task_for
from .trace import check_group
from .wire import check, dump, equivalent, pack, read, sha, unpack


def schedule(cfg):
    """Even-order Williams square, independently relabeled in each block."""
    rng = np.random.default_rng(cfg["order_seed"])
    pairs = []
    seeds = cfg["seeds"]
    check(len(seeds) % 4 == 0 and len(set(seeds)) == len(seeds) > 0, "Need blocks of four seeds")
    for task in cfg["tasks"]:
        for i in range(0, len(seeds), 4):
            names = rng.permutation(ARMS).tolist()
            for seed, row in zip(seeds[i : i + 4], rng.permutation(4), strict=True):
                order = [names[(row + j) % 4] for j in (0, 1, 3, 2)]
                pairs.append((task, seed, order))
    for j in rng.permutation(len(pairs)):
        task, seed, order = pairs[j]
        for arm in order:
            yield task, seed, arm


def slow(seed, step, group, probability):
    rng = np.random.default_rng([seed, step, group, 9021])
    return int(rng.integers(8)) if rng.random() < probability else -1


def settings(cfg, task, seed, arm, lr, tuning):
    return dict(
        task=task,
        arm=arm,
        rule=asdict(Rule("uniform" if arm == "replica" else arm)),
        seed=cfg["train_seed_offset"] + seed,
        eval_seed=cfg["test_seed_offset"] + seed,
        workers=cfg["workers"],
        batch=cfg["batch"],
        lr=lr,
        delay_us=tuning["delay"],
        stall_us=tuning["stall"],
        probability=cfg["stall_probability"],
        budget_ns=round(cfg["seconds"] * 1e9),
    )


def _state_hash(weights):
    """Fixed parameter order, names and raw CPU data. Used only within this trial."""
    h = hashlib.sha256()
    for key, value in weights.items():
        h.update(key.encode())
        h.update(value.detach().numpy().data)
    return h.hexdigest()


def timed(model, training, cfg):
    from .live import live_step
    from .runtime import Fault, LocalPool
    from .train import optimizer

    seed = cfg["seed"]
    optim = optimizer(model, cfg["lr"])
    rule = Rule(**cfg["rule"])

    def fault(q):
        return Fault(cfg["stall_us"], slow(seed, q.version, q.group, cfg["probability"]))

    records = []
    latest = None
    with LocalPool(model, cfg["workers"]) as pool:
        start = time.monotonic_ns()
        while True:
            i = len(records)
            rng = np.random.default_rng([seed, i, 822])
            indices = rng.integers(len(training), size=cfg["batch"])
            row = live_step(
                pool,
                optim,
                rule,
                training.prompts[indices],
                seed,
                i,
                replica=cfg["arm"] == "replica",
                delay=cfg["delay_us"],
                faults=fault,
            )
            state = {k: v.clone() for k, v in model.state_dict().items()}
            row["state"] = _state_hash(state)
            row["elapsed_ns"] = time.monotonic_ns() - start
            records.append(row)
            if row["elapsed_ns"] > cfg["budget_ns"]:
                break
            latest = state
    check(latest is not None, "No complete update within time budget")
    model.load_state_dict(latest)
    check(_state_hash(model.state_dict()) == records[-2]["state"], "Failed to restore snapshot")
    return records


def _name(task, seed, arm):
    return f"{task}-{seed}-{arm}.json.gz"


def measure(root, path, latency, cfg):
    from .decode import evaluate
    from .model import configure
    from .records import load_policy, system

    path.mkdir(parents=True, exist_ok=True)
    spec = read(root / "study.json")
    configure(cfg["order_seed"])
    for file, data in [("config", cfg), ("study", spec)]:
        name = path / f"{file}.json"
        if name.exists():
            check(read(name) == data, "Existing deadline configuration differs")
        else:
            dump(name, data)
    index = {}
    for order, (task, seed, arm) in enumerate(schedule(cfg)):
        file = _name(task, seed, arm)
        params = spec["tasks"][task]
        policy = root / task / str(seed) / "warm" / f"step-{params['warm']}.npz"
        timing = read(latency / f"{task}-calibration.json")["tuning"]
        current = settings(cfg, task, seed, arm, params["lr"], timing)
        data = {split: sha(root / "data" / f"{task}-{split}.npz") for split in ("train", "test")}
        metadata = dict(order=order, settings=current, initial=sha(policy), data=data)
        dest = path / file
        if dest.exists():
            stored = unpack(dest)
            check(stored["metadata"] == metadata, "Inputs changed between runs")
        else:
            configure(current["seed"])
            model = load_policy(policy)
            train = load(root / "data", model.task, "train")
            lo = cfg["test_start"]
            test = load(root / "data", model.task, "test", lo + cfg["test"]).subset(slice(lo, None))
            check(len(test) == cfg["test"], "Insufficient test prompts")
            rows = timed(model, train, current)
            result = dict(
                step=len(rows) - 1,
                state=_state_hash(model.state_dict()),
                sampled=evaluate(model, test, samples=cfg["samples"], seed=current["eval_seed"]),
                greedy=evaluate(model, test),
            )
            pack(dest, dict(metadata=metadata, env=system(), rows=rows, result=result))
            print(order, file, result["step"], result["sampled"]["success"], flush=True)
        index[file] = sha(dest)
    dump(path / "index.json", index)


def _audit_run(record, cfg, current):
    """Verify masks, stalls, update numbers and crossing. Never import the learner."""
    rows, result = record["rows"], record["result"]
    task = task_for(current["task"])
    cutoff = current["budget_ns"]
    check(len(rows) >= 2 and len(rows) - 1 == result["step"], "Expected exactly one overrun")
    check(result["state"] == rows[-2]["state"], "Scored the wrong checkpoint")
    elapsed = 0
    charged = Counter()
    for i, row in enumerate(rows):
        check(row["step"] == i + 1 and len(row["groups"]) == cfg["batch"], "Missing prompts")
        check(elapsed < row["elapsed_ns"], "Nonmonotone clock")
        check(
            0 <= row["collect_s"] + row["update_s"] <= (row["elapsed_ns"] - elapsed) / 1e9 + 1e-6,
            "Inconsistent observation window",
        )
        elapsed = row["elapsed_ns"]
        check((elapsed > cutoff) == (i == len(rows) - 1), "Incorrect step boundary")
        check(len(row["state"]) == 64 and np.isfinite(row["grad_norm"]), "Invalid learner record")
        counts = Counter()
        for j, group in enumerate(row["groups"]):
            counts.update(check_group(group, current, task, i, j))
            slot = slow(current["seed"], i, j, current["probability"])
            for event in group["events"]:
                if event["event"] == "send":
                    delayed = tuple(event["id"][2:4]) == (slot, 0)
                    check(
                        event["pause_us"] == (current["stall_us"] if delayed else 0),
                        "Unexpected treatment assignment",
                    )
        check(
            counts["accepted"] == row["observed_count"] and counts["wins"] == row["observed_wins"],
            "Observation mismatch",
        )
        check(not counts["disconnect"] and not counts["timeout"], "Unexpected worker failure")
        if elapsed <= cutoff:
            charged.update(counts)
    for metric, repeats in (("greedy", 1), ("sampled", cfg["samples"])):
        score = result[metric]
        by_level = np.array(list(score["by_level"].values()))
        check(
            score["total"] == cfg["test"] * repeats
            and by_level.sum(0).tolist() == [score["correct"], score["total"]]
            and np.all((by_level[:, 0] >= 0) & (by_level[:, 0] <= by_level[:, 1]))
            and score["success"] == score["correct"] / score["total"],
            "Incorrect score reduction",
        )
    return dict(
        steps=result["step"],
        sampled_pct=100 * result["sampled"]["success"],
        greedy_pct=100 * result["greedy"]["success"],
        tokens=charged["tokens"],
        retained=charged["retained_tokens"],
        overrun_tokens=counts["tokens"],
        overrun_ms=(rows[-1]["elapsed_ns"] - cutoff) / 1e6,
        slack_ms=(cutoff - rows[-2]["elapsed_ns"]) / 1e6,
        replicas=charged["replicas"],
    )


def summarize(path, latency):
    cfg = read(path / "config.json")
    spec = read(path / "study.json")
    index = read(path / "index.json")
    data = {}
    states = {}
    sources = {}
    times = {task: read(latency / f"{task}-calibration.json")["tuning"] for task in cfg["tasks"]}
    results = []
    common = 0
    for i, (task, seed, arm) in enumerate(schedule(cfg)):
        name = _name(task, seed, arm)
        check(index[name] == sha(path / name), "Damaged deadline trace")
        trial = unpack(path / name)
        meta = trial["metadata"]
        src = dict(initial=meta["initial"], data=meta["data"])
        key = f"{task}-{seed}"
        check(sources.setdefault(key, src) == src, "Mismatched training inputs")
        current = settings(cfg, task, seed, arm, spec["tasks"][task]["lr"], times[task])
        check(meta["order"] == i and meta["settings"] == current, "Different design")
        row = _audit_run(trial, cfg, current)
        data[task, seed, arm] = row
        states[task, seed, arm] = [x["state"] for x in trial["rows"]]
        results.append(dict(task=task, seed=seed, arm=arm, **row))
    check(len(data) == len(index), "Unexpected trial count")
    table = {}
    for task in cfg["tasks"]:
        table[task] = {}
        for seed in cfg["seeds"]:
            a, b = (states[task, seed, arm] for arm in ("uniform", "replica"))
            k = min(len(a), len(b))
            check(a[:k] == b[:k], "A timed replica changed a shared update")
            common += k
        for arm in ARMS:
            keys = data[task, cfg["seeds"][0], arm].keys()
            table[task][arm] = {
                key: interval([data[task, s, arm][key] for s in cfg["seeds"]]) for key in keys
            }
            table[task][arm]["paired"] = {
                key: interval(
                    [data[task, s, arm][key] - data[task, s, "uniform"][key] for s in cfg["seeds"]]
                )
                for key in ("steps", "sampled_pct", "tokens")
            }
    return dict(results=results, inputs=sources, table=table, matched_including_overrun=common)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path)
    cli.add_argument("--root", type=Path, default=Path("runs/main"))
    cli.add_argument("--config", type=Path, default=Path("configs/wall.json"))
    cli.add_argument("--latency", type=Path, default=Path("evidence/latency"))
    cli.add_argument("--measure", action="store_true")
    args = cli.parse_args()
    if args.measure:
        measure(args.root, args.path, args.latency, read(args.config))
    summary = summarize(args.path, args.latency)
    target = args.path / "summary.json"
    if args.measure:
        dump(target, summary)
    else:
        check(equivalent(read(target), summary), "Wall study summary differs")
    print(len(summary["results"]), "runs,", summary["matched_including_overrun"], "shared updates")
