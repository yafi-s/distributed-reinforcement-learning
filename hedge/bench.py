"""Interleaved, fixed-capacity benchmark of real CPU rollouts. See docs/latency.md."""

from __future__ import annotations

import argparse
import itertools
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .estimator import Rule
from .tasks import load, task_for
from .trace import check_group
from .wire import check, dump, equivalent, pack, read, sha, unpack

SCENARIOS = ("healthy", "first", "shared")
ARMS = ("uniform", "replica", "race", "audit")
CELLS = list(itertools.product(SCENARIOS, ARMS))


def assignment(seed, group, probability):
    """Independent of planned slots, random tapes and the continuation coin."""
    rng = np.random.default_rng([seed, group, 91])
    slot = int(rng.integers(8)) if rng.random() < probability else -1
    return slot, [CELLS[i] for i in rng.permutation(len(CELLS))]


def calibrated(times, cfg):
    mid = float(np.median(times))
    return {k: max(1, round(mid * cfg[k + "_factor"])) for k in ("delay", "stall")}


def collect_cell(pool, req, arm, scenario, times, slot):
    from .runtime import Fault

    rule = Rule("uniform" if arm == "replica" else arm)
    fault = Fault(
        times["stall"] if scenario != "healthy" else 0, slot, shared_delay=scenario == "shared"
    )
    start = time.monotonic_ns() // 1000
    y = pool.collect(req, rule, replica=arm == "replica", hedge_us=times["delay"], fault=fault)
    elapsed = time.monotonic_ns() // 1000 - start
    return dict(
        y.record,
        elapsed_us=elapsed,
        arm=arm,
        scenario=scenario,
        prompt=req.prompt.tolist(),
        actions=y.completed.actions.tolist(),
        rewards=y.completed.rewards.tolist(),
        weights=y.weights.tolist(),
    )


def measure(root: Path, path: Path, cfg):
    from .model import configure
    from .records import load_policy, system
    from .runtime import LocalPool, Request

    path.mkdir(parents=True, exist_ok=True)
    configure(cfg["seed"])
    spec = read(root / "study.json")
    dump(path / "config.json", cfg)
    info = system()
    proc = Path("/proc/cpuinfo")
    if proc.exists():
        info["cpu"] = next(
            (
                x.partition(":")[2].strip()
                for x in proc.read_text().splitlines()
                if x.startswith("model name")
            ),
            None,
        )
    quota = Path("/sys/fs/cgroup/cpu.max")
    if quota.exists():
        info["cpu_max"] = quota.read_text().strip()
    dump(path / "system.json", info)
    index = {}
    for j, task in enumerate(cfg["tasks"]):
        warm = spec["tasks"][task]["warm"]
        policy = root / task / str(cfg["checkpoint_seed"]) / "warm" / f"step-{warm}.npz"
        model = load_policy(policy)
        data = load(root / "data", model.task, "valid")
        lead = cfg["warmup"] + cfg["calibration"]
        lo = cfg["start"] - lead
        hi = cfg["start"] + cfg["prompts"]
        check(lo >= 0 and hi <= len(data), "Insufficient validation prompts")
        seed = cfg["seed"] + j
        with LocalPool(model, cfg["workers"]) as pool:
            calibration = []
            for group, x in enumerate(data.prompts[lo : cfg["start"]]):
                req = Request.generate(model, x, seed, 0, group, Rule("uniform"))
                calibration.append(pool.collect(req, Rule("uniform")).record["barrier_us"])
            tuning = calibrated(calibration[cfg["warmup"] :], cfg)
            print(task, tuning, flush=True)
            filename = f"{task}-calibration.json"
            dump(
                path / filename,
                dict(
                    tuning=tuning,
                    measurements_us=calibration,
                    model=sha(policy),
                    validation=sha(root / "data" / f"{task}-valid.npz"),
                ),
            )
            index[filename] = sha(path / filename)
            for i in range(0, cfg["prompts"], cfg["chunk"]):
                chunk = []
                begin = cfg["start"] + i
                for t, x in enumerate(data.prompts[begin : min(hi, begin + cfg["chunk"])]):
                    group = lead + i + t
                    req = Request.generate(model, x, seed, 0, group, Rule("uniform"))
                    slot, order = assignment(seed, group, cfg["stall_probability"])
                    chunk.append(
                        [collect_cell(pool, req, arm, sc, tuning, slot) for sc, arm in order]
                    )
                filename = f"{task}-{i:05d}.json.gz"
                index[filename] = pack(path / filename, dict(start=i, groups=chunk))
                print(task, i + len(chunk), "paired prompts", flush=True)
    dump(path / "index.json", index)


def _metrics(row, events):
    n = len(row["accepted"])
    return dict(
        latency_ms=row["elapsed_us"] / 1000,
        barrier_ms=row["barrier_us"] / 1000,
        tokens=events["tokens"],
        dropped_tokens=events["tokens"] - events["retained_tokens"],
        attempts=events["send"],
        cancels=events["cancel"],
        cancelled=events["cancelled"],
        replicas=events["replicas"],
        retained=n,
        same_group=int(sorted(row["planned"]) == row["accepted"]),
        correct=events["wins"] / n,
        mixed=int(0 < events["wins"] < n),
    )


def paired_bootstrap(reference, candidate, *, block, draws, seed):
    """Two paired relative changes. Keep entire contiguous prompt blocks intact."""
    n = len(reference)
    check(
        candidate.shape == reference.shape == (n, 2) and n % block == 0,
        "Expected equal, whole blocks",
    )
    check(
        np.isfinite(reference).all()
        and np.isfinite(candidate).all()
        and reference.min() > 0
        and candidate.min() > 0,
        "Nonpositive or nonfinite benchmark measurement",
    )
    rng = np.random.default_rng(seed)
    a = np.stack([reference, candidate], axis=-1)

    def changes(values):
        # Shape (draw, prompt, quantity, policy)
        tail = np.percentile(values[:, :, 0], 95, axis=1)
        work = values[:, :, 1].mean(axis=1)
        return np.column_stack([100 * (x[:, 1] / x[:, 0] - 1) for x in (tail, work)])

    estimate = changes(a[None])[0]
    reps = []
    for first in range(0, draws, 64):
        chosen = rng.integers(n // block, size=(min(64, draws - first), n // block))
        idx = (block * chosen[:, :, None] + np.arange(block)).reshape(len(chosen), n)
        reps.append(changes(a[idx]))
    lo, hi = np.percentile(np.concatenate(reps), [2.5, 97.5], axis=0)
    return {
        key: dict(estimate=float(estimate[i]), lower=float(lo[i]), upper=float(hi[i]))
        for i, key in enumerate(("p95_change_pct", "work_change_pct"))
    }


def validate_cells(task, rows, seed, group, cfg, tuning, slot, order):
    """Validate a whole paired block against its precomputed assignment."""
    shared = {}
    for row, (scenario, arm) in zip(rows, order, strict=True):
        check((row["scenario"], row["arm"]) == (scenario, arm), "Changed treatment order")
        check(row["elapsed_us"] >= row["drained_us"], "Invalid elapsed clock")
        check(row["prompt"] == rows[0]["prompt"], "Unpaired prompt")
        settings = dict(
            seed=seed,
            arm=arm,
            rule=dict(n=8, k=4, p=0.5, beta=0.5),
            delay_us=tuning["delay"],
            workers=cfg["workers"],
        )
        events = check_group(row, settings, task, 0, group)
        check(events["timeout"] == events["disconnect"] == 0, "Unexpected worker fault")
        for event in row["events"]:
            if event["event"] == "send":
                selected = slot == event["id"][2]
                slow = selected and (
                    scenario == "shared" or (scenario == "first" and event["id"][3] == 0)
                )
                check(event["pause_us"] == (tuning["stall"] if slow else 0), "Inconsistent fault")
        for s, action in zip(row["accepted"], row["actions"], strict=True):
            check(shared.setdefault(s, action) == action, "Same slot returned different tokens")
        yield (scenario, arm), _metrics(row, events)


def verified_measurements(path: Path):
    """Yield one task at a time in prompt order after checking the raw traces."""
    cfg = read(path / "config.json")
    index = read(path / "index.json")
    expected = {f"{task}-calibration.json" for task in cfg["tasks"]}
    expected.update(
        f"{task}-{i:05d}.json.gz"
        for task in cfg["tasks"]
        for i in range(0, cfg["prompts"], cfg["chunk"])
    )
    check(index.keys() == expected, "Unexpected benchmark files")
    for name in expected:
        check(sha(path / name) == index[name], "Changed timing archive")
    for j, name in enumerate(cfg["tasks"]):
        task = task_for(name)
        seed = cfg["seed"] + j
        cal = read(path / f"{name}-calibration.json")
        lead = cfg["warmup"] + cfg["calibration"]
        check(len(cal["measurements_us"]) == lead, "Incorrect calibration size")
        tuning = calibrated(cal["measurements_us"][cfg["warmup"] :], cfg)
        check(tuning == cal["tuning"], "Changed benchmark calibration")
        data = defaultdict(list)
        for i in range(0, cfg["prompts"], cfg["chunk"]):
            chunk = unpack(path / f"{name}-{i:05d}.json.gz")
            check(
                chunk["start"] == i
                and len(chunk["groups"]) == min(cfg["chunk"], cfg["prompts"] - i),
                "Incorrect prompt chunk",
            )
            for t, rows in enumerate(chunk["groups"]):
                group = lead + i + t
                slot, order = assignment(seed, group, cfg["stall_probability"])
                for cell, metrics in validate_cells(
                    task, rows, seed, group, cfg, tuning, slot, order
                ):
                    data[cell].append(metrics)

        yield name, data


def summarize(path: Path, *, measurements=None):
    cfg = read(path / "config.json")
    reports = []
    if measurements is None:
        measurements = verified_measurements(path)
    for j, (name, data) in enumerate(measurements):
        seed = cfg["seed"] + j

        def values(cell, data=data):
            return np.array([[v["latency_ms"], v["tokens"]] for v in data[cell]])

        for sc, arm in CELLS:
            records = data[sc, arm]
            current = values((sc, arm))
            report = dict(
                task=name,
                scenario=sc,
                arm=arm,
                groups=len(records),
                percentiles_ms=dict(
                    zip(
                        ("p50", "p95", "p99"),
                        np.percentile(current[:, 0], [50, 95, 99]).tolist(),
                        strict=True,
                    )
                ),
                means={k: float(np.mean([r[k] for r in records])) for k in records[0]},
            )
            if arm != "uniform":
                report.update(
                    paired_bootstrap(
                        values((sc, "uniform")),
                        current,
                        block=cfg["block"],
                        draws=cfg["resamples"],
                        seed=seed + 873,
                    )
                )
            reports.append(report)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--root", type=Path, default=Path("runs/main"))
    parser.add_argument("--config", type=Path, default=Path("configs/latency.json"))
    args = parser.parse_args()
    if args.measure:
        measure(args.root, args.path, read(args.config))
    stats = summarize(args.path)
    destination = args.path / "summary.json"
    if args.measure:
        dump(destination, stats)
    else:
        check(equivalent(stats, read(destination)), "Timing summary differs")
    for r in stats:
        print(
            r["task"],
            r["scenario"],
            r["arm"],
            "p95 ms",
            round(r["percentiles_ms"]["p95"], 2),
            "tokens",
            round(r["means"]["tokens"], 2),
        )


if __name__ == "__main__":
    main()
