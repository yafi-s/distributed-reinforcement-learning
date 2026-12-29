"""Additional online trials for designs calibrated on separate supervised seeds.

Supplemental families have separate artifacts. They never overwrite a file
from the original study. Check every mask and charged token from logged pools.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import report
from .forecast import Forecast
from .nested import Design, collect
from .tasks import load, task_for
from .wire import check, dump, equivalent, pack, read, sha, unpack


def _folder(cfg):
    family = cfg.get("experiment", "extension")
    check(family in ("extension", "forecast"), "Unknown experiment family")
    check(
        cfg["methods"]
        == (["forecast"] if family == "forecast" else ["lottery", "nested", "allocation"]),
        "Incorrect family of arms",
    )
    return family


def _design(method, table):
    cls = Forecast if method == "forecast" else Design
    return cls.from_record(table[method])


def _diagnose(rewards, lengths, method, design, seed, step):
    rng = np.random.default_rng([seed + 10000, step, 2])
    if method == "forecast":
        dec = design.collect(lengths, rewards, rng)
    else:
        dec = collect(lengths, rewards, method, design, rng)
        check(np.max(np.abs(dec.weights.sum(1))) < 1e-9, "Uncentered nested weights")
    check(
        np.isfinite(dec.weights).all() and not dec.weights[~dec.observed].any(),
        "Invalid group weights",
    )
    # Coded length 2*L + reward leaves the low bit for the verifier result.
    coded = (2 * lengths + rewards).astype("u1")
    receipt = dict(
        step=step,
        pool=coded.tobytes().hex(),
        count=np.bincount(dec.observed.sum(1) - 4, minlength=5).tolist(),
        tokens=int(lengths.sum()),
        work=int(dec.work.sum()),
        barrier=int(dec.barrier.sum()),
        nonzero=int(np.count_nonzero(dec.weights)),
        mask=hashlib.sha256(dec.observed.tobytes()).hexdigest(),
        weights=hashlib.sha256(np.round(dec.weights * 1e9).astype("<i8").tobytes()).hexdigest(),
    )
    return dec, receipt


def _meta(spec, config, data, initial, table, task, seed, arm, position):
    return dict(
        study=spec,
        extension=config,
        inputs=data,
        initial=initial,
        table=table,
        task=task,
        seed=seed,
        method=arm,
        position=position,
    )


def fit(job):
    """One seed, with terminal-only scoring and the locked trial's action tapes."""
    from . import study, train
    from .decode import evaluate
    from .model import configure
    from .records import append, load_policy, save_policy, system, write_json

    root, out, evidence, config, task, seed = job
    spec = read(root / "study.json")
    params = spec["tasks"][task]
    warm = root / task / str(seed) / "warm"
    init = warm / f"step-{params['warm']}.npz"
    check(study.complete(warm), "Missing supervised checkpoint")
    start = sha(init)
    data = {split: sha(root / "data" / f"{task}-{split}.npz") for split in ("train", "test")}
    table = evidence / _folder(config) / f"{task}.json"
    rules = read(table)
    check(rules["config"] == config and seed in config["test"], "Different calibration split")
    check(spec["rule"]["n"] == 8 and spec["rule"]["k"] == 4, "Expected four of eight")
    env = task_for(task)
    training = load(root / "data", env, "train")
    lo = spec.get("test_start", 0)
    test = load(root / "data", env, "test", lo + spec["test"]).subset(slice(lo, None))
    check(len(test) == spec["test"], "Insufficient test prompts")
    batch = spec["batch"]
    for pos, method in enumerate(_order(config, seed)):
        dest = out / task / str(seed) / method
        meta = _meta(spec, config, data, start, sha(table), task, seed, method, pos)
        if study.complete(dest):
            check(read(dest / "settings.json") == meta, "Input mismatch")
            continue
        study.archive_incomplete(dest)
        dest.mkdir(parents=True)
        configure(seed + 10000)
        write_json(dest / "settings.json", meta)
        write_json(dest / "system.json", system())
        model = load_policy(init)
        optim = train.optimizer(model, params["lr"])
        design = _design(method, rules)
        for step in range(1, spec["steps"] + 1):
            prompts, episode = train.proposals(model, training, seed + 10000, step, batch, 8)
            y = episode.rewards.reshape(batch, 8)
            L = episode.lengths.reshape(batch, 8)
            chosen, metric = _diagnose(y, L, method, design, seed, step)
            metric["norm"] = train.update(model, optim, prompts, episode, chosen.weights)
            append(dest / "train.jsonl", metric)
            if step % spec["every"] == 0:
                print(task, seed, method, step, flush=True)
        policy = save_policy(dest / "policy.npz", model)
        result = dict(
            policy=policy,
            step=spec["steps"],
            greedy=evaluate(model, test),
            sampled=evaluate(model, test, samples=spec["samples"], seed=seed + 20000),
        )
        write_json(dest / "test.json", result)
        study.finish(dest)
    return task, seed


def _order(cfg, seed):
    return (
        np.random.default_rng(seed + cfg["permutation_offset"]).permutation(cfg["methods"]).tolist()
    )


def _jobs(root, out, evidence, cfg, spec):
    return [(root, out, evidence, cfg, t, s) for s in cfg["test"] for t in spec["tasks"]]


def run(root, out, evidence, cfg, jobs):
    study = read(root / "study.json")
    check(set(cfg["calibration"]).isdisjoint(cfg["test"]), "Overlap with calibration")
    for t in study["tasks"]:
        check((evidence / _folder(cfg) / f"{t}.json").exists(), "Fit coefficients first")
    args = _jobs(root, out, evidence, cfg, study)
    if jobs == 1:
        for job in args:
            print("complete", fit(job), flush=True)
    else:
        with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as pool:
            for name in pool.map(fit, args):
                print("complete", name, flush=True)


def archive(out, evidence, cfg, spec):
    output = evidence / _folder(cfg) / "training"
    output.mkdir(parents=True, exist_ok=True)
    index = {}
    for _, _, _, _, task, seed in _jobs(None, None, None, cfg, spec):
        src = out / task / str(seed)
        bundle = {method: report._files(src / method) for method in cfg["methods"]}
        name = f"{task}-{seed}.json.gz"
        index[name] = pack(output / name, bundle)
    dump(output / "index.json", index)


def _verify_arm(files, meta, design):
    hashes = report._verify_files(files)
    check(json.loads(files["settings.json"]) == meta, "Trial configuration differs")
    spec = meta["study"]
    test = json.loads(files["test.json"])
    check(
        test["policy"] == hashes["policy.npz"] and test["step"] == spec["steps"], "Wrong endpoint"
    )
    report._metric(test["greedy"], spec["test"])
    report._metric(test["sampled"], spec["test"] * spec["samples"])
    logs = files["train.jsonl"].splitlines()
    check(len(logs) == spec["steps"], "Wrong update count")
    total = np.zeros(5, dtype=int)
    work = span = tokens = 0
    task = task_for(meta["task"])
    norms = []
    for step, raw in enumerate(logs, 1):
        row = json.loads(raw)
        data = (
            np.frombuffer(bytes.fromhex(row["pool"]), dtype="u1")
            .astype(int)
            .reshape(spec["batch"], 8)
        )
        y = data % 2
        L = data // 2
        check(np.all((L >= 1) & (task.horizon >= L)), "Invalid trajectory length")
        _, expected = _diagnose(y, L, meta["method"], design, meta["seed"], step)
        norm = row.pop("norm")
        check(
            expected == row and np.isfinite(norm) and norm >= 0,
            "Selection, cost or gradient mismatch",
        )
        norms.append(norm)
        work += row["work"]
        span += row["barrier"]
        tokens += row["tokens"]
        total += row["count"]
    return dict(
        task=meta["task"],
        seed=meta["seed"],
        arm=meta["method"],
        endpoint="steps",
        sampled=test["sampled"]["success"],
        greedy=test["greedy"]["success"],
        step=test["step"],
        length=test["sampled"]["length"],
        work=work,
        barrier=span,
        full_tokens=tokens,
        sha256=test["policy"],
        count=total.tolist(),
        rms=float(np.sqrt(np.mean(np.square(norms)))),
    )


def _summary(cfg, spec, base, extra):
    scores = {
        (r["task"], r["seed"], r["arm"]): r
        for r in [*base, *extra]
        if r["endpoint"] == "steps" and r["seed"] in cfg["test"]
    }
    table = []
    comparisons = []
    for task in spec["tasks"]:
        for method in ["uniform", "race", "audit", "paired", "census", *cfg["methods"]]:
            runs = [scores[task, s, method] for s in cfg["test"]]
            measures = {
                key: report.interval([r[key] for r in runs])
                for key in ("sampled", "greedy", "length", "work", "barrier")
            }
            if method in cfg["methods"]:
                measures.update(
                    count=np.sum([r["count"] for r in runs], axis=0).tolist(),
                    rms=report.interval([r["rms"] for r in runs]),
                )
                references = (
                    ("uniform", "audit", "lottery")
                    if method == "forecast"
                    else ("uniform", "audit")
                )
                for ref in references:
                    diff = [
                        100 * (r["sampled"] - scores[task, r["seed"], ref]["sampled"]) for r in runs
                    ]
                    comparisons.append(
                        dict(task=task, pair=f"{method}-{ref}", **report.interval(diff))
                    )
            table.append(dict(task=task, method=method, **measures))
    return dict(means=table, contrasts_pp=comparisons, records=extra)


def summarize(evidence, cfg, base, *, previous=None):
    core = evidence / "study"
    folder = evidence / _folder(cfg)
    spec = read(core / "study.json")
    data = read(core / "data.json")
    index = read(folder / "training/index.json")
    warm = {(r["task"], r["seed"]): r["sha256"] for r in base if r["arm"] == "warm"}
    check(cfg["calibration"] + cfg["test"] == spec["seeds"], "Incorrect calibration split")
    extra = []
    for _, _, _, _, task, seed in _jobs(None, None, None, cfg, spec):
        name = f"{task}-{seed}.json.gz"
        file = folder / "training" / name
        check(index[name] == sha(file), "Trial archive mismatch")
        bundle = unpack(file)
        check(set(bundle) == set(cfg["methods"]), "Incomplete supplemental arms")
        table = folder / f"{task}.json"
        fitted = read(table)
        inputs = {k: data[f"{task}-{k}.npz"] for k in ("train", "test")}
        for pos, method in enumerate(_order(cfg, seed)):
            meta = _meta(spec, cfg, inputs, warm[task, seed], sha(table), task, seed, method, pos)
            extra.append(_verify_arm(bundle[method], meta, _design(method, fitted)))
    check(len(index) == len(spec["tasks"]) * len(cfg["test"]), "Extra trials")
    if _folder(cfg) == "forecast":
        check(previous is not None, "Earlier trials are required for the Lottery comparison")
        lottery = [r for r in previous if r["arm"] == "lottery"]
        check(len(lottery) == len(extra), "Missing Lottery comparator")
        by_seed = {(r["task"], r["seed"]): r["count"] for r in lottery}
        for r in extra:
            check(by_seed[r["task"], r["seed"]] == r["count"], "Changed Lottery continuation draws")
        base = [*base, *lottery]
    return _summary(cfg, spec, base, extra)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path, help="Evidence directory, including fitted tables")
    cli.add_argument("--root", type=Path, default=Path("runs/main"))
    cli.add_argument("--out", type=Path, default=Path("runs/extension"))
    cli.add_argument("--config", type=Path, default=Path("configs/extension.json"))
    cli.add_argument("--jobs", type=int, default=1)
    cli.add_argument("--train", action="store_true")
    cli.add_argument("--archive", action="store_true")
    args = cli.parse_args()
    settings = read(args.config)
    if args.train:
        run(args.root, args.out, args.path, settings, args.jobs)
    if args.archive:
        archive(args.out, args.path, settings, read(args.root / "study.json"))
    if args.archive or not args.train:
        original, _ = report.verify(args.path / "study")
        family = _folder(settings)
        previous = None
        if family == "forecast":
            previous = read(args.path / "extension/training/summary.json")["records"]
        result = summarize(args.path, settings, original, previous=previous)
        target = args.path / family / "training/summary.json"
        if args.archive:
            dump(target, result)
        else:
            check(equivalent(read(target), result), "Trial summary differs")
        print(len(result["records"]), "additional training runs verified")
