"""Run a complete study or one specified arm.

The durable boundary is a finished arm. On rerun, finished arms are checked
and skipped. Interrupted directories are preserved. Training and evaluation
can be run in separate invocations.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from . import tasks, train, warmup
from .decode import evaluate
from .estimator import Rule
from .model import Shape, configure
from .records import checksum, load_policy, system, write_json


def prepare_root(root: Path, cfg: dict):
    root.mkdir(parents=True, exist_ok=True)
    spec = root / "study.json"
    if spec.exists() and json.loads(spec.read_text()) != cfg:
        raise ValueError("Output directory has a different study specification")
    write_json(spec, cfg)
    path = root / "data"
    if not all(
        (path / f"{name}-{split}.npz").exists() for name in cfg["tasks"] for split in tasks.SPLITS
    ):
        tasks.prepare(path)
    hashes = {f.name: checksum(f) for f in sorted(path.glob("*.npz"))}
    record = root / "data.json"
    if record.exists() and json.loads(record.read_text()) != hashes:
        raise ValueError("Dataset digests have changed")
    write_json(record, hashes)


def complete(directory: Path) -> bool:
    marker = directory / "finished.json"
    if not marker.is_file():
        return False
    digests = json.loads(marker.read_text())
    if not digests or any(checksum(directory / f) != sha for f, sha in digests.items()):
        raise RuntimeError(f"Artifact verification failed in {directory}")
    return True


def archive_incomplete(directory: Path):
    if directory.exists():
        directory.rename(directory.with_name(f"{directory.name}.interrupted-{time.time_ns()}"))


def finish(directory: Path):
    write_json(
        directory / "finished.json",
        {p.name: checksum(p) for p in sorted(directory.iterdir()) if p.is_file()},
    )


def fit(root: Path, cfg: dict, task: str, seed: int, arms: list[str]):
    """All arms for one task and seed share the exact same initial weights."""
    params = cfg["tasks"][task]
    data = root / "data"
    parent = root / task / str(seed)
    sft = parent / "warm"
    if not complete(sft):
        archive_incomplete(sft)
        warmup.run(
            task,
            seed,
            data,
            sft,
            params["warm"],
            cfg["warm_batch"],
            0.0008,
            300,
            cfg["validation"],
            Shape(**cfg["shape"]),
        )
        finish(sft)
    init = sft / f"step-{params['warm']}.npz"
    order = np.random.default_rng(seed + 3321).permutation(arms)
    for arm in order:
        dest = parent / arm
        if complete(dest):
            continue
        archive_incomplete(dest)
        rule = Rule("race" if arm == "permuted" else str(arm), **cfg["rule"])
        train.run(
            rule,
            init,
            data,
            dest,
            10000 + seed,
            cfg["steps"],
            cfg["batch"],
            params["lr"],
            cfg["every"],
            cfg["validation"],
            2,
            "valid",
            permutation=arm == "permuted",
            budgets=params["budgets"],
        )
        finish(dest)


def score(root: Path, cfg: dict, task: str, seed: int, arms: list[str]):
    """Evaluate final and matched-cost policies using common test random tapes."""
    configure(seed)
    folder = root / task / str(seed)
    offset = cfg.get("test_start", 0)
    inputs = tasks.load(root / "data", tasks.task_for(task), "test", offset + cfg["test"])
    inputs = inputs.subset(slice(offset, None))
    if len(inputs) != cfg["test"]:
        raise ValueError("Insufficient test examples")
    for arm in ["warm", *arms]:
        source = folder / arm
        if not complete(source):
            raise RuntimeError(f"Unfinished training in {source}")
        out = folder / "scores" / arm
        if complete(out):
            if json.loads((out / "test.json").read_text())["source"] != checksum(
                source / "finished.json"
            ):
                raise RuntimeError(f"Changed source for {out}")
            continue
        archive_incomplete(out)
        out.mkdir(exist_ok=False, parents=True)
        final = cfg["tasks"][task]["warm"] if arm == "warm" else cfg["steps"]
        files = {"steps": (final, source / f"step-{final}.npz")}
        if arm not in {"warm", "permuted"}:
            for key in cfg["tasks"][task]["budgets"]:
                meta = json.loads((source / f"cap-{key}.json").read_text())
                files[key] = (meta["step"], source / f"cap-{key}.npz")
        record = {
            "source": checksum(source / "finished.json"),
            "seed": seed,
            "task": task,
            "arm": arm,
            "env": system(),
            "metrics": {},
        }
        for key, (step, path) in files.items():
            policy = load_policy(path)
            rec = dict(
                step=step,
                sha256=checksum(path),
                greedy=evaluate(policy, inputs),
                sampled=evaluate(policy, inputs, samples=cfg["samples"], seed=20000 + seed),
            )
            record["metrics"][key] = rec
        write_json(out / "test.json", record)
        finish(out)
        print("evaluated", task, seed, arm, flush=True)


def _one(args):
    root, cfg, phase, task, seed, arms = args
    if phase in {"fit", "all"}:
        fit(root, cfg, task, seed, arms)
    if phase in {"score", "all"}:
        score(root, cfg, task, seed, arms)
    return (phase, task, seed)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("config", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--phase", choices=["fit", "score", "all"], default="all")
    cli.add_argument("--jobs", type=int, default=1)
    cli.add_argument("--tasks", nargs="+")
    cli.add_argument("--seeds", type=int, nargs="+")
    cli.add_argument("--arms", nargs="+")
    args = cli.parse_args()
    cfg = json.loads(args.config.read_text())
    names = args.tasks or list(cfg["tasks"])
    seeds = args.seeds or cfg["seeds"]
    arms = args.arms or cfg["arms"]
    for choice, options in [(names, cfg["tasks"]), (seeds, cfg["seeds"]), (arms, cfg["arms"])]:
        if not set(choice) <= set(options) or len(set(choice)) != len(choice):
            cli.error("Choose a unique subset of the configuration")
    prepare_root(args.out, cfg)
    work = [(args.out, cfg, args.phase, name, seed, arms) for seed in seeds for name in names]
    if args.jobs == 1:
        for item in work:
            print("complete", _one(item), flush=True)
    else:
        with ProcessPoolExecutor(args.jobs, mp_context=mp.get_context("spawn")) as pool:
            for future in as_completed([pool.submit(_one, item) for item in work]):
                print("complete", future.result(), flush=True)


if __name__ == "__main__":
    main()
