"""Run paired QA policy fits. Resume only after checking completed trial hashes."""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from ..wire import check, read
from . import archive, data, learn, policy


def snapshot(model):
    return {key: p.detach().numpy().copy() for key, p in learn.trainable(model).items()}


def store(folder, seed, arm, endpoint, step, weights, model_id):
    path = folder / "adapters" / (archive.key(seed, arm, endpoint) + ".npz")
    return dict(step=step, sha256=archive.array_file(path, weights), model=model_id)


class Trajectory:
    """Publish both the final state and the last *whole* update in the work budget."""

    def __init__(self, folder, seed, arm, base, cfg):
        self.folder, self.seed, self.arm = folder, seed, arm
        self.learner = learn.Learner(base, cfg, cfg["lr"])
        self.cfg = cfg
        self.initial = learn.weight_id(base)
        self.logs = []
        self.spent = 0
        self.checkpoints = {}

    def checkpoint(self, endpoint, weights):
        step = len(self.logs)
        identity = self.logs[-1]["model"] if step else self.initial
        self.checkpoints[endpoint] = store(
            self.folder, self.seed, self.arm, endpoint, step, weights, identity
        )

    def step(self, tk, batch, memory):
        charging = self.arm != "permuted" and "work" not in self.checkpoints
        if charging:
            before = snapshot(self.learner.model)
        r = self.learner.update(tk, self.seed, len(self.logs), self.arm, batch, memory)
        if charging:
            self.spent += int(r["work"].sum())
            if self.spent > self.cfg["work_cap"]:
                self.checkpoint("work", before)
        self.logs.append(r)

    def finish(self, subset, bank):
        check(len(self.logs) == self.cfg["updates"], "Incomplete trajectory")
        last = snapshot(self.learner.model)
        if self.arm != "permuted" and "work" not in self.checkpoints:
            self.checkpoint("work", last)
        self.checkpoint("steps", last)
        arrays = {k: np.array([r[k] for r in self.logs]) for k in self.logs[0]}
        path = self.folder / "train" / f"{self.seed}-{self.arm}.npz"
        trace = archive.array_file(path, arrays)
        archive.commit(
            path.with_suffix(".json"),
            dict(
                config=archive.ident(self.cfg),
                seed=self.seed,
                arm=self.arm,
                bank=archive.ident(bank),
                questions=data.partition_digest(subset),
                start=self.initial,
                parameters=sum(p.numel() for p in self.learner.params),
                trace=trace,
                checkpoints=self.checkpoints,
            ),
        )


def paired_runs(folder, cfg, partner):
    """Only identical inputs, models and schedules can share frozen encoder work."""
    if partner is None:
        return [(folder, cfg)]
    other_dir, other = partner
    check(folder.resolve() != other_dir.resolve(), "Different rates need separate directories")
    check(
        other == dict(cfg, lr=other["lr"]) and other["lr"] != cfg["lr"],
        "Paired configurations must differ only in learning rate",
    )
    return [(folder, cfg), partner]


def fit(root, folder, seed, cfg, arms, partner=None, checkpoint_every=0):
    start = time.monotonic()
    pending = []
    for destination, recipe in paired_runs(folder, cfg, partner):
        for arm in arms:
            if (destination / "train" / f"{seed}-{arm}.json").exists():
                archive.get_fit(destination, recipe, seed, arm, with_weights=True)
            else:
                pending.append((destination, recipe, arm))
    if not pending:
        return seed
    policy.cpu()
    data.fetch(root)
    tk = data.tokenizer(root)
    base = learn.build(root, seed, cfg)
    bank = data.bank_info(root)
    split = cfg["fit_split"]
    population = bank["splits"][split]["count"]
    b = cfg["batch"]
    rows = data.questions(root, split, data.train_indices(seed, population, b * cfg["updates"]))
    models = [
        Trajectory(destination, seed, arm, base, recipe) for destination, recipe, arm in pending
    ]
    with ExitStack() as stack:
        commits = {}
        if checkpoint_every:
            from .recovery import restart

            commits = {
                t: stack.enter_context(restart(t, rows, bank, checkpoint_every)) for t in models
            }
        for step in range(min(len(t.logs) for t in models), cfg["updates"]):
            batch = rows[b * step : b * (step + 1)]
            memory = learn.make_memory(base, batch)
            for traj in models:
                # A process may have stopped between two independent commits.
                if step < len(traj.logs):
                    continue
                traj.step(tk, batch, memory)
                if checkpoint_every:
                    commits[traj]()
            if not step and cfg.get("collector") != "stream":
                check(
                    len({t.logs[0]["actions"] for t in models}) == 1,
                    "Initial actions disagree",
                )
            if not step or (step + 1) % 16 == 0:
                print(
                    "train",
                    seed,
                    step + 1,
                    "of",
                    cfg["updates"],
                    "elapsed",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        for traj in models:
            traj.finish(rows, bank)
    return seed


def subset(chosen, full):
    if chosen is None:
        return full
    check(
        len(set(chosen)) == len(chosen) and set(chosen) <= set(full),
        "Unknown or duplicated request",
    )
    return chosen


def train(root, folder, cfg, jobs, seeds=None, arms=None, *, partner=None, checkpoint_every=0):
    check(checkpoint_every >= 0, "Invalid checkpoint interval")
    seeds = subset(seeds, cfg["seeds"])
    arms = subset(arms, cfg["arms"])
    for destination, _ in paired_runs(folder, cfg, partner):
        for subdir in ("adapters", "train"):
            (destination / subdir).mkdir(parents=True, exist_ok=True)
    specs = [(root, folder, seed, cfg, arms, partner, checkpoint_every) for seed in seeds]
    if jobs == 1:
        for spec in specs:
            fit(*spec)
    else:
        with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as executor:
            futures = [executor.submit(fit, *spec) for spec in specs]
            for f in futures:
                print("completed", f.result(), flush=True)


def arguments(description, evaluation=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/qa.json"))
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--arms", nargs="+")
    if evaluation:
        parser.add_argument(
            "--shards", type=int, nargs="+", help="Only score these numbered evaluation batches"
        )
    else:
        parser.add_argument(
            "--checkpoint-every",
            type=int,
            default=0,
            help="Journal adapters, Adam moments and trial traces every N updates (0 disables)",
        )
        parser.add_argument(
            "--paired-rate",
            metavar=("FOLDER", "CONFIG"),
            type=Path,
            nargs=2,
            help="Share the frozen encoder with a second fit at another learning rate",
        )
    return parser.parse_args()


if __name__ == "__main__":
    args = arguments(__doc__)
    extra = args.paired_rate
    partner = (extra[0], read(extra[1])) if extra else None
    train(
        args.root,
        args.folder,
        read(args.config),
        args.jobs,
        args.seeds,
        args.arms,
        partner=partner,
        checkpoint_every=args.checkpoint_every,
    )
