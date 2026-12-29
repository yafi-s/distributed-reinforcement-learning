"""Score every enrolled checkpoint on the same uncensored evaluation tapes.

A shard contains all policies for one set of questions. This keeps frozen
encoder work independent of the number of treatments and permits recovery
between shards. Every shard pins the full study and its exact model roster.
"""

from __future__ import annotations

import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from ..wire import check, read, sha
from . import archive, data, design, learn, panel, policy, train
from .score import grade


def roster(folder, cfg, seeds, arms):
    result = {}
    for seed in seeds:
        for arm in arms:
            meta = archive.get_fit(folder, cfg, seed, arm, with_weights=True)
            for _, epoch in archive.endpoints([arm]):
                result[archive.key(seed, arm, epoch)] = meta["checkpoints"][epoch]
    return result


def adapter(path: Path, parameters):
    raw = archive.arrays(path)
    check(set(raw) == set(parameters), "Adapter names differ")
    for name, a in raw.items():
        check(
            a.shape == parameters[name].shape and a.dtype == np.float32 and np.isfinite(a).all(),
            f"Invalid adapter parameter {name}",
        )
    return {name: torch.from_numpy(value) for name, value in raw.items()}


@torch.no_grad()
def install(params, tensors):
    for name, p in params.items():
        p.copy_(tensors[name])


class Evaluator:
    def __init__(self, root, folder, cfg, index):
        policy.cpu()
        self.tk = data.tokenizer(root)
        self.model = learn.build(root, 7589, cfg)
        self.params = learn.trainable(self.model)
        baseline = {k: p.detach().clone() for k, p in self.params.items()}
        self.temperatures = archive.frozen(cfg)
        self.states = dict.fromkeys(self.temperatures, baseline)
        for key in index["order"][len(self.temperatures) :]:
            weights = adapter(folder / "adapters" / (key + ".npz"), self.params)
            install(self.params, weights)
            check(
                learn.weight_id(self.model) == index["models"][key]["model"],
                "Wrong policy for evaluation",
            )
            self.states[key] = weights
        self.decoder = policy.Decoder(self.model, cfg["limit"])
        self.items = panel.panels(root, cfg)[0]
        check(data.partition_digest(self.items) == index["questions"], "Worker cohort mismatch")
        self.cfg = cfg
        self.signature = archive.ident(index)
        self.folder = folder

    @torch.inference_mode()
    def score(self, number):
        start = time.monotonic()
        cfg = self.cfg
        lo = number * cfg["eval_batch"]
        batch = self.items[lo : lo + cfg["eval_batch"]]
        memory = learn.make_memory(self.model, batch)
        tape = panel.eval_tape(batch, cfg)
        rows = []
        for key, weights in self.states.items():
            install(self.params, weights)
            result = policy.generate(
                self.decoder,
                memory,
                tape,
                self.temperatures.get(key, cfg["temperature"]),
                greedy_first=True,
            )
            grades = grade(self.tk, batch, result.tokens)
            rows.append(
                dict(
                    lengths=result.lengths.astype(np.uint8),
                    flags=design.codes(grades),
                    f1=grades.f1,
                    representative=design.same_answer(result.tokens),
                    nodes=np.int32(result.nodes),
                    actions=learn.actions_id(result.tokens),
                )
            )
        filename = self.folder / "eval" / f"{number:04d}.npz"
        checksum = archive.array_file(
            filename, {k: np.stack([r[k] for r in rows]) for k in rows[0]}
        )
        archive.commit(
            filename.with_suffix(".json"),
            dict(number=number, design=self.signature, count=len(batch), sha256=checksum),
        )
        print(
            "evaluated",
            number,
            "questions",
            len(batch),
            "models",
            len(rows),
            "seconds",
            round(time.monotonic() - start, 1),
            flush=True,
        )


def _init(*args):
    global worker
    worker = Evaluator(*args)


def _score(number):
    worker.score(number)


def evaluate(root, folder, cfg, jobs, seeds=None, arms=None, shards=None):
    seeds = train.subset(seeds, cfg["seeds"])
    arms = train.subset(arms, cfg["arms"])
    data.fetch(root)
    models = roster(folder, cfg, seeds, arms)
    items, info = panel.panels(root, cfg)
    constants = panel.constants(root, cfg["fit_split"], items, info["main"])
    directory = folder / "eval"
    directory.mkdir(exist_ok=True)
    size = (len(items) + cfg["eval_batch"] - 1) // cfg["eval_batch"]
    index = dict(
        config=archive.ident(cfg),
        bank=archive.ident(data.bank_info(root)),
        order=[*archive.frozen(cfg), *models],
        models=models,
        questions=data.partition_digest(items),
        constants=constants,
        shards=size,
    )
    manifest = directory / "index.json"
    if manifest.exists():
        old = read(manifest)
        check(
            old == dict(index, panel=sha(directory / "panel.npz")),
            "Different evaluation already present",
        )
        index = old
    else:
        index["panel"] = archive.array_file(directory / "panel.npz", info)
        archive.commit(manifest, index)
    requested = train.subset(shards, archive.shards(cfg, size))
    pending = []
    for number in np.random.default_rng(7327).permutation(size).tolist():
        if number not in requested:
            continue
        path = directory / f"{number:04d}.json"
        if path.exists():
            part = read(path)
            check(
                part["number"] == number
                and part["design"] == archive.ident(index)
                and part["sha256"] == sha(path.with_suffix(".npz")),
                "Stale shard",
            )
        else:
            pending.append(number)
    print(
        len(pending),
        "of",
        len(requested),
        "requested shards remaining",
        len(items),
        "questions",
        len(index["order"]),
        "policies",
        flush=True,
    )
    if not pending:
        return
    args = (root, folder, cfg, index)
    if jobs == 1:
        runner = Evaluator(*args)
        for number in pending:
            runner.score(number)
    else:
        with ProcessPoolExecutor(
            jobs, mp_context=mp.get_context("spawn"), initializer=_init, initargs=args
        ) as pool:
            list(pool.map(_score, pending))


if __name__ == "__main__":
    args = train.arguments(__doc__, evaluation=True)
    evaluate(
        args.root, args.folder, read(args.config), args.jobs, args.seeds, args.arms, args.shards
    )
