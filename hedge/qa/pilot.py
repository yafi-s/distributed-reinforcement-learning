"""Pick one learning rate with preselection on reserved SQuAD train articles only."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from ..wire import check, dump, read, sha
from . import data, learn, policy
from .score import grade


@torch.no_grad()
def evaluate(cfg, root, tk, model, learners):
    population = data.bank_info(root)["splits"]["tune"]["count"]
    items = data.questions(root, "tune", data.train_indices(681, population, cfg["eval_examples"]))
    items.sort(key=lambda x: len(x.ids))
    decoders = {
        "base": policy.Decoder(model, cfg["limit"]),
        **{name: learner.decoder for name, learner in learners.items()},
    }
    results = {name: [] for name in decoders}
    for i in range(0, len(items), cfg["eval_batch"]):
        batch = items[i : i + cfg["eval_batch"]]
        memory = learn.make_memory(model, batch)
        tape = np.random.default_rng([7411, i]).random(
            (len(batch), 1 + cfg["eval_samples"], cfg["limit"])
        )
        for name, decoder in decoders.items():
            draw = policy.generate(decoder, memory, tape, cfg["temperature"], greedy_first=True)
            results[name].append(grade(tk, batch, draw.tokens).reward)
    scores = {}
    for name, batches in results.items():
        correct = np.concatenate(batches, axis=0)
        scores[name] = dict(greedy=int(correct[:, 0].sum()), hits=int(correct[:, 1:].sum()))
    return data.partition_digest(items), scores


def run(root: Path, seed: int, output: Path):
    start = time.monotonic()
    policy.cpu()
    path = Path("configs/qa-pilot.json")
    cfg = read(path)
    check(seed in cfg["seeds"], "Unknown pilot seed")
    data.fetch(root)
    tk = data.tokenizer(root)
    model = learn.build(root, seed, cfg)
    learners = {str(lr): learn.Learner(model, cfg, lr) for lr in cfg["lr_grid"]}
    logs = {k: [] for k in learners}
    population = data.bank_info(root)["splits"]["pilot"]["count"]
    size = cfg["batch"] * cfg["updates"]
    items = data.questions(root, "pilot", data.train_indices(seed, population, size))
    for step in range(cfg["updates"]):
        batch = items[step * cfg["batch"] : (step + 1) * cfg["batch"]]
        memory = learn.make_memory(model, batch)
        for name, learner in learners.items():
            r = learner.update(tk, seed, step, "uniform", batch, memory)
            logs[name].append(
                dict(
                    hits=int((r["flags"] & 1).sum()),
                    work=int(r["work"].sum()),
                    norm=float(r["norm"]),
                    model=r["model"],
                    actions=r["actions"],
                )
            )
        if (step + 1) % 8 == 0 or not step:
            print(
                seed,
                step + 1,
                round(time.monotonic() - start, 1),
                {k: sum(s["hits"] for s in v) for k, v in logs.items()},
                flush=True,
            )
    tune, scores = evaluate(cfg, root, tk, model, learners)
    print(seed, "tune", scores, round(time.monotonic() - start, 1), flush=True)
    dump(
        output,
        dict(
            protocol=sha(path),
            seed=seed,
            train=data.partition_digest(items),
            tune=tune,
            scores=scores,
            updates=logs,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.root, args.seed, args.output)
