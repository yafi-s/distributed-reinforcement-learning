"""Supervised teacher forcing on program or route demonstrations."""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .decode import evaluate, replay
from .model import Policy, Shape, configure
from .records import append, save_policy, system, write_json
from .tasks import load, task_for


def run(
    name: str,
    seed: int,
    root: Path,
    out: Path,
    steps: int,
    batch: int,
    lr: float,
    every: int,
    valid_n: int,
    shape: Shape,
    keep: bool = False,
) -> None:
    configure(seed)
    task = task_for(name)
    train = load(root, task, "train")
    valid = load(root, task, "valid", valid_n)
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    model = Policy(task, shape)
    optim = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.02)
    config = dict(
        task=name,
        seed=seed,
        steps=steps,
        batch=batch,
        lr=lr,
        shape=asdict(shape),
        valid_n=valid_n,
        params=sum(p.numel() for p in model.parameters()),
        env=system(),
    )
    write_json(out / "config.json", config)
    since = time.perf_counter()
    loss_sum = elapsed = 0.0
    count = 0
    for i in range(1, steps + 1):
        data = train.subset(rng.integers(len(train), size=batch))
        acts = data.demos.astype(np.int64)
        traj = replay(task, data.prompts, acts)
        assert traj.rewards.all()
        optim.param_groups[0]["lr"] = lr * min(1.0, i / 50)
        optim.zero_grad(set_to_none=True)
        scores = model(
            torch.from_numpy(data.prompts), torch.from_numpy(acts), torch.from_numpy(traj.legal)
        )
        loss = -scores.sum() / int(traj.lengths.sum())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
        loss_sum += loss.item()
        count += 1
        if i == steps or i % every == 0:
            elapsed += time.perf_counter() - since
            greedy = evaluate(model, valid)
            sample = evaluate(model, valid, seed=388)
            event = dict(
                step=i, train_seconds=elapsed, nll=loss_sum / count, greedy=greedy, sample=sample
            )
            print(
                f"{name}/{seed} {i:5d} {elapsed:6.1f}s loss {loss_sum / count:.3f} "
                f"greedy {greedy['success']:.3f} sample {sample['success']:.3f} "
                f"len {sample['length']:.2f}",
                flush=True,
            )
            if i == steps or keep:
                event["sha256"] = save_policy(out / f"step-{i}.npz", model)
            append(out / "log.jsonl", event)
            count = 0
            loss_sum = 0.0
            since = time.perf_counter()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=("arithmetic", "grid"))
    p.add_argument("out", type=Path)
    p.add_argument("--data", type=Path, default=Path("runs/data"))
    p.add_argument("--seed", type=int, default=44)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--every", type=int, default=100)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.0008)
    p.add_argument("--valid-n", type=int, default=1024)
    p.add_argument("--small", action="store_true")
    p.add_argument("--keep", action="store_true")
    args = p.parse_args()
    run(
        args.name,
        args.seed,
        args.data,
        args.out,
        args.steps,
        args.batch,
        args.lr,
        args.every,
        args.valid_n,
        Shape(80, 3, 4) if args.small else Shape(),
        args.keep,
    )
