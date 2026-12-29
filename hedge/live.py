"""Train through the live C++ dispatcher, with one PyTorch process per CPU worker."""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .decode import Trajectories, evaluate
from .estimator import Rule
from .journal import Journal
from .model import configure
from .records import checksum, load_policy, save_policy, write_json
from .runtime import Fault, LocalPool, Request
from .tasks import load
from .train import optimizer


def live_step(
    pool: LocalPool,
    optim,
    rule: Rule,
    prompts: np.ndarray,
    seed: int,
    version: int,
    *,
    replica: bool,
    delay: int,
    faults=None,
) -> dict:
    """Roll out a frozen policy, verify every accepted answer and update once."""
    groups = []
    episodes = []
    repeat = []
    weights = []
    start = time.perf_counter()
    for group, prompt in enumerate(prompts):
        request = Request.generate(pool.model, prompt, seed, version, group, rule)
        fault = Fault() if faults is None else faults(request)
        y = pool.collect(request, rule, replica=replica, hedge_us=delay, fault=fault)
        episodes.append(y.completed)
        repeat.append(len(y.slots))
        weights.append(y.weights)
        groups.append(
            dict(
                y.record,
                actions=y.completed.actions.tolist(),
                prompt=prompt.tolist(),
                rewards=y.completed.rewards.tolist(),
                weights=y.weights.tolist(),
            )
        )
    sampled = time.perf_counter()
    model = pool.model
    # Physical completions need not be rectangular. Sum over observed
    # samples only, in deterministic slot order, dividing by prompt count.
    observed = Trajectories(
        *(
            np.concatenate([getattr(e, key) for e in episodes])
            for key in ("actions", "legal", "rewards", "lengths")
        )
    )
    optim.zero_grad(set_to_none=True)
    logp = model(
        torch.from_numpy(np.repeat(prompts, repeat, axis=0)),
        torch.from_numpy(observed.actions),
        torch.from_numpy(observed.legal),
    )
    w = torch.from_numpy(np.concatenate(weights)).to(logp.dtype)
    loss = -(logp * w).sum() / len(prompts)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
    optim.step()
    pool.publish(version + 1)
    return dict(
        step=version + 1,
        collect_s=sampled - start,
        update_s=time.perf_counter() - sampled,
        groups=groups,
        grad_norm=norm.item(),
        observed_wins=int(observed.rewards.sum()),
        observed_count=len(logp),
    )


def run(
    start: Path,
    out: Path,
    data: Path,
    arm: str,
    *,
    workers=3,
    k=4,
    n=8,
    steps=8,
    batch=8,
    lr=6e-5,
    seed=901,
    delay_us=5000,
    pause_us=0,
    kill_step=0,
    interrupt=0,
):
    if min(workers, batch, steps) < 1 or lr <= 0 or min(delay_us, pause_us) < 0:
        raise ValueError("Invalid live run settings")
    configure(seed)
    model = load_policy(start)
    train = load(data, model.task, "train")
    valid = load(data, model.task, "valid", 512)
    optim = optimizer(model, lr)
    replica = arm == "replica"
    rule = Rule("uniform" if replica else arm, k, n)
    journal = Journal(out)
    settings = dict(
        initial=checksum(start),
        task=model.task.name,
        rule=asdict(rule),
        arm=arm,
        seed=seed,
        batch=batch,
        lr=lr,
        delay_us=delay_us,
        workers=workers,
        pause_us=pause_us,
        kill_step=kill_step,
        data=checksum(data / f"{model.task.name}-train.npz"),
    )
    with journal.acquire(settings):
        version = journal.restore(model, optim)
        if version > steps:
            raise ValueError("Committed version exceeds requested target")
        if version < steps:
            with LocalPool(model, workers, version) as pool:
                for i in range(version, steps):
                    rng = np.random.default_rng([seed, i, 822])
                    prompts = train.prompts[rng.integers(len(train), size=batch)]

                    def inject(q):
                        return Fault(
                            pause_us,
                            q.planned[0] if q.group == 0 else -1,
                            q.planned[1] if q.version + 1 == kill_step and q.group == 0 else -1,
                        )

                    trace = live_step(
                        pool,
                        optim,
                        rule,
                        prompts,
                        seed,
                        i,
                        replica=replica,
                        delay=delay_us,
                        faults=inject,
                    )

                    def cut():
                        raise InterruptedError("Injected failure before journal commit")

                    sha = journal.commit(
                        model, optim, trace, before_head=cut if i + 1 == interrupt else None
                    )
                    print(
                        f"step {i + 1} collect {trace['collect_s']:.3f}s norm {trace['grad_norm']:.3f} state {sha[:12]}",
                        flush=True,
                    )
        result = dict(
            steps=steps,
            policy=save_policy(out / "policy.npz", model),
            greedy=evaluate(model, valid),
            sampled=evaluate(model, valid, seed=7931),
        )
        write_json(out / "result.json", result)
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("start", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--data", type=Path, default=Path("runs/data"))
    p.add_argument(
        "--arm",
        choices=["uniform", "replica", "race", "audit", "paired", "mixture"],
        default="audit",
    )
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=901)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--delay-us", type=int, default=5000)
    p.add_argument("--pause-us", type=int, default=0)
    p.add_argument("--kill-step", type=int, default=0)
    p.add_argument(
        "--interrupt", type=int, default=0, help="Test recovery by failing before this commit"
    )
    p.add_argument("--lr", type=float, default=6e-5)
    run(**vars(p.parse_args()))
