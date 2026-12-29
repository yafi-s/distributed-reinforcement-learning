"""Online RL with a full tape of potential completions at every frozen policy.

All candidates are really generated and the policy really updates. Which
prefixes an early-stopping system pays for is counterfactual. The live worker
experiment measures physical cancellation separately.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .decode import Trajectories, evaluate, sample
from .estimator import RULES, Rule, choose, decide
from .model import Policy, configure
from .records import append, checksum, load_policy, save_policy, system, write_json
from .tasks import Examples, load


def proposals(
    model: Policy, data: Examples, seed: int, step: int, batch: int, n: int
) -> tuple[np.ndarray, Trajectories]:
    source = np.random.default_rng([seed, step, 0])
    random = np.random.default_rng([seed, step, 1])
    indices = source.integers(len(data), size=batch)
    prompts = np.repeat(data.prompts[indices], n, axis=0)
    return prompts, sample(model, prompts, random.random((len(prompts), model.task.horizon)))


def loss_for(model: Policy, prompts: np.ndarray, traj: Trajectories, weights: np.ndarray):
    """The gradient is the negative weighted mean across prompts, not across tokens."""
    if not np.isfinite(weights).all() or weights.size != len(prompts):
        raise ValueError("Invalid score weights")
    logp = model(
        torch.from_numpy(prompts), torch.from_numpy(traj.actions), torch.from_numpy(traj.legal)
    )
    return -torch.sum(logp * torch.from_numpy(weights.ravel()).to(logp.dtype)) / len(weights)


def optimizer(model: Policy, lr: float) -> torch.optim.Optimizer:
    return torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)


def update(
    model: Policy,
    optim: torch.optim.Optimizer,
    prompts: np.ndarray,
    traj: Trajectories,
    weights: np.ndarray,
) -> float:
    optim.zero_grad(set_to_none=True)
    loss_for(model, prompts, traj, weights).backward()
    # Infinite threshold measures the raw gradient and checks finiteness. No clipping.
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
    optim.step()
    return norm.item()


def run(
    rule: Rule,
    start: Path,
    root: Path,
    out: Path,
    seed: int,
    steps: int,
    batch: int,
    lr: float,
    every: int,
    eval_n: int,
    eval_samples: int,
    split: str,
    keep: bool = False,
    permutation: bool = False,
    budgets: dict[str, int] | None = None,
) -> None:
    if min(steps, every, eval_n, eval_samples, batch) < 1 or not np.isfinite(lr) or lr <= 0:
        raise ValueError("Steps, batch, lr and evaluation sizes must be positive")
    remaining = dict(budgets or {})
    if remaining.keys() - {"work", "barrier"} or any(v < 1 for v in remaining.values()):
        raise ValueError("Invalid budget")
    configure(seed)
    model = load_policy(start)
    train = load(root, model.task, "train")
    valid = load(root, model.task, split, eval_n)
    out.mkdir(parents=True, exist_ok=False)
    optim = optimizer(model, lr)
    cfg = dict(
        rule=asdict(rule),
        seed=seed,
        task=model.task.name,
        shape=asdict(model.shape),
        steps=steps,
        batch=batch,
        lr=lr,
        every=every,
        split=split,
        eval_n=len(valid),
        eval_samples=eval_samples,
        start_sha256=checksum(start),
        env=system(),
        permutation=permutation,
        budgets=budgets,
    )
    write_json(out / "config.json", cfg)
    work = barrier = tokens = 0
    wall_elapsed = 0.0
    start_step = time.perf_counter()
    for step in range(steps + 1):
        if step:
            prompts, traj = proposals(model, train, seed, step, batch, rule.n)
            r = traj.rewards.reshape(batch, rule.n)
            length = traj.lengths.reshape(batch, rule.n)
            if permutation:
                # A diagnostic only. Timing labels are shuffled within prompt.
                length = np.random.default_rng([seed, step, 3]).permuted(length, axis=1)
            plan = choose(length, rule, np.random.default_rng([seed, step, 2]))
            dec = decide(r, length, plan, rule)
            # Freeze the last *whole* update not exceeding each cap. Index the
            # checkpoint before updating, and record the next cost to prove crossing.
            before = {"work": work, "barrier": barrier}
            after = {
                "work": work + int(dec.work.sum()),
                "barrier": barrier + int(dec.barrier.sum()),
            }
            for key, limit in list(remaining.items()):
                if after[key] > limit:
                    sha = save_policy(out / f"cap-{key}.npz", model)
                    write_json(
                        out / f"cap-{key}.json",
                        dict(limit=limit, step=step - 1, sha256=sha, before=before, after=after),
                    )
                    del remaining[key]
            norm = update(model, optim, prompts, traj, dec.weights)
            work += int(dec.work.sum())
            barrier += int(dec.barrier.sum())
            tokens += int(traj.lengths.sum())
            wall_elapsed += time.perf_counter() - start_step
            head = (r * plan.early).sum(1)
            ref = (r * plan.planned).sum(1)
            append(
                out / "train.jsonl",
                dict(
                    step=step,
                    work=work,
                    barrier=barrier,
                    tokens=tokens,
                    train_s=wall_elapsed,
                    accepted=int(dec.observed.sum()),
                    used=int((dec.weights != 0).sum()),
                    norm=norm,
                    mean_len=float(length.mean()),
                    audits=int(plan.audit.sum())
                    if rule.name in {"audit", "paired", "mixture"}
                    else 0,
                    planned_wins=int(ref.sum()),
                    first_wins=int(head.sum()),
                    wins=int(r.sum()),
                    planned_mixed=int(((ref > 0) & (ref < rule.k)).sum()),
                    first_mixed=int(((head > 0) & (head < rule.k)).sum()),
                ),
            )
        if step == 0 or step == steps or step % every == 0:
            sampled = evaluate(model, valid, samples=eval_samples, seed=19257)
            greedy = evaluate(model, valid)
            result = dict(
                step=step,
                work=work,
                barrier=barrier,
                tokens=tokens,
                train_s=wall_elapsed,
                sampled=sampled,
                greedy=greedy,
            )
            if step == steps or keep:
                result["sha256"] = save_policy(out / f"step-{step}.npz", model)
            append(out / "eval.jsonl", result)
            print(
                f"{model.task.name}/{seed}/{rule.name} {step} {wall_elapsed:.1f}s {work} "
                f"sample {sampled['success']:.3f} greedy {greedy['success']:.3f} "
                f"length {sampled['length']:.2f}",
                flush=True,
            )
        start_step = time.perf_counter()
    for key, limit in remaining.items():
        # A budget above the final cost gives the terminal policy, with no extrapolation.
        sha = save_policy(out / f"cap-{key}.npz", model)
        write_json(
            out / f"cap-{key}.json",
            dict(
                limit=limit,
                step=steps,
                sha256=sha,
                before={"work": work, "barrier": barrier},
                after=None,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=RULES)
    p.add_argument("start", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--data", type=Path, default=Path("runs/data"))
    p.add_argument("--seed", type=int, default=551)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=4e-5)
    p.add_argument("--every", type=int, default=50)
    p.add_argument("--eval-n", type=int, default=512)
    p.add_argument("--eval-samples", type=int, default=2)
    p.add_argument("--split", choices=["valid", "test"], default="valid")
    p.add_argument("--keep", action="store_true")
    p.add_argument("--permutation", action="store_true")
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--prob", type=float, default=0.5)
    p.add_argument("--beta", type=float, default=0.5)
    args = p.parse_args()
    run(
        Rule(args.name, args.k, args.n, args.prob, args.beta),
        args.start,
        args.data,
        args.out,
        args.seed,
        args.steps,
        args.batch,
        args.lr,
        args.every,
        args.eval_n,
        args.eval_samples,
        args.split,
        args.keep,
        args.permutation,
    )
