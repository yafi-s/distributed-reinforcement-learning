"""Estimate the mean scheduling shift with one backward pass per complete group.

Each of 32 repetitions uses a new set of eight actions at a frozen policy.
The policy checkpoint and the action IDs are available offline.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from hedge.cross import RunningProducts, weights
from hedge.decode import replay
from hedge.distortion import key
from hedge.model import configure
from hedge.records import load_policy
from hedge.wire import check, read, sha

ROOT = Path(__file__).resolve().parents[1]


def update(stream, logp, parameters, rewards, lengths, rng):
    """logp is one differentiable sequence log probability per ticket."""
    w, _ = weights(rewards, lengths, 4, rng)
    difference = torch.as_tensor(w[1], device=logp.device, dtype=logp.dtype)
    grad = torch.autograd.grad(difference @ logp, parameters)
    stream.add(torch.cat([g.flatten() for g in grad]).detach().cpu().numpy())


def measure(row=2050):
    configure(101)
    ckpt = ROOT / "examples/grid-101.npz"
    policy = load_policy(ckpt).eval()
    spec = read(ROOT / "configs/population.json")
    cfg = read(ROOT / "configs/distortion.json")
    streams = key(cfg, spec, 101, "warm", "grid", row)
    i = row - spec["validation_start"]
    check(0 <= i < spec["prompts"], "Choose a validation row from 2048 through 2111")
    with np.load(ROOT / "evidence/distortion/grid-101-warm.npz", allow_pickle=False) as bank:
        check(sha(ckpt) == str(bank["sha256"]), "Wrong policy")
        x = np.repeat(bank["prompts"][i : i + 1], spec["launch"], axis=0)
        groups = bank["actions"][i].astype(np.int64)
        history = RunningProducts()
        estimates = []
        for b, actions in enumerate(groups):
            tape = replay(policy.task, x, actions)
            logp = policy(*(torch.from_numpy(t) for t in (x, actions, tape.legal)))
            rng = np.random.default_rng([*streams, b, 1])
            update(history, logp, tuple(policy.parameters()), tape.rewards, tape.lengths, rng)
            if history.count in cfg["groups"]:
                j = len(estimates)
                for measured, name in zip(history.record(), ("full", "diag"), strict=True):
                    np.testing.assert_allclose(measured.item(), bank[name][i, j, 1, 1], atol=1e-8)
                estimates.append([history.count, *[v.item() for v in history.estimate()]])
    with np.load(ROOT / "evidence/population/grid-101-warm.npz", allow_pickle=False) as ref:
        check(str(ref["sha256"]) == sha(ckpt), "Wrong exhaustive reference")
        u = np.array([-1.0, 1.0])
        target = float(u @ ref["gram"][i] @ u)
    return target, estimates


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row", type=int, default=2050, help="Grid validation row, 2048 to 2111")
    opt = parser.parse_args()
    target, estimates = measure(opt.row)
    print("Squared distance between the two mean gradients.")
    print(f"All-path reference at grid row {opt.row}   {target:.6g}")
    print("Groups   Plug-in estimate    Cross-products")
    for count, raw, corrected in estimates:
        print(f"{count:6d}{raw:19.6g}{corrected:18.6g}")
    print("The cross-product estimate removes the self-products and can be negative.")
    print("The rows share draws. The identity concerns the average over new draws.")
