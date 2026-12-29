"""Replay a real multi-process run in one process, independent of timing.

Use the published order of accepted actions, the original warm weights and
a deterministic optimizer. Compare every model + optimizer digest and verify
that the captured answers follow the per-ticket random streams.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from .decode import evaluate, replay, sample
from .journal import snapshot
from .model import configure
from .records import load_policy, save_policy
from .tasks import load
from .trace import verify
from .train import optimizer
from .wire import check, sha, unpack


def repeat_update(model, opt, train, cfg, i, step, *, check_tapes=True):
    """Run a single recorded decision, with independent action and gradient checks."""
    rng = np.random.default_rng([cfg["seed"], i, 822])
    prompts = train.prompts[rng.integers(len(train), size=cfg["batch"])]
    tokens, answers, weights = [], [], []
    for row, x in zip(step["groups"], prompts, strict=True):
        check(np.array_equal(row["prompt"], x), "Unexpected prompt")
        rng = np.random.default_rng([cfg["seed"], i, row["group"]])
        u = rng.random((cfg["rule"]["n"], model.task.horizon))
        for j, slot in enumerate(row["accepted"]):
            if check_tapes:
                # Keep batch size one, exactly as on the worker. Changing
                # the GEMM shape can change floating-point rounding.
                actual = sample(model, x[None], u[[slot]])
                check(np.array_equal(row["actions"][j], actual.actions[0]), "Off-tape response")
            tokens.append(x)
            answers.append(row["actions"][j])
            weights.append(row["weights"][j])
    batch = replay(model.task, np.array(tokens), np.array(answers))
    opt.zero_grad(set_to_none=True)
    lp = model(
        torch.from_numpy(np.array(tokens)),
        torch.from_numpy(batch.actions),
        torch.from_numpy(batch.legal),
    )
    loss = -(lp * torch.tensor(weights, dtype=lp.dtype)).sum() / cfg["batch"]
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
    check(norm.item() == step["grad_norm"], f"Non-reproducible gradient at step {i + 1}")
    opt.step()


def retrace(bundle: dict, start: Path, data: Path, *, check_tapes=True):
    checked = verify(bundle)
    cfg = json.loads(bundle["settings"])
    check(cfg["initial"] == sha(start), "Wrong warm checkpoint")
    check(cfg["data"] == sha(data / f"{cfg['task']}-train.npz"), "Wrong data")
    configure(cfg["seed"])
    model = load_policy(start)
    opt = optimizer(model, cfg["lr"])
    train = load(data, model.task, "train")
    for i, text in enumerate(bundle["steps"]):
        step = json.loads(text)
        repeat_update(model, opt, train, cfg, i, step, check_tapes=check_tapes)
        with io.BytesIO() as buf:
            snapshot(buf, model, opt)
            state = hashlib.sha256(buf.getbuffer()).hexdigest()
        check(state == step["state_sha256"], f"State differs at step {i + 1}")
    with tempfile.TemporaryDirectory() as folder:
        final = save_policy(Path(folder) / "policy.npz", model)
    check(final == checked["policy"], "Unexpected final checkpoint")
    valid = load(data, model.task, "valid", 512)
    metrics = json.loads(bundle["result"])
    check(metrics["greedy"] == evaluate(model, valid), "Invalid greedy evaluation")
    check(metrics["sampled"] == evaluate(model, valid, seed=7931), "Invalid sampled evaluation")
    return dict(
        states=len(checked["states"]),
        responses=checked["counts"]["accepted"] if check_tapes else 0,
        policy=final,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trace", type=Path)
    cli.add_argument("start", type=Path)
    cli.add_argument("--data", type=Path, default=Path("runs/main/data"))
    cli.add_argument(
        "--skip-tapes", action="store_true", help="Replay training only, skip generation"
    )
    args = cli.parse_args()
    print(retrace(unpack(args.trace), args.start, args.data, check_tapes=not args.skip_tapes))
