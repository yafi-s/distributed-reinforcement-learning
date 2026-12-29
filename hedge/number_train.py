"""On-policy training of Qwen3's final RMS scales with a restricted decoder.

Only activations upstream of the changing scales are cached. In every batch
the parameters, normalization, branch probabilities and score graph are live.
"""

from __future__ import annotations

import argparse
import hashlib
import multiprocessing as mp
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .model import configure
from .numbers import SAMPLED, credit, expected_coefficients, filename, streams
from .records import system
from .wire import check, dump, read, sha


def restricted(logits):
    """Ten first-digit choices. After 1..9, choose a digit or end (column 10)."""
    check(logits.ndim == 3 and logits.shape[1:] == (10, 11), "Wrong decoder dimensions")
    first = torch.log_softmax(logits[:, 0, :10], -1)
    follow = torch.log_softmax(logits[:, 1:], -1)
    prefix = first[:, 1:, None] + follow
    # Numeric order 0, 1,...,9, 10,...,99. The end token is forced after
    # zero and after a second digit, so it adds zero to those log scores.
    logp = torch.cat((first[:, :1], prefix[:, :, 10], prefix[:, :, :10].flatten(1)), 1)
    return first, follow, logp


def project(z, gamma, head):
    return restricted((z * gamma) @ head.T)


def _choose(logp, u):
    cdf = np.cumsum(logp.detach().exp().numpy(), axis=-1)
    cdf /= cdf[..., -1:]
    return (cdf <= u[..., None]).sum(-1)


def sample(first, follow, draws):
    check(
        draws.ndim == 3
        and draws.shape[0] == len(first)
        and draws.shape[2] == 2
        and ((draws >= 0) & (draws < 1)).all(),
        "Need two independent action uniforms per candidate",
    )
    digit = _choose(first[:, None, :], draws[:, :, 0])
    # A dummy draw on the 1 branch for a forced stop at zero is ignored.
    branch = follow.detach()[np.arange(len(first))[:, None], (digit - 1).clip(min=0)]
    second = _choose(branch, draws[:, :, 1])
    return np.where((digit == 0) | (second == 10), digit, 10 * digit + second).astype(np.uint8)


def exact_loss(logp, gold, arm):
    """Negative ascent surrogate integrated over response and scheduling draws."""
    p = logp.exp()
    y = torch.as_tensor(gold, dtype=torch.long)[:, None]
    errors = p.scatter(1, y, 0.0)
    mass = torch.stack((p.gather(1, y)[:, 0], errors[:, :10].sum(1), errors[:, 10:].sum(1)), 1)
    coeff = expected_coefficients(arm, mass.detach().numpy(), gold < 10)
    return -(mass * torch.from_numpy(coeff)).sum(1).mean()


@dataclass
class Bank:
    train: torch.Tensor
    test: torch.Tensor
    train_gold: np.ndarray
    test_gold: np.ndarray
    gamma: torch.Tensor
    head: torch.Tensor
    identity: str


def load_bank(folder, cfg):
    info = read(folder / "inputs.json")
    check(info["config"] == cfg, "Cache does not match this study")
    tensors = {}
    for name, shape in {
        "train": (cfg["train_size"], 10, 1024),
        "test": (cfg["test_size"], 10, 1024),
        "gamma": (1024,),
        "head": (11, 1024),
    }.items():
        path = folder / f"{name}.npy"
        check(sha(path) == info["arrays"][name], f"Changed cache file {path.name}")
        a = np.load(path, allow_pickle=False)
        check(a.dtype == np.float32 and a.shape == shape and np.isfinite(a).all(), "Invalid tensor")
        tensors[name] = torch.from_numpy(a).double()
    for split in ("train", "test"):
        tensors[split + "_gold"] = np.asarray(info["rows"][split]["targets"], dtype=np.int64)
    return Bank(**tensors, identity=sha(folder / "inputs.json"))


@torch.no_grad()
def evaluate(bank, gamma):
    chunks = []
    for x in bank.test.split(128):
        fst, nxt, full = project(x, gamma, bank.head)
        d = fst.argmax(1)
        b = nxt.argmax(2)[torch.arange(len(x)), (d - 1).clamp_min(0)]
        greedy = torch.where((d == 0) | (b == 10), d, 10 * d + b)
        chunks.append((full.exp(), greedy))
    p, greedy = [torch.cat(seq).numpy() for seq in zip(*chunks, strict=True)]
    check(np.allclose(p.sum(1), 1, rtol=0, atol=1e-12), "Incomplete answer space")
    return dict(
        correct=p[np.arange(len(p)), bank.test_gold],
        short=p[:, :10].sum(1),
        greedy=greedy.astype(np.uint8),
    )


def train(bank, cfg, seed, arm, rate):
    """Return all restricted outputs and the change to the actual final gamma."""
    indices, uniforms, schedule = streams(cfg, seed)
    gamma = torch.nn.Parameter(bank.gamma.clone())
    optimizer = torch.optim.AdamW(
        [gamma], lr=rate, betas=(0.9, 0.95), eps=1e-8, weight_decay=0, foreach=False
    )
    trace = hashlib.sha256()
    answers = []
    stats = np.empty((cfg["steps"], 3))
    for t, idx in enumerate(indices):
        gold = bank.train_gold[idx]
        optimizer.zero_grad(set_to_none=True)
        first, follow, logp = project(bank.train[idx], gamma, bank.head)
        if arm in SAMPLED:
            y = sample(first, follow, uniforms[t])
            answers.append(y)
            w = credit(cfg, arm, y, gold, schedule, trace)
            loss = (
                -(logp.gather(1, torch.as_tensor(y, dtype=torch.long)) * torch.from_numpy(w))
                .sum(1)
                .mean()
            )
        else:
            loss = exact_loss(logp, gold, arm)
        loss.backward()
        p = logp.detach().exp().numpy()
        stats[t] = (
            p[np.arange(len(gold)), gold].mean(),
            p[:, :10].sum(1).mean(),
            gamma.grad.norm().item(),
        )
        optimizer.step()
    delta = (gamma.detach() - bank.gamma).numpy()
    check(np.isfinite(delta).all() and np.isfinite(stats).all(), "Non-finite update")
    return dict(
        seed=seed,
        rate=rate,
        arm=arm,
        bank=bank.identity,
        answers=np.asarray(answers, np.uint8),
        trace=trace.hexdigest(),
        steps=stats,
        delta=delta,
        **evaluate(bank, gamma),
    )


def persist(path, record, compare=False):
    if compare or path.exists():
        with np.load(path, allow_pickle=False) as saved:
            check(set(saved.files) == set(record), "Result schema changed")
            for name, value in record.items():
                check(np.array_equal(saved[name], value), f"Different {name} in {path.name}")
    else:
        temp = path.with_suffix(".partial")
        with temp.open("wb") as stream:
            np.savez_compressed(stream, **record)
        temp.replace(path)


def _init(cache, cfg):
    global _BANK
    configure(601)
    _BANK = load_bank(cache, cfg)


def _fit(args):
    cfg, dest, seed, rate, arm, compare = args
    path = dest / filename(rate, seed, arm)
    if compare or not path.exists():
        result = train(_BANK, cfg, seed, arm, cfg["rates"][rate])
        persist(path, result, compare)
    return path.name


def run(cache, folder, cfg, jobs, compare, seeds):
    configure(601)
    bank = load_bank(cache, cfg)
    trials = folder / "trials"
    if compare or (folder / "inputs.json").exists():
        check(
            bank.identity == sha(folder / "inputs.json") and read(folder / "config.json") == cfg,
            "New training inputs require a fresh run directory",
        )
    else:
        trials.mkdir(exist_ok=True, parents=True)
        dump(folder / "config.json", cfg)
        dump(folder / "system.json", system())
        shutil.copyfile(cache / "inputs.json", folder / "inputs.json")
    persist(folder / "initial.npz", dict(bank=bank.identity, **evaluate(bank, bank.gamma)), compare)
    del bank
    check(set(seeds) <= set(cfg["seeds"]), "Unplanned training seed")
    tasks = [
        (cfg, trials, s, rate, arm, compare)
        for s in seeds
        for rate in cfg["rates"]
        for arm in cfg["methods"]
    ]
    with ProcessPoolExecutor(
        max_workers=jobs,
        mp_context=mp.get_context("spawn"),
        initializer=_init,
        initargs=(cache, cfg),
    ) as ex:
        for name in ex.map(_fit, tasks):
            print("repeated" if compare else "finished", name, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--config", type=Path, default=Path("configs/numbers.json"))
    cli.add_argument("--compare", action="store_true")
    cli.add_argument("--seeds", type=int, nargs="+")
    cli.add_argument("--jobs", type=int, default=1)
    args = cli.parse_args()
    cfg = read(args.config)
    run(args.cache, args.folder, cfg, args.jobs, args.compare, args.seeds or cfg["seeds"])
