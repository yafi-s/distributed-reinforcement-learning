"""Validate streaming population-shift estimates against exhaustive gradients."""

from __future__ import annotations

import argparse
import itertools
import time
from pathlib import Path

import numpy as np

from .cross import RunningProducts, products, weights
from .families import execute
from .tasks import load
from .wire import check, dump, equivalent, read, sha


def _design(cfg, population):
    counts = cfg["groups"]
    check(
        sorted(set(counts)) == counts
        and min(counts) >= 2
        and cfg["directions"] == ["census", "race-census", "uniform-census"]
        and population["temperature"] == 1,
        "Invalid repeated-pool design",
    )
    return counts


def _names(population):
    return itertools.product(*(population[k] for k in ("seeds", "arms", "tasks")))


def key(cfg, spec, seed, arm, task, row):
    return [cfg["seed"], spec["tasks"].index(task), seed, spec["arms"].index(arm), row]


def _orders(reward, length, streams, k):
    values, head, plan = [], [], []
    for b, (y, t) in enumerate(zip(reward, length, strict=True)):
        w, sel = weights(y, t, k, np.random.default_rng([*streams, b, 1]))
        values.append(w)
        head.append(sel.early[0])
        plan.append(sel.planned[0])
    return np.stack(values), np.stack(head), np.stack(plan)


def directions(model, x, actions, legal, contrasts):
    """Three weighted backward passes. An identically zero row needs no pass."""
    import torch

    parameters = tuple(model.parameters())
    out = np.zeros((len(contrasts), sum(p.numel() for p in parameters)), dtype=np.float32)
    active = np.flatnonzero(np.any(contrasts != 0, axis=1))
    if len(active):
        logp = model(*(torch.from_numpy(value) for value in (x, actions, legal)))
        for i in active:
            score = torch.from_numpy(contrasts[i]).to(logp)
            grad = torch.autograd.grad(score @ logp, parameters, retain_graph=bool(i != active[-1]))
            out[i] = torch.cat([v.flatten() for v in grad]).detach().numpy()
    return out


def collect(model, prompt, streams, counts, n=8, k=4):
    from .decode import sample

    batches = max(counts)
    tapes = np.concatenate(
        [
            np.random.default_rng([*streams, b, 0]).random((n, model.task.horizon))
            for b in range(batches)
        ]
    )
    x = np.repeat(prompt[None], batches * n, axis=0)
    bank = sample(model, x, tapes)
    reward = bank.rewards.reshape(batches, n)
    length = bank.lengths.reshape(batches, n)
    w, head, plan = _orders(reward, length, streams, k)
    history = RunningProducts()
    records = []
    for b in range(batches):
        sel = slice(b * n, (b + 1) * n)
        history.add(directions(model, x[sel], bank.actions[sel], bank.legal[sel], w[b]))
        if history.count in counts:
            records.append(history.record())
    full, diag = zip(*records, strict=True)
    return dict(
        actions=bank.actions.reshape(batches, n, -1).astype(np.int8),
        rewards=reward,
        lengths=length.astype(np.int8),
        head=head,
        plan=plan,
        full=np.stack(full),
        diag=np.stack(diag),
    )


def generate(out, root, cfg, spec, seeds):
    from .model import configure
    from .records import load_policy, system

    counts = _design(cfg, spec)
    configure(101)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "config.json").exists():
        check(read(out / "config.json") == cfg, "Different design")
    else:
        dump(out / "config.json", cfg)
        dump(out / "system.json", system())
    study = read(root / "study.json")
    start = spec["validation_start"]
    check(set(seeds) <= set(spec["seeds"]), "Unknown seed")
    for seed, arm, task in _names(spec):
        if seed not in seeds:
            continue
        step = study["tasks"][task]["warm"] if arm == "warm" else study["steps"]
        model = root / task / str(seed) / arm / f"step-{step}.npz"
        digest = sha(model)
        dest = out / f"{task}-{seed}-{arm}.npz"
        if dest.exists():
            with np.load(dest, allow_pickle=False) as bank:
                check(str(bank["sha256"]) == digest, "Changed policy")
            continue
        policy = load_policy(model).eval()
        valid = load(root / "data", policy.task, "valid", start + spec["prompts"])
        rows = []
        began = time.monotonic()
        for i, prompt in enumerate(valid.prompts[start:]):
            streams = key(cfg, spec, seed, arm, task, i + start)
            rows.append(collect(policy, prompt, streams, counts, spec["launch"], spec["keep"]))
            if (i + 1) % 8 == 0 or i == 0:
                print(dest.name, i + 1, f"{time.monotonic() - began:.1f}s", flush=True)
        prompts = valid.prompts[start:]
        check(len(prompts) == spec["prompts"], "Incomplete validation set")
        payload = {k: np.stack([v[k] for v in rows]) for k in rows[0]}
        tmp = dest.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, sha256=digest, prompts=prompts, **payload)
        tmp.replace(dest)


def _inspect(bank, ref, cfg, spec, seed, arm, task):
    counts = _design(cfg, spec)
    prompts = bank["prompts"]
    check(
        str(bank["sha256"]) == str(ref["sha256"]) and np.array_equal(prompts, ref["prompts"]),
        "Repeated groups used different policies or prompts",
    )
    p, n, k = spec["prompts"], spec["launch"], spec["keep"]
    shape = (p, max(counts), n)
    matrices = (p, len(counts), 3, 3)
    a = bank["actions"]
    check(a.shape[:3] == shape and a.ndim == 4, "Wrong action count")
    y, t = execute(task, np.repeat(prompts, shape[1] * n, axis=0), a.reshape(-1, a.shape[-1]))
    y, t = y.reshape(shape), t.reshape(shape)
    check(np.array_equal(y, bank["rewards"]) and np.array_equal(t, bank["lengths"]), "Bad outcomes")
    total, diag = bank["full"], bank["diag"]
    for matrix in (total, diag):
        check(
            matrix.shape == matrices
            and np.isfinite(matrix).all()
            and np.allclose(matrix, matrix.swapaxes(-1, -2), rtol=1e-11, atol=1e-13),
            "Invalid product matrices",
        )
    size = np.array(counts)[None, :, None, None]
    for matrix in (
        total,
        np.diff(diag, axis=1, prepend=np.zeros_like(diag[:, :1])),
        size * diag - total,
    ):
        check(np.linalg.eigvalsh(matrix).min() >= -1e-7, "Inconsistent cumulative products")
    for i in range(p):
        streams = key(cfg, spec, seed, arm, task, spec["validation_start"] + i)
        w, head, plan = _orders(y[i], t[i], streams, k)
        check(
            np.array_equal(head, bank["head"][i]) and np.array_equal(plan, bank["plan"][i]),
            "Inconsistent plans or ties",
        )
        for j, b in enumerate(counts):
            zero = (w[:b] == 0).all(axis=(0, 2))
            check(
                (total[i, j, zero] == 0).all() and (diag[i, j, zero] == 0).all(),
                "A zero-weight row had a nonzero gradient",
            )


def compare(full, diag, reference, counts):
    """Sum over prompts before normalization. Each policy carries equal weight."""
    scale = float(reference[:, 0, 0].sum())
    check(scale > 0, "Degenerate reference")
    exact = reference.sum(0) / scale
    delta = np.array([-1.0, 1.0])
    truth = dict(
        distortion=float(delta @ exact @ delta), null=0.0, projection=float(exact[0, 1]), norm=1.0
    )
    estimates = []
    for j, b in enumerate(counts):
        raw, corrected = products(full[:, j].sum(0), diag[:, j].sum(0), b)
        for method, gram in (("plugin", raw), ("cross", corrected)):
            u = gram / scale
            estimates.append(
                dict(
                    groups=b,
                    method=method,
                    distortion=float(u[1, 1]),
                    null=float(u[2, 2]),
                    projection=1.0 + float(u[0, 1]),
                    norm=float(u[0, 0]),
                )
            )
    return dict(scale=scale, truth=truth, estimates=estimates)


def summarize(root, cfg, spec):
    folder = root / "distortion"
    counts = _design(cfg, spec)
    check(
        read(folder / "config.json") == cfg and read(root / "population/config.json") == spec,
        "Unexpected comparison",
    )
    policies = []
    aggregate = {}
    for seed, arm, task in _names(spec):
        name = f"{task}-{seed}-{arm}.npz"
        with (
            np.load(folder / name, allow_pickle=False) as a,
            np.load(root / "population" / name, allow_pickle=False) as r,
        ):
            bank, ref = dict(a), dict(r)
        _inspect(bank, ref, cfg, spec, seed, arm, task)
        row = compare(bank["full"], bank["diag"], ref["gram"], counts)
        policies.append(dict(task=task, seed=seed, arm=arm, **row))
        for m in row["estimates"]:
            for key in row["truth"]:
                k = (m["groups"], m["method"], key)
                aggregate.setdefault(k, []).append(m[key] - row["truth"][key])
    results = []
    for (b, method, metric), errors in aggregate.items():
        results.append(
            dict(
                groups=b,
                method=method,
                metric=metric,
                mean_error=float(np.mean(errors)),
                median_absolute_error=float(np.median(np.abs(errors))),
                negative=int(sum(e < 0 for e in errors)) if metric == "null" else None,
            )
        )
    return dict(
        policies=policies,
        groups=max(counts) * spec["prompts"] * len(policies),
        answers=max(counts) * spec["prompts"] * len(policies) * spec["launch"],
        errors=results,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--models", type=Path, default=Path("runs/main"))
    cli.add_argument("--config", type=Path, default=Path("configs/distortion.json"))
    cli.add_argument("--seeds", type=int, nargs="+")
    cli.add_argument("--generate", action="store_true")
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    cfg = read(args.config)
    spec = read(args.config.parent / cfg["design"])
    if args.generate:
        generate(args.root / "distortion", args.models, cfg, spec, args.seeds or spec["seeds"])
    if args.write or not args.generate:
        report = summarize(args.root, cfg, spec)
        file = args.root / "distortion/summary.json"
        if args.write:
            dump(file, report)
        else:
            check(equivalent(report, read(file)), "Different cross-group estimate")
        print("Verified", report["answers"], "complete samples", flush=True)
