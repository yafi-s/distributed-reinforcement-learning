"""Exhaustive gradient measurements on a fixed set of small causal policies.

Generating these files uses PyTorch. Checking bins, counts, contractions,
checkpoint identities and reductions uses NumPy and SciPy.
"""

from __future__ import annotations

import argparse
import math
import time
from itertools import product
from pathlib import Path

import numpy as np

from .race import contracts
from .tasks import load, task_for
from .tree import enumerate_paths, population
from .wire import check, dump, equivalent, read, sha


def _policies(cfg):
    return product(cfg["seeds"], cfg["arms"], cfg["tasks"])


def _name(seed, arm, task):
    return f"{task}-{seed}-{arm}.npz"


def _sensitivity(seed, arm):
    return 3 if seed == 101 and arm == "warm" else 0


def _compare(row, grad, reference, other):
    """Precision check made while both full-parameter directions are in memory."""
    norms = np.linalg.norm(other, axis=1)
    error = np.linalg.norm(other - grad, axis=1) / np.maximum(1e-10, norms)
    return np.r_[
        float(reference["raw_mass"]),
        np.abs(reference["joint"] - row["joint"]).sum(),
        error,
    ]


def measure(root, folder, cfg, seeds):
    from .model import configure
    from .records import load_policy, system

    folder.mkdir(parents=True, exist_ok=True)
    spec = read(root / "study.json")
    if (folder / "config.json").exists():
        check(read(folder / "config.json") == cfg, "Exhaustive evaluation settings changed")
    else:
        dump(folder / "config.json", cfg)
        dump(folder / "system.json", system())
    check(set(seeds) <= set(cfg["seeds"]) and cfg["temperature"] == 1, "Unexpected selection")
    configure(101)
    lo = cfg["validation_start"]
    hi = lo + cfg["prompts"]
    for seed, arm, task in _policies(cfg):
        if seed not in seeds:
            continue
        step = spec["tasks"][task]["warm"] if arm == "warm" else spec["steps"]
        checkpoint = root / task / str(seed) / arm / f"step-{step}.npz"
        identity = sha(checkpoint)
        valid = sha(root / "data" / f"{task}-valid.npz")
        dest = folder / _name(seed, arm, task)
        if dest.exists():
            with np.load(dest, allow_pickle=False) as archive:
                check(
                    str(archive["sha256"]) == identity and str(archive["validation"]) == valid,
                    "Changed model or validation inputs",
                )
            continue
        model = load_policy(checkpoint).eval()
        prompts = load(root / "data", model.task, "valid", hi).prompts[lo:hi]
        check(len(prompts) == cfg["prompts"] and model.task.name == task, "Wrong model or split")
        fp64 = load_policy(checkpoint).double().eval() if _sensitivity(seed, arm) else None
        rows = []
        total = 0.0
        checks = []
        start = time.monotonic()
        print(dest.name, "start", flush=True)
        for i, prompt in enumerate(prompts):
            tree = enumerate_paths(model.task, prompt)
            options = dict(n=cfg["launch"], k=cfg["keep"], chunk=cfg["path_chunk"], tree=tree)
            row, directions = population(model, prompt, **options)
            if i < _sensitivity(seed, arm):
                ref, other = population(fp64, prompt, **options)
                checks.append(_compare(row, directions, ref, other))
                del other
            total += directions
            rows.append(row)
            if (i + 1) % 4 == 0 or i == 0:
                print(dest.name, i + 1, f"{time.monotonic() - start:.1f}s", flush=True)
        tmp = dest.with_suffix(".partial")
        with tmp.open("wb") as f:
            np.savez_compressed(
                f,
                sha256=identity,
                validation=valid,
                prompts=prompts,
                mean_gram=total @ total.T / len(prompts) ** 2,
                fp64=np.asarray(checks).reshape(-1, 4),
                **{name: np.stack([q[name] for q in rows]) for name in rows[0]},
            )
        tmp.replace(dest)
        print(dest.name, "complete", flush=True)


def _psd(gram):
    check(
        gram.shape[-2:] == (2, 2)
        and np.isfinite(gram).all()
        and np.allclose(gram, gram.swapaxes(-1, -2), rtol=1e-11, atol=1e-13)
        and np.linalg.eigvalsh(gram).min() >= -1e-10,
        "Invalid gradient Gram matrix",
    )


def _cos(gram):
    denom = math.sqrt(float(gram[0, 0]) * float(gram[1, 1]))
    return float(gram[1, 0]) / denom if denom else None


def metrics(gram):
    """Preselect, Race. Sum dot products before dividing, within the same model."""
    _psd(gram)
    ref, dot, fast = gram[:, 0, 0], gram[:, 0, 1], gram[:, 1, 1]
    ok = (ref > 1e-20) & (fast > 1e-20)
    cosine = dot[ok] / np.sqrt(ref[ok] * fast[ok])
    check(ref.sum() > 0 and len(cosine), "Degenerate reference")
    return dict(
        prompts=len(gram),
        projection=float(dot.sum() / ref.sum()),
        relative_bias=float(np.sqrt(np.maximum(0, ref + fast - 2 * dot).sum() / ref.sum())),
        negative=int((cosine < -1e-6).sum()),
        excluded=int((~ok).sum()),
        cosine_quantiles=np.percentile(cosine, [0, 25, 50, 75, 100]).tolist(),
    )


def _verify(data, cfg, ref, seed, arm, task, prompts, counts):
    _psd(data["mean_gram"])
    check(data["mean_gram"].shape == (2, 2), "Wrong dimension for average gradients")
    size = len(prompts)
    check(
        np.array_equal(data["prompts"], prompts)
        and np.array_equal(data["counts"], counts)
        and data["gram"].shape == (size, 2, 2)
        and str(data["sha256"]) == ref["sha256"]
        and data["raw_mass"].shape == (size,)
        and np.max(np.abs(data["raw_mass"] - 1)) < 1e-5,
        "Wrong input, counts, dimensions or normalization",
    )
    mass = data["joint"]
    check(
        counts.shape == mass.shape
        and np.all(mass[counts == 0] == 0)
        and np.max(np.abs(mass.sum((1, 2)) - 1)) < 1e-12,
        "Invalid termination distribution",
    )
    orders = [contracts(m, cfg["launch"], cfg["keep"]) for m in mass]
    for key, expected in zip(("contraction", "law"), zip(*orders, strict=True), strict=True):
        check(np.allclose(data[key], expected, rtol=1e-11, atol=1e-13), "Integration drift")
    mean = data["mean_gram"]
    check(
        np.linalg.eigvalsh(data["gram"].mean(0) - mean).min() >= -1e-9,
        "Squared norm of mean exceeds mean squared norm",
    )
    precision = data["fp64"]
    check(
        precision.shape == (_sensitivity(seed, arm), 4)
        and np.isfinite(precision).all()
        and (np.abs(precision[:, 0] - 1) < 1e-10).all()
        and (precision[:, 1:] >= 0).all(),
        "Wrong precision check",
    )
    return dict(
        task=task,
        seed=seed,
        arm=arm,
        success=float(mass[:, :, 1].sum(1).mean()),
        race_success=float((data["law"].sum(1) @ np.arange(cfg["keep"] + 1)).mean() / cfg["keep"]),
        paths=int(counts.sum()),
        mean_cosine=_cos(mean),
        max_mass_error=float(np.max(np.abs(data["raw_mass"] - 1))),
        **metrics(data["gram"]),
    )


def summarize(evidence, cfg, records):
    folder = evidence / "population"
    check(read(folder / "config.json") == cfg, "Exhaustive design changed")
    validation = read(evidence / "study/data.json")
    examples = read(evidence / "examples.json")
    selected = {(r["seed"], r["arm"], r["task"]): r for r in records if r["endpoint"] == "steps"}
    grouped = {}
    info = []
    precision = []
    for task in cfg["tasks"]:
        bank = examples[task]
        check(
            [r["row"] for r in bank]
            == list(range(cfg["validation_start"], cfg["validation_start"] + cfg["prompts"])),
            "Unexpected prompt selection",
        )
        prompts = np.array([r["prompt"] for r in bank])
        counts = np.stack([enumerate_paths(task_for(task), p).counts() for p in prompts])
        for arm in cfg["arms"]:
            all_grams = []
            for seed in cfg["seeds"]:
                key = (seed, arm, task)
                with np.load(folder / _name(*key), allow_pickle=False) as f:
                    data = dict(f)
                check(str(data["validation"]) == validation[f"{task}-valid.npz"], "Wrong dataset")
                info.append(_verify(data, cfg, selected[key], *key, prompts, counts))
                all_grams.append(data["gram"])
                precision.extend(data["fp64"])
            grouped.setdefault(task, {})[arm] = metrics(np.concatenate(all_grams))
    checks = np.array(precision)
    return dict(
        groups=grouped,
        policies=info,
        rows=sum(r["prompts"] for r in info),
        total_paths=sum(r["paths"] for r in info),
        max_mass_error=max(r["max_mass_error"] for r in info),
        precision=dict(
            rows=len(checks),
            max_mass_error=float(np.max(np.abs(checks[:, 0] - 1))),
            max_l1=float(checks[:, 1].max()),
            max_gradient_relative_error=checks[:, 2:].max(axis=0).tolist(),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path, help="Evidence folder")
    cli.add_argument("--root", type=Path, default=Path("runs/main"))
    cli.add_argument("--config", type=Path, default=Path("configs/population.json"))
    cli.add_argument("--generate", action="store_true")
    cli.add_argument("--seeds", type=int, nargs="+")
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    settings = read(args.config)
    if args.generate:
        measure(args.root, args.path / "population", settings, args.seeds or settings["seeds"])
    if args.write or not args.generate:
        from .report import verify

        raw, _ = verify(args.path / "study")
        out = summarize(args.path, settings, raw)
        target = args.path / "population/summary.json"
        if args.write:
            dump(target, out)
        else:
            check(equivalent(out, read(target)), "Population analysis differs")
        print(out["rows"], "prompts,", out["total_paths"], "complete paths")
