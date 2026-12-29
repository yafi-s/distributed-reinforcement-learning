"""Repeated gradient measurements on fixed QA batches, with and without clipping.

Only collection needs a model. The numerical record stores all cross-products
of four full adapter gradients through 24 independent collections. This is
enough to recompute both the raw statistics and global norm clipping.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..wire import check, equivalent, read, sha
from . import archive, benchmark, data, design, stats, validate


def specification(reference, configs):
    cfg, spec = (read(configs / name) for name in ("qa.json", "qa-shift.json"))
    check(spec["arms"] == ["uniform", "race", "audit", "census"], "Changed contrast order")
    fit = archive.get_fit(reference, cfg, 701, "uniform")
    bank = read(reference / "pilot/index.json")
    check(archive.ident(bank) == fit["bank"], "Mismatched source for shift experiment")
    idx = dict(
        source=fit["bank"],
        parameters=fit["parameters"],
        design=archive.ident(spec),
        config=archive.ident(cfg),
        models=dict(base=fit["start"], preselect=fit["checkpoints"]["steps"]["model"]),
        population=bank["splits"]["pilot"]["count"],
    )
    return cfg, spec, idx


def sample_rows(spec, cfg, batch, population):
    rng = np.random.default_rng([spec["tape"], batch, 0])
    return rng.choice(population, size=cfg["batch"], replace=False)


def collect(decoder, tk, questions, spec, cfg, batch):
    import torch

    from . import learn, policy
    from .score import grade

    params = tuple(learn.trainable(decoder.model).values())
    memory = learn.make_memory(decoder.model, questions)
    seed = spec["tape"] + batch
    logs = []
    n = len(spec["arms"])
    raw = np.empty((spec["repeats"] * n, sum(p.numel() for p in params)), dtype=np.float64)
    for i in range(spec["repeats"]):
        draw = policy.generate(decoder, memory, design.roll(seed, i, cfg), cfg["temperature"])
        grades = grade(tk, questions, draw.tokens)
        weights = []
        for j, arm in enumerate(spec["arms"]):
            w = design.decision(seed, i, arm, draw.lengths, grades.reward).weights
            weights.append(w.astype(np.float32))
            gain = (draw.logp * torch.from_numpy(weights[-1])).sum() / len(questions)
            grads = torch.autograd.grad(gain, params, retain_graph=j < n - 1)
            raw[n * i + j] = torch.cat([g.flatten() for g in grads]).numpy()
        logs.append(
            dict(
                coefficients=np.stack(weights),
                actions=learn.actions_id(draw.tokens),
                flags=design.codes(grades),
                lengths=draw.lengths.astype(np.uint8),
            )
        )
    products = raw @ raw.T
    return dict(
        triangle=products[np.tril_indices(len(products))],
        **{k: np.stack([row[k] for row in logs]) for k in logs[0]},
    )


def path_for(folder, tag, batch):
    return folder / f"{tag}-{batch:02d}.npz"


def identity(idx, spec, cfg, tag, batch):
    return dict(
        study=archive.ident(idx),
        model=idx["models"][tag],
        batch=batch,
        rows=sample_rows(spec, cfg, batch, idx["population"]).tolist(),
    )


def _init(root, reference, weights, folder, spec, cfg, idx):
    from . import learn, policy

    global worker
    policy.cpu()
    bank = data.questions(root, "pilot")
    check(archive.ident(data.bank_info(root)) == idx["source"], "Different pilot bank")
    decoders = {}
    for tag in spec["policies"]:
        model = benchmark.comparison_model(root, reference, weights, cfg, tag)
        check(learn.weight_id(model) == idx["models"][tag], "Wrong gradient probe")
        decoders[tag] = policy.Decoder(model, cfg["limit"])
    worker = decoders, bank, data.tokenizer(root), folder, spec, cfg, idx


def _run(key):
    start = time.monotonic()
    tag, batch = key
    decoders, bank, tk, folder, spec, cfg, idx = worker
    meta = identity(idx, spec, cfg, tag, batch)
    questions = [bank[i] for i in meta["rows"]]
    arrays = collect(decoders[tag], tk, questions, spec, cfg, batch)
    audit(arrays, spec, cfg, batch)
    path = path_for(folder, tag, batch)
    receipt = dict(meta, sha256=archive.array_file(path, arrays))
    archive.commit(path.with_suffix(".json"), receipt)
    print(tag, batch, "seconds", round(time.monotonic() - start, 2), flush=True)


def generate(root, reference, weights, folder, configs, jobs, batches=None):
    data.fetch(root)
    cfg, spec, idx = specification(reference, configs)
    folder.mkdir(exist_ok=True, parents=True)
    manifest = folder / "index.json"
    if manifest.exists():
        check(read(manifest) == idx, "Different shift study present")
    else:
        archive.commit(manifest, idx)
    choose = range(spec["batches"]) if batches is None else batches
    check(
        len(set(choose)) == len(choose) and set(choose) <= set(range(spec["batches"])),
        "Invalid batch selection",
    )
    pending = []
    for batch in choose:
        for tag in spec["policies"]:
            file = path_for(folder, tag, batch)
            if file.with_suffix(".json").exists():
                load(folder, spec, cfg, idx, tag, batch)
            else:
                pending.append((tag, batch))
    if not pending:
        return
    args = root, reference, weights, folder, spec, cfg, idx
    if jobs == 1:
        _init(*args)
        for key in pending:
            _run(key)
    else:
        with ProcessPoolExecutor(
            jobs, mp_context=mp.get_context("spawn"), initializer=_init, initargs=args
        ) as pool:
            list(pool.map(_run, pending))


def load(folder, spec, cfg, idx, tag, batch):
    path = path_for(folder, tag, batch)
    meta = dict(identity(idx, spec, cfg, tag, batch), sha256=sha(path))
    check(read(path.with_suffix(".json")) == meta, "Shift receipt mismatch")
    return audit(archive.arrays(path), spec, cfg, batch)


def audit(arrays, spec, cfg, batch):
    """Verify selection independently, then reconstruct the symmetric Gram matrix."""
    m, n = spec["repeats"], len(spec["arms"])
    b, k = cfg["batch"], cfg["tickets"]
    lengths, flags = arrays["lengths"], arrays["flags"]
    actions, coefficients = arrays["actions"], arrays["coefficients"]
    check(lengths.shape == (m, b, k), "Incorrect pool size")
    validate.outcomes(lengths, flags, cfg["limit"])
    check(actions.shape == (m,) and validate.valid_hashes(actions), "Invalid action digests")
    check(coefficients.shape == (m, n, b, k) and coefficients.dtype == np.float32, "Bad weights")
    masks = validate.random_masks(lengths, spec["tape"] + batch, "race")
    y = (flags.reshape(-1, k) & design.HIT).astype(float)
    for i, arm in enumerate(spec["arms"]):
        _, expected = validate.enumerate_rule(arm, *masks, y)
        check(
            np.allclose(expected, coefficients[:, i].reshape(-1, k), atol=1e-7, rtol=0),
            "Shift coefficients differ",
        )

    triangle = arrays["triangle"]
    dim = m * n
    check(
        triangle.dtype == np.float64
        and triangle.shape == (dim * (dim + 1) // 2,)
        and np.isfinite(triangle).all(),
        "Invalid dot products",
    )
    matrix = np.empty((dim, dim), dtype=float)
    left, right = np.tril_indices(dim)
    matrix[left, right] = matrix[right, left] = triangle
    check(
        (matrix.diagonal() >= 0).all() and np.linalg.eigvalsh(matrix)[0] >= -1e-8,
        "Infeasible Gram matrix",
    )
    zero = (coefficients.reshape(dim, -1) == 0).all(1)
    check((matrix[zero] == 0).all(), "Gradient on zero coefficients")
    return matrix


def products(gram, n, clip=None):
    """Pair different collections of the same fixed batch to remove self-products."""
    m = len(gram) // n
    check(m >= 2 and gram.shape == (m * n, m * n), "Wrong product dimensions")
    if clip is not None:
        scale = np.minimum(1.0, clip / (np.sqrt(gram.diagonal()) + 1e-6))
        gram = gram * np.outer(scale, scale)
    g = gram.reshape(m, n, m, n)
    total = g.sum(axis=(0, 2))
    within = np.einsum("iaib->ab", g)
    plugin = total / (m * m)
    cross = (total - within) / (m * (m - 1))
    return plugin, cross


def distances(values):
    """Expected squared displacement from the mean of arm zero for each arm."""
    return values.diagonal(axis1=-2, axis2=-1) + values[:, 0, 0, None] - 2 * values[:, 0]


def summarize(matrices, spec, cfg):
    names = spec["arms"]
    n = len(names)
    freq = np.stack([matrix.diagonal() > cfg["clip_norm"] ** 2 for matrix in matrices])
    result = dict(
        clipped_pct=dict(zip(names, (100 * freq.reshape(-1, n).mean(0)).tolist(), strict=True))
    )
    for label, cap in [("raw", None), ("clipped", cfg["clip_norm"])]:
        plugin, cross = np.stack([products(g, n, cap) for g in matrices], axis=1)
        shift = distances(cross)
        rows = {}
        for j, name in enumerate(names[1:], 1):
            d = shift[:, j]
            leave = (d.sum() - d) / (len(d) - 1)
            rows[name] = dict(
                plugin=float(distances(plugin)[:, j].mean()),
                squared=stats.interval(d),
                projection=stats.interval(cross[:, 0, j] - cross[:, 0, 0]),
                min_leave_one=float(leave.min()),
                max_leave_one=float(leave.max()),
            )
        result[label] = dict(signal=stats.interval(cross[:, 0, 0]), contrasts=rows)
    return result


def verify(reference=Path("evidence/qa"), configs=Path("configs"), folder=None, write=False):
    cfg, spec, idx = specification(reference, configs)
    folder = folder or reference / "shift"
    check(read(folder / "index.json") == idx, "Gradient study index differs")
    result = {}
    for tag in spec["policies"]:
        matrices = [load(folder, spec, cfg, idx, tag, j) for j in range(spec["batches"])]
        summary = summarize(matrices, spec, cfg)
        result[tag] = summary
        for name in ("raw", "clipped"):
            effect = summary[name]["contrasts"]["race"]["squared"]
            print(
                f"{tag} {name} Race squared shift {effect['mean']:.5g} [{effect['low']:.5g}, {effect['high']:.5g}]"
            )
    if write:
        archive.commit(folder / "summary.json", result)
    else:
        check(equivalent(read(folder / "summary.json"), result), "Shift results changed")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--generate", type=Path, metavar="SOURCE")
    cli.add_argument("--reference", type=Path, default=Path("evidence/qa"))
    cli.add_argument("--weights", type=Path, default=Path("examples/qa-adapters"))
    cli.add_argument("--output", type=Path)
    cli.add_argument("--jobs", type=int, default=1)
    cli.add_argument("--batches", type=int, nargs="+")
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    if args.batches and (args.write or not args.generate):
        cli.error("--batches is only for partial generation")
    if args.generate:
        if args.output is None:
            cli.error("--generate requires a separate output directory")
        generate(
            args.generate,
            args.reference,
            args.weights,
            args.output,
            Path("configs"),
            args.jobs,
            args.batches,
        )
    if not args.batches:
        verify(args.reference, folder=args.output, write=args.write)
