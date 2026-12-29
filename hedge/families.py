"""Disaggregate terminal scores by training seed and held-out problem family.

The archives contain the sampled actions, so the analysis can independently
execute each response with only NumPy and SciPy. See docs/families.md.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .report import PRIMARY, interval
from .wire import check, dump, equivalent, read, sha, unpack


def family_ids(task, prompts):
    if task == "arithmetic":
        # Base 20 encodes the five sorted operands. The target is left out.
        return prompts[:, :5] @ (20 ** np.arange(5))
    check(task == "grid", "Unknown task")
    return (prompts == 1) @ (2 ** np.arange(16))


def _valid_prefix(actions):
    used = actions >= 0
    length = used.sum(axis=1)
    check(
        (length > 0).all()
        and actions.dtype == np.int8
        and (actions[~used] == -1).all()
        and (used == (np.arange(actions.shape[1]) < length[:, None])).all(),
        "Invalid response padding",
    )
    return length


def execute(task, prompts, actions):
    """Independent reward and grammar check. One prompt per row of actions."""
    lengths = _valid_prefix(actions)
    ids = np.arange(len(prompts))
    check(len(prompts) == len(actions), "Mismatched responses")
    if task == "arithmetic":
        check(
            actions.shape[1] == 6
            and ((actions[:, 0] >= 1) & (actions[:, 0] <= 5)).all()
            and (lengths >= 3).all()
            and (actions[ids, lengths - 1] == 0).all(),
            "Invalid arithmetic start or termination",
        )
        col = actions[:, 0] - 1
        value = prompts[ids, col].astype(np.int64)
        used = (1 << col).astype(np.int64)
        for j in range(1, 5):
            active = lengths > j + 1
            op, idx = divmod(actions[active, j] - 1, 5)
            bit = 1 << idx
            check(
                ((op >= 1) & (op <= 3)).all() and ((used[active] & bit) == 0).all(),
                "Invalid arithmetic program",
            )
            used[active] |= bit
            arg = prompts[active, idx]
            x = value[active]
            value[active] = np.choose(op - 1, [x + arg, x - arg, x * arg])
        return value == prompts[:, 5], lengths
    check(task == "grid" and actions.shape[1] == 10 and actions.max() <= 3, "Invalid grid tape")
    # Two coordinates avoid horizontal wraparound. Check the first terminal
    # time, including the case of a success on action ten.
    y, x = divmod((prompts == 2).argmax(axis=1), 4)
    win = np.zeros(len(ids), bool)
    for j in range(10):
        active = lengths > j
        move = actions[:, j]
        x += (move == 1).astype(int) - (move == 3)
        y += (move == 2).astype(int) - (move == 0)
        outside = (x < 0) | (x >= 4) | (y < 0) | (y >= 4)
        cell = prompts[ids, (4 * y + x).clip(0, 15)]
        terminal = outside | (cell == 1) | (cell == 3) | (j == 9)
        check(np.array_equal(terminal & active, lengths == j + 1), "Wrong end of grid path")
        win |= active & ~outside & (cell == 3)
    return win, lengths


def _generate(job):
    from .decode import sample
    from .model import configure
    from .records import load_policy

    root, folder, task, seed, steps, cfg = job
    dest = folder / f"{task}-{seed}.npz"
    files = [root / task / str(seed) / arm / f"step-{steps}.npz" for arm in cfg["arms"]]
    digests = [sha(file) for file in files]
    if dest.exists():
        with np.load(dest, allow_pickle=False) as f:
            check(f["policies"].tolist() == digests, "Existing record has different models")
        return dest.name
    configure(seed)
    with np.load(folder / f"{task}-test.npz", allow_pickle=False) as f:
        prompts = f["prompts"]
    policies = [load_policy(path).eval() for path in files]
    out = {}
    for key, spec in cfg["slices"].items():
        start, size = spec["start"], spec["size"]
        examples = prompts[start : start + size]
        check(len(examples) == size, "Not enough test rows")
        x = np.repeat(examples, cfg["samples"], axis=0)
        horizon = policies[0].task.horizon
        u = np.random.default_rng(seed + spec["tape_offset"]).random((len(x), horizon))
        slices = []
        for model in policies:
            seq = [
                sample(model, x[j : j + 256], u[j : j + 256]).actions for j in range(0, len(x), 256)
            ]
            slices.append(np.concatenate(seq).reshape(size, cfg["samples"], horizon))
        out[key] = np.stack(slices).astype(np.int8)
    temporary = dest.with_suffix(".tmp")
    with temporary.open("wb") as f:
        np.savez_compressed(f, policies=np.array(digests), **out)
    temporary.replace(dest)
    return dest.name


def generate(root, folder, cfg, jobs):
    """Write one crash-resumable archive per task and seed."""
    from .records import system

    study = read(root / "study.json")
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "config.json").exists():
        check(read(folder / "config.json") == cfg, "Configuration changed")
    else:
        dump(folder / "config.json", cfg)
        dump(folder / "environment.json", system())
    jobspec = []
    for task in study["tasks"]:
        name = f"{task}-test.npz"
        if not (folder / name).exists():
            shutil.copyfile(root / "data" / name, folder / name)
        check(sha(folder / name) == read(root / "data.json")[name], "Test split changed")
        jobspec.extend((root, folder, task, s, study["steps"], cfg) for s in study["seeds"])
    if jobs == 1:
        for spec in jobspec:
            print(_generate(spec), flush=True)
    else:
        with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as pool:
            for future in as_completed([pool.submit(_generate, spec) for spec in jobspec]):
                print(future.result(), flush=True)


def aggregate(successes, families):
    """Sum success counts for each training policy over each problem family."""
    names, index, counts = np.unique(families, return_inverse=True, return_counts=True)
    check(successes.shape[-1] == len(index), "Wrong number of prompts")
    total = np.stack(
        [np.bincount(index, weights=r) for r in successes.reshape(-1, len(index))]
    ).reshape(*successes.shape[:-1], len(names))
    return total, counts


def sensitivity(successes, families, cfg):
    """Crossed multinomial draws shared across arms, with prompt-count weighting."""
    n = successes.shape[1]
    samples = cfg["samples"]
    check(len(cfg["arms"]) == successes.shape[0] and n >= 2, "Invalid trial matrix")
    total, counts = aggregate(successes, families)
    nfamily = len(counts)
    index = {arm: i for i, arm in enumerate(cfg["arms"])}
    gaps = np.stack([total[index[a]] - total[index[b]] for a, b in PRIMARY])
    differences = gaps.sum(axis=2) * (100 / (samples * len(families)))
    rng = np.random.default_rng(cfg["seed"])
    values = []
    for i in range(0, cfg["resamples"], 256):
        b = min(256, cfg["resamples"] - i)
        seeds = rng.multinomial(n, np.full(n, 1 / n), size=b).astype(float)
        fam = rng.multinomial(nfamily, np.full(nfamily, 1 / nfamily), size=b).astype(float)
        numerator = np.sum((seeds @ gaps) * fam[None], axis=2)
        denominator = samples * n * (fam @ counts)
        values.append(100 * numerator / denominator)
    limits = np.percentile(np.concatenate(values, axis=1), [2.5, 97.5], axis=1)
    return dict(
        prompts=len(families),
        distinct_families=nfamily,
        prompts_per_family=[int(counts.min()), int(counts.max())],
        sampled_pct={arm: float(100 * successes[j].mean() / samples) for arm, j in index.items()},
        contrasts_pp=[
            dict(pair=f"{a}-{b}", seed=interval(differences[i]), crossed=limits[:, i].tolist())
            for i, (a, b) in enumerate(PRIMARY)
        ],
    )


def stopping_events(prompts, actions):
    """Post hoc. Could an earlier legal stop have returned the correct value?"""
    final, length = execute("arithmetic", prompts, actions)
    reached = final.copy()
    for count in (2, 3, 4):
        active = length > count + 1
        if active.any():
            earlier = actions[active].copy()
            earlier[:, count] = 0
            earlier[:, count + 1 :] = -1
            reached[active] |= execute("arithmetic", prompts[active], earlier)[0]
    return np.stack((final, reached, reached & ~final), axis=-1)


def _prefix_summary(values, arms):
    counts = np.stack(values)  # seeds, arms, measures in percent
    return {
        name: dict(
            means={a: float(counts[:, i, j].mean()) for i, a in enumerate(arms)},
            differences={
                left + "-" + right: interval(
                    counts[:, arms.index(left), j] - counts[:, arms.index(right), j]
                )
                for left, right in PRIMARY
            },
        )
        for j, name in enumerate(("success", "reached", "missed"))
    }


def _score(task, array, prompts, levels, n, samples, reference):
    size = len(prompts)
    horizon = 6 if task == "arithmetic" else 10
    check(array.shape == (n, size, samples, horizon), "Wrong response shape")
    repeated = np.repeat(prompts, samples, axis=0)
    result = []
    for i, actions in enumerate(array):
        y, length = execute(task, repeated, actions.reshape(-1, horizon))
        wins = y.reshape(size, samples).sum(1)
        if reference:
            observed = {
                str(d): [int(wins[levels == d].sum()), int((levels == d).sum() * samples)]
                for d in np.unique(levels)
            }
            expected = reference[i]["sampled"]
            check(
                observed == expected["by_level"]
                and int(wins.sum()) == expected["correct"]
                and float(length.mean()) == expected["length"],
                "Disaggregated scores disagree with the main experiment",
            )
        result.append(wins)
    return np.stack(result)


def summarize(folder, study_root, cfg):
    check(read(folder / "config.json") == cfg, "Wrong sensitivity configuration")
    study = read(study_root / "study.json")
    first = cfg["slices"]["primary"]
    check(
        (study["test_start"], study["test"], study["samples"])
        == (first["start"], first["size"], cfg["samples"]),
        "Did not match original test rows",
    )
    results = {}
    n = len(cfg["arms"])
    for task in study["tasks"]:
        test = f"{task}-test.npz"
        check(sha(folder / test) == read(study_root / "data.json")[test], "Test data differ")
        with np.load(folder / test, allow_pickle=False) as f:
            prompts, levels = f["prompts"], f["level"]
        families = family_ids(task, prompts)
        slices = {k: slice(v["start"], v["start"] + v["size"]) for k, v in cfg["slices"].items()}
        bins = {k: [] for k in slices}
        prefixes = {k: [] for k in slices}
        for seed in study["seeds"]:
            run = unpack(study_root / f"{task}-{seed}.json.gz")
            ref = [json.loads(run[a]["eval"]["test.json"])["metrics"]["steps"] for a in cfg["arms"]]
            with np.load(folder / f"{task}-{seed}.npz", allow_pickle=False) as f:
                check(f["policies"].tolist() == [r["sha256"] for r in ref], "Wrong model")
                check(set(f.files) == {"policies", *slices}, "Missing sensitivity slice")
                for key, sl in slices.items():
                    source = ref if key == "primary" else None
                    records = _score(
                        task, f[key], prompts[sl], levels[sl], n, cfg["samples"], source
                    )
                    bins[key].append(records)
                    if task == "arithmetic":
                        repeated = np.repeat(prompts[sl], cfg["samples"], axis=0)
                        stats = np.stack(
                            [stopping_events(repeated, a.reshape(-1, 6)).mean(0) for a in f[key]]
                        )
                        check(
                            np.array_equal(stats[:, 0], records.sum(1) / len(repeated)),
                            "Prefix verifier disagrees with terminal scores",
                        )
                        prefixes[key].append(100 * stats)
        results[task] = {
            key: sensitivity(np.stack(bins[key], axis=1), families[sl], cfg)
            for key, sl in slices.items()
        }
        if task == "arithmetic":
            for key in slices:
                results[task][key]["prefixes_pct"] = _prefix_summary(prefixes[key], cfg["arms"])
        results[task]["shared_families"] = int(
            np.intersect1d(families[slices["primary"]], families[slices["additional"]]).size
        )
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    cli.add_argument("--config", type=Path, default=Path("configs/families.json"))
    cli.add_argument("--root", type=Path, default=Path("runs/main"))
    cli.add_argument("--jobs", type=int, default=1)
    cli.add_argument("--generate", action="store_true")
    args = cli.parse_args()
    folder = args.evidence / "families"
    cfg = read(args.config)
    if args.generate:
        generate(args.root, folder, cfg, args.jobs)
    result = summarize(folder, args.evidence / "study", cfg)
    if args.generate:
        dump(folder / "summary.json", result)
    else:
        check(equivalent(result, read(folder / "summary.json")), "Family analysis changed")
    for name, rows in result.items():
        for subset in cfg["slices"]:
            print(name, subset, rows[subset]["contrasts_pp"])
