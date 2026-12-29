"""Independent discrete integration and a precision audit of every flagged direction."""

from __future__ import annotations

import argparse
import itertools
import math
from collections import Counter
from pathlib import Path

import numpy as np

from .blocks import cutoff
from .race import multiplier
from .wire import check, dump, equivalent, read, sha


def classify(gram, cfg):
    u, v, g = gram[0, 0], gram[1, 1], gram[0, 1]
    if min(u, v) <= cfg["norm_min"] ** 2:
        return "uncertain", None
    angle = float(g / math.sqrt(u * v))
    if abs(angle) <= -cfg["cosine_max"]:
        return "uncertain", angle
    return ("negative" if angle < 0 else "positive"), angle


def selected_rows(root, cfg, names=None):
    spec = read(root / "population/config.json")
    for task, seed, arm in itertools.product(spec["tasks"], spec["seeds"], spec["arms"]):
        name = f"{task}-{seed}-{arm}"
        if names is not None and name not in names:
            continue
        file = root / "population" / (name + ".npz")
        with np.load(file, allow_pickle=False) as bank:
            data = {
                k: bank[k]
                for k in ("gram", "joint", "contraction", "law", "prompts", "sha256", "counts")
            }
        found = {}
        for i, gram in enumerate(data["gram"]):
            label, score = classify(gram, cfg)
            if label == "negative":
                found[i] = dict(
                    task=task, seed=seed, arm=arm, row=i + spec["validation_start"], cosine=score
                )
        yield name, data, found


def measure(root, cfg, models, *, names=None):
    from .model import configure
    from .records import load_policy
    from .tree import population

    dest = root / "reversals"
    dest.mkdir(exist_ok=True)
    configure(101)
    spec = read(models / "study.json")
    for name, data, cases in selected_rows(root, cfg, names):
        if not cases:
            continue
        filename = dest / (name + ".json")
        if filename.exists():
            continue
        task, seed, arm = name.split("-")
        step = spec["tasks"][task]["warm"] if arm == "warm" else spec["steps"]
        file = models / task / seed / arm / f"step-{step}.npz"
        check(sha(file) == str(data["sha256"]), "Recheck has wrong weights")
        policy = load_policy(file).double().eval()
        results = []
        for i, key in cases.items():
            print("FP64", name, key["row"], flush=True)
            entry, _ = population(policy, data["prompts"][i])
            results.append(
                dict(
                    key=key,
                    gram=entry["gram"].tolist(),
                    joint=entry["joint"].tolist(),
                    raw_mass=entry["raw_mass"],
                )
            )
        tmp = filename.with_suffix(".tmp")
        dump(tmp, dict(model=str(data["sha256"]), comparisons=results))
        tmp.replace(filename)


def stats(point):
    p = np.asarray(point["joint"])
    check(p.shape == (10, 2) and p.min() >= 0 and abs(p.sum() - 1) < 1e-11, "Invalid path mass")
    check(abs(p[:, 1].sum() - point["success"]) < 1e-12, "Incorrect total success")
    first = np.asarray(point["first"])
    check(
        first.shape == (4,) and first.min() >= 0 and abs(first.sum() - 1) < 1e-11,
        "Invalid move mass",
    )
    _, law = cutoff(p)
    return dict(
        success=point["success"],
        short_failure=float(p[:2, 0].sum()),
        later_failure=float(p[2:, 0].sum()),
        direct=float(p[1, 1]),
        retained=float(law.sum(0) @ np.arange(5) / 4),
        mixed=float(law[:, 1:4].sum()),
        first=point["first"],
    )


def check_example(result, cfg, key, board, digest, fp64, counts):
    check(
        result["selected"] == cfg["selected"]
        and result["model"] == digest
        and result["board"] == board,
        "Unexpected example",
    )
    check(key["row"] == cfg["selected"]["row"], "Unexpected row")
    check(
        result["paths"] == int(counts.sum()) and result["winning"] == int(counts[:, 1].sum()),
        "Wrong number of routes",
    )
    before = result["before"]
    joint = np.asarray(before["joint"])
    check(
        np.allclose(joint, fp64["joint"], rtol=1e-9, atol=1e-13),
        "Leaf and cached probabilities differ",
    )
    coeff, law = cutoff(joint)
    check(
        np.allclose(coeff, result["race"], atol=1e-12, rtol=1e-11)
        and np.allclose(law, result["retained"], atol=1e-12, rtol=1e-11),
        "Inconsistent direct integration",
    )
    factor = multiplier(before["success"], 4)
    gram = np.asarray(result["gram"])
    expected = gram * np.outer([factor, 1], [factor, 1])
    check(np.allclose(expected, fp64["gram"], atol=1e-9, rtol=1e-8), "Gradient cross-check failed")
    kind, cosine = classify(gram, cfg)
    curves = {}
    for i, method in enumerate(("preselect", "race")):
        data = result["curves"][method]
        check([x["distance"] for x in data] == cfg["step_sizes"], "Different distances")
        points = {v["distance"]: stats(v) for v in data}
        check(equivalent(points[0], stats(before)), "Did not return to base policy")
        h = min(v for v in points if v > 0)
        derivative = float(gram[0, i] / math.sqrt(gram[i, i]))
        slope = (points[h]["success"] - points[-h]["success"]) / (2 * h)
        check(math.isclose(derivative, slope, rel_tol=0.01), "Local finite-difference check failed")
        curves[method] = dict(
            slope=derivative,
            central_difference=slope,
            points=[dict(distance=x, **v) for x, v in points.items()],
        )
    return dict(
        classification=kind,
        cosine=cosine,
        curves=curves,
        before=stats(before),
        cutoff_two=float(law[:2].sum()),
    )


def summarize(root, cfg):
    checked = 0
    largest = [0.0, 0.0]
    records = []
    selected = None
    expected = set()
    for name, data, cases in selected_rows(root, cfg):
        for i, mass in enumerate(data["joint"]):
            coeff, law = cutoff(mass)
            e = np.abs(coeff - data["contraction"][i, 1])
            change = (e[mass > 0].max(), np.abs(data["law"][i] - law).max())
            largest = [max(v, float(w)) for v, w in zip(largest, change, strict=True)]
            checked += 1
        if not cases:
            continue
        file = root / "reversals" / (name + ".json")
        expected.add(file.name)
        bank = read(file)
        check(bank["model"] == str(data["sha256"]), "Changed double-precision model")
        for row, (i, key) in zip(bank["comparisons"], cases.items(), strict=True):
            check(
                equivalent(row["key"], key) and abs(row["raw_mass"] - 1) < 1e-10,
                "Invalid flagged case",
            )
            gram = np.asarray(row["gram"])
            check(
                gram.shape == (2, 2)
                and np.isfinite(gram).all()
                and np.allclose(gram, gram.T)
                and np.linalg.eigvalsh(gram).min() >= -1e-10,
                "Invalid double Gram matrix",
            )
            joint = np.asarray(row["joint"])
            check(
                joint.shape == data["joint"][i].shape
                and joint.min() >= 0
                and abs(joint.sum() - 1) < 1e-10,
                "Invalid double-precision law",
            )
            delta = float(np.abs(joint - data["joint"][i]).sum())
            state, angle = classify(gram, cfg)
            records.append(dict(**key, fp64=angle, status=state, law_l1=delta))
            if all(key[k] == v for k, v in cfg["selected"].items()):
                selected = check_example(
                    read(root / "reversal.json"),
                    cfg,
                    key,
                    data["prompts"][i].tolist(),
                    bank["model"],
                    row,
                    data["counts"][i],
                )
    check(
        selected is not None and max(largest) < 1e-10, "Missing example or different cutoff terms"
    )
    files = {p.name for p in (root / "reversals").glob("*.json")} - {"summary.json"}
    check(files == expected, "Extra FP64 comparison file")
    return dict(
        checked=checked,
        max_coefficient_error=largest[0],
        max_probability_error=largest[1],
        flagged=records,
        tally=dict(Counter(r["status"] for r in records)),
        example=selected,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path, nargs="?", default=Path("evidence"))
    parser.add_argument("--root", type=Path, default=Path("runs/main"))
    parser.add_argument("--config", type=Path, default=Path("configs/reversals.json"))
    parser.add_argument("--measure", action="store_true")
    opt = parser.parse_args()
    spec = read(opt.config)
    if opt.measure:
        measure(opt.evidence, spec, opt.root)
    summary = summarize(opt.evidence, spec)
    file = opt.evidence / "reversals/summary.json"
    if opt.measure:
        dump(file, summary)
    else:
        check(equivalent(summary, read(file)), "Reversal recheck differs")
    print(summary["checked"], "integrations, flagged FP64 results", summary["tally"])
