"""Compare a fresh single-arm run to the reference, retaining numeric training history."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .wire import check, dump, read, sha, unpack


def _numeric(lines):
    # Only wall-clock fields are omitted. Every update, norm, reward, diagnostic,
    # checkpoint digest and accuracy stays part of the comparison.
    return [
        {k: v for k, v in json.loads(row).items() if k not in {"train_s", "train_seconds"}}
        for row in lines.splitlines()
    ]


def _check_history(name, expected, actual):
    """Identify the earliest recorded divergence in one series."""
    expected_rows, actual_rows = _numeric(expected), _numeric(actual)
    for i, reference in enumerate(expected_rows, start=1):
        step = reference.get("step", "?")
        location = f"{name} row {i} (step {step})"
        check(i <= len(actual_rows), f"Missing {location}")
        observed = actual_rows[i - 1]
        if reference == observed:
            continue
        for field in sorted(reference.keys() | observed.keys()):
            check(field in observed, f"{location} missing {field}")
            check(field in reference, f"{location} unexpected {field}")
            a, b = reference[field], observed[field]
            if a != b:
                raise ValueError(f"{location} {field}: expected {a!r}, observed {b!r}")
    check(len(actual_rows) == len(expected_rows), f"{name} unexpected row {len(expected_rows) + 1}")


def compare(reference: Path, run: Path, task, seed, arm):
    cfg = read(reference / "study.json")
    check(
        cfg == read(run / "study.json")
        and read(reference / "data.json") == read(run / "data.json"),
        "Experiment design or input digests differ",
    )
    check(task in cfg["tasks"] and arm in cfg["arms"] and seed in cfg["seeds"], "Unknown cell")
    name = f"{task}-{seed}.json.gz"
    check(sha(reference / name) == read(reference / "index.json")[name], "Bad source archive")
    expected = unpack(reference / name)
    base = run / task / str(seed)
    models = {}
    for method in ("warm", arm):
        original = expected[method]["fit"]
        digests = json.loads(original["finished.json"])
        # Check the update stream before validation series and checkpoints.
        priority = {"log.jsonl": 0, "train.jsonl": 0, "eval.jsonl": 1}
        for file in sorted(digests, key=lambda name: priority.get(name, 2)):
            digest = digests[file]
            path = base / method / file
            if file.endswith(".npz"):
                check(sha(path) == digest, "Different parameter bytes for " + file)
                models[method + "/" + file] = digest
            elif file.endswith(".jsonl"):
                _check_history(f"{method}/{file}", original[file], path.read_text())
            elif file == "config.json":
                a, b = read(path), json.loads(original[file])
                a.pop("env")
                b.pop("env")
                check(a == b, "Changed run settings")
            else:
                check(sha(path) == digest, "Different cap metadata")
        latest = read(base / "scores" / method / "test.json")
        gold = json.loads(expected[method]["eval"]["test.json"])
        check(latest["metrics"] == gold["metrics"], "Different held-out results")
    return dict(
        task=task,
        seed=seed,
        arm=arm,
        reference=sha(reference / name),
        supervised_updates=cfg["tasks"][task]["warm"],
        rl_updates=cfg["steps"],
        models=models,
        environment=latest["env"],
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path)
    cli.add_argument("--reference", type=Path, default=Path("evidence/study"))
    cli.add_argument("--task", default="arithmetic")
    cli.add_argument("--seed", type=int, default=101)
    cli.add_argument("--arm", default="audit")
    cli.add_argument("--receipt", type=Path)
    args = cli.parse_args()
    result = compare(args.reference, args.path, args.task, args.seed, args.arm)
    if args.receipt:
        dump(args.receipt, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
