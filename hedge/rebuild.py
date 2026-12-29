"""Check an entire second fit, including all numeric logs and checkpoint hashes.

An exact repeat differs in runtime metadata and elapsed times. Store only those
values alongside the new archive hashes. Reconstructing the other fields from
the first run must reproduce the *whole* uncompressed second archive, byte for
byte. This is an integrity check, not independent authentication of the run.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import shutil
from pathlib import Path

from .reproduce import _check_history
from .wire import check, digest, dump, pack, read, sha, unpack

FOLDERS = ("study", "extension/training", "forecast/training")
CLOCKS = {"train.jsonl": "train_s", "eval.jsonl": "train_s", "log.jsonl": "train_seconds"}


def _pretty(record):
    return json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n"


def _compact(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _differences(trial, primary):
    """Read only information which may legitimately differ in another run."""
    if not primary:
        return {"system": json.loads(trial["system.json"])}
    fit = trial["fit"]
    return {
        "training": json.loads(fit["config.json"])["env"],
        "scoring": json.loads(trial["eval"]["test.json"])["env"],
        "seconds": {
            file: [json.loads(line)[key] for line in fit[file].splitlines()]
            for file, key in CLOCKS.items()
            if file in fit
        },
    }


def _with_times(name, history, times):
    records = history.splitlines()
    check(len(times) == len(records), f"Wrong length for {name}")
    prev = -1
    updated = []
    for line, elapsed in zip(records, times, strict=True):
        check(
            type(elapsed) in (int, float)
            and math.isfinite(elapsed)
            and elapsed >= 0
            and elapsed > prev,
            f"Invalid clock in {name}",
        )
        row = json.loads(line)
        row[CLOCKS[name]] = elapsed
        updated.append(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        prev = elapsed
    return "".join(updated)


def _restamp(files, changes):
    """Update derived hashes, leaving every model digest at its original value."""
    old = json.loads(files["finished.json"])
    check(changes.keys() <= files.keys() - {"finished.json"}, "Unexpected replacement")
    updated = {**files, **changes}
    for name, content in changes.items():
        check(digest(files[name]) == old[name], f"Reference differs for {name}")
        old[name] = digest(content)
    updated["finished.json"] = _pretty(old)
    return updated


def _restore(trial, diff, primary):
    if not primary:
        check(diff.keys() == {"system"}, "Invalid supplemental fields")
        return _restamp(trial, {"system.json": _pretty(diff["system"])})
    fit, scores = trial["fit"], trial["eval"]
    check(
        diff.keys() == {"training", "scoring", "seconds"}
        and diff["seconds"].keys() == fit.keys() & CLOCKS.keys(),
        "Invalid primary fields",
    )
    changes = {name: _with_times(name, fit[name], times) for name, times in diff["seconds"].items()}
    config = json.loads(fit["config.json"])
    config["env"] = diff["training"]
    changes["config.json"] = _pretty(config)
    result = _restamp(fit, changes)
    test = json.loads(scores["test.json"])
    test["env"] = diff["scoring"]
    test["source"] = digest(result["finished.json"])
    return {"fit": result, "eval": _restamp(scores, {"test.json": _pretty(test)})}


def _compare(name, trial, repeat, primary):
    change = _differences(repeat, primary)
    expected = _restore(trial, change, primary)
    if expected != repeat:
        new = repeat["fit"] if primary else repeat
        old = trial["fit"] if primary else trial
        for file in ("log.jsonl", "train.jsonl", "eval.jsonl"):
            if file in old:
                _check_history(f"{name}/{file}", old[file], new[file])
        check(
            (expected["fit"] if primary else expected) == new,
            f"Different checkpoint, configuration or training record in {name}",
        )
        raise ValueError(f"Different evaluation or trial files in {name}")
    return change


def _inventory(root):
    """Use the original inventory. A repeat cannot choose which trials to report."""
    cfg = read(root / "study/study.json")
    check(
        all(t.isidentifier() for t in cfg["tasks"]) and all(type(s) is int for s in cfg["seeds"]),
        "Invalid task or seed",
    )
    common = [
        "study/data.json",
        "study/study.json",
        "study/scores.csv",
        "study/summary.json",
        "study/breakdown.json",
        "frozen/summary.json",
    ]
    common.extend(f"frozen/{t}/{s}.npz" for t in cfg["tasks"] for s in cfg["seeds"])
    for family in ("extension", "forecast"):
        common.extend(f"{family}/{t}.json" for t in cfg["tasks"])
        common.extend(
            [f"{family}/qwen.json", f"{family}/summary.json", f"{family}/training/summary.json"]
        )
    return common


def _records(root, repeat=None):
    for folder in FOLDERS:
        index = read(root / folder / "index.json")
        if repeat is not None:
            new = read(repeat / folder / "index.json")
            check(index.keys() == new.keys(), f"Different coverage for {folder}")
        for file, key in sorted(index.items()):
            path = f"{folder}/{file}"
            check(Path(file).name == file and sha(root / path) == key, f"Wrong source {path}")
            if repeat is not None:
                check(sha(repeat / path) == new[file], f"Wrong repeat {path}")
            yield path, folder == "study", unpack(root / path)


def compare(root, repeat):
    check(root.resolve() != repeat.resolve(), "Specify a separate rebuild")
    # Inspect individual rows first. A changed aggregate would hide which
    # learner update diverged.
    deltas, archives = {}, {}
    for path, primary, original in _records(root, repeat):
        with gzip.open(repeat / path, "rb") as stream:
            raw = stream.read()
        new = json.loads(raw)
        check(new.keys() == original.keys(), f"Arms changed for {path}")
        deltas[path] = {
            arm: _compare(f"{path}/{arm}", original[arm], new[arm], primary) for arm in original
        }
        archives[path] = hashlib.sha256(raw).hexdigest()
    common = {}
    for path in _inventory(root):
        common[path] = sha(repeat / path)
        check(sha(root / path) == common[path], f"Different {path}")
    index = {"shared": common, "repeated": archives}
    return index, deltas


def verify(root, index, deltas, export=None):
    """Restore all repeated rows. Hash the JSON so gzip library versions may vary."""
    check(index["shared"] == {p: sha(root / p) for p in _inventory(root)}, "Shared files differ")
    totals = dict(
        archives=0, starts=0, supervised_updates=0, rl_fits=0, rl_updates=0, checkpoints=0, scored=0
    )
    restored = {}
    for path, primary, original in _records(root):
        check(path in deltas and deltas[path].keys() == original.keys(), f"Missing data in {path}")
        trials = {}
        for arm, trial in original.items():
            trials[arm] = _restore(trial, deltas[path][arm], primary)
            fit = trial["fit"] if primary else trial
            totals["checkpoints"] += sum(
                p.endswith(".npz") for p in json.loads(fit["finished.json"])
            )
            # The permuted-time control writes both budget snapshots but
            # deliberately evaluates only its fixed-update endpoint.
            totals["scored"] += (
                len(json.loads(trial["eval"]["test.json"])["metrics"]) if primary else 1
            )
            if arm == "warm":
                totals["starts"] += 1
                totals["supervised_updates"] += json.loads(fit["log.jsonl"].splitlines()[-1])[
                    "step"
                ]
            else:
                totals["rl_fits"] += 1
                totals["rl_updates"] += len(fit["train.jsonl"].splitlines())
        check(digest(_compact(trials)) == index["repeated"].get(path), f"Cannot restore {path}")
        totals["archives"] += 1
        if export is not None:
            restored[path] = trials
    check(
        index["repeated"].keys() == deltas.keys() and len(deltas) == totals["archives"],
        "Extra archives",
    )
    if export is not None:
        _extract(root, export, index["shared"], restored)
    return totals


def _extract(root, export, common, restored):
    export.mkdir(parents=True, exist_ok=False)
    for name in common:
        target = export / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, target)
    for folder in FOLDERS:
        prefix = folder + "/"
        files = {
            path.removeprefix(prefix): pack(export / path, trial)
            for path, trial in restored.items()
            if path.startswith(prefix)
        }
        dump(export / folder / "index.json", files)


def check_release(root, export=None):
    proof = root / "rebuild"
    return verify(root, read(proof / "index.json"), unpack(proof / "runtime.json.gz"), export)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evidence", type=Path, default=Path("evidence"))
    action = cli.add_mutually_exclusive_group()
    action.add_argument("--compare", type=Path, help="Check a freshly generated analysis tree")
    action.add_argument(
        "--extract", type=Path, help="Restore the recorded second run into a new directory"
    )
    cli.add_argument("--save", type=Path, help="Keep the matched clocks and hashes with --compare")
    args = cli.parse_args()
    if args.compare:
        index, changes = compare(args.evidence, args.compare)
        totals = verify(args.evidence, index, changes)
        if args.save:
            args.save.mkdir(parents=True, exist_ok=False)
            pack(args.save / "runtime.json.gz", changes)
            dump(args.save / "index.json", index)
        print(totals)
    elif args.save:
        cli.error("--save requires --compare")
    else:
        print(check_release(args.evidence, args.extract))
