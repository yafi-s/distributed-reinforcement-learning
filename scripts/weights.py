"""Archive or rescore any of the 880 reported synthetic-study policies.

Model files live outside Git. The tracked trial records identify every byte
of each model and all its evaluation statistics. A small receipt binds the
released shards to those records. See docs/weights.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

from hedge.wire import check, digest, dump, read, sha

from .checkpoints import PREFIX, _member, inventory, verify_directory
from .results import DATA


def parts(files):
    """Group complete task/seed units. No overlapping filenames on extraction."""
    result = {"inputs": {}}
    for key, item in files.items():
        path = Path(key)
        check(not path.is_absolute() and ".." not in path.parts, "Unexpected member path")
        part = "inputs"
        if item.metrics is not None:
            lo = 101 + (item.seed - 101) // 5 * 5
            part = f"{item.task}-{lo}-{lo + 4}"
        result.setdefault(part, {})[key] = item
    return result


def identity(group):
    items = {k: v.digest for k, v in group.items()}
    return dict(
        policies=sum(v.metrics is not None for v in group.values()),
        index=digest(json.dumps(items, sort_keys=True, separators=(",", ":"))),
    )


def build(path, group):
    """Never replace an existing archive. Unfinished output is not published."""
    tmp = path.with_suffix(".partial")
    check(not path.exists() and not tmp.exists(), "Choose a fresh archive path")
    try:
        with ZipFile(tmp, "x") as archive:
            for key, item in sorted(group.items()):
                data = item.path.read_bytes()
                check(hashlib.sha256(data).hexdigest() == item.digest, "Changed source " + key)
                archive.writestr(*_member(key, data))
        verify(path=tmp, group=group)
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def verify(path, group, destination=None):
    """Check the exact member set and all digests before using any weights."""
    with ZipFile(path) as archive:
        check(
            sorted(archive.namelist()) == sorted(PREFIX + k for k in group),
            "Unexpected file inventory",
        )
        for name, item in group.items():
            with archive.open(PREFIX + name) as src:
                data = src.read()
            check(hashlib.sha256(data).hexdigest() == item.digest, f"Different bytes for {name}")
            if destination is not None:
                dst = destination / name
                dst.parent.mkdir(exist_ok=True, parents=True)
                dst.write_bytes(data)


def _rescore(args):
    folder, inputs, name, group = args
    with tempfile.TemporaryDirectory(prefix="hedged-") as tmp:
        target = Path(tmp)
        verify(folder / "inputs.zip", inputs, target)
        verify(folder / f"{name}.zip", group, target)
        verify_directory({**inputs, **group}, target, rescore=True)
    return name


def check_catalog(groups, report):
    check(report.keys() == groups.keys(), "Different shard inventory")
    for name, group in groups.items():
        saved = report[name]
        check(
            saved["content"] == identity(group)
            and len(bytes.fromhex(saved["sha256"])) == 32
            and saved["bytes"] > 0
            and saved["rescored"] == saved["content"]["policies"],
            f"Release receipt disagrees for {name}",
        )
    check(sum(v["rescored"] for v in report.values()) == 880, "Incomplete checkpoint release")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?", help="Directory of weight archives")
    cli.add_argument("--evidence", type=Path, default=DATA)
    cli.add_argument("--runs", type=Path, default=Path("runs"))
    cli.add_argument("--part", help="One task and seed group, e.g. grid-101-105")
    cli.add_argument("--jobs", type=int, default=1)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--pack", action="store_true")
    mode.add_argument("--rescore", action="store_true")
    mode.add_argument("--check-catalog", action="store_true")
    cli.add_argument("--receipt", type=Path, help="Save receipts for an entire fresh rescoring run")
    args = cli.parse_args()
    if args.jobs < 1 or (args.receipt and (not args.rescore or args.part)):
        cli.error("Use positive jobs and only write receipts with a complete --rescore")
    if args.receipt and args.receipt.exists():
        cli.error("Choose a fresh receipt path")
    sources = (args.runs / sub for sub in ("main", "extension", "forecast"))
    groups = parts(inventory(args.evidence, *sources, complete=True))
    if args.check_catalog:
        check_catalog(groups, read(args.evidence / "weights.json"))
        print("Matched the 880 rescored policy digests to the trial records")
        return
    if args.folder is None or (args.part and args.part not in set(groups) - {"inputs"}):
        cli.error("Give an archive directory and a valid part name")
    if args.pack:
        args.folder.mkdir(exist_ok=True, parents=True)
    report = {}
    for name, group in groups.items():
        if args.part and name not in ("inputs", args.part):
            continue
        path = args.folder / f"{name}.zip"
        if args.pack and not path.exists():
            build(path, group)
        elif not args.rescore:
            verify(path, group)
        report[name] = dict(content=identity(group), sha256=sha(path), bytes=path.stat().st_size)
        print(name, report[name], flush=True)
    if args.rescore:
        tasks = [
            (args.folder, groups["inputs"], key, groups[key]) for key in report if key != "inputs"
        ]
        with ProcessPoolExecutor(args.jobs, mp_context=mp.get_context("spawn")) as pool:
            for name in pool.map(_rescore, tasks):
                report[name]["rescored"] = len(groups[name])
        report["inputs"]["rescored"] = 0
        if args.receipt:
            check_catalog(groups, report)
            dump(args.receipt, report)
        print(
            "Verified held-out scores for", sum(v["rescored"] for v in report.values()), "policies"
        )


if __name__ == "__main__":
    main()
