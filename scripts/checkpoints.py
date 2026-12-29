"""Create, check, or score the optional selection of portable model checkpoints.

Include every warm policy so any trial can restart without supervised training.
Seeds 101 and 111 additionally cover the three central comparisons, and 111
covers all four supplemental arms. Endpoint selection follows seed order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from hedge.wire import check, equivalent, read, sha, unpack

from .results import DATA, EXTRA, KEYS, ROOT, TASKS

PREFIX = "checkpoints/"


@dataclass(frozen=True)
class Artifact:
    digest: str
    path: Path | None = None
    metrics: dict | None = None
    seed: int | None = None
    task: str | None = None


def inventory(evidence, original, supplement, forecast, *, complete=False):
    """All supervised starts and either a fixed selection or every evaluated policy."""
    study = evidence / "study"
    spec = read(study / "study.json")
    files = {"study.json": Artifact(sha(study / "study.json"), study / "study.json")}
    for key, digest in read(study / "data.json").items():
        check(Path(key).name == key and key.endswith(".npz"), "Invalid dataset path")
        files["data/" + key] = Artifact(digest, original / "data" / key)
    for task in TASKS:
        for seed in spec["seeds"]:
            group = f"{task}/{seed}/"
            raw = unpack(study / f"{task}-{seed}.json.gz")
            selected = ["warm", *KEYS] if seed in (101, 111) else ["warm"]
            for arm in raw if complete else selected:
                results = json.loads(raw[arm]["eval"]["test.json"])["metrics"]
                for tag in results if complete else ["steps"]:
                    expected = results[tag]
                    step = expected["step"]
                    file = f"step-{step}.npz" if tag == "steps" else f"cap-{tag}.npz"
                    key = group + arm + "/" + file
                    files[key] = Artifact(expected["sha256"], original / key, expected, seed, task)
        seeds = read(ROOT / "configs/extension.json")["test"] if complete else (111,)
        for seed in seeds:
            for family, methods, source in [
                ("extension", EXTRA, supplement),
                ("forecast", ("forecast",), forecast),
            ]:
                trial = unpack(evidence / family / "training" / f"{task}-{seed}.json.gz")
                check(set(trial) == set(methods), "Unexpected extension methods")
                for method, fileset in trial.items():
                    expected = json.loads(fileset["test.json"])
                    key = f"{task}/{seed}/{method}/policy.npz"
                    files[key] = Artifact(expected["policy"], source / key, expected, seed, task)
    n = 880 if complete else 60
    check(
        len(files) == n + 7 and sum(f.metrics is not None for f in files.values()) == n,
        f"Expected six datasets, one configuration and {n} checkpoints",
    )
    return files


def _member(key, data):
    info = ZipInfo(PREFIX + key, date_time=(2026, 12, 26, 0, 0, 0))
    info.external_attr = 0o100644 << 16
    info.compress_type = ZIP_DEFLATED
    return info, data


def build(files, dest):
    """Create atomically. A pre-existing output is never overwritten."""
    tmp = dest.with_suffix(".zip.partial")
    dest.parent.mkdir(parents=True, exist_ok=True)
    check(not dest.exists() and not tmp.exists(), "Use a new output path")
    try:
        with ZipFile(tmp, "x") as z:
            for key, info in sorted(files.items()):
                data = info.path.read_bytes()
                check(hashlib.sha256(data).hexdigest() == info.digest, f"Changed file {key}")
                z.writestr(*_member(key, data))
            z.writestr(*_member("README.md", (ROOT / "docs/checkpoints.md").read_bytes()))
            sums = {k: v.digest for k, v in files.items()}
            z.writestr(*_member("sha256.json", json.dumps(sums, sort_keys=True, indent=2) + "\n"))
        verify_zip(files, tmp)
        os.link(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def verify_zip(files, archive):
    with ZipFile(archive) as z:
        names = [PREFIX + k for k in [*files, "README.md", "sha256.json"]]
        check(sorted(z.namelist()) == sorted(names), "Different files or duplicate members")
        check(
            z.read(PREFIX + "README.md") == (ROOT / "docs/checkpoints.md").read_bytes(),
            "Changed checkpoint instructions",
        )
        check(
            json.loads(z.read(PREFIX + "sha256.json")) == {k: v.digest for k, v in files.items()},
            "Bad checkpoint manifest",
        )
        for key, info in files.items():
            with z.open(PREFIX + key) as stream:
                check(
                    hashlib.file_digest(stream, "sha256").hexdigest() == info.digest,
                    f"Wrong bytes for {key}",
                )


def verify_directory(files, root, rescore=False):
    for key, info in files.items():
        check(sha(root / key) == info.digest, "Wrong bytes for " + key)
    if rescore:
        from hedge.decode import evaluate
        from hedge.model import configure
        from hedge.records import load_policy
        from hedge.tasks import load, task_for

        spec = read(root / "study.json")
        lo, hi = spec["test_start"], spec["test_start"] + spec["test"]
        for task in TASKS:
            test = load(root / "data", task_for(task), "test", hi).subset(slice(lo, None))
            for key, item in files.items():
                if item.metrics is None or task != item.task:
                    continue
                configure(item.seed)
                model = load_policy(root / key).eval()
                check(model.task.name == task, "Unexpected task")
                actual = dict(
                    greedy=evaluate(model, test),
                    sampled=evaluate(model, test, samples=spec["samples"], seed=item.seed + 20000),
                )
                for measure, value in actual.items():
                    check(
                        equivalent(value, item.metrics[measure]),
                        "Held-out score differs for " + key,
                    )
                print(key, f"{100 * actual['sampled']['success']:.2f}%", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path, help="Directory of extracted files or ZIP path")
    cli.add_argument("--evidence", type=Path, default=DATA)
    cli.add_argument("--original", type=Path, default=Path("runs/main"))
    cli.add_argument("--supplement", type=Path, default=Path("runs/extension"))
    cli.add_argument("--forecast", type=Path, default=Path("runs/forecast"))
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--pack", action="store_true", help="Build a new ZIP from full run folders")
    group.add_argument("--rescore", action="store_true", help="Rescore all extracted policies")
    args = cli.parse_args()
    items = inventory(args.evidence, args.original, args.supplement, args.forecast)
    if args.pack:
        build(items, args.path)
    elif args.path.is_file():
        if args.rescore:
            cli.error("Unzip first to run --rescore")
        verify_zip(items, args.path)
    else:
        verify_directory(items, args.path, args.rescore)
    print("Matched 60 policy files, six datasets and one configuration to the evidence")
