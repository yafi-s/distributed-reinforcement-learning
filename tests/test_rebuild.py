"""Lossless comparison of the two full synthetic training runs."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest

from hedge import rebuild
from hedge.wire import digest, dump, pack, read, unpack

ROOT = Path(__file__).resolve().parents[1] / "evidence"
FILE = "grid-111.json.gz"


def _json(value):
    return json.dumps(value, indent=2, sort_keys=True) + "\n"


def _modify(files, name, value):
    # Independently write a new file and its checksum, as a second run would.
    hashes = json.loads(files["finished.json"])
    hashes[name] = digest(value)
    files["finished.json"] = _json(hashes)
    files[name] = value


def _another_run(group, primary):
    fields = copy.deepcopy(group)
    for trial in fields.values():
        if not primary:
            _modify(trial, "system.json", _json({"platform": "new host"}))
            continue
        fit = trial["fit"]
        for file in ("log.jsonl", "eval.jsonl", "train.jsonl"):
            if file not in fit:
                continue
            records = [json.loads(s) for s in fit[file].splitlines()]
            for row in records:
                row["train_seconds" if file == "log.jsonl" else "train_s"] *= 1.5
            log = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records)
            _modify(fit, file, log)
        cfg = json.loads(fit["config.json"])
        cfg["env"]["git"] = "1" * 40
        _modify(fit, "config.json", _json(cfg))
        test = json.loads(trial["eval"]["test.json"])
        test["env"]["git"] = "2" * 40
        test["source"] = digest(fit["finished.json"])
        _modify(trial["eval"], "test.json", _json(test))
    return fields


def _fixture(tmp_path):
    # Keep all four supplemental methods and all seven primary methods, one seed.
    ref, second = tmp_path / "original", tmp_path / "second"
    cfg = read(ROOT / "study/study.json")
    cfg.update(tasks={"grid": cfg["tasks"]["grid"]}, seeds=[111])
    for root in (ref, second):
        for folder in rebuild.FOLDERS:
            path = root / folder
            path.mkdir(parents=True)
            trial = unpack(ROOT / folder / FILE)
            if root == second:
                trial = _another_run(trial, folder == "study")
            dump(path / "index.json", {FILE: pack(path / FILE, trial)})
        dump(root / "study/study.json", cfg)
        for name in rebuild._inventory(root):
            if name != "study/study.json":
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, root / name)
    return ref, second


def test_compare_export_and_tamper(tmp_path):
    ref, second = _fixture(tmp_path)
    export = tmp_path / "new"
    index, metadata = rebuild.compare(ref, second)
    counts = rebuild.verify(ref, index, metadata, export)
    assert counts == dict(
        archives=3,
        starts=1,
        supervised_updates=300,
        rl_fits=11,
        rl_updates=4400,
        checkpoints=26,
        scored=24,
    )
    for file in second.rglob("*"):
        if file.is_file():
            assert (export / file.relative_to(second)).read_bytes() == file.read_bytes()
    with pytest.raises(FileExistsError):
        rebuild.verify(ref, index, metadata, export)
    times = metadata["study/" + FILE]["audit"]["seconds"]["train.jsonl"]
    times[-1] += 1
    with pytest.raises(ValueError, match="Cannot restore"):
        rebuild.verify(ref, index, metadata)
    times[-1] = -1
    with pytest.raises(ValueError, match="Invalid clock"):
        rebuild.verify(ref, index, metadata)
    dump(second / "forecast/training/index.json", {})
    with pytest.raises(ValueError, match="Different coverage"):
        rebuild.compare(ref, second)


def test_changes_with_consistent_local_hashes_are_still_rejected():
    first = unpack(ROOT / "study" / FILE)["audit"]
    other = _another_run({"audit": first}, True)["audit"]
    changed = copy.deepcopy(other)
    fit = changed["fit"]
    rows = fit["train.jsonl"].splitlines()
    row = json.loads(rows[18])
    row["norm"] += 0.001
    rows[18] = json.dumps(row, separators=(",", ":"))
    _modify(fit, "train.jsonl", "\n".join(rows) + "\n")
    with pytest.raises(ValueError, match=r"row 19 \(step 19\) norm"):
        rebuild._compare("audit", first, changed, True)
    changed = copy.deepcopy(other)
    scores = changed["eval"]
    test = json.loads(scores["test.json"])
    test["metrics"]["work"]["sampled"]["success"] = 0
    _modify(scores, "test.json", _json(test))
    with pytest.raises(ValueError, match="evaluation"):
        rebuild._compare("audit", first, changed, True)
    changed = copy.deepcopy(other)
    hashes = json.loads(changed["fit"]["finished.json"])
    hashes["step-400.npz"] = "0" * 64
    changed["fit"]["finished.json"] = _json(hashes)
    with pytest.raises(ValueError, match="checkpoint"):
        rebuild._compare("audit", first, changed, True)


def test_control_policy_is_included():
    trial = unpack(ROOT / "forecast/training" / FILE)["forecast"]
    repeat = _another_run({"forecast": trial}, False)["forecast"]
    test = json.loads(repeat["test.json"])
    test["greedy"]["correct"] += 1
    _modify(repeat, "test.json", _json(test))
    with pytest.raises(ValueError, match="forecast"):
        rebuild._compare("forecast", trial, repeat, False)
