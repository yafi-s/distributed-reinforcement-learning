"""Read and atomically write numeric receipts. No pickle objects or model imports."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from ..wire import check, dump, read, sha


def ident(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode()).hexdigest()


def commit(path: Path, payload):
    partial = path.with_suffix(".partial")
    dump(partial, payload)
    partial.replace(path)


def array_file(path: Path, bundle: dict):
    partial = path.with_suffix(".partial")
    with partial.open("wb") as out:
        np.savez_compressed(out, **bundle)
    partial.replace(path)
    return sha(path)


def arrays(path: Path):
    with np.load(path, allow_pickle=False) as obj:
        return dict(obj)


def endpoints(arms):
    for arm in arms:
        yield arm, "steps"
        if arm != "permuted":
            yield arm, "work"


def key(seed, arm, endpoint):
    return f"{seed}-{arm}-{endpoint}"


def get_fit(folder: Path, cfg, seed, arm, with_weights=False):
    record = read(folder / "train" / f"{seed}-{arm}.json")
    check(
        record["config"] == ident(cfg) and record["seed"] == seed and record["arm"] == arm,
        "Incompatible fit",
    )
    check(
        record["trace"] == sha(folder / "train" / f"{seed}-{arm}.npz"),
        "Training receipt checksum mismatch",
    )
    check(set(record["checkpoints"]) == {b for _, b in endpoints([arm])}, "Missing checkpoint")
    if with_weights:
        for endpoint, meta in record["checkpoints"].items():
            path = folder / "adapters" / (key(seed, arm, endpoint) + ".npz")
            check(sha(path) == meta["sha256"], "Adapter checksum mismatch")
    return record


def frozen(cfg):
    temperatures = cfg.get("frozen_temperatures", [])
    return {"base": cfg["temperature"], **{f"base-t{t}": t for t in temperatures}}


def shards(cfg, count):
    stride, offset = cfg.get("shard_stride", 1), cfg.get("shard_offset", 0)
    check(0 <= offset < stride and offset < count, "Invalid shard design")
    return list(range(offset, count, stride))
