"""One typed view over the measured artifacts used by the site and the paper."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from hedge.wire import read, unpack

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evidence"
PAPER = ROOT / "paper"
IMAGES = ROOT / "docs/images"
TASKS = ("arithmetic", "grid")
MODELS = (*TASKS, "qwen")
ARMS = ("warm", "uniform", "race", "audit", "paired", "mixture", "permuted", "census")
EXTRA = ("lottery", "nested", "allocation")
LIVE = ("uniform", "replica", "race", "audit")
SCENARIOS = ("healthy", "first", "shared")
KEYS = ("uniform", "race", "audit")
LABEL = {
    "arithmetic": "Arithmetic",
    "grid": "Grid",
    "qwen": "Qwen3",
    "warm": "Supervised",
    "uniform": "Preselect",
    "race": "Race",
    "audit": "Audit",
    "paired": "Paired",
    "mixture": "Mixture",
    "census": "Census",
    "permuted": "Permuted",
    "replica": "Replica",
    "reverse": "Reverse",
    "mean_uniform": "Mean Preselect",
    "mean_race": "Mean Race",
    "lottery": "Lottery",
    "nested": "Nested",
    "allocation": "Allocation",
    "merged": "Merged",
    "healthy": "Healthy",
    "first": "First attempt",
    "shared": "Shared",
}


def scores():
    with (DATA / "study/scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in ("seed", "step", "work", "barrier", "full_tokens"):
            row[key] = int(row[key])
        for key in ("sampled", "greedy", "length"):
            row[key] = float(row[key])
    return rows


def index(rows, *keys):
    data = {tuple(row[k] for k in keys): row for row in rows}
    if len(data) != len(rows):
        raise ValueError("Repeated key in numerical table")
    return data


def geometry():
    return dict(
        **read(DATA / "frozen/summary.json"), qwen=read(DATA / "qwen/summary.json")["strict"]
    )


def live_example():
    trial = unpack(DATA / "live/grid-101-replica.json.gz")
    return json.loads(trial["steps"][6])["groups"][0]


def table(*parts):
    return read(DATA.joinpath(*parts))


def attempts(group):
    """Associate each physical start with its terminal event on the same pipe."""
    by_key = {}
    for event in group["events"]:
        _, _, slot, attempt, worker = event["id"]
        stamp = event["us"] / 1000
        key = (slot, attempt, worker)
        if event["event"] == "send":
            by_key[key] = dict(
                slot=slot,
                attempt=attempt,
                worker=worker,
                start=stamp,
                delay=event["pause_us"] / 1000,
            )
        elif event["event"] == "cancel":
            by_key[key].update(cancel=stamp)
        else:
            by_key[key].update(
                end=stamp, event=event["event"], status=event["status"], tokens=event.get("tokens")
            )
    return list(by_key.values())


def distributed():
    """All real backward passes, grouped by the original collecting policy."""
    raw = unpack(DATA / "distributed/gradients.json.gz")["runs"]
    arms = {}
    for arm in LIVE:
        rows = [
            r
            for name, entry in raw.items()
            if name.endswith(f"-{arm}.json.gz")
            for r in entry["rows"]
        ]
        if len(rows) != 192 or any(min(row["counts"]) < 1 for row in rows):
            raise ValueError("Incomplete DDP trace or missing local mean")
        arms[arm] = rows
    return arms
