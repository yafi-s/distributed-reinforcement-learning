"""Derive the common rate and work limit from the locally committed pilot rule."""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

from ..wire import check, dump, read, sha
from . import data


def select(folder: Path, config_dir: Path = Path("configs")):
    path = config_dir / "qa-pilot.json"
    cfg = read(path)
    rates = cfg["lr_grid"]
    records = [read(folder / f"{seed}.json") for seed in cfg["seeds"]]
    check([r["seed"] for r in records] == cfg["seeds"], "Pilot identities differ")
    check(
        len({r["train"] for r in records}) == len(records)
        and len({r["tune"] for r in records}) == 1,
        "Pilot protocol mismatch",
    )
    check(
        all(r["scores"]["base"] == records[0]["scores"]["base"] for r in records),
        "Frozen score changed",
    )
    for r in records:
        check(
            r["protocol"] == sha(path) and set(r["updates"]) == set(map(str, rates)),
            "Pilot rates changed",
        )
        check(all(len(v) == cfg["updates"] for v in r["updates"].values()), "Missing pilot updates")
        check(len({v[0]["actions"] for v in r["updates"].values()}) == 1, "Different pilot starts")
    scores = {str(lr): sum(r["scores"][str(lr)]["hits"] for r in records) for lr in rates}
    winner = max(rates, key=lambda lr: (scores[str(lr)], -lr))
    costs = [sum(step["work"] for step in r["updates"][str(winner)]) for r in records]
    cap = (2 * statistics.median(costs) // 100) * 100
    details = dict(
        totals=scores,
        work=costs,
        base=records[0]["scores"]["base"],
        trials=len(records) * cfg["eval_examples"] * cfg["eval_samples"],
    )
    result = dict(
        cfg,
        seeds=list(range(701, 721)),
        arms=["uniform", "race", "audit", "permuted", "census"],
        fit_split="train",
        eval_split="squad",
        updates=192,
        work_cap=cap,
        lr=winner,
        eval_examples=9889,
        eval_batch=72,
        bootstrap_reps=20000,
        bootstrap_seed=76031,
        frozen_temperatures=[0.8, 0.5, 0.25],
    )
    result.pop("lr_grid")
    return details, result


def verify_pilot(folder: Path, cfg, configs: Path):
    details, calculated = select(folder, configs)
    check(cfg == calculated, "QA protocol changed")
    bank = read(folder / "index.json")
    check(
        bank["limit"] == data.LIMIT and sha(configs / "qa-sources.json") == bank["sources"],
        "Question bank mismatch",
    )
    check(
        cfg["eval_examples"] == bank["splits"]["squad"]["count"],
        "Not all eligible questions evaluated",
    )
    parity = read(folder / "parity.json")
    check(set(parity) == {"zero", "nonzero"}, "Missing decoder check")
    for row in parity.values():
        check(
            row["changed_actions"] == 0
            and row["tokens"] > 0
            and row["relative_gradient_l2"] < 2e-4
            and row["max_sequence_logprob_abs"] < 1e-3
            and row["max_logit_abs"] < 2e-3,
            "Reference parity failed",
        )
    return details, bank


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    cli = parser.parse_args()
    details, cfg = select(cli.folder)
    print(details, cfg)
    dump(cli.output, cfg)
