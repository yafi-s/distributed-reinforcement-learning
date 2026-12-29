"""Descriptive training curves, paired sensitivity checks and solution-length strata."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .report import PRIMARY, interval, verify
from .wire import check, dump, equivalent, read, unpack


def _load(files, field):
    return [json.loads(r) for r in files[field].splitlines()]


def _collapse(rewards):
    bins = {"2": [0, 0], "3": [0, 0], "4+": [0, 0]}
    for level, (wins, n) in rewards["by_level"].items():
        entry = bins[str(level) if int(level) < 4 else "4+"]
        entry[0] += wins
        entry[1] += n
    return {label: dict(success=w / n, total=n) for label, (w, n) in bins.items() if n}


def _stats(rows, keys):
    return {key: interval([v[key] for v in rows]) for key in keys}


def _diagnose(events, cfg):
    groups = cfg["batch"] * len(events)
    k = cfg["rule"]["k"]

    def per_group(key):
        return sum(e[key] for e in events) / groups

    norms = np.array([e["norm"] for e in events])
    return dict(
        planned_correct=per_group("planned_wins") / k,
        first_correct=per_group("first_wins") / k,
        first_mixed=per_group("first_mixed"),
        planned_mixed=per_group("planned_mixed"),
        accepted=per_group("accepted"),
        nonzero=per_group("used"),
        audits=per_group("audits"),
        gradient_rms=float(np.sqrt(np.mean(norms**2))),
        gradient_p95=float(np.percentile(norms, 95)),
        zero_steps=int((norms == 0).sum()),
    )


def _stability(cfg, records):
    lookup = {
        (r["task"], r["arm"], r["seed"]): r["sampled"] for r in records if r["endpoint"] == "steps"
    }
    out = []
    for task in cfg["tasks"]:
        for a, b in PRIMARY:
            if not {a, b} <= set(cfg["arms"]):
                continue
            v = np.array([100 * (lookup[task, a, s] - lookup[task, b, s]) for s in cfg["seeds"]])
            item = dict(
                task=task,
                pair=a + "-" + b,
                median_pp=float(np.median(v)),
                positive=int((v > 0).sum()),
                negative=int((v < 0).sum()),
                tied=int((v == 0).sum()),
                min_pp=float(v.min()),
                max_pp=float(v.max()),
            )
            if len(v) > 1:
                item["leave_one_out_pp"] = [
                    float((v.sum() - x) / (len(v) - 1)) for x in (v.max(), v.min())
                ]
            out.append(item)
    return out


def analyze(root: Path, records):
    cfg = read(root / "study.json")
    curves, groups, levels, budgets = (
        defaultdict(list),
        defaultdict(list),
        defaultdict(dict),
        defaultdict(list),
    )
    for r in records:
        if r["endpoint"] != "steps":
            budgets[r["task"], r["endpoint"], r["arm"]].append(r)
    for task in cfg["tasks"]:
        for seed in cfg["seeds"]:
            bundle = unpack(root / f"{task}-{seed}.json.gz")
            for arm, run in bundle.items():
                final = json.loads(run["eval"]["test.json"])["metrics"]["steps"]
                for label, stat in _collapse(final["sampled"]).items():
                    levels[task, label, arm][seed] = stat
                if arm == "warm":
                    continue
                for x in _load(run["fit"], "eval.jsonl"):
                    curves[task, arm, x["step"]].append(
                        dict(
                            sampled=x["sampled"]["success"],
                            greedy=x["greedy"]["success"],
                            length=x["sampled"]["length"],
                        )
                    )
                groups[task, arm].append(_diagnose(_load(run["fit"], "train.jsonl"), cfg))
    strata = []
    for (task, label, arm), vals in sorted(levels.items()):
        base = levels[task, label, "uniform"]
        check(vals.keys() == base.keys() == set(cfg["seeds"]), "Incomplete subgroup")
        n = next(iter(vals.values()))["total"]
        check(
            all(x["total"] == n for x in list(vals.values()) + list(base.values())),
            "Stratum count changed",
        )
        means = interval([x["success"] for x in vals.values()])
        differences = interval(
            [100 * (vals[s]["success"] - base[s]["success"]) for s in cfg["seeds"]]
        )
        strata.append(
            dict(
                task=task,
                level=label,
                arm=arm,
                prompts=n // cfg["samples"],
                sampled=means,
                vs_uniform_pp=differences,
            )
        )
    caps = []
    for (task, endpoint, arm), rows in sorted(budgets.items()):
        limit = cfg["tasks"][task]["budgets"][endpoint]
        caps.append(
            dict(
                task=task,
                arm=arm,
                endpoint=endpoint,
                terminal=sum(r["step"] == cfg["steps"] for r in rows),
                mean_used_fraction=float(np.mean([r[endpoint] / limit for r in rows])),
            )
        )
    return dict(
        curves=[
            dict(task=t, arm=a, step=i, **_stats(rows, ["sampled", "greedy", "length"]))
            for (t, a, i), rows in sorted(curves.items())
        ],
        diagnostic=[
            dict(task=t, arm=a, **_stats(rows, rows[0].keys()))
            for (t, a), rows in sorted(groups.items())
        ],
        strata=strata,
        caps=caps,
        stability=_stability(cfg, records),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    entries, _ = verify(args.root)
    data = analyze(args.root, entries)
    dest = args.root / "breakdown.json"
    if args.write:
        dump(dest, data)
    else:
        check(equivalent(read(dest), data), "Descriptive statistics differ")
    for section, rows in data.items():
        print(section, len(rows), "rows")
