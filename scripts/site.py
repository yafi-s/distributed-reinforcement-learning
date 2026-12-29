"""Build a self-contained HTML report. It has no server or CDN dependencies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from hedge.field import formula
from hedge.wire import check, unpack

from .browser_model import portable
from .pools import pools
from .results import DATA, KEYS, LABEL, ROOT, TASKS, attempts, geometry, scores, table

WEB = ROOT / "web"


def traces():
    selected = []
    for task in reversed(TASKS):
        for seed in (101, 102, 103):
            run = unpack(DATA / "live" / f"{task}-{seed}-replica.json.gz")
            group = json.loads(run["steps"][6])["groups"][0]
            rows = attempts(group)
            fault = next(a for a in rows if a["event"] == "disconnect")
            copy = next(a for a in rows if a["slot"] == fault["slot"] and a["attempt"])
            check(copy["status"] == "accepted", "Missing accepted copy")
            selected.append(
                dict(
                    task=task,
                    seed=seed,
                    rows=rows,
                    fault=fault,
                    copy=copy,
                    planned=group["planned"],
                    end=group["drained_us"] / 1000,
                    barrier=group["barrier_us"] / 1000,
                )
            )
    return selected


def alignment(gram):
    a, b = np.diag(gram)
    if min(a, b) <= 1e-20:
        return None
    return float(gram[0, 1] / np.sqrt(a * b))


def exhaustive(data=DATA):
    """Expose the complete joint laws, leaving the race calculation to JavaScript."""
    output = {}
    for task in TASKS:
        with np.load(data / "population" / f"{task}-101-warm.npz", allow_pickle=False) as a:
            output[task] = [
                {"joint": p.tolist(), "paths": int(counts.sum()), "cosine": alignment(g)}
                for p, counts, g in zip(a["joint"], a["counts"], a["gram"], strict=True)
            ]
    return output


def scale_results(name):
    study = table(name, "summary.json")
    ctrl = table(name, "controls.json")
    gold = np.asarray(table(name, "inputs.json")["rows"]["test"]["targets"])
    mode = ctrl["references"]["mode"]
    baseline = {
        group: float((values == mode).mean())
        for group, values in (
            ("one", gold[gold < 10]),
            ("two", gold[gold >= 10]),
            ("sampled", gold),
        )
    }
    return dict(
        means=study["means"],
        contrasts_pp=study["contrasts_pp"],
        initial=study["initial"],
        mode=dict(label=mode, **baseline),
        checks=ctrl["comparisons"],
    )


def data():
    summaries = geometry()
    cfg = table("study/study.json")
    report = table("study/summary.json")
    rows = [
        {key: row[key] for key in ("task", "arm", "endpoint", "seed", "step", "sampled")}
        for row in scores()
        if row["arm"] in KEYS
    ]
    totals = {k: v["totals"] for k, v in summaries.items()}
    calibration = {k: {j: v["calibration"][j] for j in ("p", "beta")} for k, v in summaries.items()}
    check(len(rows) == 360 and len(report["contrasts_pp"]) == 18, "Incomplete trial")
    check(len(table("latency/summary.json")) == 24, "Incomplete benchmark")
    return dict(
        labels=LABEL,
        pools=pools(),
        field=formula(),
        exhaustive=exhaustive(),
        reversal=table("reversals/summary.json")["example"],
        forecast=table("forecast/summary.json"),
        sweeps=table("replay/sweep.json"),
        retention=table("qwen/sensitivity.json")["retention"],
        traces=traces(),
        tasks=cfg["tasks"],
        scores=rows,
        stopping=table("stopping/summary.json")["groups"],
        offset=table("stop_control/summary.json")["test"],
        scales={name: scale_results(name) for name in ("numbers", "words")},
        wording=table("words/paired.json"),
        contrasts=report["contrasts_pp"],
        totals=totals,
        calibration=calibration,
        latency=table("latency/summary.json"),
        mix=table("mix/forecast.json")["tasks"],
        testMix=table("mix/summary.json")["tasks"],
        wall=table("wall/summary.json")["table"],
        fitted=table("extension/summary.json"),
    )


def html(measurements):
    """Only controlled, numerical records and synthetic task strings are embedded."""
    source = (WEB / "index.html").read_text(encoding="utf8")
    payload = json.dumps(measurements, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    model = json.dumps(portable(), separators=(",", ":"), allow_nan=False)
    for marker, content in (
        ("/* STYLE */", (WEB / "style.css").read_text()),
        ("/* METRICS */", (WEB / "metrics.js").read_text()),
        ("/* MODEL */", (WEB / "model.js").read_text()),
        ("@@MODEL@@", model),
        ("/* APP */", (WEB / "explorer.js").read_text()),
        ("@@EVIDENCE@@", payload.replace("<", r"\u003c")),
    ):
        check(source.count(marker) == 1, "Template missing a unique " + marker)
        source = source.replace(marker, content)
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/index.html")
    parser.add_argument("--check", action="store_true", help="Check for drift without rebuilding")
    args = parser.parse_args()
    page = html(data())
    if args.check:
        check(args.output.read_text(encoding="utf8") == page, "The HTML report is out of date")
    else:
        args.output.write_text(page, encoding="utf8")
    print(args.output, len(page.encode()), "bytes")
