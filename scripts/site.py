"""Build a self-contained HTML report. It has no server or CDN dependencies."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from hedge.field import formula
from hedge.wire import check, unpack

from .browser_model import portable
from .pools import pools
from .qa_cost import recorded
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


def qa_counts():
    """Return integer trial counts, independently of the interval summaries."""
    with (DATA / "qa/scores.csv").open(newline="") as f:
        rows = [
            dict(
                seed=int(row["seed"]),
                arm=row["arm"],
                budget=row["endpoint"],
                steps=int(row["updates"]),
                charge=int(row["charge"]),
                hits=int(row["hits"]),
                samples=int(row["samples"]),
            )
            for row in csv.DictReader(f)
            if row["arm"] in KEYS
        ]
    expected = {
        (seed, arm, budget)
        for seed in range(701, 721)
        for arm in KEYS
        for budget in ("steps", "work")
    }
    observed = {(r["seed"], r["arm"], r["budget"]) for r in rows}
    check(expected == observed and len(expected) == len(rows), "Incomplete QA trial counts")
    return rows


def qa_case():
    """Enumerate every preselection on one illustrated, frozen rehearsal group."""
    from itertools import combinations

    from hedge.estimator import Rule, Selection, decide
    from hedge.qa.archive import arrays

    path = DATA / "qa/check/train"
    u, r = (arrays(path / f"671-{name}.npz") for name in ("uniform", "race"))
    lengths, hits = u["lengths"][0, 1:2], u["flags"][0, 1:2] & 1
    check(lengths.tolist() == [[5, 10, 5, 10, 3, 10, 6, 2]], "Example token counts changed")
    check(hits.tolist() == [[0, 1, 0, 1, 0, 1, 0, 0]], "Example answers changed")

    def mask(row):
        return np.unpackbits(row["observed"][0, 1:2, None], axis=1, bitorder="little").astype(bool)

    first, original = mask(r), mask(u)
    cutoff = int(lengths[first].max())
    plans = []
    for group in combinations(range(8), 4):
        planned = np.isin(np.arange(8)[None, :], group)
        choice = Selection(first, planned, np.ones(1, bool))
        record = dict(slots=[i + 1 for i in group], original=np.array_equal(planned, original))
        for method in ("uniform", "race", "audit"):
            outcome = decide(hits, lengths, choice, Rule(method))
            paid = np.where(
                outcome.observed, lengths, 0 if method == "uniform" else np.minimum(lengths, cutoff)
            )
            check(int(paid.sum()) == int(outcome.work[0]), "Inconsistent schedule")
            record[method] = dict(
                spent=paid[0].tolist(),
                barrier=int(outcome.barrier[0]),
                weights=[
                    float(w) if seen else None
                    for w, seen in zip(outcome.weights[0], outcome.observed[0], strict=True)
                ],
            )
        plans.append(record)
    return dict(lengths=lengths[0].tolist(), hits=hits[0].tolist(), plans=plans)


def qa_orders():
    """Embed every invented prompt and greedy response, including unrecognized ones."""
    from hedge.qa import order
    from hedge.wire import read

    recipe = read(ROOT / "configs/qa-order.json")
    config = read(ROOT / "configs/qa.json")
    rows = list(order.trials(recipe))
    seeds, models = order.settings(config, recipe)
    summary = table("qa/order/summary.json")
    words = {}
    answers = {}
    for name in models:
        raw = unpack(DATA / f"qa/order/{name}.json.gz")["answers"]
        check(order.metrics(rows, raw) == summary["scores"][name], "Changed model response scores")
        # Dictionary IDs start at one so sign can carry the correctness bit.
        answers[name] = [
            words.setdefault(reply, len(words) + 1)
            * (1 if order.name_id(row, reply) == row.target else -1)
            for row, reply in zip(rows, raw, strict=True)
        ]
    check(len(answers) * len(rows) == summary["answers"], "Incomplete order panel")
    return dict(
        seeds=seeds,
        domains=[d["kind"] for d in recipe["domains"]],
        prompts=[dict(text=r.passage, question=r.question, target=r.names[r.target]) for r in rows],
        words=list(words),
        answers=answers,
        tasks=summary["tasks"],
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
        qa=table("qa/summary.json"),
        qaLive=table("qa/stream-check/summary.json"),
        qaOrder=qa_orders(),
        qaCase=qa_case(),
        qaPricing=recorded(),
        qaCounts=qa_counts(),
        qaTail=table("qa/tail/summary.json")["continuation"],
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
