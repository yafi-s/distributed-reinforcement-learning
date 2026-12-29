"""Export the tables in the technical report from machine-readable evidence."""

from __future__ import annotations

import math
from itertools import product

import numpy as np

from .results import (
    ARMS,
    EXTRA,
    KEYS,
    LABEL,
    LIVE,
    MODELS,
    PAPER,
    SCENARIOS,
    TASKS,
    distributed,
    geometry,
    index,
    scores,
    table,
)


def _write(name, rows):
    folder = PAPER / "values"
    folder.mkdir(exist_ok=True)
    n = None
    text = ["% Generated from evidence. Edit scripts/tables.py to change a table."]
    for r in rows:
        if r is None:
            text.append(r"\midrule")
        else:
            if n is not None and n != len(r):
                raise ValueError(f"Different numbers of fields in {name}")
            n = len(r)
            text.append(" & ".join(map(str, r)) + r" \\")
    (folder / (name + ".tex")).write_text("\n".join(text) + "\n")


def _signed(x):
    return f"${x:+.2f}$" if abs(x) >= 0.005 else "$0.00$"


def _ci(x, lo="lower", hi="upper", *, digits=2):
    mean, left, right = (f"{x[k]:+.{digits}f}" for k in ("mean", lo, hi))
    return f"${mean}\\ [\\,{left},\\,{right}\\,]$"


def _pp(x, scale=100):
    return f"{x * scale:.2f}"


def training():
    cfg = table("study/study.json")
    score = index(scores(), "task", "seed", "endpoint", "arm")
    mean = index(table("study/summary.json")["means"], "task", "endpoint", "arm")
    breakdown = table("study/breakdown.json")

    def at(task, arm, key, endpoint="steps"):
        return mean[task, endpoint, arm][key]["mean"]

    rows = []
    for arm in ARMS:
        if arm in ("uniform", "paired"):
            rows.append(None)
        cells = [LABEL[arm]]
        for t in TASKS:
            cells.extend(
                [
                    _pp(at(t, arm, "sampled")),
                    _pp(at(t, arm, "greedy")),
                    f"{at(t, arm, 'length'):.2f}",
                ]
            )
        rows.append(cells)
    _write("results", rows)
    rows = []
    for arm in ("uniform", "race", "audit", "paired", "mixture", "census"):
        cells = [LABEL[arm]]
        for t, cap in product(TASKS, ("work", "barrier")):
            cells.append(f"{at(t, arm, 'sampled', cap) * 100:.2f} ({at(t, arm, 'step', cap):.1f})")
        rows.append(cells)
    _write("budgets", rows)
    rows = []
    for i, s in enumerate(cfg["seeds"]):
        if i and i % 5 == 0:
            rows.append(None)
        rows.append(
            [s] + [_pp(score[t, s, "steps", a]["sampled"]) for t, a in product(TASKS, KEYS)]
        )
    _write("paired", rows)
    stability = []
    for j, r in enumerate(breakdown["stability"]):
        if j == 3:
            stability.append(None)
        left, right = r["pair"].split("-")
        lo, hi = r["leave_one_out_pp"]
        stability.append(
            [
                LABEL[r["task"]] if j % 3 == 0 else "",
                LABEL[left] + " $-$ " + LABEL[right],
                _signed(r["median_pp"]),
                r["positive"],
                r["tied"],
                r["negative"],
                f"$[{lo:+.2f}, {hi:+.2f}]$",
            ]
        )
    _write("stability", stability)
    levels = index(breakdown["strata"], "task", "level", "arm")
    rows = []
    for t in TASKS:
        if rows:
            rows.append(None)
        for level in ("2", "3", "4+"):
            base = levels[t, level, "uniform"]
            rows.append(
                [
                    LABEL[t] if level == "2" else "",
                    level,
                    base["prompts"],
                    _pp(base["sampled"]["mean"]),
                    *[_ci(levels[t, level, a]["vs_uniform_pp"]) for a in ("race", "audit")],
                ]
            )
    _write("strata", rows)
    checks = index(breakdown["diagnostic"], "task", "arm")
    rows = []
    for t in TASKS:
        if rows:
            rows.append(None)
        for a in ARMS[1:]:
            r = checks[t, a]
            rows.append(
                [
                    LABEL[t] if a == "uniform" else "",
                    LABEL[a],
                    *[f"{r[k]['mean']:.2f}" for k in ("accepted", "nonzero")],
                    *[_pp(r[k]["mean"]) for k in ("first_mixed", "planned_mixed")],
                    *[f"{r[k]['mean']:.3f}" for k in ("gradient_rms", "gradient_p95")],
                    f"{at(t, a, 'work') / 1000:.1f}" if a != "permuted" else "---",
                    f"{at(t, a, 'barrier') / 1000:.1f}" if a != "permuted" else "---",
                ]
            )
    _write("diagnostic", rows)


def fixed_policy():
    banks = geometry()
    q = table("qwen/summary.json")
    rows = []
    calib = []
    for name, bank in banks.items():
        m = bank["measures"]
        c = bank["calibration"]
        lo, hi = bank["projection_null_95pct"]
        reduction = bank["paired_95pct"]["reduction"]
        rows.append(
            [
                LABEL[name],
                f"{bank['mixed']}/{bank['prompts']}",
                f"{m['projection']:.2f} [{lo:.2f}, {hi:.2f}]",
                *[f"{m[k + '_over_uniform']:.2f}" for k in ("race", "paired", "audit")],
                f"{100 * m['reduction']:.1f} [{100 * reduction[0]:.1f}, {100 * reduction[1]:.1f}]",
            ]
        )
        h = c["heldout"]
        calib.append(
            [
                LABEL[name],
                f"{c['beta']:.3f}",
                f"{c['p']:.3f}",
                *[
                    f"{h[k]:.3f}"
                    for k in (
                        "audit_over_uniform",
                        "audit_span_over_uniform",
                        "audit_work_over_uniform",
                    )
                ],
                f"{np.mean(bank['mean_cosines']):.3f}",
            ]
        )
    _write("moments", rows)
    _write("rates", calib)
    checks = table("qwen/sensitivity.json")
    rows = []

    def result(label, n, pc, m):
        rows.append(
            [
                label,
                n,
                _pp(pc),
                *[
                    f"{m[k]:.3f}"
                    for k in (
                        "projection",
                        "race_over_uniform",
                        "paired_over_uniform",
                        "audit_over_uniform",
                    )
                ],
            ]
        )

    for label, stat in zip(("Strict", "Zero at cap", "All ended"), checks["variants"], strict=True):
        result(label, stat["prompts"], stat["success"], stat)
    for label, arm in [("Last number", "loose"), ("Logit offset", "offset")]:
        result(
            label,
            q[arm]["prompts"],
            q[arm]["totals"]["correct"] / q[arm]["prompts"],
            q[arm]["measures"],
        )
    _write("sensitivity", rows)
    rows = []
    for split in ("train", "test"):
        entry = table("replay", f"{split}.json")
        for method in ("uniform", "race"):
            rows.append(
                [
                    split.capitalize() if method == "uniform" else "",
                    LABEL[method],
                    _pp(entry["correct"][method]),
                    _pp(entry["mixed"][method]),
                    f"{entry['barrier'][method]:,.0f}",
                    f"{entry['work'][method]:,.0f}",
                    f"{entry['mixed_per_million_tokens'][method]:.2f}",
                ]
            )
    _write("public", rows)


def calibrated():
    general = table("extension/summary.json")
    extra = table("extension/training/summary.json")
    means = index(extra["means"], "task", "method")
    contrasts = index(extra["contrasts_pp"], "task", "pair")
    rates = []
    errors = []
    conditions = []
    for task in MODELS:
        record = table("extension", task + ".json")
        g = general[task]
        q = record["allocation"]["q"]
        gap = abs(record["certificate"]["gap"])
        exponent = math.floor(math.log10(gap)) if gap > 0 else 0
        proof = f"${gap / 10**exponent:.1f}\\cdot 10^{{{exponent}}}$" if gap > 0 else "0"
        rates.append([LABEL[task], *[f"{x:.4f}" for x in q], proof])
        kappa = g["conditioning"]
        conditions.append(
            [
                LABEL[task],
                f"{max(kappa['blocks']):,.1f}",
                *[f"{kappa['normal'][k]:,.1f}" for k in ("nested", "allocation")],
                f"{record['fixed_objective']:.4f}",
                f"{record['certificate']['regularized']:.4f}",
            ]
        )
        for method in ("lottery", "nested", "allocation"):
            stat = g["methods"][method]

            def cell(key, row=stat):
                v = row[key]
                a, b = v["paired_95pct"]
                return f"{v['mean']:.3f} [{a:.3f}, {b:.3f}]"

            errors.append(
                [
                    LABEL[task] if method == "lottery" else "",
                    LABEL[method],
                    cell("error_over_uniform"),
                    cell("span_over_uniform"),
                    f"{g['work_over_uniform']['mean']:.3f}",
                ]
            )
    _write("allocation", rates)
    _write("conditions", conditions)
    _write("efficiency", errors)
    rows = []
    for t in TASKS:
        if rows:
            rows.append(None)
        for a in EXTRA:
            v = means[t, a]
            rows.append(
                [
                    LABEL[t] if a == "lottery" else "",
                    LABEL[a],
                    _pp(v["sampled"]["mean"]),
                    _pp(v["greedy"]["mean"]),
                    *[_ci(contrasts[t, a + "-" + b]) for b in ("uniform", "audit")],
                    f"{v['work']['mean'] / 1000:.1f}",
                    f"{v['barrier']['mean'] / 1000:.1f}",
                ]
            )
    _write("extra", rows)


def physical():
    latency = index(table("latency/summary.json"), "task", "scenario", "arm")
    rows = []
    for t, sc in product(TASKS, SCENARIOS):
        if rows:
            rows.append(None)
        for a in LIVE:
            r = latency[t, sc, a]
            rows.append(
                [
                    LABEL[t] if sc == "healthy" and a == "uniform" else "",
                    LABEL[sc] if a == "uniform" else "",
                    LABEL[a],
                    *[f"{r['percentiles_ms'][k]:.2f}" for k in ("p50", "p95", "p99")],
                    *[f"{r['means'][k]:.2f}" for k in ("tokens", "dropped_tokens", "attempts")],
                    f"{r['means']['same_group'] * 100:.1f}",
                ]
            )
    _write("latency", rows)
    wall = table("wall/summary.json")["table"]
    rows = []
    for task in TASKS:
        if rows:
            rows.append(None)
        for method in LIVE:
            r = wall[task][method]
            rows.append(
                [
                    LABEL[task] if method == "uniform" else "",
                    LABEL[method],
                    f"{r['steps']['mean']:.1f}",
                    f"{r['tokens']['mean']:,.0f}",
                    f"{r['sampled_pct']['mean']:.2f}",
                    f"{r['greedy_pct']['mean']:.2f}",
                    _ci(r["paired"]["sampled_pct"]) if method != "uniform" else "---",
                ]
            )
    _write("wall", rows)
    rows = []
    for record in table("handoff/summary.json"):
        r = record
        pause = r["pause"]
        if rows and pause == 1:
            rows.append(None)
        text = [LABEL[r["task"]] if pause == 1 else "", pause, r["matched"]]
        if r["matched"]:
            text.extend(
                [
                    f"{r['bytes']:,}",
                    *[f"{r[k]:.2f}" for k in ("restart_ms", "resume_ms")],
                    _signed(r["median_delta_ms"]),
                    f"{r['resume_faster']}/{r['matched']}",
                ]
            )
        else:
            text.extend(["---"] * 5)
        rows.append(text)
    _write("handoff", rows)


def rank_table():
    rows = []
    for arm, values in distributed().items():
        pos = [r for r in values if r["norm"]]
        split = sum(r["counts"][0] != r["counts"][1] for r in values)
        errors = [100 * r["control"] / r["norm"] for r in pos]
        correct = [1e7 * r["difference"] / r["norm"] for r in pos]
        rows.append(
            [
                LABEL[arm],
                split,
                len(pos),
                f"{np.max(correct):.2f}",
                *[f"{value:.2f}" for value in np.percentile(errors, [50, 95, 100])],
            ]
        )
    _write("ranks", rows)


def families():
    data = table("families/summary.json")
    output = []
    for name in TASKS:
        for split in ("primary", "additional"):
            r = data[name][split]
            if output:
                output.append(None)
            for i, row in enumerate(r["contrasts_pp"]):
                a, b = row["pair"].split("-")
                lo, hi = row["crossed"]
                c = row["seed"]
                output.append(
                    [
                        LABEL[name] if i == 0 and split == "primary" else "",
                        ("Original" if split == "primary" else "Added") if not i else "",
                        r["distinct_families"] if not i else "",
                        LABEL[a] + " $-$ " + LABEL[b],
                        _signed(c["mean"]),
                        f"$[{c['lower']:+.2f}, {c['upper']:+.2f}]$",
                        f"$[{lo:+.2f}, {hi:+.2f}]$",
                    ]
                )
    _write("families", output)


def population_table():
    stats = table("population/summary.json")
    lookup = index(stats["policies"], "task", "seed", "arm")
    rows = []
    for task in TASKS:
        if rows:
            rows.append(None)
        for arm in ("warm", *KEYS):
            pair = [lookup[task, seed, arm] for seed in (101, 111)]
            r = stats["groups"][task][arm]
            rows.append(
                [
                    LABEL[task] if arm == "warm" else "",
                    LABEL[arm],
                    f"{r['projection']:.3f}",
                    f"{r['relative_bias']:.3f}",
                    f"{r['negative']}/{r['prompts'] - r['excluded']}",
                    *[
                        f"{item['mean_cosine']:.3f}" if item["mean_cosine"] is not None else "---"
                        for item in pair
                    ],
                ]
            )
    _write("population", rows)


def prediction():
    fixed = table("forecast/summary.json")
    stats = table("forecast/training/summary.json")
    means = index(stats["means"], "task", "method")
    contrasts = index(stats["contrasts_pp"], "task", "pair")
    supplement = index(table("extension/training/summary.json")["means"], "task", "method")
    errors, scores, controls = [], [], []

    def cell(r):
        lo, hi = r["paired_95pct"]
        return f"{r['mean']:.3f} [{lo:.3f}, {hi:.3f}]"

    for name in MODELS:
        r = fixed[name]
        errors.append(
            [
                LABEL[name],
                f"{r['same_head']}/{r['pools']}",
                cell(r["forecast_over_lottery"]),
                cell(r["forecast_over_uniform"]),
                f"{r['lottery']['same']['mean']:.3f}",
                f"{r['forecast']['same']['mean']:.3f}",
            ]
        )
        coef = table("forecast", name + ".json")["forecast"]["table"]
        controls.append(
            [
                LABEL[name],
                *[
                    f"${coef[h][z]:+.3f}$"
                    for h in range(5)
                    for z in (0, 1)
                    if (h, z) not in ((0, 1), (4, 0))
                ],
            ]
        )
        if name in TASKS:
            scores.append(
                [
                    LABEL[name],
                    _pp(supplement[name, "lottery"]["sampled"]["mean"]),
                    _pp(means[name, "forecast"]["sampled"]["mean"]),
                    *[
                        _ci(contrasts[name, "forecast-" + b])
                        for b in ("lottery", "uniform", "audit")
                    ],
                ]
            )
    _write("prediction", errors)
    _write("forecast", scores)
    _write("controls", controls)


def mixture():
    test = table("mix/summary.json")["tasks"]
    rows = []
    for name, values in test.items():
        if rows:
            rows.append(None)
        for j, r in enumerate(values):
            row = [LABEL[name] if j == 0 else "", f"{100 * r['share']:.0f}\\%"]
            for a in ("uniform", "replica"):
                row.extend(_pp(r[k][a]["miss"]["mean"]) for k in ("forecast", "measured"))
            delta = r["measured"]["difference"]
            row.extend(_signed(delta[k]["mean"]) for k in ("elapsed_ms", "tokens"))
            rows.append(row)
    _write("mix", rows)


def distortion_table():
    data = table("distortion/summary.json")
    errors = {(r["groups"], r["method"], r["metric"]): r for r in data["errors"]}
    rows = []
    for n in sorted({k[0] for k in errors}):
        row = [str(n)]
        for key in ("distortion", "null", "projection"):
            for method in ("plugin", "cross"):
                r = errors[n, method, key]
                if key == "distortion":
                    row.append(_signed(r["mean_error"]))
                row.append(f"{r['median_absolute_error']:.2f}")
        rows.append(row)
    _write("distortion", rows)


def reversal_table():
    row = table("reversals/summary.json")["example"]
    rows = []
    for name, title in (("", "Original"), ("preselect", "+ Preselect"), ("race", "+ Race")):
        data = row["curves"][name]["points"][-1] if name else row["before"]
        if name and data["distance"] != 0.001:
            raise ValueError("Changed distance")
        keys = ("short_failure", "later_failure", "success", "retained", "mixed")
        rows.append([title, *[f"{data[k] * 100:.3f}" for k in keys]])
    _write("reversal", rows)


def number_tables(name="numbers"):
    study = table(name, "summary.json")
    cfg = table(name, "config.json")
    changes = (
        index(table(name, "paired.json")["interaction_pp"], "rate", "pair")
        if name == "words"
        else {}
    )
    metrics = ("sampled", "one", "two", "short", "greedy")
    means = index(study["means"], "rate", "arm")

    def cells(d):
        return [_pp(d[k]) for k in metrics]

    rows = [["---", "Pretrained", *cells(study["initial"]), "---"]]
    effects = []
    for key, rate in sorted(cfg["rates"].items(), key=lambda item: item[1]):
        rows.append(None)
        if effects:
            effects.append(None)
        for arm in cfg["methods"]:
            d = means[key, arm]
            rows.append(
                [
                    f"{rate:.3f}" if arm == "uniform" else "",
                    LABEL[arm],
                    *cells(d),
                    f"{d['delta_l2']:.2f}",
                ]
            )
        for j, d in enumerate(x for x in study["contrasts_pp"] if x["rate"] == key):
            i, k = d["pair"].split("-")
            lo, hi = d["crossed"]
            title = "Means" if i == "mean_race" else LABEL[i] + " $-$ " + LABEL[k]
            effects.append(
                [
                    f"{rate:.3f}" if j == 0 else "",
                    title,
                    _ci(d, digits=3),
                    f"$[{lo:+.3f},\\,{hi:+.3f}]$",
                ]
            )
            if changes:
                matched = changes.get((key, d["pair"]))
                effects[-1].append(_ci(matched, digits=3) if matched else "---")
    _write(name, rows)
    _write("word-effects" if changes else "number-effects", effects)


def stop_table():
    study = table("stopping/summary.json")["groups"]
    rows = []
    for k, title in (("success_pp", "Success"), ("actions", "Length"), ("missed_pp", "Missed")):
        if rows:
            rows.append(None)
        for level in ("all", "2", "3", "4+"):
            estimates = study[level][k]
            effects = estimates["differences"]
            rows.append(
                [
                    title if level == "all" else "",
                    level,
                    *[f"{estimates['cells'][c]:.2f}" for c in ("PP", "PR", "RP", "RR")],
                    _ci(effects["content"]),
                    _ci(effects["stop"]),
                    _signed(effects["interaction"]["mean"]),
                ]
            )
    _write("stopping", rows)


def offset_tables():
    data = table("stop_control/summary.json")
    row = []
    for title, key in [("Average", "average"), ("Match", "match")]:
        if row:
            row.append(None)
        for depth in ("2", "3", "4"):
            record = data["crossed"][depth][key]
            row.append(
                [
                    title if depth == "2" else "",
                    depth,
                    data["pairs"][depth],
                    *[
                        _signed(record["means"][arm])
                        for arm in ("warm", "uniform", "race", "audit")
                    ],
                    _ci(record["differences"]["race-uniform"]),
                ]
            )
    _write("crossed-stop", row)
    rows = []
    for d in ("all", "2", "3", "4+"):
        group = data["test"][d]
        score = group["success_pp"]
        rows.append(
            [
                d,
                *[f"{score['means'][a]:.2f}" for a in ("uniform", "race", "adjusted")],
                _ci(score["differences"]["adjusted-race"]),
                _ci(score["differences"]["adjusted-uniform"]),
                *[f"{group['actions']['means'][a]:.2f}" for a in ("uniform", "race", "adjusted")],
            ]
        )
    _write("offset", rows)


def first_step():
    exact = table("optimizer.json")
    scale = exact["ticks_per_unit"]

    def number(bounds):
        # Require the two ends of each rigorous enclosure to give the same
        # rounded number in print. The JSON retains integer endpoints.
        lo, hi = [f"{x / scale:+.6f}" for x in bounds]
        if lo != hi:
            raise ValueError("Ambiguous rounding of optimizer enclosure")
        return f"${lo}$"

    rows = []
    for key in ("uniform", "race", "paired", "audit"):
        row = exact["methods"][key]
        rows.append([LABEL[key], number(row["raw"]), *[number(x["step"]) for x in row["batches"]]])
    _write("first-step", rows)


def render():
    for func in (
        training,
        rank_table,
        families,
        stop_table,
        offset_tables,
        number_tables,
        lambda: number_tables("words"),
        population_table,
        distortion_table,
        reversal_table,
        prediction,
        fixed_policy,
        calibrated,
        physical,
        mixture,
        first_step,
    ):
        func()
