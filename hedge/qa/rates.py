"""A second, prespecified family of estimates on fresh seeds and two learning rates."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..wire import check, dump, equivalent, read, sha
from . import archive, compare, design, enrollment, report, stats

RATES = {"chosen": 0.003, "lower": 0.001}
ARMS = ("uniform", "race")


def configuration(configs, tag):
    cfg = read(configs / f"qa-rate-{tag}.json")
    expected = dict(
        read(configs / "qa-stream.json"),
        seeds=list(range(721, 741)),
        arms=list(ARMS),
        lr=RATES[tag],
        shard_offset=2,
    )
    check(cfg == expected and cfg["shard_stride"] == 4, "Learning-rate plan changed")
    return cfg


def contrasts(delta):
    """The interaction is a difference of paired gaps, never of interval endpoints."""
    out = []
    for budget in stats.BUDGETS:
        d = delta[budget]
        check(d.keys() == RATES.keys(), "Missing rate")
        for tag, v in {**d, "chosen_minus_lower": d["chosen"] - d["lower"]}.items():
            out.append(
                dict(
                    budget=budget,
                    contrast=tag,
                    paired=stats.interval(v, comparisons=6),
                    differences=v.tolist(),
                )
            )
    return out


def first_update(records):
    # Learning rate cannot change any of these pre-step measurements. It can
    # change the resulting model, which is deliberately absent from the check.
    fields = ("actions", "lengths", "observed", "rewards", "coefficients", "logp", "work")
    return {
        key: tuple(np.asarray(entry[k][0]).tobytes() for k in fields)
        for key, entry in records.items()
    }


def extract(cfg, panel, records, models, idx, scores):
    """One row per arm, training seed and endpoint. Keep exact counts for checking."""
    rows = []
    selected = scores["flags"][:, panel["main"], 1:]
    totals = selected.shape[1] * selected.shape[2]
    for seed in cfg["seeds"]:
        for arm, budget in archive.endpoints(cfg["arms"]):
            key = archive.key(seed, arm, budget)
            model = models[key]
            step = model["step"]
            work = int(records[seed, arm]["work"][:step].sum())
            count = int((selected[idx["order"].index(key)] & design.HIT).sum())
            rows.append(
                dict(
                    seed=seed,
                    rate=cfg["lr"],
                    arm=arm,
                    budget=budget,
                    updates=step,
                    tokens=work,
                    hits=count,
                    samples=totals,
                    em=100.0 * count / totals,
                )
            )
    return rows


def paired(rows, seeds):
    """Recover contrasts by matching identities, independent of file and row order."""
    key = {(r["budget"], r["rate"], r["arm"], r["seed"]): r for r in rows}
    expected = {
        (b, r, a, s) for b in stats.BUDGETS for r in RATES.values() for a in ARMS for s in seeds
    }
    check(set(key) == expected and len(key) == len(rows), "Incomplete or duplicated rate panel")
    estimates, means = {}, {}
    for budget in stats.BUDGETS:
        estimates[budget] = {}
        means[budget] = {}
        for tag, rate in RATES.items():
            arms = {}
            means[budget][tag] = {}
            for arm in ARMS:
                group = [key[budget, rate, arm, seed] for seed in seeds]
                arms[arm] = np.array([r["em"] for r in group])
                means[budget][tag][arm] = {
                    k: float(np.mean([r[k] for r in group])) for k in ("em", "updates", "tokens")
                }
            estimates[budget][tag] = arms["race"] - arms["uniform"]
    return means, contrasts(estimates)


def original_scores(reference, main, cfg, index, sub, shared):
    """Extract the exact same inputs from the full-pool study and compare frozen outputs."""
    directory = reference / "eval"
    original = read(directory / "index.json")
    for field in ("bank", "questions", "panel", "shards", "constants"):
        check(index[field] == original[field], "Rate study cohort differs from main study")
    check(original["panel"] == sha(directory / "panel.npz"), "Main panel mismatch")
    check(original["config"] == archive.ident(main), "Wrong reference study")
    check(original["order"][0] == index["order"][0] == "base", "Wrong frozen reference")
    chunks = []
    for part in archive.shards(cfg, index["shards"]):
        ref = compare._read_shard(directory, original, part)
        live = compare._read_shard(shared / "eval", index, part)
        for k in ref:
            check(np.array_equal(ref[k][0], live[k][0]), "Changed frozen control")
        chunks.append(ref["flags"])
    hits = np.concatenate(chunks, axis=1)[:, sub["main"], 1:] & design.HIT
    masked = {}
    for budget in stats.BUDGETS:
        mean = {}
        for arm in ARMS:
            lookup = [original["order"].index(archive.key(s, arm, budget)) for s in main["seeds"]]
            mean[arm] = float(100 * hits[lookup].mean())
        masked[budget] = dict(**mean, delta=mean["race"] - mean["uniform"])
    return masked


def render(folder, reference, configs, with_weights):
    bank = read(reference / "pilot/index.json")
    main = read(configs / "qa.json")
    rows = []
    anchors = []
    for tag in RATES:
        cfg = configuration(configs, tag)
        run = folder / tag
        records, models, idx, sub, arrays = report.records_only(run, cfg, bank, with_weights)
        full = archive.arrays(run / "eval/panel.npz")
        overlap = enrollment.verify(run, cfg, bank, idx, full)
        parts = archive.shards(cfg, idx["shards"])
        check(
            len(parts) == 36 and len(sub["main"]) == 2483 and len(sub["question"]) == 2576,
            "Changed rate evaluation panel",
        )
        expected = {s: read(run / "train" / f"{s}-uniform.json")["start"] for s in cfg["seeds"]}
        masked = original_scores(reference, main, cfg, idx, sub, run)
        anchors.append(
            (
                first_update(records),
                expected,
                overlap,
                masked,
                read(run / "enrollment.json")["training"],
            )
        )
        rows.extend(extract(cfg, sub, records, models, idx, arrays))
    check(anchors[0] == anchors[1], "Pre-update draws, weights or cohorts differ across rates")
    means, effects = paired(rows, cfg["seeds"])
    return dict(
        seeds=cfg["seeds"],
        questions=len(sub["main"]),
        articles=len(np.unique(sub["title"][sub["main"]])),
        shards=parts,
        baseline=masked,
        training_overlap=overlap,
        fits=len(records) * len(RATES),
        updates=len(records) * len(RATES) * cfg["updates"],
        adapters=len(models) * len(RATES),
        evaluation_answers=arrays["flags"].size * len(RATES),
        means=means,
        contrasts=effects,
    ), report.as_csv(rows)


def verify(
    reference=Path("evidence/qa"),
    configs=Path("configs"),
    folder=None,
    write=False,
    with_weights=False,
):
    folder = folder or reference / "rates"
    summary, csv = render(folder, reference, configs, with_weights)
    if write:
        dump(folder / "summary.json", summary)
        (folder / "scores.csv").write_text(csv)
    else:
        check(equivalent(summary, read(folder / "summary.json")), "Rate results differ")
        check((folder / "scores.csv").read_text() == csv, "Rate table differs")
    print("Live rate sensitivity, fresh seeds, 95% simultaneous t intervals in points")
    for row in summary["contrasts"]:
        v = row["paired"]
        print(
            f"{row['budget']:5s} {row['contrast']:18s} {v['mean']:+.3f} [{v['low']:+.3f}, {v['high']:+.3f}]"
        )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path)
    parser.add_argument("--reference", type=Path, default=Path("evidence/qa"))
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--with-weights", action="store_true")
    args = parser.parse_args()
    verify(args.reference, folder=args.folder, write=args.write, with_weights=args.with_weights)
