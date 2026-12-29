"""Reconstruct all reported QA estimates using NumPy and SciPy only."""

from __future__ import annotations

import argparse
import csv
import io
import math
from pathlib import Path

import numpy as np

from ..audit import compare
from ..wire import check, dump, equivalent, read
from . import archive, design, enrollment, plan, stats, validate, years


def learner_metrics(record, rule, cfg):
    selected = np.unpackbits(record["observed"][:, :, None], axis=2, bitorder="little").astype(bool)
    rewards = (record["flags"] & design.HIT) > 0
    nonzero = np.any(record["coefficients"] != 0, axis=-1)
    return dict(
        work=int(record["work"].sum()) if rule != "permuted" else None,
        barrier=int(record["barrier"].sum()) if rule != "permuted" else None,
        active=float(nonzero.mean() * 100.0),
        observed=float(selected.sum(-1).mean()),
        drawn=int(record["lengths"].size),
        actions=int(record["lengths"].sum()),
        nodes=int(record["nodes"].sum()),
        raw_em=float(rewards.mean() * 100),
        retained_em=float(rewards[selected].mean() * 100),
        clipped=float((record["norm"] > cfg["clip_norm"]).mean() * 100),
        norm=float(record["norm"].mean(dtype=float)),
    )


def aggregate(entries):
    return {
        k: None if entries[0][k] is None else float(np.mean([row[k] for row in entries]))
        for k in entries[0]
    }


def replay_pools(record):
    # Each question gets equal weight. These are conditional expectations
    # over the 70 Preselect choices or over every tie at the Race cutoff.
    n = 8
    length = record["lengths"].reshape(-1, n)
    hits = (record["flags"] & design.HIT).reshape(-1, n)
    pairs = np.stack([compare(x, y, n, 4) for x, y in zip(length, hits, strict=True)])

    # Early tie breaking is independent of the preselected subset. Compute
    # the joint probability of each change by multiplying within each pool.
    def all_wrong(x, y):
        cutoff = int(np.partition(x, 3)[3])
        if y[x < cutoff].any():
            return 0.0
        tie = x == cutoff
        take = 4 - int((x < cutoff).sum())
        return math.comb(int((y[tie] == 0).sum()), take) / math.comb(int(tie.sum()), take)

    race_zero = np.array([all_wrong(x, y) for x, y in zip(length, hits, strict=True)])
    u, r = pairs[:, :, 1].T
    lost_wrong = u * race_zero
    lost_right = u * (1.0 - r - race_zero)
    gained = (1.0 - u) * r
    check(
        np.allclose(gained - lost_right - lost_wrong, r - u),
        "Reward transition decomposition failed",
    )
    joint = np.stack([lost_wrong, lost_right, gained], axis=-1)
    return pairs.mean(0), joint.mean(0)


def training_stats(cfg, records, models):
    runs = {}
    limits = {}
    trends = {}
    for arm in cfg["arms"]:
        series = [records[seed, arm] for seed in cfg["seeds"]]
        per_seed = [learner_metrics(r, arm, cfg) for r in series]
        runs[arm] = aggregate(per_seed)
        lengths = np.concatenate([r["lengths"] for r in series], axis=1)
        good = np.concatenate([r["flags"] & design.HIT for r in series], axis=1)
        logp = np.concatenate([r["logp"] for r in series], axis=1)
        trends[arm] = []
        for start in range(0, cfg["updates"], 16):
            block = slice(start, start + 16)
            trends[arm].append(
                dict(
                    start=start + 1,
                    end=min(cfg["updates"], start + 16),
                    mean_em=float(100 * good[block].mean()),
                    length=float(lengths[block].mean()),
                    nats=float(-logp[block].mean(dtype=float)),
                )
            )
        if arm != "permuted":
            labels = [archive.key(s, arm, "work") for s in cfg["seeds"]]
            steps = [models[k]["step"] for k in labels]
            charges = [int(r["work"][:stop].sum()) for stop, r in zip(steps, series, strict=True)]
            limits[arm] = dict(
                mean_steps=float(np.mean(steps)),
                min_steps=min(steps),
                max_steps=max(steps),
                charge=float(np.mean(charges)),
                minimum_charge=min(charges),
                maximum_charge=max(charges),
                terminal=steps.count(cfg["updates"]),
            )
    pools = [replay_pools(records[seed, "uniform"]) for seed in cfg["seeds"]]
    trials = np.stack([v[0] for v in pools])
    joint = np.stack([v[1] for v in pools]) * 100.0
    transitions = {
        key: stats.interval(joint[:, i])
        for i, key in enumerate(("mixed_to_wrong", "mixed_to_right", "constant_to_mixed"))
    }
    replay = {}
    for i, (metric, scale) in enumerate(
        (("em", 100.0), ("mixed", 100.0), ("barrier", 1.0), ("tokens", 1.0))
    ):
        x, y = trials[:, :, i].T * scale
        replay[metric] = dict(
            uniform=float(x.mean()), race=float(y.mean()), delta=stats.interval(y - x)
        )
    return dict(fits=runs, work=limits, replay=replay, curves=trends, transitions=transitions)


def make_rows(cfg, scores, models, records):
    rows = []
    for name, temp in archive.frozen(cfg).items():
        rows.append(
            dict(
                seed="",
                arm="base",
                temperature=temp,
                endpoint="frozen",
                updates=0,
                charge=0,
                **scores[name]["main"],
            )
        )
    for seed in cfg["seeds"]:
        for arm, budget in archive.endpoints(cfg["arms"]):
            name = archive.key(seed, arm, budget)
            steps = models[name]["step"]
            work = records[seed, arm]["work"]
            rows.append(
                dict(
                    seed=seed,
                    arm=arm,
                    temperature=cfg["temperature"],
                    endpoint=budget,
                    updates=steps,
                    charge=int(work[:steps].sum()) if arm != "permuted" else "",
                    **scores[name]["main"],
                )
            )
    return rows


def as_csv(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: (f"{x:.8f}" if isinstance(x, float) else x) for k, x in row.items()})
    return out.getvalue()


def render(cfg, pilot, records, models, index, panel, arrays):
    scores = stats.score_all(index, panel, arrays)
    info = dict(
        training_fits=len(records),
        updates=len(records) * cfg["updates"],
        training_completions=sum(r["lengths"].size for r in records.values()),
        training_tokens=sum(int(r["lengths"].sum()) for r in records.values()),
        training_nodes=sum(int(r["nodes"].sum()) for r in records.values()),
        evaluation_settings=len(index["order"]),
        adapters=len(models),
        evaluation_completions=arrays["lengths"].size,
        evaluation_tokens=int(arrays["lengths"].sum()),
        evaluation_nodes=int(arrays["nodes"].sum()),
        cohorts={
            name: dict(
                questions=len(ids),
                articles=len(np.unique(panel["title"][ids])),
                passages=len(np.unique(panel["passage"][ids])),
                mean_references=float(panel["references"][ids].mean()),
            )
            for name, ids in stats.cohorts(panel).items()
            if len(ids)
        },
    )
    report = dict(
        size=info,
        pilot=pilot,
        constants=index["constants"],
        training=training_stats(cfg, records, models),
        controls={key: scores[key] for key in archive.frozen(cfg)},
        results=stats.means(cfg, scores),
        primary=stats.primary(cfg, index, panel, arrays),
        pointwise=stats.secondary(cfg, scores),
        interactions=stats.differences_between_sets(cfg, scores),
    )
    cohorts = [
        dict(setting=key, cohort=cohort, **numbers)
        for key, metrics in scores.items()
        for cohort, numbers in metrics.items()
        if cohort != "main"
    ]
    return report, as_csv(make_rows(cfg, scores, models, records)), as_csv(cohorts)


def records_only(folder, cfg, bank, with_weights):
    records, models = validate.training(folder, cfg, bank, with_weights)
    index, panel, arrays = validate.evaluation(folder, cfg, bank, models)
    return records, models, index, panel, arrays


def audit_training(folder, configs=Path("configs"), with_weights=False):
    """Replay the training rules without access to the evaluation answers."""
    cfg = read(configs / "qa.json")
    _, bank = plan.verify_pilot(folder / "pilot", cfg, configs)
    records, models = validate.training(folder, cfg, bank, with_weights)
    index, panel = validate.roster(folder, cfg, bank, models)
    overlap = enrollment.verify(folder, cfg, bank, index, panel)
    stats = training_stats(cfg, records, models)
    print(
        f"{len(records)} fits / {len(records) * cfg['updates']:,} updates / "
        f"{len(models)} endpoint records / {overlap['questions']:,} distinct training questions"
    )
    print("Replayed on identical Preselect training pools, averaging over plans and ties")
    print(
        f"{'per question':22} {'Preselect':>10} {'Race':>10} {'difference':>12} {'decreases':>11}"
    )
    for key, label in [
        ("em", "Correct answers (%)"),
        ("mixed", "Mixed rewards (%)"),
        ("barrier", "Ticks"),
        ("tokens", "Decode tokens"),
    ]:
        row = stats["replay"][key]
        d = row["delta"]
        print(
            f"{label:22} {row['uniform']:10.2f} {row['race']:10.2f} {d['mean']:+12.2f}"
            f" {d['negative']:8d}/{d['n']}"
        )
    print("Decreases count paired training seeds. No evaluation outcomes were read.")
    return stats


def show(summary):
    size = summary["size"]
    print(
        f"QA: {size['training_fits']} fits, {size['updates']} updates, {size['adapters']} adapters, {size['evaluation_completions']:,} evaluation answers"
    )
    print("Paired strict EM differences in points, simultaneous 95% t intervals")
    for row in summary["primary"]:
        a = row["paired"]
        print(
            f"{row['budget']:6s} {row['arm']:6s} - {row['reference']:7s} {a['mean']:+.3f} [{a['low']:+.3f}, {a['high']:+.3f}]"
        )


def verify(folder, configs=Path("configs"), write=False, with_weights=False):
    cfg = read(configs / "qa.json")
    pilot, bank = plan.verify_pilot(folder / "pilot", cfg, configs)
    if (folder / "check").exists():
        records_only(folder / "check", read(configs / "qa-check.json"), bank, False)
    material = records_only(folder, cfg, bank, with_weights)
    result, table, cohorts = render(cfg, pilot, *material)
    result["size"]["overlap"] = enrollment.verify(folder, cfg, bank, material[2], material[3])
    result["years"] = years.summarize(folder, cfg, *material[2:])
    if write:
        dump(folder / "summary.json", result)
        (folder / "scores.csv").write_text(table)
        (folder / "cohorts.csv").write_text(cohorts)
    else:
        check(equivalent(read(folder / "summary.json"), result), "QA analysis changed")
        check((folder / "cohorts.csv").read_text() == cohorts, "QA cohort scores changed")
        check(
            (folder / "scores.csv").read_text() == table,
            "Question-answering endpoint scores changed",
        )
    show(result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("evidence/qa"))
    parser.add_argument("--configs", type=Path, default=Path("configs"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--training-only", action="store_true", help=audit_training.__doc__)
    parser.add_argument("--with-weights", action="store_true")
    mode.add_argument("--check-smoke", metavar="BANK_ROOT", type=Path)
    args = parser.parse_args()
    if args.training_only:
        audit_training(args.folder, args.configs, args.with_weights)
    elif args.check_smoke:
        bank = read(args.check_smoke / "bank/index.json")
        cfg = read(args.configs / "qa-check.json")
        records, models, index, panel, arrays = records_only(
            args.folder, cfg, bank, args.with_weights
        )
        print(
            len(records),
            "practice fits checked,",
            len(models),
            "adapters,",
            arrays["flags"].size,
            "evaluation outcomes",
        )
    else:
        verify(args.folder, args.configs, args.write, args.with_weights)
