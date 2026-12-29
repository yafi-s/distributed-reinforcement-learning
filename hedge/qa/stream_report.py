"""Compare actual stops with masking on identical training tapes and question batches."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..wire import check, dump, equivalent, read
from . import archive, design, report, stats

ARMS = ("uniform", "race", "audit")


def settings(original, stream):
    expected = dict(
        original,
        arms=list(ARMS),
        collector="stream",
        frozen_temperatures=[],
        shard_offset=1,
        shard_stride=4,
    )
    check(stream == expected, "Stream experiment differs from the paired design")


def first_difference(x, y):
    check(x.shape == y.shape, "Unaligned training traces")
    changed = np.flatnonzero((x != y).reshape(len(x), -1).any(1))
    return int(changed[0] + 1) if changed.size else None


def trajectory(main, live):
    visible = np.unpackbits(main["observed"][..., None], bitorder="little", axis=2).astype(bool)
    done = np.unpackbits(live["finished"][..., None], bitorder="little", axis=2).astype(bool)
    labels = np.where(visible, main["flags"] & design.HIT, -1.0).astype(np.int8)
    actual = live["rewards"]
    shared = visible & (actual >= 0)
    lengths = live["lengths"]
    return dict(
        first_model=first_difference(main["model"], live["model"]),
        first_mask=first_difference(main["observed"], live["observed"]),
        first_visible_outcome=first_difference(labels, actual),
        first_shared_reward=first_difference(labels * shared, actual * shared),
        first_charge=first_difference(main["work"], live["work"]),
        completed=int(done.sum()),
        unlaunched=int((lengths == 0).sum()),
        canceled=int(((lengths > 0) & ~done).sum()),
        visible=int((actual >= 0).sum()),
        tokens=int(lengths.sum()),
        masked_charge=int(main["work"].sum()),
        nodes=int(live["nodes"].sum()),
        matched_labels=int(((labels == actual) & shared).sum()),
        jointly_visible=int(shared.sum()),
        matched_masks=int((main["observed"] == live["observed"]).sum()),
    )


def _paired(x):
    if len(x) == 1:
        return dict(mean=float(x[0]), n=1)
    return stats.interval(x)


def compare_scores(seeds, keys, masked, live):
    changes = {}
    contrasts = {}
    for budget in stats.BUDGETS:
        changes[budget] = {}
        contrasts[budget] = {}
        by_rule = {}
        for arm in ARMS:
            lookup = [keys.index(archive.key(s, arm, budget)) for s in seeds]
            a, b = masked[lookup], live[lookup]
            by_rule[arm] = a, b
            changes[budget][arm] = dict(
                masked=float(a.mean()), live=float(b.mean()), change=_paired(b - a)
            )
        for arm, ref in stats.PAIRS:
            a, b = by_rule[arm]
            u, v = by_rule[ref]
            contrasts[budget][arm + "-" + ref] = dict(
                masked=_paired(a - u), live=_paired(b - v), change=_paired((b - v) - (a - u))
            )
    return changes, contrasts


def render(folder, reference, original, cfg, bank, with_weights=False):
    settings(original, cfg)
    main, _, idx, panel, arrays = report.records_only(reference, original, bank, False)
    live, models, run, subset, view = report.records_only(folder, cfg, bank, with_weights)
    for k in ("bank", "questions", "panel", "shards", "constants"):
        check(idx[k] == run[k], f"Question sets differ in {k}")

    parts = archive.shards(cfg, idx["shards"])
    batch = cfg["eval_batch"]
    rows = np.flatnonzero(np.isin(np.arange(len(panel["question"])) // batch, parts))
    check(np.array_equal(panel["question"][rows], subset["question"]), "Wrong subset")
    q = subset["main"]
    check(len(q) and set(rows[q]) == set(rows) & set(panel["main"]), "SQuAD subset drift")
    keys = run["order"]
    names = [idx["order"].index(k) for k in keys]
    for part in parts:
        f = Path("eval") / f"{part:04d}.npz"
        a, b = (archive.arrays(d / f) for d in (reference, folder))
        for k in a:
            check(np.array_equal(a[k][names[0]], b[k][0]), "Frozen control failed")
    masked = arrays["flags"][np.ix_(names, rows[q])]
    streamed = view["flags"][:, q]

    def em(flags):
        return 100 * ((flags[:, :, 1:] & design.HIT) != 0).mean((1, 2))

    x, y = em(masked), em(streamed)
    changes, contrasts = compare_scores(cfg["seeds"], keys, x, y)
    totals, records = {}, {}
    for arm in ARMS:
        trials = {}
        for seed in cfg["seeds"]:
            a = archive.get_fit(reference, original, seed, arm)
            b = archive.get_fit(folder, cfg, seed, arm)
            for k in ("start", "bank", "questions", "parameters"):
                check(a[k] == b[k], "Not paired in " + k)
            result = trajectory(main[seed, arm], live[seed, arm])
            result.update(
                live_steps=b["checkpoints"]["work"]["step"],
                masked_steps=a["checkpoints"]["work"]["step"],
            )
            trials[str(seed)] = result
        records[arm] = trials
        totals[arm] = {}
        for k in next(iter(trials.values())):
            values = [r[k] for r in trials.values() if r[k] is not None]
            if k.startswith("first_"):
                totals[arm][k] = dict(
                    different=len(values), median=float(np.median(values)) if values else None
                )
            else:
                totals[arm][k] = sum(values)

    return dict(
        fits=len(live),
        updates=len(live) * cfg["updates"],
        checkpoints=len(models),
        evaluation_answers=view["flags"].size,
        frozen_answers=view["flags"][0].size,
        questions=len(q),
        articles=len(np.unique(subset["title"][q])),
        shards=parts,
        scores={
            k: dict(masked=float(i), live=float(j)) for k, i, j in zip(keys, x, y, strict=True)
        },
        trajectories=records,
        training=totals,
        comparison=changes,
        contrasts=contrasts,
    )


def verify(
    folder, reference, configs=Path("configs"), write=False, smoke=False, with_weights=False
):
    tag = "-check" if smoke else ""
    cfg = read(configs / f"qa-stream{tag}.json")
    original = read(configs / f"qa{tag}.json")
    bank = read(reference / "pilot/index.json")
    baseline = reference / "check" if smoke else reference
    result = render(folder, baseline, original, cfg, bank, with_weights)
    path = folder / "summary.json"
    if write:
        dump(path, result)
    else:
        check(equivalent(read(path), result), "Live training comparison changed")
    print(
        f"Live cancellation: {result['fits']} fits, {result['updates']} updates, "
        f"{result['questions']} questions, {result['frozen_answers']} frozen answers matched"
    )
    for budget, contrasts in result["contrasts"].items():
        for name, d in contrasts.items():
            print(
                f"{budget:6s} {name:14s} masked {d['masked']['mean']:+.3f} live {d['live']['mean']:+.3f}"
            )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("evidence/qa/stream"))
    parser.add_argument("--reference", type=Path, default=Path("evidence/qa"))
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--with-weights", action="store_true")
    args = parser.parse_args()
    verify(
        args.folder,
        args.reference,
        write=args.write,
        smoke=args.smoke,
        with_weights=args.with_weights,
    )
