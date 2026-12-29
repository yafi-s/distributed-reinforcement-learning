"""Paired inference over training seeds and a crossed article sensitivity analysis."""

from __future__ import annotations

import numpy as np
from scipy.stats import t

from ..wire import check
from . import archive, design

PAIRS = (("race", "uniform"), ("audit", "race"), ("audit", "uniform"))
BUDGETS = ("steps", "work")


def interval(differences, comparisons=1):
    """Student interval for an equally weighted vector of paired seed differences."""
    d = np.asarray(differences, dtype=float)
    check(
        d.ndim == 1 and len(d) > 1 and np.isfinite(d).all() and comparisons >= 1,
        "Invalid paired sample",
    )
    mean = float(d.mean())
    half = float(t.ppf(1 - 0.025 / comparisons, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
    return dict(
        mean=mean,
        low=mean - half,
        high=mean + half,
        positive=int((d > 0).sum()),
        negative=int((d < 0).sum()),
        n=len(d),
    )


def crossed(delta, article, seed, repetitions):
    """Resample entire paired trajectories and entire articles independently.

    Sum question scores within article before resampling. Dividing by the
    resampled row count preserves a question-weighted target for unequal
    article sizes. The matrix product avoids materializing a 3D bootstrap.
    """
    delta = np.asarray(delta, dtype=float)
    check(
        delta.ndim == 2 and delta.shape[1] == len(article) and np.isfinite(delta).all(), "Bad panel"
    )
    n, selections = delta.shape
    _, group, counts = np.unique(article, return_inverse=True, return_counts=True)
    m = len(counts)
    check(n > 1 and m > 1 and selections > 0 and repetitions > 1, "Too few observations")
    totals = np.stack([np.bincount(group, weights=row, minlength=m) for row in delta])
    rng = np.random.default_rng(seed)
    a = rng.multinomial(n, np.full(n, 1 / n), size=repetitions)
    b = rng.multinomial(m, np.full(m, 1 / m), size=repetitions)
    sampled = ((a @ totals) * b).sum(1) / (n * (b @ counts))
    lo, hi = np.quantile(sampled, [0.025, 0.975])
    return dict(low=float(lo), high=float(hi))


def metrics(flags, lengths, f1, representative):
    """The first ticket is greedy. Four unscreened draws follow, all weighted equally."""
    sample = flags[:, 1:]
    labels = representative[:, 1:]
    i, j = np.triu_indices(labels.shape[1], k=1)
    correct = (sample & design.HIT) > 0
    greedy = (flags[:, 0:1] & design.HIT) > 0

    def pct(code):
        return float(100 * ((sample & code) > 0).mean())

    return dict(
        hits=int(correct.sum()),
        samples=correct.size,
        em=pct(design.HIT),
        repeat=float(100 * (labels[:, i] == labels[:, j]).mean()),
        agree_greedy=float(100 * (labels == 0).mean()),
        mixed=float(100 * (correct.any(1) & ~correct.all(1)).mean()),
        greedy_miss_sample_hit=float(100 * (~greedy & correct).mean()),
        greedy_hit_sample_miss=float(100 * (greedy & ~correct).mean()),
        text_em=pct(design.TEXT),
        first=pct(design.FIRST),
        f1=float(100 * f1[:, 1:].mean(dtype=float)),
        length=float(lengths[:, 1:].mean()),
        capped=pct(design.CAPPED),
        special=pct(design.SPECIAL),
        empty=pct(design.EMPTY),
        greedy=float(100 * ((flags[:, 0] & design.HIT) > 0).mean()),
        greedy_f1=float(100 * f1[:, 0].mean(dtype=float)),
        greedy_length=float(lengths[:, 0].mean()),
    )


def cohorts(panel):
    main = panel["main"]
    short = panel["short"][main]
    return dict(
        main=main,
        short=main[short],
        long=main[~short],
        regular=panel["regular"],
        adversarial=panel["adversarial"],
    )


def score_all(index, panel, arrays):
    scores = {}
    groups = cohorts(panel)
    for i, name in enumerate(index["order"]):
        scores[name] = {
            label: metrics(
                *(arrays[k][i, selection] for k in ("flags", "lengths", "f1", "representative"))
            )
            for label, selection in groups.items()
            if len(selection)
        }
    return scores


def endpoint_names(cfg):
    for arm, budget in archive.endpoints(cfg["arms"]):
        yield arm, budget, [archive.key(seed, arm, budget) for seed in cfg["seeds"]]


def means(cfg, scores):
    grouped = {}
    for arm, budget, keys in endpoint_names(cfg):
        grouped[arm + "-" + budget] = {}
        for cohort, values in scores["base"].items():
            grouped[arm + "-" + budget][cohort] = {
                metric: float(np.mean([scores[name][cohort][metric] for name in keys]))
                for metric in values
            }
    return grouped


def primary(cfg, index, panel, arrays):
    """Six comparisons share the same Bonferroni family."""
    ids = panel["main"]
    article = panel["title"][ids]
    observed = ((arrays["flags"][:, :, 1:] & design.HIT) > 0).mean(axis=2) * 100.0

    def hits(arm, budget):
        rows = [index["order"].index(archive.key(s, arm, budget)) for s in cfg["seeds"]]
        return observed[np.ix_(rows, ids)]

    results = []
    for budget in BUDGETS:
        for arm, ref in PAIRS:
            delta = hits(arm, budget) - hits(ref, budget)
            differences = delta.mean(1)
            paired = interval(differences, comparisons=len(PAIRS) * len(BUDGETS))
            bootstrap = crossed(delta, article, cfg["bootstrap_seed"], cfg["bootstrap_reps"])
            results.append(
                dict(
                    budget=budget,
                    arm=arm,
                    reference=ref,
                    paired=paired,
                    crossed=bootstrap,
                    differences=differences.tolist(),
                )
            )
    return results


def secondary(cfg, scores):
    """Pointwise comparisons. Only the 'primary' list receives familywise adjustment."""

    def values(arm, budget, panel, metric):
        if arm in archive.frozen(cfg):
            return scores[arm][panel][metric]
        return np.array([scores[archive.key(s, arm, budget)][panel][metric] for s in cfg["seeds"]])

    pointwise = {}
    for arm, budget, _ in endpoint_names(cfg):
        refs = ["base"]
        if arm != "uniform":
            refs.append("uniform")
        if arm == "audit":
            refs.append("race")
        for ref in refs:
            tag = f"{budget}/{arm}-{ref}"
            subset = {}
            for panel in scores["base"]:
                subset[panel] = {}
                for metric in ("em", "text_em", "first", "greedy", "f1", "length", "capped"):
                    d = values(arm, budget, panel, metric) - values(ref, budget, panel, metric)
                    subset[panel][metric] = interval(d)
            pointwise[tag] = subset
    return pointwise


def differences_between_sets(cfg, scores):
    """Assess heterogeneity directly, keeping the paired training seed as the unit."""
    out = {}
    for budget in BUDGETS:
        rows = {}
        for left, right, metric in (
            ("long", "short", "em"),
            ("adversarial", "regular", "em"),
            ("adversarial", "regular", "first"),
        ):
            contrast = []
            for seed in cfg["seeds"]:
                r = scores[archive.key(seed, "race", budget)]
                u = scores[archive.key(seed, "uniform", budget)]
                contrast.append(
                    (r[left][metric] - u[left][metric]) - (r[right][metric] - u[right][metric])
                )
            rows[f"{left}-{right}/{metric}"] = interval(contrast)
        out[budget] = rows
    return out
