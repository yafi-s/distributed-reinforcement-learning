"""Inference tests use no pretrained model or upstream data."""

import numpy as np
import pytest

from hedge.qa import archive, stats


def test_crossed_bootstrap_matches_explicit_unequal_cluster_resampling():
    article = np.array([11, 12, 12, 12, 12, 13])
    x = np.arange(24, dtype=float).reshape(4, 6) ** 2
    got = stats.crossed(x, article, 29, 1024)
    rng = np.random.default_rng(29)
    left = rng.multinomial(4, np.repeat(0.25, 4), 1024)
    right = rng.multinomial(3, np.repeat(1 / 3.0, 3), 1024)
    manual = []
    for a, b in zip(left, right, strict=True):
        ids = np.repeat(np.arange(4), a)
        questions = np.repeat(np.arange(6), b[article - 11])
        manual.append(x[np.ix_(ids, questions)].mean())
    assert (got["low"], got["high"]) == pytest.approx(np.quantile(manual, [0.025, 0.975]))


def test_contrasts_respect_roster_and_question_pairing():
    rng = np.random.default_rng(751)
    cfg = dict(seeds=[1, 2, 3], bootstrap_seed=7, bootstrap_reps=500)
    names = [
        archive.key(seed, arm, budget)
        for arm in ("uniform", "race", "audit")
        for budget in stats.BUDGETS
        for seed in cfg["seeds"]
    ]
    rng.shuffle(names)
    flags = np.zeros((len(names), 5, 5), dtype=np.uint8)
    flags[:, :, 0] = 1  # All greedy tickets succeed. They must never enter the primary endpoint.
    for i, key in enumerate(names):
        seed, arm, budget = key.split("-")
        count = {"uniform": int(seed), "race": 0, "audit": 1}[arm]
        flags[i, :, 1 : 1 + count] = 1
        if budget == "work":
            flags[i, :, 1:] = 1 - flags[i, :, 1:]
    index = dict(order=names)
    panel = dict(main=np.array([4, 2, 0]), title=np.arange(5))
    rows = stats.primary(cfg, index, panel, dict(flags=flags))
    assert [r["paired"]["mean"] for r in rows] == [-50.0, 25.0, -25.0, 50.0, -25.0, 25.0]
    assert rows[0]["differences"] == [-25.0, -50.0, -75.0]
    assert rows[1]["crossed"] == {"low": 25.0, "high": 25.0}
    assert rows[0]["paired"]["high"] > stats.interval(rows[0]["differences"])["high"]


def test_outcome_scope_and_denominators():
    flags = np.array([[35, 35, 3, 2, 0], [0, 2, 3, 0, 0]], dtype=np.uint8)
    f1 = np.ones_like(flags, dtype=np.float32)
    lengths = np.full_like(flags, 2)
    lengths[:, 0] = 8
    s = stats.metrics(flags, lengths, f1, np.tile(np.arange(5), (2, 1)))
    assert s["hits"] == 3 and s["samples"] == 8
    assert s["em"] == 37.5 and s["text_em"] == 62.5
    assert s["greedy"] == 50.0 and s["length"] == 2 and s["greedy_length"] == 8
    assert s["first"] == 12.5
    assert stats.interval([0, 0, 0])["high"] == 0.0
    with pytest.raises(ValueError):
        stats.interval([2.0])
    with pytest.raises(ValueError):
        stats.crossed(np.ones((20, 4)), np.array([0] * 4), 1, 100)


def test_exact_sequence_equivalence_preserves_ticket_identity():
    from hedge.qa.design import same_answer

    tokens = np.array([[[2, 1, -1], [3, 1, -1], [2, 1, -1], [2, 2, 1], [3, 1, -1]]])
    choices = same_answer(tokens)
    assert choices.tolist() == [[0, 1, 0, 3, 1]]
    lengths = (tokens >= 0).sum(-1)
    flags = np.array([[35, 0, 35, 0, 0]], np.uint8)
    s = stats.metrics(flags, lengths, flags.astype(float) / 35, choices)
    assert s["repeat"] == pytest.approx(100 / 6)
    assert s["agree_greedy"] == 25
    assert s["mixed"] == 100
    assert s["em"] - s["greedy"] == s["greedy_miss_sample_hit"] - s["greedy_hit_sample_miss"]


def test_difference_of_gaps_is_paired_by_seed():
    scores = {}
    cfg = dict(seeds=[701, 702, 703])
    for i, seed in enumerate(cfg["seeds"]):
        for budget, sign in (("steps", 1), ("work", -1)):
            base = 30 + 5 * i
            for arm in ("uniform", "race"):
                delta = (2 + i) * sign * (arm == "race")
                scores[f"{seed}-{arm}-{budget}"] = {
                    s: dict(em=base + j * delta, first=base - 2 * j * delta)
                    for j, s in enumerate(["short", "long", "adversarial", "regular"])
                }
    curves = stats.differences_between_sets(cfg, scores)
    assert curves["steps"]["long-short/em"] == stats.interval([2, 3, 4])
    assert curves["steps"]["adversarial-regular/first"] == stats.interval([4, 6, 8])
    assert curves["work"]["adversarial-regular/em"] == stats.interval([2, 3, 4])


def test_standard_library_count_reader_checks_all_six_intervals():
    from examples.qa_pairs import SAMPLES, SEEDS, estimates, read_counts

    rng = np.random.default_rng(191)
    rows = [
        dict(
            arm=arm,
            endpoint=budget,
            seed=str(seed),
            hits=str(rng.integers(SAMPLES)),
            samples=str(SAMPLES),
        )
        for arm in ("uniform", "race", "audit", "census")
        for budget in ("steps", "work")
        for seed in SEEDS
    ]
    rng.shuffle(rows)
    counts = read_counts(rows)
    pairs = list(estimates(counts))
    assert [(b, a, r) for b, a, r, *_ in pairs] == [
        (b, a, r) for b in stats.BUDGETS for a, r in stats.PAIRS
    ]
    for b, a, r, mean, lo, hi in pairs:
        expected = stats.interval(
            [(counts[b, a, s] - counts[b, r, s]) * 100 / SAMPLES for s in SEEDS], comparisons=6
        )
        assert (mean, lo, hi) == pytest.approx([expected[k] for k in ("mean", "low", "high")])
    important = next(r for r in rows if r["arm"] == "race")
    with pytest.raises(ValueError, match="Duplicate"):
        read_counts([*rows, important])
    with pytest.raises(ValueError, match="Expected"):
        read_counts([r for r in rows if r != important])
    important["samples"] = str(9889 * 5)
    with pytest.raises(ValueError, match="invalid"):
        read_counts(rows)


def test_published_integer_counts_reconstruct_each_paired_difference_and_interval():
    import csv
    import json
    from pathlib import Path

    from examples.qa_pairs import SAMPLES, SEEDS, estimates, read_counts

    root = Path("evidence/qa")
    with (root / "scores.csv").open(newline="") as f:
        counts = read_counts(csv.DictReader(f))
    primary = json.loads((root / "summary.json").read_text())["primary"]
    for (budget, arm, ref, mean, low, high), entry in zip(estimates(counts), primary, strict=True):
        assert (budget, arm, ref) == (entry["budget"], entry["arm"], entry["reference"])
        paired = entry["paired"]
        expected = [
            100 * (counts[budget, arm, s] - counts[budget, ref, s]) / SAMPLES for s in SEEDS
        ]
        assert entry["differences"] == pytest.approx(expected, abs=1e-10)
        assert (mean, low, high) == pytest.approx(
            (paired["mean"], paired["low"], paired["high"]), abs=1e-10
        )


def test_published_counts_match_sampled_flags_on_the_enrolled_panel():
    """Check the numerator, denominator and greedy control without the study reader."""
    import csv
    import json
    from pathlib import Path

    root = Path("evidence/qa")
    evaluation = root / "eval"
    index = json.loads((evaluation / "index.json").read_text())
    with np.load(evaluation / "panel.npz", allow_pickle=False) as panel:
        # Independently identify the SQuAD panel by excluding adversarial items.
        eligible = np.ones(10_280, dtype=bool)
        eligible[panel["adversarial"]] = False
        assert eligible.sum() == 9_889
        np.testing.assert_array_equal(np.flatnonzero(eligible), np.sort(panel["main"]))
    totals = np.zeros((184, 5), dtype=np.int64)
    for number in range(143):
        with np.load(evaluation / f"{number:04d}.npz", allow_pickle=False) as data:
            flags = data["flags"]
        ids = eligible[number * 72 : (number + 1) * 72]
        assert flags.shape == (184, len(ids), 5)
        # The low bit records strict exact match. Column zero is greedy.
        totals += (flags[:, ids] & 1).sum(axis=1, dtype=np.int64)
    by_name = dict(zip(index["order"], totals, strict=True))
    with (root / "scores.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["arm"] == "base":
                t = float(row["temperature"])
                name = "base" if t == 1 else f"base-t{t}"
            else:
                name = "-".join(row[k] for k in ("seed", "arm", "endpoint"))
            greedy, *samples = by_name.pop(name)
            assert int(row["hits"]) == sum(samples)
            assert int(row["samples"]) == 4 * 9_889
            assert float(row["em"]) == pytest.approx(100 * sum(samples) / (4 * 9_889), abs=1e-8)
            assert float(row["greedy"]) == pytest.approx(100 * greedy / 9_889, abs=1e-8)
    assert not by_name
