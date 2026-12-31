"""Check the exploratory length-limit follow-up independently of any model."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.qa_tail import analyze, disagreement, extend, outcomes, validate_draws


def test_extra_uniforms_preserve_all_tickets_and_follow_question_identity():
    rows = [SimpleNamespace(uid=f"{i:016x}") for i in (3, 9, 17)]
    tape = np.random.default_rng(123).random((3, 5, 20))
    long = extend(tape, rows)
    assert long.shape == (3, 5, 40)
    np.testing.assert_array_equal(tape, long[:, :, :20])
    np.testing.assert_array_equal(long[::-1], extend(tape[::-1], rows[::-1]))
    np.testing.assert_array_equal(
        long[1, :, 20:], np.random.default_rng([92801, 9]).random((5, 20))
    )
    assert not np.array_equal(long[:, 0, 20:], long[:, 1, 20:])


def test_decomposition_counts_only_discordant_judgments():
    # 3 is a strict hit, 4 means it reached the limit, 0 is a completed miss.
    left = np.array([[[3, 3, 4, 0]], [[3, 4, 3, 4]]], np.uint8)
    right = np.array([[[4, 0, 3, 3]], [[3, 0, 4, 4]]], np.uint8)
    row = disagreement(left, right)
    assert row["capped_wins"] == 2 and row["capped_losses"] == 1
    assert row["capped"] == 12.5 and row["other"] == 0
    assert row["mean"] == row["median"] == 12.5
    assert (row["leave_one_min"], row["leave_one_max"]) == (0, 25)
    reverse = disagreement(right, left)
    assert reverse["capped"] == -row["capped"]
    assert reverse["other"] == -row["other"]
    left[0, 0, 0] = 7
    with pytest.raises(ValueError, match="Capped"):
        disagreement(left, right)


def test_extended_grades_only_change_after_unfinished_prefixes():
    digest = np.array(["a" * 64])
    before = dict(
        actions=digest,
        flags=np.array([[[3, 4, 4, 0]]], np.uint8),
        lengths=np.array([[[3, 20, 20, 20]]], np.uint8),
    )
    after = dict(
        actions=np.array(["b" * 64]),
        prefix=digest,
        flags=np.array([[[3, 3, 4, 0]]], np.uint8),
        lengths=np.array([[[3, 24, 40, 20]]], np.uint8),
    )
    validate_draws(before, after)
    assert outcomes(before["flags"], after["flags"]) == {
        "samples": 4,
        "hits20": 1,
        "hits40": 2,
        "capped20": 2,
        "capped40": 1,
        "recovered": 1,
        "em20": 25.0,
        "em40": 50.0,
    }
    with pytest.raises(ValueError, match="prefix digest"):
        validate_draws(before, dict(after, prefix=after["actions"]))
    for field, i, bad, msg in (
        ("flags", 0, 0, "completed answer"),
        ("flags", 3, 3, "completed answer"),
        ("lengths", 3, 21, "completed length"),
        ("lengths", 1, 20, "Missing continuation"),
        ("lengths", 2, 39, "new limit"),
        ("flags", 2, 7, "strict match"),
    ):
        changed = after[field].copy()
        changed[0, 0, i] = bad
        with pytest.raises(ValueError, match=msg):
            validate_draws(before, {**after, field: changed})


def test_release_covers_every_planned_batch_and_both_budgets():
    from scripts.qa_tail import BASE

    result = analyze(BASE / "tail")
    extra = result["continuation"]
    assert extra["answers"] == 121_000 and len(extra["sampled"]) == 7
    assert sum(extra["main_counts"]) == extra["main"]
    for key, r in extra["sampled"].items():
        assert r["samples"] == (1 if key == "base" else 20) * 4 * extra["main"]
        assert 0 <= r["recovered"] <= r["capped20"] - r["capped40"]
    for r in result["disagreements"]:
        assert r["pairs"] == 20 * 9889 * 4
        assert r["mean"] == pytest.approx(r["other"] + r["capped"], abs=1e-10)
        assert r["leave_one_min"] <= r["mean"] <= r["leave_one_max"]
