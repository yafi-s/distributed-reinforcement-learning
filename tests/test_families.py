"""Recompute the crossed bootstrap by expanding a tiny observed population."""

import numpy as np
import pytest

from hedge.families import aggregate, execute, family_ids, sensitivity
from hedge.report import PRIMARY


def test_family_and_action_semantics():
    p = np.array([[2, 4, 5, 7, 9, 20], [2, 4, 5, 7, 9, 22], [1, 4, 5, 7, 9, 27]])
    f = family_ids("arithmetic", p)
    assert f[0] == f[1] and f[2] != f[1]
    # 4×5 = 20, 2+4 = 6, 5×4+7 = 27. The stop occupies one step.
    a = np.array([[2, 18, 0, -1, -1, -1], [1, 7, 0, -1, -1, -1], [3, 17, 9, 0, -1, -1]], np.int8)
    y, n = execute("arithmetic", p, a)
    np.testing.assert_array_equal(y, [1, 0, 1])
    np.testing.assert_array_equal(n, [3, 3, 4])
    bad = a.copy()
    bad[0, 1] = 17
    with pytest.raises(ValueError, match="program"):
        execute("arithmetic", p, bad)
    board = np.zeros((3, 16), dtype=np.int64)
    board[0, [3, 4]] = [2, 3]
    board[1, [1, 3]] = [2, 3]
    board[2, [2, 3, 4]] = [3, 1, 2]
    f = family_ids("grid", board)
    assert f[0] == f[1] and f[2] != f[1]
    # Moving east from the far edge cannot wrap onto the goal below.
    a = np.full((3, 10), -1, dtype=np.int8)
    a[0, 0] = 1
    a[1, :2] = 1
    a[2] = [1, 3] * 5
    y, n = execute("grid", board, a)
    np.testing.assert_array_equal(y, [0, 1, 0])
    np.testing.assert_array_equal(n, [1, 2, 10])
    a[1, 2] = 2
    with pytest.raises(ValueError, match="Wrong end"):
        execute("grid", board, a)


def test_explicit_crossed_bootstrap_on_unequal_family_sizes():
    labels = np.array([10, 10, 20, 30, 20, 10])
    arms = ["uniform", "race", "audit"]
    cfg = dict(arms=arms, seed=811, resamples=141, samples=4)
    successes = np.random.default_rng(20).integers(0, 5, size=(3, 4, 6))
    totals, counts = aggregate(successes, labels)
    np.testing.assert_array_equal(counts, [3, 2, 1])
    np.testing.assert_array_equal(totals.sum(axis=2), successes.sum(axis=2))
    result = sensitivity(successes, labels, cfg)
    rng = np.random.default_rng(811)
    seed = rng.multinomial(4, [0.25] * 4, size=141)
    family = rng.multinomial(3, [1 / 3] * 3, size=141)
    for row, (a, b) in zip(result["contrasts_pp"], PRIMARY, strict=True):
        diffs = successes[arms.index(a)] - successes[arms.index(b)]
        values = []
        for m, n in zip(seed, family, strict=True):
            picked = np.repeat(diffs, m, axis=0)
            repeat = [n[i // 10 - 1] for i in labels]
            values.append(100 * np.repeat(picked, repeat, axis=1).mean() / 4)
        np.testing.assert_allclose(row["crossed"], np.percentile(values, [2.5, 97.5]))
        assert row["seed"]["mean"] == pytest.approx(diffs.mean() * 25)


def test_earliest_legal_stop_and_recovery():
    from hedge.families import stopping_events

    p = np.tile([1, 2, 4, 5, 9, 3], (5, 1))
    # First action already hits the target on the last row, before a stop is legal.
    p[4, -1] = 1
    a = np.array(
        [
            [1, 7, 0, -1, -1, -1],
            [1, 7, 8, 0, -1, -1],
            [1, 7, 8, 9, 15, 0],
            [2, 8, 0, -1, -1, -1],
            [1, 7, 0, -1, -1, -1],
        ],
        np.int8,
    )
    np.testing.assert_array_equal(
        stopping_events(p, a),
        [[1, 1, 0], [0, 1, 1], [1, 1, 0], [0, 0, 0], [0, 0, 0]],
    )
