"""Independent, brute-force finite-population oracles for the estimator."""

import itertools
import math

import numpy as np
import pytest

from hedge.estimator import Rule, Selection, choose, coefficients, decide, required


def reference(y, ids):
    out = np.zeros(len(y))
    v = y[list(ids)].astype(float)
    if v.std() > 0:
        out[list(ids)] = (v - v.mean()) / v.std() / len(v)
    return out


def selections(n, k):
    return np.array([np.isin(np.arange(n), x) for x in itertools.combinations(range(n), k)])


@pytest.mark.parametrize(("n", "k"), [(4, 2), (5, 3), (6, 4), (8, 4), (7, 7)])
def test_exhaustive_conditional_expectation_and_variance(n, k):
    # WLOG first k tickets finish first. Exhaust every outcome and planned set.
    # The estimator must be correct even for deterministic reward-dependent delays.
    planned = selections(n, k)
    early = np.broadcast_to(np.arange(n) < k, planned.shape)
    p, beta = 0.37, 0.6
    audit = np.ones(len(planned), bool)
    one = Selection(early, planned, audit)
    zero = Selection(early, planned, ~audit)
    for row in itertools.product([0, 1], repeat=n):
        y = np.array(row)
        r = np.broadcast_to(y, planned.shape)
        refs = np.array([reference(y, np.where(u)[0]) for u in planned])
        mu = refs.mean(0)
        np.testing.assert_allclose(coefficients(r, one, Rule("uniform", k, n)), refs, atol=1e-14)
        np.testing.assert_allclose(coefficients(r, one, Rule("census", k, n))[0], mu, atol=1e-14)
        fast = reference(y, range(k))
        np.testing.assert_allclose(coefficients(r, one, Rule("race", k, n))[0], fast, atol=1e-14)
        variance = {}
        for name in ["audit", "paired"]:
            rule = Rule(name, k, n, p, beta)
            estim = []
            for plan in [zero, one]:
                mask = required(plan, rule)
                obs = np.where(mask, r, -1)
                w = coefficients(obs, plan, rule)
                assert (w[~mask] == 0).all()
                np.testing.assert_array_equal(w, coefficients(r, plan, rule))
                np.testing.assert_allclose(w.sum(1), 0, atol=1e-14)
                estim.append(w)
            np.testing.assert_allclose(((1 - p) * estim[0] + p * estim[1]).mean(0), mu, atol=1e-14)
            # Test a whole matrix of directions, not just individual variances.
            variance[name] = sum(
                q * (a - mu).T @ (a - mu) for a, q in zip(estim, [1 - p, p], strict=True)
            )
        assert np.linalg.eigvalsh(variance["paired"] - variance["audit"]).min() >= -1e-12


@pytest.mark.parametrize("p", [0.1, 0.5, 1.0])
def test_expected_barrier_and_prefix_cost(p):
    t = np.array([7, 1, 2, 2, 2, 6, 10, 4])
    k, n = 4, 8
    u = selections(n, k)
    length = np.broadcast_to(t, u.shape)
    early = np.broadcast_to(t.argsort(kind="stable").argsort() < k, u.shape)
    tau = sorted(t)[k - 1]
    expected = []
    for continued in [False, True]:
        a = np.full(len(u), continued)
        s = Selection(early, u, a)
        d = decide(np.zeros_like(length), length, s, Rule("audit", k, n, p))
        manual = np.array(
            [
                sum(
                    sum(
                        step <= life and (step <= tau or (continued and planned))
                        for life, planned in zip(t, subset, strict=True)
                    )
                    for step in range(1, max(t) + 1)
                )
                for subset in u
            ]
        )
        np.testing.assert_array_equal(d.work, manual)
        expected.append(d.barrier.mean())
    assert np.isclose(np.dot(expected, [1 - p, p]), (1 - p) * tau + p * (length * u).max(1).mean())


def test_ties_are_exchangeable():
    rng = np.random.default_rng(135)
    s = choose(np.ones((50000, 8), int), Rule("race"), rng)
    np.testing.assert_allclose(s.early.mean(0), 0.5, atol=0.01)
    np.testing.assert_allclose((s.early & s.planned).mean(0), 0.25, atol=0.01)


@pytest.mark.parametrize(("k", "n", "p"), [(1, 4, 0.3), (4, 3, 0.6), (3, 3, 0), (4, 4, math.nan)])
def test_bad_rule(k, n, p):
    with pytest.raises(ValueError):
        Rule("audit", k, n, p)


def test_late_samples_cannot_leak():
    r = np.array([[0, 1, -1, -1]])
    s = Selection(np.array([[1, 1, 0, 0]], bool), np.array([[0, 0, 1, 1]], bool), np.array([False]))
    w = coefficients(r, s, Rule("audit", 2, 4))
    np.testing.assert_allclose(w, [[-0.25, 0.25, 0, 0]])
    with pytest.raises(ValueError):
        coefficients(r, s, Rule("uniform", 2, 4))


@pytest.mark.parametrize(
    "durations",
    [
        np.arange(35, 27, -1, dtype=np.uint8),
        (2**63 - 2) + np.arange(8, dtype=np.uint64)[::-1],
        1.0 + np.arange(8)[::-1] * 1e-12,
    ],
)
def test_order_dominates_tie_key_for_all_numeric_durations(durations):
    rule = Rule("race", 4, 8)
    pick = choose(durations[None], rule, np.random.default_rng(810))
    assert np.flatnonzero(pick.early).tolist() == [4, 5, 6, 7]


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, 0, -1])
def test_invalid_times_rejected(bad):
    t = np.full((1, 8), 4.0)
    t[0, 2] = bad
    with pytest.raises(ValueError):
        choose(t, Rule("race"), np.random.default_rng(3))


def test_lexicographic_order_matches_locked_integer_protocol():
    # Every protocol used integer token counts with length * n + tie < 2**63.
    # Reproduce the original tie keys, plans and coins without calling choose.
    for n, k, cap in ((8, 4, 6), (8, 4, 10), (8, 4, 256), (16, 8, 16384)):
        x = np.random.default_rng(108).integers(1, cap + 1, size=(500, n))
        x[::11, :] = 1
        x[::17, :] = cap
        rng = np.random.default_rng(861)
        slots = np.broadcast_to(np.arange(n), x.shape)
        key = x * n + rng.permuted(slots, axis=1)
        target = key.argsort(axis=1).argsort(axis=1) < k
        observed = choose(x, Rule("race", k, n), np.random.default_rng(861))
        np.testing.assert_array_equal(observed.early, target)
        np.testing.assert_array_equal(observed.planned, rng.permuted(slots, axis=1) < k)
        np.testing.assert_array_equal(observed.audit, rng.random(len(x)) < 0.5)


def test_work_does_not_wrap_or_overflow_low_precision():
    rule = Rule("census")
    y = np.zeros((1, 8))
    rng = np.random.default_rng(17)
    for dtype, value in ((np.uint64, 2**64 - 2), (np.int64, 2**62), (np.float16, 20_000)):
        x = np.full(y.shape, value, dtype=dtype)
        selection = choose(x, rule, rng)
        result = decide(y, x, selection, rule)
        assert result.work[0] == 8 * value
        assert result.barrier[0] == value
    with pytest.raises(ValueError, match="finite real"):
        decide(y, np.full_like(y, np.inf), selection, rule)


@pytest.mark.parametrize("dtype", [bool, str, complex, object])
def test_reject_non_duration_arrays(dtype):
    with pytest.raises(ValueError, match="finite real"):
        choose(np.ones((3, 8), dtype=dtype), Rule("audit"), np.random.default_rng(18))
