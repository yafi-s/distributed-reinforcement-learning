"""Check the constrained design against direct enumeration and ordinary audit code."""

from itertools import combinations, product
from math import comb

import numpy as np
import pytest

from hedge.calibration import conditioning, error, evaluate, moments
from hedge.estimator import Rule, choose, decide
from hedge.geometry import fixed, group_weights, plans
from hedge.geometry import moments as reference
from hedge.nested import Design, Fit, W, collect, lottery, merged_audit, nested_weights


def bank(seed=42, n=36):
    rng = np.random.default_rng(seed)
    scores = rng.normal(size=(n, 8, 10))
    y = rng.integers(2, size=(n, 8))
    duration = rng.integers(1, 11, size=y.shape)
    h = choose(duration, Rule("audit"), rng).early
    return y, h, scores @ scores.transpose(0, 2, 1), duration


def problem():
    return Fit(moments(*bank())["Q"].mean(0), 1e-4, 0.01)


def test_condition_numbers_with_orthogonal_strata():
    Q = np.zeros((5, 5, 5))
    for d in range(5):
        Q[d, : d + 1, : d + 1] = np.eye(d + 1)
    prob = Fit(Q, 1e-4, 0.01)
    designs = {"nested": prob.fixed(), "allocation": prob.optimize(), "lottery": lottery()}
    r = conditioning(prob, designs)
    assert r["blocks"] == [1] * 5
    # For identity blocks B is diagonal with entries proportional to Pr(d >= t).
    assert set(r["normal"]) == {"nested", "allocation"}
    for name, value in r["normal"].items():
        assert value == pytest.approx(1 / designs[name].q[-1])


def test_all_binary_rewards_and_all_tail_sets_match():
    y = np.array(list(product(range(2), repeat=8)))
    h = np.broadcast_to(np.arange(8) < 4, y.shape)
    pool = plans(8, 4)
    ordinary = group_weights(y[:, None, :], pool[None])
    census = ordinary.mean(1)
    prob = problem()
    for design in (lottery(), merged_audit(), prob.fixed(), prob.optimize()):
        avg = np.zeros_like(census)
        for d in range(5):
            for observe in combinations(range(4, 8), d):
                late = np.broadcast_to(np.isin(np.arange(8), observe), y.shape)
                x = nested_weights(np.where(h | late, y, -1), h, late, design)
                assert not x[~(h | late)].any()
                # Compute M_t directly, with no lookup or symmetry assumptions.
                permitted = (~pool | (h | late)[0]).all(1)
                true = sum(
                    design.a[d, t] * ordinary[:, permitted & (pool[:, 4:].sum(1) == t)].mean(1)
                    for t in range(d + 1)
                )
                np.testing.assert_allclose(x, true, atol=1e-11)
                avg += design.q[d] * x / comb(4, d)
        np.testing.assert_allclose(avg, census, atol=1e-10)


def test_heldout_errors_and_cost_match_enumerated_coins():
    y, h, g, duration = bank(350)
    results = moments(y, h, g, duration)
    old, _ = reference(y, h, g, duration)
    check = fixed({k: v.sum() for k, v in old.items()})
    p = problem()
    designs = dict(lottery=lottery(), nested=p.fixed(), allocation=p.optimize())
    test = evaluate(results, 6, designs, 100)
    assert test["audit_over_uniform"]["mean"] == pytest.approx(check["audit_over_uniform"])
    assert test["work_over_uniform"]["mean"] == pytest.approx(check["audit_work_over_uniform"])
    assert test["span_over_uniform"]["mean"] == pytest.approx(check["audit_span_over_uniform"])
    assert test["methods"]["nested"]["span_over_audit"]["mean"] == pytest.approx(1)
    assert np.all(error(results, merged_audit()) <= results["audit"] + 1e-12)
    for method, design in designs.items():
        given = error(results, design)
        q = design.q
        slots = plans(8, 4)
        target = group_weights(y[:, None, :], slots[None]).mean(1)
        total = np.zeros(len(y))
        for d in range(5):
            for choice in combinations(range(4), d):
                late = (~h) & np.isin((~h).cumsum(1) - 1, choice)
                weights = nested_weights(y, h, late, design)
                diff = weights - target
                total += q[d] / comb(4, d) * np.einsum("bi,bij,bj->b", diff, g, diff)
        np.testing.assert_allclose(total, given, atol=1e-10, err_msg=method)


def test_allocation_and_dual_gap():
    p = problem()
    allocation = p.optimize()
    proof = p.certificate(allocation)
    assert allocation.q[4] >= 0.0025
    assert -1e-11 <= proof["gap"] < 1e-6
    assert proof["regularized"] <= p.certificate(p.fixed())["regularized"] + 1e-8
    x = np.mean(p.vertices, axis=0)
    f, grad, _ = p.solve(x)
    for vertex in p.vertices:
        shift = vertex - x
        plus = p.solve(x + 1e-5 * shift)[0]
        minus = p.solve(x - 1e-5 * shift)[0]
        assert (plus - minus) / 2e-5 == pytest.approx(grad @ shift, abs=1e-7)
        assert p.solve(vertex)[0] >= f + grad @ shift - 1e-9
    with pytest.raises(ValueError, match="Biased"):
        Design(allocation.q, allocation.a * 0.98)
    with pytest.raises(ValueError, match="extra"):
        Design(W, np.eye(5))


def test_equal_observations_and_censoring():
    y, _, _, lengths = bank(77, 200)
    p = problem()
    for method, design in [
        ("nested", p.fixed()),
        ("allocation", p.optimize()),
        ("lottery", lottery()),
    ]:

        def rng():
            return np.random.default_rng(77)

        d = collect(lengths, y, method, design, rng())
        hidden = collect(lengths, np.where(d.observed, y, -1), method, design, rng())
        np.testing.assert_array_equal(hidden.weights, d.weights)
        np.testing.assert_allclose(d.weights.sum(1), 0, atol=1e-11)
        if method == "nested":
            rule = Rule("audit")
            orig = decide(y, lengths, choose(lengths, rule, rng()), rule)
            for field in ("observed", "work", "barrier"):
                np.testing.assert_array_equal(getattr(d, field), getattr(orig, field))
        if method == "lottery":
            assert np.isin(d.observed.sum(1), [4, 8]).all()
