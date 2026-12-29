"""Independent calculations of predictors, reveal coverage and risk."""

import itertools

import numpy as np
import pytest

from hedge.estimator import Selection
from hedge.forecast import Forecast, evaluate, fit, risks
from hedge.nested import AUDIT_COUNTS, LOTTERY_COUNTS, collect, lottery


def direct(r):
    out = np.zeros((len(r), 70, 8))
    for j, group in enumerate(itertools.combinations(range(8), 4)):
        x = r[:, group].astype(float)
        y = x - x.mean(1, keepdims=True)
        sd = x.std(1, keepdims=True)
        out[:, j, group] = y / (4 * np.where(sd == 0, 1, sd))
    return out


def fixture():
    gen = np.random.default_rng(823)
    y = np.array(list(itertools.product((0, 1), repeat=8)))
    heads = gen.random(y.shape).argsort(1) < 4
    scores = gen.normal(size=(len(y), 8, 9))
    return y, heads, scores, scores @ scores.transpose(0, 2, 1)


def test_equal_conditional_means_and_hidden_reward_masking():
    y, h, s, gram = fixture()
    rule, _ = fit(y, h, gram, 1e-4)
    yes, no = (Selection(h, h, np.full(len(y), a)) for a in (True, False))
    full = rule.weights(y, yes)
    masked = rule.weights(np.where(h, y, np.nan), no)
    np.testing.assert_array_equal(masked, rule.weights(y, no))
    assert not masked[~h].any()
    assert np.max(np.abs(masked.sum(1))) > 1e-4  # Nonzero on some homogeneous heads.
    base = direct(y)
    target = base.mean(1)
    np.testing.assert_allclose((full + 3 * masked) / 4, target, atol=1e-12)
    with pytest.raises(ValueError):
        rule.weights(np.where(h, y, -1), yes)
    with pytest.raises(ValueError):
        rule.weights(np.where(h, -1, y), no)
    actual = risks(y, h, gram, rule)
    projections = np.einsum("bgi,bij->bgj", base - target[:, None], s)
    np.testing.assert_allclose(actual["uniform"], np.square(projections).sum(2).mean(1), atol=1e-14)
    pred_err = np.square(np.einsum("bi,bij->bj", target - masked, s)).sum(1)
    np.testing.assert_allclose(actual["forecast"], 3 * pred_err, atol=1e-14)
    result = evaluate(actual, 16, dict(bootstrap_seed=42, bootstrap=1000))
    ratio = 3 * pred_err.sum() / actual["uniform"].sum()
    assert result["forecast_over_uniform"]["mean"] == pytest.approx(ratio)
    assert sum(row["mean"] for row in result["forecast"].values()) == pytest.approx(ratio)


def test_ridge_matches_explicit_vector_regression():
    y, h, s, gram = fixture()
    rule, meta = fit(y, h, gram, 1e-4)
    z = (direct(y) @ s).mean(1).reshape(-1)
    # Make a single dense design using all the original score coordinates.
    A = np.zeros((len(y), s.shape[-1], 10))
    for a, (r, mask, score) in enumerate(zip(y, h, s, strict=True)):
        m = r[mask].sum()
        for outcome in (0, 1):
            A[a, :, 2 * m + outcome] = score[mask & (r == outcome)].sum(0)
    A = A.reshape(len(z), 10)
    penalty = 1e-4 * np.square(A).sum() / 8
    assert meta["penalty"] == pytest.approx(penalty)
    reg = np.vstack([A, np.sqrt(penalty) * np.eye(10)])
    expected = np.linalg.lstsq(reg, np.r_[z, np.zeros(10)], rcond=None)[0]
    np.testing.assert_allclose(rule.table.ravel(), expected, atol=1e-13)
    zeros, _ = fit(y, h, gram * 0, 1e-4)
    assert not zeros.table.any()
    with pytest.raises(ValueError):
        Forecast(np.ones((5, 2)))


def test_same_coin_and_charges_as_lottery():
    y, h, _, gram = fixture()
    rule, _ = fit(y, h, gram, 1e-4)
    lengths = np.random.default_rng(44).integers(1, 10, size=y.shape)
    baseline = collect(lengths, y, "lottery", lottery(), np.random.default_rng(89))
    prediction = rule.collect(lengths, y, np.random.default_rng(89))
    np.testing.assert_array_equal(baseline.work, prediction.work)
    np.testing.assert_array_equal(baseline.barrier, prediction.barrier)
    np.testing.assert_array_equal(baseline.observed, prediction.observed)
    other = np.where(prediction.observed, y, 20)
    a = rule.collect(lengths, other, np.random.default_rng(89))
    np.testing.assert_array_equal(a.weights, prediction.weights)
    assert not np.array_equal(prediction.weights, baseline.weights)


def subsets(count_law):
    masks = np.array(list(itertools.product((False, True), repeat=4)))
    counts = masks.sum(1)
    return masks, count_law[counts] / np.bincount(counts)[counts]


def test_barrier_dominance_and_work_variation_with_ties():
    for durations in itertools.product(range(4), repeat=4):
        curves = []
        for q in [LOTTERY_COUNTS, AUDIT_COUNTS, np.eye(5)[1]]:
            m, p = subsets(q)
            work = m @ durations
            span = (m * durations).max(1)
            assert np.allclose(p @ m, 0.25)
            assert p @ work == pytest.approx(sum(durations) * 0.25)
            curves.append((p @ (span[:, None] > np.arange(4)), p @ np.square(work)))
        for survival, second in curves[1:]:
            assert np.all(survival >= curves[0][0] - 1e-12)
            assert second <= curves[0][1] + 1e-12


def test_product_oracle_on_unequal_nonbinary_marginals():
    # An arbitrary vector target and a finite product law with 24 atoms.
    marginals = [[0.2, 0.8], [0.6, 0.1, 0.3], [0.75, 0.25], [0.4, 0.6]]
    atoms = np.array(list(itertools.product(*(range(len(p)) for p in marginals))))
    weights = np.prod(list(itertools.product(*marginals)), axis=1)
    target = np.random.default_rng(204).normal(size=(len(weights), 3))
    variance = weights @ np.sum((target - weights @ target) ** 2, axis=1)
    masks, _ = subsets(LOTTERY_COUNTS)
    projections = {}
    for ids in sorted(map(tuple, masks), key=sum):
        same = np.all(atoms[None, :, ids] == atoms[:, None, ids], axis=2)
        projected = ((same * weights) @ target) / (same @ weights)[:, None]
        for sub, value in projections.items():
            if np.all(np.asarray(sub) <= np.asarray(ids)):
                projected -= value
        projections[ids] = projected
    np.testing.assert_allclose(sum(projections.values()), target, atol=1e-13)

    for q in (LOTTERY_COUNTS, AUDIT_COUNTS):
        masks, prob = subsets(q)
        # One column per unique observed partial input. Solve the minimum
        # weighted second moment under 24 separate unbiasedness constraints.
        columns = []
        cost = []
        for m, p in zip(masks, prob, strict=True):
            if not p:
                continue
            _, a = np.unique(atoms[:, m], axis=0, return_inverse=True)
            observable = np.eye(a.max() + 1)[a]
            columns.append(p * observable)
            cost.extend(p * (weights @ observable))
        A = np.hstack(columns) / np.sqrt(cost)
        solution = np.linalg.lstsq(A, target, rcond=None)[0]
        np.testing.assert_allclose(A @ solution, target, atol=1e-12)
        risk = np.square(solution).sum() - weights @ np.square(target).sum(1)
        components = []
        for s, value in projections.items():
            chance = prob @ np.all(masks >= s, axis=1)
            components.append((1 / chance - 1) * (weights @ np.square(value).sum(1)))
        assert risk == pytest.approx(sum(components))
        if q is LOTTERY_COUNTS:
            assert risk == pytest.approx(3 * variance)
        else:
            assert risk > 3 * variance
