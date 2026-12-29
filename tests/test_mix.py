"""Independent small cases for the mixed-delay forecast."""

import numpy as np
import pytest

from hedge.mix import ARMS, _vector, compare, feasible, interpolate, plan

SHARES = [0.25, 0.75, 0.95]


@pytest.mark.parametrize(
    ("left", "right", "limit", "expected"),
    [
        (0.2, 0.0, 0.05, [0.75, 1]),
        (0.0, 0.2, 0.05, [0, 0.25]),
        (0.03, 0.05, 0.05, [0, 1]),
        (0.9, 0.9, 0.8, []),
        (0.0, 0.0, 0.0, [0, 1]),
        (1.0, 0.0, 0.0, [1, 1]),
    ],
)
def test_sublevel_set(left, right, limit, expected):
    assert feasible(left, right, limit) == pytest.approx(expected)


def test_deadline_exactly_on_boundary():
    record = {"latency_ms": 1.004, "tokens": 31}
    assert _vector(record, 1004) == [0, 1.004, 31]
    assert _vector(record, 1003.5) == [1, 1.004, 31]


def test_randomize_independent_of_controller_and_cover_all_rows():
    cfg = dict(shares=SHARES, start=6000, warmup=32)
    prompts = []
    for triple in range(40):
        group = list(plan(cfg, 1234, triple, 0.4))
        assert group == list(plan(cfg, 1234, triple, 0.4))
        assert sorted(x[0] for x in group) == [0, 1, 2]
        for _, g, k, slot, order in group:
            prompts.append(k)
            assert g == k - 6000 + 32
            assert -1 <= slot <= 7 and order[0][0] == order[1][0]
            assert sorted(x[1] for x in order) == sorted(ARMS)
    assert prompts == list(range(6000, 6120))


def test_mixture_agrees_with_explicit_pooling():
    rng = np.random.default_rng(19)
    old = rng.random((64, 2, 2, 3))
    observed = []
    for z in SHARES:
        n = round(20 * z)
        pooled = np.concatenate([old[:, 0]] * (20 - n) + [old[:, 1]] * n)
        observed.append(pooled.mean(0))
    np.testing.assert_allclose(interpolate(old.mean(0), SHARES), observed)
    with pytest.raises(ValueError, match="weights"):
        interpolate(old.mean(0), [1.01])


def test_resampling_pairs_conditions_and_policies():
    rng = np.random.default_rng(100)
    cfg = dict(shares=SHARES, block=4, resamples=100)
    old = rng.random((32, 2, 2, 3))
    old[:, :, 1] = old[:, :, 0] + [0.4, -0.2, 1]
    new = interpolate(old, SHARES)
    assert [r["share"] for r in compare(cfg, old, new, 7)] == SHARES
    for entry in compare(cfg, old, new, 7):
        for field in ("elapsed_ms", "miss", "tokens"):
            result = entry["error"]["difference"][field]
            # Independent bootstrap of the endpoint and test banks keeps each
            # within-prompt treatment contrast exactly constant.
            np.testing.assert_allclose(list(result.values()), 0, atol=1e-12)
        assert entry["measured"]["difference"]["elapsed_ms"]["mean"] == pytest.approx(-0.2)
        assert entry["error"]["uniform"]["tokens"]["lower"] < 0
        assert entry["error"]["uniform"]["tokens"]["upper"] > 0
