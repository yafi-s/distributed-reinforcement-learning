import numpy as np
import pytest

from hedge.diagnostic import compact, pool_errors
from hedge.geometry import _sum, fixed, moments, tune


def test_formula_matches_complete_randomization():
    rng = np.random.default_rng(61)
    cases = []
    for _ in range(24):
        row, _ = compact(
            rng.permutation([1, 1, 1, 0, 0, 0, 0, 0]),
            rng.normal(size=(8, 15)),
            rng.integers(1, 12, size=8),
            rng,
        )
        cases.append(row)
    y, h, g, length = [
        np.stack([r[k] for r in cases]) for k in ("rewards", "early", "gram", "lengths")
    ]
    values, support = moments(y, h, g, length)
    np.testing.assert_allclose(support.mean(1), values["target"])
    for p, beta in [(1, 0), (0.12, -0.5), (0.5, 0.5), (0.87, 1.3)]:
        predicted = fixed(values, p, beta)
        for i in range(len(cases)):
            raw = pool_errors(y[i], h[i], g[i], p=p, beta=beta)
            for name in ("race", "audit", "paired", "mixture"):
                assert predicted[name + "_over_uniform"][i] == pytest.approx(
                    raw[name] / raw["uniform"]
                )
    total = _sum(values)
    rule = tune(total)
    assert fixed(total, **rule)["audit_over_uniform"] == pytest.approx(1)
    assert fixed(total, **rule)["audit_span_over_uniform"] <= 1
    assert fixed(total, **rule)["audit_work_over_uniform"] >= 1
    assert fixed(total, p=1)["audit_span_over_uniform"] == pytest.approx(1)
    assert fixed(total, p=1)["audit_over_uniform"] <= 1
    with pytest.raises(ValueError):
        fixed(total, p=0)


def test_exchangeable_reference_with_constant_time():
    y = np.array([[0, 1, 0, 1, 0, 0, 0, 1]])
    h = np.array([[True] * 4 + [False] * 4])
    gram = np.eye(8)[None]
    length = np.full((1, 8), 11)
    m, _ = moments(y, h, gram, length)
    for p in (0.1, 0.95, 1):
        out = fixed(_sum(m), p)
        assert out["audit_span_over_uniform"] == pytest.approx(1)
        assert out["audit_work_over_uniform"] == pytest.approx(2)
    with pytest.raises(ValueError, match="Winner"):
        moments(y, h, gram, np.array([[2] * 4 + [1] * 4]))
