"""Check the Gram-based diagnostic against direct products of actual vectors."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from hedge.qa import design, shift


@pytest.mark.parametrize("cap", [None, 1.0, 0.05])
def test_clipped_cross_products_match_independent_pairs(cap):
    v = np.random.default_rng(324).normal(size=(6, 4, 23))
    v[0, 1] = 0
    v[2, 3] *= 0.01
    flat = v.reshape(-1, v.shape[-1])
    plugin, cross = shift.products(flat @ flat.T, 4, cap)
    if cap is not None:
        v *= np.minimum(1.0, cap / (1e-6 + np.linalg.norm(v, axis=-1, keepdims=True)))
    expected = v.mean(0) @ v.mean(0).T
    np.testing.assert_allclose(plugin, expected, atol=1e-11)
    values = list(itertools.permutations(v, 2))
    target = np.mean([a @ b.T for a, b in values], axis=0)
    np.testing.assert_allclose(cross, target, atol=1e-11)
    delta = np.mean([((a - a[0]) * (b - b[0])).sum(1) for a, b in values], axis=0)
    np.testing.assert_allclose(shift.distances(cross[None])[0], delta, atol=1e-11)


def test_negative_estimates_survive_and_clipping_precedes_differencing():
    # Opposite mean-zero deviations plus a constant displacement in one column.
    rows = np.array([[1, 2, 0, 2], [1, 0, 2, 2]], dtype=float).reshape(-1, 1)
    gram = rows @ rows.T
    spec = dict(arms=["uniform", "race", "audit", "census"])
    result = shift.summarize([gram] * 3, spec, {"clip_norm": 1.0})
    assert result["raw"]["contrasts"]["race"]["squared"]["mean"] == -1.0
    assert result["raw"]["contrasts"]["race"]["plugin"] == 0.0
    assert result["raw"]["contrasts"]["census"]["squared"]["mean"] == 1.0
    assert result["clipped"]["contrasts"]["census"]["squared"]["mean"] < 1e-10
    assert result["clipped_pct"]["audit"] == 50


def test_replay_rejects_inconsistent_coefficients_and_impossible_products():
    spec = dict(arms=["uniform", "race", "audit", "census"], tape=17, repeats=3)
    cfg = dict(batch=2, tickets=8, limit=20)
    rng = np.random.default_rng(98)
    lengths = rng.integers(3, 10, size=(3, 2, 8), dtype=np.uint8)
    rewards = rng.integers(0, 2, size=(3, 2, 8), dtype=np.uint8)
    a = dict(
        flags=3 * rewards,
        lengths=lengths,
        actions=np.array(["e" * 64] * 3),
        coefficients=np.array(
            [
                [design.decision(17, i, arm, t, y).weights for arm in spec["arms"]]
                for i, (t, y) in enumerate(zip(lengths, rewards, strict=True))
            ],
            dtype=np.float32,
        ),
    )
    v = a["coefficients"].reshape(12, -1).astype(np.float64)
    a["triangle"] = (v @ v.T)[np.tril_indices(12)]
    np.testing.assert_allclose(shift.audit(a, spec, cfg, 0), v @ v.T)
    invalid = a["triangle"].copy()
    invalid[1] += 1e2
    with pytest.raises(ValueError, match="Infeasible"):
        shift.audit(dict(a, triangle=invalid), spec, cfg, 0)
    a["coefficients"][0, 0, 0, 0] += 0.1
    with pytest.raises(ValueError, match="coefficients"):
        shift.audit(a, spec, cfg, 0)
