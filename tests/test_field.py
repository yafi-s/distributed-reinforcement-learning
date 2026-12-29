"""Ordered pools, closed forms and finite differences of the expected update."""

import math

import numpy as np
import pytest

from hedge.blocks import cutoff
from hedge.field import formula, lines, verify


def field(n, k, x, q, d):
    # A different computation from either formula() or enumerate_pools().
    # Conditional reward may depend on duration away from d=0.
    a, b = q + d, q
    law = [[x * (1 - a), x * a], [(1 - x) * (1 - b), (1 - x) * b]]
    jac = np.array(
        [
            [[1 - a, -x, -x], [a, x, x]],
            [[b - 1, x - 1, 0], [-b, 1 - x, 0]],
        ]
    )
    c, _ = cutoff(law, n, k)
    return np.einsum("ij,ijv->v", c, jac)


@pytest.mark.parametrize("n,k,x,q", [(8, 4, 0.5, 0.5), (5, 3, 0.3, 0.7), (6, 6, 0.1, 0.9)])
def test_independent_enumeration_of_scores_and_derivatives(n, k, x, q):
    verify(n, k, x, q)


def test_identical_numeric_logs_hide_opposite_gradients():
    r = formula()
    assert r["fast_share"] == 221 / 256
    c = (3 + 2 * math.sqrt(3)) / 4
    assert r["gap"] == pytest.approx(c * 29 / 48)
    a, b = lines(r).values()
    assert a["uniform"] == pytest.approx(c / 4)
    assert a["uniform"] == pytest.approx(b["uniform"])
    assert a["race"] == pytest.approx(-151 * c / 512)
    assert b["race"] == pytest.approx(407 * c / 512)


@pytest.mark.parametrize("n,k", [(3, 2), (8, 4), (9, 8), (8, 8), (16, 2), (16, 8)])
def test_finite_differences_of_race_field(n, k):
    for x, q in ((0.15, 0.21), (0.5, 0.5), (0.72, 0.68)):
        center = np.array([x, q, 0.0])
        h = 1e-5
        v = []
        for direction in h * np.eye(3):
            plus, minus = (field(n, k, *(center + t * direction)) for t in (1, -1))
            v.append((plus - minus) / (2 * h))
        m = formula(n, k, x, q)
        np.testing.assert_allclose(field(n, k, *center), m["race"], atol=1e-10)
        np.testing.assert_allclose([v[1][0], v[0][1]], 0, atol=1e-9)
        assert v[0][2] == pytest.approx(m["dx_gd"], abs=5e-8)
        assert v[2][0] == pytest.approx(m["dd_gx"], abs=5e-8)
        assert v[0][2] - v[2][0] == pytest.approx(m["gap"], abs=5e-8)


def test_exact_cutoff_recursion_for_all_small_widths():
    for n in range(2, 17):
        for k in range(2, n + 1):
            for x in (0.08, 0.37, 0.79, 0.96):
                m = formula(n, k, x, 0.23)
                assert (m["gap"] > 0) == (n > k)
                assert m["dx_gd"] - m["dd_gx"] == pytest.approx(m["gap"], abs=1e-12)
