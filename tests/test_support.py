"""Check the information bound with a separate finite-dimensional least-squares oracle."""

import numpy as np
import pytest

from hedge.diagnostic import plans
from hedge.estimator import Rule, Selection, coefficients
from hedge.support import BITS, SETS, WALSH, count_law, experiment, optimal, targets


def test_fourth_order_requires_all_late_tickets():
    g = targets()
    h = np.broadcast_to(np.arange(8) < 4, (16, 8))
    y = np.column_stack((np.zeros((16, 5)), (1 + BITS[:, 1:]) / 2))
    plan = np.broadcast_to(plans(8, 4)[1], h.shape)
    mask = Selection(h, plan, np.ones(len(y), bool))
    census = coefficients(y, mask, Rule("census"))[:, 4] * BITS[:, 0]
    np.testing.assert_allclose(census, g, atol=1e-14)
    # Uniformly seeing three of the four gives every ticket 75% coverage.
    with pytest.raises(ValueError, match="zero inclusion"):
        optimal(g, count_law([0, 0, 0, 1, 0]))
    # Project away the hidden interaction. Now three suffice.
    rest = g - WALSH[:, -1] * (WALSH[:, -1] @ g / 16)
    optimal(rest, count_law([0, 0, 0, 1, 0]))
    assert experiment()["interaction"] < 0


def test_oracle_matches_unrestricted_minimum_norm_solution():
    rng = np.random.default_rng(41)
    for g in (targets(), rng.normal(size=16)):
        p = rng.dirichlet(np.ones(16))
        lower, estimator, mse = optimal(g, p)
        # Each variable is the returned value for a possible observation
        # (identity subset plus observed signs). Scale by sqrt(P(observation))
        # so that the minimum norm solution minimizes the second moment.
        columns = []
        for j, mask in enumerate(SETS):
            observations = BITS[:, mask]
            for row in np.unique(observations, axis=0):
                match = (observations == row).all(axis=1)
                assert np.ptp(estimator[match, j]) < 1e-13
                columns.append(p[j] * match / np.sqrt(p[j] * match.mean()))
        system = np.column_stack(columns)
        z, _, rank, _ = np.linalg.lstsq(system, g, rcond=None)
        assert rank == 16
        np.testing.assert_allclose(system @ z, g, atol=1e-13)
        np.testing.assert_allclose(z @ z - (g**2).mean(), lower, rtol=1e-11)
        np.testing.assert_allclose(mse.mean(), lower, rtol=1e-11)


def test_equal_marginals_favor_full_continuation_under_independent_bits():
    rng = np.random.default_rng(530)
    for _ in range(12):
        g = rng.normal(size=16)
        share = rng.uniform(0.01, 0.95)
        lottery = count_law([1 - share, 0, 0, 0, share])
        independent = np.prod(np.where(SETS, share, 1 - share), axis=1)
        lower = (1 - share) / share * g.var()
        a, _, _ = optimal(g, lottery)
        b, _, _ = optimal(g, independent)
        np.testing.assert_allclose(a, lower)
        assert a <= b + 1e-11
