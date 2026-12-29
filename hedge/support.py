"""Which combinations of late outcomes must a four-of-eight race observe?

The 16 populations and all subset inclusion probabilities are enumerated.
This is a finite lower-bound example. Its minimizing estimates are oracles
for the example only. It requires NumPy and no models or downloads.
"""

from __future__ import annotations

from itertools import combinations, product
from math import comb, sqrt

import numpy as np

from .wire import check

BITS = np.asarray(list(product((-1, 1), repeat=4)))
SETS = np.asarray(list(product((False, True), repeat=4)))
# Row x and column S give the product of the bits in S at input x.
WALSH = np.where(SETS[None], BITS[:, None], 1).prod(axis=2)
SIZES = SETS.sum(axis=1)
HEAD = 4


def targets():
    """Mean over all 70 groups, computed directly without the audit lookup."""
    y = np.zeros((16, 8))
    score = np.zeros_like(y)
    # First late response always fails. The hidden sign determines its score.
    score[:, HEAD] = BITS[:, 0]
    y[:, HEAD + 1 :] = (BITS[:, 1:] + 1) / 2
    updates = []
    for ids in combinations(range(8), 4):
        reward = y[:, ids]
        scale = reward.std(axis=1)
        centered = reward - reward.mean(axis=1, keepdims=True)
        signed = (score[:, ids] * centered).mean(axis=1)
        updates.append(signed / np.where(scale > 0, scale, 1))
    return np.mean(updates, axis=0)


def inclusion(probabilities):
    """P(S is observed) for every S, given masses on the 16 possible reveal sets."""
    prob = np.asarray(probabilities)
    check(
        prob.shape == (16,) and np.all(prob >= 0) and abs(prob.sum() - 1) < 1e-12,
        "Expected one probability per reveal set",
    )
    # Row M marks every subset S of M.
    known = np.all(~SETS[None] | SETS[:, None], axis=-1)
    return known, prob @ known


def count_law(q):
    """Draw d with probabilities q, then a uniform d-subset of the four late IDs."""
    p = np.asarray(q)
    check(p.shape == (5,), "Expected five count probabilities")
    return p[SIZES] / np.asarray([comb(4, int(x)) for x in SIZES])


def optimal(g, probabilities):
    """Minimum integrated squared error under the product-uniform law on the bits.

    Returns the bound, its achieving estimates for all 16 x 16 combinations
    (population, reveal set), and actual per-population squared error.
    """
    g = np.asarray(g)
    check(g.shape == (16,) and np.isfinite(g).all(), "Expected one target per input")
    known, pi = inclusion(probabilities)
    prob = np.asarray(probabilities)
    coefficients = WALSH.T @ g / 16
    check(
        np.all((pi > 0) | (np.abs(coefficients) < 1e-14)),
        "A nonzero interaction has zero inclusion probability",
    )
    # Unused rows of the estimate can be arbitrary when their probability is zero.
    reciprocal = np.divide(1.0, pi, out=np.zeros(16), where=pi > 0)
    estimate = (WALSH * (coefficients * reciprocal)) @ known.T
    lower = float(((reciprocal - 1) * coefficients**2).sum())
    mse = np.square(estimate - g[:, None]) @ prob
    np.testing.assert_allclose(estimate @ prob, g, atol=2e-13, rtol=2e-13)
    np.testing.assert_allclose(mse.mean(), lower, atol=2e-13, rtol=2e-13)
    return lower, estimate, mse


def experiment():
    """Check the fourth-order interaction and compare designs at one extra answer."""
    g = targets()
    c = WALSH.T @ g / 16
    identity = (3 / 4 - sqrt(3) / 2) / (8 * 70)
    np.testing.assert_allclose(c[-1], identity, rtol=1e-12, atol=1e-16)
    np.testing.assert_array_equal(WALSH.T @ WALSH, 16 * np.eye(16))
    law = np.asarray([1, 16, 36, 16, 1]) / 70
    examples = {
        "Audit": (np.eye(5)[0] + law) / 2,
        "Lottery": np.asarray([0.75, 0, 0, 0, 0.25]),
    }
    lower = 3 * g.var()
    losses = {}
    for method, q in examples.items():
        prob = count_law(q)
        np.testing.assert_allclose(prob @ SETS, np.full(4, 0.25))
        losses[method] = optimal(g, prob)[0]
    np.testing.assert_allclose(losses["Lottery"], lower, rtol=1e-12)
    check(losses["Audit"] > lower, "This interaction requires joint observation")
    return dict(interaction=float(c[-1]), lower=float(lower), oracle=losses)


if __name__ == "__main__":
    result = experiment()
    print("16 hidden populations × 70 planned groups")
    print(f"Four-way coefficient   {result['interaction']:+.10f}")
    print(f"Lower bound at 25% per late response   {result['lower']:.8f}")
    print("\nMinimum average squared error with full knowledge of the 16-world example")
    for name, risk in result["oracle"].items():
        print(f"{name:10} reveal distribution   {risk:.8f}")
