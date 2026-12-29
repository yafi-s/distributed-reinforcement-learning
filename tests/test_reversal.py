"""A three-action problem where the direction of the expected update flips."""

from itertools import product

import numpy as np

from hedge.diagnostic import plans
from hedge.estimator import Rule, Selection, coefficients


def test_exact_gradient_sign_reversal():
    # At theta=0, softmax(theta * [0,1,3]) is uniform. The score is
    # the action feature minus its mean. Durations are strictly ordered.
    feature = np.array([0.0, 1.0, 3.0])
    reward = np.array([1, 0, 1])
    planned = plans(4, 2)
    values = []
    for pool in product(range(3), repeat=4):
        acts = np.array(pool)
        h = acts.argsort(kind="stable").argsort() < 2
        y = np.broadcast_to(reward[acts], planned.shape)
        g = feature[acts] - feature.mean()
        ev = []
        for name in ("race", "uniform", "audit"):
            rule = Rule(name, 2, 4)
            means = []
            for audit in (False, True):
                s = Selection(
                    np.broadcast_to(h, planned.shape), planned, np.full(len(planned), audit)
                )
                means.append(np.mean(coefficients(y, s, rule) @ g))
            ev.append(np.mean(means))
        values.append(ev)
    np.testing.assert_allclose(np.mean(values, axis=0), [-10 / 81, 1 / 9, 1 / 9], atol=1e-15)


def test_sharp_bound_for_any_observation_rate():
    from hedge.demo import hidden_ticket, reversal

    expected = {
        "uniform": 1 / 9,
        "census": 1 / 9,
        "race": -10 / 81,
        "mixture": -1 / 162,
        "audit": 1 / 9,
    }
    for name, value in reversal().items():
        np.testing.assert_allclose(value, expected[name], atol=1e-14)
    for n in (4, 5, 8, 10):
        for k in range(2, n):
            for p in (0.02, 0.4, 0.5, 1.0):
                result = hidden_ticket(n, k, p)
                np.testing.assert_allclose(
                    result["variance"],
                    (1 - result["inclusion"]) / result["inclusion"] * (k - 1) / n**2,
                )
