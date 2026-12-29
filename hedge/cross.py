"""Estimate the squared shift in the mean gradient with independent groups.

For one fixed prompt and policy, pass one vector D = Race - Census per group
to RunningProducts. The off-diagonal estimate excludes self-products. See
docs/distortion.md for the sampling assumptions and a weighted backward pass.
"""

from __future__ import annotations

import numpy as np

from .estimator import Rule, Selection, choose, coefficients
from .wire import check


def weights(rewards, lengths, k, rng):
    """Return rows for Census, Race - Census and Preselect - Census.

    Supply one complete i.i.d. pool. Lengths may be any positive durations.
    Independent random ranks break ties. No training graph is needed here.
    """
    y = np.asarray(rewards)
    t = np.asarray(lengths)
    check(y.ndim == t.ndim == 1 and y.shape == t.shape, "Use two vectors for one complete group")
    check(np.all((y == 0) | (y == 1)), "Expected binary rewards")
    check(t.dtype.kind in "fiu" and (t > 0).all() and np.isfinite(t).all(), "Bad durations")
    # Only order matters. Ranking before choose also avoids arithmetic on
    # large timestamps, close floats and narrow integer inputs.
    ranks = np.unique(t, return_inverse=True)[1].astype(np.int64) + 1
    sel = choose(ranks[None], Rule("race", k, len(t)), rng)
    return contrast(y[None], sel, k)[0], sel


def contrast(rewards: np.ndarray, sel: Selection, k: int) -> np.ndarray:
    """Coefficient matrices for a batch, shaped [group, 3, ticket]."""
    census, race, pre = (
        coefficients(rewards, sel, Rule(method, k, rewards.shape[1]))
        for method in ("census", "race", "uniform")
    )
    return np.stack([census, race - census, pre - census], axis=1)


def products(of_sum, self_sum, count):
    """Return plug-in and unbiased second moments of mean vectors."""
    check(isinstance(count, int) and count >= 2, "Need two or more independent pools")
    return of_sum / count**2, (of_sum - self_sum) / (count * (count - 1))


class RunningProducts:
    """Keep a vector sum per contrast and a small matrix of self-products.

    Add vectors [parameters] or matrices [contrasts, parameters] with identical
    shapes. Keep one instance per prompt, checkpoint and parameter subspace.
    """

    def __init__(self):
        self.count = 0
        self.total = None
        self.self_sum = None

    def add(self, values):
        v = np.asarray(values, dtype=np.float64)
        if v.ndim == 1:
            v = v[None]
        check(v.ndim == 2 and v.size and np.isfinite(v).all(), "Expected finite gradient rows")
        if self.total is None:
            self.total = np.zeros_like(v)
            self.self_sum = np.zeros((len(v), len(v)))
        check(v.shape == self.total.shape, "Changed gradient dimensions")
        self.total += v
        self.self_sum += v @ v.T
        self.count += 1

    def record(self):
        check(self.count >= 2, "Need two or more independent pools")
        return self.total @ self.total.T, self.self_sum.copy()

    def estimate(self):
        return products(*self.record(), self.count)
