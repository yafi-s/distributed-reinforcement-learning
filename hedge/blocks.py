"""Discrete order statistics for i.i.d. draws with tied completion times.

An independent alternative to hedge.race. A draw contains a earlier, b tied
and c later tickets. Among the ties, only h = k - a are kept. Unselected
tickets affect the event probability but receive no score.
"""

from functools import lru_cache
from math import comb, prod, sqrt

import numpy as np

from .wire import check


@lru_cache(maxsize=16)
def _polynomials(n, k):
    terms, outputs, derivatives = [], [], []
    for a in range(k):
        h = k - a
        for b in range(h, n - a + 1):
            c = n - a - b
            ways = comb(n, a) * comb(n - a, b)
            for i in range(a + 1):
                for j in range(h + 1):
                    m = i + j
                    power = [a - i, i, h - j, j, b - h, c]
                    factor = ways * comb(a, i) * comb(h, j)
                    terms.append(power)
                    outputs.append([factor if y == m else 0 for y in range(k + 1)])
                    weights = [0, 0]
                    if 0 < m < k:
                        weights = [-sqrt(m / (k - m)) / k, sqrt((k - m) / m) / k]
                    derivatives.append(
                        [factor * v * w for v, w in zip(power[:4], weights * 2, strict=True)]
                    )
    return np.array(terms), np.array(outputs, dtype=float), np.array(derivatives)


def cutoff(joint, n=8, k=4):
    """Return score coefficients and (cutoff time, retained successes) probabilities."""
    p = np.asarray(joint, dtype=float)
    check(
        p.ndim == 2 and p.shape[1] == 2 and np.all(p >= 0) and abs(p.sum() - 1) < 1e-10,
        "Expected probabilities by duration and binary reward",
    )
    check(2 <= k <= n <= 16, "Cutoff enumeration uses 2 to 16 tickets")
    power, groups, slopes = _polynomials(n, k)
    earlier = np.zeros_like(p)
    later = np.zeros_like(p)
    earlier[1:] = p[:-1].cumsum(0)
    later[:-1] = p[:0:-1].cumsum(0)[::-1]
    # The first four factors are retained members, the other two are losers.
    x = np.column_stack((earlier, p, p.sum(1), later.sum(1)))
    table = x[:, :, None] ** np.arange(n + 1)
    factors = [table[:, j, power[:, j]] for j in range(6)]
    distribution = prod(factors) @ groups
    parts = []
    for j in range(4):
        # Remove one power of the selected mass. Never divide by a rare mark.
        reduced = table[:, j, np.maximum(power[:, j] - 1, 0)]
        monomial = reduced * prod(factors[:j] + factors[j + 1 :])
        parts.append(monomial @ slopes[:, j])
    prefix = np.column_stack(parts[:2])
    result = np.column_stack(parts[2:])
    result[:-1] += prefix[:0:-1].cumsum(0)[::-1]
    return result, distribution
