"""Expected binary group updates over the entire law of an i.i.d. race.

The inputs are categorical probabilities indexed by duration and reward.
Only the returned coefficients multiply derivatives of those probabilities.
No simulation, finite-difference approximation or learned scorer is needed.
See docs/population.md for the derivation.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .wire import check


@lru_cache(maxsize=32)
def _integrator(n):
    x, weight = np.polynomial.legendre.leggauss((n + 1) // 2)
    return (x + 1) * 0.5, weight * 0.5


def weight(count, k, outcome):
    if count == 0 or count == k:
        return 0.0
    return (outcome - count / k) / math.sqrt(count * (k - count))


def multiplier(success: float, k: int) -> float:
    """Positive multiplier of the true success gradient for ordinary groups."""
    check(k >= 2 and 0 <= success <= 1, "Invalid group size or probability")
    return sum(
        math.comb(k, i)
        * success ** (i - 1)
        * (1 - success) ** (k - i - 1)
        * math.sqrt(i * (k - i))
        / k
        for i in range(1, k)
    )


def integrate(joint: np.ndarray, n=8, k=4):
    """Exact up to rounding for a duration × reward table.

    Bins are ordered from fastest to slowest. The contraction on each bin
    multiplies the *unnormalized* expected score in it, i.e. its mass derivative.
    Also return the joint law of the kth finish bin and retained success count.
    """
    p = np.asarray(joint, dtype=np.float64)
    check(
        p.ndim == 2
        and p.shape[1] == 2
        and np.all(p >= 0)
        and abs(p.sum() - 1) <= 1e-10
        and 2 <= k <= n <= 64,
        "Expected binary probabilities summing to one and 2 <= k <= n <= 64",
    )
    # The cutoff ticket has a uniform tie key u. Earlier tickets are accepted,
    # later ones are unscored. Evaluate all cutoff length bins in parallel.
    u, quadrature = _integrator(n)
    earlier = np.zeros_like(p)
    earlier[1:] = np.cumsum(p[:-1], axis=0)
    later = np.zeros_like(p)
    later[:-1] = np.cumsum(p[:0:-1], axis=0)[::-1]
    a = earlier[:, None, :] + u[None, :, None] * p[:, None, :]
    b = later.sum(1)[:, None] + (1 - u) * p.sum(1)[:, None]
    source = (k * math.comb(n, k)) * quadrature * b ** (n - k)
    counts = np.zeros((len(p), k + 1))
    final = np.zeros_like(p)
    prefix = np.zeros_like(a)
    for m in range(k):
        sizes = (k - 1 - m, m)
        measure = source * math.comb(k - 1, m)
        active = measure * a[..., 0] ** sizes[0] * a[..., 1] ** sizes[1]
        mass = active.sum(1)
        for reward in (0, 1):
            # The kth, marked ticket.
            j = m + reward
            counts[:, j] += mass * p[:, reward]
            final[:, reward] += mass * weight(j, k, reward)
            for z in (0, 1):
                if sizes[z] == 0:
                    continue
                # Replace just one earlier mass with its score integral; retain
                # the other factors. Avoid dividing by any small bin mass.
                prefix[..., z] += (
                    measure
                    * p[:, reward, None]
                    * sizes[z]
                    * weight(j, k, z)
                    * a[..., z] ** (sizes[z] - 1)
                    * a[..., 1 - z] ** sizes[1 - z]
                )
    # For a cutoff in bin l, the prefix contraction applies to all bins
    # strictly before l and a fraction u of l itself.
    shorter = prefix.sum(1)
    outer = np.zeros_like(p)
    outer[:-1] = np.cumsum(shorter[:0:-1], axis=0)[::-1]
    contraction = final + outer + (prefix * u[None, :, None]).sum(1)
    check(abs(counts.sum() - 1) <= 1e-8, "Race order statistic lost probability mass")
    check(abs(np.sum(contraction * p)) <= 1e-8, "Uncentered expected weights")
    return contraction, counts


def contracts(p, n=8, k=4):
    """Two frozen contractions of the same categorical Jacobian."""
    race, law = integrate(p, n, k)
    preselect = np.zeros_like(race)
    preselect[:, 1] = multiplier(float(np.clip(p[:, 1].sum(), 0, 1)), k)
    return np.stack([preselect, race]), law
