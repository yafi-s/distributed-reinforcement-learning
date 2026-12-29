"""When a clean reward log hides a reversal, and no scalar objective fits.

These calculations use the ordinary four-action policy in docs/field.md.
The independent ordered-pool calculation calls the real training coefficients.
No training evidence, symbolic algebra package or random samples are needed.
"""

from __future__ import annotations

import math

import numpy as np

from .estimator import Rule, Selection, coefficients
from .race import multiplier
from .wire import check


def _binomial(n, x):
    return np.array([math.comb(n, j) * x**j * (1 - x) ** (n - j) for j in range(n + 1)])


def formula(n=8, k=4, x=0.5, q=0.5):
    """Expected field and mixed partials on the duration-independent surface."""
    check(2 <= k <= n and 0 < x < 1 and 0 < q < 1, "Use interior probabilities")
    count = np.minimum(np.arange(n + 1), k)
    prob = _binomial(n, x)
    other = _binomial(n - 1, x)
    a = float(prob @ count) / k
    c = multiplier(q, k)
    dx_gd = c * n / k * other[:k].sum()
    dd_gx = c * (prob @ (count * (k - count))) / (k * (k - 1) * x * (1 - x))
    gap = c * n * (n - k) / (k * (k - 1)) * x / (1 - x) * other[: k - 1].sum()
    return dict(
        fast_share=a,
        uniform=[0.0, c, c * x],
        race=[0.0, c, c * a],
        dx_gd=float(dx_gd),
        dd_gx=float(dd_gx),
        gap=float(gap),
    )


def enumerate_pools(n=8, k=4, x=0.5, q=0.5):
    """Differentiate pool probabilities by their scores, independently of formula()."""
    check(2 <= k <= n <= 8 and 0 < x < 1 and 0 < q < 1, "Use 2 to 8 and interior values")
    values = {key: np.zeros(3) for key in ("uniform", "race")}
    result = dict(dx_gd=0.0, dd_gx=0.0, dx_gq=0.0, dq_gx=0.0, fast_share=0.0)
    totals = np.zeros((2, k + 1))
    # Each action selects one duration and one binary mark. Ties are i.i.d.
    # within a duration, so a stable tie order gives the random-order mean.
    for first in range(0, 4**n, 4096):
        index = np.arange(first, min(first + 4096, 4**n))
        draws = (index[:, None] // 4 ** np.arange(n)) % 4
        fast = draws < 2
        reward = draws % 2
        prob = (np.where(fast, x, 1 - x) * np.where(reward, q, 1 - q)).prod(axis=1)
        sx = (fast - x) / (x * (1 - x))
        sq = (reward - q) / (q * (1 - q))
        scores = np.stack([sx, sq, sq * fast], axis=-1)
        full = scores.sum(axis=1)
        head = (~fast).argsort(axis=1, kind="stable").argsort(axis=1) < k
        plan = np.broadcast_to(np.arange(n) < k, head.shape)
        sel = Selection(head, plan, np.zeros(len(head), dtype=bool))
        result["fast_share"] += float(prob @ (head & fast).sum(1)) / k
        for i, (name, keep) in enumerate((("uniform", plan), ("race", head))):
            np.add.at(totals[i], (keep * reward).sum(1), prob)
            weights = coefficients(reward, sel, Rule(name, k, n))
            group = np.einsum("ij,ijh->ih", weights, scores)
            values[name] += prob @ group
            if name == "race":
                # x controls time, (q,d) control marks. The cross-partials of
                # every log action probability between these blocks are zero.
                jac = full.T @ (prob[:, None] * group)
                for label, j in (("q", 1), ("d", 2)):
                    result["dx_g" + label] += float(jac[0, j])
                    result["d" + label + "_gx"] += float(jac[j, 0])
    np.testing.assert_allclose(totals, [_binomial(k, q)] * 2, atol=1e-12, rtol=1e-12)
    return dict(
        **result,
        gap=result["dx_gd"] - result["dd_gx"],
        **{name: field.tolist() for name, field in values.items()},
    )


def verify(n=8, k=4, x=0.5, q=0.5):
    reference = formula(n, k, x, q)
    measured = enumerate_pools(n, k, x, q)
    for key, expected in reference.items():
        np.testing.assert_allclose(measured[key], expected, atol=2e-12, rtol=2e-12, err_msg=key)
    np.testing.assert_allclose([measured["dx_gq"], measured["dq_gx"]], 0, atol=2e-12)
    check((n == k and abs(measured["gap"]) < 2e-12) or measured["gap"] > 0, "Unexpected sign")
    return reference


def lines(result):
    """Orient two scalar policies through the same distribution at theta=0."""
    return {
        (fast, slow): {
            name: float(np.dot(result[name], [0, slow, fast - slow]))
            for name in ("uniform", "race")
        }
        for fast, slow in ((-0.5, 1.0), (1.0, -0.5))
    }


def main():
    checked = verify()
    print("65,536 ordered pools. Two durations, two rewards, launch eight and keep four.")
    print("Both policies start at the same four action probabilities (1/4 each).")
    print("Preselect and Race both see Binomial(4, 1/2) successes.")
    print(f"The fastest four have an expected fast share of {checked['fast_share']:.6%}.")
    print("\nSuccess slopes      Expected raw update")
    print("  Fast   Slow        Preselect      Race")
    for (fast, slow), values in lines(checked).items():
        print(f"{fast:+6.2f} {slow:+6.2f}       {values['uniform']:+10.6f} {values['race']:+10.6f}")
    print("\nIn the full policy, x changes fast mass and d changes fast success.")
    print(f"Derivative of the d component in x  {checked['dx_gd']:+.6f}")
    print(f"Derivative of the x component in d  {checked['dd_gx']:+.6f}")
    print(f"Mixed partial gap                  {checked['gap']:+.6f}")
    print("See docs/field.md for the general impossibility result and its assumptions.")


if __name__ == "__main__":
    main()
