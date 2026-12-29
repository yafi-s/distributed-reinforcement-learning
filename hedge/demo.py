"""Two finite counterexamples you can check without training or downloads."""

from __future__ import annotations

import argparse
import itertools
import math
from fractions import Fraction

import numpy as np

from .diagnostic import plans
from .estimator import Rule, Selection, coefficients


def reversal():
    """Enumerate all ordered pools, plans and continuation coins at theta = 0."""
    acts = np.array(list(itertools.product(range(3), repeat=4)))
    subsets = plans(4, 2)
    head = acts.argsort(kind="stable").argsort(axis=1) < 2
    score = np.array([0, 1, 3])[acts] - 4 / 3
    reward = np.array([1, 0, 1])[acts]
    r = np.repeat(reward, len(subsets), axis=0)
    g = np.repeat(score, len(subsets), axis=0)
    results = {}
    for name in ("uniform", "race", "mixture", "audit", "census"):

        def estimate(coin, method=name):
            rule = Rule(method, 2, 4)
            s = Selection(
                np.repeat(head, len(subsets), axis=0),
                np.tile(subsets, (len(acts), 1)),
                np.full(len(r), coin),
            )
            return (coefficients(r, s, rule) * g).sum(1)

        values = (estimate(False) + estimate(True)) / 2
        results[name] = values.reshape(len(acts), -1).mean(1)
    np.testing.assert_allclose(results["audit"], results["census"], atol=1e-14)
    return {name: float(value.mean()) for name, value in results.items()}


def hidden_ticket(n=8, k=4, p=0.5):
    """One informative late completion, unknown sign. Verify the variance bound."""
    subsets = plans(n, k)
    h = np.broadcast_to(np.arange(n) < k, subsets.shape)
    labels = np.zeros(subsets.shape, np.int8)
    labels[:, -1] = 1
    rule = Rule("audit", k, n, p=p)
    est = []
    for coin in (False, True):
        s = Selection(h, subsets, np.full(len(subsets), coin))
        # Only the last slot has nonzero score. Flipping that score negates every estimate.
        est.append(coefficients(labels, s, rule)[:, -1])
    mu = math.sqrt(k - 1) / n
    pi = p * k / n
    var = (1 - p) * np.mean((est[0] - mu) ** 2) + p * np.mean((est[1] - mu) ** 2)
    bound = (1 - pi) / pi * mu**2
    np.testing.assert_allclose((1 - p) * np.mean(est[0]) + p * np.mean(est[1]), mu, atol=1e-14)
    np.testing.assert_allclose(var, bound, atol=1e-14)
    return dict(inclusion=pi, mean=mu, variance=float(var), bound=bound)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--p", type=float, default=0.5, help="continuation probability for the late-ticket example"
    )
    args = parser.parse_args()
    if not 0 < args.p <= 1:
        parser.error("p must be in (0, 1]")
    print("Three equally likely actions, listed in order of increasing duration.")
    print("Rewards [1, 0, 1]. Logits are theta times [0, 1, 3]. Start at theta = 0.")
    print("Draw four and keep two. Enumerate 81 pools, six plans and two coin outcomes.\n")
    print("Selection           Expected update     Decimal")
    print("-" * 47)
    for name, value in reversal().items():
        signed = ("+" if value >= 0 else "") + str(Fraction(value).limit_denominator(2000))
        print(f"{name:18} {signed:>16}  {value:+10.5f}")
    print("\nOnly the choice of completions changed. The race reverses the expected step.")
    print("The correction matches the census separately in every pool.\n")
    row = hidden_ticket(p=args.p)
    print("Now keep four of eight with one informative late response.")
    print(f"At p = {args.p:g} the response is observed with probability {row['inclusion']:.3f}.")
    print(f"Audit variance {row['variance']:.6f}. Two-population lower bound {row['bound']:.6f}.")


if __name__ == "__main__":
    main()
