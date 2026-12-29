"""Bridge the exact integer argument to the NumPy learner and PyTorch AdamW."""

from decimal import Decimal, localcontext
from itertools import product

import numpy as np
import torch

from hedge import optimizer_example as exact
from hedge.diagnostic import plans
from hedge.estimator import Rule, Selection, coefficients


def test_every_atom_matches_production_coefficients_and_conditioning():
    subsets = plans(8, 4)
    head = np.broadcast_to(np.arange(8) < 4, (140, 8))
    s = Selection(head, np.tile(subsets, (2, 1)), np.repeat([False, True], len(subsets)))
    count = 0
    for group, weight in exact.cases():
        observed = exact.atoms(group)
        count += weight * len(subsets) * 2
        x = np.array(group)
        y = np.broadcast_to((x != 1).astype(int), head.shape)
        for arm, points in observed.items():
            integer = np.asarray(points)
            expected = integer @ [1, np.sqrt(3)] / exact.DEN
            # Subtract the feature mean for the actual score derivative.
            result = coefficients(y, s, Rule(arm)) @ (x - 1.001)
            np.testing.assert_allclose(result, expected, rtol=1e-14, atol=1e-14)
            if arm in ("paired", "audit"):
                np.testing.assert_array_equal(
                    integer.sum(0), np.asarray(observed["uniform"]).sum(0)
                )
    assert count == exact.MASS


def test_decimals_and_pytorch_match_two_prompt_enclosure():
    with localcontext() as ctx:
        ctx.prec = 80
        for name, one in exact.laws().items():
            dist = exact.convolve(one, one)
            lower, upper = exact.bound(dist, 2)
            values = []
            for (a, b), (c, d) in product(one, repeat=2):
                g = (a + c + (b + d) * Decimal(3).sqrt()) / (2 * exact.DEN)
                p = Decimal(one[a, b] * one[c, d]) / exact.MASS**2
                step = g / (abs(g) + Decimal("1e-8"))
                values.append((float(g), float(p), step * p))
            mean = sum(v[2] for v in values)
            assert lower <= exact.TICKS * mean <= upper, name
            assert upper - lower <= 3
            raw = torch.tensor([v[0] for v in values], dtype=torch.float64)
            parameter = torch.zeros_like(raw, requires_grad=True)
            solver = torch.optim.AdamW([parameter], lr=8e-5, betas=(0.9, 0.95), weight_decay=0)
            (-raw @ parameter).backward()
            solver.step()
            p = torch.tensor([v[1] for v in values], dtype=torch.float64)
            measured = float((p @ parameter.detach()) / 8e-5)
            np.testing.assert_allclose(measured, float(mean), atol=1e-14, rtol=1e-14)
