"""Checks for the independent trained-policy direction experiment."""

import numpy as np
import pytest
import torch

from examples.reversal import CompletePaths, displace
from hedge.blocks import cutoff
from hedge.model import Policy, Shape, configure
from hedge.race import integrate, multiplier
from hedge.reversals import classify
from hedge.tasks import Grid
from hedge.tree import enumerate_paths, population


def test_cutoff_matches_quadrature_with_rare_and_zero_cells():
    rng = np.random.default_rng(88)
    for n, k in ((4, 2), (6, 6), (8, 4), (12, 6), (16, 4)):
        for _ in range(4):
            joint = np.exp(-50 * rng.random((6, 2)))
            joint[rng.random((6, 2)) < 0.3] = 0
            joint /= joint.sum()
            a, b = integrate(joint, n, k)
            u, v = cutoff(joint, n, k)
            np.testing.assert_allclose(a, u, rtol=1e-11, atol=1e-13)
            np.testing.assert_allclose(b, v, rtol=1e-11, atol=1e-13)
            assert v.sum() == pytest.approx(1.0)


def test_unshared_path_signs_match_cached_gradient_and_displacements():
    configure(25)
    board = [2, 0, 3, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]
    task = Grid()
    model = Policy(task, Shape(12, 1, 2)).double().eval()
    independent = CompletePaths(board, 7)
    trie = enumerate_paths(task, board)
    assert sorted(map(tuple, trie.actions)) == sorted(map(tuple, independent.action.tolist()))
    result = independent.measure(model)
    measure, original = population(model, np.array(board), tree=trie)
    np.testing.assert_allclose(result["joint"], measure["joint"], atol=1e-13)
    r, _ = cutoff(result["joint"])
    grads = independent.derivatives(model, r)
    expected = original.copy()
    expected[0] /= multiplier(result["success"], 4)
    np.testing.assert_allclose(grads, expected, rtol=1e-10, atol=1e-13)
    base = torch.cat([v.detach().flatten() for v in model.parameters()])
    unit = grads[1] / grads[1].norm()
    h = 1e-6
    displace(model, base, unit * h)
    plus = independent.measure(model)["success"]
    displace(model, base, -unit * h)
    minus = independent.measure(model)["success"]
    assert (plus - minus) / (2 * h) == pytest.approx(float(unit @ grads[0]), abs=1e-8)
    displace(model, base, 0)
    assert independent.measure(model) == result


def test_thresholds_exclude_negligible_directions():
    cfg = dict(norm_min=1e-10, cosine_max=-1e-6)
    assert classify(np.outer([1, -1], [1, -1]), cfg) == ("negative", -1)
    assert classify(np.eye(2), cfg) == ("uncertain", 0)
    assert classify(np.diag([1e-25, 1]), cfg) == ("uncertain", None)
    assert classify(np.ones((2, 2)), cfg) == ("positive", 1)
