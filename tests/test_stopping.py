from itertools import product

import numpy as np
import pytest
import torch

from hedge.decode import replay
from hedge.model import Policy, Shape, configure
from hedge.stopping import contrasts, forced, integrate, terminations
from hedge.tasks import Arithmetic


def test_stop_law_by_all_eight_bernoulli_outcomes():
    outcomes = np.array(list(product((False, True), repeat=4)))
    hazards = np.array([[0, 1, 0], [1, 0, 1], [0.1, 0.23, 0.78], [0, 0, 0]])
    wins = np.repeat(outcomes, len(hazards), axis=0)
    hazard = np.tile(hazards, (len(outcomes), 1))
    stats = integrate(wins, hazard)
    brute = np.zeros((len(wins), 3))
    for bits in product((False, True), repeat=3):
        p = np.where(bits, hazard, 1 - hazard).prod(1)
        j = (*bits, True).index(True)
        brute[:, 0] += p * wins[:, j] * 100
        brute[:, 1] += p * (3 + j)
        brute[:, 2] += p * (wins[:, :j].any(1) & ~wins[:, j]) * 100
    for i, label in enumerate(("success_pp", "actions", "missed_pp")):
        np.testing.assert_allclose(stats[label], brute[:, i], atol=1e-12)


@pytest.mark.parametrize("source", [0, 1])
def test_forced_paths_match_two_full_history_models(source):
    configure(182)
    task = Arithmetic()
    models = [Policy(task, Shape(32, 2, 2)).eval() for _ in range(2)]
    x = np.tile([1, 2, 4, 8, 16, 6], (96, 1))
    draws = np.random.default_rng(55).random((len(x), 5))
    a, h = forced(models, x, draws, source)
    actions = np.column_stack((a, np.zeros(len(a), dtype=np.int64)))
    data = replay(task, x, actions)
    wins = terminations(x, a)
    for j in range(4):
        truncated = actions.copy()
        truncated[:, 2 + j] = 0
        truncated[:, 3 + j :] = -1
        np.testing.assert_array_equal(wins[:, j], replay(task, x, truncated).rewards)
    for i, model in enumerate(models):
        with torch.no_grad():
            logits = model.logits(torch.tensor(x), torch.tensor(actions), torch.tensor(data.legal))
        full_hazard = logits.double().softmax(-1)[:, 2:5, 0]
        np.testing.assert_allclose(h[i], full_hazard, atol=1e-7)
        if source == i:
            cdf = logits[:, :5, 1:].double().softmax(-1).cumsum(-1).numpy()
            np.testing.assert_array_equal(a, 1 + (cdf <= draws[:, :, None]).sum(-1))


def test_correct_prefix_then_missed_then_recovered():
    # Start at 1, add 2 to reach 3, add 4, multiply by 2 is forbidden (reuse).
    x = np.array([[1, 2, 4, 7, 9, 3]])
    invalid = np.array([[1, 7, 8, 17, 10]], dtype=np.int8)
    with pytest.raises(ValueError):
        terminations(x, invalid)
    # (1+2)+4-7+9 reaches the target only at the first stop.
    a = np.array([[1, 7, 8, 14, 10]], dtype=np.int8)
    assert terminations(x, a).tolist() == [[True, False, False, False]]
    # Add 4 and 5, then subtract 9 to recover the target.
    x[0, 3] = 5
    a[0, 3:] = [9, 15]
    assert terminations(x, a).tolist() == [[True, False, False, True]]
    assert integrate(terminations(x, a), [[0, 0, 0]])["missed_pp"][0] == 0


def test_swap_components_include_interaction():
    y = dict(PP=10, PR=13, RP=11, RR=18)
    assert contrasts(y) == {"gap": 8, "stop": 5, "content": 3, "interaction": 4}


@pytest.mark.parametrize("bad", [np.nan, 1.01, -0.01, np.inf])
def test_invalid_stop_probability(bad):
    with pytest.raises(ValueError, match="probabilities"):
        integrate(np.zeros((1, 4), bool), [[0.2, bad, 0.4]])
