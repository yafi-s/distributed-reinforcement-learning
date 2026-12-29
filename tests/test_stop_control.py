from itertools import product

import numpy as np
import pytest
import torch

from hedge.model import Policy, Shape, configure
from hedge.stop_control import calibrate, effects, log_odds, mean_length, pairs, shift
from hedge.tasks import Arithmetic, Examples


def test_shift_is_logit_adjustment_and_length_matches_all_stop_outcomes():
    rng = np.random.default_rng(62)
    logits = torch.from_numpy(rng.standard_normal((24, 3, 9)))
    h = logits.softmax(-1)[..., 0].numpy()
    for delta in [-3.14, 0, 1.82, 13]:
        direct = logits.clone()
        direct[..., 0] += delta
        actual = shift(h, delta)
        np.testing.assert_allclose(actual, direct.softmax(-1)[..., 0].numpy(), atol=2e-15)
        brute = np.zeros(len(h))
        for bits in product((False, True), repeat=3):
            brute += np.where(bits, actual, 1 - actual).prod(1) * (3 + (*bits, True).index(True))
        assert mean_length(actual) == pytest.approx(brute.mean(), abs=2e-14)
    np.testing.assert_array_equal(shift([0, 1], -48), [0, 1])


def test_length_only_fit_recovers_planted_parameter():
    x = np.random.default_rng(19).uniform(0.001, 0.999, (74, 3))
    for delta in [-2, 0, 4.8]:
        source = shift(x, delta)
        fit = calibrate(source, x, 48, 70)
        assert fit["offset"] == pytest.approx(delta, abs=2e-13)
    with pytest.raises(ValueError, match="bracketed"):
        calibrate(x, np.zeros_like(x), 48, 70)
    with pytest.raises(ValueError, match="probability"):
        shift([np.nan], 0)


def test_match_contrast_cancels_target_and_prefix_intercepts():
    a, b, c, d = np.random.default_rng(21).normal(size=(4, 10))
    additive = np.column_stack([a + c, a + d, b + c, b + d])
    assert effects(additive)["match"] == pytest.approx(0)
    additive[:, [0, 3]] += 0.84
    assert effects(additive)["match"] == pytest.approx(0.84)


def test_crossed_example_and_batched_readout_equal_incremental_decisions():
    configure(183)
    base = [1, 2, 4, 8, 16]
    x = np.array([base + [t] for t in [3, 5, 9, 7, 11]])
    y = np.array(
        [
            [1, 7, 0, -1, -1, -1],
            [1, 8, 0, -1, -1, -1],
            [1, 9, 0, -1, -1, -1],
            [1, 7, 8, 0, -1, -1],
            [1, 7, 9, 0, -1, -1],
        ],
        dtype=np.int8,
    )
    data = Examples(x, y, np.array([2, 2, 2, 3, 3]))
    cfg = {"levels": [2, 3], "match_start": 1, "match_seed": 295}
    ids, levels, prompts, demos = pairs(data, cfg)
    assert np.sort(ids, axis=1).tolist() == [[1, 2], [3, 4]]
    assert levels.tolist() == [2, 3]
    model = Policy(Arithmetic(), Shape(32, 2, 2)).eval()
    expected = []
    with torch.no_grad():
        for p, tape in zip(prompts, demos, strict=True):
            x = p[None]
            st = model.task.initial(x)
            tok = torch.from_numpy(x)
            cache = None
            for t, k in enumerate(tape):
                logits, cache = model.next(tok, cache, torch.from_numpy(st[:, 0]))
                if k == 0:
                    prob = logits.double().softmax(-1)[0, 0].item()
                    expected.append(np.log(prob / (1 - prob)))
                    break
                action = np.array([k], np.int64)
                model.task.advance(x, st, action, t)
                tok = torch.from_numpy(action[:, None] + model.task.vocab)
    np.testing.assert_allclose(log_odds(model, prompts, demos).ravel(), expected, atol=1e-6)
