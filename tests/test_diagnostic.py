import numpy as np
import pytest
import torch

from hedge.diagnostic import compact, pool_errors
from hedge.qwen import draw_score, verify


def test_frozen_gradient_quadratic_form():
    rng = np.random.default_rng(3)
    for _ in range(15):
        scores = rng.normal(size=(8, 23))
        row, means = compact(rng.integers(2, size=8), scores, rng.integers(1, 9, size=8), rng)
        stats = pool_errors(row["rewards"], row["early"], row["gram"])
        assert stats["race"] == pytest.approx(((means[0] - means[1]) ** 2).sum())
        assert stats["target"] == pytest.approx((means[0] ** 2).sum())
        assert stats["audit_bias2"] < 1e-24
        assert stats["audit"] <= stats["paired"] + 1e-10


def test_output_bias_score_matches_autograd():
    logits = torch.tensor([[2.0, 5.0, -3.0], [-3.0, -4.0, 0.1]], dtype=torch.float64)
    y, scores = draw_score(logits, torch.tensor([0.55, 0.99], dtype=torch.float64), 0.8)
    b = torch.zeros_like(logits, requires_grad=True)
    lp = (logits / 0.8 + b).log_softmax(-1)
    lp[torch.arange(2), y].sum().backward()
    torch.testing.assert_close(scores, b.grad)


def test_number_parsers():
    assert verify("compute 1,234\n#### $1,234.00", "1234") == (1, 1)
    assert verify("I get -50.", "-50") == (0, 1)
    assert verify("#### 12\n#### 13", "12") == (0, 0)
    assert verify("#### 112", "12") == (0, 0)
    assert verify("#### 2/3", "3") == (0, 1)
    assert verify("", "1") == (0, 0)
