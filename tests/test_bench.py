import numpy as np
import pytest

from hedge.bench import CELLS, assignment, calibrated, paired_bootstrap


def test_assignment_and_tuning():
    for group in range(16):
        slot, jobs = assignment(5, group, 0.333)
        assert -1 <= slot <= 7
        assert sorted(jobs) == sorted(CELLS) and len(jobs) == 12
        assert (slot, jobs) == assignment(5, group, 0.333)
    assert calibrated([3, 10000, 9], dict(delay_factor=1.1, stall_factor=6)) == {
        "delay": 10,
        "stall": 54,
    }


def test_paired_resampling_preserves_exact_ratios():
    ref = np.random.default_rng(432).integers(1, 1200, size=(256, 2))
    result = paired_bootstrap(ref, ref * [0.7, 1.1], block=16, draws=100, seed=2)
    for key in ("estimate", "lower", "upper"):
        assert result["p95_change_pct"][key] == pytest.approx(-30)
        assert result["work_change_pct"][key] == pytest.approx(10)
    with pytest.raises(ValueError, match="whole blocks"):
        paired_bootstrap(ref, ref, block=18, draws=100, seed=2)
