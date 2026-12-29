from itertools import combinations

import numpy as np
import pytest

from hedge.language import retention


def test_both_verifiers_same_draws_integrate_every_cutoff_tie():
    # At an early tie a point estimate from fixed IDs can be misleading.
    x = np.array([[1] * 8, [1, 1, 1, 2, 2, 2, 3, 3], [1, 1, 2, 2, 3, 3, 3, 3]])
    mask = np.tile([True] * 4 + [False] * 4, (3, 1))
    a = np.array([[1] * 4 + [0] * 4, [0, 0, 1, 0, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0, 1, 0]])
    b = 1 - a
    result = retention(x, mask, a, b)
    assert result["cutoff_ties"] == 2
    expected = []
    for times, rewards in zip(x, a, strict=True):
        choices = list(combinations(range(8), 4))
        means = [
            rewards[list(c)].mean() for c in choices if sorted(times[list(c)]) == sorted(times)[:4]
        ]
        expected.append(100 * (np.mean(means) - rewards.mean()))
    assert result["strict"]["integrated_change_pp"]["mean"] == pytest.approx(np.mean(expected))
    assert result["last_number"]["integrated_change_pp"]["mean"] == pytest.approx(
        -np.mean(expected)
    )
    gap = result["difference_in_changes_pp"]
    assert gap["mean"] == pytest.approx(2 * np.mean(expected))
    # Same rows resampled in each contrast.
    np.testing.assert_allclose(
        gap["paired_95pct"],
        2 * np.asarray(result["strict"]["integrated_change_pp"]["paired_95pct"]),
    )
    assert result["strict"]["recorded_pct"] == pytest.approx(100 * a[mask].mean())


def test_no_ties_or_verifier_difference_and_invalid_cutoff():
    times = np.arange(1, 9)[None, :]
    mask = times <= 4
    result = retention(times, mask, mask, mask)
    assert result["cutoff_ties"] == 0
    assert result["strict"]["integrated_change_pp"]["mean"] == 50
    assert result["difference_in_changes_pp"]["paired_95pct"] == [0, 0]
    with pytest.raises(ValueError, match="early"):
        retention(times, ~mask, mask, mask)
