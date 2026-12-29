"""The streaming collector must agree with a full-pool oracle even on ties."""

import numpy as np
import pytest

from hedge.estimator import Rule, choose, coefficients, decide
from hedge.qa.stream import Schedule


@pytest.mark.parametrize("arm", ("uniform", "race", "audit"))
def test_cancel_matches_complete_pool_oracle(arm):
    rng = np.random.default_rng(237)
    for step in range(50):
        n = int(rng.integers(2, 18))
        k = int(rng.integers(2, n + 1))
        limit = int(rng.integers(1, 12))
        rule = Rule(arm, k, n, p=0.25)
        times = rng.integers(1, limit + 1, size=(64, n))
        reward = rng.integers(0, 2, size=times.shape)
        oracle = choose(times, rule, np.random.default_rng([7404, 417, step]))
        expected = decide(reward, times, oracle, rule)
        clock = Schedule(len(times), limit, 417, step, rule)
        while clock.live.any():
            before = clock.live.copy()
            # A horizon finish need not produce an EOS event.
            clock.advance(before & (times == clock.tick + 1) & (times < limit))
            assert not (clock.live & ~before).any()
        observed, visible = clock.close()
        assert np.array_equal(visible, expected.observed)
        if arm != "uniform":
            assert np.array_equal(observed.early, oracle.early)
        assert np.array_equal(observed.planned, oracle.planned)
        assert np.array_equal(observed.audit, oracle.audit)
        assert np.array_equal(clock.spent.sum(1), expected.work)
        assert np.array_equal(clock.spent.max(1), expected.barrier)
        assert np.array_equal(clock.spent[visible], times[visible])
        masked = np.where(visible, reward, -1)
        assert np.array_equal(coefficients(masked, observed, rule), expected.weights)
        assert np.array_equal(
            clock.spent[~visible],
            np.minimum(
                times[~visible],
                np.broadcast_to((times * oracle.early).max(1, keepdims=True), times.shape)[
                    ~visible
                ],
            )
            if arm != "uniform"
            else np.zeros_like(times[~visible]),
        )


def test_advance_checks_the_lifecycle():
    clock = Schedule(1, 5, 8, 0, Rule("race"))
    with pytest.raises(ValueError, match="Unfinished"):
        clock.close()
    stop = np.zeros((1, 8), dtype=bool)
    stop[0, 4] = True
    clock.advance(stop)
    with pytest.raises(ValueError, match="Unexpected completion"):
        clock.advance(stop)
    assert clock.tick == 1
    clock.advance(~stop)
    clock.close()
    with pytest.raises(ValueError, match="already closed"):
        clock.advance(stop)
    with pytest.raises(ValueError, match="No live"):
        Schedule(1, 5, 8, 0, Rule("census"))
