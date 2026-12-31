"""Direct simulation independently checks the pooled pricing calculation."""

from itertools import combinations

import numpy as np
import pytest

from scripts.qa_cost import break_even, recorded, sensitivity


def test_prices_match_ticket_by_ticket_simulation():
    pools = [
        [1, 1, 1, 1, 1, 1, 1, 1],
        [20, 1, 20, 1, 1, 20, 1, 20],
        [5, 10, 5, 10, 3, 10, 6, 2],
        [8, 2, 7, 7, 9, 7, 3, 5],
    ]
    expected = np.zeros((101, 2, 3), dtype=int)
    totals = np.zeros(3, dtype=int)
    for pool in pools:
        # Advance every running ticket until four finish. With a tied finish
        # take the last IDs first to exercise a different tie convention.
        spent = [0] * 8
        finished = []
        while len(finished) < 4:
            for i in reversed(range(8)):
                if spent[i] < pool[i]:
                    spent[i] += 1
                    if spent[i] == pool[i]:
                        finished.append(i)
        kept = sum(spent[i] for i in finished[:4])
        discarded = sum(spent) - kept
        for plan in combinations(pool, 4):
            totals += [sum(plan), kept, discarded]
            assert max(spent) <= max(plan)
            tied = int(max(spent) == max(plan))
            for price in range(101):
                delta = kept * 100 + price * discarded - sum(plan) * 100
                expected[price, tied, 1 + (delta > 0) - (delta < 0)] += 1

    result = sensitivity(np.array(pools, dtype=np.uint8))
    assert result["cells"] == expected.tolist()
    assert [result[k] for k in ("preselect", "retained", "discarded")] == totals.tolist()
    # A pooled price threshold is a ratio of totals, never a mean of ratios.
    assert break_even(result) == pytest.approx((totals[0] - totals[1]) / totals[2])


def test_all_simultaneous_finishes_are_charged_until_decision():
    result = sensitivity(np.full((1, 8), 20, dtype=np.uint8))
    assert result["cells"][0] == [[0, 0, 0], [0, 70, 0]]
    assert result["cells"][1:] == [[[0, 0, 0], [0, 0, 70]]] * 100
    assert break_even(result) == 0


@pytest.mark.parametrize(
    "bad", [np.zeros((0, 8), int), np.ones((1, 4), int), np.ones((1, 8)), [[0] * 8], [[21] * 8]]
)
def test_impossible_answer_lengths_rejected(bad):
    with pytest.raises(ValueError, match="integer lengths"):
        sensitivity(np.asarray(bad))


def test_published_cost_table_and_threshold():
    r = recorded()
    assert r["pools"] == 30_720 and r["plans"] == 70
    assert r["comparisons"] == 2_150_400
    assert r["cells"][100] == [[49_412, 10_570, 569_976], [0, 0, 1_520_442]]
    assert (r["preselect"], r["retained"], r["discarded"]) == (45_133_515, 39_552_240, 43_145_200)
    assert break_even(r) == pytest.approx(0.12936027646180803)
    counts = np.array(r["cells"])
    assert (counts[:, 0].sum(axis=1) == 629_958).all()
    assert (counts.sum(axis=(1, 2)) == r["comparisons"]).all()
    assert (np.diff(counts[:, :, 0], axis=0) <= 0).all()
    assert (np.diff(counts[:, :, 2], axis=0) >= 0).all()
