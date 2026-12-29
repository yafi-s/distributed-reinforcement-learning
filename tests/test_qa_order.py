"""The order check must avoid confounding which name comes first with the gold label."""

from collections import Counter
from pathlib import Path

import pytest

from hedge.qa import order
from hedge.wire import read

RECIPE = read(Path("configs/qa-order.json"))
ROWS = list(order.trials(RECIPE))


def test_full_order_design_is_paired_and_balanced():
    assert len(ROWS) == len({(r.question, r.passage) for r in ROWS}) == 576
    cfg = read(Path("configs/qa.json"))
    seeds, roster = order.settings(cfg, RECIPE)
    assert len(roster) == 58 and 701 not in seeds
    for task in order.TASKS:
        for kind in (x["kind"] for x in RECIPE["domains"]):
            sample = [r for r in ROWS if r.task == task and r.domain == kind]
            assert len(sample) == 72
            for attribute in ("first", "last"):
                assert set(Counter((r.target, getattr(r, attribute)) for r in sample).values()) == {
                    8
                }
            for i in range(0, len(sample), 6):
                block = sample[i : i + 6]
                assert len({(r.target, r.question) for r in block}) == 1
                assert len({tuple(sorted(r.passage.rstrip(".").split(". "))) for r in block}) == 1
    for i in range(0, len(ROWS), 12):
        for a, b in zip(ROWS[i : i + 6], ROWS[i + 6 : i + 12], strict=True):
            assert a.passage == b.passage and a.target == b.target and a.task != b.task


def test_order_scores_distinguish_answer_and_position_shortcuts():
    def measure(fn):
        return order.metrics(ROWS, [fn(r) for r in ROWS])

    first = measure(lambda r: r.names[r.first])
    constant = measure(lambda r: r.names[0])
    good = measure(lambda r: f"The {r.names[r.target]} {r.domain}.")
    unrecognized = measure(lambda r: "unknown")
    for task in order.TASKS:
        assert first[task]["first"] == 100 and first[task]["all_correct"] == 0
        assert first[task]["correct"] == pytest.approx(100 / 3)
        assert constant[task]["first"] == pytest.approx(100 / 3)
        assert constant[task]["all_correct"] == pytest.approx(100 / 3)
        assert good[task]["all_correct"] == good[task]["correct"] == 100
        assert good[task]["all_assignments"] == 100
        assert constant[task]["all_assignments"] == first[task]["all_assignments"] == 0
        assert good[task]["target_first"] == good[task]["target_last"] == 100
        assert unrecognized[task]["unknown"] == 100 and unrecognized[task]["correct"] == 0
    with pytest.raises(ValueError):
        order.metrics(ROWS, ["Willow"] * 50)
