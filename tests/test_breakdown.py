import pytest

from hedge.breakdown import _collapse, _stability
from hedge.reproduce import _numeric


def test_strata_weight_examples_not_levels():
    x = {"by_level": {"2": [0, 1], "3": [1, 2], "4": [0, 1], "5": [20, 20]}}
    report = _collapse(x)
    assert report["4+"] == dict(total=21, success=20 / 21)
    assert report["3"]["success"] == 0.5


def test_stability_pairs_and_leave_one_out():
    cfg = dict(tasks=["toy"], arms=["uniform", "race", "audit"], seeds=[7, 2, 3])
    scores = {"uniform": [0.4, 0.3, 0.2], "race": [0.45, 0.25, 0.2], "audit": [0.35, 0.32, 0.25]}
    rows = [
        dict(seed=s, arm=a, sampled=scores[a][i], task="toy", endpoint="steps")
        for a in cfg["arms"]
        for i, s in enumerate(cfg["seeds"])
    ]
    result = _stability(cfg, rows)[0]
    assert result["positive"] == result["negative"] == result["tied"] == 1
    assert result["leave_one_out_pp"] == pytest.approx([-2.5, 2.5])
    assert result["median_pp"] == 0


def test_reproduction_omits_only_timers():
    assert _numeric('{"train_s":8,"step":1,"work":50}\n{"step":2,"train_seconds":1,"norm":4}') == [
        dict(step=1, work=50),
        dict(step=2, norm=4),
    ]
