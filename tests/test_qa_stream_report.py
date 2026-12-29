"""Verify that the live evidence can be audited without unobserved rewards."""

from pathlib import Path

import numpy as np
import pytest

from hedge.qa import archive, stream_report, validate
from hedge.wire import read

RELEASE = Path("evidence/qa")
PRACTICE = RELEASE / "stream-check"
CFG = read(Path("configs/qa-stream-check.json"))


def test_checks_exact_live_rehearsal_and_stopping_times():
    stats = stream_report.verify(PRACTICE, RELEASE, smoke=True)
    assert stats["fits"] == 3 and stats["evaluation_answers"] == 560
    assert stats["questions"] == 16 and stats["frozen_answers"] == 80
    for name, item in stats["training"].items():
        assert item["completed"] + item["unlaunched"] + item["canceled"] == 192
        assert item["matched_labels"] == item["jointly_visible"] == item["visible"]
        assert item["matched_masks"] == 24
        if name == "uniform":
            assert item["unlaunched"] == item["visible"] == item["completed"] == 96
        else:
            assert item["unlaunched"] == 0 and item["canceled"] > 0
    a = stats["trajectories"]["audit"]["671"]
    assert a["first_charge"] == 2 and a["first_visible_outcome"] is None


@pytest.mark.parametrize("name", ("uniform", "race", "audit"))
def test_live_replay_rejects_fabricated_reward(name):
    raw = archive.arrays(PRACTICE / "train" / f"671-{name}.npz")
    validate.replay(raw, 671, name, CFG)
    index = np.flatnonzero(raw["rewards"] < 0)[0]
    raw["rewards"].flat[index] = 0
    with pytest.raises(ValueError):
        validate.replay(raw, 671, name, CFG)


def test_live_replay_rejects_extra_invisible_action():
    raw = archive.arrays(PRACTICE / "train/671-race.npz")
    done = np.unpackbits(raw["finished"][..., None], bitorder="little", axis=2)
    i, j, k = np.argwhere((done == 0) & (raw["lengths"] < CFG["limit"] - 1))[0]
    # Adjust totals too. The stopping rule must still detect this extra token.
    raw["lengths"][i, j, k] += 1
    raw["work"][i, j] += 1
    raw["barrier"][i, j] += 1
    with pytest.raises(ValueError, match="Unnecessary or missing"):
        validate.replay(raw, 671, "race", CFG)


def test_panel_reindexes_matched_questions_and_excludes_missing_partners():
    panel = archive.arrays(PRACTICE / "eval/panel.npz")
    panel.update(main=np.arange(30), regular=np.array([1, 2]), adversarial=np.array([30, 31]))
    sub = validate.restrict(panel, np.array([2, 3, 1, 30]))
    assert sub["main"].tolist() == [2, 0, 1]
    assert sub["regular"].tolist() == [2]
    assert sub["adversarial"].tolist() == [3]
    assert archive.shards(CFG, 143) == list(range(1, 142, 4))
    assert archive.shards({}, 143) == list(range(143))
    with pytest.raises(ValueError):
        archive.shards(dict(CFG, shard_stride=1), 143)
