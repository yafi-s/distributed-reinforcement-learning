import json
from pathlib import Path

import numpy as np
import pytest

from hedge import study


def test_cap_and_atomic_rerun(tmp_path):
    # A deterministic tiny train, evaluation and restart. The same fixtures
    # are intentional here to test the mechanics without generating a dataset.
    data = tmp_path / "data"
    data.mkdir()
    for split in ("train", "valid", "test"):
        np.savez(
            data / f"arithmetic-{split}.npz",
            prompts=np.tile([1, 2, 4, 8, 16, 6], (6, 1)),
            level=np.array([2] * 6),
            demos=np.tile([2, 8, 0, -1, -1, -1], (6, 1)),
        )
    cfg = json.loads(Path("configs/smoke.json").read_text())
    cfg.update(test_start=1, test=5, validation=6)
    cfg["tasks"].pop("grid")
    study.prepare_root(tmp_path, cfg)
    study.fit(tmp_path, cfg, "arithmetic", 42, ["audit"])
    study.score(tmp_path, cfg, "arithmetic", 42, ["audit"])
    out = tmp_path / "arithmetic/42/audit"
    assert study.complete(out)
    record = (out / "finished.json").read_text()
    study.fit(tmp_path, cfg, "arithmetic", 42, ["audit"])
    assert record == (out / "finished.json").read_text()
    for cap in ["work", "barrier"]:
        report = json.loads((out / f"cap-{cap}.json").read_text())
        assert report["before"][cap] <= report["limit"] < report["after"][cap]
    (out / "config.json").write_text("corrupted")
    with pytest.raises(RuntimeError):
        study.fit(tmp_path, cfg, "arithmetic", 42, ["audit"])
