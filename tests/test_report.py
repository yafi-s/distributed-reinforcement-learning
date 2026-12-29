import json
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import t

from hedge import report, study


def test_pairing_adjustment_and_strict_comparison():
    cfg = dict(tasks=["a", "b"], arms=["uniform", "race", "audit"], seeds=[1, 2, 3, 4])
    rows = []
    for task in cfg["tasks"]:
        for endpoint in ["steps", "work", "barrier"]:
            for arm in cfg["arms"]:
                for seed in cfg["seeds"]:
                    value = dict(uniform=seed / 8, race=seed / 8 + seed * 0.01, audit=0)[arm]
                    rows.append(
                        dict(
                            task=task,
                            endpoint=endpoint,
                            arm=arm,
                            seed=seed,
                            sampled=value,
                            greedy=value,
                            length=1,
                            work=0,
                            barrier=0,
                            step=0,
                        )
                    )
    np.random.default_rng(16).shuffle(rows)
    result = report.summary(cfg, rows)
    for c in result["contrasts_pp"]:
        if c["pair"] != "race-uniform":
            continue
        alpha = 0.05 / (6 if c["endpoint"] == "steps" else 1)
        half = t.ppf(1 - alpha / 2, 3) * np.std([1, 2, 3, 4], ddof=1) / 2
        assert c["mean"] == pytest.approx(2.5)
        assert c["upper"] == pytest.approx(2.5 + half)
        assert c["lower"] == pytest.approx(2.5 - half)
    with pytest.raises(ValueError, match="Incomplete"):
        report.summary(cfg, rows[1:])
    assert report.equivalent([{"x": 1.0}], [{"x": 1 + 1e-13}])
    assert not report.equivalent([{"x": 1.0}], [{"x": 1.01}])
    assert not report.equivalent({"x": 0}, {"x": False})


def test_full_report_and_corruption(tmp_path):
    cfg = json.loads(Path("configs/smoke.json").read_text())
    cfg.update(test_start=1, test=5, validation=6)
    del cfg["tasks"]["grid"]
    root = tmp_path / "runs"
    data = root / "data"
    data.mkdir(parents=True)
    for split in ("train", "valid", "test"):
        np.savez(
            data / f"arithmetic-{split}.npz",
            prompts=np.tile([1, 2, 4, 8, 16, 6], (6, 1)),
            level=np.array([2] * 6),
            demos=np.tile([2, 8, 0, -1, -1, -1], (6, 1)),
        )
    study.prepare_root(root, cfg)
    study.fit(root, cfg, "arithmetic", 42, cfg["arms"])
    study.score(root, cfg, "arithmetic", 42, cfg["arms"])
    folder = tmp_path / "archive"
    report.archive(root, folder)
    rows, stats = report.recompute(folder)
    report.dump(folder / "summary.json", stats)
    (folder / "scores.csv").write_text(report.table_csv(rows))
    assert report.verify(folder) == (rows, stats)
    assert len(rows) == 20
    assert {r["endpoint"] for r in rows if r["arm"] == "permuted"} == {"steps"}
    bundle = folder / "arithmetic-42.json.gz"
    raw = report.unpack(bundle)
    raw["race"]["fit"]["train.jsonl"] += " "
    with pytest.raises(ValueError, match="Log mismatch"):
        report.verify_seed(cfg, "arithmetic", 42, raw)
    changed = stats["means"][0]["greedy"]
    changed["mean"] += 0.01
    report.dump(folder / "summary.json", stats)
    with pytest.raises(ValueError, match="Summary differs"):
        report.verify(folder)
    with bundle.open("ab") as f:
        f.write(b"!")
    with pytest.raises(ValueError, match="Changed archive"):
        report.recompute(folder)
