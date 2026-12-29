import json
from pathlib import Path

import numpy as np
import pytest

from hedge import extension, report, study
from hedge.forecast import Forecast
from hedge.nested import Design, Fit, lottery
from hedge.wire import digest, dump, read, unpack


def test_four_fresh_arms_and_lossless_replay(tmp_path):
    raw = tmp_path / "training"
    data = raw / "data"
    data.mkdir(parents=True)
    for split in ("train", "valid", "test"):
        np.savez(
            data / f"grid-{split}.npz",
            prompts=np.tile([2, 0, 3, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 0], (20, 1)),
            level=np.full(20, 2),
            demos=np.tile([1, 1] + [-1] * 8, (20, 1)),
        )
    spec = read(Path("configs/smoke.json"))
    del spec["tasks"]["arithmetic"]
    spec["tasks"]["grid"]["warm"] = 2
    study.prepare_root(raw, spec)
    arms = spec["arms"]
    study.fit(raw, spec, "grid", 42, arms)
    study.score(raw, spec, "grid", 42, arms)
    base = tmp_path / "evidence"
    report.archive(raw, base / "study")
    original, _ = report.recompute(base / "study")
    cfg = read(Path("configs/extension.json"))
    cfg.update(test=[42], calibration=[])
    p = Fit(np.zeros((5, 5, 5)), cfg["ridge"], cfg["min_full_share"])
    (base / "extension").mkdir()
    dump(
        base / "extension/grid.json",
        dict(
            config=cfg,
            lottery=lottery().record(),
            nested=p.fixed().record(),
            allocation=p.optimize().record(),
        ),
    )
    extra = tmp_path / "extra"
    extension.run(raw, extra, base, cfg, 1)
    extension.archive(extra, base, cfg, spec)
    result = extension.summarize(base, cfg, original)
    assert len(result["records"]) == 3 and len(result["contrasts_pp"]) == 6
    prediction = read(Path("configs/forecast.json"))
    prediction.update(test=[42], calibration=[])
    (base / "forecast").mkdir()
    forecast = Forecast(np.array([[-0.1, 0], [-0.1, 0.4], [-0.1, 0.1], [-0.3, 0.15], [0, 0.09]]))
    dump(base / "forecast/grid.json", dict(config=prediction, forecast=forecast.record()))
    out = tmp_path / "forecast"
    extension.run(raw, out, base, prediction, 1)
    extension.archive(out, base, prediction, spec)
    last = extension.summarize(base, prediction, original, previous=result["records"])
    assert len(last["records"]) == 1
    assert sorted(r["pair"] for r in last["contrasts_pp"]) == [
        "forecast-audit",
        "forecast-lottery",
        "forecast-uniform",
    ]
    bad = [dict(r, count=[0] * 5) for r in result["records"]]
    with pytest.raises(ValueError, match="continuation"):
        extension.summarize(base, prediction, original, previous=bad)
    # Verify a row even if the archive checksum were updated after tampering.
    archive = base / "extension/training/grid-42.json.gz"
    files = unpack(archive)["nested"]
    details = json.loads(files["settings.json"])
    design = Design.from_record(read(base / "extension/grid.json")["nested"])
    steps = files["train.jsonl"].splitlines()
    steps[0] = json.dumps(dict(json.loads(steps[0]), work=1000))
    files["train.jsonl"] = "\n".join(steps) + "\n"
    hashes = json.loads(files["finished.json"])
    hashes["train.jsonl"] = digest(files["train.jsonl"])
    files["finished.json"] = json.dumps(hashes)
    with pytest.raises(ValueError, match="Selection"):
        extension._verify_arm(files, details, design)
