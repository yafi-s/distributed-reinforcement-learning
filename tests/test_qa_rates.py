"""Isolate rate effects using paired differences on new training tapes."""

from pathlib import Path

import numpy as np
import pytest

from hedge.qa import archive, rates, stats
from hedge.wire import read
from scripts.qa_kit import weight_file


def test_rates_hold_every_nonrate_parameter_fixed():
    a, b = [rates.configuration(Path("configs"), name) for name in rates.RATES]
    assert a == dict(b, lr=0.003)
    assert b["lr"] == 0.001
    old = read(Path("configs/qa-stream.json"))
    assert not set(a["seeds"]) & set(old["seeds"])
    assert not set(archive.shards(a, 143)) & set(archive.shards(old, 143))
    for path, tag in [
        ("rates/chosen/x.npz", "rates/chosen"),
        ("stream/x.npz", "stream"),
        ("rates/lower/x.npz", "rates/lower"),
        ("x.npz", ""),
    ]:
        assert (
            weight_file(Path("run/adapters"), Path("run/stream/adapters"), path)
            == Path("run") / tag / "adapters/x.npz"
        )


def test_rate_interaction_preserves_pairing_and_effect_direction():
    records = []
    seeds = [11, 12, 13, 14]
    for budget, sign in [("steps", 1), ("work", -1)]:
        for rate in rates.RATES.values():
            for i, seed in enumerate(seeds):
                for arm in rates.ARMS:
                    gap = (i + (3 if rate == 0.003 else 1)) * sign
                    records.append(
                        dict(
                            seed=seed,
                            rate=rate,
                            budget=budget,
                            arm=arm,
                            updates=192,
                            tokens=10000,
                            em=40 + seed + gap * (arm == "race"),
                        )
                    )
    np.random.default_rng(8).shuffle(records)
    _, rows = rates.paired(records, seeds)
    assert [row["paired"]["mean"] for row in rows] == [4.5, 2.5, 2, -4.5, -2.5, -2]
    assert rows[0]["paired"] == stats.interval([3, 4, 5, 6], comparisons=6)
    assert rows[2]["paired"]["low"] == rows[2]["paired"]["high"] == 2
    with pytest.raises(ValueError, match="Incomplete"):
        rates.paired(records[:-1], seeds)
    with pytest.raises(ValueError, match="duplicated"):
        rates.paired([*records, records[5]], seeds)


def test_first_update_anchor_checks_only_preoptimizer_measurements():
    names = ["actions", "lengths", "observed", "rewards", "coefficients", "logp", "work", "model"]
    entry = {k: np.array([str(i), "x"]) for i, k in enumerate(names)}
    initial = rates.first_update({(721, "race"): entry})
    entry["model"][0] = "y"
    entry["actions"][1] = "z"
    assert rates.first_update({(721, "race"): entry}) == initial
    entry["actions"][0] = "z"
    assert rates.first_update({(721, "race"): entry}) != initial


def test_rate_panel_drops_greedy_and_out_of_panel_rows():
    cfg = dict(seeds=[721], arms=list(rates.ARMS), lr=0.001)
    keys = [archive.key(721, a, b) for a, b in archive.endpoints(cfg["arms"])]
    rows = {"order": ["base", *keys]}
    panel = {"main": np.array([0, 2])}
    flags = np.full((5, 3, 5), 3, np.uint8)
    flags[:, [0, 2], 1:] = 0
    flags[1, 0, 1] = 3
    trace = {(721, a): dict(work=np.array([[20, 30], [5, 2]])) for a in cfg["arms"]}
    models = {k: dict(step=1 if k.endswith("work") else 2) for k in keys}
    result = rates.extract(cfg, panel, trace, models, rows, dict(flags=flags))
    assert result[0]["hits"] == 1 and result[0]["samples"] == 8 and result[0]["em"] == 12.5
    assert [r["hits"] for r in result[1:]] == [0, 0, 0]
    assert [r["tokens"] for r in result] == [57, 50, 57, 50]


def test_extracted_adapter_kit_checks_contents_and_tensor_hashes(tmp_path):
    import shutil

    from scripts import qa_kit

    name = "701-race-steps.npz"
    for key, path in qa_kit.NOTES.items():
        shutil.copyfile(path, tmp_path / key)
    shutil.copyfile(qa_kit.EXAMPLES / name, tmp_path / name)
    fit = read(Path("evidence/qa/train/701-race.json"))
    models = {name: fit["checkpoints"]["steps"]}
    qa_kit.inspect(tmp_path, models)
    with pytest.raises(ValueError, match="values differ"):
        qa_kit.inspect(tmp_path, {name: dict(models[name], model="0" * 64)})
    (tmp_path / name).write_bytes(b"changed")
    with pytest.raises(ValueError, match="bytes differ"):
        qa_kit.inspect(tmp_path, models)
    (tmp_path / name).unlink()
    with pytest.raises(ValueError, match="Different kit contents"):
        qa_kit.inspect(tmp_path, models)
