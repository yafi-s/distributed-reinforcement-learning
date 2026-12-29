"""Independent finite-population replay and integrity checks on artificial records."""

import itertools

import numpy as np
import pytest

from hedge.qa import archive, design, validate


def record(arm, seed=741):
    rng = np.random.default_rng(73)
    shape = (6, 8, 8)
    # Many ties and one all-tied update ensure the two order implementations agree.
    lengths = rng.integers(2, 7, shape, dtype=np.uint8)
    lengths[2] = 3
    flags = rng.integers(0, 2, shape, dtype=np.uint8) * np.uint8(35)
    y = flags & 1
    choices = [design.decision(seed, i, arm, lengths[i], y[i]) for i in range(len(y))]
    logp = -rng.random(shape).astype(np.float32)
    coeff = np.stack([z.weights for z in choices]).astype(np.float32)
    work = np.stack([z.work for z in choices])
    delay = np.stack([z.barrier for z in choices])
    if arm == "permuted":
        work[:] = -1
        delay[:] = -1
    logs = dict(
        lengths=lengths,
        flags=flags,
        logp=logp,
        coefficients=coeff,
        loss=-(logp * coeff).sum((1, 2)) / 8,
        observed=np.packbits([z.observed for z in choices], axis=2, bitorder="little")[:, :, 0],
        work=work,
        barrier=delay,
        nodes=lengths.sum((1, 2)),
        norm=np.ones(6),
        actions=np.array(["a" * 64] * 6),
        model=np.array(["b" * 64] * 6),
    )
    return logs, dict(updates=6, batch=8, limit=6, work_cap=int(work[:2].sum()))


@pytest.mark.parametrize("arm", ["uniform", "race", "audit", "permuted", "census"])
def test_replay_cap_includes_exact_hit_and_excludes_overrun(arm):
    logs, cfg = record(arm)
    step = validate.replay(logs, 741, arm, cfg)
    if arm == "permuted":
        assert step is None
    else:
        assert step == 2
        for limit, want in ((0, 0), (cfg["work_cap"] - 1, 1), (10**6, 6)):
            assert validate.replay(logs, 741, arm, dict(cfg, work_cap=limit)) == want


@pytest.mark.parametrize(
    "field", ["observed", "work", "barrier", "nodes", "coefficients", "loss", "logp", "flags"]
)
def test_replay_catches_corruption(field):
    logs, cfg = record("audit")
    change = dict(logp=10.0, flags=1, nodes=10000)
    logs[field].flat[0] = change.get(field, logs[field].flat[0] + 1)
    with pytest.raises(ValueError):
        validate.replay(logs, 741, "audit", cfg)


def test_oracle_never_uses_missing_outcome():
    rewards = np.array(list(itertools.product((0, 1), repeat=8)), dtype=float)
    chosen = np.broadcast_to(np.arange(8) < 4, rewards.shape)
    planned = np.broadcast_to(np.arange(8) % 2 == 0, rewards.shape)
    coin = np.arange(len(rewards)) % 2 == 0
    observed, coeff = validate.enumerate_rule("audit", chosen, planned, coin, rewards)
    flipped = np.where(observed, rewards, 1 - rewards)
    _, repeat = validate.enumerate_rule("audit", chosen, planned, coin, flipped)
    np.testing.assert_allclose(coeff, repeat)
    np.testing.assert_allclose(coeff.sum(1), 0, atol=1e-14)


def test_numeric_archive_roundtrip_and_rejects_pickled_data(tmp_path):
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    arr = {"x": np.arange(6, dtype=np.int32)}
    assert archive.array_file(a, arr) == archive.array_file(b, arr)
    assert np.array_equal(archive.arrays(a)["x"], arr["x"])
    np.savez(a, x=np.array([None], dtype=object))
    with pytest.raises(ValueError):
        archive.arrays(a)


def test_biodiversity_rehearsal_preserves_charged_prefixes():
    from pathlib import Path

    from hedge.qa import report
    from hedge.wire import read

    folder = Path("evidence/qa")
    cfg = read(Path("configs/qa-check.json"))
    bank = read(folder / "pilot/index.json")
    traces, models, index, panel, arrays = report.records_only(folder / "check", cfg, bank, False)
    assert len(models) == 9 and arrays["flags"].size == 1600
    u, r = traces[671, "uniform"], traces[671, "race"]
    item = (0, 1)
    assert u["work"][item] == 20 and r["work"][item] == 35
    assert u["barrier"][item] == 10 and r["barrier"][item] == 5
    assert np.count_nonzero(u["coefficients"][item]) == 4
    assert not r["coefficients"][item].any()
    replay, transitions = report.replay_pools(
        {k: v[item] for k, v in u.items() if k in ("flags", "lengths")}
    )
    # Of 70 plans, 65 finish at 10, four at 6, and one at 5.
    assert replay[0] == pytest.approx([3 / 8, 65 / 70, 679 / 70, 25.5])
    np.testing.assert_allclose(replay[1], [0.0, 0.0, 5.0, 35.0])
    np.testing.assert_allclose(transitions, [65 / 70, 0.0, 0.0], atol=1e-12)


def test_enrollment_check_needs_no_predictions_and_rejects_swapped_roster(tmp_path):
    import shutil
    from pathlib import Path

    from hedge.wire import read

    folder = Path("evidence/qa")
    cfg = read(Path("configs/qa-check.json"))
    bank = read(folder / "pilot/index.json")
    _, models = validate.training(folder / "check", cfg, bank)
    (tmp_path / "eval").mkdir()
    for name in ["index.json", "panel.npz"]:
        shutil.copyfile(folder / "check/eval" / name, tmp_path / "eval" / name)
    index, panel = validate.roster(tmp_path, cfg, bank, models)
    assert len(panel["question"]) == 32 and index["shards"] == 2
    with pytest.raises(ValueError, match="model roster"):
        validate.roster(tmp_path, cfg, bank, dict(reversed(list(models.items()))))
    with pytest.raises(FileNotFoundError):
        validate.evaluation(tmp_path, cfg, bank, models)


def test_independent_seed_rosters_include_overlap_without_within_seed_repeats():
    from pathlib import Path

    from hedge.qa import enrollment
    from hedge.wire import read

    cfg = read(Path("configs/qa.json"))
    bank = read(Path("evidence/qa/pilot/index.json"))
    record = read(Path("evidence/qa/enrollment.json"))
    indices = enrollment.training_rows(cfg, bank)
    assert all(len(set(v)) == 1536 for v in indices.values())
    assert len(set(record["training"].values())) == 20
    shared = enrollment.overlap(indices)
    assert shared == record["overlap"]
    assert sum(shared["frequencies"]) == shared["questions"] == 25638
    assert sum(k * v for k, v in enumerate(shared["frequencies"], 1)) == 30720
    assert shared["min_shared"] == 20 and shared["max_shared"] == 44
