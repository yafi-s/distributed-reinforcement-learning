import itertools
import json
from collections import Counter
from pathlib import Path

import pytest

from hedge.bench import ARMS
from hedge.wall import _audit_run, schedule, settings, slow
from hedge.wire import read, unpack

ROOT = Path(__file__).resolve().parents[1]


def test_balanced_order():
    cfg = read(ROOT / "configs/wall.json")
    assignments = list(schedule(cfg))
    assert assignments == list(schedule(cfg))
    assert set(assignments) == set(itertools.product(cfg["tasks"], cfg["seeds"], ARMS))
    for task in cfg["tasks"]:
        for i in range(0, len(cfg["seeds"]), 4):
            seeds = cfg["seeds"][i : i + 4]
            orders = [
                [arm for name, s, arm in assignments if (task, seed) == (name, s)] for seed in seeds
            ]
            assert all(set(column) == set(ARMS) for column in zip(*orders, strict=True))
            adjacent = Counter(pair for row in orders for pair in itertools.pairwise(row))
            assert adjacent == Counter(itertools.permutations(ARMS, 2))


def _fixture():
    # Use two real traces and a synthetic clock to exercise a boundary event.
    bundle = unpack(ROOT / "evidence/live/grid-101-uniform.json.gz")
    cfg = read(ROOT / "configs/wall.json")
    cfg.update(train_seed_offset=40000, test=512, samples=1, seconds=100, stall_probability=0)
    spec = settings(cfg, "grid", 101, "uniform", 8e-5, dict(delay=18000, stall=1500))
    rows = []
    for i, entry in enumerate(bundle["steps"][:2]):
        row = json.loads(entry)
        row.update(elapsed_ns=(i + 1) * spec["budget_ns"], state=row["state_sha256"])
        rows.append(row)
    result = json.loads(bundle["result"])
    result.update(step=1, state=rows[0]["state"])
    return dict(rows=rows, result=result), cfg, spec


def test_budget_includes_equality_but_not_the_crossing_step():
    record, cfg, spec = _fixture()
    row = _audit_run(record, cfg, spec)
    assert row["steps"] == 1 and row["slack_ms"] == 0 and row["overrun_ms"] == 100000
    assert row["tokens"] == sum(g["observed_tokens"] for g in record["rows"][0]["groups"])
    record["rows"][0]["elapsed_ns"] += 1
    with pytest.raises(ValueError, match="step boundary"):
        _audit_run(record, cfg, spec)


def test_cost_and_timing_tampering():
    record, cfg, spec = _fixture()
    record["result"]["state"] = record["rows"][1]["state"]
    with pytest.raises(ValueError, match="wrong checkpoint"):
        _audit_run(record, cfg, spec)
    record, cfg, spec = _fixture()
    record["rows"][0]["groups"][0]["events"][0]["pause_us"] = 999
    with pytest.raises(ValueError, match="treatment"):
        _audit_run(record, cfg, spec)


def test_delayed_sends_are_the_same_in_memory_and_after_json():
    record, cfg, spec = _fixture()
    spec["probability"] = 1.0
    n = 0
    for i, row in enumerate(record["rows"]):
        for j, group in enumerate(row["groups"]):
            slot = slow(spec["seed"], i, j, spec["probability"])
            for event in group["events"]:
                event["id"] = tuple(event["id"])
                if event["event"] == "send" and event["id"][2:4] == (slot, 0):
                    event["pause_us"] = spec["stall_us"]
                    n += 1
    assert n > 0
    archived = json.loads(json.dumps(record))
    assert _audit_run(record, cfg, spec) == _audit_run(archived, cfg, spec)


def test_replay_includes_overrun_but_exports_previous_model(tmp_path):
    """Turn two archived groups of prompts into a small, deterministic clock fixture."""
    import numpy as np

    from hedge.decode import evaluate, replay
    from hedge.model import configure
    from hedge.records import load_policy
    from hedge.tasks import load
    from hedge.train import optimizer, update
    from hedge.wall import _state_hash
    from hedge.wall_replay import check_receipts, receipt, repeat
    from hedge.wire import dump, pack, sha

    record, cfg, spec = _fixture()
    cfg.update(test_start=0, test=8, samples=2)
    configure(spec["seed"])
    checkpoint = ROOT / "examples/grid-101.npz"
    model = load_policy(checkpoint)
    opt = optimizer(model, spec["lr"])
    # Make a small replay-only prompt table at the deterministic minibatch offsets.
    observed = np.array([[g["prompt"] for g in r["groups"]] for r in record["rows"]])
    train = np.tile(observed[0, 0], (1024, 1))
    for i, prompts in enumerate(observed):
        idx = np.random.default_rng([spec["seed"], i, 822]).integers(len(train), size=spec["batch"])
        train[idx] = prompts
    data = tmp_path / "data"
    data.mkdir()
    inputs = {}
    for name, x in (("train", train), ("test", observed[0])):
        file = data / f"grid-{name}.npz"
        np.savez(file, prompts=x, demos=np.zeros((len(x), 1)), level=np.ones(len(x), int))
        inputs[name] = sha(file)
    record["metadata"] = dict(settings=spec, initial=sha(checkpoint), data=inputs)
    for i, row in enumerate(record["rows"]):
        # Use the rectangular single-process trainer to construct a reference.
        x = np.repeat(observed[i], 4, axis=0)
        actions = np.concatenate([g["actions"] for g in row["groups"]])
        weights = np.stack([g["weights"] for g in row["groups"]])
        row["grad_norm"] = update(model, opt, x, replay(model.task, x, actions), weights)
        row["state"] = _state_hash(model.state_dict())
        if i == 0:
            test = load(data, model.task, "test")
            record["result"] = dict(
                step=1,
                state=row["state"],
                greedy=evaluate(model, test),
                sampled=evaluate(model, test, samples=2, seed=spec["eval_seed"]),
            )
    assert record["rows"][0]["state"] != record["rows"][1]["state"]
    output = tmp_path / "chosen.npz"
    repeat(tmp_path, record, cfg, checkpoint, output)
    assert _state_hash(load_policy(output).state_dict()) == record["result"]["state"]
    file = "trial.json.gz"
    h = pack(tmp_path / file, record)
    dump(tmp_path / "index.json", {file: h})
    dump(tmp_path / "replay.json", {file: receipt(record, h)})
    assert check_receipts(tmp_path) == dict(states=2, accepted=64, samples=24)
    # A plausible but false claim about the out-of-budget update must fail too.
    record["rows"][1]["state"] = "0" * 64
    with pytest.raises(ValueError, match="Different policy after update 2"):
        repeat(tmp_path, record, cfg, checkpoint)
    with pytest.raises(ValueError, match="Different replay record"):
        dump(tmp_path / "replay.json", {file: receipt(record, h)})
        check_receipts(tmp_path)


def test_export_refuses_missing_and_inconsistent_receipts_before_replay(tmp_path):
    from hedge.wall_replay import receipt, run
    from hedge.wire import dump, pack

    cell = ("grid", 101, "uniform")
    output = tmp_path / "chosen.npz"
    record, cfg, spec = _fixture()
    cfg["test_seed_offset"] = spec["eval_seed"] - 101
    record["metadata"] = {"settings": spec}
    file = "grid-101-uniform.json.gz"
    h = pack(tmp_path / file, record)
    dump(tmp_path / "config.json", cfg)
    dump(tmp_path / "study.json", {"tasks": {"grid": {"lr": spec["lr"], "warm": 300}}})
    dump(tmp_path / "index.json", {file: h})
    with pytest.raises(ValueError, match="Missing replay.json"):
        run(tmp_path, tmp_path, cell=cell, export=output)
    stale = receipt(record, h)
    stale["states"] -= 1
    dump(tmp_path / "replay.json", {file: stale})
    with pytest.raises(ValueError, match="Reproduction mismatch"):
        run(tmp_path, tmp_path, cell=cell, export=output)
    assert not output.exists()
    output.write_bytes(b"existing")
    with pytest.raises(ValueError, match="Refusing to replace"):
        run(tmp_path, tmp_path, cell=cell, export=output)
    assert output.read_bytes() == b"existing"
