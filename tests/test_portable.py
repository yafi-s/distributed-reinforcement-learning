from zipfile import ZipFile

import numpy as np
import pytest

from examples.inspect_group import compare, describe, prompt_for
from hedge.model import Policy, Shape, configure
from hedge.tasks import Arithmetic, Grid
from hedge.wire import sha
from scripts.checkpoints import Artifact, build, verify_directory, verify_zip


def test_arithmetic_and_route_rendering():
    data = prompt_for("arithmetic", [7, 4, 2, 5, 9], 20)
    assert data == [2, 4, 5, 7, 9, 20]
    assert describe("arithmetic", data, [2, 9, 10, 0]) == "(4+7)+9 = 20"
    assert describe("grid", prompt_for("grid"), [1, 2, 2, 3]) == "ESSW"
    with pytest.raises(ValueError):
        prompt_for("arithmetic", [1, 1, 2, 3, 4], 7)
    with pytest.raises(ValueError):
        prompt_for("grid", board="S##./..G./..G./....")


@pytest.mark.parametrize("env", [Arithmetic(), Grid()])
def test_diagnostic_exposes_actual_samples_and_mean_weights(env):
    configure(312)
    model = Policy(env, Shape(24, 1, 2)).eval()
    prompt = prompt_for(env.name)
    row = compare(model, prompt, 34, 0.33, -0.3)
    assert row == compare(model, prompt, 34, 0.33, -0.3)
    assert len(row["samples"]) == 8
    assert row["max_error"] < 1e-12
    for line in row["samples"]:
        assert len(line["actions"]) == line["length"]
    costs = row["policies"]
    assert costs["census"]["tokens"] == sum(x["length"] for x in row["samples"])
    assert costs["race"]["tokens"] <= costs["audit"]["tokens"] <= costs["census"]["tokens"]
    assert costs["race"]["barrier"] <= costs["uniform"]["barrier"]
    for result in costs.values():
        assert np.isclose(sum(result["weights"]), 0)


def test_checkpoint_archive_round_trip(tmp_path):
    f = tmp_path / "model.npz"
    np.savez(f, weights=np.arange(8))
    files = {f.name: Artifact(sha(f), f)}
    first = tmp_path / "first.zip"
    second = tmp_path / "second.zip"
    build(files, first)
    build(files, second)
    assert sha(first) == sha(second)
    verify_directory(files, tmp_path)
    with pytest.raises(ValueError, match="new output"):
        build(files, first)
    with ZipFile(first, "a") as z:
        z.writestr("unexpected", "extra")
    with pytest.raises(ValueError, match="Different"):
        verify_zip(files, first)
    f.write_bytes(b"bad")
    with pytest.raises(ValueError, match="Changed"):
        build(files, tmp_path / "bad.zip")
    assert not (tmp_path / "bad.zip").exists()


def test_full_inventory_covers_every_scored_checkpoint():
    from scripts.checkpoints import inventory
    from scripts.results import DATA, ROOT
    from scripts.weights import check_catalog, identity, parts

    paths = [ROOT / "runs" / key for key in ["main", "extension", "forecast"]]
    all_scored = inventory(DATA, *paths, complete=True)
    sample = inventory(DATA, *paths)
    assert len(sample) == 67
    assert all(item == all_scored[name] for name, item in sample.items())
    groups = parts(all_scored)
    assert len(groups["inputs"]) == 7
    assert sorted(len(g) for n, g in groups.items() if n != "inputs") == [100] * 4 + [120] * 4
    assert len({x.digest for x in all_scored.values()}) == 887
    assert not any("permuted/cap-" in k for k in all_scored)
    report = {
        n: dict(content=identity(g), bytes=7, sha256="a" * 64, rescored=identity(g)["policies"])
        for n, g in groups.items()
    }
    check_catalog(groups, report)
    report["grid-101-105"]["rescored"] -= 1
    with pytest.raises(ValueError, match="grid-101-105"):
        check_catalog(groups, report)


def test_shards_detect_damaged_and_unrelated_members(tmp_path):
    from scripts import weights

    f = tmp_path / "source"
    f.write_bytes(b"example")
    group = {"arithmetic/101/warm/step-1800.npz": Artifact(sha(f), f)}
    a = tmp_path / "set.zip"
    weights.build(a, group)
    dest = tmp_path / "out"
    weights.verify(a, group, dest)
    assert (dest / next(iter(group))).read_bytes() == b"example"
    with pytest.raises(ValueError, match="fresh"):
        weights.build(a, group)
    with pytest.raises(ValueError, match="Different bytes"):
        weights.verify(a, {k: Artifact("b" * 64, f) for k in group})
    with ZipFile(a, "a") as archive:
        archive.writestr("different", "bad")
    with pytest.raises(ValueError, match="inventory"):
        weights.verify(a, group)
    with pytest.raises(ValueError, match="path"):
        weights.parts({"../invalid": Artifact(sha(f), f)})
