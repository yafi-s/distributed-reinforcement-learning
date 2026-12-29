"""Independent grammar, question assignment, wording pairs and archive protection."""

import itertools
from zipfile import ZipFile

import numpy as np
import pytest
import torch

from hedge import number_controls as controls
from hedge.number_train import project, sample
from hedge.wire import dump, read, sha
from scripts.numbers import pack, verify


def test_numpy_full_distributions_match_autodiff_readout():
    rng = np.random.default_rng(914)
    z = rng.standard_normal((17, 10, 1024))
    head = rng.standard_normal((11, 1024)) / 13
    gamma = rng.normal(1, 0.5, 1024)
    a, b, logp = project(*(torch.from_numpy(t) for t in (z, gamma, head)))
    p, greedy = controls.distribution(controls.logits(z, head, gamma))
    np.testing.assert_allclose(p, logp.exp().numpy(), atol=1e-13, rtol=0)

    # Choose the midpoint of the most likely token's CDF bin at each step.
    def middle(prob):
        row = prob.exp().numpy()
        mid = row.cumsum(-1) - row / 2
        return np.take_along_axis(mid, row.argmax(-1, keepdims=True), -1)

    first = a.argmax(-1).numpy()
    draws = np.stack([middle(a), middle(b[np.arange(len(z)), first - 1])], -1)
    assert np.array_equal(greedy, sample(a, b, draws)[:, 0])


def test_controls_and_question_permutations(tmp_path):
    # Tie for mode resolves to the lower integer, including label zero.
    train, target = [0, 51, 51, 0, 1], [51, 51, 0, 1, 1]
    rng = np.random.default_rng(207)
    base = rng.dirichlet(np.ones(100), len(target))
    path = tmp_path / "initial.npz"
    dump(tmp_path / "config.json", dict(rates={}))
    dump(
        tmp_path / "inputs.json",
        dict(rows=dict(train=dict(targets=train), test=dict(targets=target))),
    )
    correct = base[np.arange(len(target)), target]
    np.savez(path, correct=correct, short=base[:, :10].sum(1))
    np.savez(
        tmp_path / "marginals.npz",
        initial=base,
        mean=base.mean(0)[None],
        errors=[0],
        hashes=[sha(path)],
    )
    res = controls.summarize(tmp_path)
    refs = res["references"]
    assert refs["mode"] == 0 and refs["mode_success"] == 0.2
    assert refs["training_frequency"] == pytest.approx(np.equal.outer(train, target).mean())
    m = res["comparisons"]["initial"]
    shuffled = [
        base[np.arange(len(target)), perm].mean() for perm in itertools.permutations(target)
    ]
    assert m["permuted"] == pytest.approx(np.mean(shuffled))
    assert m["lift"] == pytest.approx(correct.mean() - np.mean(shuffled))
    assert m["ends"] == pytest.approx(base[:, [0, 99]].sum(1).mean())
    np.savez(path, correct=correct + 0.001)
    with pytest.raises(ValueError, match="Changed"):
        controls.summarize(tmp_path)


def test_wording_differences_preserve_seed_pairs_and_instruction(tmp_path):
    papers = {"numbers": "0 to 99", "words": "zero to ninety-nine"}
    for label, text in papers.items():
        folder = tmp_path / label
        folder.mkdir()
        config = dict(instruction="from " + text, seeds=[601, 602, 603], rates={"low": 0.005})
        info = dict(
            config=config,
            rows=dict(test=dict(targets=[0, 2, 99])),
            sources={},
            vocab=[],
            threads=1,
            batch=2,
            transformers="a",
            torch="b",
            arrays=dict(head="h", gamma="g"),
        )
        dump(folder / "inputs.json", info)
        records = []
        changed = label == "words"
        initial = np.eye(3, 100)
        if changed:
            initial[2, [2, 99]] = [0.75, 0.25]
        np.savez(folder / "marginals.npz", initial=initial)
        for i, seed in enumerate(config["seeds"]):
            for j, arm in enumerate(("uniform", "race", "audit")):
                metric = 0.1 * i * j + changed * 0.01 * j
                records.append(dict(rate="low", seed=seed, arm=arm, sampled=metric))
        dump(folder / "summary.json", dict(records=records[::-1] if changed else records))
    out = controls.wording(tmp_path)
    assert out["initial_change_pp"]["success"]["mean"] == pytest.approx(25 / 3)
    for effect, mean in zip(out["interaction_pp"], (1, 1, 2), strict=True):
        assert effect["mean"] == pytest.approx(mean)
        assert effect["upper"] == pytest.approx(mean)
        assert effect["lower"] == pytest.approx(mean)
    info = read(tmp_path / "words/inputs.json")
    info["rows"]["test"]["targets"].reverse()
    dump(tmp_path / "words/inputs.json", info)
    with pytest.raises(ValueError, match="instruction"):
        controls.wording(tmp_path)


def test_instruction_archives_cannot_be_interchanged(tmp_path):
    for name in ("numbers", "words"):
        directory = tmp_path / name
        directory.mkdir()
        np.save(directory / "head.npy", np.ones((11, 1024)))
        dump(directory / "inputs.json", dict(arrays=dict(head=sha(directory / "head.npy"))))
    dest = tmp_path / "word.zip"
    n = pack(dest, tmp_path / "words", tmp_path, words=True)
    assert n == verify(dest, tmp_path, words=True)
    with ZipFile(dest) as z:
        assert b"zero to ninety-nine" in z.read("word-cache/README.md")
    with pytest.raises(ValueError, match="manifest"):
        verify(dest, tmp_path)
