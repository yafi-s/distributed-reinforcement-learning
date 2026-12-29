from pathlib import Path

import pytest

from hedge.journal import Journal
from hedge.model import Policy, Shape, configure
from hedge.tasks import Arithmetic
from hedge.train import optimizer


def train(path: Path, steps, cut=None):
    configure(2)
    model = Policy(Arithmetic(), Shape(16, 1, 2))
    opt = optimizer(model, 0.001)
    j = Journal(path)
    with j.acquire({"model": "fixed"}):
        first = j.restore(model, opt)
        for i in range(first + 1, steps + 1):
            opt.zero_grad()
            # All parameters participate and the update depends on the step.
            loss = sum((p - i / 5).square().sum() for p in model.parameters())
            loss.backward()
            opt.step()

            def abort():
                raise InterruptedError

            digest = j.commit(model, opt, dict(step=i), before_head=abort if i == cut else None)
    return digest


@pytest.mark.parametrize("cut", [1, 2, 3, 4])
def test_recovery(tmp_path, cut):
    ref = train(tmp_path / "ref", 5)
    with pytest.raises(InterruptedError):
        train(tmp_path / "trial", 5, cut)
    assert train(tmp_path / "trial", 5) == ref


def test_excludes_second_writer_and_detects_damage(tmp_path):
    train(tmp_path, 3)
    with Journal(tmp_path).acquire({"model": "fixed"}), pytest.raises(BlockingIOError):
        train(tmp_path, 5)
    with (
        pytest.raises(ValueError, match="settings"),
        Journal(tmp_path).acquire({"model": "changed"}),
    ):
        pass
    (tmp_path / "step-000001.json").write_text("corrupt")
    with pytest.raises(ValueError, match="trace"):
        train(tmp_path, 5)
