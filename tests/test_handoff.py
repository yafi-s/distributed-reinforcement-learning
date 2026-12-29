from dataclasses import replace

import numpy as np
import pytest
import torch

from hedge.decode import sample
from hedge.handoff import Decoder, Stream
from hedge.model import Policy, Shape, configure
from hedge.tasks import Arithmetic, Grid


def make_job(model, x, slot):
    return Stream(
        5, 0, slot, tuple(x), tuple(np.random.default_rng(slot).random(model.task.horizon))
    )


@pytest.mark.parametrize(
    ("task", "x"),
    [
        (Arithmetic(), [2, 4, 5, 7, 9, 20]),
        (Grid(), [0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0]),
    ],
)
def test_every_prefix_matches_restart(task, x):
    if task.name == "grid":
        x[0], x[-1] = 2, 3
    configure(42)
    a = Policy(task, Shape(32, 2, 4)).eval()
    b = Policy(task, Shape(32, 2, 4)).eval()
    b.load_state_dict(a.state_dict())
    src, dst = Decoder(a, 5), Decoder(b, 5)
    resumes = 0
    for i in range(14):
        job = make_job(a, x, i)
        direct = sample(a, np.array([x]), np.asarray([job.tape]))
        expected = tuple(direct.actions[0, : direct.lengths[0]])
        assert src.run(job).actions == expected
        for k in range(1, len(expected)):
            part = src.run(job, pause_after=k)
            assert part.actions == expected[:k] and part.packet
            before = len(part.actions)
            calls = []
            handle = b.layers[0].register_forward_hook(
                lambda m, args, y, captures=calls: captures.append(args[0].size(1))
            )
            try:
                assert dst.run(job, frame=part.packet).actions == expected
            finally:
                handle.remove()
            assert calls == [1] * (len(expected) - before)
            resumes += 1
    assert resumes > 0


def test_reject_stale_stream_and_corrupt_prefix():
    configure(31)
    model = Policy(Arithmetic(), Shape(32, 1, 4)).eval()
    job = make_job(model, [2, 4, 5, 7, 9, 20], 12)
    worker = Decoder(model, 5)
    p = worker.run(job, pause_after=1).packet
    for changed in [
        replace(job, group=1),
        replace(job, version=4),
        replace(job, slot=1),
        replace(job, prompt=(*job.prompt[:-1], 9)),
        replace(job, tape=job.tape[::-1]),
    ]:
        with pytest.raises(ValueError):
            worker.run(changed, frame=p)
    for broken in (p[:-1], p[:49] + bytes([p[49] ^ 4]) + p[50:], b""):
        with pytest.raises(ValueError, match="Corrupt"):
            worker.run(job, frame=broken)
    with torch.no_grad():
        model.word.weight.add_(0.02)
    with pytest.raises(ValueError, match="parameters"):
        worker.run(job, frame=p)
    with pytest.raises(ValueError, match="model"):
        Decoder(model, 5).run(job, frame=p)
