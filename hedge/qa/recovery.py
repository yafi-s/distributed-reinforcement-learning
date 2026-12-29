"""Optional crash recovery for one QA trajectory with one writer.

Draws are indexed by seed and update. The only mutable state required for
the next update is the ordered adapter list and its optimizer. Protect the
trace prefix and any work endpoint with the same commit as those tensors.
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import torch

from ..journal import Journal
from ..wire import check, sha
from . import archive, data, learn, validate


def chunk(rows):
    """Keep field order and dtypes to reproduce the final numeric archive exactly."""
    columns = []
    for name in rows[0]:
        values = np.array([row[name] for row in rows])
        columns.append([name, values.dtype.str, values.tolist()])
    return columns


def extend(logs, entry):
    check(entry["begin"] == len(logs), "Discontinuous update prefix")
    arrays = {k: np.array(v, dtype=t) for k, t, v in entry["columns"]}
    check(all(len(a) == entry["end"] - len(logs) for a in arrays.values()), "Bad block size")
    logs.extend(
        dict(zip(arrays, values, strict=True)) for values in zip(*arrays.values(), strict=True)
    )


def check_prefix(traj):
    length = len(traj.logs)
    check(0 < length <= traj.cfg["updates"], "Bad committed prefix length")
    check(traj.logs[-1]["model"] == learn.weight_id(traj.learner.model), "Wrong restored weights")
    state = traj.learner.optimizer.state
    check(
        all(state[p]["step"].item() == length for p in traj.learner.params),
        "Wrong optimizer step",
    )
    arrays = {key: np.array([row[key] for row in traj.logs]) for key in traj.logs[0]}
    step = validate.replay(arrays, traj.seed, traj.arm, dict(traj.cfg, updates=length))
    crossed = step is not None and step < length
    check(set(traj.checkpoints) == ({"work"} if crossed else set()), "Wrong work checkpoint")
    if step is not None:
        traj.spent = int(arrays["work"][: step + 1].sum())
    if crossed:
        file = traj.folder / "adapters" / (archive.key(traj.seed, traj.arm, "work") + ".npz")
        model = traj.logs[step - 1]["model"] if step else traj.initial
        expected = dict(step=step, model=model, sha256=sha(file))
        check(traj.checkpoints["work"] == expected, "Damaged work checkpoint")


@contextmanager
def restart(traj, rows, bank, every):
    journal = Journal(traj.folder / "recovery" / f"{traj.seed}-{traj.arm}")
    adapter = torch.nn.ParameterList(traj.learner.params)
    optimizer = traj.learner.optimizer
    settings = dict(
        format=1,
        config=archive.ident(traj.cfg),
        seed=traj.seed,
        arm=traj.arm,
        start=traj.initial,
        parameters=list(learn.trainable(traj.learner.model)),
        questions=data.partition_digest(rows),
        bank=archive.ident(bank),
        torch=str(torch.__version__),
        numpy=np.__version__,
    )
    with journal.acquire(settings):
        if journal.restore(adapter, optimizer):
            for block in journal.traces():
                extend(traj.logs, block)
                traj.checkpoints = block["endpoints"]
            check_prefix(traj)
            print("restored", traj.folder, traj.seed, traj.arm, len(traj.logs), flush=True)
        begin = len(traj.logs)

        def commit():
            nonlocal begin
            end = len(traj.logs)
            if end % every:
                return
            record = dict(
                step=journal.version + 1,
                begin=begin,
                end=end,
                columns=chunk(traj.logs[begin:]),
                endpoints=traj.checkpoints,
            )
            journal.commit(adapter, optimizer, record)
            begin = end

        yield commit
