"""Lossless weight export and random streams for local, editable grid inference."""

from __future__ import annotations

import base64
import json

import numpy as np

from hedge.wire import check, sha

from .results import DATA, ROOT


def streams():
    """Replay the validation generator, including hidden tie order within each pool."""
    rng = np.random.default_rng([101, 31000])
    rank = np.arange(8)[None]
    return [
        dict(
            draws=rng.random((8, 10)).tolist(),
            tie=rng.permuted(rank, axis=1)[0].tolist(),
            plan=np.flatnonzero(rng.permuted(rank, axis=1)[0] < 4).tolist(),
            coin=bool(rng.random(1)[0] < 0.5),
        )
        for _ in range(64)
    ]


def portable(checkpoint=ROOT / "examples/grid-101.npz", data=DATA):
    with np.load(data / "frozen/grid/101.npz", allow_pickle=False) as f:
        check(str(f["sha256"]) == sha(checkpoint), "Wrong grid policy")
    blob = bytearray()
    slices = {}
    with np.load(checkpoint, allow_pickle=False) as state:
        info = json.loads(str(state["metadata"]))
        check(
            info == dict(task="grid", shape=dict(layers=4, heads=4, width=144)),
            "Unsupported browser policy",
        )
        for key in sorted(set(state.files) - {"metadata"}):
            x = state[key]
            check(x.dtype == "<f4" and np.isfinite(x).all(), "Expected finite float32 weights")
            slices[key] = [len(blob) // 4, x.size]
            blob.extend(x.tobytes(order="C"))
    check(len(blob) == 4 * 1006272, "Incorrect grid parameter count")
    return dict(
        binary=base64.b64encode(blob).decode("ascii"),
        slices=slices,
        source=sha(checkpoint),
        tapes=streams(),
    )
