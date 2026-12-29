"""Two-slot checkpoint journal for the live learner on a local POSIX filesystem.

One writer, one optimizer and fixed parameter order. Commit the new slot and
its event trace before atomically replacing the head. Never infer progress
from the presence of a checkpoint or event file alone.
"""

from __future__ import annotations

import fcntl
import json
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from .records import checksum


def _publish(path: Path, writer: Callable) -> None:
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        writer(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _json(path: Path, item: dict) -> None:
    data = json.dumps(item, sort_keys=True, allow_nan=False, separators=(",", ":")).encode() + b"\n"
    _publish(path, lambda f: f.write(data))


def snapshot(stream, model: torch.nn.Module, optim: torch.optim.Optimizer):
    """Serialize model and optimizer in stable parameter order, without pickle."""
    arrays = {"m." + k: t.detach().numpy() for k, t in model.state_dict().items()}
    opt = optim.state_dict()
    arrays["groups"] = np.array(json.dumps(opt["param_groups"], sort_keys=True))
    for i, values in opt["state"].items():
        for k, t in values.items():
            arrays[f"o.{i}.{k}"] = t.detach().numpy()
    np.savez(stream, **arrays)


class Journal:
    """Publish local optimizer state together with an ordered prefix of group traces."""

    def __init__(self, directory: Path):
        self.directory = directory
        self.head = directory / "head.json"
        self.version = 0
        self.trace_sha = None
        self.writer = False
        self.ready = False

    @contextmanager
    def acquire(self, settings: dict) -> Iterator[None]:
        self.directory.mkdir(exist_ok=True, parents=True)
        with (self.directory / "lock").open("ab") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            cfg = self.directory / "settings.json"
            if cfg.exists() and json.loads(cfg.read_text()) != settings:
                raise ValueError("Incompatible run settings")
            if not cfg.exists():
                if self.head.exists():
                    raise ValueError("Checkpoint has no settings")
                _json(cfg, settings)
            self.writer = True
            self.ready = False
            try:
                yield
            finally:
                self.writer = False

    def _trace(self, version):
        return self.directory / f"step-{version:06d}.json"

    def _slot(self, version):
        return self.directory / f"state-{version % 2}.npz"

    def restore(self, model: torch.nn.Module, optim: torch.optim.Optimizer) -> int:
        if not self.writer:
            raise RuntimeError("Acquire the writer lock first")
        if not self.head.exists():
            self.version = 0
            self.trace_sha = None
            self.ready = True
            return 0
        record = json.loads(self.head.read_text())
        self.version = int(record["version"])
        self.trace_sha = record["trace"]
        if record["settings"] != checksum(self.directory / "settings.json"):
            raise ValueError("Changed settings")
        slot = self._slot(self.version)
        if checksum(slot) != record["sha256"]:
            raise ValueError("Corrupt checkpoint")
        expected = self.trace_sha
        for step in range(self.version, 0, -1):
            path = self._trace(step)
            if checksum(path) != expected:
                raise ValueError("Corrupt trace")
            trace = json.loads(path.read_text())
            if trace["step"] != step or (
                step == self.version and trace["state_sha256"] != record["sha256"]
            ):
                raise ValueError("Trace does not identify the committed state")
            expected = trace["previous"]
        if expected is not None:
            raise ValueError("Invalid start of trace")
        with np.load(slot, allow_pickle=False) as data:
            model.load_state_dict({k: torch.from_numpy(data["m." + k]) for k in model.state_dict()})
            state = optim.state_dict()
            state["param_groups"] = json.loads(str(data["groups"]))
            state["state"] = {}
            for key in data.files:
                if key.startswith("o."):
                    _, idx, name = key.split(".", 2)
                    state["state"].setdefault(int(idx), {})[name] = torch.from_numpy(data[key])
            optim.load_state_dict(state)
        self.ready = True
        return self.version

    def traces(self) -> Iterator[dict]:
        """Read the committed prefix only, while holding the writer lock."""
        if not self.writer or not self.ready:
            raise RuntimeError("Acquire and restore before reading traces")
        for version in range(1, self.version + 1):
            yield json.loads(self._trace(version).read_text())

    def commit(
        self,
        model: torch.nn.Module,
        optim: torch.optim.Optimizer,
        trace: dict,
        *,
        before_head: Callable[[], None] | None = None,
    ) -> str:
        if not self.writer:
            raise RuntimeError("Acquire the writer lock first")
        if not self.ready:
            raise RuntimeError("Restore before attempting a commit")
        step = self.version + 1
        if trace["step"] != step:
            raise ValueError("Out-of-order commit")
        slot = self._slot(step)
        _publish(slot, lambda f: snapshot(f, model, optim))
        sha = checksum(slot)
        _json(self._trace(step), dict(trace, state_sha256=sha, previous=self.trace_sha))
        record = dict(
            version=step,
            sha256=sha,
            trace=checksum(self._trace(step)),
            settings=checksum(self.directory / "settings.json"),
        )
        if before_head:
            before_head()
        _json(self.head, record)
        self.trace_sha = record["trace"]
        self.version = step
        return sha
