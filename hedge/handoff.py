"""Transfer one interrupted decode to a second CPU process.

A packet carries a prefix and the KV cache just *before* feeding its last
action back to the model. This path is independent of the live scheduler.
It assumes mutually trusted local workers on the same architecture.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass

import numpy as np
import torch

from .decode import pick
from .wire import check

MAGIC = b"HRK1"


@dataclass(frozen=True)
class Stream:
    version: int
    group: int
    slot: int
    prompt: tuple[int, ...]
    tape: tuple[float, ...]


@dataclass(frozen=True)
class Output:
    actions: tuple[int, ...]
    packet: bytes | None = None
    encode_ns: int = 0


class Decoder:
    """Bind a model to a frozen version and resume only matching logical tickets."""

    def __init__(self, model, version):
        if model.training or model.task.horizon > 255 or model.task.actions > 256:
            raise ValueError("Use a small evaluation policy")
        self.model = model
        self.version = version
        self.parameters = self._stamp()
        h = hashlib.sha256(model.task.name.encode())
        for key, t in model.state_dict().items():
            check(t.device.type == "cpu" and t.dtype == torch.float32, "Expected float32 CPU model")
            h.update(key.encode())
            h.update(t.detach().numpy().data)
        h.update(model.mask.numpy().data)
        self.model_digest = h.digest()

    def _stamp(self):
        return tuple((id(p), p._version) for p in (*self.model.parameters(), self.model.mask))

    def _identity(self, stream):
        check(
            not self.model.training and self._stamp() == self.parameters,
            "Decoder parameters changed",
        )
        check(self.version == stream.version, "Policy version mismatch")
        task = self.model.task
        check(
            len(stream.prompt) == task.prompt_size
            and len(stream.tape) == task.horizon
            and all(0 <= z < 1 for z in stream.tape),
            "Invalid prompt or random tape",
        )
        fields = [self.model.shape.heads, self.version, stream.group, stream.slot, stream.prompt]
        stamp = json.dumps(fields, separators=(",", ":")).encode()
        return hashlib.sha256(
            self.model_digest + stamp + np.asarray(stream.tape, "<f8").tobytes()
        ).digest()

    def _encode(self, key, actions, kv):
        # Shape of each cache is [1, heads, prefix positions, head dimension].
        body = bytearray(MAGIC + key + bytes([len(actions)]) + bytes(actions))
        for layer in kv:
            for t in layer:
                body += t.numpy().astype("<f4", copy=False).tobytes()
        return bytes(body) + hashlib.sha256(body).digest()

    def _restore(self, frame, key):
        body, checksum = memoryview(frame)[:-32], frame[-32:]
        check(hashlib.sha256(body).digest() == checksum, "Corrupt KV frame")
        check(body[:4] == MAGIC and len(body) >= 37, "Unsupported KV frame")
        check(body[4:36] == key, "Mismatched model or logical stream")
        task, shape = self.model.task, self.model.shape
        n = int(body[36])
        check(0 < n < task.horizon, "Invalid prefix length")
        positions = task.prompt_size + n - 1
        expected = shape.layers * 2 * positions * shape.width * 4
        check(len(body) == 37 + n + expected, "Incorrect cache dimensions")
        actions = list(body[37 : 37 + n])
        arr = np.frombuffer(body[37 + n :], dtype="<f4").astype(np.float32, copy=True)
        check(np.isfinite(arr).all(), "Non-finite KV payload")
        x = torch.from_numpy(arr).reshape(
            shape.layers, 2, 1, shape.heads, positions, shape.width // shape.heads
        )
        return actions, [(u[0], u[1]) for u in x]

    @torch.inference_mode()
    def run(self, stream, *, pause_after=None, frame=None):
        key = self._identity(stream)
        task = self.model.task
        prompt = np.asarray([stream.prompt], dtype=np.int64)
        tape = np.asarray(stream.tape)
        state = task.initial(prompt)
        actions, cache = ([], None) if frame is None else self._restore(frame, key)
        if pause_after is not None:
            check(len(actions) < pause_after < task.horizon, "Invalid pause point")
        # Replay the cheap verifier, never the model, to recover grammar and episode state.
        for t, a in enumerate(actions):
            check(0 <= a < task.actions and task.legal[state[0, 0], a], "Illegal action")
            terminal, _ = task.advance(prompt, state, np.array([a]), t)
            check(not terminal[0], "Cannot continue a terminated sequence")
        tokens = (
            torch.from_numpy(prompt) if not actions else torch.tensor([[actions[-1] + task.vocab]])
        )
        for t in range(len(actions), task.horizon):
            logits, cache = self.model.next(tokens, cache, torch.from_numpy(state[:, 0]))
            action = pick(logits, tape[t : t + 1])
            actions.append(int(action[0]))
            terminal, _ = task.advance(prompt, state, action, t)
            if terminal[0]:
                return Output(tuple(actions))
            if len(actions) == pause_after:
                start = time.monotonic_ns()
                packet = self._encode(key, actions, cache)
                return Output(tuple(actions), packet, time.monotonic_ns() - start)
            tokens = torch.from_numpy(action[:, None] + task.vocab)
        raise RuntimeError("Expected a terminal action")
