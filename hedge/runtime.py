"""Supervised local CPU workers and a native per-prompt dispatcher.

The learner is the only writer. Each worker owns one pipe and one physical
attempt at a time. Every logical sample owns its own tape of token uniforms.
The parent drains losers before updating the shared weights.
"""

from __future__ import annotations

import contextlib
import time
import traceback
from dataclasses import dataclass
from multiprocessing.connection import Connection, wait
from typing import Any

import numpy as np
import torch
import torch.multiprocessing as mp

from ._switch import Group, Mode, Status, Ticket
from .decode import Trajectories, pick, replay
from .estimator import Rule, Selection, coefficients, required
from .model import Policy, configure


@dataclass(frozen=True)
class Request:
    version: int
    group: int
    prompt: np.ndarray
    tape: np.ndarray
    order: list[int]
    planned: list[int]
    audit: bool

    @classmethod
    def generate(
        cls, model: Policy, prompt: np.ndarray, seed: int, version: int, group: int, rule: Rule
    ):
        # Dispatch order, optional continuation and planned samples are
        # independent of the action draws. Retries never draw fresh randomness.
        rng = np.random.default_rng([seed, version, group])
        n = rule.n
        return cls(
            version,
            group,
            prompt,
            rng.random((n, model.task.horizon)),
            rng.permutation(n).tolist(),
            rng.permutation(n)[: rule.k].tolist(),
            bool(rng.random() < rule.p),
        )


@dataclass(frozen=True)
class Fault:
    """Process faults for experiments. Delays can follow a slot onto all its replicas."""

    pause_us: int = 0
    slow_slot: int = -1
    kill_slot: int = -1
    duplicate: bool = False
    stale: bool = False
    shared_delay: bool = False


@dataclass
class Collected:
    slots: np.ndarray
    completed: Trajectories
    weights: np.ndarray
    record: dict


@dataclass
class _Peer:
    pipe: Connection
    process: Any


def _ticket(t: Ticket) -> tuple[int, ...]:
    return (t.version, t.group, t.slot, t.attempt, t.worker)


def _clock() -> int:
    return time.monotonic_ns() // 1000


@torch.inference_mode()
def _decode(model, prompt, tape, stop, pause_us):
    if pause_us and stop.poll(pause_us / 1e6):
        return [], False
    task = model.task
    x = prompt.reshape(1, -1)
    tokens = torch.from_numpy(x)
    state = task.initial(x)
    cache = None
    result = []
    for t in range(task.horizon):
        if stop.poll():
            return result, False
        logits, cache = model.next(tokens, cache, torch.from_numpy(state[:, 0]))
        action = pick(logits, tape[t : t + 1])
        result.append(int(action[0]))
        done, _ = task.advance(x, state, action, t)
        if done[0]:
            return result, True
        tokens = torch.from_numpy(action[:, None] + task.vocab)
    raise RuntimeError("No terminal action")


def _serve(model: Policy, published, pipe: Connection):
    configure(0)
    model.eval()
    try:
        pipe.send("ready")
        while True:
            job = pipe.recv()
            # At most one outstanding request per pipe. Cancellation either
            # interrupts _decode at a token boundary or crosses its final
            # result. In both cases consume the marker before the next job.
            if job == "cancel":
                continue
            if job is None:
                break
            ticket, prompt, tape, pause = job
            if ticket[0] != published.value:
                raise RuntimeError("Worker observed inconsistent model version")
            actions, terminal = _decode(model, prompt, tape, pipe, pause)
            if ticket[0] != published.value:
                raise RuntimeError("Policy changed during decoding")
            pipe.send((ticket, actions, terminal))
    except (EOFError, BrokenPipeError):
        return
    except Exception:
        pipe.send(("error", traceback.format_exc()))
    finally:
        pipe.close()


class LocalPool:
    """One prompt in flight. Process death is recoverable. Computation errors fail loudly."""

    def __init__(self, model: Policy, workers: int = 3, version: int = 0, timeout_s: float = 30.0):
        if not 1 <= workers <= 32 or timeout_s <= 0:
            raise ValueError("Invalid worker count or timeout")
        self.ctx = mp.get_context("spawn")
        self.model = model.share_memory()
        self.published = self.ctx.RawValue("Q", version)
        self.peers: dict[int, _Peer] = {}
        self.workers = workers
        self.timeout_us = int(timeout_s * 1e6)
        self.busy = False

    def _launch(self, i):
        parent, child = self.ctx.Pipe()
        proc = self.ctx.Process(
            target=_serve, args=(self.model, self.published, child), daemon=True
        )
        proc.start()
        child.close()
        self.peers[i] = _Peer(parent, proc)

    def _retire(self, i):
        peer = self.peers.pop(i)
        peer.pipe.close()
        if peer.process.is_alive():
            peer.process.kill()
        peer.process.join(timeout=5)
        if peer.process.is_alive():
            raise RuntimeError("Failed to reap local worker")
        peer.process.close()

    def _restore(self):
        missing = [i for i in range(self.workers) if i not in self.peers]
        for i in missing:
            self._launch(i)
        for i in missing:
            pipe = self.peers[i].pipe
            if not pipe.poll(90) or pipe.recv() != "ready":
                raise RuntimeError(f"Worker {i} did not start")

    def __enter__(self):
        try:
            self._restore()
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        for peer in self.peers.values():
            with contextlib.suppress(BrokenPipeError, OSError):
                peer.pipe.send(None)
        for i in list(self.peers):
            self.peers[i].process.join(timeout=2)
            self._retire(i)

    def publish(self, version: int):
        if self.busy or version != self.published.value + 1:
            raise RuntimeError("Policy publication requires a drained pool and the next version")
        self.published.value = version

    def collect(
        self,
        request: Request,
        rule: Rule,
        *,
        replica=False,
        hedge_us=5000,
        spare=1,
        fault: Fault = Fault(),
    ) -> Collected:
        if self.busy or len(self.peers) != self.workers:
            raise RuntimeError("Enter a healthy, idle worker pool first")
        if request.version != self.published.value:
            raise ValueError("Request is for a stale or unpublished policy")
        if (
            request.tape.shape != (rule.n, self.model.task.horizon)
            or len(request.planned) != rule.k
            or len(request.order) != rule.n
        ):
            raise ValueError("Invalid number of samples")
        if replica and rule.name != "uniform":
            raise ValueError("Replicas only implement the preselected subset")
        if rule.name == "census":
            raise ValueError("Use the full-tape backend for census")
        mode = (
            Mode.replica
            if replica
            else Mode.uniform
            if rule.name == "uniform"
            else Mode.race
            if rule.name == "race" or not request.audit
            else Mode.audit
        )
        self.busy = True
        try:
            result = self._collect(request, rule, mode, hedge_us, spare, fault)
        except BaseException:
            # Never carry an unaccounted attempt into a new version.
            self.close()
            raise
        finally:
            self.busy = False
        return result

    def _collect(self, req, rule, mode, delay, spare, fault):
        engine = Group(req.version, req.group, mode, req.planned, req.order, delay, 3, spare)
        active: dict[int, tuple[Ticket, int]] = {}
        accepted: dict[int, list[int]] = {}
        history = []
        sent_cancel = set()
        started = _clock()
        barrier = None
        # Worker rotation prevents a permanently preferred worker at dispatch.
        rotation = [(i + req.group) % self.workers for i in range(self.workers)]

        def launch(i, t, when):
            peer = self.peers[i]
            active[i] = (t, when)
            delayed = (t.attempt == 0 or fault.shared_delay) and t.slot == fault.slow_slot
            pause = fault.pause_us if delayed else 0
            history.append(dict(event="send", us=when - started, id=_ticket(t), pause_us=pause))
            try:
                peer.pipe.send((_ticket(t), req.prompt, req.tape[t.slot], pause))
                if t.attempt == 0 and t.slot == fault.kill_slot:
                    peer.process.kill()
            except (OSError, EOFError):
                lost(i, "disconnect")

        def lost(i, reason):
            t, _ = active.pop(i)
            code = engine.resolve(t, None)
            history.append(
                dict(event=reason, us=_clock() - started, id=_ticket(t), status=code.name)
            )
            self._retire(i)

        def receive(i):
            t, _ = active[i]
            try:
                msg = self.peers[i].pipe.recv()
            except (OSError, EOFError):
                lost(i, "disconnect")
                return
            if msg[0] == "error":
                raise RuntimeError(msg[1])
            envelope, actions, terminal = msg
            if envelope != _ticket(t):
                raise RuntimeError("Worker envelope does not match dispatch")
            del active[i]
            value = actions if terminal else None
            if fault.stale:
                wrong = Ticket(t.version + 1, t.group, t.slot, t.attempt, t.worker)
                if engine.resolve(wrong, value) != Status.stale:
                    raise RuntimeError("A stale message was accepted")
            status = engine.resolve(t, value)
            if fault.duplicate and engine.resolve(t, value) != Status.duplicate:
                raise RuntimeError("Duplicate attempt mutated the group")
            history.append(
                dict(
                    event="complete" if terminal else "cancelled",
                    us=_clock() - started,
                    id=envelope,
                    status=status.name,
                    tokens=len(actions),
                )
            )
            if status == Status.accepted:
                accepted[t.slot] = actions
            elif status != Status.ignored:
                raise RuntimeError(f"Unexpected physical result: {status.name}")

        while True:
            if engine.impossible:
                raise RuntimeError("Retry limit exhausted")
            if engine.done and barrier is None:
                barrier = _clock() - started
            for t in engine.cancel():
                if _ticket(t) not in sent_cancel:
                    with contextlib.suppress(OSError):
                        self.peers[t.worker].pipe.send("cancel")
                    sent_cancel.add(_ticket(t))
                    history.append(dict(event="cancel", us=_clock() - started, id=_ticket(t)))
            if engine.done and engine.drained:
                break
            if not active and len(self.peers) < self.workers:
                self._restore()
            for i in rotation:
                if i in active or i not in self.peers:
                    continue
                when = _clock()
                t = engine.assign(i, when)
                if t is not None:
                    launch(i, t, when)
            if not active:
                if len(self.peers) < self.workers:
                    continue
                raise RuntimeError("No runnable attempts")
            wait_until = min(when + self.timeout_us for _, when in active.values())
            hedge = engine.next_hedge()
            if len(active) < len(self.peers) and hedge is not None:
                wait_until = min(wait_until, hedge)
            pipes = {self.peers[i].pipe: i for i in active}
            for pipe in wait(pipes, timeout=max(0, wait_until - _clock()) / 1e6):
                receive(pipes[pipe])
            for i, (_, when) in list(active.items()):
                if _clock() - when >= self.timeout_us:
                    lost(i, "timeout")

        drained = _clock() - started
        self._restore()
        ids = np.arange(rule.n)
        plan = Selection(
            np.isin(ids, engine.early)[None], np.isin(ids, req.planned)[None], np.array([req.audit])
        )
        slots = np.array(sorted(accepted))
        if not np.array_equal(np.flatnonzero(required(plan, rule)), slots):
            raise RuntimeError("Result set diverged from selection rule")
        actions = np.full((len(slots), self.model.task.horizon), -1, np.int64)
        for i, slot in enumerate(slots):
            seq = accepted[slot]
            actions[i, : len(seq)] = seq
        prompts = np.repeat(req.prompt[None], len(slots), axis=0)
        traj = replay(self.model.task, prompts, actions)
        rewards = np.full((1, rule.n), -1, np.int8)
        rewards[0, slots] = traj.rewards
        w = coefficients(rewards, plan, rule)[0, slots]
        record = dict(
            version=req.version,
            group=req.group,
            mode=mode.name,
            planned=req.planned,
            order=req.order,
            audit=req.audit,
            early=engine.early,
            accepted=sorted(accepted),
            barrier_us=barrier,
            drained_us=drained,
            observed_tokens=sum(e.get("tokens", 0) for e in history),
            events=history,
        )
        return Collected(slots, traj, w, record)
