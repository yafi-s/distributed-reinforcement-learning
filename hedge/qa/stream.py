"""Prefix-sharing QA with irrevocable, per-question cancellation during decoding.

The scheduler only consumes finish events. Rewards are unavailable until all
decisions are final. The full-pool engine in policy.py is an independent oracle.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..estimator import Rule, Selection, coefficients, required
from ..wire import check
from . import design, policy, score


class Schedule:
    """One clock tick advances every live ticket by one token."""

    def __init__(self, batch: int, limit: int, seed: int, step: int, rule: Rule):
        check(batch > 0 and limit > 0, "Empty collection")
        check(rule.name in ("uniform", "race", "audit"), "No live implementation for this rule")
        self.tick = 0
        self.rule = rule
        self.limit = limit
        ids = np.broadcast_to(np.arange(rule.n), (batch, rule.n))
        random = np.random.default_rng([7404, seed, step])
        self.tie = random.permuted(ids, axis=1)
        self.plan = random.permuted(ids, axis=1) < rule.k
        self.coin = random.random(batch) < rule.p
        self.live = self.plan.copy() if rule.name == "uniform" else np.ones_like(self.plan)
        self.finished = np.zeros_like(self.plan)
        self.head = np.zeros_like(self.plan)
        self.spent = np.zeros_like(ids)

    def advance(self, eos: np.ndarray) -> None:
        """Process simultaneous stops before canceling any unfinished draw."""
        check(self.live.any(), "Collection already closed")
        check(
            eos.shape == self.live.shape and eos.dtype == bool and not (eos & ~self.live).any(),
            "Unexpected completion",
        )
        self.tick += 1
        self.spent += self.live
        ended = self.live.copy() if self.tick == self.limit else eos
        self.live &= ~ended
        if self.rule.name != "uniform":
            # Once fixed, a head cannot be changed by a planned continuation.
            new = ~self.head.any(axis=1) & ((self.finished | ended).sum(1) >= self.rule.k)
            for i in np.flatnonzero(new):
                tied = np.flatnonzero(ended[i])
                remaining = self.rule.k - int(self.finished[i].sum())
                chosen = tied[np.argsort(self.tie[i, tied])[:remaining]]
                self.head[i] = self.finished[i]
                self.head[i, chosen] = True
                if self.rule.name == "audit" and self.coin[i]:
                    self.live[i] &= self.plan[i]
                else:
                    self.live[i] = False
        self.finished |= ended

    def close(self):
        check(not self.live.any(), "Unfinished draws")
        # The ordinary rule never launches the other draws, so its only
        # observable group of k finishers is exactly the planned group.
        head = self.plan if self.rule.name == "uniform" else self.head
        mask = Selection(head, self.plan, self.coin)
        observed = required(mask, self.rule)
        check((head.sum(1) == self.rule.k).all() and self.finished[observed].all(), "Open head")
        return mask, observed


def generate(decoder, memory, uniforms, temperature, clock: Schedule):
    """Decode only live prefixes. Return -1 after EOS, cancellation or preselection."""
    batch, n, limit = uniforms.shape
    check(
        batch == len(memory.padding)
        and (batch, n) == clock.live.shape
        and limit == clock.limit
        and limit <= decoder.limit
        and clock.tick == 0,
        "Incompatible tape or clock",
    )
    check(
        np.isfinite(temperature) and temperature > 0 and ((uniforms >= 0) & (uniforms < 1)).all(),
        "Invalid draw",
    )
    cfg = decoder.model.config
    tape = torch.as_tensor(uniforms, dtype=torch.float64).reshape(-1, limit)
    history = torch.full((batch * n, limit), -1, dtype=torch.long)
    logp = torch.zeros(batch * n)
    slots = np.flatnonzero(clock.live)
    root = np.unique(slots // n, return_index=True, return_inverse=True)
    groups = torch.from_numpy(root[2])
    representatives = torch.from_numpy(slots[root[1]])
    tokens = torch.full_like(representatives, cfg.decoder_start_token_id)
    states, nodes = [], 0
    for pos in range(limit):
        nodes += len(tokens)
        logits, states = decoder.step(memory, tokens, states, representatives, n, pos)
        logits = logits / temperature
        idx = torch.from_numpy(slots)
        actions = policy.sample(logits, tape[idx, pos], groups, idx % n, n)
        history[idx, pos] = actions
        logp = logp.index_add(0, idx, logits.log_softmax(-1)[groups, actions])
        stops = np.zeros((batch, n), dtype=bool)
        stops.flat[slots] = actions.numpy() == cfg.eos_token_id
        clock.advance(stops)
        if not clock.live.any():
            break

        # Build the next forest exclusively from surviving slots. Equal last
        # tokens from different parents must never merge. Use each prefix's
        # first surviving ticket as its cross-attention position.
        keep = clock.live.ravel()[slots]
        slots = slots[keep]
        keys = groups.numpy()[keep] * cfg.vocab_size + actions.numpy()[keep]
        unique, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
        groups = torch.from_numpy(inverse)
        representatives = torch.from_numpy(slots[first])
        tokens = torch.from_numpy(unique % cfg.vocab_size)
        parents = torch.from_numpy(unique // cfg.vocab_size)
        states = [(k.index_select(0, parents), v.index_select(0, parents)) for k, v in states]
    return policy.Draw(history.view(batch, n, limit).numpy(), logp.view(batch, n), nodes)


@dataclass
class Collection:
    loss: torch.Tensor
    draw: policy.Draw
    observed: np.ndarray
    rewards: np.ndarray
    weights: np.ndarray


def collect(decoder, memory, tokenizer, rows, seed, step, arm, cfg):
    """Differentiable loss at the sampling policy, with no access to hidden answers."""
    check(len(rows) == cfg["batch"], "Wrong batch size")
    clock = Schedule(len(rows), cfg["limit"], seed, step, Rule(arm))
    tape = design.roll(seed, step, cfg)
    draw = generate(decoder, memory, tape, cfg["temperature"], clock)
    selection, observed = clock.close()
    check(np.array_equal(draw.lengths, clock.spent), "Unaccounted tokens")
    # Even an unplanned loser that stopped on the cutoff tick is hidden.
    visible = draw.tokens[observed][:, None, :]
    questions = [rows[i] for i in np.nonzero(observed)[0]]
    rewards = np.full(observed.shape, -1, dtype=np.int8)
    rewards[observed] = score.grade(tokenizer, questions, visible).reward[:, 0]
    weights = coefficients(rewards, selection, clock.rule)
    loss = -(draw.logp * torch.as_tensor(weights, dtype=draw.logp.dtype)).sum() / len(rows)
    check(bool(torch.isfinite(loss)), "Nonfinite live loss")
    return Collection(loss, draw, observed, rewards, weights)
