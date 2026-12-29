"""The only mutable training state is one set of adapters and Adam moments per arm."""

from __future__ import annotations

import copy
import hashlib

import numpy as np
import torch

from ..wire import check
from . import design, policy
from .score import grade


def trainable(model):
    return {key: p for key, p in model.named_parameters() if p.requires_grad}


def build(root, seed, cfg):
    model = policy.load(root / "flan")
    policy.adapt(model, seed, cfg["layers"], cfg["rank"], cfg["alpha"])
    return model


def copy_policy(model):
    """Share frozen parameters by reference. Optimizers never see them."""
    return copy.deepcopy(model, {id(p): p for p in model.parameters() if not p.requires_grad})


def weight_id(model):
    sha = hashlib.sha256()
    for name, p in sorted(trainable(model).items()):
        sha.update(name.encode())
        sha.update(p.detach().numpy().astype("<f4", copy=False).tobytes())
    return sha.hexdigest()


def actions_id(tokens):
    return hashlib.sha256(tokens.astype("<i2").tobytes()).hexdigest()


def make_memory(model, batch):
    return policy.Memory.project(model, policy.encode(model, [x.ids for x in batch]))


class Learner:
    def __init__(self, model, cfg, lr):
        self.model = copy_policy(model)
        self.decoder = policy.Decoder(self.model, cfg["limit"])
        self.params = list(trainable(self.model).values())
        self.optimizer = torch.optim.AdamW(self.params, lr=lr, weight_decay=0.0, foreach=False)
        self.cfg = cfg

    def update(self, tk, seed, step, arm, batch, memory):
        self.optimizer.zero_grad(set_to_none=True)
        if self.cfg.get("collector") == "stream":
            from . import stream

            result = stream.collect(self.decoder, memory, tk, batch, seed, step, arm, self.cfg)
            draw, loss, observed = result.draw, result.loss, result.observed
            weights = torch.as_tensor(result.weights, dtype=draw.logp.dtype)
            lengths = draw.lengths
            work, barrier = lengths.sum(1), lengths.max(1)
            eos = self.model.config.eos_token_id
            stopped = (draw.tokens == eos).any(-1) | (lengths == self.cfg["limit"])
            outcomes = dict(
                rewards=result.rewards,
                finished=np.packbits(stopped, axis=1, bitorder="little")[:, 0],
            )
        else:
            tape = design.roll(seed, step, self.cfg)
            draw = policy.generate(self.decoder, memory, tape, self.cfg["temperature"])
            grades = grade(tk, batch, draw.tokens)
            choice = design.decision(seed, step, arm, draw.lengths, grades.reward)
            weights = torch.as_tensor(choice.weights, dtype=draw.logp.dtype)
            loss = -(draw.logp * weights).sum() / len(batch)
            observed, work, barrier = choice.observed, choice.work, choice.barrier
            outcomes = dict(flags=design.codes(grades))
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            self.params, self.cfg["clip_norm"], error_if_nonfinite=True
        )
        check(bool(torch.isfinite(loss)), "Nonfinite loss")
        self.optimizer.step()
        return {
            "lengths": draw.lengths.astype(np.uint8),
            **outcomes,
            "coefficients": weights.numpy(),
            "logp": draw.logp.detach().numpy(),
            "observed": np.packbits(observed, axis=1, bitorder="little")[:, 0],
            "work": work.astype(np.int16)
            if arm != "permuted"
            else np.full(len(batch), -1, np.int16),
            "barrier": barrier.astype(np.int16)
            if arm != "permuted"
            else np.full(len(batch), -1, np.int16),
            "nodes": np.uint16(draw.nodes),
            "norm": np.float32(norm.item()),
            "loss": np.float32(loss.item()),
            "actions": actions_id(draw.tokens),
            "model": weight_id(self.model),
        }
