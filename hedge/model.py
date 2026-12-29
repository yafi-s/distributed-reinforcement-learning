"""A small causal decoder with explicit, per-layer KV state for sampling."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .tasks import Task

KV = tuple[Tensor, Tensor]
Cache = list[KV]


@dataclass(frozen=True)
class Shape:
    width: int = 144
    layers: int = 4
    heads: int = 4

    def __post_init__(self):
        if min(self.width, self.heads, self.layers) < 1 or self.width % self.heads:
            raise ValueError("Choose a positive width divisible by the number of heads")


class Block(nn.Module):
    def __init__(self, shape: Shape):
        super().__init__()
        d = shape.width
        self.heads = shape.heads
        self.norm_attn = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.mix = nn.Linear(d, d, bias=False)
        self.norm_mlp = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: Tensor, previous: KV | None) -> tuple[Tensor, KV]:
        b, t, d = x.shape
        q, k, v = (
            self.qkv(self.norm_attn(x))
            .view(b, t, 3, self.heads, d // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        if previous is not None:
            if t != 1:
                raise ValueError("Incremental decode requires one new token")
            k = torch.cat([previous[0], k], dim=2)
            v = torch.cat([previous[1], v], dim=2)
        # With a single new query the whole cache is visible, including that token.
        a = F.scaled_dot_product_attention(q, k, v, is_causal=previous is None)
        x = x + self.mix(a.transpose(1, 2).reshape(b, t, d))
        return x + self.ffn(self.norm_mlp(x)), (k, v)


class Policy(nn.Module):
    """The last prompt token predicts the first action. No dropout."""

    def __init__(self, task: Task, shape: Shape = Shape()):
        super().__init__()
        self.task = task
        self.shape = shape
        self.word = nn.Embedding(task.vocab + task.actions, shape.width)
        self.position = nn.Embedding(task.prompt_size + task.horizon, shape.width)
        self.layers = nn.ModuleList(Block(shape) for _ in range(shape.layers))
        self.output = nn.Sequential(
            nn.LayerNorm(shape.width), nn.Linear(shape.width, task.actions, bias=False)
        )
        self.register_buffer("mask", torch.from_numpy(task.legal.copy()), persistent=False)
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def hidden(self, tokens: Tensor, cache: Cache | None = None) -> tuple[Tensor, Cache]:
        offset = 0 if cache is None else cache[0][0].size(2)
        x = self.word(tokens) + self.position.weight[offset : offset + tokens.size(1)]
        next_cache = []
        for j, layer in enumerate(self.layers):
            x, kv = layer(x, None if cache is None else cache[j])
            next_cache.append(kv)
        return x, next_cache

    def logits(self, prompts: Tensor, actions: Tensor, legal_ids: Tensor) -> Tensor:
        prev = actions[:, :-1].clamp_min(0) + self.task.vocab
        x, _ = self.hidden(torch.cat([prompts, prev], dim=1))
        y = self.output(x[:, self.task.prompt_size - 1 :])
        return y.masked_fill(~self.mask[legal_ids], -torch.inf)

    def forward(self, prompts: Tensor, actions: Tensor, legal_ids: Tensor) -> Tensor:
        """Sequence log probabilities. Padding (-1) contributes exactly zero."""
        y = self.logits(prompts, actions, legal_ids)
        loss = F.cross_entropy(
            y.flatten(0, 1), actions.flatten(), reduction="none", ignore_index=-1
        )
        return -loss.view_as(actions).sum(dim=1)

    def next(self, tokens: Tensor, cache: Cache | None, legal_ids: Tensor) -> tuple[Tensor, Cache]:
        x, kv = self.hidden(tokens, cache)
        logits = self.output(x[:, -1]).masked_fill(~self.mask[legal_ids], -torch.inf)
        return logits, kv


def configure(seed: int, threads: int = 1) -> None:
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
