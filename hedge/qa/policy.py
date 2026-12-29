"""T5 decoding with one encoder and cross-attention cache per question.

All sibling tickets share the question, never the decoder state. We compact
the self-attention state on EOS. Keeping the graph of *this* forward gives
the exact scores used to draw the answers, including the probability of EOS.
No behavior-policy checkpoint or post-selection re-scoring is necessary.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..wire import check

Pair = tuple[Tensor, Tensor]


def cpu():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    np.finfo(np.float32), np.finfo(np.float64)  # cache machine limits before FTZ
    torch.set_flush_denormal(True)


def load(folder: Path):
    from transformers import AutoModelForSeq2SeqLM

    model = AutoModelForSeq2SeqLM.from_pretrained(
        folder, local_files_only=True, use_safetensors=True, dtype=torch.float32
    )
    return model.requires_grad_(False).eval()


class Adapter(nn.Module):
    """Rank-r update to a frozen projection, with a zero initial residual."""

    def __init__(self, layer: nn.Linear, rank: int, scale: float):
        super().__init__()
        self.frozen = layer.requires_grad_(False)
        self.a = nn.Parameter(torch.empty(rank, layer.in_features))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.b = nn.Parameter(torch.zeros(layer.out_features, rank))
        self.scale = scale

    @property
    def weight(self):
        # HF T5LayerFF checks the output weight dtype before dispatch.
        return self.frozen.weight

    def forward(self, x):
        return self.frozen(x) + self.scale * F.linear(F.linear(x, self.a), self.b)


def adapt(model, seed: int, layers: int, rank: int, alpha: float) -> dict[str, nn.Parameter]:
    check(0 < layers <= len(model.decoder.block) and rank > 0 and alpha > 0, "Invalid LoRA")
    check(not any(isinstance(layer, Adapter) for layer in model.modules()), "Already adapted")
    model.requires_grad_(False)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for block in model.decoder.block[-layers:]:
            sa, ca, ff = block.layer
            for module, names in [
                (sa.SelfAttention, ("q", "v")),
                (ca.EncDecAttention, ("q", "o")),
                (ff.DenseReluDense, ("wo",)),
            ]:
                for name in names:
                    setattr(module, name, Adapter(getattr(module, name), rank, alpha / rank))
    model.eval()
    return {key: p for key, p in model.named_parameters() if p.requires_grad}


@torch.no_grad()
def encode(model, ids: list[list[int]]) -> Pair:
    check(len(ids) > 0 and all(len(x) > 0 for x in ids), "Empty input")
    size = max(map(len, ids))
    tokens = torch.tensor([x + [model.config.pad_token_id] * (size - len(x)) for x in ids])
    mask = torch.arange(size) < torch.tensor(list(map(len, ids)))[:, None]
    return model.encoder(input_ids=tokens, attention_mask=mask).last_hidden_state, mask


def _heads(x, n):
    return x.unflatten(-1, (n, -1)).transpose(1, 2)


def _combine(x):
    return x.transpose(1, 2).flatten(2)


@dataclass
class Memory:
    kv: list[Pair]  # one [questions, heads, source positions, d_kv] pair per layer
    padding: Tensor  # bool. True means the position is visible

    @classmethod
    @torch.no_grad()
    def project(cls, model, inputs: Pair):
        values, mask = inputs
        kv = []
        for block in model.decoder.block:
            a = block.layer[1].EncDecAttention
            check(
                not any(p.requires_grad for m in (a.k, a.v) for p in m.parameters()),
                "Trainable cross KV",
            )
            kv.append((_heads(a.k(values), a.n_heads), _heads(a.v(values), a.n_heads)))
        return cls(kv, mask[:, None, None, :])


class Decoder:
    """Incremental, CPU fp32 forward using the loaded T5 modules in eval mode."""

    def __init__(self, model, limit: int):
        cfg = model.config
        check(
            limit > 0 and not model.training and not cfg.tie_word_embeddings,
            "Expected untied T5 in eval mode",
        )
        self.limit, self.model = limit, model
        attention = model.decoder.block[0].layer[0].SelfAttention
        check(not attention.relative_attention_bias.weight.requires_grad, "Trainable position bias")
        self.bias = attention.compute_bias(limit, limit).detach()

    def step(
        self, memory: Memory, tokens: Tensor, state: list[Pair], slots: Tensor, n: int, pos: int
    ) -> tuple[Tensor, list[Pair]]:
        """Advance all live slots by one token. T5 uses unscaled attention scores."""
        batch = len(memory.padding)
        x = self.model.shared(tokens[:, None])
        bias = self.bias[:, :, pos : pos + 1, : pos + 1]
        updated = []
        for i, block in enumerate(self.model.decoder.block):
            sa, ca, ff = block.layer
            a = sa.SelfAttention
            z = sa.layer_norm(x)
            q, k, v = (_heads(f(z), a.n_heads) for f in (a.q, a.k, a.v))
            if pos:
                k = torch.cat((state[i][0], k), dim=2)
                v = torch.cat((state[i][1], v), dim=2)
            updated.append((k, v))
            ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, scale=1.0)
            x = x + a.o(_combine(ctx))

            a = ca.EncDecAttention
            q = a.q(ca.layer_norm(x)).squeeze(1)
            # Zero-fill missing queries only. Copying cross K/V to every ticket
            # would multiply memory traffic by n on long passages.
            q = q.new_zeros((batch * n, q.size(-1))).index_copy(0, slots, q)
            queries = _heads(q.view(batch, n, -1), a.n_heads)
            out = _combine(
                F.scaled_dot_product_attention(
                    queries, *memory.kv[i], attn_mask=memory.padding, scale=1.0
                )
            ).flatten(0, 1)
            out = out.index_select(0, slots)
            x = ff(x + a.o(out[:, None, :]))
        return self.model.lm_head(self.model.decoder.final_layer_norm(x[:, 0])), updated


@dataclass
class Draw:
    tokens: np.ndarray  # [questions, tickets, limit], -1 after the first EOS
    logp: Tensor  # [questions, tickets], sum over actions up to and including EOS

    nodes: int  # number of distinct prefix evaluations across all prompts

    @property
    def lengths(self):
        return (self.tokens >= 0).sum(-1)


def sample(logits: Tensor, u: Tensor, group: Tensor, columns: Tensor, n: int) -> Tensor:
    """Each active ticket has its own uniform. Siblings can share a prefix CDF."""
    cdf = logits.detach().softmax(-1).cumsum(-1, dtype=torch.float64)
    targets = cdf.new_zeros(len(cdf), n)
    targets[group, columns] = u * cdf[group, -1]
    token = torch.searchsorted(cdf, targets, right=True)[group, columns]
    check(bool((token < logits.size(1)).all()), "Nonfinite score or invalid uniform")
    return token


def generate(
    decoder: Decoder,
    memory: Memory,
    uniforms: np.ndarray,
    temperature: float,
    greedy_first: bool = False,
) -> Draw:
    batch, n, limit = uniforms.shape
    check(batch == len(memory.padding) and n > 0 and 0 < limit <= decoder.limit, "Invalid tape")
    check(
        np.isfinite(temperature) and temperature > 0 and ((uniforms >= 0) & (uniforms < 1)).all(),
        "Invalid draw",
    )
    cfg = decoder.model.config
    tape = torch.as_tensor(uniforms, dtype=torch.float64).reshape(-1, limit)
    slots = torch.arange(batch * n)
    history = torch.full((batch * n, limit), -1, dtype=torch.long)
    # Each root belongs to one question. Distinct parent IDs never merge,
    # even if their most recent action is the same token.
    group = slots // n
    representatives = slots[::n]
    tokens = torch.full_like(representatives, cfg.decoder_start_token_id)
    score = torch.zeros(len(slots))
    state, nodes = [], 0
    for pos in range(limit):
        nodes += len(tokens)
        logits, state = decoder.step(memory, tokens, state, representatives, n, pos)
        logits = logits / temperature
        column = slots % n
        actions = sample(logits, tape[slots, pos], group, column, n)
        if greedy_first:
            choose_top = column == 0
            actions[choose_top] = logits[group[choose_top]].argmax(-1)
        history[slots, pos] = actions
        logp = logits.log_softmax(-1)[group, actions]
        score = score.index_add(0, slots, logp)
        if pos + 1 == limit:
            break
        keep = actions != cfg.eos_token_id
        slots = slots[keep]
        if not len(slots):
            break
        key = group[keep] * cfg.vocab_size + actions[keep]
        unique, group = torch.unique(key, sorted=True, return_inverse=True)
        tokens = unique % cfg.vocab_size
        parents = unique // cfg.vocab_size
        state = [(k.index_select(0, parents), v.index_select(0, parents)) for k, v in state]
        # Give each node one distinct slot of the correct question for
        # cross-attention. Using min makes this definition independent of ties.
        representatives = torch.full_like(tokens, batch * n)
        representatives.scatter_reduce_(0, group, slots, "amin")
    return Draw(history.view(batch, n, limit).numpy(), score.view(batch, n), nodes)
