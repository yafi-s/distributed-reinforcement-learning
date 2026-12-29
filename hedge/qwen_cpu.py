"""A bounded, append-only Qwen3 KV cache for the pinned CPU measurement.

Standard dynamic concatenation touches the full cache on every step. Keep
a reserved buffer and expose just the written prefix. For single queries,
route the two query heads that share each KV head through two SDPA calls.
This avoids materializing a second copy of every key and value on each read.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch
from torch.nn import functional as F
from transformers import DynamicCache
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
from transformers.modeling_utils import AttentionInterface


class RolloutCache(DynamicCache):
    """Support one prefill, one expansion and monotone one-token appends."""

    def __init__(self, config, cap):
        super().__init__(config=config)
        self.storage = []
        self.cap = cap

    def batch_repeat_interleave(self, repeats):
        if self.storage or repeats < 1 or self.cap < 1:
            raise ValueError("Expected a single valid expansion")
        prefix = self.get_seq_length()
        if not prefix:
            raise ValueError("Prefill before expanding a rollout")

        def reserve(x):
            b, h, t, d = x.shape
            if t != prefix or x.device.type != "cpu":
                raise ValueError("Expected uniform CPU prefix")
            buf = x.new_empty((b * repeats, h, t + self.cap - 1, d))
            buf[:, :, :t].unflatten(0, (b, repeats)).copy_(x[:, None])
            return buf

        for layer in self.layers:
            k, v = reserve(layer.keys), reserve(layer.values)
            self.storage.append((k, v))
            layer.keys, layer.values = k[:, :, :prefix], v[:, :, :prefix]

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        if not self.storage:
            return super().update(key_states, value_states, layer_idx, cache_kwargs)
        layer = self.layers[layer_idx]
        t = layer.get_seq_length()
        k, v = self.storage[layer_idx]
        if (
            t >= k.size(2)
            or key_states.shape != k[:, :, t : t + 1].shape
            or value_states.shape != key_states.shape
        ):
            raise ValueError("Invalid single-token cache append")
        k[:, :, t : t + 1].copy_(key_states)
        v[:, :, t : t + 1].copy_(value_states)
        layer.keys, layer.values = k[:, :, : t + 1], v[:, :, : t + 1]
        return layer.keys, layer.values


def grouped_sdpa(
    module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kwargs
):
    """Match the CPU SDPA path while retaining one KV head per pair of queries."""
    if (
        query.size(2) != 1
        or query.size(1) != 2 * key.size(1)
        or attention_mask is None
        or attention_mask.ndim != 4
        or attention_mask.size(1) != 1
        or dropout
        or is_causal
        or query.device.type != "cpu"
    ):
        return sdpa_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            dropout=dropout,
            scaling=scaling,
            is_causal=is_causal,
            **kwargs,
        )
    mask = attention_mask[..., : key.size(2)]
    parts = [
        F.scaled_dot_product_attention(
            query[:, i::2], key, value, attn_mask=mask, is_causal=False, scale=scaling
        )
        for i in (0, 1)
    ]
    return torch.stack(parts, dim=2).flatten(1, 2).transpose(1, 2).contiguous(), None


@contextmanager
def reserved(model, cap, *, split_heads=True):
    """Apply to a single evaluation model within one rollout process."""
    if (
        model.training
        or model.config.model_type != "qwen3"
        or model.config._attn_implementation != "sdpa"
    ):
        raise ValueError("Expected an evaluation-mode Qwen3 using SDPA")

    def inject(module, args, kwargs):
        if kwargs.get("use_cache") and kwargs.get("past_key_values") is None:
            kwargs["past_key_values"] = RolloutCache(module.config, cap)
        return args, kwargs

    if split_heads:
        AttentionInterface.register("hedge_cpu", grouped_sdpa)
        AttentionMaskInterface.register("hedge_cpu", sdpa_mask)
        model.set_attn_implementation("hedge_cpu")
    hook = model.model.register_forward_pre_hook(inject, with_kwargs=True)
    try:
        yield
    finally:
        hook.remove()
        if split_heads:
            model.set_attn_implementation("sdpa")
