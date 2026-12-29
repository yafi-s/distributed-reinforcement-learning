"""Optional small random Qwen3. This never downloads a tokenizer or weights."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hedge import qwen


class _Tokenizer:
    eos_token_id = 2

    def convert_tokens_to_ids(self, text):
        assert text == "<|endoftext|>"
        return 1

    def apply_chat_template(self, *args, **kwargs):
        return "ignored"

    def __call__(self, rows, **kwargs):
        assert len(rows) == 2
        return SimpleNamespace(
            input_ids=torch.tensor([[0, 0, 3, 4], [3, 5, 6, 7]]),
            attention_mask=torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]]),
        )

    def decode(self, row, **kwargs):
        return row


def test_cached_sampling_equals_unpadded_teacher_forcing(monkeypatch):
    tr = pytest.importorskip("transformers")
    torch.set_num_threads(1)
    torch.manual_seed(12)
    config = tr.Qwen3Config(
        vocab_size=16,
        num_hidden_layers=2,
        hidden_size=32,
        num_attention_heads=4,
        head_dim=8,
        num_key_value_heads=2,
        intermediate_size=64,
        eos_token_id=2,
        pad_token_id=0,
    )
    model = tr.Qwen3ForCausalLM(config).eval()
    # Record sampled terminal tokens too, so we can reconstruct the entire score.
    tokens = []
    sample = qwen.draw_score

    def capture(logits, u, temp):
        ids, residual = sample(logits, u, temp)
        tokens.append(ids.tolist())
        return ids, residual

    monkeypatch.setattr(qwen, "draw_score", capture)
    temp = 0.8
    rows, length, truncated, norm, bias = qwen.generate(model, _Tokenizer(), ["a", "b"], 7, temp, 5)
    assert truncated.any() and not truncated.all()
    for i, (prefix, choices) in enumerate(
        zip([[3, 4]] * 8 + [[3, 5, 6, 7]] * 8, np.array(tokens).T, strict=True)
    ):
        n = length[i]
        selected = choices[:n].tolist()
        assert rows[i] == (selected if truncated[i] else selected[:-1])
        assert (selected[-1] in (1, 2)) == (not truncated[i])
        assert not set(rows[i]).intersection([1, 2])
        x = torch.tensor([prefix + selected[:-1]])
        offset = torch.zeros(16, dtype=torch.float64, requires_grad=True)
        logits = model(x, use_cache=False).logits[0, -n:].double() / temp + offset
        lp = logits.log_softmax(dim=-1)[torch.arange(n), selected].sum()
        expected = torch.autograd.grad(lp, (model.model.norm.weight, offset))
        for grad, observed in zip(expected, [norm[i], bias[i]], strict=True):
            np.testing.assert_allclose(grad.numpy(), observed, rtol=2e-5, atol=1e-6)


@pytest.mark.parametrize("split", [True, False])
def test_reserved_cache_matches_every_reference_logit(split):
    tr = pytest.importorskip("transformers")
    from hedge.qwen_cpu import RolloutCache, reserved

    torch.set_num_threads(1)
    torch.manual_seed(775)
    model = tr.Qwen3ForCausalLM(
        tr.Qwen3Config(
            vocab_size=25,
            num_hidden_layers=2,
            hidden_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            intermediate_size=100,
            eos_token_id=2,
            pad_token_id=0,
        )
    ).eval()
    x = torch.randint(1, 25, (3, 34))
    x[1, :3] = 0
    suffix = torch.randint(1, 25, (24, 17))

    @torch.inference_mode()
    def run(use_reserved):
        mask = (x != 0).long()
        out = model(input_ids=x, attention_mask=mask, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        assert isinstance(cache, RolloutCache) == use_reserved
        cache.batch_repeat_interleave(8)
        if use_reserved:
            with pytest.raises(ValueError):
                cache.batch_repeat_interleave(8)
        mask = mask.repeat_interleave(8, 0)
        results = []
        for step in range(suffix.size(1)):
            mask = torch.cat([mask, torch.ones(24, 1, dtype=mask.dtype)], dim=1)
            out = model(
                input_ids=suffix[:, step : step + 1],
                attention_mask=mask,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            assert cache.get_seq_length() == mask.size(1)
            results.append(out.logits.clone())
        if use_reserved:
            with pytest.raises(ValueError):
                model(input_ids=suffix[:, 0:1], past_key_values=cache, use_cache=True)
        return torch.cat(results, dim=1)

    reference = run(False)
    with reserved(model, suffix.size(1) + 1, split_heads=split):
        accelerated = run(True)
    assert model.config._attn_implementation == "sdpa"
    torch.testing.assert_close(accelerated, reference, atol=0, rtol=0)
