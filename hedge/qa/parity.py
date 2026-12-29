"""Compare prefix-sharing generation to the reference Hugging Face T5 forward."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ..wire import check, dump
from . import data, policy


def full_scores(model, ids, tokens, temperature):
    """One unpadded source per call. Causal attention ignores trailing padding."""
    b, n, length = tokens.shape
    result, all_logits = [], []
    start = model.config.decoder_start_token_id
    for source, answers in zip(ids, tokens, strict=True):
        inputs = torch.tensor(source).expand(n, -1)
        left = torch.full((n, 1), start, dtype=torch.long)
        decoder_ids = torch.cat((left, answers[:, :-1].clamp_min(0)), dim=1)
        logits = model(input_ids=inputs, decoder_input_ids=decoder_ids, use_cache=False).logits
        all_logits.append(logits.detach())
        losses = F.cross_entropy(
            (logits / temperature).flatten(0, 1),
            answers.flatten(),
            ignore_index=-1,
            reduction="none",
        )
        result.append(-losses.view(n, length).sum(1))
    return torch.stack(result), torch.stack(all_logits)


def compare(decoder, params, ids, tape, temperature):
    model = decoder.model
    memory = policy.Memory.project(model, policy.encode(model, ids))
    draw = policy.generate(decoder, memory, tape, temperature)
    tokens = torch.from_numpy(draw.tokens)
    weights = torch.randn(draw.logp.shape, generator=torch.Generator().manual_seed(241))
    weights -= weights.mean(1, keepdim=True)
    score = (draw.logp * weights).sum()
    predicted = torch.autograd.grad(score, tuple(params.values()))
    reference, logits = full_scores(model, ids, tokens, temperature)
    expected = torch.autograd.grad((reference * weights).sum(), tuple(params.values()))
    a, b = [torch.cat([x.flatten() for x in v]) for v in (predicted, expected)]
    mask = tokens >= 0
    # Reuse each action uniform against the independent teacher-forced logits.
    ref_logits = logits[mask]
    cdf = (ref_logits / temperature).softmax(-1).cumsum(-1, dtype=torch.float64)
    target = torch.from_numpy(tape)[mask] * cdf[:, -1]
    actions = torch.searchsorted(cdf, target[:, None], right=True).squeeze(1)
    with torch.no_grad():
        dense_logits = []
        slots = torch.arange(len(ids) * tape.shape[1])
        prev = torch.full_like(slots, model.config.decoder_start_token_id)
        kv = []
        for i in range(int(draw.lengths.max())):
            step, kv = decoder.step(memory, prev, kv, slots, tape.shape[1], i)
            dense_logits.append(step)
            prev = tokens[:, :, i].flatten().clamp_min(0)
        dense = torch.stack(dense_logits, 1).reshape(*mask.shape[:2], len(dense_logits), -1)
    error = dense[mask[:, :, : len(dense_logits)]] - ref_logits
    stats = dict(
        tokens=int(mask.sum()),
        prefix_nodes=draw.nodes,
        changed_actions=int((tokens[mask] != actions).sum()),
        max_logit_abs=float(error.abs().max()),
        max_sequence_logprob_abs=float((reference.detach() - draw.logp.detach()).abs().max()),
        relative_gradient_l2=float((a - b).norm() / b.norm()),
        cosine=float(F.cosine_similarity(a.double(), b.double(), dim=0)),
        gradient_norm=float(b.norm()),
    )
    check(stats["changed_actions"] == 0, f"Different samples {stats}")
    check(
        stats["relative_gradient_l2"] < 0.0002
        and stats["max_sequence_logprob_abs"] < 0.001
        and stats["max_logit_abs"] < 0.002,
        f"Reference mismatch {stats}",
    )
    return stats


def audit(root, output):
    policy.cpu()
    data.fetch(root)
    model = policy.load(root / "flan")
    params = policy.adapt(model, 9321, 4, 8, 16)
    decoder = policy.Decoder(model, 20)
    rows = data.questions(root, "pilot", [0, 3, 6, 10])
    ids = [row.ids for row in rows]
    tape = np.random.default_rng(6789).random((len(rows), 8, 20))
    stats = {}
    for stage in ("zero", "nonzero"):
        if stage == "nonzero":
            with torch.no_grad():
                generator = torch.Generator().manual_seed(831)
                for name, v in params.items():
                    if name.endswith(".b"):
                        v.normal_(std=0.012, generator=generator)
        stats[stage] = compare(decoder, params, ids, tape, 1.0)
        print(stage, stats[stage], flush=True)
    dump(output, stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit(args.root, args.output)
