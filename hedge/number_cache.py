"""Compile a constrained Qwen3 decoder and test it against ordinary forwards.

The cache contains pre-scale hidden states for the question and each expandable
prefix. Each prompt is run once with caching, then branched nine ways. Verification
uses full histories separately and backpropagates through the model's actual norm.
"""

from __future__ import annotations

import argparse
import re
import time
import unicodedata
from decimal import Decimal
from pathlib import Path

import numpy as np
import torch

from . import qwen
from .model import configure
from .number_train import project, restricted
from .numbers import filename
from .records import system
from .wire import check, dump, read, sha


def eligible(data, split):
    import duckdb

    with duckdb.connect(config={"threads": 1}) as con:
        rows = con.execute(
            "SELECT question, answer FROM read_parquet(?, file_row_number=true) ORDER BY file_row_number",
            [str(data / f"{split}.parquet")],
        ).fetchall()
    out = {}
    for i, (prompt, answer) in enumerate(rows):
        target = Decimal(answer.rsplit("####", 1)[1].strip().replace(",", ""))
        if target == int(target) and 0 <= target < 100:
            out[i] = (prompt, int(target))
    return out


def data_split(data, cfg):
    train, test = (eligible(data, s) for s in ("train", "test"))
    order = np.random.default_rng(cfg["split_seed"]).permutation(list(train)).tolist()
    check(len(train) == 4964 and len(test) == cfg["test_size"], "Mismatched source counts")
    m = cfg["reserve"]
    subsets = dict(reserve=order[:m], train=order[m : m + cfg["train_size"]], test=list(test))
    meta, prompts = {}, {}
    for split, ids in subsets.items():
        rows = test if split == "test" else train
        meta[split] = dict(indices=ids, targets=[rows[i][1] for i in ids])
        prompts[split] = [rows[i][0] for i in ids]
    disjoint(prompts["train"], prompts["test"])
    return meta, prompts


def disjoint(train, test):
    """Rule out exact normalized text matches in these two selected splits."""
    rows = [*train, *test]
    keys = [
        " ".join(re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKC", s).casefold()))
        for s in rows
    ]
    check(len(set(keys)) == len(keys) and all(keys), "Repeated or empty normalized question")


def open_model(data):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(data, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        data, dtype=torch.float32, local_files_only=True, attn_implementation="sdpa"
    ).eval()
    model.requires_grad_(False)
    return tokenizer, model


def vocabulary(tokenizer):
    ids = []
    for i in range(10):
        unit = tokenizer.encode(str(i), add_special_tokens=False)
        check(len(unit) == 1, "Each decimal digit must be one token")
        ids.extend(unit)
    ids.append(tokenizer.eos_token_id)
    check(len(set(ids)) == 11, "Duplicate digit or end token")
    # Ensure the grammar really is decimal under concatenation.
    for i in range(100):
        target = [ids[int(c)] for c in str(i)]
        check(tokenizer.encode(str(i), add_special_tokens=False) == target, "Non-canonical numeral")
    return ids


def tokenize(tokenizer, questions, instruction):
    texts = [
        tokenizer.apply_chat_template(
            [dict(role="user", content=q + instruction)],
            enable_thinking=False,
            add_generation_prompt=True,
            tokenize=False,
        )
        for q in questions
    ]
    return tokenizer(texts, add_special_tokens=False).input_ids


def padded(tokens, pad):
    size = max(map(len, tokens))
    x = torch.full((len(tokens), size), pad, dtype=torch.long)
    mask = torch.zeros_like(x)
    for i, t in enumerate(tokens):
        x[i, -len(t) :] = torch.tensor(t)
        mask[i, -len(t) :] = 1
    return x, mask, (mask.cumsum(1) - 1).clamp_min(0)


@torch.inference_mode()
def compile_prefixes(model, prompts, vocab, pad):
    """One ordinary prefill and nine one-token branches per question."""
    x, mask, pos = padded(prompts, pad)
    z = []

    def capture(layer, inputs):
        u = inputs[0][:, -1].float()
        z.append(u * torch.rsqrt(u.square().mean(-1, keepdim=True) + layer.variance_epsilon))

    hook = model.model.norm.register_forward_pre_hook(capture)
    try:
        main = model.model(input_ids=x, attention_mask=mask, position_ids=pos, use_cache=True)
        cache = main.past_key_values
        cache.batch_repeat_interleave(9)
        branch = torch.tensor(vocab[1:10]).repeat(len(prompts))[:, None]
        positions = mask.sum(1, keepdim=True).repeat_interleave(9, dim=0)
        mask = torch.cat((mask, torch.ones_like(mask[:, :1])), dim=1).repeat_interleave(9, dim=0)
        model.model(
            input_ids=branch,
            attention_mask=mask,
            position_ids=positions,
            past_key_values=cache,
            use_cache=True,
        )
    finally:
        hook.remove()
    check(len(z) == 2, "Unexpected RMSNorm invocation count")
    return torch.cat([z[0][:, None, :], z[1].reshape(len(prompts), 9, -1)], dim=1).clone().numpy()


def readout(model, vocab):
    return (model.model.norm.weight.detach().clone(), model.lm_head.weight.detach()[vocab].clone())


def compare_model(model, prompts, vocab, pad, delta):
    """Independent teacher forcing of every prefix, with backward through real gamma.

    The score probe averages log probabilities with fixed positive weights
    that cover both short and long continuations.
    """
    z = torch.from_numpy(compile_prefixes(model, prompts, vocab, pad)).double()
    base, head = readout(model, vocab)
    gamma = (base.double() + torch.as_tensor(delta, dtype=torch.double)).requires_grad_(True)
    _, _, cached = project(z, gamma, head.double())
    # Fixed probe includes every numerical class at positive weight. It is
    # independent of the answer keys on the reserved rows.
    probe = torch.arange(1, 101, dtype=torch.double)
    probe /= probe.sum()
    grad = torch.autograd.grad((cached * probe).sum(1).mean(), gamma)[0]
    sequences = [p + tail for p in prompts for tail in [[], *[[i] for i in vocab[1:10]]]]
    ids, mask, pos = padded(sequences, pad)
    scale = model.model.norm.weight
    old_grad = scale.requires_grad
    try:
        with torch.no_grad():
            scale.copy_(gamma)
        scale.requires_grad_(True)
        raw = model(
            input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False, logits_to_keep=1
        )
        _, _, full = restricted(raw.logits[:, -1, vocab].double().reshape(len(prompts), 10, 11))
        actual = torch.autograd.grad((full * probe).sum(1).mean(), scale)[0].double()
    finally:
        with torch.no_grad():
            scale.copy_(base)
        scale.requires_grad_(old_grad)
    error = float(((grad - actual).norm() / actual.norm().clamp_min(1e-12)).item())
    prob = float((cached.detach().exp() - full.detach().exp()).abs().max())
    check(error < 0.002 and prob < 0.002, "Cached and teacher-forced readouts disagree")
    return dict(
        prompts=len(prompts),
        prefixes=len(sequences),
        relative_score_error=error,
        max_probability_error=prob,
        score_norm=float(actual.norm()),
    )


def _save(path, array):
    temp = path.with_suffix(".partial")
    with temp.open("wb") as f:
        np.save(f, array, allow_pickle=False)
    temp.replace(path)


def collect(model, prompts, vocab, pad, folder, size, split):
    # Length sorting limits left padding. Restore original split order before RL.
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    xs = [prompts[i] for i in order]
    parts = folder / "parts"
    parts.mkdir(exist_ok=True)
    start = time.monotonic()
    states = []
    for i in range(0, len(order), 64):
        end = min(i + 64, len(xs))
        dst = parts / f"{split}-{i}.npy"
        if not dst.exists():
            blocks = [
                compile_prefixes(model, xs[j : min(j + size, end)], vocab, pad)
                for j in range(i, end, size)
            ]
            _save(dst, np.concatenate(blocks))
        states.append(np.load(dst, allow_pickle=False))
        print(split, end, len(xs), f"{time.monotonic() - start:.2f}s", flush=True)
    all_z = np.concatenate(states)[np.argsort(order)]
    check(all_z.shape == (len(xs), 10, 1024) and np.isfinite(all_z).all(), "Invalid hidden states")
    _save(folder / f"{split}.npy", all_z)


def run(args, cfg):
    import transformers

    configure(601, threads=args.threads)
    qwen.sources(args.data, args.fetch)
    meta, questions = data_split(args.data, cfg)
    tok, model = open_model(args.data)
    ids = vocabulary(tok)
    pad = tok.pad_token_id
    prompts = tokenize(tok, questions["reserve"][:4], cfg["instruction"])
    print("Reserved prefixes", list(map(len, prompts)), flush=True)
    base, head = readout(model, ids)
    check(base.shape == (1024,) and head.shape == (11, 1024), "Wrong readout")
    if args.validate_fit:
        fitted = args.validate_fit
        check(sha(args.cache / "inputs.json") == sha(fitted / "inputs.json"), "Wrong cache")
        trial = filename("high", cfg["seeds"][0], "audit")
        with np.load(fitted / "trials" / trial, allow_pickle=False) as z:
            delta = z["delta"]
        result = compare_model(model, prompts, ids, pad, delta)
        result.update(trial=trial, sha256=sha(fitted / "trials" / trial))
        dump(fitted / "full-model-check.json", result)
        print("Fitted check", result)
        return
    if args.pilot:
        seq = tokenize(tok, questions["reserve"], cfg["instruction"])
        for size in (2, 4, 8):
            start = time.monotonic()
            for j in range(0, 8, size):
                compile_prefixes(model, seq[j : j + size], ids, pad)
            print(
                "Pilot",
                size,
                round(time.monotonic() - start, 2),
                "seconds for 8 questions",
                flush=True,
            )
        print(compare_model(model, prompts, ids, pad, np.zeros_like(base)))
        return
    folder = args.cache
    folder.mkdir(parents=True, exist_ok=True)
    policy = dict(
        rows=meta,
        config=cfg,
        sources=qwen.DIGESTS,
        vocab=ids,
        pad=pad,
        threads=args.threads,
        batch=args.batch,
        transformers=transformers.__version__,
        torch=str(torch.__version__),
    )
    if (folder / "protocol.json").exists():
        check(read(folder / "protocol.json") == policy, "Cache settings changed")
    else:
        check(not (folder / "parts").exists(), "Missing cache generation metadata")
        dump(folder / "protocol.json", policy)
        dump(folder / "system.json", system())
    check0 = compare_model(model, prompts, ids, pad, np.zeros_like(base))
    print("Initial check", check0, flush=True)
    _save(folder / "gamma.npy", base.numpy())
    _save(folder / "head.npy", head.numpy())
    stats = {}
    for split in ("train", "test"):
        seq = tokenize(tok, questions[split], cfg["instruction"])
        sizes = list(map(len, seq))
        stats[split] = {"tokens": sum(sizes), "longest": max(sizes)}
        collect(model, seq, ids, pad, folder, args.batch, split)
    digests = {k: sha(folder / f"{k}.npy") for k in ("head", "gamma", "train", "test")}
    dump(folder / "inputs.json", dict(**policy, arrays=digests, stats=stats, initial=check0))
    print(stats, digests, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("cache", type=Path)
    cli.add_argument("--fetch", action="store_true")
    cli.add_argument("--threads", type=int, default=3)
    cli.add_argument("--batch", type=int, default=2)
    cli.add_argument("--config", type=Path, default=Path("configs/numbers.json"))
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--validate-fit", type=Path)
    args = cli.parse_args()
    run(args, read(args.config))
