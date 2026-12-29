"""A frozen Qwen3 policy on GSM8K. Optional, offline after the initial fetch.

No reward-model API. We sample on the CPU and keep per-prompt Gram matrices,
lengths and binary verifier outcomes. Model outputs are not published.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import time
import urllib.request
from decimal import Decimal
from pathlib import Path

import numpy as np
import torch

from .diagnostic import compact
from .records import checksum, system, write_json

MODEL = "Qwen/Qwen3-0.6B/resolve/c1899de289a04d12100db370d81485cdf75e47ca/"
GSM = "datasets/openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main/"
DIGESTS = {
    "model.safetensors": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "config.json": "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
    "generation_config.json": "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2",
    "test.parquet": "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",
    "train.parquet": "ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d",
}
INSTRUCTION = "\nShow your work briefly. Finish with a line containing #### followed by just the numeric answer."
NUMBER = r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
STRICT = re.compile(r"(?:^|\n)\s*####\s*\$?(" + NUMBER + r")\s*\.?\s*$")
LOOSE = re.compile(NUMBER)


def verify(text: str, target: str) -> tuple[int, int]:
    """Exact numeric comparison. The final-number fallback is a sensitivity check."""
    gold = Decimal(target.strip().replace(",", ""))
    match = STRICT.search(text)
    numbers = LOOSE.findall(text)
    return (
        int(bool(match) and Decimal(match[1].replace(",", "")) == gold),
        int(bool(numbers) and Decimal(numbers[-1].replace(",", "")) == gold),
    )


def sources(folder: Path, fetch: bool):
    folder.mkdir(parents=True, exist_ok=True)
    for file, sha in DIGESTS.items():
        path = folder / file
        if not path.exists() and fetch:
            name = (
                GSM + file.removesuffix(".parquet") + "-00000-of-00001.parquet"
                if file.endswith("parquet")
                else MODEL + file
            )
            tmp = path.with_suffix(".download")
            with (
                urllib.request.urlopen("https://huggingface.co/" + name, timeout=300) as src,
                tmp.open("wb") as dst,
            ):
                shutil.copyfileobj(src, dst)
            if checksum(tmp) != sha:
                raise ValueError(f"Download mismatch for {file}")
            tmp.replace(path)
        if not path.exists() or checksum(path) != sha:
            raise ValueError(f"Missing or changed {path}. Use --fetch with an empty directory")


def draw_score(logits: torch.Tensor, u: torch.Tensor, temperature: float):
    """Exact softmax draw and score for additive *post-temperature* logit offsets."""
    p = torch.softmax(logits.double() / temperature, dim=-1)
    cdf = p.cumsum(dim=-1)
    selected = torch.searchsorted(cdf, u[:, None] * cdf[:, -1:], right=True)
    selected.clamp_(max=p.size(1) - 1)
    g = -p
    g.scatter_add_(1, selected, torch.ones_like(selected, dtype=g.dtype))
    return selected[:, 0], g


def features(model, **kwargs):
    """Read the final RMS-normalized state before multiplication by gamma."""
    saved = []

    def capture(layer, inputs):
        x = inputs[0][:, -1].float()
        scale = torch.rsqrt(x.square().mean(-1, keepdim=True) + layer.variance_epsilon)
        saved.append(x * scale)

    handle = model.model.norm.register_forward_pre_hook(capture)
    try:
        out = model(**kwargs)
    finally:
        handle.remove()
    if len(saved) != 1:
        raise RuntimeError("Expected exactly one Qwen3 final norm")
    return out, saved[0]


def norm_score(residual, normalized, lm_head, temperature):
    """Derivative w.r.t. Qwen3's final RMSNorm scale, holding actions fixed.

    This layer comes after all KV updates. Its contribution to the sequence
    log likelihood is the sum of its per-position contributions. Multiplying
    by the frozen head in float32 matches the forward pass precision.
    """
    return (residual.to(lm_head.dtype) @ lm_head).double() * normalized.double() / temperature


@torch.inference_mode()
def generate(model, tok, queries, cap, temperature, seed):
    """Prefill once per question. The cached prefix is expanded over eight answers."""
    templated = [
        tok.apply_chat_template(
            [dict(role="user", content=q + INSTRUCTION)],
            enable_thinking=False,
            add_generation_prompt=True,
            tokenize=False,
        )
        for q in queries
    ]
    batch = tok(templated, return_tensors="pt", padding=True, add_special_tokens=False)
    mask = batch.attention_mask
    positions = (mask.cumsum(1) - 1).clamp_min(0)
    out, z = features(
        model,
        input_ids=batch.input_ids,
        attention_mask=mask,
        position_ids=positions,
        use_cache=True,
        logits_to_keep=1,
    )
    cache = out.past_key_values
    cache.batch_repeat_interleave(8)
    logits = out.logits[:, -1].repeat_interleave(8, dim=0)
    mask = mask.repeat_interleave(8, dim=0)
    z = z.repeat_interleave(8, dim=0)
    n = len(logits)
    uniforms = torch.from_numpy(np.random.default_rng(seed).random((cap, n)))
    active = torch.ones(n, dtype=torch.bool)
    lengths = torch.zeros(n, dtype=torch.long)
    bias_scores = torch.zeros_like(logits, dtype=torch.float64)
    scores = torch.zeros_like(z, dtype=torch.float64)
    answers = torch.full((n, cap), tok.eos_token_id, dtype=torch.long)
    eos = torch.tensor([tok.eos_token_id, tok.convert_tokens_to_ids("<|endoftext|>")])
    for step in range(cap):
        y, g = draw_score(logits, uniforms[step], temperature)
        g *= active[:, None]
        bias_scores.add_(g)
        scores.add_(norm_score(g, z, model.lm_head.weight, temperature))
        answers[active, step] = y[active]
        lengths += active.long()
        active &= ~torch.isin(y, eos)
        if not active.any() or step == cap - 1:
            break
        mask = torch.cat([mask, torch.ones(n, 1, dtype=mask.dtype)], dim=1)
        out, z = features(
            model,
            input_ids=answers[:, step : step + 1],
            past_key_values=cache,
            attention_mask=mask,
            position_ids=mask.sum(1, keepdim=True) - 1,
            use_cache=True,
            logits_to_keep=1,
        )
        cache = out.past_key_values
        logits = out.logits[:, -1]
    # Keep unexpected special tokens visible to the parser. Strip terminal EOS only.
    texts = [
        tok.decode(row[: int(length) - int(not alive)].tolist(), skip_special_tokens=False)
        for row, length, alive in zip(answers, lengths, active, strict=True)
    ]
    return texts, lengths.numpy(), active.numpy(), scores.numpy(), bias_scores.numpy()


def _pack(path, rows, directions):
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f, **{key: np.stack([r[key] for r in rows]) for key in rows[0]}, directions=directions
        )
    tmp.replace(path)


def sample_bank(path, model, tok, indices, source, cap, temp, seed, offset):
    started = time.perf_counter()
    queries = [source[i][0] for i in indices]
    texts, length, trunc, scores, biases = generate(
        model, tok, queries, cap, temp, [seed, offset, 1]
    )
    rows = []
    directions = 0.0
    for i, index in enumerate(indices):
        target = source[index][1].rsplit("####", 1)[1]
        sl = slice(i * 8, i * 8 + 8)
        y, loose = np.array([verify(t, target) for t in texts[sl]], dtype=np.int8).T
        row, direction = compact(
            y, scores[sl], length[sl], np.random.default_rng([seed, int(index), 2])
        )
        row.update(
            loose=loose, truncated=trunc[sl], index=index, bias_gram=biases[sl] @ biases[sl].T
        )
        rows.append(row)
        directions = directions + direction
    _pack(path, rows, directions)
    print(
        offset,
        "seconds",
        round(time.perf_counter() - started, 2),
        "tokens",
        length.sum(),
        "truncated",
        trunc.sum(),
        "strict",
        sum(r["rewards"].sum() for r in rows),
        "loose",
        sum(r["loose"].sum() for r in rows),
        flush=True,
    )


def combine(root: Path, offsets):
    parts = []
    total = 0.0
    for offset in offsets:
        with np.load(root / f"batch-{offset}.npz", allow_pickle=False) as chunk:
            total = total + chunk["directions"]
            parts.append({k: chunk[k] for k in chunk.files if k != "directions"})
    joined = {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
    n = len(joined["index"])
    if len(np.unique(joined["index"])) != n:
        raise ValueError("Repeated GSM8K problem")
    np.savez_compressed(root / "bank.npz", **joined, mean_gram=total @ total.T / n**2)


def run(args):
    import json

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import duckdb
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    sources(args.data, args.fetch)
    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    source = (
        duckdb.connect(config={"threads": 1})
        .execute(
            "select question,answer from read_parquet(?)",
            [str(args.data / (args.split + ".parquet"))],
        )
        .fetchall()
    )
    if not (0 < args.count <= len(source) and args.batch > 0 and args.cap > 0 and args.temp > 0):
        raise ValueError("Invalid experiment configuration")
    indices = np.random.default_rng(args.seed).permutation(len(source))[: args.count]
    config = dict(
        split=args.split,
        indices=indices.tolist(),
        batch=args.batch,
        cap=args.cap,
        temp=args.temp,
        model_dtype="float32",
        score="model.norm.weight",
        seed=args.seed,
        digests=DIGESTS,
        instruction=INSTRUCTION,
        transformers=transformers.__version__,
        torch=str(torch.__version__),
        threads=args.threads,
        source_sha256=checksum(Path(__file__)),
    )
    if (root / "protocol.json").exists():
        if json.loads((root / "protocol.json").read_text()) != config:
            raise ValueError("Experiment settings changed. Use a fresh path")
    else:
        write_json(root / "protocol.json", config)
        write_json(root / "system.json", system())
    tok = AutoTokenizer.from_pretrained(args.data, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        args.data, dtype=torch.float32, local_files_only=True, attn_implementation="sdpa"
    ).eval()
    offsets = range(0, args.count, args.batch)
    for offset in offsets:
        path = root / f"batch-{offset}.npz"
        if not path.exists():
            sample_bank(
                path,
                model,
                tok,
                indices[offset : offset + args.batch],
                source,
                args.cap,
                args.temp,
                args.seed,
                offset,
            )
    combine(root, offsets)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--fetch", action="store_true")
    cli.add_argument("--split", choices=["train", "test"], default="test")
    cli.add_argument("--seed", type=int, default=74115)
    cli.add_argument("--count", type=int, default=256)
    cli.add_argument("--cap", type=int, default=256)
    cli.add_argument("--batch", type=int, default=4)
    cli.add_argument("--temp", type=float, default=0.8)
    cli.add_argument("--threads", type=int, default=1)
    run(cli.parse_args())
