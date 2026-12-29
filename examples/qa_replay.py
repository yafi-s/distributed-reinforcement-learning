"""Regenerate one recorded QA batch from the original passages and rescore its answers.

Only the prefix decoder and parameter loader are shared with the study. This
example does not read the prepared question bank or call the training scorer.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import string
from pathlib import Path

import numpy as np
import torch

from hedge.qa import archive, data, evaluate, learn, parity, policy, validate
from hedge.wire import check, read, sha


def labels(tokenizer, sequence, references):
    """A second implementation of the strict rule and all five diagnostic bits."""

    def normalize(text):
        letters = "".join(ch for ch in text.lower() if ch not in string.punctuation)
        return " ".join(re.sub(r"\b(?:a|an|the)\b", "", letters).split())

    def overlap(guess, target):
        a, b = guess.split(), target.split()
        if not a or not b:
            return 0.0
        matched = sum(min(a.count(w), b.count(w)) for w in set(a))
        return 2 * matched / (len(a) + len(b))

    tokens = [int(t) for t in sequence if t != -1]
    ended = tokens[-1] == tokenizer.eos_token_id
    visible = tokens[:-1] if ended else tokens
    special = set(tokenizer.all_special_ids)
    valid = [t for t in visible if 0 <= t < len(tokenizer) and t not in special]
    text = tokenizer.decode(valid, clean_up_tokenization_spaces=False)
    guess = normalize(text)
    answers = list(map(normalize, references))
    exact = guess in answers
    strict = bool(guess) and ended and valid == visible and exact
    bits = [strict, exact, not ended, valid != visible, not guess, strict and guess == answers[0]]
    mask = sum(1 << i for i, flag in enumerate(bits) if flag)
    return text, mask, np.float32(max(overlap(guess, gold) for gold in answers))


def sources(root, split, uids):
    """Join by original question ID without relying on row order or the study's bank."""
    import duckdb

    sources = ["squad-validation", "adv-validation"] if split == "squad" else ["squad-train"]
    found = {}
    with duckdb.connect(config={"threads": 1}) as con:
        for name in sources:
            rows = con.execute(
                """SELECT sha256(id), question, context, answers.text
                   FROM read_parquet(?) WHERE sha256(id) IN (SELECT unnest(?))""",
                [str(root / f"{name}.parquet"), uids],
            ).fetchall()
            for uid, question, passage, answers in rows:
                check(uid not in found and answers, "Ambiguous source ID or missing annotation")
                found[uid] = (name, question, passage, answers)
    check(set(found) == set(uids), "Missing question in the pinned sources")
    return [found[key] for key in uids]


def batch(folder, cfg, number):
    directory = folder / "eval"
    idx = read(directory / "index.json")
    check(
        idx["config"] == archive.ident(cfg) and idx["panel"] == sha(directory / "panel.npz"),
        "Wrong study configuration or panel",
    )
    check(number in archive.shards(cfg, idx["shards"]), "Batch outside this study")
    panel = archive.arrays(directory / "panel.npz")
    validate.validate_panel(panel, cfg, idx)
    b = cfg["eval_batch"]
    selection = slice(number * b, (number + 1) * b)
    uids = panel["question"][selection].astype(str).tolist()
    path = directory / f"{number:04d}.npz"
    check(
        read(path.with_suffix(".json"))
        == dict(count=len(uids), design=archive.ident(idx), number=number, sha256=sha(path)),
        "Batch receipt mismatch",
    )
    return idx, uids, panel["tokens"][selection], archive.arrays(path)


def rescore(tokenizer, rows, draw, scores, index, show):
    """Check the complete batch before displaying any selected prediction."""
    digest = hashlib.sha256(draw.tokens.astype("<i2").tobytes()).hexdigest()
    check(digest == scores["actions"][index], "Different actions. Check the CPU and software.")
    check(draw.nodes == scores["nodes"][index], "Different prefix count")
    shown = []
    for i, (row, sequences) in enumerate(zip(rows, draw.tokens, strict=True)):
        first = {}
        for j, tokens in enumerate(sequences):
            representative = first.setdefault(tuple(tokens), j)
            text, bits, f1 = labels(tokenizer, tokens, row[3])
            expected = dict(
                flags=bits, f1=f1, representative=representative, lengths=int((tokens >= 0).sum())
            )
            for field, value in expected.items():
                check(scores[field][index, i, j] == value, f"Row {i} ticket {j} differs in {field}")
            if i == show:
                shown.append((text, bool(bits & 1)))
    return shown


def native_check(model, ids, tokens, uniforms, temperature):
    """Reapply the same uniforms at recorded prefixes with ordinary T5 teacher forcing."""
    seq = torch.from_numpy(tokens[None])
    _, logits = parity.full_scores(model, [ids], seq, temperature)
    mask = seq >= 0
    active = logits[mask]
    cdf = (active / temperature).softmax(-1).cumsum(-1, dtype=torch.float64)
    cutoff = torch.from_numpy(uniforms[None])[mask] * cdf[:, -1]
    choices = torch.searchsorted(cdf, cutoff[:, None], right=True).flatten()
    greedy = torch.zeros_like(mask)
    greedy[:, 0] = True
    choices[greedy[mask]] = active[greedy[mask]].argmax(-1)
    return int((choices != seq[mask]).sum()), len(choices)


@torch.inference_mode()
def replay(root, folder, weights, cfg, seed, arms, budget, shard, row):
    policy.cpu()
    data.fetch(root)
    idx, uids, lengths, scores = batch(folder, cfg, shard)
    check(0 <= row < len(uids), f"Choose a row in [0, {len(uids)})")
    rows = sources(root, cfg["eval_split"], uids)
    tk = data.tokenizer(root)
    inputs = [tk(f"question: {q} context: {p}").input_ids for _, q, p, _ in rows]
    check(np.array_equal(list(map(len, inputs)), lengths), "Source tokenization mismatch")
    tape = np.stack(
        [
            np.random.default_rng([7408, int(uid[:16], 16)]).random(
                (1 + cfg["eval_samples"], cfg["limit"])
            )
            for uid in uids
        ]
    )
    model = learn.build(root, seed, cfg)
    memory = policy.Memory.project(model, policy.encode(model, inputs))
    decoder = policy.Decoder(model, cfg["limit"])
    params = learn.trainable(model)
    original = {k: p.clone() for k, p in params.items()}
    frozen = archive.frozen(cfg)
    name, question, passage, references = rows[row]
    print(f"{name} · batch {shard} · row {row} · {uids[row]}")
    print(passage, question, f"References {references!r}", sep="\n\n")
    for arm in arms:
        if arm in frozen:
            key = arm
            evaluate.install(params, original)
        else:
            check(arm in cfg["arms"] and seed in cfg["seeds"], "Unknown policy")
            key = archive.key(seed, arm, budget)
            file = weights / (key + ".npz")
            check(key in idx["models"], f"No recorded endpoint for {key}")
            check(file.is_file(), f"Missing {file}. See docs/qa-adapters.md for the complete kit.")
            meta = archive.get_fit(folder, cfg, seed, arm)["checkpoints"][budget]
            check(meta == idx["models"][key] and sha(file) == meta["sha256"], "Wrong checkpoint")
            evaluate.install(params, evaluate.adapter(file, params))
            check(learn.weight_id(model) == meta["model"], "Different adapter parameters")
        temp = frozen.get(arm, cfg["temperature"])
        draw = policy.generate(decoder, memory, tape, temp, greedy_first=True)
        shown = rescore(tk, rows, draw, scores, idx["order"].index(key), row)
        changed, total = native_check(model, inputs[row], draw.tokens[row], tape[row], temp)
        print(f"\n{key} · {draw.lengths.size} answers reproduced and rescored")
        print(f"  Native T5 on this row · {changed}/{total} different actions at saved prefixes")
        for j, (text, correct) in enumerate(shown):
            label = f"sample {j}" if j else "greedy"
            print(f"  {label:8}  {'hit' if correct else 'miss':4}  {text!r}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=Path("runs/qa-source"))
    cli.add_argument("--adapters", type=Path, default=Path("examples/qa-adapters"))
    cli.add_argument("--seed", type=int, default=701)
    cli.add_argument("--shard", type=int, default=0)
    cli.add_argument("--row", type=int, default=0)
    cli.add_argument("--budget", choices=("steps", "work"), default="steps")
    cli.add_argument("--arms", nargs="+", default=["base", "uniform", "race", "audit"])
    args = cli.parse_args()
    replay(
        args.source,
        Path("evidence/qa"),
        args.adapters,
        read(Path("configs/qa.json")),
        args.seed,
        args.arms,
        args.budget,
        args.shard,
        args.row,
    )
