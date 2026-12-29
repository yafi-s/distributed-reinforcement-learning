"""A paired, single-core check of decoder prefix sharing on reserved questions."""

from __future__ import annotations

import argparse
import gc
import os
import platform
import time
from pathlib import Path

import numpy as np

from ..wire import check, dump, read
from . import archive, data, design, validate

BATCHES = 48
TAPE = 80911


def independent(decoder, memory, uniforms, temperature):
    """Comparison engine. Retire EOS, but never coalesce two tickets."""
    import torch

    from . import policy

    b, n, limit = uniforms.shape
    cfg = decoder.model.config
    slots = torch.arange(b * n)
    history = torch.full((b * n, limit), -1, dtype=torch.long)
    tokens = torch.full_like(slots, cfg.decoder_start_token_id)
    tape = torch.from_numpy(uniforms.reshape(-1, limit))
    score = torch.zeros(b * n)
    state = []
    for pos in range(limit):
        logits, state = decoder.step(memory, tokens, state, slots, n, pos)
        logits = logits / temperature
        idx = torch.arange(len(slots))
        actions = policy.sample(logits, tape[slots, pos], idx, torch.zeros_like(idx), 1)
        history[slots, pos] = actions
        score = score.index_add(0, slots, logits.log_softmax(-1)[idx, actions])
        keep = (actions != cfg.eos_token_id).nonzero().flatten()
        if not len(keep) or pos + 1 == limit:
            break
        if len(keep) != len(slots):
            state = [(k.index_select(0, keep), v.index_select(0, keep)) for k, v in state]
            slots = slots[keep]
        tokens = actions[keep]
    return policy.Draw(
        history.view(b, n, limit).numpy(), score.view(b, n), int((history >= 0).sum())
    )


def _measure(engine, decoder, memory, tape, tk, rows, step, cfg):
    import torch

    from . import learn
    from .score import grade

    params = tuple(learn.trainable(decoder.model).values())
    start = time.perf_counter_ns()
    result = engine(decoder, memory, tape, cfg["temperature"])
    scores = grade(tk, rows, result.tokens)
    plan = design.decision(TAPE, step, "uniform", result.lengths, scores.reward)
    loss = -(result.logp * torch.as_tensor(plan.weights, dtype=torch.float32)).sum() / len(rows)
    gradients = torch.autograd.grad(loss, params)
    elapsed = time.perf_counter_ns() - start
    vector = torch.cat([x.flatten() for x in gradients]).double()
    record = dict(
        ns=elapsed,
        nodes=result.nodes,
        tokens=int(result.lengths.sum()),
        digest=learn.actions_id(result.tokens),
        norm=float(vector.norm()),
    )
    return record, vector, result.tokens


def _schedule():
    rng = np.random.default_rng(TAPE)
    return rng.permutation([False, True] * (BATCHES // 2)).tolist()


def comparison_model(root, folder, weights, cfg, tag):
    """Reuse the same policy identities for the two paired CPU comparisons."""
    from . import evaluate, learn

    check(tag in ("base", "preselect"), "Unknown benchmark policy")
    model = learn.build(root, 701, cfg)
    if tag == "preselect":
        meta = archive.get_fit(folder, cfg, 701, "uniform")["checkpoints"]["steps"]
        params = learn.trainable(model)
        evaluate.install(params, evaluate.adapter(weights / "701-uniform-steps.npz", params))
        check(learn.weight_id(model) == meta["model"], "Benchmark used wrong policy")
    return model


def run(root, folder, weights, cfg, core):
    import torch

    from . import learn, policy

    if core is not None:
        os.sched_setaffinity(0, {core})
    policy.cpu()
    data.fetch(root)
    tk = data.tokenizer(root)
    population = data.bank_info(root)["splits"]["pilot"]["count"]
    indices = data.train_indices(TAPE, population, cfg["batch"] * (BATCHES + 2))
    items = data.questions(root, "pilot", indices)
    order = _schedule()
    measurements = {}
    for tag in ("base", "preselect"):
        model = comparison_model(root, folder, weights, cfg, tag)
        decoder = policy.Decoder(model, cfg["limit"])
        measurements[tag] = []
        for step, shared_first in enumerate([False, True, *order]):
            gc.collect()
            rows = items[step * cfg["batch"] : (step + 1) * cfg["batch"]]
            tape = design.roll(TAPE, step, cfg)
            start = time.perf_counter_ns()
            memory = learn.make_memory(model, rows)
            encode_ns = time.perf_counter_ns() - start
            engines = [("independent", independent), ("shared", policy.generate)]
            if shared_first:
                engines.reverse()
            pair = {
                name: _measure(engine, decoder, memory, tape, tk, rows, step, cfg)
                for name, engine in engines
            }
            if step < 2:
                continue
            a, g, x = pair["independent"]
            b, h, y = pair["shared"]
            diff = float((g - h).norm())
            measurements[tag].append(
                dict(
                    step=step,
                    shared_first=shared_first,
                    encode_ns=encode_ns,
                    independent=a,
                    shared=b,
                    changed=int(np.any(x != y, axis=-1).sum()),
                    error_norm=diff,
                )
            )
            del memory
            if (step - 1) % 8 == 0:
                print(tag, step - 1, "timed pairs", flush=True)
    return dict(
        config=archive.ident(cfg),
        input=data.partition_digest(items),
        order=order,
        torch=torch.__version__,
        arch=platform.machine(),
        core=core,
        threads=torch.get_num_threads(),
        measurements=measurements,
    )


def summarize(raw, cfg):
    check(
        raw["config"] == archive.ident(cfg)
        and raw["order"] == _schedule()
        and raw["threads"] == 1
        and validate.valid_hashes([raw["input"]]),
        "Invalid benchmark recipe",
    )
    out = {}
    for tag in ("base", "preselect"):
        trials = raw["measurements"][tag]
        check(len(trials) == BATCHES, "Incomplete decoder benchmark")
        for i, row in enumerate(trials):
            a, b = row["independent"], row["shared"]
            check(
                row["shared_first"] == raw["order"][i]
                and row["step"] == i + 2
                and row["encode_ns"] > 0,
                "Incorrect comparison order",
            )
            check(
                validate.valid_hashes([a["digest"], b["digest"]])
                and (a["digest"] == b["digest"]) == (row["changed"] == 0),
                "Inconsistent decoder hashes",
            )
            check(
                a["nodes"] == a["tokens"]
                and b["nodes"] <= b["tokens"]
                and a["ns"] > 0
                and b["ns"] > 0
                and row["error_norm"] >= 0,
                "Invalid timing",
            )
            check(abs(a["norm"] - b["norm"]) <= row["error_norm"] + 1e-10, "Impossible error norm")

        def extract(mode, field, trials=trials):
            return np.array([r[mode][field] for r in trials])

        dense = extract("independent", "ns")
        shared = extract("shared", "ns")
        encode = np.array([r["encode_ns"] for r in trials])
        errors = [
            r["error_norm"] / r["independent"]["norm"]
            for r in trials
            if r["changed"] == 0 and r["independent"]["norm"] > 1e-5
        ]
        out[tag] = dict(
            batches=BATCHES,
            tickets=BATCHES * cfg["batch"] * cfg["tickets"],
            different_tickets=sum(r["changed"] for r in trials),
            different_batches=sum(r["changed"] > 0 for r in trials),
            comparable_gradients=len(errors),
            max_relative_error=max(errors, default=None),
            independent_nodes=int(extract("independent", "nodes").sum()),
            shared_nodes=int(extract("shared", "nodes").sum()),
            independent_median_ms=float(np.median(dense) * 1e-6),
            shared_median_ms=float(np.median(shared) * 1e-6),
            median_paired_pct=float(100 * np.median(1.0 - shared / dense)),
            median_including_encoding_pct=float(
                100 * np.median((dense - shared) / (encode + dense))
            ),
            faster=int((dense > shared).sum()),
        )
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--weights", type=Path, default=Path("examples/qa-adapters"))
    cli.add_argument("--reference", type=Path, default=Path("evidence/qa"))
    cli.add_argument("--core", type=int)
    args = cli.parse_args()
    config = read(Path("configs/qa.json"))
    raw = run(args.root, args.reference, args.weights, config, args.core)
    print(summarize(raw, config))
    dump(args.output, raw)
