"""Paired CPU measurements with real cancellation and a full-pool gradient oracle."""

from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import os
import platform
import time
from pathlib import Path

import numpy as np

from ..wire import check, pack, read, unpack
from . import archive, benchmark, data, design, validate

ARMS = ("uniform", "race", "audit")
TAPE = 81239
BATCHES = 48


def order():
    sequences = list(itertools.permutations(ARMS)) * (BATCHES // 6)
    return np.random.default_rng(TAPE).permutation(sequences).tolist()


def _coeff_id(weights):
    return hashlib.sha256(np.asarray(weights, dtype="<f8").tobytes()).hexdigest()


def oracle(step, arm, lengths, hits):
    decision = design.decision(TAPE, step, arm, lengths, hits)
    # Preselect launches only its own slots. For the other two rules the
    # shortest four always set the shared cutoff, even with tied finishes.
    if arm == "uniform":
        spent = lengths * decision.observed
    else:
        cutoff = np.partition(lengths, 3, axis=1)[:, 3:4]
        spent = np.where(decision.observed, lengths, np.minimum(cutoff, lengths))
    check(np.array_equal(spent.sum(1), decision.work), "Charge mismatch")
    check(np.array_equal(spent.max(1), decision.barrier), "Last tick mismatch")
    return decision, spent


def _record(live, elapsed, actual, reference, prefixes):
    from . import learn

    result = live.draw
    return dict(
        ns=elapsed,
        nodes=result.nodes,
        spent=result.lengths.tolist(),
        rewards=live.rewards.tolist(),
        weights=_coeff_id(live.weights),
        actions=learn.actions_id(result.tokens),
        target=learn.actions_id(prefixes),
        changed=int(np.any(result.tokens != prefixes, axis=2).sum()),
        raw_norm=float(actual.norm()),
        ref_norm=float(reference.norm()),
        error_norm=float((actual - reference).norm()),
    )


def measure(decoder, memory, tk, rows, step, schedule, cfg):
    import torch

    from . import learn, policy, score, stream

    params = tuple(learn.trainable(decoder.model).values())

    def gradients(loss, retain_graph=False):
        return torch.autograd.grad(loss, params, retain_graph=retain_graph)

    def vector(gradient):
        return torch.cat([x.flatten() for x in gradient]).double()

    # Run all timed paths before the reference, with no retained backward
    # graph from the full pool or any other scheduler in memory.
    live_rows = {}
    for arm in schedule:
        start = time.perf_counter_ns()
        live = stream.collect(decoder, memory, tk, rows, TAPE, step, arm, cfg)
        grad = gradients(live.loss)
        duration = time.perf_counter_ns() - start
        live_rows[arm] = live, duration, vector(grad)
        del grad

    full = policy.generate(decoder, memory, design.roll(TAPE, step, cfg), cfg["temperature"])
    hits = score.grade(tk, rows, full.tokens).reward.astype(int)
    record = dict(
        step=step, order=list(schedule), lengths=full.lengths.tolist(), hits=hits.tolist()
    )
    for arm in ARMS:
        decision, spent = oracle(step, arm, full.lengths, hits)
        weights = torch.as_tensor(decision.weights, dtype=full.logp.dtype)
        loss = -(full.logp * weights).sum() / len(rows)
        ref = vector(gradients(loss, arm != ARMS[-1]))
        prefixes = np.where(np.arange(cfg["limit"]) < spent[..., None], full.tokens, -1)
        record[arm] = _record(*live_rows[arm], ref, prefixes)
    return record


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
    measurements = {}
    for tag in ("base", "preselect"):
        model = benchmark.comparison_model(root, folder, weights, cfg, tag)
        decoder = policy.Decoder(model, cfg["limit"])
        measurements[tag] = []
        for step, schedule in enumerate([ARMS, ARMS[::-1], *order()]):
            rows = items[step * cfg["batch"] : (step + 1) * cfg["batch"]]
            gc.collect()
            start = time.perf_counter_ns()
            memory = learn.make_memory(model, rows)
            encode_ns = time.perf_counter_ns() - start
            r = measure(decoder, memory, tk, rows, step, schedule, cfg)
            del memory
            if step < 2:
                continue
            r["encode_ns"] = encode_ns
            measurements[tag].append(r)
            if (step - 1) % 8 == 0:
                print(tag, step - 1, "timed triples", flush=True)
    return dict(
        config=archive.ident(cfg),
        input=data.partition_digest(items),
        torch=torch.__version__,
        arch=platform.machine(),
        core=core,
        threads=torch.get_num_threads(),
        measurements=measurements,
    )


def compare(row, arm, cfg):
    """Rebuild the oracle and count disagreements, including uncharged slots."""
    lengths, hits = np.asarray(row["lengths"]), np.asarray(row["hits"])
    shape = (cfg["batch"], cfg["tickets"])
    check(
        lengths.shape == hits.shape == shape
        and lengths.dtype.kind == hits.dtype.kind == "i"
        and np.all((lengths >= 1) & (lengths <= cfg["limit"]))
        and np.isin(hits, (0, 1)).all(),
        "Invalid reference pool",
    )
    decision, charged = oracle(row["step"], arm, lengths, hits)
    ref = np.where(decision.observed, hits, -1)
    live = row[arm]
    spent, rewards = np.asarray(live["spent"]), np.asarray(live["rewards"])
    check(
        spent.shape == rewards.shape == shape
        and spent.dtype.kind == rewards.dtype.kind == "i"
        and np.all((spent >= 0) & (spent <= cfg["limit"]))
        and np.isin(rewards, (-1, 0, 1)).all()
        and np.all((rewards == -1) | (spent > 0)),
        "Invalid live tickets",
    )
    check(
        0 < live["nodes"] <= spent.sum()
        and live["ns"] > 0
        and 0 <= live["changed"] <= lengths.size
        and validate.valid_hashes([live[key] for key in ("weights", "actions", "target")])
        and ((live["changed"] == 0) == (live["actions"] == live["target"])),
        "Invalid cancellation receipt",
    )
    a, b, d = (live[key] for key in ("raw_norm", "ref_norm", "error_norm"))
    check(
        min(a, b, d) >= 0 and abs(a - b) - 1e-10 <= d <= a + b + 1e-10,
        "Impossible gradient discrepancy",
    )
    mask_diff = np.count_nonzero(decision.observed != (rewards >= 0))
    charge_diff = np.count_nonzero(charged != spent)
    reward_diff = np.count_nonzero(ref != rewards)
    weight_diff = int(_coeff_id(decision.weights) != live["weights"])
    same = not (live["changed"] or mask_diff)
    if same:
        check(not (charge_diff or reward_diff or weight_diff), "Matched prefixes disagree")
    return dict(
        changed=live["changed"],
        mismatched_batches=int(not same),
        changed_masks=int(mask_diff),
        changed_charges=int(charge_diff),
        changed_labels=int(reward_diff),
        changed_weight_batches=weight_diff,
        tokens=int(spent.sum()),
        nodes=live["nodes"],
        labels=int((rewards >= 0).sum()),
        barrier=int(spent.max(axis=1).sum()),
        ticks=int(spent.max()),
        error=d / b if same and b > 1e-5 else None,
    )


def summarize(raw, cfg):
    check(
        raw["config"] == archive.ident(cfg)
        and raw["threads"] == 1
        and validate.valid_hashes([raw["input"]]),
        "Invalid cancellation recipe",
    )
    out = {}
    for tag in ("base", "preselect"):
        trials = raw["measurements"][tag]
        out[tag] = {}
        check(len(trials) == BATCHES, "Incomplete cancellation benchmark")
        for i, (row, sequence) in enumerate(zip(trials, order(), strict=True)):
            check(
                row["order"] == sequence and row["step"] == i + 2 and row["encode_ns"] > 0,
                "Incorrect scheduling order",
            )
        encode = np.array([r["encode_ns"] for r in trials])
        pre = np.array([r["uniform"]["ns"] for r in trials])
        for arm in ARMS:
            times = np.array([r[arm]["ns"] for r in trials])
            rows = [compare(r, arm, cfg) for r in trials]
            errors = [r["error"] for r in rows if r["error"] is not None]
            out[tag][arm] = dict(
                batches=BATCHES,
                **{key: sum(r[key] for r in rows) for key in rows[0] if key != "error"},
                comparable_gradients=len(errors),
                max_relative_error=max(errors, default=None),
                median_ms=float(np.median(times) * 1e-6),
                median_paired_pct=float(100 * np.median((times - pre) / pre)),
                median_including_encoding_pct=float(
                    100 * np.median((times - pre) / (encode + pre))
                ),
                faster=int((times < pre).sum()),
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
    pack(args.output, raw)
    print(summarize(unpack(args.output), config))
