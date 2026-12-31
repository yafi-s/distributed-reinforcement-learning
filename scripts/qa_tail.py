"""Continue the original QA draws to 40 tokens on three fixed batches.

This follow-up was chosen after seeing the scores. It never changes an
adapter, a primary answer record or any planned confidence interval.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from hedge.qa import archive, design
from hedge.wire import check, read, sha

from .results import DATA, ROOT

BASE = DATA / "qa"
BATCHES = (0, 71, 142)
ARMS = ("uniform", "race", "audit")
STOPS = ("steps", "work")
SEEDS = range(701, 721)
SETTINGS = ["base"] + [f"{seed}-{arm}-{stop}" for seed in SEEDS for arm in ARMS for stop in STOPS]


def extend(tape, questions):
    """Changing the shape of the original RNG call would change later tickets."""
    check(tape.shape == (len(questions), 5, 20), "Expected the original five tickets")
    suffix = np.stack(
        [np.random.default_rng([92801, int(q.uid[:16], 16)]).random((5, 20)) for q in questions]
    )
    return np.concatenate((tape, suffix), axis=2)


def reference(root, number):
    folder = root / "eval"
    path = folder / f"{number:04d}.npz"
    index = read(folder / "index.json")
    meta = read(path.with_suffix(".json"))
    check(
        meta
        == dict(
            number=number,
            count=56 if number == 142 else 72,
            design=archive.ident(index),
            sha256=sha(path),
        ),
        "Original batch failed validation",
    )
    ids = [index["order"].index(name) for name in SETTINGS]
    with np.load(path, allow_pickle=False) as data:
        original = {key: data[key][ids] for key in ("actions", "flags", "lengths", "f1")}
    return index, original, meta


def generate(source, adapters, out, number):
    """Rerun from the question bank and either the fitted or downloaded adapters."""
    import torch

    from hedge.qa import data, evaluate, learn, panel, policy
    from hedge.qa.score import grade

    start = time.monotonic()
    policy.cpu()
    data.fetch(source)
    cfg = read(ROOT / "configs/qa.json")
    index, original, meta = reference(BASE, number)
    items = panel.panels(source, cfg)[0]
    check(
        index["config"] == archive.ident(cfg)
        and index["questions"] == data.partition_digest(items)
        and index["bank"] == archive.ident(data.bank_info(source)),
        "Changed settings or data",
    )
    offset = number * cfg["eval_batch"]
    batch = items[offset : offset + meta["count"]]
    tape = extend(panel.eval_tape(batch, cfg), batch)
    tokenizer = data.tokenizer(source)
    model = learn.build(source, 7589, cfg)
    params = learn.trainable(model)
    decoder = policy.Decoder(model, 40)
    rows = []
    with torch.inference_mode():
        memory = learn.make_memory(model, batch)
        for i, name in enumerate(SETTINGS):
            if name != "base":
                path = adapters / f"{name}.npz"
                expected = index["models"][name]
                check(sha(path) == expected["sha256"], f"Wrong checkpoint for {name}")
                evaluate.install(params, evaluate.adapter(path, params))
                check(learn.weight_id(model) == expected["model"], "Unexpected model identity")
            draw = policy.generate(decoder, memory, tape, cfg["temperature"], greedy_first=True)
            tokens = draw.tokens
            prefix = tokens[:, :, :20]
            digest = learn.actions_id(prefix)
            check(digest == original["actions"][i], f"Changed prefix on {number} for {name}")
            before = grade(tokenizer, batch, prefix)
            np.testing.assert_array_equal(design.codes(before), original["flags"][i])
            np.testing.assert_array_equal((prefix >= 0).sum(-1), original["lengths"][i])
            np.testing.assert_array_equal(before.f1, original["f1"][i])
            rows.append(
                dict(
                    prefix=digest,
                    actions=learn.actions_id(tokens),
                    flags=design.codes(grade(tokenizer, batch, tokens)),
                    lengths=draw.lengths.astype(np.uint8),
                )
            )
            if i % 10 == 0:
                print(
                    number,
                    i + 1,
                    "/",
                    len(SETTINGS),
                    "prefixes matched",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{number:04d}.npz"
    checksum = archive.array_file(target, {k: np.stack([r[k] for r in rows]) for k in rows[0]})
    archive.commit(
        target.with_suffix(".json"),
        dict(
            original=meta, settings=archive.ident(SETTINGS), limit=40, seed=92801, sha256=checksum
        ),
    )


def disagreement(a, b):
    """Two exclusive contributions to the paired strict-match gap, in points."""
    check(a.shape == b.shape and a.ndim == 3 and len(a) > 1, "Unpaired outcomes")
    first, second = (v & design.HIT != 0 for v in (a, b))
    cap_a, cap_b = (v & design.CAPPED != 0 for v in (a, b))
    check(not ((first & cap_a) | (second & cap_b)).any(), "Capped answer cannot be a hit")
    wins = first & ~second
    losses = second & ~first
    gain = int((wins & cap_b).sum())
    loss = int((losses & cap_a).sum())
    other = int((wins & ~cap_b).sum() - (losses & ~cap_a).sum())
    d = 100 * (first.mean(axis=(1, 2)) - second.mean(axis=(1, 2)))
    leave = (d.sum() - d) / (len(d) - 1)
    capped = 100 * (gain - loss) / a.size
    rest = 100 * other / a.size
    check(abs(capped + rest - d.mean()) < 1e-10, "Disagreements failed to reconstruct effect")
    return dict(
        pairs=a.size,
        capped_wins=gain,
        capped_losses=loss,
        other_net=other,
        capped=capped,
        other=rest,
        mean=float(d.mean()),
        median=float(np.median(d)),
        leave_one_min=float(leave.min()),
        leave_one_max=float(leave.max()),
    )


def full_panel(root=BASE):
    """Read only the sampled tickets for the enrolled SQuAD questions."""
    old = root / "eval"
    index = read(old / "index.json")
    ids = archive.arrays(old / "panel.npz")["main"]
    order = [index["order"].index(k) for k in SETTINGS]
    blocks = []
    for n in range(index["shards"]):
        with np.load(old / f"{n:04d}.npz", allow_pickle=False) as z:
            blocks.append(z["flags"][order, :, 1:])
    flags = np.concatenate(blocks, axis=1)[:, ids]
    check(flags.shape == (121, 9889, 4), "Wrong question or model panel")
    effects = read(root / "summary.json")["primary"]
    rows = []
    for x in effects:
        budget = x["budget"]
        arm, ref = x["arm"], x["reference"]
        a, b = (flags[positions(name, budget)] for name in (arm, ref))
        stats = disagreement(a, b)
        check(abs(stats["mean"] - x["paired"]["mean"]) < 1e-10, "Different primary estimate")
        rows.append(dict(budget=budget, arm=arm, reference=ref, **stats))
    check(len(rows) == 6, "Incomplete comparison family")
    return rows


def positions(arm, budget):
    return [SETTINGS.index(f"{s}-{arm}-{budget}") for s in SEEDS]


def validate_draws(before, after):
    """Enforce prefix identity and censoring rules on every stored ticket."""
    check(set(after) == {"flags", "lengths", "prefix", "actions"}, "Incorrect fields")
    check(np.array_equal(before["actions"], after["prefix"]), "Changed prefix digest")
    check(
        after["actions"].shape == before["actions"].shape
        and all(len(s) == 64 and all(c in "0123456789abcdef" for c in s) for s in after["actions"]),
        "Bad continuation digest",
    )
    for key in ("flags", "lengths"):
        check(
            after[key].dtype == np.uint8 and after[key].shape == before[key].shape,
            "Unexpected ticket array",
        )
    old_capped = before["flags"] & design.CAPPED != 0
    result, length = after["flags"], after["lengths"]
    check(
        np.array_equal(result[~old_capped], before["flags"][~old_capped]),
        "Changed completed answer",
    )
    check(
        np.array_equal(length[~old_capped], before["lengths"][~old_capped]),
        "Changed completed length",
    )
    check(np.all((length[old_capped] > 20) & (length[old_capped] <= 40)), "Missing continuation")
    capped = result & design.CAPPED != 0
    hit = result & design.HIT != 0
    check((result < 64).all() and (length[capped] == 40).all(), "Invalid new limit")
    check(
        not (
            hit
            & (
                capped
                | (result & design.TEXT == 0)
                | (result & (design.SPECIAL | design.EMPTY) != 0)
            )
        ).any(),
        "Invalid strict match",
    )


def outcomes(before, after):
    """All uncapped answers are identical, so each new hit is a recovered miss."""
    old, new = (int((v & design.HIT != 0).sum()) for v in (before, after))
    return dict(
        samples=before.size,
        hits20=old,
        hits40=new,
        recovered=new - old,
        capped20=int((before & design.CAPPED != 0).sum()),
        capped40=int((after & design.CAPPED != 0).sum()),
        em20=100 * old / before.size,
        em40=100 * new / before.size,
    )


def continuation(out, root=BASE):
    main = archive.arrays(root / "eval/panel.npz")["main"]
    start, finish, counts = [], [], []
    for number in BATCHES:
        _, before, meta = reference(root, number)
        path = out / f"{number:04d}.npz"
        check(
            read(path.with_suffix(".json"))
            == dict(
                original=meta,
                settings=archive.ident(SETTINGS),
                limit=40,
                seed=92801,
                sha256=sha(path),
            ),
            "Wrong continuation receipt",
        )
        after = archive.arrays(path)
        validate_draws(before, after)
        ids = np.isin(number * 72 + np.arange(meta["count"]), main)
        counts.append(int(ids.sum()))
        start.append(before["flags"][:, ids, 1:])
        finish.append(after["flags"][:, ids, 1:])
    old, new = (np.concatenate(pieces, axis=1) for pieces in (start, finish))
    rows = dict(base=outcomes(old[0], new[0]))
    gaps = {}
    for stop in STOPS:
        for arm in ARMS:
            sel = positions(arm, stop)
            rows[f"{arm}-{stop}"] = outcomes(old[sel], new[sel])
        gaps[stop] = {
            metric: rows[f"race-{stop}"][metric] - rows[f"uniform-{stop}"][metric]
            for metric in ("em20", "em40")
        }
    return dict(
        settings=len(SETTINGS),
        questions=200,
        answers=200 * len(SETTINGS) * 5,
        main_counts=counts,
        main=sum(counts),
        sampled=rows,
        gaps=gaps,
    )


def analyze(out, root=BASE, write=False):
    results = dict(disagreements=full_panel(root), continuation=continuation(out, root))
    if write:
        archive.commit(out / "summary.json", results)
    else:
        from hedge.wire import equivalent

        check(equivalent(results, read(out / "summary.json")), "Continuation summary differs")
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--generate", type=int, choices=BATCHES, help="Decode one full batch")
    mode.add_argument("--write", action="store_true", help="Build the summary after all batches")
    p.add_argument("--source", type=Path, default=Path("runs/qa-source"))
    p.add_argument("--adapters", type=Path, default=Path("qa-adapters"))
    p.add_argument("--out", type=Path, help="Continuation directory")
    p.add_argument(
        "--records", type=Path, default=BASE, help="Original records for offline verification"
    )
    args = p.parse_args()
    if args.generate is not None:
        generate(args.source, args.adapters, args.out or Path("runs/qa-tail"), args.generate)
    else:
        out = args.out or (Path("runs/qa-tail") if args.write else args.records / "tail")
        result = analyze(out, args.records, write=args.write)
        follow = result["continuation"]
        print("Matched", follow["answers"], "prefix records across", follow["settings"], "settings")
        print("Sampled SQuAD answers on", follow["main"], "questions, 20 to 40 tokens")
        for name, row in follow["sampled"].items():
            print(
                f"{name:15} {row['em20']:.3f}% to {row['em40']:.3f}%  {row['recovered']} of {row['capped20']} capped draws recovered"
            )


if __name__ == "__main__":
    main()
