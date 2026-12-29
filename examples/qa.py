"""Inspect a real first update offline. With --source, regenerate and print its answers."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from hedge.qa import archive, data, design, validate
from hedge.wire import check, read


def first_group(folder, cfg):
    """Choose the first loss of mixed rewards, preferring an all-wrong Race."""
    cases = []
    for seed in cfg["seeds"]:
        u = archive.arrays(folder / "train" / f"{seed}-uniform.npz")
        r = archive.arrays(folder / "train" / f"{seed}-race.npz")
        check(u["actions"][0] == r["actions"][0], "First draw differs")
        mixed = np.any(u["coefficients"][0] != 0, axis=1)
        race = np.any(r["coefficients"][0] != 0, axis=1)
        early = np.unpackbits(r["observed"][0, :, None], bitorder="little", axis=1)
        hits = ((r["flags"][0] & design.HIT) * early).sum(1)
        for j in np.flatnonzero(mixed & ~race):
            cases.append((int(hits[j]), seed, int(j)))
    if not cases:
        raise ValueError(
            "No mixed-to-constant group. Pass --seed and --row to inspect a specified group."
        )
    _, seed, row = min(cases)
    return seed, row, len(cases)


def regenerate(root, seed, row, cfg, reference):
    import torch

    from hedge.qa import learn, policy
    from hedge.qa.score import grade

    policy.cpu()
    data.fetch(root)
    model = learn.build(root, seed, cfg)
    tk = data.tokenizer(root)
    split = cfg["fit_split"]
    size = data.bank_info(root)["splits"][split]["count"]
    ids = data.train_indices(seed, size, cfg["batch"] * cfg["updates"])
    batch = data.questions(root, split, ids[: cfg["batch"]])
    decoder = policy.Decoder(model, cfg["limit"])
    with torch.no_grad():
        memory = learn.make_memory(model, batch)
        draw = policy.generate(decoder, memory, design.roll(seed, 0, cfg), cfg["temperature"])
    labels = grade(tk, batch, draw.tokens)
    check(
        learn.actions_id(draw.tokens) == reference["actions"][0],
        "Sampled tokens differ from the recorded CPU run",
    )
    check(
        np.array_equal(draw.lengths, reference["lengths"][0])
        and np.array_equal(design.codes(labels), reference["flags"][0]),
        "Scoring changed",
    )
    print("\nSQuAD, Rajpurkar et al. (CC BY-SA 4.0) · see NOTICE.md")
    print(tk.decode(batch[row].ids, skip_special_tokens=True))
    print("Normalized references", batch[row].gold)
    print("Each sampled action sequence includes EOS where the answer finished")
    for j, seq in enumerate(draw.tokens[row]):
        print(f"  {j + 1}  {tk.decode(seq[seq >= 0].tolist(), skip_special_tokens=False)}")
    print(
        f"Matched the action digest and all labels on the full {cfg['batch'] * cfg['tickets']}-answer batch."
    )


def inspect(folder, cfg, seed=None, row=None, source=None):
    if seed is None:
        check(row is None, "Set --seed with --row")
        seed, row, total = first_group(folder, cfg)
        print(
            f"Selected the first all-wrong Race if available. {total} of {len(cfg['seeds']) * cfg['batch']} initial groups went from mixed to constant rewards."
        )
    if row is None:
        row = 0
    check(seed in cfg["seeds"] and 0 <= row < cfg["batch"], "Unknown seed or row")
    arms = ["uniform", "race", "audit", "census"]
    logs = []
    for name in arms:
        archive.get_fit(folder, cfg, seed, name)
        r = archive.arrays(folder / "train" / f"{seed}-{name}.npz")
        validate.replay(r, seed, name, cfg)
        logs.append(r)
    check(len({str(r["actions"][0]) for r in logs}) == 1, "Policies saw different answers")
    print(f"Seed {seed} · first update · row {row} (zero-based)")
    print("A dash means hidden. Zero means observed with zero score coefficient.\n")
    print("ticket  tokens  hit    Preselect     Race    Audit   Census")
    reference = logs[0]
    for j in range(cfg["tickets"]):
        value = int(reference["flags"][0, row, j] & design.HIT)
        n = reference["lengths"][0, row, j]
        weights = []
        for r in logs:
            w = r["coefficients"][0, row, j]
            weights.append(f"{w:+.3f}" if (int(r["observed"][0, row]) >> j) & 1 else "—")
        print(
            f"{j + 1:>6}{n:>8}{value:>5}{weights[0]:>13}" + "".join(f"{w:>9}" for w in weights[1:])
        )
    print(
        "charged tokens".ljust(19)
        + f"{logs[0]['work'][0, row]:>13}"
        + "".join(f"{r['work'][0, row]:>9}" for r in logs[1:])
    )
    print("Coefficients multiply each answer’s log probability before averaging over questions.")
    if source:
        regenerate(source, seed, row, cfg, reference)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=Path("evidence/qa"))
    cli.add_argument("--config", type=Path, default=Path("configs/qa.json"))
    cli.add_argument("--seed", type=int)
    cli.add_argument("--row", type=int)
    cli.add_argument(
        "--source", type=Path, help="Local bank root from make qa-fetch. Also load FLAN-T5."
    )
    args = cli.parse_args()
    inspect(args.folder, read(args.config), args.seed, args.row, args.source)
