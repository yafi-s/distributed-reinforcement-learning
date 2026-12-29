"""Pin question rosters independently of the fit and evaluation loops."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from ..wire import check, dump, read, sha
from . import archive, data, panel


def training_rows(cfg, bank):
    n = bank["splits"][cfg["fit_split"]]["count"]
    return {
        str(seed): data.train_indices(seed, n, cfg["updates"] * cfg["batch"])
        for seed in cfg["seeds"]
    }


def overlap(indices):
    pairs = [len(np.intersect1d(x, y)) for x, y in itertools.combinations(indices.values(), 2)]
    check(len(pairs) > 0, "Need two seeds")
    _, count = np.unique(np.concatenate(list(indices.values())), return_counts=True)
    return dict(
        questions=len(count),
        mean_shared=float(np.mean(pairs)),
        min_shared=min(pairs),
        max_shared=max(pairs),
        frequencies=np.bincount(count)[1:].tolist(),
    )


def roster(root, cfg):
    bank = data.bank_info(root)
    split = cfg["fit_split"]
    file = root / "bank" / f"{split}.jsonl"
    check(sha(file) == bank["splits"][split]["sha256"], "Changed source bank")
    # Read just the SHA-256 ID column, without the trainer's subset loader.
    with file.open() as f:
        ids = [json.loads(line)[0] for line in f]
    check(len(ids) == len(set(ids)) == bank["splits"][split]["count"], "Duplicate training ID")
    enrolled = training_rows(cfg, bank)

    questions = {
        seed: hashlib.sha256(b"".join(bytes.fromhex(ids[i]) for i in rows)).hexdigest()
        for seed, rows in enrolled.items()
    }
    items, cohorts = panel.panels(root, cfg)
    check(not {x.uid for x in items} & set(ids), "Training and validation IDs overlap")
    return dict(
        config=archive.ident(cfg),
        bank=archive.ident(bank),
        training=questions,
        overlap=overlap(enrolled),
        evaluation=data.partition_digest(items),
        metadata=archive.ident({k: v.astype(str).tolist() for k, v in cohorts.items()}),
    )


def verify(directory, cfg, bank, index, cohorts):
    entry = read(directory / "enrollment.json")
    check(
        entry["config"] == archive.ident(cfg) and entry["bank"] == archive.ident(bank),
        "Enrollment recipe changed",
    )
    check(entry["overlap"] == overlap(training_rows(cfg, bank)), "Training overlap changed")
    check(
        entry["evaluation"] == index["questions"]
        and entry["metadata"]
        == archive.ident({k: v.astype(str).tolist() for k, v in cohorts.items()}),
        "Wrong enrolled questions or strata",
    )
    for seed in cfg["seeds"]:
        for arm in cfg["arms"]:
            check(
                read(directory / "train" / f"{seed}-{arm}.json")["questions"]
                == entry["training"][str(seed)],
                "Training roster changed",
            )
    return entry["overlap"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("--config", type=Path, default=Path("configs/qa.json"))
    cli.add_argument("--write", type=Path)
    cli.add_argument("--reference", type=Path, default=Path("evidence/qa/enrollment.json"))
    args = cli.parse_args()
    record = roster(args.source, read(args.config))
    if args.write:
        dump(args.write, record)
    else:
        check(record == read(args.reference), "Source questions changed")
    print(record["overlap"])
