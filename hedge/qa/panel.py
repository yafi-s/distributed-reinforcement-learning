"""Evaluation cohorts, stable common random tapes and literal-answer baselines."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from ..wire import check, digest, sha
from . import data


def _by_context(rows):
    index = {}
    for item in sorted(rows, key=lambda q: digest("paired:" + q.uid)):
        index.setdefault((item.title, item.passage), item)
    return index


def panels(root: Path, cfg):
    source = data.questions(root, cfg["eval_split"])
    selected = data.train_indices(76100, len(source), cfg["eval_examples"])
    main = [source[i] for i in selected]
    regular, adversarial = [], []
    if cfg["eval_split"] == "squad":
        a, b = _by_context(source), _by_context(data.questions(root, "adv"))
        shared = sorted(a.keys() & b.keys())
        regular, adversarial = [a[k] for k in shared], [b[k] for k in shared]
    unique = {q.uid: q for q in main + regular + adversarial}
    items = sorted(unique.values(), key=lambda x: (len(x.ids), x.uid))
    lookup = {q.uid: i for i, q in enumerate(items)}

    def ids(rows):
        return np.array([lookup[q.uid] for q in rows], dtype=np.int32)

    def codes(values):
        return np.unique(values, return_inverse=True)[1].astype(np.int32)

    panel = dict(
        main=ids(main),
        regular=ids(regular),
        adversarial=ids(adversarial),
        question=np.array([q.uid for q in items], dtype="S64"),
        title=codes([q.title for q in items]),
        passage=codes([q.passage for q in items]),
        references=np.array([len(q.gold) for q in items], dtype=np.int16),
        short=np.array([min(len(ans.split()) for ans in q.gold) <= 2 for q in items]),
        tokens=np.array([len(q.ids) for q in items], dtype=np.int16),
    )
    return items, panel


def constants(root, split, items, main_ids):
    """Only aggregate counts leave the local bank. The oracle sees evaluation labels."""
    path = root / "bank" / (split + ".jsonl")
    check(sha(path) == data.bank_info(root)["splits"][split]["sha256"], "Corrupt fit partition")
    with path.open() as f:
        labels = Counter(json.loads(line)[4][0] for line in f)
    labels.pop("", None)
    common = max(labels, key=labels.get)
    counts = Counter(label for i in main_ids for label in set(items[i].gold) if label)
    return dict(training_mode_hits=counts[common], oracle_constant_hits=max(counts.values()))


def eval_tape(items, cfg):
    return np.stack(
        [
            np.random.default_rng([7408, int(row.uid[:16], 16)]).random(
                (1 + cfg["eval_samples"], cfg["limit"])
            )
            for row in items
        ]
    )
