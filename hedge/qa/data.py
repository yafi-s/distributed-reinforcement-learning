"""Build a local-only question bank from pinned SQuAD and AdversarialQA sources."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import string
import unicodedata
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..wire import check, digest, dump, read, sha

SOURCES = Path("configs/qa-sources.json")
SPLITS = ("pilot", "tune", "train", "squad", "adv")
LIMIT = 320
PUNCT = str.maketrans("", "", string.punctuation)
ARTICLES = re.compile(r"\b(a|an|the)\b")


def fetch(root: Path, download=False, *, model_only=False):
    """Network access is opt-in. Always check files before use."""
    for key, src in read(SOURCES).items():
        if model_only and not key.startswith("flan/"):
            continue
        path = root / key
        if download and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            with urllib.request.urlopen(src["url"], timeout=180) as r, tmp.open("wb") as f:
                shutil.copyfileobj(r, f)
            check(sha(tmp) == src["sha256"], f"Download hash mismatch {key}")
            tmp.replace(path)
        check(path.is_file() and sha(path) == src["sha256"], f"Missing or changed source {key}")


def tokenizer(root: Path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(root / "flan", local_files_only=True, use_fast=True)


def normalize(text: str) -> str:
    """SQuAD v1.1 normalization, including deletion of ASCII punctuation."""
    return " ".join(ARTICLES.sub(" ", text.lower().translate(PUNCT)).split())


def identity(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().replace("_", " ").split())


def metrics(normalized: str, gold: list[str]) -> tuple[bool, float]:
    """Take the best score against any reference. Empty overlap receives F1 zero."""
    predicted = Counter(normalized.split())
    best = 0.0
    for label in gold:
        words = label.split()
        hits = sum((predicted & Counter(words)).values())
        if hits:
            best = max(best, 2 * hits / (predicted.total() + len(words)))
    return normalized in gold, best


@dataclass
class Question:
    uid: str
    title: str
    passage: str
    ids: list[int]
    gold: list[str]


def _rows(con, root, name):
    return con.execute(
        "select id, title, context, question, answers.text from read_parquet(?) order by id",
        [str(root / (name + ".parquet"))],
    ).fetchall()


def partitions(con, root):
    squad = _rows(con, root, "squad-validation")
    adv = _rows(con, root, "adv-validation")
    train = _rows(con, root, "squad-train")
    titles = sorted({x[1] for x in train}, key=digest)
    check(len(titles) == 442, "Source changed")
    # The exploratory throughput check used the first 16 titles under this ordering.
    roles = {
        x: ("pilot" if i < 16 else "tune" if i < 24 else "train") for i, x in enumerate(titles)
    }
    result = {part: [] for part in SPLITS}
    result.update(squad=squad, adv=adv)
    blocked = {identity(row[3]) for row in squad + adv}
    filtered = {}
    for split in ("pilot", "tune", "train"):
        candidates = [row for row in train if roles[row[1]] == split]
        result[split] = [x for x in candidates if identity(x[3]) not in blocked]
        filtered[split] = len(candidates) - len(result[split])
        blocked.update(identity(row[3]) for row in candidates)
    for col in (1, 2, 3):
        seen = set()
        for split in ("pilot", "tune", "train"):
            values = {identity(row[col]) for row in result[split]}
            check(not seen.intersection(values), f"Partition leakage in column {col}")
            seen.update(values)
        check(all(identity(row[col]) not in seen for row in squad + adv), "Validation leakage")
    return result, filtered


def prepare(root: Path):
    import duckdb

    tk = tokenizer(root)
    with duckdb.connect(config={"threads": 1}) as con:
        splits, excluded = partitions(con, root)
    bank = root / "bank"
    bank.mkdir(exist_ok=True)
    info = {
        "sources": sha(SOURCES),
        "limit": LIMIT,
        "cross_split_questions_removed": excluded,
        "splits": {},
    }
    for part, rows in splits.items():
        path = bank / (part + ".jsonl")
        lengths, titles, passages = [], set(), set()
        with path.open("w") as out:
            for start in range(0, len(rows), 256):
                batch = rows[start : start + 256]
                prompts = [f"question: {q} context: {ctx}" for _, _, ctx, q, _ in batch]
                input_ids = tk(prompts, verbose=False, return_attention_mask=False).input_ids
                for (uid, title, ctx, _, references), ids in zip(batch, input_ids, strict=True):
                    if len(ids) > LIMIT:
                        continue
                    check(len(references) >= 1 and ids[-1] == tk.eos_token_id, "Malformed row")
                    item = [
                        digest(uid),
                        digest(title),
                        digest(ctx),
                        ids,
                        [normalize(g) for g in references],
                    ]
                    out.write(json.dumps(item, separators=(",", ":")) + "\n")
                    lengths.append(len(ids))
                    titles.add(title)
                    passages.add(ctx)
        stats = dict(
            raw=len(rows),
            count=len(lengths),
            articles=len(titles),
            passages=len(passages),
            input_tokens=sum(lengths),
            sha256=sha(path),
        )
        info["splits"][part] = stats
        print(part, stats, flush=True)
    dump(bank / "index.json", info)


def bank_info(root: Path):
    obj = read(root / "bank/index.json")
    check(obj["sources"] == sha(SOURCES) and obj["limit"] == LIMIT, "Source version mismatch")
    return obj


def questions(root: Path, split: str, subset=None) -> list[Question]:
    check(split in SPLITS, "Unknown split")
    path = root / f"bank/{split}.jsonl"
    check(sha(path) == bank_info(root)["splits"][split]["sha256"], "Corrupt question bank")
    lookup = None if subset is None else set(subset)
    with path.open() as f:
        rows = {
            i: Question(*json.loads(line))
            for i, line in enumerate(f)
            if lookup is None or i in lookup
        }
    return list(rows.values()) if subset is None else [rows[i] for i in subset]


def train_indices(seed: int, population: int, size: int) -> np.ndarray:
    return np.random.default_rng([7401, seed]).choice(population, size=size, replace=False)


def partition_digest(items: list[Question]) -> str:
    return hashlib.sha256(b"".join(bytes.fromhex(item.uid) for item in items)).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--download", action="store_true")
    cli = parser.parse_args()
    fetch(cli.root, cli.download)
    prepare(cli.root)
