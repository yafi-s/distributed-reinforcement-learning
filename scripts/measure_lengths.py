"""Re-tokenize all public RLHF Book rollout shards without retaining raw text."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

os.environ.setdefault("RAYON_NUM_THREADS", "1")
import duckdb
import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
REV = "00ae8aad1285028de1cad8ff7df4789923c3eafd"
BASE = f"https://huggingface.co/datasets/RLHF-Book/gsm8k-qwen3-0.6B-rollouts/resolve/{REV}/data/"
TOKEN = "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/c1899de289a04d12100db370d81485cdf75e47ca/tokenizer.json"
TOK_SHA = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"


def fetch(url, sha, dst):
    with urllib.request.urlopen(url, timeout=120) as src, dst.open("wb") as f:
        shutil.copyfileobj(src, f)
    with dst.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError(f"Unexpected contents for {dst.name}")


def measure(tokenizer, path, dst):
    conn = duckdb.connect(config={"threads": 1})
    query = conn.execute("SELECT prompt, completions, rewards FROM read_parquet(?)", [str(path)])
    lengths, labels, ids = [], [], []
    while (row := query.fetchone()) is not None:
        prompt, answers, rewards = row
        if len(answers) != 100 or len(rewards) != 100 or not set(rewards) <= {0, 1}:
            raise ValueError("Malformed rollout set")
        values = [len(t.ids) for t in tokenizer.encode_batch(answers, add_special_tokens=False)]
        if max(values) > 65535 or any(
            not count and answer for count, answer in zip(values, answers, strict=True)
        ):
            raise ValueError("Unexpected retokenized length")
        lengths.append(values)
        labels.append(rewards)
        ids.append(hashlib.sha256(prompt.encode()).hexdigest())
    conn.close()
    tmp = dst.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f,
            lengths=np.array(lengths, np.uint16),
            rewards=np.array(labels, np.int8),
            ids=np.array(ids),
        )
    tmp.replace(dst)


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    digests = json.loads((ROOT / "configs/rollout-shards.json").read_text())
    with tempfile.TemporaryDirectory(dir=out) as folder:
        root = Path(folder)
        fetch(TOKEN, TOK_SHA, root / "tokenizer.json")
        tokenizer = Tokenizer.from_file(str(root / "tokenizer.json")).compile()
        for split in ["test", "train"]:
            lengths, labels, ids = [], [], []
            for name, sha in digests.items():
                if not name.startswith(split):
                    continue
                dst = out / Path(name).with_suffix(".npz")
                if not dst.exists():
                    path = root / "input.parquet"
                    fetch(BASE + name, sha, path)
                    measure(tokenizer, path, dst)
                with np.load(dst, allow_pickle=False) as chunk:
                    lengths.append(chunk["lengths"])
                    labels.append(chunk["rewards"])
                    ids.extend(chunk["ids"].tolist())
                print(name, len(lengths[-1]), flush=True)
            y = np.concatenate(labels)
            size, wins = {"test": (1319, 102245), "train": (7473, 602611)}[split]
            if len(ids) != size or y.sum() != wins:
                raise ValueError("Rollout totals do not match the release")
            print(split, len(ids), "unique", len(set(ids)), "correct", y.sum(), flush=True)
            raw = np.concatenate(lengths)
            empty = raw == 0
            print(split, "empty responses", empty.sum(), "empty wins", y[empty].sum(), flush=True)
            np.savez_compressed(
                out / f"{split}.npz",
                # Empty decoded answers still require a termination step.
                lengths=np.maximum(raw, 1),
                empty=empty,
                rewards=y,
                cluster=np.unique(ids, return_inverse=True)[1],
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    main(cli.parse_args().out)
