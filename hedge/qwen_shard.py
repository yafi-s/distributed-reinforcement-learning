"""Help an existing Qwen bank by computing independent batches in reverse order.

The primary process creates the protocol, walks forward and combines the files.
The helper validates the identical settings and inputs. Only a fully written
batch is linked into the bank. A worker can be interrupted between any batches.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from . import qwen
from .wire import check, dump, read, sha


def assist(data, root, first, last, *, reserve=False, verify_only=False, forward=False):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import duckdb
    import transformers

    cfg = read(root / "protocol.json")
    check(cfg["source_sha256"] == sha(Path(qwen.__file__)), "Generation code differs")
    check(
        cfg["digests"] == qwen.DIGESTS and cfg["instruction"] == qwen.INSTRUCTION,
        "Different inputs",
    )
    check(
        cfg["torch"] == str(torch.__version__)
        and cfg["transformers"] == transformers.__version__
        and read(root / "system.json")["numpy"] == np.__version__,
        "Software mismatch",
    )
    check(cfg["model_dtype"] == "float32" and cfg["split"] in ("train", "test"), "Unknown protocol")
    batch = cfg["batch"]
    indices = np.asarray(cfg["indices"])
    offsets = list(range(0, len(indices), batch))
    check(0 <= first <= last < len(offsets), "Specify inclusive batch numbers starting at zero")
    torch.set_num_threads(cfg["threads"])
    torch.use_deterministic_algorithms(True)
    qwen.sources(data, False)
    with duckdb.connect(config={"threads": 1}) as db:
        rows = db.execute(
            "select question,answer from read_parquet(?)", [str(data / (cfg["split"] + ".parquet"))]
        ).fetchall()
    check(
        np.array_equal(
            indices, np.random.default_rng(cfg["seed"]).permutation(len(rows))[: len(indices)]
        ),
        "Inconsistent prompt selection",
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        data, local_files_only=True, padding_side="left"
    )
    model = transformers.AutoModelForCausalLM.from_pretrained(
        data, dtype=torch.float32, local_files_only=True, attn_implementation="sdpa"
    ).eval()
    option = nullcontext()
    if reserve:
        from .qwen_cpu import reserved

        option = reserved(model, cfg["cap"])
    jobs = offsets[first : last + 1]
    if not forward:
        jobs.reverse()
    with tempfile.TemporaryDirectory(dir=root) as folder, option:
        for offset in jobs:
            path = root / f"batch-{offset}.npz"
            if verify_only:
                check(path.is_file(), "Reference batch is missing")
            elif path.exists():
                continue
            tmp = Path(folder) / path.name
            qwen.sample_bank(
                tmp,
                model,
                tokenizer,
                indices[offset : offset + batch],
                rows,
                cfg["cap"],
                cfg["temp"],
                cfg["seed"],
                offset,
            )
            if verify_only:
                check(sha(tmp) == sha(path), "Recomputed batch differs")
                print("Matched", path.name, sha(tmp), flush=True)
            else:
                try:
                    os.link(tmp, path)
                except FileExistsError:
                    check(sha(path) == sha(tmp), "Two workers produced different results")
            tmp.unlink()


def finalize(root):
    """Publish the combined bank and a receipt after all independent jobs finish."""
    cfg = read(root / "protocol.json")
    offsets = range(0, len(cfg["indices"]), cfg["batch"])
    checksums = {f"batch-{i}.npz": sha(root / f"batch-{i}.npz") for i in offsets}
    qwen.combine(root, offsets)
    dump(root / "batches.json", checksums)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--first", type=int, required=True)
    cli.add_argument("--last", type=int, required=True)
    cli.add_argument(
        "--reserve", action="store_true", help="Bounded append-only cache and grouped CPU attention"
    )
    cli.add_argument(
        "--verify-only",
        action="store_true",
        help="Regenerate and compare existing batches byte for byte",
    )
    cli.add_argument("--forward", action="store_true", help="Use ascending batch order")
    cli.add_argument(
        "--finalize", action="store_true", help="Assemble the bank once all batches exist"
    )
    args = cli.parse_args()
    assist(
        args.data,
        args.out,
        args.first,
        args.last,
        reserve=args.reserve,
        verify_only=args.verify_only,
        forward=args.forward,
    )
    if args.finalize:
        finalize(args.out)
