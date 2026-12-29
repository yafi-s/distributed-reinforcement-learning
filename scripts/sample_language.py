"""Recreate the fresh language bank using the pinned, bounded CPU sampler."""

import argparse
import os
from pathlib import Path

from hedge.wire import check, dump, read, sha


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path, help="Cache for the pinned model and questions")
    cli.add_argument("out", type=Path, help="New or resumable experiment folder")
    cli.add_argument("--reference", type=Path, default=Path("evidence/qwen"))
    cli.add_argument(
        "--fetch", action="store_true", help="Download and verify missing source files"
    )
    cli.add_argument("--first", type=int, default=0, help="First batch number, inclusive")
    cli.add_argument("--last", type=int, default=63, help="Last batch number, inclusive")
    cli.add_argument("--reverse", action="store_true")
    cli.add_argument(
        "--check-cache",
        action="store_true",
        help="Also regenerate the first assigned batch with the stock cache",
    )
    args = cli.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from hedge import qwen, qwen_shard
    from hedge.records import system

    check(args.out.resolve() != args.reference.resolve(), "Keep the published evidence immutable")
    cfg = read(args.reference / "protocol.json")
    check(
        cfg["source_sha256"] == sha(Path(qwen.__file__)),
        "A different generation implementation is installed",
    )
    qwen.sources(args.data, args.fetch)
    args.out.mkdir(parents=True, exist_ok=True)
    settings = args.out / "protocol.json"
    if settings.exists():
        check(read(settings) == cfg, "Different protocol in target folder")
    else:
        dump(settings, cfg)
        dump(args.out / "system.json", system())
    qwen_shard.assist(
        args.data, args.out, args.first, args.last, reserve=True, forward=not args.reverse
    )
    if args.check_cache:
        first = args.last if args.reverse else args.first
        qwen_shard.assist(args.data, args.out, first, first, reserve=False, verify_only=True)
    expected = read(args.reference / "batches.json")
    files = {p.name: p for p in args.out.glob("batch-*.npz")}
    check(set(files) <= set(expected), "Unexpected batches")
    if set(files) == set(expected):
        qwen_shard.finalize(args.out)
        matches = sum(sha(p) == expected[k] for k, p in files.items())
        print(f"Combined {len(files)} batches, {matches} byte-identical to the published files.")
        print("Bank digest", sha(args.out / "bank.npz"))
    else:
        print(f"{len(files)} of {len(expected)} batches saved. Rerun to finish.")


if __name__ == "__main__":
    main()
