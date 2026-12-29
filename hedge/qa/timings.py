"""Check the two CPU comparisons without a model, tokenizer or training framework."""

from __future__ import annotations

import argparse
from pathlib import Path

from ..wire import check, dump, equivalent, read, unpack
from . import benchmark, cancellation


def verify(folder, configs=Path("configs"), write=False):
    cfg = read(configs / "qa.json")
    sharing = read(folder / "prefix.json")
    stopping = unpack(folder / "cancellation.json.gz")
    identity = {k: sharing[k] for k in ("torch", "arch", "core", "threads")}
    check(all(stopping[k] == val for k, val in identity.items()), "CPU environments differ")
    check(sharing["input"] != stopping["input"], "Different tapes gave identical question order")
    result = dict(
        machine=identity,
        sharing=benchmark.summarize(sharing, cfg),
        cancellation=cancellation.summarize(stopping, cfg),
    )
    output = folder / "timings.json"
    if write:
        dump(output, result)
    else:
        check(equivalent(read(output), result), "CPU comparison changed")
    for tag, metrics in result["cancellation"].items():
        for name, row in metrics.items():
            print(
                f"{tag:9s} {name:7s} {row['tokens']:6d} tokens, {row['nodes']:6d} nodes, "
                f"{row['changed']:d} mismatched prefixes, "
                f"{row['median_ms']:.1f} ms, {row['median_paired_pct']:+.1f}% vs Preselect"
            )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?", default=Path("evidence/qa"))
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    verify(args.folder, write=args.write)
