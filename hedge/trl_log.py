"""Audit uncensored completion logs written by TRL's GRPOTrainer.

Instrument one binary reward function with log_batch. The reader projects only
four numeric columns. Neither prompts nor responses enter the audit report.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from numbers import Integral, Real
from pathlib import Path

import numpy as np

from .audit import compare, summarize

COLUMNS = ("hr_generation", "hr_prompt", "hr_tokens", "hr_success")


def _index(x):
    if not isinstance(x, Integral) or isinstance(x, bool) or x < 0:
        raise ValueError("Expected a nonnegative integer ID, step or token count")
    return int(x)


def _reward(x):
    if not isinstance(x, Real) or x not in (0, 1):
        raise ValueError("Provide a finite binary reward for every generated response")
    return int(x)


def log_batch(log_extra, generation, prompt_ids, completion_ids, rewards):
    """Call once for each complete generated batch inside a TRL reward function.

    generation identifies the *collection* step, not the logging step.
    prompt_ids must be stable integer IDs, with one group per ID per step.
    """
    step = _index(generation)
    rows = []
    for prompt, tokens, reward in zip(prompt_ids, completion_ids, rewards, strict=True):
        if len(tokens) == 0:
            raise ValueError("A response with no generated actions needs separate investigation")
        rows.append((step, _index(prompt), len(tokens), _reward(reward)))
    if not rows:
        raise ValueError("Cannot log an empty collection")
    for key, values in zip(COLUMNS, zip(*rows, strict=True), strict=True):
        log_extra(key, list(values))


def _read(paths):
    import duckdb

    with duckdb.connect(config={"threads": 1}) as db:
        for path in paths:
            local = Path(path).resolve(strict=True)
            if not local.is_file() or any(c in str(local) for c in "*?["):
                raise ValueError("Supply explicit local Parquet paths")
            cursor = db.execute(
                "SELECT hr_generation, hr_prompt, hr_tokens, hr_success FROM read_parquet(?)",
                [str(local)],
            )
            while batch := cursor.fetchmany(4096):
                yield from batch


def groups(rows, expected, roster=None):
    """Validate *all* groups before reporting any result.

    An optional independent roster contains one (generation, prompt ID) pair
    per expected group. It catches whole missing groups, invisible otherwise.
    """
    if _index(expected) < 2:
        raise ValueError("Each group must have at least two siblings")
    pools = defaultdict(list)
    for step, prompt, tokens, y in rows:
        key = (_index(step), _index(prompt))
        length = _index(tokens)
        if not length:
            raise ValueError("Zero-length completion in log")
        pools[key].append((length, _reward(y)))
    if roster is not None:
        pairs = [(_index(step), _index(prompt)) for step, prompt in roster]
        if len(pairs) != len(set(pairs)) or set(pairs) != set(pools):
            raise ValueError("Mismatch with the independent group roster")
    if not pools:
        raise ValueError("No logged generations")
    bad = [len(v) for v in pools.values() if len(v) != expected]
    if bad:
        raise ValueError(
            f"{len(bad)} group(s) have missing or excess siblings. "
            f"Expected {expected}, observed counts {sorted(set(bad))}. "
            "Check dropped samples, duplicate files and repeated prompt IDs."
        )
    return [
        dict(generation=step, prompt_id=prompt, lengths=list(lengths), rewards=list(labels))
        for (step, prompt), replies in sorted(pools.items())
        for lengths, labels in [zip(*replies, strict=True)]
    ]


def inspect(paths, *, expected, keep, roster=None):
    """Return the same paired report as hedge.audit and the validated numeric rows."""
    banks = groups(_read(paths), expected, roster)
    ids = [x["prompt_id"] for x in banks]
    values = [compare(x["lengths"], x["rewards"], expected, keep) for x in banks]
    report = dict(launch=expected, keep=keep, **summarize(np.stack(values), ids))
    return report, banks


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("files", type=Path, nargs="+")
    cli.add_argument("--expected", type=int, required=True, help="Original num_generations")
    cli.add_argument("--keep", type=int, required=True, help="Winners to retain")
    cli.add_argument("--roster", type=Path, help="JSON array of [generation,prompt_id] pairs")
    cli.add_argument("--out", type=Path, help="Write numeric group JSONL to a new file")
    args = cli.parse_args()
    roster = json.loads(args.roster.read_text()) if args.roster else None
    result, banks = inspect(args.files, expected=args.expected, keep=args.keep, roster=roster)
    if args.out:
        with args.out.open("x") as f:
            for bank in banks:
                f.write(json.dumps(bank) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
