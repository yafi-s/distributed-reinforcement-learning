"""Interrupt the short FLAN-T5 learner mid-commit, recover and check every saved endpoint."""

from __future__ import annotations

import argparse
import multiprocessing
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

from hedge.journal import Journal
from hedge.qa import compare, train
from hedge.wire import check, read

EXIT_CODE = 86


def interrupt(source, folder, cfg):
    """Exit in the child after writing a new slot and trace but before committing them."""
    commit = Journal.commit

    def fail():
        print("Stopped during the second Race commit, just before publishing its head.", flush=True)
        os._exit(EXIT_CODE)

    def hook(journal, model, optimizer, trace):
        crash = journal.directory.name == "671-race" and trace["end"] == 2
        return commit(journal, model, optimizer, trace, before_head=fail if crash else None)

    with patch.object(Journal, "commit", hook):
        train.train(source, folder, cfg, 1, checkpoint_every=1)


def recover(source, folder):
    cfg = read(Path("configs/qa-stream-check.json"))
    child = multiprocessing.get_context("spawn").Process(
        target=interrupt, args=(source, folder, cfg)
    )
    child.start()
    child.join()
    check(child.exitcode == EXIT_CODE, f"Expected injected exit {EXIT_CODE}, got {child.exitcode}")
    root = folder / "recovery"
    heads = {a: read(root / f"671-{a}/head.json")["version"] for a in cfg["arms"]}
    check(heads == dict(uniform=2, race=1, audit=1), "Unexpected committed prefix")
    check((root / "671-race/step-000002.json").exists(), "Missing orphaned trace")
    check(not list((folder / "train").iterdir()), "Published a partial trial")
    print(f"Committed updates {heads}. Discarding the uncommitted Race update.", flush=True)
    train.train(source, folder, cfg, 1, checkpoint_every=1)
    published = Path("evidence/qa/stream-check")
    result = compare.compare(folder, published, cfg, cfg["seeds"], cfg["arms"], fit_only=True)
    print("Matched the uninterrupted run", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=Path("runs/qa-source"))
    args = cli.parse_args()
    with tempfile.TemporaryDirectory(prefix="qa-restart-") as tmp:
        recover(args.source, Path(tmp))
