"""Replay timed learner trajectories off the clock, including the rejected step.

The recorded order determines which samples made the cutoff. Regenerate each
accepted answer under the current model, reconstruct each gradient, and rescore
the last in-budget checkpoint. A timing study cannot be repeated bit for bit
on another host. Its decisions can be replayed without running the workers.
"""

from __future__ import annotations

import argparse
import hashlib
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import wall
from .tasks import load
from .wire import check, dump, read, sha, unpack


def receipt(record, trace_digest):
    """Identify all checked steps and counts. No Torch required for this reduction."""
    rows, result = record["rows"], record["result"]
    history = hashlib.sha256()
    for r in rows:
        history.update(bytes.fromhex(r["state"]))
    return dict(
        trace=trace_digest,
        states=len(rows),
        accepted=sum(len(g["accepted"]) for r in rows for g in r["groups"]),
        trajectory=history.hexdigest(),
        scored=result["state"],
        samples=sum(result[k]["total"] for k in ("sampled", "greedy")),
    )


def check_receipts(path):
    receipts = read(path / "replay.json")
    index = read(path / "index.json")
    check(index.keys() == receipts.keys(), "Missing or extra deadline replay")
    for file, digest in index.items():
        record = unpack(path / file)
        check(digest == sha(path / file), "Deadline trace changed")
        check(receipt(record, digest) == receipts[file], f"Different replay record for {file}")
    return {k: sum(r[k] for r in receipts.values()) for k in ("states", "accepted", "samples")}


def repeat(root, record, cfg, checkpoint, export=None):
    from .decode import evaluate
    from .model import configure
    from .records import load_policy, save_policy
    from .retrace import repeat_update
    from .train import optimizer

    meta = record["metadata"]
    spec = meta["settings"]
    wall._audit_run(record, cfg, spec)
    configure(spec["seed"])
    check(meta["initial"] == sha(checkpoint), "Different supervised model")
    model = load_policy(checkpoint)
    check(model.task.name == spec["task"], "Different task")
    data = root / "data"
    for split in ("train", "test"):
        check(sha(data / f"{model.task.name}-{split}.npz") == meta["data"][split], "Different data")
    train = load(data, model.task, "train")
    start = cfg["test_start"]
    test = load(data, model.task, "test", start + cfg["test"]).subset(slice(start, None))
    check(len(test) == cfg["test"], "Different test window")
    opt = optimizer(model, spec["lr"])
    score = record["result"]
    selected = None
    for i, step in enumerate(record["rows"]):
        repeat_update(model, opt, train, spec, i, step)
        state = wall._state_hash(model.state_dict())
        check(state == step["state"], f"Different policy after update {i + 1}")
        if i + 1 == score["step"]:
            selected = {k: v.clone() for k, v in model.state_dict().items()}
    # The policy after the last update missed the deadline. Discard it even if
    # its trajectory happens to have the very same model hash as the chosen one.
    check(selected is not None and wall._state_hash(selected) == score["state"], "Wrong endpoint")
    model.load_state_dict(selected)
    check(evaluate(model, test) == score["greedy"], "Different greedy evaluation")
    sampled = evaluate(model, test, samples=cfg["samples"], seed=spec["eval_seed"])
    check(sampled == score["sampled"], "Different sampled evaluation")
    if export:
        check(not export.exists(), "Refusing to replace an existing checkpoint")
        export.parent.mkdir(exist_ok=True, parents=True)
        save_policy(export, model)


def _repeat_one(args):
    path, root, (task, seed, arm), export, reference = args
    cfg = read(path / "config.json")
    study = read(path / "study.json")
    file = wall._name(task, seed, arm)
    expected = read(path / "index.json")[file]
    check(sha(path / file) == expected, "Wrong event trace")
    record = unpack(path / file)
    warm = study["tasks"][task]["warm"]
    checkpoint = root / task / str(seed) / "warm" / f"step-{warm}.npz"
    spec = record["metadata"]["settings"]
    check(
        (spec["task"], spec["seed"], spec["arm"]) == (task, cfg["train_seed_offset"] + seed, arm)
        and spec["lr"] == study["tasks"][task]["lr"]
        and spec["eval_seed"] == cfg["test_seed_offset"] + seed,
        "Replay settings disagree with study",
    )
    result = receipt(record, expected)
    # Check the recorded decision chain before regenerating it. A failed
    # receipt comparison must never leave an exported policy behind.
    if reference is not None:
        check(result == reference.get(file), f"Reproduction mismatch for {file}")
    repeat(root, record, cfg, checkpoint, export)
    print(file, result["states"], "states,", result["accepted"], "accepted answers", flush=True)
    return file, result


def run(path, root, *, jobs=1, write=False, cell=None, export=None):
    cfg = read(path / "config.json")
    cells = list(wall.schedule(cfg))
    if cell:
        check(cell in cells and not write, "Choose a recorded cell or write all receipts")
        cells = [cell]
    check(export is None or len(cells) == 1, "Export requires a single run")
    check(isinstance(jobs, int) and jobs > 0, "Invalid process count")
    if export is not None:
        check(not export.exists(), "Refusing to replace an existing checkpoint")
    target = path / "replay.json"
    check(write or target.is_file(), "Missing replay.json. Run a full replay with --write first.")
    reference = None if write else read(target)
    check(write or isinstance(reference, dict), "Invalid replay receipts")
    args = [(path, root, c, export, reference) for c in cells]
    if jobs == 1:
        results = dict(map(_repeat_one, args))
    else:
        with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as pool:
            results = dict(pool.map(_repeat_one, args))
    if write:
        dump(target, results)
        print(check_receipts(path))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=Path("evidence/wall"))
    parser.add_argument("--root", type=Path, default=Path("runs/main"))
    parser.add_argument("--cell", nargs=3, metavar=("TASK", "SEED", "ARM"))
    parser.add_argument("--export", type=Path, help="Write the in-budget policy of one run")
    parser.add_argument(
        "--write", action="store_true", help="Record a full replay after measurement"
    )
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    cell = args.cell and (args.cell[0], int(args.cell[1]), args.cell[2])
    run(args.path, args.root, jobs=args.jobs, write=args.write, cell=cell, export=args.export)
