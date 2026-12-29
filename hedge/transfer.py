"""Compare cross-process KV continuation with restarting the same logical sample."""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .tasks import load, task_for
from .trace import _score
from .wire import check, dump, equivalent, pack, read, sha, unpack

_decoder = None


def _open(file):
    from .handoff import Decoder
    from .model import configure
    from .records import load_policy

    configure(67)
    return Decoder(load_policy(file).eval(), 1)


def _init(file):
    global _decoder
    _decoder = _open(file)


def _worker(stream, packet):
    return _decoder.run(stream, frame=packet).actions


def _order(n, pauses, seed):
    check(n % len(pauses) == 0, "Assign each interruption equally often")
    return np.random.default_rng(seed).permutation(np.tile(pauses, n // len(pauses))).tolist()


def _pair(src, pool, seed, row, x, after):
    from .handoff import Stream

    rng = np.random.default_rng([seed, row, 72])
    stream = Stream(1, row, 0, tuple(map(int, x)), tuple(rng.random(src.model.task.horizon)))
    resume_first = bool(rng.integers(2))
    part = src.run(stream, pause_after=after)
    item = dict(index=row, prompt=list(stream.prompt), pause=after, prefix=list(part.actions))
    if part.packet is not None:
        item.update(encode_ns=part.encode_ns, size=len(part.packet), resume_first=resume_first)
        for resume in (resume_first, not resume_first):
            mode = "resume" if resume else "restart"
            begin = time.monotonic_ns()
            a = pool.submit(_worker, stream, part.packet if resume else None).result(timeout=90)
            item[mode + "_ns"] = time.monotonic_ns() - begin
            item[mode] = list(a)
    return item


def measure(root, path, cfg):
    from .records import system

    path.mkdir(parents=True, exist_ok=False)
    spec = read(root / "study.json")
    dump(path / "config.json", cfg)
    for j, task in enumerate(cfg["tasks"]):
        seed = cfg["seed"] + j
        steps = spec["tasks"][task]["warm"]
        checkpoint = root / task / str(cfg["checkpoint_seed"]) / "warm" / f"step-{steps}.npz"
        src = _open(checkpoint)
        workload = load(root / "data", task_for(task), "valid")
        start, n = cfg["start"], cfg["prompts"]
        start_warm = start - cfg["warmup"]
        check(start_warm >= 0 and start + n <= len(workload), "Invalid handoff slice")
        trials = _order(n, cfg["pause"], seed)
        with ProcessPoolExecutor(
            max_workers=1,
            mp_context=mp.get_context("spawn"),
            initializer=_init,
            initargs=(checkpoint,),
        ) as pool:
            for i in range(start_warm, start):
                _pair(src, pool, seed, i, workload.prompts[i], 1)
            rows = [
                _pair(src, pool, seed, i, workload.prompts[i], h)
                for i, h in enumerate(trials, start)
            ]
        info = dict(
            system=system(),
            model=sha(checkpoint),
            validation=sha(root / "data" / f"{task}-valid.npz"),
        )
        pack(path / f"{task}.json.gz", dict(rows=rows, info=info))
        print(task, len(rows), "interruptions checked", flush=True)


def _verify(row, task, shape, expected, seed):
    h = row["pause"]
    check(h == expected, "Wrong interruption point")
    prefix = row["prefix"]
    if "size" not in row:
        check(len(prefix) <= h, "Early termination beyond checkpoint")
        _score(task, row["prompt"], prefix + [-1] * (task.horizon - len(prefix)))
        return False
    seq = row["resume"]
    check(
        seq == row["restart"] and seq[:h] == prefix and len(prefix) == h < len(seq) <= task.horizon,
        "Different action after a handoff",
    )
    _score(task, row["prompt"], seq + [-1] * (task.horizon - len(seq)))
    rng = np.random.default_rng([seed, row["index"], 72])
    rng.random(task.horizon)
    check(bool(rng.integers(2)) == row["resume_first"], "Different arm order")
    expected_size = 69 + h + shape["layers"] * 2 * (task.prompt_size + h - 1) * shape["width"] * 4
    check(expected_size == row["size"], "Missing cache payload")
    check(min(row[k + "_ns"] for k in ("resume", "restart", "encode")) > 0, "Invalid latency")
    return True


def summary(path, study):
    cfg = read(path / "config.json")
    result = []
    for j, task in enumerate(cfg["tasks"]):
        seed = cfg["seed"] + j
        model = task_for(task)
        rows = unpack(path / f"{task}.json.gz")["rows"]
        order = _order(cfg["prompts"], cfg["pause"], seed)
        valid = []
        for i, (row, h) in enumerate(zip(rows, order, strict=True)):
            check(row["index"] == cfg["start"] + i, "Missing example")
            if _verify(row, model, study["shape"], h, seed):
                valid.append(row)
        for pause in cfg["pause"]:
            section = [r for r in valid if r["pause"] == pause]
            report = dict(task=task, pause=pause, attempts=order.count(pause), matched=len(section))
            if section:
                encode, resume, restart = [
                    np.array([r[k + "_ns"] for r in section]) / 1e6
                    for k in ("encode", "resume", "restart")
                ]
                report.update(
                    bytes=section[0]["size"],
                    saved_actions=pause * len(section),
                    restart_ms=float(np.median(restart)),
                    resume_ms=float(np.median(resume + encode)),
                    encode_ms=float(np.median(encode)),
                    median_delta_ms=float(np.median(encode + resume - restart)),
                    resume_faster=int(np.sum(encode + resume < restart)),
                )
            result.append(report)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path)
    cli.add_argument("--root", type=Path, default=Path("runs/main"))
    cli.add_argument("--config", type=Path, default=Path("configs/handoff.json"))
    cli.add_argument("--study", type=Path, default=Path("configs/main.json"))
    cli.add_argument("--measure", action="store_true")
    args = cli.parse_args()
    if args.measure:
        measure(args.root, args.path, read(args.config))
    result = summary(args.path, read(args.study))
    if args.measure:
        dump(args.path / "summary.json", result)
    else:
        check(equivalent(result, read(args.path / "summary.json")), "Handoff summary differs")
    for row in result:
        print(row)
