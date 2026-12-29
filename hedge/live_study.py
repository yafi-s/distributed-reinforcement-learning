"""Short on-policy runs through real workers. Test exact recovery and replay.

Use --produce to run the workers, --retrace to regenerate accepted responses
and updates, or neither to audit the published event records with NumPy.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .trace import file_index, verify
from .wire import check, digest, dump, pack, read, sha


def capture(path: Path):
    head = read(path / "head.json")
    check(
        head["sha256"] == sha(path / f"state-{head['version'] % 2}.npz"),
        "Final optimizer state changed",
    )
    check(sha(path / "policy.npz") == read(path / "result.json")["policy"], "Final model changed")
    return dict(
        **{key: (path / f"{key}.json").read_text() for key in ("settings", "head", "result")},
        steps=[(path / f"step-{i + 1:06d}.json").read_text() for i in range(head["version"])],
        interruption=read(path / "interruption.json")
        if (path / "interruption.json").exists()
        else None,
    )


def run_one(cfg, start, data, dest, seed, lr, arm):
    from .live import run
    from .records import write_json

    args = {key: cfg[key] for key in ("steps", "batch", "workers", "delay_us")}
    if arm == "replica":
        args.update(cfg["replica"])
    inject = args.pop("interrupt", 0)
    proof = dest / "interruption.json"
    kwargs = dict(start=start, out=dest, data=data, seed=40000 + seed, lr=lr, arm=arm, **args)
    if inject and not proof.exists():
        try:
            run(**kwargs, interrupt=inject)
        except InterruptedError as exc:
            if str(exc) != "Injected failure before journal commit":
                raise
            head = read(dest / "head.json")
            check(head["version"] == inject - 1, "Uncommitted state visible after injection")
            check(
                head["sha256"] == sha(dest / f"state-{(inject - 1) % 2}.npz"), "Prior slot was lost"
            )
            orphan = (dest / f"step-{inject:06d}.json").read_text()
            check(
                json.loads(orphan)["state_sha256"] == sha(dest / f"state-{inject % 2}.npz"),
                "Lost orphan state",
            )
            write_json(proof, dict(head=head, orphan=orphan))
        else:
            raise RuntimeError("Failure injection was skipped")
    run(**kwargs)
    return capture(dest)


def _start(root, task, seed):
    spec = read(root / "study.json")["tasks"][task]
    return root / task / str(seed) / "warm" / f"step-{spec['warm']}.npz", spec["lr"]


def produce(config, root, raw, evidence):
    from .records import system

    cfg = read(config)
    evidence.mkdir(parents=True, exist_ok=True)
    dump(evidence / "config.json", cfg)
    dump(evidence / "system.json", system())
    index = {}
    for seed in cfg["seeds"]:
        for task in cfg["tasks"]:
            start, lr = _start(root, task, seed)
            for arm in cfg["arms"]:
                name = f"{task}-{seed}-{arm}"
                print("Training", name, flush=True)
                bundle = run_one(cfg, start, root / "data", raw / name, seed, lr, arm)
                verify(bundle)
                index[name + ".json.gz"] = pack(evidence / (name + ".json.gz"), bundle)
    dump(evidence / "index.json", index)
    dump(evidence / "summary.json", summarize(evidence))


def _recovery(bundle, step, interrupted):
    proof = bundle["interruption"]
    if not interrupted:
        check(proof is None, "Unexpected interruption")
        return
    head = proof["head"]
    orphan = json.loads(proof["orphan"])
    before = bundle["steps"][step - 2]
    after = json.loads(bundle["steps"][step - 1])
    check(head["version"] == step - 1 and orphan["step"] == step, "Interruption at wrong step")
    check(head["settings"] == digest(bundle["settings"]), "Inconsistent interrupted run")
    check(head["sha256"] == json.loads(before)["state_sha256"], "Changed prior state")
    check(
        head["trace"] == digest(before) == orphan["previous"] == after["previous"],
        "Incorrect recovery point",
    )
    check(orphan["state_sha256"] == after["state_sha256"], "Interrupted update did not replay")


def recovery_order(events, slot):
    """A copy may launch or even win before the controller sees a disconnect."""
    lost = [
        i for i, e in enumerate(events) if e["id"][2:4] == [slot, 0] and e["event"] == "disconnect"
    ]
    sent = [i for i, e in enumerate(events) if e["id"][2:4] == [slot, 1] and e["event"] == "send"]
    won = [
        i
        for i, e in enumerate(events)
        if e["id"][2] == slot and e["id"][3] > 0 and e.get("status") == "accepted"
    ]
    check(
        len(lost) == len(sent) == len(won) == 1 and sent[0] < won[0],
        "No valid replacement for the killed attempt",
    )
    if lost[0] < sent[0]:
        return "retry"
    return "replica_finished" if won[0] < lost[0] else "replica_inflight"


def summarize(path):
    cfg = read(path / "config.json")
    totals = Counter()
    refs = {}
    pairs = 0
    rows = []
    for name, bundle in file_index(path):
        report = verify(bundle)
        arm = report["arm"]
        task, seed = report["task"], report["seed"] - 40000
        check(name == f"{task}-{seed}-{arm}.json.gz", "Mislabeled live run")
        check(report["steps"] == cfg["steps"], "Wrong run length")
        settings = json.loads(bundle["settings"])
        for key in ("batch", "workers", "delay_us"):
            check(settings[key] == cfg[key], "Wrong worker settings")
        disrupted = arm == "replica"
        for key in ("pause_us", "kill_step"):
            check(settings[key] == (cfg["replica"][key] if disrupted else 0), "Unexpected fault")
        _recovery(bundle, cfg["replica"]["interrupt"], disrupted)
        stats = report["counts"]
        check(stats.get("timeout", 0) == 0, "Unexpected timeout")
        check(stats.get("disconnect", 0) == int(disrupted), "Unexpected process loss count")
        if disrupted:
            check(stats.get("replicas", 0) >= 1, "No speculative copy was launched")
            step = json.loads(bundle["steps"][settings["kill_step"] - 1])
            group = step["groups"][0]
            report["replacement"] = recovery_order(group["events"], group["planned"][1])
        for text in bundle["steps"]:
            for row in json.loads(text)["groups"]:
                for event in row["events"]:
                    if event["event"] == "send":
                        paused = row["group"] == 0 and event["id"][2:4] == [row["planned"][0], 0]
                        check(
                            event["pause_us"] == (settings["pause_us"] if paused else 0),
                            "Incorrect delay",
                        )
        totals.update(stats)
        states = report.pop("states")
        refs[task, seed, arm] = (settings["initial"], settings["data"], states, bundle["result"])
        rows.append(dict(file=name, **report))
    for seed in cfg["seeds"]:
        for task in cfg["tasks"]:
            for arm in cfg["arms"]:
                check((task, seed, arm) in refs, "Missing live arm")
            check(
                refs[task, seed, "uniform"] == refs[task, seed, "replica"],
                "A replica changed training",
            )
            pairs += 1
    check(len(refs) == len(cfg["seeds"]) * len(cfg["tasks"]) * len(cfg["arms"]), "Unexpected arm")
    return dict(
        paired_runs=pairs, matched_updates=pairs * cfg["steps"], totals=dict(totals), runs=rows
    )


def retrace_all(path, root, output):
    from .retrace import retrace

    records = {}
    for name, bundle in file_index(path):
        settings = json.loads(bundle["settings"])
        start, _ = _start(root, settings["task"], settings["seed"] - 40000)
        records[name] = retrace(bundle, start, root / "data")
        print("Replayed", name, records[name], flush=True)
    dump(output, records)


def check_retrace(path, stats):
    runs = read(path / "retrace.json")
    check(len(runs) == len(stats["runs"]), "Missing retrace")
    for row in stats["runs"]:
        expected = dict(
            states=row["steps"], responses=row["counts"]["accepted"], policy=row["policy"]
        )
        check(runs[row["file"]] == expected, "Retrace receipt differs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/live.json"))
    parser.add_argument("--root", type=Path, default=Path("runs/main"))
    parser.add_argument("--raw", type=Path, default=Path("runs/live"))
    parser.add_argument("--produce", action="store_true")
    parser.add_argument("--retrace", action="store_true")
    args = parser.parse_args()
    if args.produce:
        produce(args.config, args.root, args.raw, args.path)
    stats = summarize(args.path)
    check(stats == read(args.path / "summary.json"), "Wrong summary")
    if args.retrace:
        retrace_all(args.path, args.root, args.path / "retrace.json")
    if (args.path / "retrace.json").exists():
        check_retrace(args.path, stats)
    print(stats["matched_updates"], "matched uniform-replica states.", stats["totals"])


if __name__ == "__main__":
    main()
