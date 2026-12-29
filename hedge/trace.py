"""Independently check live scheduler events and the gradients' sample weights.

Only NumPy is needed. This reader deliberately does not import the C++ dispatcher,
PyTorch, or the production coefficient tables. See retrace for exact model replay.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from .tasks import task_for
from .wire import check, digest, read, sha, unpack


def _expected(rows, winners, plan, full, mode, arm, p, beta):
    """Direct subset enumeration for a small group. Only completed rows are visible."""
    index = {slot: i for i, slot in enumerate(rows)}
    y = np.array(list(rows.values()), dtype=np.float64)
    k = len(plan)

    def g(subset):
        z = np.zeros_like(y)
        use = [index[i] for i in subset]
        r = y[use]
        if r.min() != r.max():
            z[use] = (r - r.mean()) / (k * r.std())
        return z

    if mode in {"uniform", "replica"}:
        return g(plan)
    fast = g(winners)
    if arm == "race":
        return fast
    if arm == "mixture":
        return g(plan) if full else fast
    if not full:
        return beta * fast
    if arm == "paired":
        target = g(plan)
    else:
        check(arm == "audit" and k <= 12, "Direct audit oracle supports k <= 12")
        tail = tuple(sorted(set(plan) - set(winners)))
        target = np.mean([g(x + tail) for x in combinations(winners, k - len(tail))], axis=0)
    return beta * fast + (target - beta * fast) / p


def _score(task, prompt, padded):
    """Scalar verifier independent of the vectorized training environment."""
    check(len(padded) == task.horizon and len(prompt) == task.prompt_size, "Invalid dimensions")
    a = [v for v in padded if v != -1]
    check(a and padded == a + [-1] * (task.horizon - len(a)), "Invalid padding")
    check(all(0 <= v < task.actions for v in a), "Unknown action")
    if task.name == "arithmetic":
        check(1 <= a[0] <= 5 and len(a) >= 3 and a[-1] == 0, "Invalid expression")
        used = {a[0] - 1}
        value = prompt[a[0] - 1]
        for v in a[1:-1]:
            op, index = divmod(v - 1, 5)
            check(op in (1, 2, 3) and index not in used, "Operand reuse or illegal operation")
            used.add(index)
            x = prompt[index]
            value = (value + x, value - x, value * x)[op - 1]
        return len(a), int(value == prompt[5])
    check(prompt.count(2) == prompt.count(3) == 1, "Bad board")
    r, c = divmod(prompt.index(2), 4)
    for i, v in enumerate(a, 1):
        dr, dc = [(-1, 0), (0, 1), (1, 0), (0, -1)][v]
        r, c = r + dr, c + dc
        square = prompt[r * 4 + c] if 0 <= r < 4 and 0 <= c < 4 else 1
        if square in (1, 3) or i == task.horizon:
            check(i == len(a), "Route continues past termination")
            return i, int(square == 3)
    raise ValueError("Unfinished route")


def check_events(row, workers, delay, *, spare=1, attempts=3):
    """Replay ownership, retirement, retry and cutoff rules using Python sets."""
    planned, order, early = row["planned"], row["order"], row["early"]
    mode = row["mode"]
    k, n = len(planned), len(order)
    check(mode in {"uniform", "replica", "race", "audit"}, "Unknown mode")
    check(2 <= k <= n and sorted(order) == list(range(n)), "Invalid launch order")
    check(len(set(planned)) == k and set(planned) <= set(order), "Invalid plan")
    competing = mode in {"race", "audit"}
    launched = Counter()
    stats = Counter(groups=1)
    active = {}
    starts = {}
    cancellations = set()
    hedged = set()
    accepted = {}
    prev = 0
    final = 0

    def wanted(slot):
        if slot in accepted:
            return False
        if competing and len(accepted) < k:
            return True
        return mode != "race" and slot in planned

    for event in row["events"]:
        name, now = event["event"], event["us"]
        ticket = tuple(event["id"])
        version, group, slot, attempt, worker = ticket
        check((version, group) == (row["version"], row["group"]), "Stale event")
        check(0 <= worker < workers and 0 <= slot < n, "Outside worker or ticket range")
        check(prev <= now <= row["drained_us"], "Clock regression")
        prev = now
        stats[name] += 1
        if name == "send":
            check(worker not in active and wanted(slot), "Dispatch to a busy worker or closed slot")
            check(launched[slot] == attempt < attempts, "Non-sequential attempt or retry limit")
            live = {t[2] for t in active.values()}
            first = next(
                (s for s in order if wanted(s) and s not in live and launched[s] < attempts), None
            )
            if slot in live:
                check(
                    mode == "replica"
                    and first is None
                    and len(hedged) < spare
                    and slot not in hedged,
                    "Speculation violated launch priority or budget",
                )
                # The native scheduler copies the oldest eligible attempt.
                # Equal send timestamps are resolved by logical dispatch order,
                # independently of the iteration order of active worker pipes.
                candidates = [
                    (starts[t], order.index(t[2]), t[2])
                    for t in active.values()
                    if wanted(t[2]) and t[2] not in hedged and launched[t[2]] < attempts
                ]
                check(candidates, "No eligible attempt to copy")
                oldest, _, expected = min(candidates)
                check(expected == slot, "Replica skipped an older eligible attempt")
                check(now - oldest >= delay, "Replica launched early")
                hedged.add(slot)
                stats["replicas"] += 1
            else:
                check(first == slot, "Wrong dispatch order")
                stats["retries"] += int(attempt > 0)
            active[worker] = ticket
            starts[ticket] = now
            launched[slot] += 1
            continue
        check(active.get(worker) == ticket, "Missing dispatch, duplicate or recycled worker")
        if name == "cancel":
            check(not wanted(slot) and ticket not in cancellations, "Invalid cancellation")
            cancellations.add(ticket)
            continue
        check(name in {"complete", "cancelled", "disconnect", "timeout"}, "Unknown event")
        check(name != "cancelled" or ticket in cancellations, "Missing cancel request")
        del active[worker]
        if name in {"complete", "cancelled"}:
            count = event.get("tokens")
            check(
                type(count) is int and count >= int(name == "complete"),
                "Missing, negative or empty token count",
            )
            stats["tokens"] += count
        else:
            check("tokens" not in event, "Unobserved attempt charged as decoded work")
        if not wanted(slot):
            status = "ignored"
        elif name == "complete":
            status = "accepted"
            accepted[slot] = event["tokens"]
            stats["accepted"] += 1
            stats["retained_tokens"] += event["tokens"]
            final = now
        else:
            status = "failed"
        check(event["status"] == status, "Unexpected resolution")
        if name == "complete" and status == "ignored" and slot in accepted:
            check(event["tokens"] == accepted[slot], "Two copies reported different lengths")
    check(not active and not any(wanted(s) for s in order), "Undrained or incomplete group")
    check(len(early) == k and list(accepted)[:k] == early, "Wrong early set")
    check(row["accepted"] == sorted(accepted), "Wrong accepted set")
    check(final <= row["barrier_us"] <= row["drained_us"], "Invalid completion timestamp")
    check(row["observed_tokens"] == stats["tokens"], "Token accounting mismatch")
    return stats, accepted


def check_group(row, settings, task, version, group):
    rule = settings["rule"]
    arm = settings["arm"]
    check((row["version"], row["group"]) == (version, group), "Out of order prompt")
    rng = np.random.default_rng([settings["seed"], version, group])
    rng.random((rule["n"], task.horizon))
    order = rng.permutation(rule["n"]).tolist()
    plan = rng.permutation(rule["n"])[: rule["k"]].tolist()
    full = bool(rng.random() < rule["p"])
    check(
        (order, plan, full) == (row["order"], row["planned"], row["audit"]),
        "Randomization mismatch",
    )
    mode = arm if arm in {"uniform", "replica", "race"} else ("audit" if full else "race")
    check(row["mode"] == mode, "Incorrect continuation")
    stats, counts = check_events(row, settings["workers"], settings["delay_us"])
    check(
        all(event.get("tokens", 0) <= task.horizon for event in row["events"]),
        "Worker exceeded the action horizon",
    )
    rewards = {}
    for slot, action in zip(row["accepted"], row["actions"], strict=True):
        length, y = _score(task, row["prompt"], action)
        check(counts[slot] == length, "Reported length disagrees with answer")
        rewards[slot] = y
    check(list(rewards.values()) == row["rewards"], "Verifier mismatch")
    weights = _expected(rewards, row["early"], plan, full, mode, arm, rule["p"], rule["beta"])
    check(
        len(row["weights"]) == len(weights)
        and np.allclose(row["weights"], weights, atol=1e-12, rtol=1e-12),
        "Incorrect gradient coefficients",
    )
    stats["wins"] = sum(rewards.values())
    return stats


def verify(bundle: dict):
    cfg, head, result = (json.loads(bundle[name]) for name in ("settings", "head", "result"))
    check(head["settings"] == digest(bundle["settings"]), "Settings mismatch")
    check(len(bundle["steps"]) == result["steps"] == head["version"] > 0, "Missing update")
    previous = None
    total = Counter()
    task = task_for(cfg["task"])
    states = []
    for version, text in enumerate(bundle["steps"]):
        item = json.loads(text)
        check(item["previous"] == previous and item["step"] == version + 1, "Broken trace chain")
        check(len(item["groups"]) == cfg["batch"] and math.isfinite(item["grad_norm"]), "Bad batch")
        stats = Counter()
        for group, row in enumerate(item["groups"]):
            stats.update(check_group(row, cfg, task, version, group))
        check(
            stats["accepted"] == item["observed_count"] and stats["wins"] == item["observed_wins"],
            "Bad totals",
        )
        total.update(stats)
        previous = digest(text)
        states.append(item["state_sha256"])
    check((previous, states[-1]) == (head["trace"], head["sha256"]), "Head mismatch")
    return dict(
        task=cfg["task"],
        seed=cfg["seed"],
        arm=cfg["arm"],
        steps=len(states),
        counts=dict(total),
        states=states,
        policy=result["policy"],
    )


def file_index(root):
    for name, checksum in read(root / "index.json").items():
        check(Path(name).name == name and sha(root / name) == checksum, "Changed bundle")
        yield name, unpack(root / name)


def same_updates(bundle, reference):
    """Compare logical data and reported parameter digests, ignoring arrival order."""
    left, right = (json.loads(b["settings"]) for b in (bundle, reference))
    for key in ("task", "initial", "data", "seed", "batch", "lr", "rule"):
        check(left[key] == right[key], "Different experiment settings: " + key)
    a, b = verify(bundle), verify(reference)
    check(a["steps"] == b["steps"], "Different number of committed steps")
    for step, (xs, ys) in enumerate(zip(bundle["steps"], reference["steps"], strict=True), 1):
        x, y = json.loads(xs), json.loads(ys)
        for i, (u, v) in enumerate(zip(x["groups"], y["groups"], strict=True)):
            for key in ("prompt", "planned", "accepted", "actions", "rewards", "weights"):
                check(u[key] == v[key], f"Step {step}, group {i}: different {key}")
        check(x["state_sha256"] == y["state_sha256"], f"Step {step}: different state digest")
    check(a["policy"] == b["policy"], "Different final policy digest")
    return a


def _print_group(bundle, step, group):
    check(1 <= step <= len(bundle["steps"]), "Step number outside this trace")
    batch = json.loads(bundle["steps"][step - 1])["groups"]
    check(0 <= group < len(batch), "Prompt index outside this batch")
    row = batch[group]
    print(f"Step {step}, prompt {group}, policy version {row['version']}")
    print(" time (ms)   worker   slot   attempt   event        status")
    for e in row["events"]:
        _, _, slot, attempt, worker = e["id"]
        details = e.get("status", "")
        if e.get("pause_us"):
            details = f"pause {e['pause_us'] / 1000:.3f} ms"
        print(
            f"{e['us'] / 1000:10.3f} {worker:8d} {slot:6d} {attempt:9d}   {e['event']:<12} {details}"
        )
    print(f"Barrier {row['barrier_us'] / 1000:.3f} ms, drained {row['drained_us'] / 1000:.3f} ms")
    print(f"Planned {sorted(row['planned'])}, accepted {row['accepted']}, rewards {row['rewards']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument(
        "--group",
        type=int,
        nargs=2,
        metavar=("STEP", "PROMPT"),
        help="print a timeline for a one-based step and zero-based prompt",
    )
    parser.add_argument(
        "--compare", type=Path, help="require identical learning data and recorded states"
    )
    args = parser.parse_args()
    path = args.path
    if path.is_dir() and (args.group or args.compare):
        parser.error("Choose a single trace file to compare or display")
    try:
        records = file_index(path) if path.is_dir() else [(path.name, unpack(path))]
        for name, bundle in records:
            report = same_updates(bundle, unpack(args.compare)) if args.compare else verify(bundle)
            counts = report["counts"]
            print(
                f"{name}    {report['steps']} updates    {counts['groups']} groups    "
                f"{counts['accepted']} accepted    policy {report['policy'][:16]}"
            )
            if args.group:
                _print_group(bundle, *args.group)
            if args.compare:
                print(
                    f"Matched all {report['steps']} committed state digests and "
                    f"{counts['groups']} logical groups against {args.compare.name}"
                )
    except (OSError, ValueError, KeyError, IndexError, TypeError) as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
