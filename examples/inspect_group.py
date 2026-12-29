"""Run a single four-of-eight comparison on a trained checkpoint.

All eight samples are decoded. Use --seed to change their random streams.
Times are idealized token steps. No policy or optimizer is mutated.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from hedge.diagnostic import plans
from hedge.estimator import Rule, Selection, choose, coefficients, decide

BOARD = "S..#/.#../...#/.G.."
DEFAULT_NUMBERS = [2, 4, 5, 7, 9]
SCHEDULES = ("uniform", "race", "audit", "census")


def prompt_for(task, numbers=None, target=None, board=None):
    if task == "arithmetic":
        if board is not None:
            raise ValueError("Use --board with a grid checkpoint")
        numbers = DEFAULT_NUMBERS if numbers is None else numbers
        target = 20 if target is None else target
        if not (
            len(numbers) == len(set(numbers)) == 5
            and min(numbers) >= 1
            and max(numbers) <= 19
            and 1 <= target <= 50
        ):
            raise ValueError("Supply five distinct numbers from 1–19 and a target from 1–50")
        return [*sorted(numbers), target]
    if numbers is not None or target is not None:
        raise ValueError("Use --numbers and --target with an arithmetic checkpoint")
    rows = (BOARD if board is None else board).split("/")
    if not (len(rows) == 4 and all(len(r) == 4 for r in rows)):
        raise ValueError("Use four rows of four characters separated by /")
    text = "".join(rows)
    if not (set(text) <= set(".#SG") and text.count("S") == text.count("G") == 1):
        raise ValueError("Use . for floor, # for wall, one S and one G")
    return [".#SG".index(c) for c in text]


def describe(task, prompt, actions):
    if task == "grid":
        return "".join("NESW"[a] for a in actions)
    x = prompt[actions[0] - 1]
    expr = str(x)
    for i, a in enumerate(actions[1:-1]):
        opcode, slot = divmod(a - 1, 5)
        arg = prompt[slot]
        sign = "+-×"[opcode - 1]
        x = (x + arg, x - arg, x * arg)[opcode - 1]
        expr = f"({expr}){sign}{arg}" if i else f"{expr}{sign}{arg}"
    return f"{expr} = {x}"


def expectation(y, head, p, beta):
    """Average both audit branches over every plan, holding the first four fixed."""
    subsets = plans(8, 4)
    draws = len(subsets)
    early = np.repeat(head, draws, axis=0)
    labels = np.repeat(y, draws, axis=0)
    rule = Rule("audit", p=p, beta=beta)
    mean = np.zeros(8)
    for coin, mass in [(False, 1 - p), (True, p)]:
        plan = Selection(early, subsets, np.full(draws, coin))
        mean += mass * coefficients(labels, plan, rule).mean(0)
    return mean


def compare(model, prompt, seed, p, beta):
    from hedge.decode import sample

    batch = np.tile(np.asarray(prompt, dtype=np.int64), (8, 1))
    tape = np.random.default_rng([seed, 1]).random((8, model.task.horizon))
    pool = sample(model, batch, tape)
    lengths = pool.lengths.reshape(1, 8)
    order = choose(lengths, Rule("audit", p=p, beta=beta), np.random.default_rng([seed, 2]))
    return report(model.task.name, prompt, pool, order, seed, p, beta)


def report(name, prompt, pool, order, seed, p, beta):
    y = pool.rewards.reshape(1, 8)
    lengths = pool.lengths.reshape(1, 8)
    policies = {}
    for method in SCHEDULES:
        out = decide(y, lengths, order, Rule(method, p=p, beta=beta))
        policies[method] = dict(
            observed=np.flatnonzero(out.observed[0]).tolist(),
            barrier=int(out.barrier[0]),
            tokens=int(out.work[0]),
            weights=out.weights[0].tolist(),
        )
    mean = expectation(y, order.early, p, beta)
    error = np.max(np.abs(mean - policies["census"]["weights"]))
    np.testing.assert_allclose(mean, policies["census"]["weights"], rtol=1e-10, atol=1e-12)
    examples = []
    for slot, row in enumerate(pool.actions):
        a = row[: pool.lengths[slot]].tolist()
        examples.append(
            dict(
                slot=slot,
                actions=a,
                answer=describe(name, prompt, a),
                reward=int(y[0, slot]),
                length=len(a),
            )
        )
    return dict(
        task=name,
        prompt=prompt,
        seed=seed,
        p=p,
        beta=beta,
        audit=bool(order.audit[0]),
        samples=examples,
        policies=policies,
        conditional_mean=mean.tolist(),
        max_error=float(error),
    )


def print_table(record):
    prompt = record["prompt"]
    if record["task"] == "grid":
        print("Board  S starts, G ends, # blocks")
        print("\n".join("".join(".#SG"[v] for v in prompt[i : i + 4]) for i in range(0, 16, 4)))
    else:
        print(f"Use {prompt[:-1]} to make {prompt[-1]}  ·  left-to-right evaluation")
    print(
        f"Seed {record['seed']}   p = {record['p']}   b = {record['beta']}   "
        f"Continue planned late answers? {'yes' if record['audit'] else 'no'}"
    )
    print("\nEach column shows a signed score weight. A dash marks a discarded answer.")
    print("ID  Answer                         Win  Tokens  Preselect     Race    Audit   Census")
    rules = record["policies"]
    for i, row in enumerate(record["samples"]):
        weights = [
            f"{rules[m]['weights'][i]:+.4f}" if i in rules[m]["observed"] else "—"
            for m in SCHEDULES
        ]
        print(
            f"{i:2}  {row['answer']:30}  {row['reward']:2}  {row['length']:6}  "
            f"{weights[0]:>9}" + "".join(f"{x:>9}" for x in weights[1:])
        )
    for label, m in [
        ("Total generated tokens", "tokens"),
        ("Time to last required answer", "barrier"),
    ]:
        print(f"{label:<48}" + "".join(f"{rules[k][m]:9}" for k in SCHEDULES))
    print("\nAll eight candidates were generated. The costs assume a simultaneous launch.")
    print(
        f"Across all 70 plans and both coin outcomes, the largest difference between "
        f"mean Audit and Census weights is {record['max_error']:.3g}."
    )


def main():
    from hedge.model import configure
    from hedge.records import load_policy

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--p", type=float, default=0.5)
    cli.add_argument("--beta", type=float, default=0.5)
    cli.add_argument("--numbers", nargs=5, type=int)
    cli.add_argument("--target", type=int)
    cli.add_argument("--board", help=f"Use quotes, for example '{BOARD}'")
    cli.add_argument("--json", action="store_true")
    args = cli.parse_args()
    configure(0)
    model = load_policy(args.model).eval()
    try:
        prompt = prompt_for(model.task.name, args.numbers, args.target, args.board)
        result = compare(model, prompt, args.seed, args.p, args.beta)
    except ValueError as exc:
        cli.error(str(exc))
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        print_table(result)


if __name__ == "__main__":
    main()
