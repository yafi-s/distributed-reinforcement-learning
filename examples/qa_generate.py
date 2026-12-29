"""Generate greedy answers with a merged adapter and the standard Transformers API."""

from __future__ import annotations

import argparse
from itertools import permutations
from pathlib import Path

import torch

from hedge.qa import data, inference, policy
from hedge.wire import check, read

QUESTION = "Which station had the fewest delays on Friday?"
LOOKUP = "Which station reported two delays on Friday?"
CONTEXT = (
    "Alder station reported five delays on Friday. Birch reported two. "
    "Cedar had seven on Friday and none on Saturday."
)


def station_inputs():
    """Fix the entities and facts, use parallel syntax, vary only order."""
    facts = (("Alder", "five"), ("Birch", "two"), ("Cedar", "seven"))
    for order in permutations(facts):
        text = " ".join(f"{name} station reported {n} delays on Friday." for name, n in order)
        yield " / ".join(name for name, _ in order), text


@torch.inference_mode()
def reorder(model, tk, limit):
    sources = [
        f"question: {q} context: {text}" for _, text in station_inputs() for q in (QUESTION, LOOKUP)
    ]
    inputs = tk(sources, padding=True, return_tensors="pt")
    ids = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=limit)
    responses = tk.batch_decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return list(zip(responses[::2], responses[1::2], strict=True))


@torch.inference_mode()
def answer(model, tk, question, context, limit):
    source = tk(f"question: {question} context: {context}", return_tensors="pt")
    check(source.input_ids.shape[1] <= data.LIMIT, "Use a shorter input (320 model tokens max)")
    ids = model.generate(**source, do_sample=False, num_beams=1, max_new_tokens=limit)
    return tk.decode(ids[0], skip_special_tokens=True, clean_up_tokenization_spaces=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("runs/qa-source"))
    cli.add_argument("--download", action="store_true", help="Fetch missing pinned FLAN-T5 files")
    cli.add_argument("--adapters", type=Path)
    run = cli.add_mutually_exclusive_group()
    run.add_argument("--stream", action="store_true", help="Load the live cancellation fits")
    run.add_argument("--rate", choices=("chosen", "lower"), help="New seeds at a fixed common rate")
    cli.add_argument("--seed", type=int)
    cli.add_argument("--arms", nargs="+")
    cli.add_argument("--budget", choices=["work", "steps"], default="steps")
    cli.add_argument("--order", action="store_true", help="Also check all six station orders")
    cli.add_argument("--question")
    cli.add_argument("--context", default=CONTEXT)
    args = cli.parse_args()
    policy.cpu()
    suffix = f"-rate-{args.rate}" if args.rate else "-stream" if args.stream else ""
    sub = f"rates/{args.rate}" if args.rate else "stream" if args.stream else ""
    cfg = read(Path(f"configs/qa{suffix}.json"))
    records = Path("evidence/qa") / sub
    weights = args.adapters or (Path("qa-adapters") / sub if sub else Path("examples/qa-adapters"))
    if args.seed is None:
        args.seed = cfg["seeds"][0]
    if args.arms is None:
        args.arms = ["base", *cfg["arms"][:3]]
    data.fetch(args.root, args.download, model_only=True)
    tk = data.tokenizer(args.root)
    example = args.question is None and args.context == CONTEXT
    if args.order and not example:
        cli.error(
            "--order tests the built-in station passage. Use it without --question or --context."
        )
    order_rows = []
    questions = [QUESTION, LOOKUP] if example else [args.question or QUESTION]
    print(args.context)
    for i, q in enumerate(questions, start=1):
        print(f"Q{i}   {q}")
    if example:
        print("Both questions have the same answer, Birch. This example is outside the study.")
    print()
    print(
        f"{'policy':>10}  " + "   ".join(f"Q{i:<20}" for i in range(1, len(questions) + 1)).rstrip()
    )
    for name in args.arms:
        model = (
            policy.load(args.root / "flan")
            if name == "base"
            else inference.restore(args.root, records, weights, cfg, args.seed, name, args.budget)
        )
        replies = [answer(model, tk, q, args.context, cfg["limit"]) for q in questions]
        label = "Preselect" if name == "uniform" else name.capitalize()
        print(f"{label:>10}  " + "   ".join(f"{r or '[empty]':<21}" for r in replies).rstrip())
        if args.order:
            order_rows.append((label, reorder(model, tk, cfg["limit"])))
        del model
    if args.order:
        print("\nSame Friday facts in parallel sentences. Q1 and Q2 still expect Birch.")
        print(next(station_inputs())[1])
        print(f"\n{'policy':>10}  {'sentence order':25}  {'Q1':21}   Q2")
        for label, rows in order_rows:
            for (order, _), (q1, q2) in zip(station_inputs(), rows, strict=True):
                print(f"{label:>10}  {order:25}  {q1 or '[empty]':21}   {q2 or '[empty]'}")
