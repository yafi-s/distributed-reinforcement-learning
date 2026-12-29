"""Compare restricted Qwen predictions from a cached row or a new question.

No network requests. For a new question supply the pinned model directory.
See docs/number-kit.md for access to all recorded test activations.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from hedge.model import configure
from hedge.number_train import project
from hedge.numbers import filename
from hedge.wire import check, read, sha


def _cached(base, inputs, row):
    check(0 <= row < len(inputs["rows"]["test"]["indices"]), "Row outside the evaluation split")
    tensors = []
    for name in ("test", "gamma", "head"):
        path = base / f"{name}.npy"
        check(sha(path) == inputs["arrays"][name], f"Different {name} tensor")
        a = np.load(path, allow_pickle=False)
        if name == "test":
            a = a[row : row + 1]
        tensors.append(torch.tensor(a, dtype=torch.double))
    return tensors


def _fresh(base, inputs, question):
    from hedge.number_cache import compile_prefixes, open_model, readout, tokenize, vocabulary
    from hedge.qwen import sources

    sources(base, False)
    tok, model = open_model(base)
    vocab = vocabulary(tok)
    check(vocab == inputs["vocab"], "Model vocabulary changed")
    prompts = tokenize(tok, [question], inputs["config"]["instruction"])
    z = compile_prefixes(model, prompts, vocab, tok.pad_token_id)
    gamma, head = readout(model, vocab)
    return torch.tensor(z, dtype=torch.double), gamma.double(), head.double()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=Path("evidence/numbers"))
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--cache", type=Path)
    src.add_argument("--model", type=Path)
    parser.add_argument("--row", type=int, default=0)
    parser.add_argument("--question")
    parser.add_argument("--seed", type=int, default=601)
    parser.add_argument("--rate", choices=["low", "high"], default="high")
    args = parser.parse_args()
    configure(601)
    inputs = read(args.records / "inputs.json")
    cfg = inputs["config"]
    check(args.seed in cfg["seeds"], "Unknown training tape")
    if args.cache:
        if args.question:
            parser.error("--question requires --model")
        z, gamma, head = _cached(args.cache, inputs, args.row)
        meta = inputs["rows"]["test"]
        label = meta["targets"][args.row]
        print("Test file row", meta["indices"][args.row], "| Target", label)
    else:
        if not args.question:
            parser.error("--model requires --question")
        z, gamma, head = _fresh(args.model, inputs, args.question)
        label = None
    print("Qwen3-0.6B | Integers 0–99 only | Tape", args.seed, "| Rate", cfg["rates"][args.rate])
    print("Policy          One digit    Top five numbers by probability")
    for arm in ["initial", *cfg["methods"]]:
        path = (
            args.records / "initial.npz"
            if arm == "initial"
            else args.records / "trials" / filename(args.rate, args.seed, arm)
        )
        with np.load(path, allow_pickle=False) as record:
            check(str(record["bank"]) == sha(args.records / "inputs.json"), "Changed input bank")
            g = gamma if arm == "initial" else gamma + torch.from_numpy(record["delta"])
            probs = project(z, g, head)[2].exp()[0].numpy()
            if label is not None:
                check(
                    np.isclose(probs[label], record["correct"][args.row], rtol=1e-10, atol=1e-12),
                    "Different probability from this checkpoint",
                )
        top = "  ".join(f"{i} ({probs[i]:.1%})" for i in np.argsort(-probs)[:5])
        print(f"{arm:16s} {probs[:10].sum():8.2%}    {top}")


if __name__ == "__main__":
    main()
