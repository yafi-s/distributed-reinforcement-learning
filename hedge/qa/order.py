"""Balanced changes to sentence order, run through the stock Transformers decoder."""

from __future__ import annotations

import argparse
import itertools
from dataclasses import astuple, dataclass
from pathlib import Path

import numpy as np

from ..wire import check, dump, equivalent, pack, read, unpack
from . import archive, data, stats

TASKS = ("comparison", "lookup")
METRICS = ("first", "all_correct")


@dataclass(frozen=True)
class Trial:
    domain: str
    task: str
    question: str
    passage: str
    names: tuple[str, ...]
    first: int
    last: int
    target: int


def trials(recipe):
    """Keep each group of six permutations contiguous."""
    orders = list(itertools.permutations(range(3)))
    for domain in recipe["domains"]:
        nouns, names = domain["kind"], tuple(domain["names"])
        counts = domain["counts"]
        verb, obj, when = (domain[k] for k in ("action", "objects", "when"))
        check(len(set(names)) == len(set(counts)) == 3, "Expected three entities and three counts")
        for assignment in orders:
            facts = [
                f"{n} {nouns.title()} {verb} {counts[assignment[i]]} {obj} {when}."
                for i, n in enumerate(names)
            ]
            for target, extreme in ((0, "the fewest"), (2, "the most")):
                for task, number in zip(TASKS, (extreme, counts[target]), strict=True):
                    q = f"Which {nouns} {verb} {number} {obj} {when}?"
                    for order in orders:
                        context = " ".join(facts[i] for i in order)
                        yield Trial(
                            nouns,
                            task,
                            q,
                            context,
                            names,
                            order[0],
                            order[-1],
                            assignment.index(target),
                        )


def name_id(row, text):
    value = data.normalize(text)
    for i, name in enumerate(row.names):
        if value in (data.normalize(name), data.normalize(name + " " + row.domain)):
            return i
    return -1


def metrics(rows, replies):
    y = np.array([name_id(row, ans) for row, ans in zip(rows, replies, strict=True)])
    ids = np.array([row.target for row in rows])
    first = np.array([row.first for row in rows])
    last = np.array([row.last for row in rows])
    correct = y == ids
    result = {}
    selections = [(task, np.array([r.task == task for r in rows])) for task in TASKS]
    for task, mask in selections:
        chosen = correct[mask]
        check(mask.sum() % 6 == 0 and mask.sum() > 0, "Missing order block")
        # Exploratory cross-check added after inspecting the order scores.
        # Hold the name order fixed instead, and vary the assignment of counts.
        groups = {}
        for i in np.flatnonzero(mask):
            r = rows[i]
            groups.setdefault((r.domain, r.question, r.first, r.last), []).append(i)
        check(
            all(
                len(g) == 6 and np.bincount(ids[g], minlength=3).tolist() == [2, 2, 2]
                for g in groups.values()
            ),
            "Missing or unbalanced count assignments",
        )
        result[task] = dict(
            all_assignments=float(100 * np.mean([correct[g].all() for g in groups.values()])),
            correct=float(100 * chosen.mean()),
            first=float(100 * (y[mask] == first[mask]).mean()),
            unknown=float(100 * (y[mask] < 0).mean()),
            all_correct=float(100 * chosen.reshape(-1, 6).all(1).mean()),
            target_first=float(100 * correct[mask & (first == ids)].mean()),
            target_last=float(100 * correct[mask & (last == ids)].mean()),
        )
    return result


def settings(cfg, recipe):
    check(
        recipe["seed_excluded"] == 701 and recipe["arms"] == ["uniform", "race", "audit"],
        "Roster change",
    )
    check(cfg["seeds"].count(recipe["seed_excluded"]) == 1, "Invalid discovery seed")
    seeds = [s for s in cfg["seeds"] if s != recipe["seed_excluded"]]
    return seeds, {
        "base": None,
        **{archive.key(s, a, "steps"): (s, a) for s in seeds for a in recipe["arms"]},
    }


def contrast(scores, cfg, recipe):
    seeds, keys = settings(cfg, recipe)
    check(set(scores) == set(keys), "Missing or extra responses")
    result = {}
    for task in TASKS:
        base = scores["base"][task]
        comparisons = {}
        means = {"base": base}
        for metric in base:
            values = {
                arm: np.array([scores[archive.key(s, arm, "steps")][task][metric] for s in seeds])
                for arm in recipe["arms"]
            }
            for arm, v in values.items():
                means.setdefault(arm, {})[metric] = float(v.mean())
            if metric in METRICS:
                d = dict(race_uniform=stats.interval(values["race"] - values["uniform"]))
                for arm, v in values.items():
                    d[arm + "_base"] = stats.interval(v - base[metric])
                comparisons[metric] = d
        result[task] = dict(means=means, comparisons=comparisons)
    return result


def generate(root, folder, weights, cfg, spec, rows, batch):
    """Load one merged model and decode all rows with ordinary greedy generation."""
    import torch

    from . import inference, policy

    tk = data.tokenizer(root)
    model = (
        policy.load(root / "flan")
        if spec is None
        else inference.restore(root, folder, weights, cfg, *spec, "steps")
    )
    answers = []
    with torch.inference_mode():
        for i in range(0, len(rows), batch):
            prompts = [f"question: {r.question} context: {r.passage}" for r in rows[i : i + batch]]
            source = tk(prompts, padding=True, return_tensors="pt")
            check(source.input_ids.shape[1] <= data.LIMIT, "Input too long")
            ids = model.generate(
                **source, do_sample=False, num_beams=1, max_new_tokens=cfg["limit"]
            )
            answers.extend(
                tk.batch_decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            )
    return answers


def verify(folder, configs=Path("configs"), *, root=None, weights=None, output=None, write=False):
    cfg = read(configs / "qa.json")
    recipe = read(configs / "qa-order.json")
    rows = list(trials(recipe))
    check(len(rows) == len({(r.question, r.passage) for r in rows}) == 576, "Order panel changed")
    directory = output or folder / "order"
    if root is not None:
        from . import policy

        policy.cpu()
        data.fetch(root, model_only=True)
        directory.mkdir(parents=True, exist_ok=True)
    design = archive.ident([archive.ident(cfg), recipe, [astuple(r) for r in rows]])
    seeds, roster = settings(cfg, recipe)
    scores = {}
    for i, (name, spec) in enumerate(roster.items()):
        identity = read(configs / "qa-sources.json")["flan/model.safetensors"]["sha256"]
        if spec:
            identity = archive.get_fit(folder, cfg, *spec)["checkpoints"]["steps"]["model"]
        target = directory / (name + ".json.gz")
        info = dict(design=design, name=name, model=identity)
        if root is not None and not target.exists():
            answers = generate(
                root, folder, weights or folder / "adapters", cfg, spec, rows, recipe["batch"]
            )
            pack(target, dict(info, answers=answers))
            print("order", i + 1, "of", len(roster), name, flush=True)
        record = unpack(target)
        replies = record.pop("answers")
        check(
            record == info
            and len(replies) == len(rows)
            and all(isinstance(x, str) for x in replies),
            "Wrong model, inputs or answer count",
        )
        scores[name] = metrics(rows, replies)
    result = dict(
        settings=len(roster),
        seeds=len(seeds),
        per_model=len(rows),
        answers=len(roster) * len(rows),
        tasks=contrast(scores, cfg, recipe),
        scores=scores,
    )
    path = directory / "summary.json"
    if write:
        dump(path, result)
    else:
        check(equivalent(result, read(path)), "Sentence order comparison changed")
    print(result["answers"], "sentence-order responses checked")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=Path("evidence/qa"))
    parser.add_argument("--generate", metavar="SOURCE", type=Path)
    parser.add_argument("--adapters", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    verify(
        args.folder, root=args.generate, weights=args.adapters, output=args.output, write=args.write
    )
