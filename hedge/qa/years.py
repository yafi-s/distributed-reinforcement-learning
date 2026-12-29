"""A pre-specified exploratory reading test on matched substitutions of calendar years."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..wire import check, digest, read, sha
from . import archive, data, design, panel, stats

YEAR = re.compile(r"[0-9]{4}")
TIME_QUESTION = re.compile(r"\b(year|when|date|time)\b", re.IGNORECASE)
ARMS = ("uniform", "race", "audit")


@dataclass
class Edit:
    row: int
    old: int
    new: int
    full: list[int]
    blank: list[int]
    width: int


def candidates(uid, old, question, context):
    lower = max(old // 100 * 100, old - 40)
    upper = min(old // 100 * 100 + 99, old + 40, 2019)
    options = [
        v
        for v in range(lower, upper + 1)
        if abs(v - old) >= 5 and str(v) not in context and str(v) not in question
    ]
    return sorted(options, key=lambda v: digest(f"year|{uid}|{v}"))


def edit_one(tk, item, row, context, question, labels, offsets):
    answer = labels[0].strip()
    if (
        not YEAR.fullmatch(answer)
        or not 1000 <= int(answer) <= 2019
        or not TIME_QUESTION.search(question)
        or any(ans.strip() != answer for ans in labels)
        or answer in question
        or context.count(answer) != 1
        or not re.search(r"\b" + answer + r"\b", context)
    ):
        return None
    start = context.index(answer)
    if len(offsets) != len(labels) or any(k != start for k in offsets):
        return None
    prefix = f"question: {question} context: "
    check(item.ids == tk.encode(prefix + context), "Source encoding shifted")
    before = tk.encode(answer, add_special_tokens=False)
    for value in candidates(item.uid, int(answer), question, context):
        after = tk.encode(str(value), add_special_tokens=False)
        if len(after) != len(before) or after == before:
            continue
        altered = context[:start] + str(value) + context[start + 4 :]
        ids = tk.encode(prefix + altered)
        if len(ids) == len(item.ids) and ids != item.ids:
            return Edit(
                row, int(answer), value, ids, tk.encode(f"question: {question}"), len(before)
            )
    return None


def enroll(root, items, tk):
    import duckdb

    lookup = {x.uid: i for i, x in enumerate(items)}
    result = []
    with duckdb.connect(config={"threads": 1}) as con:
        rows = con.execute(
            "select id,context,question,answers.text,answers.answer_start from read_parquet(?) order by id",
            [str(root / "squad-validation.parquet")],
        ).fetchall()
    for uid, ctx, q, labels, offsets in rows:
        row = lookup.get(digest(uid))
        if row is not None:
            edit = edit_one(tk, items[row], row, ctx, q, labels, offsets)
            if edit is not None:
                result.append(edit)
    return sorted(result, key=lambda e: e.row)


def enrollment(items, edits):
    return dict(
        rows=np.array([e.row for e in edits], np.int32),
        old=np.array([e.old for e in edits], np.int16),
        new=np.array([e.new for e in edits], np.int16),
        tokens=np.array([len(e.full) for e in edits], np.int16),
        width=np.array([e.width for e in edits], np.int16),
        input_digest=np.array(
            [archive.ident([items[e.row].ids, e.full, e.blank]) for e in edits], dtype="S64"
        ),
    )


def prepare(root, folder, cfg):
    data.fetch(root)
    tk = data.tokenizer(root)
    items, indices = panel.panels(root, cfg)
    edits = enroll(root, items, tk)
    info = enrollment(items, edits)
    parent = folder / "years"
    parent.mkdir(parents=True, exist_ok=True)
    path = parent / "enrollment.npz"
    if path.exists():
        frozen = archive.arrays(path)
        check(
            info.keys() == frozen.keys()
            and all(np.array_equal(frozen[k], v) for k, v in info.items()),
            "Changed year substitutions",
        )
    else:
        archive.array_file(path, info)
    print(
        "edits",
        len(edits),
        "titles",
        len(set(indices["title"][info["rows"]])),
        "input digest",
        sha(path),
        flush=True,
    )
    return items, edits, tk


def predict(tk, tokens):
    """Publish normalized years and a zero sentinel for every other output."""
    result = np.zeros(tokens.shape[:2], np.int16)
    forbidden = set(tk.all_special_ids)
    vocab = len(tk)
    for i, row in enumerate(tokens):
        for j, seq in enumerate(row):
            ids = seq[seq >= 0].tolist()
            if (
                not ids
                or ids.pop() != tk.eos_token_id
                or any(x >= vocab or x in forbidden for x in ids)
            ):
                continue
            text = data.normalize(tk.decode(ids, clean_up_tokenization_spaces=False))
            if YEAR.fullmatch(text):
                result[i, j] = int(text)
    return result


def keys(cfg):
    return ["base", *(archive.key(s, a, "steps") for s in cfg["seeds"] for a in ARMS)]


def generate(root, run, folder, cfg):
    import torch

    from . import evaluate, learn, policy

    policy.cpu()
    items, edits, tk = prepare(root, folder, cfg)
    settings = keys(cfg)
    registry = evaluate.roster(run, cfg, cfg["seeds"], ARMS)
    subset = {k: registry[k] for k in settings[1:]}
    index = dict(order=settings, models=subset, questions=data.partition_digest(items))
    worker = evaluate.Evaluator(root, run, dict(cfg, frozen_temperatures=[]), index)
    directory = folder / "years"
    b = cfg["eval_batch"]
    meta = dict(
        config=archive.ident(cfg),
        models=archive.ident(subset),
        questions=index["questions"],
        enrollment=sha(directory / "enrollment.npz"),
        order=settings,
    )
    n = (len(edits) + b - 1) // b
    for j in range(n):
        path = directory / f"{j:03d}.npz"
        receipt = path.with_suffix(".json")
        if receipt.exists():
            check(
                read(receipt) == dict(batch=j, design=archive.ident(meta), sha256=sha(path)),
                "Changed intervention shard",
            )
            continue
        block = edits[j * b : (j + 1) * b]
        batch = [items[e.row] for e in block]
        tape = panel.eval_tape(batch, cfg)
        answers = np.zeros((len(settings), 3, len(batch), cfg["eval_samples"] + 1), np.int16)
        identities = np.empty((len(settings), 3), dtype="S64")
        variants = ([q.ids for q in batch], [e.full for e in block], [e.blank for e in block])
        with torch.inference_mode():
            for v, inputs in enumerate(variants):
                memory = policy.Memory.project(worker.model, policy.encode(worker.model, inputs))
                for i, name in enumerate(settings):
                    evaluate.install(worker.params, worker.states[name])
                    draw = policy.generate(
                        worker.decoder, memory, tape, cfg["temperature"], greedy_first=True
                    )
                    answers[i, v] = predict(tk, draw.tokens)
                    identities[i, v] = learn.actions_id(draw.tokens)
                print("year batch", j + 1, "of", n, "condition", v + 1, flush=True)
        checksum = archive.array_file(path, dict(answers=answers, actions=identities))
        archive.commit(receipt, dict(batch=j, design=archive.ident(meta), sha256=checksum))
    archive.commit(directory / "index.json", meta)


def rates(pred, old, new):
    factual, edited, blank = pred
    before = factual == old[:, None]
    after = edited == new[:, None]
    return {
        k: float(x.mean() * 100.0)
        for k, x in dict(
            original=before,
            updated=after,
            stale=edited == old[:, None],
            unprompted=blank == old[:, None],
            paired=before & after,
            new_on_original=factual == new[:, None],
        ).items()
    }


def summarize(folder, cfg, index, cohort, arrays):
    directory = folder / "years"
    roster = keys(cfg)
    enrollment_path = directory / "enrollment.npz"
    expected = dict(
        config=archive.ident(cfg),
        models=archive.ident({k: index["models"][k] for k in roster[1:]}),
        questions=index["questions"],
        enrollment=sha(enrollment_path),
        order=roster,
    )
    check(expected == read(directory / "index.json"), "Wrong year conditions")
    data_rows = archive.arrays(enrollment_path)
    ids, old, new = (data_rows[k] for k in ("rows", "old", "new"))
    check(
        len(ids) > 0 and len(set(ids)) == len(ids) and set(ids) <= set(cohort["main"]),
        "Year membership changed",
    )
    check(
        (
            (old >= 1000)
            & (old <= 2019)
            & (new >= 1000)
            & (new <= 2019)
            & (old // 100 == new // 100)
            & (np.abs(old - new) >= 5)
            & (np.abs(old - new) <= 40)
        ).all(),
        "Out-of-range edited year",
    )
    check(
        np.array_equal(cohort["tokens"][ids], data_rows["tokens"])
        and (data_rows["width"] > 0).all(),
        "Year length drift",
    )
    chunks = []
    b = cfg["eval_batch"]
    for i in range((len(ids) + b - 1) // b):
        path = directory / f"{i:03d}.npz"
        check(
            read(path.with_suffix(".json"))
            == dict(batch=i, design=archive.ident(expected), sha256=sha(path)),
            "Year shard changed",
        )
        batch = archive.arrays(path)
        pred = batch["answers"]
        check(
            pred.shape == (len(roster), 3, min(len(ids) - i * b, b), 1 + cfg["eval_samples"])
            and pred.dtype == np.int16
            and ((pred >= 0) & (pred <= 9999)).all(),
            "Malformed year predictions",
        )
        check(
            batch["actions"].shape == (len(roster), 3)
            and (np.char.str_len(batch["actions"]) == 64).all(),
            "Missing edit digests",
        )
        chunks.append(pred)
    answers = np.concatenate(chunks, axis=2)
    original = arrays["flags"][[index["order"].index(k) for k in roster]][:, ids, :]
    changed = (answers[:, 0] == old[None, :, None]) != ((original & design.HIT) > 0)
    results = dict(
        questions=len(ids),
        articles=len(np.unique(cohort["title"][ids])),
        variant_predictions=answers.size,
        original_rechecks=changed.size,
        disagreements=int(changed.sum()),
    )
    for mode, cols in (("sampled", slice(1, None)), ("greedy", slice(0, 1))):
        rows = {key: rates(a[:, :, cols], old, new) for key, a in zip(roster, answers, strict=True)}
        means = dict(base=rows["base"])
        paired = {}
        for arm in ARMS:
            per_seed = [rows[archive.key(s, arm, "steps")] for s in cfg["seeds"]]
            means[arm] = {k: float(np.mean([r[k] for r in per_seed])) for k in rows["base"]}
            paired[arm] = np.array([r["paired"] for r in per_seed])
        results[mode] = dict(
            rates=means, paired_delta=stats.interval(paired["race"] - paired["uniform"])
        )
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--score", type=Path, metavar="FIT_DIR")
    args = cli.parse_args()
    config = read(Path("configs/qa.json"))
    if args.score:
        generate(args.root, args.score, args.folder, config)
    else:
        prepare(args.root, args.folder, config)
