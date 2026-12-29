"""Independent readout, question-free references and matched wording contrasts.

The reduction needs NumPy and SciPy. Starting from a portable input bank,
--cache independently computes the full answer distributions without PyTorch.
--align uses real unpadded model forwards on 16 original Parquet rows.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import softmax

from .numbers import filename
from .report import PRIMARY, interval
from .wire import check, dump, equivalent, read, sha

SPLITS = ("train", "test")


def distribution(logits):
    """Index every class by its first digit and optional digit or stop action."""
    first = softmax(logits[:, 0, :10], axis=-1)
    following = softmax(logits[:, 1:], axis=-1)
    p = np.empty((len(first), 100))
    p[:, 0] = first[:, 0]
    for value in range(1, 100):
        digit, second = (value, 10) if value < 10 else divmod(value, 10)
        p[:, value] = first[:, digit] * following[:, digit - 1, second]
    root = first.argmax(1)
    action = following[np.arange(len(root)), root - 1].argmax(1)
    greedy = np.where((root == 0) | (action == 10), root, 10 * root + action)
    return p, greedy


def logits(z, head, gamma):
    # Move the diagonal scale to the output matrix, unlike the learner.
    return (z.reshape(-1, 1024) @ (head * gamma).T).reshape(len(z), 10, 11)


def labels(folder):
    cfg = read(folder / "config.json")
    yield "initial", folder / "initial.npz"
    for rate in sorted(cfg["rates"]):
        for arm in cfg["methods"]:
            for seed in cfg["seeds"]:
                yield rate + "/" + arm, folder / "trials" / filename(rate, seed, arm)


def _load(folder, cache):
    check(sha(cache / "inputs.json") == sha(folder / "inputs.json"), "Wrong prefix cache")
    info = read(folder / "inputs.json")
    arrays = {}
    for key, digest in info["arrays"].items():
        src = cache / f"{key}.npy"
        check(sha(src) == digest, "Changed tensor")
        arrays[key] = np.load(src, allow_pickle=False, mmap_mode="r")
    return info, arrays


def measure(folder, cache):
    info, bank = _load(folder, cache)
    z = bank["test"].astype(np.float64)
    head, base = (bank[key].astype(np.float64) for key in ("head", "gamma"))
    gold = np.asarray(info["rows"]["test"]["targets"])
    marginal, errors, hashes = [], [], []
    for label, file in labels(folder):
        with np.load(file, allow_pickle=False) as record:
            gamma = base if label == "initial" else base + record["delta"]
            p, greedy = distribution(logits(z, head, gamma))
            delta = max(
                np.abs(record["correct"] - p[np.arange(len(p)), gold]).max(),
                np.abs(record["short"] - p[:, :10].sum(1)).max(),
            )
            check(
                delta < 1e-10 and np.array_equal(greedy, record["greedy"]),
                f"Independent readout disagrees at {file.name}",
            )
            errors.append(delta)
            hashes.append(sha(file))
            if label == "initial":
                initial = p
            marginal.append(p.mean(0))
    path = folder / "marginals.npz"
    np.savez_compressed(
        path, initial=initial, mean=np.stack(marginal), errors=errors, hashes=hashes
    )
    print("Verified readouts", len(errors), "max discrepancy", max(errors), flush=True)


def references(train, test):
    counts = np.bincount(train, minlength=100)
    test_p = np.bincount(test, minlength=100) / len(test)
    mode = int(counts.argmax())
    return dict(
        uniform=0.01,
        mode=mode,
        mode_success=float(test_p[mode]),
        training_frequency=float((counts / len(train)) @ test_p),
    )


def summarize(folder):
    info = read(folder / "inputs.json")
    train, gold = (np.asarray(info["rows"][k]["targets"]) for k in SPLITS)
    freq = np.bincount(gold, minlength=100) / len(gold)
    stats = defaultdict(list)
    with np.load(folder / "marginals.npz", allow_pickle=False) as m:
        base, prob, err, hashes = (m[k] for k in ("initial", "mean", "errors", "hashes"))
    cells = list(labels(folder))
    check(
        base.shape == (len(gold), 100)
        and prob.shape == (len(cells), 100)
        and err.shape == hashes.shape == (len(cells),)
        and (err >= 0).all()
        and err.max() < 1e-10
        and all(
            (p >= 0).all() and np.allclose(p.sum(1), 1, rtol=0, atol=1e-12) for p in [base, prob]
        )
        and np.allclose(prob[0], base.mean(0), rtol=0, atol=1e-12),
        "Invalid independent distribution record",
    )
    for (label, path), p, h in zip(cells, prob, hashes, strict=True):
        check(sha(path) == h, "Changed policy or evaluation")
        with np.load(path, allow_pickle=False) as saved:
            correct = saved["correct"]
            if label == "initial":
                check(
                    np.max(np.abs(correct - base[np.arange(len(gold)), gold])) < 1e-10,
                    "Initial scores differ",
                )
            check(abs(p[:10].sum() - saved["short"].mean()) < 1e-10, "One digit rate differs")
            score = float(correct.mean())
        shuffle = float(p @ freq)
        stats[label].append(
            [
                score,
                shuffle,
                score - shuffle,
                float(p[:10].sum()),
                float(p[99]),
                float(p[0] + p[99]),
            ]
        )
    names = ("matched", "permuted", "lift", "one_digit", "ninety_nine", "ends")
    return dict(
        references=references(train, gold),
        policies=len(cells),
        max_error=float(err.max()),
        comparisons={
            k: dict(zip(names, np.mean(v, axis=0).tolist(), strict=True)) for k, v in stats.items()
        },
    )


def positions(n):
    return np.rint(np.linspace(0, n - 1, 8)).astype(int).tolist()


def align(folder, cache, model_dir):
    """Repeat full unpadded histories without using collection or sorting code."""
    from decimal import Decimal

    import duckdb
    import torch

    from . import qwen
    from .model import configure
    from .number_cache import open_model

    configure(601, threads=1)
    info, arrays = _load(folder, cache)
    qwen.sources(model_dir, False)
    tok, model = open_model(model_dir)
    ids = info["vocab"]
    records = []
    with torch.inference_mode(), duckdb.connect(config={"threads": 1}) as con:
        for split in SPLITS:
            rows = info["rows"][split]
            for i in positions(len(rows["indices"])):
                row = rows["indices"][i]
                question, answer = con.execute(
                    "select question, answer from read_parquet(?, file_row_number=true) where file_row_number=?",
                    [str(model_dir / f"{split}.parquet"), row],
                ).fetchone()
                check(
                    Decimal(answer.split("####")[-1].strip().replace(",", ""))
                    == rows["targets"][i],
                    "Wrong answer key",
                )
                message = question + info["config"]["instruction"]
                tokens = tok.apply_chat_template(
                    [{"role": "user", "content": message}],
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                out = []
                for histories in ([tokens], [tokens + [j] for j in ids[1:10]]):
                    raw = model(
                        input_ids=torch.tensor(histories), use_cache=False, logits_to_keep=1
                    )
                    out.append(raw.logits[:, -1, ids].double().numpy())
                full = np.concatenate(out)[None]
                cached = logits(
                    arrays[split][i : i + 1].astype(float),
                    arrays["head"].astype(float),
                    arrays["gamma"],
                )
                a, b = distribution(full)[0], distribution(cached)[0]
                rel = float(np.linalg.norm(full - cached) / np.linalg.norm(full))
                diff = float(np.max(np.abs(a - b)))
                check(rel < 0.002 and diff < 0.002, "Row disagrees with original full history")
                records.append(
                    dict(
                        split=split,
                        position=i,
                        row=row,
                        relative_logits=rel,
                        absolute_probability=diff,
                    )
                )
                print(split, i, row, rel, diff, flush=True)
    dump(folder / "alignment.json", dict(bank=sha(folder / "inputs.json"), rows=records))


def verify_alignment(folder):
    info = read(folder / "inputs.json")
    record = read(folder / "alignment.json")
    check(record["bank"] == sha(folder / "inputs.json"), "Different alignment cache")
    expected = [
        (s, i, info["rows"][s]["indices"][i])
        for s in SPLITS
        for i in positions(len(info["rows"][s]["indices"]))
    ]
    for x, (s, i, row) in zip(record["rows"], expected, strict=True):
        check(
            (x["split"], x["position"], x["row"]) == (s, i, row)
            and 0 <= x["relative_logits"] < 0.002
            and 0 <= x["absolute_probability"] < 0.002,
            "Original question does not match cached position",
        )


def wording(root):
    original, words = (root / k for k in ("numbers", "words"))
    a, b = (read(f / "inputs.json") for f in (original, words))
    cfg = a["config"]
    alternate = cfg["instruction"].replace("0 to 99", "zero to ninety-nine")
    check(
        b["config"] == dict(cfg, instruction=alternate)
        and alternate != cfg["instruction"]
        and all(
            a[k] == b[k]
            for k in ("rows", "vocab", "sources", "threads", "batch", "transformers", "torch")
        )
        and all(a["arrays"][k] == b["arrays"][k] for k in ("head", "gamma")),
        "Wording trial changed more than the instruction",
    )
    gold = np.asarray(a["rows"]["test"]["targets"])
    with (
        np.load(original / "marginals.npz", allow_pickle=False) as v,
        np.load(words / "marginals.npz", allow_pickle=False) as w,
    ):
        diff = 100 * (w["initial"] - v["initial"])
    initial = {
        "ends": interval(diff[:, 0] + diff[:, 99]),
        "ninety_nine": interval(diff[:, 99]),
        "success": interval(diff[np.arange(len(diff)), gold]),
    }
    per_run = []
    for folder in original, words:
        records = read(folder / "summary.json")["records"]
        per_run.append({(r["rate"], r["arm"], r["seed"]): r["sampled"] for r in records})
    old, new = per_run
    effects = []
    for rate in sorted(cfg["rates"]):
        for left, right in PRIMARY:

            def changes(arm, rate=rate):
                return np.asarray([new[rate, arm, s] - old[rate, arm, s] for s in cfg["seeds"]])

            effects.append(
                dict(
                    rate=rate,
                    pair=left + "-" + right,
                    **interval(100 * (changes(left) - changes(right))),
                )
            )
    return dict(initial_change_pp=initial, interaction_pp=effects)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cache", type=Path, help="Compute from the readout kit")
    parser.add_argument("--align", type=Path, help="Check question order using the full model")
    parser.add_argument(
        "--wording", action="store_true", help="Compare both subdirectories of the evidence root"
    )
    args = parser.parse_args()
    if args.wording:
        check(args.cache is None and args.align is None, "Give the parent directory only")
        dump(args.folder / "words/paired.json", wording(args.folder))
    elif args.align:
        check(args.cache is not None, "Alignment requires a prefix cache")
        align(args.folder, args.cache, args.align)
    else:
        if args.cache:
            measure(args.folder, args.cache)
        data = summarize(args.folder)
        path = args.folder / "controls.json"
        if args.cache:
            dump(path, data)
        else:
            check(equivalent(data, read(path)), "Readout controls differ")
        print(data["references"], data["comparisons"]["initial"])


if __name__ == "__main__":
    main()
