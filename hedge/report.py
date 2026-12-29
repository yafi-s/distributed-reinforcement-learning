"""Archive the original numerical logs, verify the study and recompute its tables.

The reader needs NumPy and SciPy, but no model weights, compiler or PyTorch.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t

from .wire import check, digest, dump, equivalent, pack, read, sha, unpack

PRIMARY = (("race", "uniform"), ("audit", "race"), ("audit", "uniform"))


def _files(folder: Path) -> dict:
    manifest = read(folder / "finished.json")
    check(bool(manifest), str(folder))
    out = {}
    for name, expected in manifest.items():
        check(Path(name).name == name, "Nonlocal file in manifest")
        path = folder / name
        check(sha(path) == expected, f"Changed artifact: {path}")
        if name.endswith((".json", ".jsonl")):
            out[name] = path.read_text()
    out["finished.json"] = (folder / "finished.json").read_text()
    return out


def archive(root: Path, output: Path):
    """Store the original JSON and JSONL verbatim with all checkpoint digests."""
    cfg = read(root / "study.json")
    for filename in ("data.json", "study.json"):
        output.mkdir(parents=True, exist_ok=True)
        dump(output / filename, read(root / filename))
    for name, expect in read(root / "data.json").items():
        check(
            Path(name).name == name and sha(root / "data" / name) == expect, f"Bad data file {name}"
        )
    manifest = {}
    for task in cfg["tasks"]:
        for seed in cfg["seeds"]:
            base = root / task / str(seed)
            runs = {
                arm: {"fit": _files(base / arm), "eval": _files(base / "scores" / arm)}
                for arm in ["warm", *cfg["arms"]]
            }
            name = f"{task}-{seed}.json.gz"
            manifest[name] = pack(output / name, runs)
    dump(output / "index.json", manifest)


def _verify_files(files):
    hashes = json.loads(files["finished.json"])
    expected = {name for name in hashes if not name.endswith(".npz")}
    check(expected | {"finished.json"} == files.keys(), "Archive member mismatch")
    for name, expect in hashes.items():
        check(Path(name).name == name and len(expect) == 64, "Malformed manifest")
        if not name.endswith(".npz"):
            check(digest(files[name]) == expect, f"Log mismatch {name}")
    return hashes


def _metric(m, total):
    check(all(0 <= c <= n for c, n in m["by_level"].values()), "Invalid stratum")
    count = sum(c for c, _ in m["by_level"].values())
    check(sum(z for _, z in m["by_level"].values()) == m["total"] == total, "Wrong denominator")
    check(
        count == m["correct"] and 0 <= count <= total and m["success"] == count / total,
        "Wrong success",
    )
    check(math.isfinite(m["length"]) and m["length"] > 0, "Wrong response length")


def _verify_steps(cfg, arm, files):
    steps = cfg["steps"]
    rows = [json.loads(v) for v in files["train.jsonl"].splitlines()]
    check([r["step"] for r in rows] == list(range(1, steps + 1)), "Missing update")
    batch = cfg["batch"]
    k, n = cfg["rule"]["k"], cfg["rule"]["n"]
    last = dict(work=0, tokens=0, barrier=0, train_s=0)
    for x in rows:
        work = x["work"] - last["work"]
        span = x["barrier"] - last["barrier"]
        tokens = x["tokens"] - last["tokens"]
        check(batch <= span <= work <= tokens, "Impossible resource use")
        check(
            0 <= x["used"] <= x["accepted"] <= batch * n and x["accepted"] >= batch * k,
            "Bad group size",
        )
        check(0 <= x["audits"] <= batch, "Invalid audit count")
        if arm in {"audit", "paired", "mixture"}:
            check(x["accepted"] <= batch * k + x["audits"] * min(k, n - k), "Extra continuation")
        else:
            check(x["audits"] == 0, "Unexpected audit")
        for prefix in ("first", "planned"):
            wins, mixed = x[prefix + "_wins"], x[prefix + "_mixed"]
            check(0 <= wins <= x["wins"] <= batch * n, "Invalid group wins")
            check(0 <= mixed <= min(batch, wins, batch * k - wins), "Invalid mixed count")
        check(math.isfinite(x["norm"]) and x["norm"] >= 0, "Nonfinite gradient")
        check(x["train_s"] > last["train_s"], "Nonmonotonic time")
        check(abs(tokens - batch * n * x["mean_len"]) < 1e-7, "Token count does not add up")
        if arm == "census":
            check(work == tokens and x["accepted"] == batch * n, "Wrong full-group cost")
        if arm in {"uniform", "race", "permuted"}:
            check(x["accepted"] == batch * k, "Wrong number of completions")
        last = x
    curves = [json.loads(v) for v in files["eval.jsonl"].splitlines()]
    check(
        [r["step"] for r in curves]
        == sorted({0, *range(cfg["every"], steps + 1, cfg["every"]), steps}),
        "Missing evaluation checkpoint",
    )
    for point in curves:
        source = rows[point["step"] - 1] if point["step"] else dict(work=0, tokens=0, barrier=0)
        check(
            all(point[k] == source[k] for k in ("work", "tokens", "barrier")), "Curve cost mismatch"
        )
        _metric(point["sampled"], cfg["validation"] * 2)
        _metric(point["greedy"], cfg["validation"])
    return rows, curves


def verify_seed(cfg, task, seed, runs):
    check(set(runs) == {"warm", *cfg["arms"]}, "Missing arm")
    params = cfg["tasks"][task]
    initial = json.loads(runs["warm"]["fit"]["finished.json"])[f"step-{params['warm']}.npz"]
    validation = None
    scores = []
    for arm in ["warm", *cfg["arms"]]:
        f = runs[arm]["fit"]
        e = runs[arm]["eval"]
        hashes = _verify_files(f)
        _verify_files(e)
        conf = json.loads(f["config.json"])
        test = json.loads(e["test.json"])
        check(
            test["source"] == digest(f["finished.json"]),
            "Wrong source for score",
        )
        check((task, seed, arm) == (test["task"], test["seed"], test["arm"]), "Run mismatch")
        check(conf["task"] == task and conf["shape"] == cfg["shape"], "Wrong model")
        final = params["warm"] if arm == "warm" else cfg["steps"]
        points = {"steps": (final, f"step-{final}.npz")}
        if arm == "warm":
            rows = []
            check(
                conf["steps"] == final
                and conf["seed"] == seed
                and conf["batch"] == cfg["warm_batch"]
                and conf["valid_n"] == cfg["validation"]
                and conf["lr"] == 0.0008,
                "Wrong initialization",
            )
            logs = [json.loads(row) for row in f["log.jsonl"].splitlines()]
            check(
                [x["step"] for x in logs] == sorted({*range(300, final + 1, 300), final}),
                "Missing SFT step",
            )
            for point in logs:
                check(math.isfinite(point["nll"]) and point["nll"] >= 0, "Invalid supervised loss")
                for mode in ("sample", "greedy"):
                    _metric(point[mode], cfg["validation"])
            check(logs[-1]["sha256"] == initial, "Initial model mismatch")
        else:
            check(conf["start_sha256"] == initial and conf["seed"] == seed + 10000, "Wrong pairing")
            check(
                conf["rule"] == dict(cfg["rule"], name="race" if arm == "permuted" else arm)
                and conf["permutation"] == (arm == "permuted"),
                "Wrong selection",
            )
            check(
                conf["batch"] == cfg["batch"]
                and conf["lr"] == params["lr"]
                and conf["steps"] == cfg["steps"]
                and conf["split"] == "valid"
                and conf["budgets"] == params["budgets"]
                and conf["eval_n"] == cfg["validation"]
                and conf["eval_samples"] == 2
                and conf["every"] == cfg["every"],
                "Changed recipe",
            )
            rows, curves = _verify_steps(cfg, arm, f)
            if validation is None:
                validation = curves[0]
            check(validation == curves[0], "Different initial validation measurements")
            check(curves[-1]["sha256"] == hashes[points["steps"][1]], "Incorrect terminal model")
            for key, limit in params["budgets"].items():
                cap = json.loads(f[f"cap-{key}.json"])
                i = cap["step"]
                check(0 <= i <= final and cap["limit"] == limit, "Incorrect budget")
                used = rows[i - 1][key] if i else 0
                check(used == cap["before"][key] <= limit, "Overspent")
                if i != final:
                    check(limit < rows[i][key] == cap["after"][key], "Stopped early")
                else:
                    check(
                        cap["after"] is None and cap["sha256"] == hashes[points["steps"][1]],
                        "Incorrect terminal cap",
                    )
                if i == 0:
                    check(cap["sha256"] == initial, "Invalid step-zero policy")
                check(hashes[f"cap-{key}.npz"] == cap["sha256"], "Incorrect budget model")
                if arm != "permuted":
                    points[key] = (i, f"cap-{key}.npz")
        check(test["metrics"].keys() == points.keys(), "Missing endpoint")
        for key, (i, filename) in points.items():
            m = test["metrics"][key]
            check(
                m["step"] == i and m["sha256"] == hashes[filename], "Tested a different checkpoint"
            )
            _metric(m["sampled"], cfg["test"] * cfg["samples"])
            _metric(m["greedy"], cfg["test"])
            used = rows[i - 1] if i and rows else dict(tokens=0, work=0, barrier=0)
            scores.append(
                dict(
                    task=task,
                    seed=seed,
                    arm=arm,
                    endpoint=key,
                    step=i,
                    sampled=m["sampled"]["success"],
                    greedy=m["greedy"]["success"],
                    length=m["sampled"]["length"],
                    work=used["work"],
                    barrier=used["barrier"],
                    full_tokens=used["tokens"],
                    sha256=m["sha256"],
                )
            )
    return scores


def interval(values, alpha=0.05):
    """Student interval over independent training seeds, not over rollouts."""
    v = np.asarray(values, dtype=float)
    mu = float(v.mean())
    if len(v) < 2:
        return dict(mean=mu, n=len(v), lower=None, upper=None)
    half = float(t.ppf(1 - alpha / 2, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v)))
    return dict(mean=mu, n=len(v), lower=mu - half, upper=mu + half)


def summary(cfg, records):
    table = defaultdict(dict)
    for r in records:
        d = table[r["task"], r["endpoint"], r["arm"]]
        check(r["seed"] not in d, "Duplicate record")
        d[r["seed"]] = r
    means = []
    contrasts = []
    family_size = len(cfg["tasks"]) * len(PRIMARY)
    for (task, endpoint, arm), data in sorted(table.items()):
        check(set(cfg["seeds"]) == data.keys(), "Incomplete pairing")
        means.append(
            dict(
                task=task,
                endpoint=endpoint,
                arm=arm,
                **{
                    field: interval([r[field] for r in data.values()])
                    for field in ("sampled", "greedy", "length", "work", "barrier", "step")
                },
            )
        )
    for task in cfg["tasks"]:
        for endpoint in ("steps", "work", "barrier"):
            for a, b in PRIMARY:
                if not {a, b} <= set(cfg["arms"]):
                    continue
                left, right = table[task, endpoint, a], table[task, endpoint, b]
                diff = [100 * (left[s]["sampled"] - right[s]["sampled"]) for s in cfg["seeds"]]
                level = 0.05 / family_size if endpoint == "steps" else 0.05
                contrasts.append(
                    dict(
                        task=task,
                        endpoint=endpoint,
                        pair=a + "-" + b,
                        alpha=level,
                        **interval(diff, level),
                    )
                )
    return dict(means=means, contrasts_pp=contrasts)


def recompute(root: Path):
    cfg = read(root / "study.json")
    index = read(root / "index.json")
    records = []
    expected = {f"{task}-{seed}.json.gz" for seed in cfg["seeds"] for task in cfg["tasks"]}
    check(expected == index.keys(), "Wrong number of jobs")
    for task in cfg["tasks"]:
        for seed in cfg["seeds"]:
            name = f"{task}-{seed}.json.gz"
            check(sha(root / name) == index[name], f"Changed archive {name}")
            records.extend(verify_seed(cfg, task, seed, unpack(root / name)))
    return records, summary(cfg, records)


def table_csv(records):
    import io

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return buf.getvalue()


def verify(root: Path):
    scores, stats = recompute(root)
    check((root / "scores.csv").read_text() == table_csv(scores), "Scores do not reproduce")
    check(equivalent(read(root / "summary.json"), stats), "Summary differs")
    return scores, stats


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path)
    cli.add_argument("--archive", type=Path, help="build archive from this finished study")
    args = cli.parse_args()
    root = args.path
    if args.archive:
        archive(args.archive, root)
        scores, stats = recompute(root)
        dump(root / "summary.json", stats)
        (root / "scores.csv").write_text(table_csv(scores))
    else:
        scores, stats = verify(root)
    print(f"Verified {len(scores)} endpoints")
    for row in stats["contrasts_pp"]:
        if row["endpoint"] == "steps":
            interval_text = (
                f"[{row['lower']:+.2f}, {row['upper']:+.2f}]" if row["n"] > 1 else "(one seed)"
            )
            print(f"{row['task']:12} {row['pair']:16} {row['mean']:+.2f} pp {interval_text}")


if __name__ == "__main__":
    main()
