"""Offline verification of the paper's numerical evidence. Requires NumPy and SciPy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import (
    bench,
    breakdown,
    calibration,
    ddp,
    distortion,
    extension,
    families,
    field,
    forecast,
    geometry,
    language,
    live_study,
    mix,
    number_controls,
    numbers,
    optimizer_example,
    population,
    rebuild,
    report,
    reversals,
    stop_control,
    stopping,
    transfer,
    wall,
    wall_replay,
)
from .audit import audit
from .demo import hidden_ticket, reversal
from .estimator import Rule, Selection, decide
from .qa import order as qa_order
from .qa import report as qa_report
from .qa import stream_report
from .support import experiment as check_support
from .trace import file_index
from .wire import check, dump, equivalent, read, sha, unpack


def checksums(path: Path):
    return {
        p.relative_to(path).as_posix(): sha(p)
        for p in sorted(path.rglob("*"))
        if p.is_file() and p != path / "manifest.json"
    }


def _replay(path: Path):
    for split, n, wins, empty in (("train", 7473, 602611, 33), ("test", 1319, 102245, 2)):
        src = path / f"{split}.npz"
        with np.load(src, allow_pickle=False) as f:
            y = f["rewards"]
            check(
                y.shape == (n, 100) and int(y.sum()) == wins and len(np.unique(f["cluster"])) == n,
                "Public dataset counts differ",
            )
            check(
                f["empty"].sum() == empty
                and np.all(f["lengths"][f["empty"]] == 1)
                and not y[f["empty"]].any(),
                "Unexpected empty response",
            )
        check(
            equivalent(read(path / f"{split}.json"), audit(src, 16, 8)), "Replay statistics differ"
        )
        print(f"{split:>5}  {n * 100:,} public responses", flush=True)


def _maze(root, config, study):
    # One selected prompt is sampled by make case. Link the printed receipt
    # to independent enumerations and to the actual checkpoint in the tree.
    source = read(root / "maze.json")
    observed = source["observed"]
    recorded = read(root / "examples.json")["grid"][2]
    check(
        source["lr"] == study["tasks"]["grid"]["lr"]
        and recorded["row"] == 2050
        and recorded["prompt"] == observed["prompt"]
        and recorded["actions"] == [s["actions"] for s in observed["samples"]],
        "Wrong maze example",
    )
    with np.load(root / "population/grid-101-warm.npz", allow_pickle=False) as data:
        check(
            str(data["sha256"]) == sha(config.parent / "examples/grid-101.npz"),
            "Wrong bundled model",
        )
        p = data["joint"][2, :, 1].sum()
        law = data["law"][2].sum(0)
        gram = data["gram"][2]
        check(
            int(data["counts"][2].sum()) == source["paths"]
            and int(data["counts"][2, :, 1].sum()) == source["winners"]
            and abs(source["success"] - p) < 1e-5
            and abs(source["projection"] - gram[0, 1] / gram[0, 0]) < 1e-8
            and abs(source["race_all_failed"] - law[0]) < 1e-10
            and abs(source["race_mixed"] - law[1:-1].sum()) < 1e-10
            and abs(source["uniform_all_failed"] - (1 - p) ** 4) < 1e-5
            and abs(source["uniform_mixed"] - (1 - p**4 - (1 - p) ** 4)) < 1e-5,
            "Exhaustive maze numbers changed",
        )
    with np.load(root / "frozen/grid/101.npz", allow_pickle=False) as data:
        plan = np.isin(np.arange(8), recorded["plan"])[None]
        selection = Selection(data["early"][2:3], plan, np.array([recorded["coin"]]))
        for arm in ("uniform", "race", "audit", "census"):
            dec = decide(data["rewards"][2:3], data["lengths"][2:3], selection, Rule(arm))
            w = dec.weights[0]
            norm = np.sqrt(max(0, w @ data["gram"][2] @ w))
            stored = observed["policies"][arm]
            check(
                np.allclose(w, stored["weights"])
                and dec.work[0] == stored["tokens"]
                and dec.barrier[0] == stored["barrier"]
                and abs(norm - source["step"][arm]["norm"]) <= 1e-5 * (1 + norm),
                "Recorded update differs",
            )
    check(source["step"]["race"]["success"] == source["success"], "Zero step changed policy")


def _anchors(root, config, study):
    """Cross-reference experimental inputs between independent evidence folders."""
    base = root / "study"
    data = read(base / "data.json")
    family = read(root / "tasks.json")
    warm = {}
    for task in study["tasks"]:
        for split, metadata in family[task].items():
            check(
                data[f"{task}-{split}.npz"] == metadata["sha256"],
                "Task verification used a different input",
            )
        for s in study["seeds"]:
            source = unpack(base / f"{task}-{s}.json.gz")
            hashes = json.loads(source["warm"]["fit"]["finished.json"])
            expected = hashes[f"step-{study['tasks'][task]['warm']}.npz"]
            warm[task, s] = expected
            with np.load(root / "frozen" / task / f"{s}.npz", allow_pickle=False) as f:
                check(
                    str(f["sha256"]) == expected and len(f["gram"]) == 64,
                    "Different frozen checkpoint",
                )
    for _, bundle in file_index(root / "live"):
        cfg = json.loads(bundle["settings"])
        task = cfg["task"]
        check(
            cfg["initial"] == warm[task, cfg["seed"] - 40000]
            and cfg["data"] == data[task + "-train.npz"],
            "Live run used different inputs",
        )
        check(cfg["lr"] == study["tasks"][task]["lr"], "Wrong live learning rate")
    benchcfg = read(config / "latency.json")
    for task in benchcfg["tasks"]:
        cal = read(root / "latency" / f"{task}-calibration.json")
        check(
            cal["model"] == warm[task, benchcfg["checkpoint_seed"]]
            and cal["validation"] == data[task + "-valid.npz"],
            "Different latency inputs",
        )
    transfer_cfg = read(config / "handoff.json")
    for task in transfer_cfg["tasks"]:
        info = unpack(root / "handoff" / f"{task}.json.gz")["info"]
        check(
            info["model"] == warm[task, transfer_cfg["checkpoint_seed"]]
            and info["validation"] == data[f"{task}-valid.npz"],
            "Wrong handoff inputs",
        )
    trial = read(root / "wall/summary.json")
    check(read(root / "wall/study.json") == study, "Wall study used different configuration")
    for name, record in trial["inputs"].items():
        task, seed = name.split("-")
        check(record["initial"] == warm[task, int(seed)], "Different wall deadline checkpoint")
        for split in ("train", "test"):
            check(record["data"][split] == data[f"{task}-{split}.npz"], "Different deadline data")
    for file, task, seed, arm in (
        ("reproduction.json", "arithmetic", 101, "audit"),
        ("reproduction-grid.json", "grid", 111, "race"),
    ):
        receipt = read(root / file)
        check(
            (receipt["task"], receipt["seed"], receipt["arm"]) == (task, seed, arm),
            "Incorrect cold-start cell",
        )
        archive = base / f"{task}-{seed}.json.gz"
        ref = unpack(archive)
        check(
            receipt["reference"] == sha(archive)
            and receipt["rl_updates"] == study["steps"]
            and receipt["supervised_updates"] == study["tasks"][task]["warm"],
            "Wrong reproduction reference",
        )
        expected = {
            method + "/" + file: s
            for method in ("warm", arm)
            for file, s in json.loads(ref[method]["fit"]["finished.json"]).items()
            if file.endswith(".npz")
        }
        check(expected == receipt["models"], "Reproduction digest differs")


def _scale_study(number_folder, number_cfg, cfg):
    number_inputs = read(number_folder / "inputs.json")
    check(
        number_inputs["config"] == number_cfg and number_inputs["sources"] == cfg["digests"],
        "Restricted decoder source or configuration changed",
    )
    shared = set(number_inputs["rows"]["test"]["indices"]) & set(cfg["indices"])
    check(len(shared) == 165, "Unexpected overlap with fresh frozen questions")
    fitted_check = read(number_folder / "full-model-check.json")
    trial = numbers.filename("high", number_cfg["seeds"][0], "audit")
    check(
        fitted_check["trial"] == trial
        and fitted_check["sha256"] == sha(number_folder / "trials" / trial),
        "Wrong scales used for the full model comparison",
    )
    for probe in (number_inputs["initial"], fitted_check):
        check(
            probe["prefixes"] == 40
            and probe["prompts"] == 4
            and probe["score_norm"] > 0
            and 0 <= probe["max_probability_error"] < 0.002
            and 0 <= probe["relative_score_error"] < 0.002,
            "Cache precision check failed",
        )
    language_training = numbers.summarize(number_folder, number_cfg)
    check(
        equivalent(language_training, read(number_folder / "summary.json")),
        "Qwen scale-tuning records differ",
    )
    controls = number_controls.summarize(number_folder)
    check(equivalent(controls, read(number_folder / "controls.json")), "Changed question controls")
    number_controls.verify_alignment(number_folder)
    print(
        number_folder.name,
        language_training["updates"],
        "restricted updates, readout and original row checks verified",
        flush=True,
    )


def verify(root, config):
    values = reversal()
    check(
        abs(values["uniform"] - 1 / 9) < 1e-12 and abs(values["race"] + 10 / 81) < 1e-12, "Reversal"
    )
    hidden_ticket()
    check_support()
    a, b = field.lines(field.verify()).values()
    check(a["race"] < 0 < b["race"] and min(a["uniform"], b["uniform"]) > 0, "Hidden reversal")
    print("Mean identities and observation bounds verified", flush=True)
    check(optimizer_example.calculate() == read(root / "optimizer.json"), "Adam example differs")
    print("First AdamW steps bounded by exact integer convolution through batch 16", flush=True)
    study = read(root / "study/study.json")
    check(study == read(config / "main.json"), "Study specification changed")
    records, stats = report.verify(root / "study")
    extra = breakdown.analyze(root / "study", records)
    check(equivalent(extra, read(root / "study/breakdown.json")), "Descriptive analysis differs")
    print(f"{len(records)} held-out endpoints verified", flush=True)
    for row in stats["contrasts_pp"]:
        if row["endpoint"] == "steps":
            print(
                f"  {row['task']:12} {row['pair']:15} {row['mean']:+.2f} pp   "
                f"[{row['lower']:+.2f}, {row['upper']:+.2f}]",
                flush=True,
            )
    cfg = read(config / "population.json")
    law = population.summarize(root, cfg, records)
    check(equivalent(law, read(root / "population/summary.json")), "Population analysis differs")
    print(law["total_paths"], "terminal paths counted, integrated coefficients checked", flush=True)
    confirm = reversals.summarize(root, read(config / "reversals.json"))
    check(
        equivalent(confirm, read(root / "reversals/summary.json")),
        "Independent cutoff integration or precision check differs",
    )
    check(
        confirm["checked"] == law["rows"]
        and len(confirm["flagged"]) == sum(p["negative"] for p in law["policies"]),
        "Wrong number of precision checks",
    )
    print(
        "Discrete integration matched all pools. Float64 checks of every reversal",
        confirm["tally"],
        flush=True,
    )
    stream = read(config / "distortion.json")
    check(stream["design"] == "population.json", "Reference population changed")
    comparison = distortion.summarize(root, stream, cfg)
    check(
        equivalent(comparison, read(root / "distortion/summary.json"))
        and comparison["answers"] == 262144,
        "Cross-group estimate differs",
    )
    print(comparison["answers"], "samples in the repeated-group diagnostic verified", flush=True)
    cfg = read(config / "families.json")
    sensitivity = families.summarize(root / "families", root / "study", cfg)
    check(
        equivalent(sensitivity, read(root / "families/summary.json")),
        "Disaggregated evaluation changed",
    )
    print("Sampled action sequences and crossed sensitivity analysis verified", flush=True)
    intervention = stopping.summarize(root, read(config / "stopping.json"))
    check(
        equivalent(intervention, read(root / "stopping/summary.json")),
        "Stopping intervention differs",
    )
    print(intervention["paths"], "paths and both stopping laws checked", flush=True)
    control = stop_control.summarize(root, read(config / "stop_control.json"))
    check(equivalent(control, read(root / "stop_control/summary.json")), "Stop control differs")
    print(
        control["log_odds"],
        "crossed stop log odds and",
        control["paths"],
        "new paths verified",
        flush=True,
    )
    _replay(root / "replay")
    check(
        equivalent(read(root / "replay/sweep.json"), language.sweep(root)), "Launch sweep differs"
    )
    f = geometry.frozen(root / "frozen", study)
    check(equivalent(f, read(root / "frozen/summary.json")), "Frozen analysis differs")
    q = geometry.qwen(root / "qwen")
    language.verify(root)
    cfg = read(root / "qwen/protocol.json")
    check(
        len(cfg["indices"]) == 256
        and cfg["cap"] == 256
        and cfg["seed"] == 74115
        and cfg["temp"] == 0.8
        and cfg["batch"] == 4
        and cfg["score"] == "model.norm.weight",
        "Qwen design differs",
    )
    check(equivalent(q, read(root / "qwen/summary.json")), "Language model analysis differs")
    print(
        f"{sum(x['prompts'] for x in f.values())} task gradient pools and {q['generated']} new Qwen answers",
        flush=True,
    )
    for name in ("numbers", "words"):
        _scale_study(root / name, read(config / (name + ".json")), cfg)
    check(
        equivalent(number_controls.wording(root), read(root / "words/paired.json")),
        "Wording comparison changed",
    )
    cfg = read(config / "extension.json")
    designs = calibration.summarize(root, cfg)
    check(
        equivalent(read(root / "extension/summary.json"), designs),
        "Nested design evaluation differs",
    )
    print("All three nested coefficient fits and optimization certificates verified", flush=True)
    extra = extension.summarize(root, cfg, records)
    check(
        equivalent(read(root / "extension/training/summary.json"), extra),
        "Additional outcomes differ",
    )
    print(
        len(extra["records"]),
        "supplemental training runs and per-update masks verified",
        flush=True,
    )
    prediction = read(config / "forecast.json")
    for key in ("calibration", "test"):
        check(prediction[key] == cfg[key], "Inconsistent control split")
    controls = forecast.summarize(root, prediction)
    check(
        equivalent(read(root / "forecast/summary.json"), controls),
        "Conditional prediction analysis differs",
    )
    for name, values in controls.items():
        pick = designs[name]["methods"]["lottery"]["error_over_uniform"]["mean"]
        reconstructed = sum(v["mean"] for v in values["lottery"].values())
        check(equivalent(pick, reconstructed), "Two calculations of Lottery risk disagree")
    trained = extension.summarize(root, prediction, records, previous=extra["records"])
    check(
        equivalent(read(root / "forecast/training/summary.json"), trained),
        "Forecast training outcomes differ",
    )
    print(
        len(trained["records"]), "Forecast training runs and fitted controls verified", flush=True
    )
    repeated = rebuild.check_release(root)
    check(
        repeated
        == dict(
            archives=80,
            starts=40,
            supervised_updates=42000,
            rl_fits=360,
            rl_updates=144000,
            checkpoints=960,
            scored=880,
        ),
        "Incomplete clean rebuild",
    )
    print("Second training run restored and verified", repeated, flush=True)
    for area in ["live", "latency", "mix", "wall", "handoff"]:
        check(
            read(config / f"{area}.json") == read(root / area / "config.json"),
            "Settings changed in " + area,
        )
    live = live_study.summarize(root / "live")
    check(live == read(root / "live/summary.json"), "Live results differ")
    live_study.check_retrace(root / "live", live)
    print(
        live["matched_updates"], "paired optimizer digests and all live trace records", flush=True
    )
    parallel = ddp.summarize(root)
    check(
        equivalent(parallel, read(root / "distributed/summary.json")),
        "Distributed replay statistics differ",
    )
    print(parallel["total"], "two-rank gradient comparisons verified", flush=True)
    endpoints = dict(bench.verified_measurements(root / "latency"))
    timing = bench.summarize(root / "latency", measurements=endpoints.items())
    check(equivalent(timing, read(root / "latency/summary.json")), "Benchmark differs")
    print(sum(r["groups"] for r in timing), "timed groups checked", flush=True)
    held_out = mix.summarize(root / "mix", root / "latency", measurements=endpoints)
    check(equivalent(held_out, read(root / "mix/summary.json")), "Delay mixtures differ")
    size = read(config / "mix.json")["prompts_per_share"]
    cells = sum(len(points) for points in held_out["tasks"].values())
    print(2 * cells * size, "fresh collections and deadline forecasts verified", flush=True)
    trial = wall.summarize(root / "wall", root / "latency")
    check(equivalent(trial, read(root / "wall/summary.json")), "Wall study differs")
    replays = wall_replay.check_receipts(root / "wall")
    print(len(trial["results"]), "deadline runs, replay receipts", replays, flush=True)
    moving = transfer.summary(root / "handoff", study)
    check(equivalent(moving, read(root / "handoff/summary.json")), "Handoff study differs")
    print(sum(r["matched"] for r in moving), "completed handoffs verified", flush=True)
    _maze(root, config, study)
    _anchors(root, config, study)
    print("Warm model and data digests agree across experiments", flush=True)
    qa = root / "qa"
    qa_report.audit_training(qa, config)
    stream_report.verify(qa / "stream-check", qa, config, smoke=True)
    qa_order.verify(qa, config)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path, nargs="?", default=Path("evidence"))
    cli.add_argument("--configs", type=Path, default=Path("configs"))
    cli.add_argument(
        "--seal",
        action="store_true",
        help="write a fresh manifest after recomputing every analysis",
    )
    cli.add_argument(
        "--hashes-only", action="store_true", help="check integrity only, skip numerical analysis"
    )
    args = cli.parse_args()
    if args.hashes_only and args.seal:
        cli.error("Sealing requires recomputation")
    manifest = args.path / "manifest.json"
    actual = checksums(args.path)
    check(actual, "Empty evidence directory")
    if not args.seal:
        check(read(manifest) == actual, "Files differ from manifest")
    if not args.hashes_only:
        verify(args.path, args.configs)
    if args.seal:
        dump(manifest, actual)
    print(len(actual), "files match", manifest)
