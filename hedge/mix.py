"""Predict deadline misses from two stall regimes, then collect fresh mixtures.

See docs/mix.md. The endpoint interpolation uses expectations of indicators,
never averages of percentile latencies. No PyTorch is needed for verification.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import bench
from .estimator import Rule
from .tasks import load, task_for
from .wire import check, dump, equivalent, pack, read, sha, unpack

ARMS = ("uniform", "replica")
REGIMES = ("shared", "first")
FIELDS = ("miss", "elapsed_ms", "tokens")


def feasible(shared: float, first: float, limit: float):
    """Closed sublevel set of the affine interpolation on [0, 1]."""
    check(np.isfinite([shared, first, limit]).all(), "Invalid response")
    if max(shared, first) <= limit:
        return [0.0, 1.0]
    if min(shared, first) > limit:
        return []
    cut = (limit - shared) / (first - shared)
    return [0.0, float(cut)] if shared <= limit else [float(cut), 1.0]


def interpolate(pair, shares):
    """[..., two endpoints, two policies, metrics] -> [..., mixtures, policies, metrics]."""
    z = np.asarray(shares, dtype=float)
    check(z.ndim == 1 and ((z >= 0) & (z <= 1)).all(), "Invalid mixture weights")
    check(pair.shape[-3:] == (2, 2, 3), "Invalid endpoint shape")
    return np.einsum("ms,...spk->...mpk", np.stack([1 - z, z], 1), pair)


def _vector(x, threshold_us):
    # The source clock is integer microseconds, reconstructed before comparing to a
    # deadline that can include half a microsecond when the median has two terms.
    return [int(round(x["latency_ms"] * 1000) > threshold_us), x["latency_ms"], x["tokens"]]


def _bounds(means, limit):
    diff = means[:, 1, 1] - means[:, 0, 1]
    return dict(
        **{arm: feasible(*means[:, i, 0], limit) for i, arm in enumerate(ARMS)},
        replica_no_slower=feasible(*diff, 0),
    )


def _cell(values):
    items = [*values, values[1] - values[0]]
    return {
        label: dict(zip(FIELDS, value.tolist(), strict=True))
        for label, value in zip((*ARMS, "difference"), items, strict=True)
    }


def forecast(cfg, latency, measurements=None):
    base = read(latency / "config.json")
    check(base["tasks"] == cfg["tasks"], "Different timing tasks")
    check(cfg["start"] >= base["start"] + base["prompts"], "Repeated evaluation row")
    source = {k: sha(latency / k) for k in ("index.json", "config.json")}
    prediction = dict(sources=source, tasks={})
    samples = {}
    if measurements is None:
        measurements = dict(bench.verified_measurements(latency))
    for task in cfg["tasks"]:
        cal = read(latency / f"{task}-calibration.json")
        threshold = float(
            cfg["deadline_factor"] * np.median(cal["measurements_us"][base["warmup"] :])
        )
        rows = measurements[task]
        data = np.array(
            [
                [[_vector(x, threshold) for x in rows[regime, arm]] for arm in ARMS]
                for regime in REGIMES
            ]
        ).transpose(2, 0, 1, 3)
        check(data.shape == (base["prompts"], 2, 2, 3), "Incomplete endpoints")
        means = data.mean(0)
        prediction["tasks"][task] = dict(
            deadline_us=threshold,
            endpoints={key: _cell(means[j]) for j, key in enumerate(REGIMES)},
            ranges=_bounds(means, cfg["miss_limit"]),
            points=[
                dict(share=z, **_cell(point))
                for z, point in zip(cfg["shares"], interpolate(means, cfg["shares"]), strict=True)
            ],
        )
        samples[task] = data
    return prediction, samples


def plan(cfg, seed, triple, probability):
    """Independent trigger, delay type and policy ordering, paired within prompt."""
    rng = np.random.default_rng([seed, triple, 742])
    for j, pick in enumerate(rng.permutation(len(cfg["shares"]))):
        slot = int(rng.integers(8)) if rng.random() < probability else -1
        regime = "first" if rng.random() < cfg["shares"][pick] else "shared"
        order = [(regime, arm) for arm in rng.permutation(ARMS).tolist()]
        offset = triple * len(cfg["shares"]) + j
        yield pick, cfg["warmup"] + offset, cfg["start"] + offset, slot, order


def _chunks(cfg):
    size = cfg["prompts_per_share"]
    step = cfg["triples_per_chunk"]
    for i in range(0, size, step):
        yield i, range(i, min(i + step, size))


def measure(root, path, cfg, latency):
    from .model import configure
    from .records import load_policy, system
    from .runtime import LocalPool, Request

    check(not (path / "index.json").exists(), "Use a fresh output for a new trial")
    configure(cfg["seed"])
    spec = read(root / "study.json")
    base = read(latency / "config.json")
    dump(path / "system.json", system())
    index = {}
    for j, name in enumerate(cfg["tasks"]):
        cal = read(latency / f"{name}-calibration.json")
        seed = cfg["seed"] + j
        warm = spec["tasks"][name]["warm"]
        checkpoint = root / name / str(base["checkpoint_seed"]) / "warm" / f"step-{warm}.npz"
        check(
            sha(checkpoint) == cal["model"]
            and sha(root / "data" / f"{name}-valid.npz") == cal["validation"],
            "Different checkpoint or validation bank",
        )
        model = load_policy(checkpoint)
        x = load(root / "data", model.task, "valid").prompts
        check(len(x) >= cfg["start"] + len(cfg["shares"]) * cfg["prompts_per_share"], "Short bank")
        with LocalPool(model, base["workers"]) as pool:
            for g in range(cfg["warmup"]):
                req = Request.generate(model, x[g], seed, 0, g, Rule("uniform"))
                pool.collect(req, Rule("uniform"))
            for start, block in _chunks(cfg):
                trials = []
                for i in block:
                    for _, g, k, slot, order in plan(cfg, seed, i, base["stall_probability"]):
                        req = Request.generate(model, x[k], seed, 0, g, Rule("uniform"))
                        pair = [
                            bench.collect_cell(pool, req, arm, sc, cal["tuning"], slot)
                            for sc, arm in order
                        ]
                        trials.append({"row": k, "runs": pair})
                filename = f"{name}-{start:05d}.json.gz"
                index[filename] = pack(path / filename, dict(trials=trials))
                print(name, block.stop, "completed blocks of settings", flush=True)
    dump(path / "index.json", index)


def _fresh(path, index, cfg, base, latency, name, seed, threshold):
    cal = read(latency / f"{name}-calibration.json")
    rows = np.empty((cfg["prompts_per_share"], len(cfg["shares"]), 2, 3))
    for start, block in _chunks(cfg):
        filename = f"{name}-{start:05d}.json.gz"
        check(index.pop(filename) == sha(path / filename), "Changed mixed workload")
        trials = iter(unpack(path / filename)["trials"])
        for t in block:
            for pick, g, k, slot, order in plan(cfg, seed, t, base["stall_probability"]):
                trial = next(trials)
                check(k == trial["row"], "Changed prompt order")
                pair = trial["runs"]
                combined = bench.validate_cells(
                    task_for(name), pair, seed, g, base, cal["tuning"], slot, order
                )
                for (_, arm), x in combined:
                    check(x["same_group"] == 1, "Wrong logical sample set")
                    rows[t, pick, ARMS.index(arm)] = _vector(x, threshold)
        check(next(trials, None) is None, "Unexpected trial")
    return rows


def _bootstrap(data, cfg, rng):
    n, size = len(data), cfg["block"]
    check(n % size == 0 and n > size > 0, "Need at least two whole blocks")
    means = data.reshape(n // size, size, *data.shape[1:]).mean(1)
    # Draw block multiplicities directly. Each row of weights acts on all
    # conditions and policies, preserving the pairing within and across blocks.
    w = rng.multinomial(len(means), np.full(len(means), 1 / len(means)), cfg["resamples"])
    return np.einsum("db,b...->d...", w / len(means), means)


def compare(cfg, old, new, seed):
    rng = np.random.default_rng([seed, 4183])
    forecasted = interpolate(old.mean(0), cfg["shares"])
    predicted = interpolate(_bootstrap(old, cfg, rng), cfg["shares"])
    observed = _bootstrap(new, cfg, rng)

    def estimates(center, sample):
        delta = sample[:, 1] - sample[:, 0]
        lo, hi = np.percentile(np.concatenate([sample, delta[:, None]], 1), [2.5, 97.5], axis=0)
        return {
            label: {
                key: dict(mean=value, lower=float(lo[i, j]), upper=float(hi[i, j]))
                for j, (key, value) in enumerate(metrics.items())
            }
            for i, (label, metrics) in enumerate(_cell(center).items())
        }

    results = []
    for j, z in enumerate(cfg["shares"]):
        target = new[:, j].mean(0)
        results.append(
            dict(
                share=z,
                forecast=estimates(forecasted[j], predicted[:, j]),
                measured=estimates(target, observed[:, j]),
                error=estimates(target - forecasted[j], observed[:, j] - predicted[:, j]),
            )
        )
    return results


def summarize(path, latency, *, measurements=None):
    cfg, base = read(path / "config.json"), read(latency / "config.json")
    projection, earlier = forecast(cfg, latency, measurements)
    check(equivalent(projection, read(path / "forecast.json")), "Different forecast")
    index = read(path / "index.json")
    result = dict(forecast=sha(path / "forecast.json"), tasks={})
    for j, name in enumerate(cfg["tasks"]):
        seed = cfg["seed"] + j
        deadline = projection["tasks"][name]["deadline_us"]
        rows = _fresh(path, index, cfg, base, latency, name, seed, deadline)
        result["tasks"][name] = compare(cfg, earlier[name], rows, seed)
    check(not index, "Extra workload files")
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path)
    cli.add_argument("--latency", type=Path, required=True)
    cli.add_argument("--config", type=Path, default=Path("configs/mix.json"))
    cli.add_argument("--root", type=Path, default=Path("runs/main"))
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--predict", action="store_true")
    mode.add_argument("--measure", action="store_true")
    args = cli.parse_args()
    path, latency = args.path, args.latency
    if args.predict:
        path.mkdir(exist_ok=True, parents=True)
        check(not (path / "forecast.json").exists(), "Predictions already written")
        cfg = read(args.config)
        prediction, _ = forecast(cfg, latency)
        dump(path / "config.json", cfg)
        dump(path / "forecast.json", prediction)
        return
    if args.measure:
        cfg = read(path / "config.json")
        check(cfg == read(args.config), "Different study")
        check(equivalent(forecast(cfg, latency)[0], read(path / "forecast.json")), "New forecast")
        measure(args.root, path, cfg, latency)
    report = summarize(path, latency)
    if args.measure:
        dump(path / "summary.json", report)
    else:
        check(equivalent(report, read(path / "summary.json")), "Mixed timing analysis differs")
    for name, rows in report["tasks"].items():
        for r in rows:
            print(name, r["share"], r["measured"]["replica"]["miss"])


if __name__ == "__main__":
    main()
