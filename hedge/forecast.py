"""All-or-none continuation with a control computed from early scores.

Fit small ridge problems using only inner products. The online path needs
only binary observations, ticket IDs and the fitted table. See docs/forecast.md.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .diagnostic import plans
from .estimator import Decision, Rule, Selection, choose, coefficients
from .geometry import group_weights
from .wire import check, dump, equivalent, read, sha

SOURCES = ("arithmetic", "grid", "qwen")


@dataclass(frozen=True)
class Forecast:
    # Row for each count of early successes. Column selected by the ticket's reward.
    table: np.ndarray

    def __post_init__(self):
        check(
            self.table.shape == (5, 2)
            and np.isfinite(self.table).all()
            and self.table[0, 1] == self.table[4, 0] == 0,
            "Invalid forecast table",
        )
        self.table.setflags(write=False)

    def record(self):
        return {"table": self.table.tolist()}

    @classmethod
    def from_record(cls, obj):
        return cls(np.array(obj["table"], dtype=float))

    def predict(self, rewards, head):
        check(
            head.ndim == 2
            and head.shape == rewards.shape
            and head.shape[1] == 8
            and head.dtype == bool
            and (head.sum(1) == 4).all()
            and np.isin(rewards[head], [0, 1]).all(),
            "Missing or invalid head",
        )
        y = np.zeros_like(head, dtype=np.int64)
        y[head] = rewards[head]
        return self.table[y.sum(axis=1, keepdims=True), y] * head

    def weights(self, rewards, selection):
        """Use the census only for complete rows. No zero-sum constraint per draw."""
        h, u, j = selection.early, selection.planned, selection.audit
        check(j.shape == (len(h),) and j.dtype == bool, "Invalid continuation indicator")
        w = self.predict(rewards, h)
        if j.any():
            census = coefficients(rewards[j], Selection(h[j], u[j], j[j]), Rule("census"))
            w[j] += 4 * (census - w[j])
        return w

    def collect(self, lengths, rewards, rng):
        # This consumes exactly Lottery's three streams (tie, plan, continuation).
        selection = choose(lengths, Rule("audit", p=0.25), rng)
        h = selection.early
        known = h | selection.audit[:, None]
        weights = self.weights(np.where(known, rewards, -1), selection)
        cut = (h * lengths).max(1, keepdims=True)
        spent = np.where(known, lengths, np.minimum(cut, lengths))
        return Decision(weights, known, spent.sum(1), spent.max(1))


def _targets(y, h):
    check(
        y.ndim == 2
        and h.shape == y.shape
        and y.shape[1] == 8
        and h.dtype == bool
        and (h.sum(1) == 4).all()
        and np.isin(y, [0, 1]).all(),
        "Invalid calibration pool",
    )
    subsets = group_weights(y[:, None, :], plans(8, 4)[None])
    return subsets.mean(1), subsets


def fit(y, h, gram, ridge):
    """Solve five two-column normal equations, with two identically zero columns."""
    check(ridge > 0 and np.isfinite(ridge), "Expected positive ridge")
    target, _ = _targets(y, h)
    features = np.stack((h & (y == 0), h & (y == 1)), axis=1).astype(float)
    right = features @ gram
    blocks = right @ features.transpose(0, 2, 1)
    rhs = (right @ target[..., None])[..., 0]
    counts = (h & (y == 1)).sum(1)
    normal = np.zeros((5, 2, 2))
    moment = np.zeros((5, 2))
    np.add.at(normal, counts, blocks)
    np.add.at(moment, counts, rhs)
    scale = float(np.trace(normal.sum(0))) / 8
    penalty = ridge * (scale or 1.0)
    matrix = normal + penalty * np.eye(2)
    forecast = Forecast(np.linalg.solve(matrix, moment[..., None])[..., 0])
    check(
        np.allclose((matrix @ forecast.table[..., None])[..., 0], moment),
        "Control stationarity failed",
    )
    return forecast, dict(counts=np.bincount(counts, minlength=5).tolist(), penalty=penalty)


def risks(y, h, gram, forecast):
    """Exhaust the population of planned groups and the two continuation outcomes."""
    target, subsets = _targets(y, h)
    early = group_weights(y, h)
    control = forecast.predict(y, h)
    n = len(h)
    yes, no = [Selection(h, h, np.full(n, j)) for j in (True, False)]
    full = forecast.weights(y, yes)
    stop = forecast.weights(np.where(h, y, -1), no)
    check(np.allclose(0.25 * full + 0.75 * stop, target, atol=1e-12, rtol=0), "Biased forecast")

    def squared(v):
        s = v[:, None, :] if v.ndim == 2 else v
        result = np.sum((s @ gram) * s, axis=2).mean(1)
        check(
            np.all(result >= -1e-8 * np.maximum(1, np.trace(gram, axis1=1, axis2=2))),
            "Negative squared norm",
        )
        return np.maximum(0.0, result)

    error = 0.25 * squared(full - target) + 0.75 * squared(stop - target)
    check(np.allclose(error, 3 * squared(control - target)), "Lottery risk identity")
    return dict(
        forecast=error,
        lottery=3 * squared(0.5 * early - target),
        uniform=squared(subsets - target[:, None, :]),
        head_successes=(h & (y == 1)).sum(1),
    )


def _load(root, name, cfg, calibration):
    if name == "qwen":
        files = [root / "qwen/bank.npz"]
        sl = slice(0, 128) if calibration else slice(128, 256)
        units, size = 128, 128
    else:
        seeds = cfg["calibration" if calibration else "test"]
        files = [root / "frozen" / name / f"{s}.npz" for s in seeds]
        sl = slice(None)
        units, size = len(seeds), 64
    data = {k: [] for k in ("rewards", "early", "gram")}
    for path in files:
        with np.load(path, allow_pickle=False) as f:
            for key in data:
                a = f[key][sl]
                check(len(a) == size, "Missing pools")
                data[key].append(a)
    return tuple(np.concatenate(v) for v in data.values()), units, [sha(p) for p in files]


def calibration(root, name, cfg, write=False):
    check(cfg["methods"] == ["forecast"], "Wrong comparison")
    check(set(cfg["calibration"]).isdisjoint(cfg["test"]), "Overlapping calibration seeds")
    inputs, _, sources = _load(root, name, cfg, True)
    fitted, summary = fit(*inputs, cfg["ridge"])
    record = dict(source=name, config=cfg, digests=sources, forecast=fitted.record(), **summary)
    path = root / "forecast" / f"{name}.json"
    if path.exists():
        existing = read(path)
        check(equivalent(record, existing), "Fitted predictor changed")
        return Forecast.from_record(existing["forecast"])
    check(write, "Missing calibration table")
    path.parent.mkdir(parents=True, exist_ok=True)
    dump(path, record)
    return fitted


def evaluate(values, units, cfg):
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    weights = rng.multinomial(units, np.ones(units) / units, size=cfg["bootstrap"])

    def ratio(num, ref):
        def pool(x):
            return x.reshape(units, -1).sum(1)

        result = weights @ pool(num)
        denom = weights @ pool(ref)
        check((denom > 0).all(), "Degenerate bootstrap ratio")
        return dict(
            mean=float(num.sum() / ref.sum()),
            paired_95pct=np.percentile(result / denom, [2.5, 97.5]).tolist(),
        )

    e = values["forecast"]
    same = np.isin(values["head_successes"], [0, 4])
    # Share a single denominator to retain the effect of rare and constant groups.
    # A stratum with zero total error can still contribute to the comparison.
    result = dict(
        clusters=units,
        pools=len(e),
        same_head=int(same.sum()),
        forecast_over_lottery=ratio(e, values["lottery"]),
        forecast_over_uniform=ratio(e, values["uniform"]),
    )
    for name in ("forecast", "lottery", "uniform"):
        result[name] = {
            label: ratio(values[name] * mask, values["uniform"])
            for label, mask in (("same", same), ("mixed", ~same))
        }
    return result


def summarize(root, cfg, write=False):
    results = {}
    for name in SOURCES:
        fitted = calibration(root, name, cfg, write)
        inputs, units, test = _load(root, name, cfg, False)
        out = evaluate(risks(*inputs, fitted), units, cfg)
        results[name] = dict(digests=test, **out)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/forecast.json"))
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--fit-only", nargs="+", choices=SOURCES)
    args = parser.parse_args()
    config = read(args.config)
    if args.fit_only:
        for task in args.fit_only:
            print(task, calibration(args.path, task, config, args.write).record())
    else:
        data = summarize(args.path, config, args.write)
        output = args.path / "forecast/summary.json"
        if args.write:
            dump(output, data)
        else:
            check(equivalent(data, read(output)), "Forecast evaluation differs")
        for task, item in data.items():
            print(task, item["forecast_over_lottery"])
