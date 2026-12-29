"""Independent diagonal removal, gradient checks and archive tamper cases."""

import copy
import itertools

import numpy as np
import pytest
import torch

from hedge.cross import RunningProducts, weights
from hedge.distortion import _inspect, collect, compare, directions, key
from hedge.model import Policy, Shape, configure
from hedge.tasks import Grid


def test_order_two_statistic_matches_distinct_pairs_and_can_be_negative():
    rng = np.random.default_rng(41)
    a = rng.normal(size=(8, 3, 11))
    history = RunningProducts()
    for v in a:
        history.add(v)
    raw, corrected = history.estimate()
    mu = a.mean(0)
    np.testing.assert_allclose(raw, mu @ mu.T)
    oracle = np.mean([x @ y.T for x, y in itertools.permutations(a, 2)], axis=0)
    np.testing.assert_allclose(corrected, oracle)
    unit = RunningProducts()
    unit.add([3.0])
    with pytest.raises(ValueError):
        unit.estimate()
    unit.add([-3.0])
    assert unit.estimate()[1].item() == -9


def test_unbiased_when_averaged_over_every_ordered_sample():
    universe = np.array([[2.0, 4.0], [-2.0, 2.0], [-3.0, 1.0]])
    target = universe.mean(0) @ universe.mean(0)
    raw, corrected = 0.0, 0.0
    for seq in itertools.product(universe, repeat=3):
        s = RunningProducts()
        for row in seq:
            s.add(row)
        a, b = s.estimate()
        raw += a.item() / 27
        corrected += b.item() / 27
    assert raw == pytest.approx(target + universe.var(axis=0).sum() / 3)
    assert corrected == pytest.approx(target)


def test_coefficients_match_all_subsets_with_close_or_large_times():
    r = np.array([1, 0, 0, 1, 1, 1, 0, 1])

    def group(slots):
        out = np.zeros_like(r, dtype=float)
        s = r[list(slots)]
        if s.std():
            out[list(slots)] = (s - s.mean()) / (s.std() * len(s))
        return out

    expected = np.mean([group(c) for c in itertools.combinations(range(8), 4)], axis=0)
    for t in (
        1 + np.arange(8)[::-1] * 1e-13,
        np.arange(8, dtype=np.uint8)[::-1] + 27,
        np.arange(8, dtype=np.uint64)[::-1] + 2**63,
    ):
        w, sel = weights(r, t, 4, np.random.default_rng(19))
        np.testing.assert_allclose(w[0], expected)
        np.testing.assert_allclose(w[1] + w[0], group([4, 5, 6, 7]), atol=1e-14)
        np.testing.assert_allclose(w[2] + w[0], group(np.flatnonzero(sel.planned)), atol=1e-14)


def test_rejects_missing_replies_nonfinite_and_shape_changes():
    rng = np.random.default_rng(32)
    for r, t in (
        ([-1, 1], [1, 2]),
        ([0, 1], [np.inf, 3]),
        ([0, 1], [1]),
        ([0, 1], [1, 0]),
    ):
        with pytest.raises(ValueError):
            weights(r, t, 2, rng)
    s = RunningProducts()
    s.add([1, 2])
    for a in ([1, np.nan], [1], [[1, 2], [3, 4]], [], np.zeros((1, 1, 1))):
        with pytest.raises(ValueError):
            s.add(a)


def _toy():
    configure(530)
    board = np.array([2, 3, 0, 1, 0, 1, 0, 1, 1, 1, 0, 0, 1, 0, 1, 0])
    return Policy(Grid(), Shape(12, 1, 2)).eval(), board


def test_weighted_backward_matches_per_response_scores():
    m, board = _toy()
    from hedge.decode import sample

    rng = np.random.default_rng(15)
    x = np.repeat(board[None], 8, axis=0)
    traj = sample(m, x, rng.random((8, 10)))
    w, _ = weights(traj.rewards, traj.lengths, 4, rng)
    assert w.any()
    result = directions(m, x, traj.actions, traj.legal, w)
    lp = m(torch.from_numpy(x), torch.from_numpy(traj.actions), torch.from_numpy(traj.legal))
    scores = []
    for value in lp:
        v = torch.autograd.grad(value, tuple(m.parameters()), retain_graph=True)
        scores.append(torch.cat([p.flatten() for p in v]).numpy())
    np.testing.assert_allclose(result, w @ np.stack(scores), atol=2e-6, rtol=1e-5)


def test_public_archive_replays_rewards_orders_and_checks_moments():
    m, board = _toy()
    cfg = dict(seed=2, groups=[2, 4], directions=["census", "race-census", "uniform-census"])
    spec = dict(
        tasks=["grid"],
        arms=["warm"],
        prompts=1,
        launch=8,
        keep=4,
        validation_start=9,
        temperature=1,
    )
    args = (cfg, spec, 71, "warm", "grid")
    record = collect(m, board, key(*args, 9), cfg["groups"])
    ref = dict(sha256="pilot", prompts=board[None])
    a = {**ref, **{k: v[None] for k, v in record.items()}}
    _inspect(a, ref, *args)
    for name in ("actions", "rewards", "plan", "head", "full", "diag"):
        bad = copy.deepcopy(a)
        if name in ("full", "diag"):
            bad[name].flat[0] = -7
        elif name == "actions":
            bad[name].flat[0] = 10
        else:
            bad[name].flat[0] = 1 - bad[name].flat[0]
        with pytest.raises(ValueError):
            _inspect(bad, ref, *args)


def test_validation_uses_fixed_denominator_from_population():
    full = np.diag([16, 16, 0])[None, None]
    diag = np.diag([8, 8, 2])[None, None]
    ref = np.array([[[4.0, -2.0], [-2.0, 1.0]]])
    out = compare(full, diag, ref, [2])
    assert out["truth"] == dict(norm=1.0, distortion=2.25, null=0.0, projection=-0.5)
    assert out["estimates"][1]["null"] == -0.25
