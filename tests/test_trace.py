import copy

import numpy as np
import pytest

from hedge.estimator import Rule, Selection, coefficients, required
from hedge.tasks import Arithmetic, Grid
from hedge.trace import _expected, _score, check_events


def test_scalar_verification():
    x = [1, 2, 3, 4, 9, 5]
    assert _score(Arithmetic(), x, [3, 7, 0, -1, -1, -1]) == (3, 1)
    assert _score(Arithmetic(), x, [3, 12, 0, -1, -1, -1]) == (3, 0)
    with pytest.raises(ValueError):
        _score(Arithmetic(), x, [3, 8, 0, -1, -1, -1])
    assert _score(Grid(), [2, 0, 3] + [0] * 13, [1, 1] + [-1] * 8) == (2, 1)
    with pytest.raises(ValueError):
        _score(Grid(), [2, 0, 3] + [0] * 13, [1, 1, 1] + [-1] * 7)


def test_oracle_vs_production_weights():
    rng = np.random.default_rng(89)
    p, beta = 0.4, 0.56
    for _ in range(75):
        plan, early = [rng.permutation(8)[:4].tolist() for _ in range(2)]
        full = bool(rng.integers(2))
        selection = Selection(
            *(np.isin(np.arange(8), a)[None] for a in (early, plan)), np.array([full])
        )
        y = rng.integers(2, size=(1, 8))
        for name in ("uniform", "replica", "race", "audit", "paired", "mixture"):
            r = Rule("uniform" if name == "replica" else name, p=p, beta=beta)
            slots = np.flatnonzero(required(selection, r)[0])
            mode = (
                name
                if name in ("uniform", "replica")
                else ("audit" if full and name != "race" else "race")
            )
            w = _expected({i: y[0, i] for i in slots}, early, plan, full, mode, name, p, beta)
            np.testing.assert_allclose(w, coefficients(y, selection, r)[0, slots], atol=1e-12)


def test_duplicate_winner_and_early_hedge_are_detected():
    a, b, c = [1, 0, 0, 0, 0], [1, 0, 1, 0, 1], [1, 0, 1, 1, 0]
    trace = dict(
        version=1,
        group=0,
        mode="replica",
        planned=[1, 0],
        order=[0, 1, 2],
        early=[0, 1],
        accepted=[0, 1],
        barrier_us=11,
        drained_us=16,
        observed_tokens=8,
        events=[
            dict(event="send", id=a, us=0),
            dict(event="send", id=b, us=1),
            dict(event="complete", id=a, us=4, status="accepted", tokens=3),
            dict(event="send", id=c, us=5),
            dict(event="complete", id=c, us=10, status="accepted", tokens=3),
            dict(event="cancel", id=b, us=12),
            dict(event="cancelled", id=b, us=15, status="ignored", tokens=2),
        ],
    )
    assert check_events(trace, 2, 4)[0]["replicas"] == 1
    with pytest.raises(ValueError, match="early"):
        check_events(trace, 2, 5)
    forged = copy.deepcopy(trace)
    forged["events"][-1].update(event="complete", status="accepted")
    with pytest.raises(ValueError, match="resolution"):
        check_events(forged, 2, 4)
    forged = copy.deepcopy(trace)
    forged["events"][2]["id"][0] = 2
    with pytest.raises(ValueError, match="Stale"):
        check_events(forged, 2, 4)
    forged = copy.deepcopy(trace)
    forged["events"].pop()
    with pytest.raises(ValueError, match="Undrained"):
        check_events(forged, 2, 4)


def test_worker_replacement_before_and_after_process_loss():
    from hedge.live_study import recovery_order

    lost = dict(id=[6, 0, 2, 0, 0], event="disconnect")
    sent = dict(id=[6, 0, 2, 1, 3], event="send")
    win = dict(id=[6, 0, 2, 1, 3], event="complete", status="accepted")
    assert recovery_order([lost, sent, win], 2) == "retry"
    assert recovery_order([sent, lost, win], 2) == "replica_inflight"
    assert recovery_order([sent, win, lost], 2) == "replica_finished"
    for inconsistent in ([sent, lost], [lost, win], [lost, sent, win, win]):
        with pytest.raises(ValueError):
            recovery_order(inconsistent, 2)


@pytest.mark.parametrize("b_time", [0, 3])
def test_oldest_first_replica_rule_and_overlapping_completions(b_time):
    a, b = [1, 0, 1, 0, 0], [1, 0, 0, 0, 1]
    copy_a = [1, 0, 1, 1, 2]
    trace = dict(
        version=1,
        group=0,
        mode="replica",
        planned=[0, 1],
        order=[1, 0],
        early=[1, 0],
        accepted=[0, 1],
        barrier_us=13,
        drained_us=15,
        observed_tokens=10,
        events=[
            dict(event="send", id=a, us=0),
            dict(event="send", id=b, us=b_time),
            dict(event="send", id=copy_a, us=8),
            dict(event="complete", id=copy_a, us=10, status="accepted", tokens=3),
            dict(event="complete", id=b, us=13, status="accepted", tokens=4),
            dict(event="complete", id=a, us=14, status="ignored", tokens=3),
        ],
    )
    assert check_events(trace, 3, 4)[0]["tokens"] == 10
    forged = copy.deepcopy(trace)
    forged["events"][2]["id"][2] = 0
    with pytest.raises(ValueError, match="older"):
        check_events(forged, 3, 4)
    forged = copy.deepcopy(trace)
    forged["events"][-1]["tokens"] += 1
    forged["observed_tokens"] += 1
    with pytest.raises(ValueError, match="different lengths"):
        check_events(forged, 3, 4)
    forged = copy.deepcopy(trace)
    forged["events"][-1].update(event="disconnect")
    with pytest.raises(ValueError, match="Unobserved"):
        check_events(forged, 3, 4)


def test_trace_comparison_accepts_physical_differences_rejects_state_change(capsys):
    import json
    from pathlib import Path

    from hedge.trace import _print_group, same_updates
    from hedge.wire import digest, unpack

    base = Path(__file__).resolve().parents[1] / "evidence/live"
    copy_run = unpack(base / "grid-101-replica.json.gz")
    serial = unpack(base / "grid-101-uniform.json.gz")
    assert same_updates(copy_run, serial)["steps"] == 32
    _print_group(copy_run, 7, 0)
    assert "disconnect" in capsys.readouterr().out
    with pytest.raises(ValueError, match="Step number"):
        _print_group(copy_run, 0, 0)
    with pytest.raises(ValueError, match="Prompt index"):
        _print_group(copy_run, 7, -1)
    with pytest.raises(ValueError, match="Different experiment"):
        same_updates(copy_run, unpack(base / "grid-102-uniform.json.gz"))
    # Keep the last trace entry and head mutually consistent, while changing
    # the declared state digest. A single trace cannot detect this by itself.
    last, head = json.loads(serial["steps"][-1]), json.loads(serial["head"])
    last["state_sha256"] = head["sha256"] = "0" * 64
    serial["steps"][-1] = json.dumps(last)
    head["trace"] = digest(serial["steps"][-1])
    serial["head"] = json.dumps(head)
    with pytest.raises(ValueError, match="Step 32: different state"):
        same_updates(copy_run, serial)
