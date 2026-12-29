import itertools

import pytest
from hedge._switch import Group, Mode, Status, Ticket
from hypothesis import given, settings
from hypothesis import strategies as st


def test_duplicate_replica_waits_for_drain():
    g = Group(5, 12, Mode.replica, [0, 2], [1, 0, 2], 20)
    a = g.assign(0, 1)
    b = g.assign(1, 2)
    assert g.assign(2, 20) is None
    assert g.next_hedge() == 21
    c = g.assign(2, 21)
    assert (a.slot, b.slot, c.slot) == (0, 2, 0)
    assert g.assign(3, 100) is None
    assert g.resolve(c, [7]) == Status.accepted
    assert g.resolve(c, [7]) == Status.duplicate
    assert g.resolve(b, [4]) == Status.accepted
    assert g.done and not g.drained
    assert [t.worker for t in g.cancel()] == [0]
    assert g.resolve(a, [7]) == Status.ignored
    assert g.drained


def test_conflict_fails_closed():
    g = Group(0, 0, Mode.replica, [0], [0, 1], 0)
    a = g.assign(0, 0)
    b = g.assign(1, 0)
    assert g.resolve(a, [1]) == Status.accepted
    assert g.resolve(b, [2]) == Status.conflict
    assert g.impossible and not g.done


def test_retirement_and_retry_bound():
    g = Group(99, 12, Mode.uniform, [0], [0], 3, max_attempts=2)
    a = g.assign(0, 0)
    assert g.resolve(Ticket(100, 12, 0, 0, 0), [1]) == Status.stale
    assert g.resolve(Ticket(99, 13, 0, 0, 0), [1]) == Status.stale
    assert g.resolve(Ticket(99, 12, 0, 0, 1), [1]) == Status.unknown
    assert g.resolve(Ticket(99, 12, 0, 1, 0), [1]) == Status.unknown
    with pytest.raises(RuntimeError):
        g.assign(0, 4)
    with pytest.raises(ValueError):
        g.assign(1, 3)
    assert g.resolve(a, None) == Status.failed
    b = g.assign(0, 5)
    assert b.attempt == 1
    assert g.resolve(a, [2]) == Status.duplicate
    assert not g.drained
    assert g.resolve(b, None) == Status.failed
    assert g.drained and g.impossible and g.assign(2, 7) is None


@pytest.mark.parametrize(
    "plan,order", [([], [0]), ([0, 0], [0, 1]), ([2], [0, 1]), ([0], [0, 0]), ([0], [1])]
)
def test_invalid(plan, order):
    with pytest.raises(ValueError):
        Group(0, 0, Mode.audit, plan, order, 1)


def test_every_order_and_planned_subset():
    for plan in itertools.combinations(range(5), 2):
        for order in itertools.permutations(range(5)):
            g = Group(1, 3, Mode.audit, list(plan), list(range(5)), 0)
            tickets = [g.assign(i, 0) for i in range(5)]
            seen = set()
            for i in order:
                if g.resolve(tickets[i], [i]) == Status.accepted:
                    seen.add(i)
            assert g.done and g.drained
            assert set(g.early) == set(order[:2])
            assert seen == set(plan) | set(order[:2])


@given(
    st.integers(min_value=0, max_value=2**31 - 1),
    st.sampled_from(["uniform", "replica", "race", "audit"]),
)
@settings(max_examples=500, deadline=None)
def test_random_fault_schedules(seed, mode):
    import random

    rng = random.Random(seed)
    n = rng.randrange(2, 15)
    k = rng.randint(1, n)
    plan = rng.sample(range(n), k)
    g = Group(11, 111, getattr(Mode, mode), plan, rng.sample(range(n), n), 1, 4, rng.randint(1, k))
    alive = {}
    retired = []
    successes = []
    workers = rng.randint(1, 8)
    for t in range(n * 4 + 1):
        if g.impossible:
            break
        for i in range(workers):
            if i not in alive:
                job = g.assign(i, t)
                if job is not None:
                    alive[i] = job
        if not alive:
            assert g.done
            break
        # Randomly deliver or drop cancellation requests.
        cancelling = {a.worker for a in g.cancel()}
        i = rng.choice(list(alive))
        a = alive.pop(i)
        drop = rng.random() < (0.7 if i in cancelling else 0.25)
        status = g.resolve(a, None if drop else [a.slot])
        if status == Status.accepted:
            assert not drop and a.slot not in successes
            successes.append(a.slot)
        elif status == Status.failed:
            assert drop
        else:
            assert status == Status.ignored
        retired.append(a)
        old = rng.choice(retired)
        assert g.resolve(old, [old.slot]) == Status.duplicate
    if not g.impossible:
        assert g.done and g.drained
        expected = set(plan) if mode in {"uniform", "replica"} else set(successes[:k])
        if mode == "audit":
            expected.update(plan)
        assert set(successes) == expected
        assert g.early == successes[:k]
