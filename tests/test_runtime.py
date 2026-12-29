from dataclasses import replace

import numpy as np
import pytest
import torch

from hedge.decode import sample
from hedge.estimator import Rule
from hedge.model import Policy, Shape, configure
from hedge.runtime import Fault, LocalPool, Request
from hedge.tasks import Arithmetic


def test_process_kill_hedge_and_real_cancellation():
    configure(55)
    model = Policy(Arithmetic(), Shape(32, 2, 2))
    rule = Rule("uniform", 2, 3)
    x = np.array([2, 4, 5, 7, 9, 20])
    req = Request.generate(model, x, 8, 0, 0, rule)
    slow, kill = sorted(req.planned, key=req.order.index)
    with LocalPool(model, 3) as pool:
        a = pool.collect(req, rule)
        b = pool.collect(
            replace(req, group=1),
            rule,
            replica=True,
            hedge_us=1000,
            fault=Fault(2000000, slow, duplicate=True, stale=True),
        )
        c = pool.collect(replace(req, group=2), rule, fault=Fault(2_000_000, kill, kill_slot=kill))
        np.testing.assert_array_equal(b.completed.actions, a.completed.actions)
        np.testing.assert_array_equal(c.completed.actions, a.completed.actions)
        assert any(e["event"] == "cancelled" for e in b.record["events"])
        assert any(e["event"] == "disconnect" for e in c.record["events"])
        # Publish real parameter changes and check worker scores against the
        # learner's decoder, including on the newly spawned replacement.
        with torch.no_grad():
            model.output[-1].weight.mul_(-10)
        pool.publish(1)
        with pytest.raises(ValueError):
            pool.collect(req, rule)
        for group in range(3, 10):
            r = Rule("audit", 3, 6)
            q = Request.generate(model, x, 8, 1, group, r)
            y = pool.collect(q, r)
            want = sample(model, np.repeat(x[None], len(y.slots), axis=0), q.tape[y.slots])
            np.testing.assert_array_equal(y.completed.actions, want.actions)
            assert y.record["observed_tokens"] >= y.completed.lengths.sum()
            assert abs(y.weights.sum()) < 1e-12
            assert set(y.record["early"]).issubset(y.slots)
            if q.audit:
                assert set(q.planned).issubset(y.slots)
