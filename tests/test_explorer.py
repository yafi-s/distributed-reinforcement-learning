"""Cross-language tests against the actual 128 prompts in the offline report."""

import json
import shutil
import subprocess

import numpy as np
import pytest

from hedge.estimator import Rule, Selection, decide
from hedge.geometry import fixed
from scripts.pools import pools
from scripts.results import DATA, ROOT
from scripts.site import traces


def node(script, data):
    if not shutil.which("node"):
        pytest.skip("JavaScript engine not installed")
    result = subprocess.run(
        ["node", "-e", 'const R=require("./web/metrics.js");' + script],
        input=json.dumps(data),
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
    )
    return json.loads(result.stdout)


def test_recover_actual_example():
    groups = pools()
    row = groups["grid"][2]
    assert [row["answers"][i] for i in row["early"]] == ["E"] * 4
    assert row["row"] == 2050 and row["coin"] and sum(row["rewards"]) == 3
    assert sum(len(r) for r in groups.values()) == 128
    assert len(traces()) == 6


def test_js_schedule_equals_vectorized_learner():
    records = [row for rows in pools().values() for row in rows]
    results = node(
        """
        const pools=JSON.parse(require('fs').readFileSync(0,'utf8'));
        const choices=["race","uniform","audit","census"];
        console.log(JSON.stringify(pools.map(pool=>[
            R.identity(pool).error,
            choices.map(k=>R.estimate(pool,k)),
        ])));
        """,
        records,
    )
    y = np.asarray([row["rewards"] for row in records])
    lengths = np.asarray([row["lengths"] for row in records])

    def mask(field):
        return np.array([[i in row[field] for i in range(8)] for row in records])

    schedule = Selection(mask("early"), mask("plan"), np.array([row["coin"] for row in records]))
    assert max(err for err, _ in results) < 1e-12
    for j, name in enumerate(("race", "uniform", "audit", "census")):
        actual = [r[j] for _, r in results]
        policy = decide(y, lengths, schedule, Rule(name))
        np.testing.assert_allclose([v["weights"] for v in actual], policy.weights, atol=1e-14)
        np.testing.assert_array_equal([v["barrier"] for v in actual], policy.barrier)
        np.testing.assert_array_equal([v["tokens"] for v in actual], policy.work)
        np.testing.assert_array_equal(
            [[i in v["seen"] for i in range(8)] for v in actual], policy.observed
        )


def test_js_risk_calculator():
    from hedge.geometry import moments

    with np.load(DATA / "frozen/grid/101.npz", allow_pickle=False) as f:
        m, _ = moments(f["rewards"], f["early"], f["gram"], f["lengths"])
        total = {key: float(v.sum()) for key, v in m.items()}
    for p, beta in [(0.05, 0), (0.47, 0.87), (1, -0.2)]:
        actual = node(
            "console.log(JSON.stringify(R.risk(...JSON.parse(require('fs').readFileSync(0)))));",
            [total, p, beta],
        )
        expected = fixed(total, p=p, beta=beta)
        keys = ["race", "audit", "paired", "audit_span", "audit_work"]
        np.testing.assert_allclose(
            [actual[key] for key in ("race", "audit", "paired", "barrier", "work")],
            [expected[key + "_over_uniform"] for key in keys],
        )


def test_js_cutoff_counts_match_python_order_statistic_with_ties():
    from math import comb

    from hedge.race import integrate

    rng = np.random.default_rng(74)
    values = [
        [[0.5, 0.5]],
        [[0, 0], [0.0, 0.25], [0.75, 0.0]],
        [[1, 0]],
        [[0, 1]],
        *[rng.dirichlet(np.ones(20) * 0.25).reshape(10, 2).tolist() for _ in range(10)],
    ]
    results = node(
        """
        const rows=JSON.parse(require("fs").readFileSync(0,"utf8"));
        console.log(JSON.stringify(rows.map(joint=>Array.from({length:13},(_,i)=>R.population(joint,i+4)))));
        """,
        values,
    )
    for joint, entries in zip(values, results, strict=True):
        p = np.asarray(joint)
        for n, actual in enumerate(entries, 4):
            _, law = integrate(p, n, 4)
            np.testing.assert_allclose(actual["law"], law.sum(0), atol=1e-12)
            # Independently count active lanes before every decode step, including
            # work spent on losing tickets up to and including the fourth finish.
            work = delay = 0
            for f in np.r_[0, np.cumsum(p.sum(1))[:-1]]:
                for done in range(4):
                    mass = comb(n, done) * f**done * (1 - f) ** (n - done)
                    work += mass * (n - done)
                    delay += mass
            assert actual["work"] == pytest.approx(work)
            assert actual["barrier"] == pytest.approx(delay)


def test_offline_inference_routes_probabilities_and_partial_bounds():
    import torch

    from hedge.decode import sample
    from hedge.model import configure
    from hedge.records import load_policy
    from scripts.browser_model import portable
    from scripts.site import exhaustive

    configure(101)
    model = load_policy(ROOT / "examples/grid-101.npz").eval().double()
    bank = portable()
    records = pools()["grid"]
    # Include grids outside the training design and manually changed obstacles.
    edited = [
        [2] + [0] * 14 + [3],
        [2, 3] + [1] * 14,
        [2, 0, 1, 3] + [1] * 12,  # two-cell loop, unreachable goal
        [1, 2, 1, 1, 0, 0, 0, 0, 1, 0, 1, 3, 1, 0, 0, 0],
    ]
    prompts = [r["prompt"] for r in records] + edited
    measured = node(
        """
        const M = require("./web/model.js");
        const {bank,prompts} = JSON.parse(require("fs").readFileSync(0,"utf8"));
        const board = M.decoder(M.unpack(bank));
        const result = prompts.map((p,i) => {
            const tree = board(p), tape = bank.tapes[i % 64];
            const trial = tree.draw(tape);
            const route = trial.answers[0].slice(0,-1);
            const prefix = [...route].map(x=>"NESW".indexOf(x));
            const next = tree.predict(prefix);
            const steps = [1,4,8].map(b => {
                tree.expand(b);
                const r = tree.laws();
                const cdf = x => {
                    const law = R.population(x,8).law;
                    return [0,1,2,3].map(j=>R.sum(law.slice(0,j+1)));
                };
                return {lo:cdf(r.optimistic),hi:cdf(r.pessimistic),open:r.open,
                        paths:r.paths,remaining:r.remaining};
            });
            const repeat = tree.draw(tape);
            if(JSON.stringify(trial)!==JSON.stringify(repeat)) throw Error("Mutable cache");
            return {trial,next,prefix,steps};
        });
        console.log(JSON.stringify(result));
        """,
        dict(bank=bank, prompts=prompts),
    )
    truth = exhaustive()["grid"]
    for i, (p, row) in enumerate(zip(prompts, measured, strict=True)):
        trial = row["trial"]
        if i < len(records):
            expected = records[i]
            for key, value in trial.items():
                assert expected[key] == value, (i, key)
            # Reference uses the archived Python trajectory sums. The JavaScript
            # decoder runs at double precision, so allow for the archived dtype.
            from hedge.race import integrate

            _, law = integrate(np.array(truth[i]["joint"]), 8, 4)
            ref = np.cumsum(law.sum(axis=0))[:4]
            for step in row["steps"]:
                assert np.all(np.asarray(step["lo"]) <= ref + 1e-5)
                assert np.all(np.asarray(step["hi"]) >= ref - 1e-5)
        else:
            actual = sample(model, np.tile(p, (8, 1)), np.array(bank["tapes"][i % 64]["draws"]))
            np.testing.assert_array_equal(trial["rewards"], actual.rewards)
            assert trial["answers"] == [
                "".join("NESW"[j] for j in seq if j >= 0) for seq in actual.actions
            ]
        # Compare all four next-token probabilities after an arbitrary sampled prefix.
        tokens = torch.tensor([p + [4 + a for a in row["prefix"]]])
        with torch.inference_mode():
            hidden, _ = model.hidden(tokens)
            predicted = model.output(hidden[0, -1]).softmax(-1).numpy()
        np.testing.assert_allclose(row["next"], predicted, atol=2e-12, rtol=0)
        prev = dict(lo=[0] * 4, hi=[1] * 4, remaining=1)
        for step in row["steps"]:
            assert step["remaining"] <= prev["remaining"] + 1e-12
            assert np.all(np.array(step["lo"]) >= np.array(prev["lo"]) - 1e-12)
            assert np.all(np.array(step["hi"]) <= np.array(prev["hi"]) + 1e-12)
            prev = step
    assert measured[-3]["steps"][0]["paths"] == 4
    loop = measured[-2]["steps"][-1]
    assert (loop["open"], loop["paths"], loop["remaining"]) == (0, 31, 0)
    np.testing.assert_allclose(loop["lo"], 1, atol=1e-12)
    np.testing.assert_allclose(loop["hi"], 1, atol=1e-12)
