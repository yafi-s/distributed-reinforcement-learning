"""Regenerate the opening example, integrate its law and try one local update.

Reads the small policy bundled with the source. Nothing is trained on disk.
This intentionally selected validation prompt is for diagnosis only.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from hedge.decode import sample
from hedge.estimator import Rule, choose
from hedge.model import configure
from hedge.records import load_policy
from hedge.train import optimizer, update
from hedge.tree import enumerate_paths, population
from hedge.wire import check, read, sha

from .inspect_group import SCHEDULES, print_table, report

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "examples/grid-101.npz"


def recorded(model):
    """Recreate the saved draws with the *original* validation random stream."""
    rows = read(ROOT / "evidence/examples.json")["grid"]
    rng = np.random.default_rng([101, 31000])
    for row in rows[:3]:
        tape = rng.random((8, model.task.horizon))
        lengths = np.array([list(map(len, row["actions"]))])
        if row["row"] == 2050:
            prompt = np.asarray(row["prompt"])
            x = np.tile(prompt, (8, 1))
            pool = sample(model, x, tape)
            observed = [a[:n].tolist() for a, n in zip(pool.actions, pool.lengths, strict=True)]
            check(observed == row["actions"], "Model sampling differed from the archived example")
            plan = choose(pool.lengths[None], Rule("audit"), rng)
            check(
                np.flatnonzero(plan.planned[0]).tolist() == row["plan"]
                and bool(plan.audit[0]) == row["coin"],
                "Different plan",
            )
            return x, pool, report("grid", row["prompt"], pool, plan, 101, 0.5, 0.5)
        choose(lengths, Rule("race"), rng)
    raise ValueError("Missing opening maze")


@torch.no_grad()
def success(model, prompt, tree):
    """Direct sum of the probabilities of the 71 successful terminal paths."""
    wins = tree.rewards == 1
    tokens = torch.as_tensor(tree.actions[wins], dtype=torch.long)
    legal = torch.as_tensor(tree.legal[wins], dtype=torch.long)
    prompts = torch.as_tensor(prompt).expand(len(tokens), -1)
    logits = model.logits(prompts, tokens, legal)
    logp = torch.log_softmax(logits.double(), dim=-1)
    chosen = logp.gather(-1, tokens.clamp_min(0)[..., None])[..., 0]
    return float(chosen.masked_fill(tokens == -1, 0).sum(1).exp().sum())


def simulate():
    configure(101)
    with np.load(ROOT / "evidence/frozen/grid/101.npz", allow_pickle=False) as f:
        check(sha(WEIGHTS) == str(f["sha256"]), "Wrong grid checkpoint")
        gram = f["gram"][2]
    model = load_policy(WEIGHTS).eval()
    x, pool, observed = recorded(model)
    tree = enumerate_paths(model.task, x[0])
    row, _ = population(model, x[0], tree=tree)
    base = success(model, x[0], tree)
    check(abs(base - row["joint"][:, 1].sum()) < 1e-5, "Two path calculations disagreed")
    fast = row["law"].sum(axis=0)
    lr = read(ROOT / "configs/main.json")["tasks"]["grid"]["lr"]
    results = {}
    for arm in SCHEDULES:
        clone = copy.deepcopy(model)
        opt = optimizer(clone, lr)
        weights = np.asarray(observed["policies"][arm]["weights"])
        norm = update(clone, opt, x, pool, weights[None])
        expected = np.sqrt(max(0.0, weights @ gram @ weights))
        check(abs(norm - expected) < 1e-5 * (1 + expected), "Gradient norm did not replay")
        results[arm] = dict(norm=norm, success=success(clone, x[0], tree))
    check(results["race"] == dict(norm=0.0, success=base), "Unexpected change on zero gradient")
    return dict(
        observed=observed,
        paths=len(tree.rewards),
        winners=int(tree.rewards.sum()),
        success=base,
        uniform_all_failed=(1 - base) ** 4,
        race_all_failed=float(fast[0]),
        race_mixed=float(fast[1:-1].sum()),
        uniform_mixed=1 - (1 - base) ** 4 - base**4,
        projection=float(row["gram"][0, 1] / row["gram"][0, 0]),
        lr=lr,
        step=results,
    )


def show(result):
    print("Grid validation row 2,050  /  Supervised Transformer  /  300 updates\n")
    print_table(result["observed"])
    print("\nWhat happens over every possible draw on this maze?")
    print(f"{result['winners']:,} of {result['paths']:,} terminal paths reach the goal.")
    print(
        f"Weighted by the model, a single draw succeeds with probability {result['success']:.3%}."
    )
    print("\nProbability                           Preselect       Race")
    for label, metric in (("All four fail", "all_failed"), ("Mixed rewards", "mixed")):
        print(f"{label:36}{result['uniform_' + metric]:11.2%}{result['race_' + metric]:11.2%}")
    print(f"\nProjection of mean Race onto mean Preselect    {result['projection']:.4f}")
    print("The projection equals one for identical mean gradients.")
    print(f"\nOne independent AdamW step per rule, learning rate {result['lr']}.")
    print("Each copy starts at the same weights and sees one recorded group.")
    print("\nRule         Gradient norm    Success before     Success after")
    labels = {"uniform": "Preselect", "race": "Race", "audit": "Audit", "census": "Census"}
    for arm in SCHEDULES:
        v = result["step"][arm]
        print(f"{labels[arm]:12}{v['norm']:14.4f}{result['success']:18.3%}{v['success']:18.3%}")
    print("\nThis is a selected example. All probabilities refer to this maze alone.")
    print("The copies are discarded. No evaluation checkpoint was changed.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--json", action="store_true")
    args = cli.parse_args()
    data = simulate()
    receipt = read(ROOT / "evidence/maze.json")
    for name in ("success", "projection", "race_all_failed", "race_mixed"):
        np.testing.assert_allclose(data[name], receipt[name], rtol=2e-4, atol=1e-6)
    for arm in SCHEDULES:
        for key in ("norm", "success"):
            np.testing.assert_allclose(
                data["step"][arm][key], receipt["step"][arm][key], rtol=2e-4, atol=1e-6
            )
    if args.json:
        print(json.dumps(data, indent=2, allow_nan=False))
    else:
        show(data)
