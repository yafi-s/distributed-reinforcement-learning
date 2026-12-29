"""Recover all 128 supervised seed-101 examples for the offline group explorer."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from examples.inspect_group import describe
from hedge.estimator import Rule, choose
from hedge.wire import check, dump, read, sha

from .results import DATA, ROOT, TASKS


def collect(root, task, data=DATA):
    from hedge.decode import sample
    from hedge.model import configure
    from hedge.records import load_policy
    from hedge.tasks import load

    configure(101)
    cfg = read(root / "study.json")
    warm = cfg["tasks"][task]["warm"]
    start = root / task / "101" / "warm" / f"step-{warm}.npz"
    model = load_policy(start).eval()
    dataset = load(root / "data", model.task, "valid")
    rng = np.random.default_rng([101, 31000])
    rows = []
    with np.load(data / "frozen" / task / "101.npz", allow_pickle=False) as f:
        check(str(f["sha256"]) == sha(start), "Wrong start policy")
        for i, prompt in enumerate(dataset.prompts[2048:2112]):
            x = np.repeat(prompt[None], 8, axis=0)
            batch = sample(model, x, rng.random((8, model.task.horizon)))
            sel = choose(batch.lengths[None], Rule("race"), rng)
            for key, actual in (
                ("rewards", batch.rewards),
                ("lengths", batch.lengths),
                ("early", sel.early[0]),
            ):
                check(np.array_equal(f[key][i], actual), f"Different {key} in recovered pool")
            actions = [a[:n].tolist() for a, n in zip(batch.actions, batch.lengths, strict=True)]
            rows.append(
                dict(
                    row=2048 + i,
                    prompt=prompt.tolist(),
                    actions=actions,
                    plan=np.flatnonzero(sel.planned[0]).tolist(),
                    coin=bool(sel.audit[0]),
                )
            )
    check(len(rows) == 64, "Incomplete seed")
    return rows


def pools(data=DATA):
    """Validate numerical source arrays and render the episodes without a model."""
    from hedge.tasks import task_for

    records = read(data / "examples.json")
    for task in TASKS:
        env = task_for(task)
        rows = records[task]
        check([v["row"] for v in rows] == list(range(2048, 2112)), "Incomplete bank")
        rng = np.random.default_rng([101, 31000])
        with np.load(data / "frozen" / task / "101.npz", allow_pickle=False) as f:
            for i, row in enumerate(rows):
                rng.random((8, env.horizon))
                lengths = np.asarray(list(map(len, row["actions"])))
                check(np.array_equal(lengths, f["lengths"][i]), "Wrong lengths")
                sel = choose(lengths[None], Rule("race"), rng)
                check(np.array_equal(f["early"][i], sel.early[0]), "Different early set")
                check(np.flatnonzero(sel.planned[0]).tolist() == row["plan"], "Different plan")
                check(bool(sel.audit[0]) == row["coin"], "Different coin")
                row["early"] = np.flatnonzero(sel.early[0]).tolist()
                row["answers"] = []
                row["rewards"] = f["rewards"][i].tolist()
                p = np.array(row["prompt"])[None]
                check(p.shape == (1, env.prompt_size), "Wrong prompt")
                for slot, actions in enumerate(row["actions"]):
                    state = env.initial(p)
                    for j, action in enumerate(actions):
                        check(
                            0 <= action < env.actions and env.legal[state[0, 0], action], "Action"
                        )
                        done, won = env.advance(p, state, np.array([action]), j)
                        check(bool(done[0]) == (j + 1 == len(actions)), "Wrong stop")
                    check(int(won[0]) == row["rewards"][slot], "The verifier disagreed")
                    row["answers"].append(describe(task, row["prompt"], actions))
                row["lengths"] = lengths.tolist()
                del row["actions"]
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "runs/main")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--generate", action="store_true")
    opts = parser.parse_args()
    if opts.generate:
        dump(opts.data / "examples.json", {t: collect(opts.root, t, opts.data) for t in TASKS})
    groups = pools(opts.data)
    for task, rows in groups.items():
        print(f"{task}   {len(rows)} replayed prompts")
