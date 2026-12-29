"""Model-free checks for every on-policy update and evaluation shard.

The estimator uses tables of binary counts. This checker instead enumerates
the 70 four-ticket subsets and averages their actual score coefficients.
"""

from __future__ import annotations

import itertools
import re
from pathlib import Path

import numpy as np

from ..wire import check, read, sha
from . import archive, data, design


def valid_hashes(values):
    return all(isinstance(x, str) and re.fullmatch("[a-f0-9]{64}", x) for x in values)


def outcomes(lengths, flags, limit):
    check(
        lengths.dtype == flags.dtype == np.uint8 and lengths.shape == flags.shape,
        "Invalid outcome layout",
    )
    check(
        ((lengths >= 1) & (lengths <= limit)).all() and (flags < 64).all(),
        "Bad action counts or bits",
    )
    hit, text, cut, special, empty, first = [
        (flags & b) > 0
        for b in (
            design.HIT,
            design.TEXT,
            design.CAPPED,
            design.SPECIAL,
            design.EMPTY,
            design.FIRST,
        )
    ]
    check(
        np.array_equal(hit, text & ~(cut | special | empty)) and not (first & ~hit).any(),
        "Inconsistent verifier labels",
    )
    check(
        not (cut & (lengths != limit)).any() and not ((lengths == 1) & ~cut & ~empty).any(),
        "Inconsistent termination",
    )


def random_masks(lengths, seed, arm):
    """Rebuild the streams and rank each slot by counting predecessors."""
    steps, batch, n = lengths.shape
    planned = np.empty_like(lengths, dtype=bool)
    early = np.empty_like(planned)
    coin = np.empty((steps, batch), dtype=bool)
    ids = np.broadcast_to(np.arange(n), (batch, n))
    clock = lengths.astype(np.int64)
    for j in range(steps):
        if arm == "permuted":
            clock[j] = np.random.default_rng([7403, seed, j]).permuted(clock[j], axis=1)
        rng = np.random.default_rng([7404, seed, j])
        keys = clock[j] * n + rng.permuted(ids, axis=1)
        early[j] = (keys[:, :, None] < keys[:, None, :]).sum(1) < 4
        planned[j] = rng.permuted(ids, axis=1) < 4
        coin[j] = rng.random(batch) < 0.5
    return early.reshape(-1, n), planned.reshape(-1, n), coin.ravel()


def direct(y, mask):
    """Standardize rewards on arbitrary four-subsets without using binary tables."""
    mu = (y * mask).sum(-1, keepdims=True) / 4.0
    centered = (y - mu) * mask
    sd = np.sqrt(np.square(centered).sum(-1, keepdims=True) / 4.0)
    return centered / (4 * np.where(sd > 0, sd, 1.0))


def enumerate_rule(arm, early, planned, coin, rewards):
    if arm == "uniform":
        return planned, direct(rewards, planned)
    fast = direct(rewards, early)
    if arm in ("race", "permuted"):
        return early, fast
    check(arm in ("audit", "census"), "Unknown rule")
    sets = np.zeros((70, 8), dtype=bool)
    for i, subset in enumerate(itertools.combinations(range(8), 4)):
        sets[i, list(subset)] = True
    options = direct(rewards[:, None, :], sets)
    if arm == "census":
        return np.ones_like(early), options.mean(1)
    matches = ((sets == planned[:, None, :]) | early[:, None, :]).all(2)
    rb = (options * matches[:, :, None]).sum(1) / matches.sum(1, keepdims=True)
    resolved = early | (planned & coin[:, None])
    return resolved, 0.5 * fast + 2.0 * coin[:, None] * (rb - 0.5 * fast)


def replay(arrays, seed, arm, cfg):
    length = arrays["lengths"]
    s, b, n = length.shape
    check((s, b, n) == (cfg["updates"], cfg["batch"], 8), "Incorrect trial dimensions")
    live = cfg.get("collector") == "stream"
    if live:
        check(arm in ("uniform", "race", "audit"), "Unknown live rule")
        y, bits = arrays["rewards"], arrays["finished"]
        check(
            y.dtype == np.int8
            and y.shape == length.shape
            and np.isin(y, (-1, 0, 1)).all()
            and length.dtype == np.uint8
            and (length <= cfg["limit"]).all()
            and bits.dtype == np.uint8
            and bits.shape == (s, b),
            "Bad live outcome layout",
        )
        done = np.unpackbits(bits[:, :, None], axis=2, bitorder="little").astype(bool)
        check(
            not ((done & (length == 0)) | (~done & (length == cfg["limit"]))).any()
            and not ((y >= 0) & ~done).any()
            and not ((length == 0) & (arrays["logp"] != 0)).any(),
            "Impossible completion",
        )
        # A canceled candidate would finish strictly after this cutoff.
        # Only relative order through the cutoff enters the policy.
        durations = np.where(done, length.astype(np.int64), cfg["limit"] + 1)
        rewards = (y == 1).astype(float)
    else:
        flags = arrays["flags"]
        outcomes(length, flags, cfg["limit"])
        durations = length
        rewards = (flags & design.HIT).astype(float)
    for key in ("norm", "loss", "nodes", "model", "actions"):
        check(arrays[key].shape == (s,), "Invalid per-step record")
    for key in ("observed", "barrier", "work"):
        check(arrays[key].shape == (s, b), "Invalid scheduler record")
    for key in ("logp", "coefficients"):
        check(
            arrays[key].shape == length.shape and np.isfinite(arrays[key]).all(),
            "Invalid loss inputs",
        )
    check(valid_hashes(arrays["actions"]) and valid_hashes(arrays["model"]), "Invalid state hash")
    check(
        (arrays["logp"] <= 0).all()
        and np.isfinite(arrays["norm"]).all()
        and (arrays["norm"] >= 0).all(),
        "Bad score or gradient norm",
    )
    check(
        (
            (length.max(-1).sum(1) <= arrays["nodes"]) & (arrays["nodes"] <= length.sum((1, 2)))
        ).all(),
        "Invalid prefix node count",
    )
    early, planned, coin = random_masks(durations, seed, arm)
    mask, weights = enumerate_rule(arm, early, planned, coin, rewards.reshape(-1, n))
    if live:
        check(
            np.array_equal(mask, y.reshape(-1, n) >= 0),
            "Hidden reward exposed or required label missing",
        )
    bits = np.packbits(mask, axis=-1, bitorder="little").reshape(s, b)
    check(np.array_equal(bits, arrays["observed"]), "Changed scheduling decision")
    a = arrays["coefficients"]
    check(
        np.allclose(weights, a.reshape(-1, n), atol=3e-8, rtol=1e-7)
        and not a.reshape(-1, n)[~mask].any(),
        "Incorrect score coefficients",
    )
    product = -arrays["logp"].astype(float) * a / b
    loss = product.sum((1, 2))
    tol = 1e-6 * (1.0 + np.abs(product).sum((1, 2)))
    check((np.abs(loss - arrays["loss"]) <= tol).all(), "Surrogate loss mismatch")
    if arm == "permuted":
        check(
            (arrays["work"] == -1).all() and (arrays["barrier"] == -1).all(),
            "Permutation has no work endpoint",
        )
        return None
    ticks = durations.reshape(-1, n).astype(np.int64)
    deadline = (ticks * early).max(1, keepdims=True) if arm != "uniform" else 0
    spent = np.where(mask, ticks, np.minimum(ticks, deadline))
    if live:
        check(np.array_equal(spent, length.reshape(-1, n)), "Unnecessary or missing live action")
    check(np.array_equal(spent.sum(1), arrays["work"].ravel()), "Missing losing prefixes")
    check(np.array_equal(spent.max(1), arrays["barrier"].ravel()), "Bad barriers")
    cumulative = np.cumsum(arrays["work"].sum(1))
    return int(np.searchsorted(cumulative, cfg["work_cap"], side="right"))


def training(folder: Path, cfg, bank, with_weights=False):
    records, models = {}, {}
    for seed in cfg["seeds"]:
        first = []
        for arm in cfg["arms"]:
            meta = archive.get_fit(folder, cfg, seed, arm, with_weights)
            arrays = archive.arrays(folder / "train" / f"{seed}-{arm}.npz")
            check(
                meta["bank"] == archive.ident(bank) and meta["parameters"] == 163840,
                "Fit provenance differs",
            )
            check(valid_hashes([meta["start"], meta["questions"]]), "Invalid fit digest")
            step = replay(arrays, seed, arm, cfg)
            for _, budget in archive.endpoints([arm]):
                endpoint = meta["checkpoints"][budget]
                i = cfg["updates"] if budget == "steps" else step
                expected = arrays["model"][i - 1] if i else meta["start"]
                check(
                    endpoint["step"] == i
                    and endpoint["model"] == expected
                    and valid_hashes([endpoint["sha256"]]),
                    "Wrong endpoint for budget",
                )
                models[archive.key(seed, arm, budget)] = endpoint
            shared = (meta["questions"], meta["start"])
            if cfg.get("collector") != "stream":
                shared += (
                    arrays["actions"][0],
                    *(arrays[k][0].tobytes() for k in ("flags", "lengths", "logp")),
                )
            first.append(shared)
            records[seed, arm] = arrays
        check(len(set(first)) == 1, "First draw differs across paired arms")
    return records, models


def validate_panel(panel, cfg, index):
    main, regular, adversarial = [panel[k] for k in ("main", "regular", "adversarial")]
    count = len(panel["question"])
    check(
        len(main) == cfg["eval_examples"] and len(np.unique(main)) == len(main),
        "Primary enrollment changed",
    )
    check(
        len(regular) == len(adversarial) and len(np.unique(regular)) == len(regular),
        "Pair count mismatch",
    )
    check(
        set(regular) <= set(main)
        and not set(adversarial) & set(main)
        and set(main) | set(adversarial) == set(range(count)),
        "Unexpected enrollment",
    )
    check(
        len(set(panel["question"])) == count
        and len(np.unique(panel["passage"][regular])) == len(regular),
        "Duplicate question or matched passage",
    )
    for k in ("title", "passage"):
        check(
            np.array_equal(panel[k][regular], panel[k][adversarial]),
            "Mismatched article or passage",
        )
    if cfg["eval_split"] == "squad":
        check(
            len(regular) == 391
            and len(np.unique(panel["title"][main])) == 48
            and len(np.unique(panel["title"][regular])) == 21,
            "Incomplete article coverage",
        )
    check(
        ((panel["tokens"] <= data.LIMIT) & (panel["tokens"] > 0)).all()
        and (panel["references"] >= 1).all(),
        "Bad panel metadata",
    )
    import hashlib

    digest = hashlib.sha256(
        b"".join(bytes.fromhex(q.decode()) for q in panel["question"])
    ).hexdigest()
    check(digest == index["questions"], "Evaluation IDs out of order")


def roster(folder, cfg, bank, models):
    """Bind the trained endpoints to the question panel without loading any predictions."""
    directory = folder / "eval"
    index = read(directory / "index.json")
    check(
        index["config"] == archive.ident(cfg) and index["bank"] == archive.ident(bank),
        "Wrong study or question bank",
    )
    check(
        index["models"] == models and index["order"] == [*archive.frozen(cfg), *models],
        "Unexpected model roster",
    )
    check(index["panel"] == sha(directory / "panel.npz"), "Evaluation cohort changed")
    panel = archive.arrays(directory / "panel.npz")
    validate_panel(panel, cfg, index)
    count = len(panel["question"])
    b = cfg["eval_batch"]
    check(index["shards"] == (count + b - 1) // b, "Missing evaluation shards")
    return index, panel


def evaluation(folder, cfg, bank, models):
    directory = folder / "eval"
    index, panel = roster(folder, cfg, bank, models)
    count = len(panel["question"])
    b = cfg["eval_batch"]
    shards = []
    parts = archive.shards(cfg, index["shards"])
    for part in parts:
        path = directory / f"{part:04d}.npz"
        n = min(b, count - part * b)
        check(
            read(path.with_suffix(".json"))
            == dict(count=n, design=archive.ident(index), number=part, sha256=sha(path)),
            "Corrupt evaluation shard",
        )
        arrays = archive.arrays(path)
        length, flags, f1 = arrays["lengths"], arrays["flags"], arrays["f1"]
        check(
            length.shape == f1.shape == (len(index["order"]), n, 1 + cfg["eval_samples"]),
            "Wrong shard shape",
        )
        outcomes(length, flags, cfg["limit"])
        group = arrays["representative"]
        check(
            group.dtype == np.uint8
            and group.shape == length.shape
            and (group <= np.arange(length.shape[-1])).all(),
            "Invalid identity classes",
        )
        for value in (group, flags, length, f1):
            check(
                np.array_equal(value, np.take_along_axis(value, group, axis=-1)),
                "Identical answers disagree",
            )
        check(
            ((f1 >= 0) & (f1 <= 1)).all() and (f1[(flags & design.HIT) > 0] == 1).all(),
            "Invalid F1 scores",
        )
        check(
            valid_hashes(arrays["actions"])
            and arrays["nodes"].shape == arrays["actions"].shape == (len(index["order"]),),
            "Invalid evaluation receipts",
        )
        check(
            (
                (length.max(-1).sum(1) <= arrays["nodes"]) & (arrays["nodes"] <= length.sum((1, 2)))
            ).all(),
            "Invalid evaluation prefix count",
        )
        shards.append(arrays)
    data_arrays = {
        k: np.concatenate([part[k] for part in shards], axis=1)
        for k in ("flags", "lengths", "f1", "representative")
    }
    data_arrays["nodes"] = np.stack([part["nodes"] for part in shards]).sum(0)
    if len(parts) != index["shards"]:
        ids = np.flatnonzero(np.isin(np.arange(count) // b, parts))
        panel = restrict(panel, ids)
    single = data_arrays["flags"][:, panel["references"] == 1]
    check(
        np.array_equal(single & design.HIT > 0, single & design.FIRST > 0),
        "First-reference label differs for single-answer item",
    )
    return index, panel, data_arrays


def restrict(panel, ids):
    """Reindex whole evaluation batches, keeping only pairs with both members."""
    lookup = np.full(len(panel["question"]), -1, dtype=np.int32)
    lookup[ids] = np.arange(len(ids), dtype=np.int32)
    check(len(np.unique(ids)) == len(ids), "Repeated question")
    main, regular, adv = (lookup[panel[k]] for k in ("main", "regular", "adversarial"))
    pairs = (regular >= 0) & (adv >= 0)
    return dict(
        main=main[main >= 0],
        regular=regular[pairs],
        adversarial=adv[pairs],
        **{
            k: panel[k][ids]
            for k in ("question", "title", "passage", "short", "references", "tokens")
        },
    )
