"""Pure NumPy definitions shared by trial generation and offline checks."""

from __future__ import annotations

import numpy as np

from ..estimator import Rule, choose, decide

HIT = 1
TEXT = 2
CAPPED = 4
SPECIAL = 8
EMPTY = 16
FIRST = 32


def codes(grades):
    return sum(
        bit * a.astype(np.uint8)
        for bit, a in [
            (HIT, grades.reward),
            (TEXT, grades.text_em),
            (CAPPED, grades.truncated),
            (SPECIAL, grades.special),
            (EMPTY, grades.empty),
            (FIRST, grades.first),
        ]
    )


def roll(seed, step, cfg):
    return np.random.default_rng([7402, seed, step]).random(
        (cfg["batch"], cfg["tickets"], cfg["limit"])
    )


def decision(seed, step, arm, lengths, reward):
    """Permutation is a negative control, never a cost estimate."""
    rule = Rule("race" if arm == "permuted" else arm)
    clock = np.asarray(lengths, dtype=np.int64)
    if arm == "permuted":
        clock = np.random.default_rng([7403, seed, step]).permuted(clock, axis=1)
    selection = choose(clock, rule, np.random.default_rng([7404, seed, step]))
    return decide(reward, clock, selection, rule)


def same_answer(tokens):
    """Index each sequence by its first identical ticket on the same question."""
    identical = (tokens[:, :, None, :] == tokens[:, None, :, :]).all(-1)
    return np.argmax(identical, axis=2).astype(np.uint8)
