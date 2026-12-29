"""Gradient coefficients for binary, group-standardized on-policy rewards.

A row of weights multiplies per-sequence sums of log probabilities. Positive
weights encourage the sampled sequence. This module does not need PyTorch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

RULES = ("uniform", "race", "audit", "paired", "census", "mixture")


@dataclass(frozen=True)
class Rule:
    name: str
    k: int = 4
    n: int = 8
    p: float = 0.5
    beta: float = 0.5

    def __post_init__(self):
        if self.name not in RULES or not 2 <= self.k <= self.n:
            raise ValueError("Unknown estimator or invalid group size")
        if not 0 < self.p <= 1 or not math.isfinite(self.beta):
            raise ValueError("Continuation probability must be positive and beta finite")


@dataclass
class Selection:
    early: np.ndarray  # first k, after breaking ties independently
    planned: np.ndarray  # k tickets drawn uniformly before sampling
    audit: np.ndarray  # one independent Bernoulli per prompt


@dataclass
class Decision:
    weights: np.ndarray
    observed: np.ndarray  # complete sequences needed for this rule
    work: np.ndarray  # per-prompt cost, including cancelled prefixes
    barrier: np.ndarray  # per-prompt time under one token per active lane per step


def _check_lengths(lengths: np.ndarray, rule: Rule) -> None:
    if (
        lengths.ndim != 2
        or lengths.shape[1] != rule.n
        or lengths.dtype.kind not in "fiu"
        or not np.isfinite(lengths).all()
        or np.any(lengths < 1)
    ):
        raise ValueError("Expected finite real lengths >= 1 of shape [prompts,n]")


def choose(lengths: np.ndarray, rule: Rule, rng: np.random.Generator) -> Selection:
    """Separate random permutations for the draw and for breaking simultaneous ties."""
    _check_lengths(lengths, rule)
    ids = np.broadcast_to(np.arange(rule.n), lengths.shape)
    tie = rng.permuted(ids, axis=1)
    # A packed key can overflow or reorder distinct fractional durations.
    early = np.lexsort((tie, lengths), axis=1).argsort(axis=1) < rule.k
    planned = rng.permuted(ids, axis=1) < rule.k
    audit = rng.random(len(lengths)) < rule.p
    return Selection(early, planned, audit)


def _pair(k: int, wins: int) -> tuple[float, float]:
    """Positive and negative per-ticket scores divided by group size."""
    if wins == 0 or wins == k:
        return 0.0, 0.0
    return math.sqrt((k - wins) / wins) / k, -math.sqrt(wins / (k - wins)) / k


def _integrate(pool: int, good: int, slots: int, fixed: int, wins: int) -> np.ndarray:
    """Expected coefficients after averaging over a uniform subset of the pool.

    Take 'slots' from the pool and all 'fixed' other tickets. Only the number
    of successes drawn from the pool matters for binary rewards. Entries are
    pool success, pool failure, fixed success and fixed failure, respectively.
    """
    k = slots + fixed
    denom = math.comb(pool, slots)
    bad = pool - good
    result = np.zeros(4, dtype=np.float64)
    for x in range(max(0, slots - bad), min(slots, good) + 1):
        prob = math.comb(good, x) * math.comb(bad, slots - x) / denom
        pos, neg = _pair(k, wins + x)
        result += prob * np.array(
            [pos * x / max(1, good), neg * (slots - x) / max(1, bad), pos, neg]
        )
    return result


@lru_cache(maxsize=16)
def _table(k: int) -> np.ndarray:
    if k > 32:
        raise ValueError("Cached audit tables support group size up to 32")
    table = np.zeros((k + 1, k + 1, k + 1, 4))
    for good in range(k + 1):
        for fixed in range(k + 1):
            for wins in range(fixed + 1):
                table[good, fixed, wins] = _integrate(k, good, k - fixed, fixed, wins)
    return table


@lru_cache(maxsize=32)
def _uniform_table(n: int, k: int) -> np.ndarray:
    return np.array([_integrate(n, good, k, 0, 0)[:2] for good in range(n + 1)])


def _pool(positive: np.ndarray, included: np.ndarray, draw: int, size: int) -> np.ndarray:
    good = (positive & included).sum(1)
    pair = _uniform_table(size, draw)[good]
    return np.where(positive, pair[:, 0, None], pair[:, 1, None]) * included


def _rb(positive: np.ndarray, early: np.ndarray, tail: np.ndarray, k: int) -> np.ndarray:
    coef = _table(k)[(early & positive).sum(1), tail.sum(1), (tail & positive).sum(1)]
    head_w = np.where(positive, coef[:, 0, None], coef[:, 1, None])
    tail_w = np.where(positive, coef[:, 2, None], coef[:, 3, None])
    return head_w * early + tail_w * tail


def required(selection: Selection, rule: Rule) -> np.ndarray:
    """Decide what to finish without reading any reward."""
    if rule.name == "uniform":
        return selection.planned.copy()
    if rule.name == "census":
        return np.ones_like(selection.early)
    if rule.name == "race":
        return selection.early.copy()
    return selection.early | (selection.planned & selection.audit[:, None])


def coefficients(rewards: np.ndarray, selection: Selection, rule: Rule) -> np.ndarray:
    """Use only revealed outcomes. Censored outcomes may be marked -1.

    'paired' and 'audit' both apply an inverse-probability residual to the
    fast gradient. 'audit' integrates out which early tickets belonged to the
    preselected group. 'mixture' naively trains on the planned group when
    audited and on the fastest group otherwise.
    """
    h, u, a = selection.early, selection.planned, selection.audit
    if (
        rewards.ndim != 2
        or rewards.shape[1] != rule.n
        or h.shape != rewards.shape
        or u.shape != h.shape
        or a.shape != (len(h),)
        or any(x.dtype != bool for x in (h, u, a))
        or not (np.all(h.sum(1) == rule.k) and np.all(u.sum(1) == rule.k))
    ):
        raise ValueError("Selection must have exactly k early and planned slots per prompt")
    mask = required(selection, rule)
    if not np.all((rewards == 0) | (rewards == 1) | ~mask):
        raise ValueError("Missing or non-binary reward for a required sample")
    good = (rewards == 1) & mask
    if rule.name == "census":
        return _pool(good, mask, rule.k, rule.n)
    if rule.name == "uniform":
        return _pool(good, u, rule.k, rule.k)
    fast = _pool(good, h, rule.k, rule.k)
    if rule.name == "race":
        return fast
    if rule.name == "mixture":
        return np.where(a[:, None], _pool(good, u, rule.k, rule.k), fast)
    paired = (
        _rb(good, h, u & ~h, rule.k) if rule.name == "audit" else _pool(good, u, rule.k, rule.k)
    )
    base = rule.beta * fast
    return base + a[:, None] * (paired - base) / rule.p


def decide(rewards: np.ndarray, lengths: np.ndarray, selection: Selection, rule: Rule) -> Decision:
    """Replay one simultaneous launch per prompt, with immediate cancellation.

    Only planned tickets launch for uniform. A race launches n and drops
    unfinished tickets at the kth completion, except for any planned audit
    continuations. Tokens already spent on losing tickets count as work.
    """
    mask = required(selection, rule)
    _check_lengths(lengths, rule)
    if lengths.shape != rewards.shape:
        raise ValueError("Invalid completion lengths")
    if rule.name == "uniform":
        spent = lengths * mask
    else:
        cutoff = (lengths * selection.early).max(axis=1, keepdims=True)
        spent = np.where(mask, lengths, np.minimum(cutoff, lengths))
    weights = coefficients(np.where(mask, rewards, -1), selection, rule)
    barrier = spent.max(1)
    if spent.dtype.kind == "f":
        # Use at least float64 for sums of lower-precision measurements.
        with np.errstate(over="raise"):
            work = spent.sum(1, dtype=np.result_type(spent.dtype, np.float64))
    elif int(barrier.max(initial=0)) > np.iinfo(np.int64).max // rule.n:
        # Preserve exact integer totals, including for uint64 time units.
        work = spent.astype(object).sum(1)
    else:
        work = spent.sum(1)
    return Decision(weights, mask, work, barrier)
