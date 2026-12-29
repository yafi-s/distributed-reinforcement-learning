"""Unbiased linear estimators using every observable type of four-subset.

With H the first four and S a uniform d-subset of the four late tickets,
M_t is the average update using t from S and 4-t from H. This module works
entirely in the space of sample coefficients. See docs/extension.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

import numpy as np

from .estimator import Decision, Rule, choose
from .wire import check

W = np.array([1, 16, 36, 16, 1], dtype=float) / 70
AUDIT_COUNTS = (np.eye(5)[0] + W) / 2
LOTTERY_COUNTS = np.array([0.75, 0, 0, 0, 0.25])


@dataclass(frozen=True)
class Design:
    q: np.ndarray  # five probabilities of continuing d=0,...,4 late samples
    a: np.ndarray  # lower triangle, a[d,t] multiplies M_t on drawing count d

    def __post_init__(self):
        q, a = self.q, self.a
        check(q.shape == (5,) and a.shape == (5, 5) and np.isfinite(a).all(), "Invalid table")
        check((q >= 0).all() and abs(q.sum() - 1) < 1e-10 and q[4] > 0, "Invalid count law")
        check(abs(q @ np.arange(5) - 1) < 1e-10, "Expected exactly one extra ticket on average")
        check((np.triu(a, 1) == 0).all(), "Cannot use more late members than observed")
        check(np.max(np.abs(q @ a - W)) < 1e-9, "Biased subset coefficients")
        self.q.setflags(write=False)
        self.a.setflags(write=False)

    def record(self):
        return {"q": self.q.tolist(), "a": self.a.tolist()}

    @classmethod
    def from_record(cls, row):
        return cls(np.array(row["q"]), np.array(row["a"]))


def lottery():
    """Observe all late tickets on a quarter of prompts and use the full census."""
    a = np.zeros((5, 5))
    a[0, 0] = 0.5
    a[4, :] = 4 * W
    a[4, 0] -= 1.5
    return Design(LOTTERY_COUNTS.copy(), a)


def merged_audit():
    """Conditional expectation of Audit given exactly the set of revealed outcomes."""
    a = 2 * np.eye(5)
    a[:, 0] = -0.5
    a[0, 0] = (0.25 + 0.75 * W[0]) / AUDIT_COUNTS[0]
    return Design(AUDIT_COUNTS.copy(), a)


@lru_cache(maxsize=1)
def lookup():
    """Average binary coefficients by early successes, count and late successes.

    Group size is always four. For these small tables it is simpler to sum
    the combinations just once, using canonical order within each class.
    Returned classes are early win, early loss, late win, late loss.
    """
    out = np.zeros((5, 5, 5, 5, 4))
    for h in range(5):
        for d in range(5):
            for z in range(d + 1):
                classes = [0] * h + [1] * (4 - h) + [2] * z + [3] * (d - z)
                freq = np.bincount(classes, minlength=4)
                for t in range(d + 1):
                    count = 0
                    for left in combinations(classes[:4], 4 - t):
                        for right in combinations(classes[4:], t):
                            c = np.array(left + right)
                            y = (c % 2 == 0).astype(float)
                            count += 1
                            if 0 < y.sum() < 4:
                                w = (y - y.mean()) / (4 * y.std())
                                out[h, d, z, t] += np.bincount(c, w, minlength=4)
                    out[h, d, z, t] /= count * np.maximum(1, freq)
    out.setflags(write=False)
    return out


def nested_weights(rewards, head, late, design):
    """Evaluate the fitted table using only observed binary rewards."""
    check(
        rewards.ndim == 2 and rewards.shape[1] == 8 and head.shape == late.shape == rewards.shape,
        "Expected arrays with eight logical slots per prompt",
    )
    check(
        head.dtype == late.dtype == bool and (head.sum(1) == 4).all() and not (head & late).any(),
        "Expected disjoint head and observed late set",
    )
    known = head | late
    check(np.isin(rewards[known], [0, 1]).all(), "Missing reward")
    success = np.zeros_like(known)
    success[known] = rewards[known] == 1
    h = (head & success).sum(1)
    d = late.sum(1)
    z = (late & success).sum(1)
    basis = lookup()[h, d, z]
    by_class = np.einsum("bt,btc->bc", design.a[d], basis)
    cls = 2 * late.astype(int) + (~success)
    return np.take_along_axis(by_class, cls, axis=1) * known


def collect(lengths, rewards, method, design, rng):
    """Same tie order and planned group as the main trial. Hidden rewards are masked."""
    sel = choose(lengths, Rule("audit", p=0.25 if method == "lottery" else 0.5), rng)
    head = sel.early
    n = len(lengths)
    if method == "nested":
        check(np.array_equal(design.q, AUDIT_COUNTS), "Wrong count law for shared audit")
        late = (~head) & sel.planned & sel.audit[:, None]
    elif method == "lottery":
        check(np.array_equal(design.q, LOTTERY_COUNTS), "Wrong census probability")
        late = (~head) & sel.audit[:, None]
    else:
        check(method == "allocation", "Unknown method")
        cdf = np.cumsum(design.q)
        cdf[-1] = 1
        count = np.searchsorted(cdf, rng.random(n), side="right")
        perm = rng.permuted(np.broadcast_to(np.arange(8), head.shape), axis=1)
        rank = np.argsort(np.argsort(perm + 8 * head, axis=1), axis=1)
        late = rank < count[:, None]
    seen = head | late
    r = np.where(seen, rewards, -1)
    weights = nested_weights(r, head, late, design)
    cutoff = (lengths * head).max(axis=1, keepdims=True)
    spent = np.where(seen, lengths, np.minimum(lengths, cutoff))
    return Decision(weights, seen, spent.sum(1), spent.max(1))


def vertices(min_full_share):
    """Every feasible q is a convex combination of these four distributions."""
    check(0 < min_full_share < 1, "Invalid share of full continuations")
    x = (1 - min_full_share) * np.eye(4)
    x[:, -1] += min_full_share
    tail = x / np.arange(1, 5)
    return np.column_stack([1 - tail.sum(1), tail])


class Fit:
    """Small convex design problem. Q[d,t,u] is the pooled M_t, M_u inner product."""

    def __init__(self, moments, ridge, min_full_share):
        check(moments.shape == (5, 5, 5) and np.isfinite(moments).all(), "Invalid second moments")
        check(ridge > 0, "Positive ridge required")
        self.vertices = vertices(min_full_share)
        self.scale = float(np.trace(moments, axis1=1, axis2=2).sum() / 15) or 1.0
        self.inv = np.zeros((5, 5, 5))
        for d in range(5):
            block = moments[d, : d + 1, : d + 1] / self.scale
            mat = (block + block.T) / 2 + ridge * np.eye(d + 1)
            check(np.linalg.eigvalsh(mat)[0] > 0, "Non-positive regularized moment")
            self.inv[d, : d + 1, : d + 1] = np.linalg.solve(mat, np.eye(d + 1))

    def solve(self, q):
        """Return the minimum regularized second moment, gradient and coefficient table."""
        v = np.linalg.solve(np.einsum("d,dtj->tj", q, self.inv), W)
        a = self.inv @ v
        return float(W @ v), -(a @ v), a

    def certificate(self, design):
        value, gradient, a = self.solve(design.q)
        check(np.max(np.abs(design.a - a)) < 1e-7, "Not the optimal fixed-count table")
        return dict(
            scale=self.scale,
            regularized=value,
            gap=float(gradient @ design.q - (self.vertices @ gradient).min()),
            max_constraint=float(np.max(np.abs(design.q @ design.a - W))),
        )

    def fixed(self):
        return Design(AUDIT_COUNTS.copy(), self.solve(AUDIT_COUNTS)[2])

    def optimize(self):
        """SLSQP on four barycentric coordinates, checked by an independent dual gap."""
        from scipy.optimize import minimize

        def objective(z):
            value, gradient, _ = self.solve(z @ self.vertices)
            return value, self.vertices @ gradient

        constraint = dict(type="eq", fun=lambda z: z.sum() - 1, jac=lambda z: np.ones(4))
        solution = minimize(
            objective,
            np.ones(4) / 4,
            method="SLSQP",
            jac=True,
            bounds=[(0, 1)] * 4,
            constraints=constraint,
            options=dict(ftol=1e-14, maxiter=500),
        )
        z = np.maximum(0, solution.x)
        check(np.isfinite(z).all() and z.sum() > 0, "Non-finite solution")
        q = (z / z.sum()) @ self.vertices
        # Roundoff in 1 - sum(p) can be negative by a few ulps at a vertex.
        q = np.maximum(q, 0)
        rule = Design(q, self.solve(q)[2])
        gap = self.certificate(rule)["gap"]
        check(-1e-10 <= gap <= 1e-6, f"Uncertified allocation gap {gap} ({solution.message})")
        return rule
