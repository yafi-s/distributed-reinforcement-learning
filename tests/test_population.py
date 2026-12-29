import itertools

import numpy as np
import pytest

from hedge.blocks import cutoff
from hedge.race import contracts, integrate, multiplier
from hedge.tasks import Arithmetic, Grid
from hedge.tree import enumerate_paths, population


def discrete(joint, n, k):
    """All ordered draws. Exchangeability allows a stable tie order here."""
    p = joint.ravel()
    choices = np.flatnonzero(p)
    draws = np.array(list(itertools.product(choices, repeat=n)), dtype=np.int16)
    mass = p[draws].prod(1)
    ids = np.arange(len(draws))
    keep = (draws // 2).argsort(axis=1, kind="stable")[:, :k]
    selected = draws[ids[:, None], keep]
    rewards = selected % 2
    sd = np.std(rewards, axis=1, keepdims=True)
    w = (rewards - rewards.mean(1, keepdims=True)) / np.where(sd > 0, k * sd, 1)
    coeff = np.zeros_like(p)
    np.add.at(coeff, selected, mass[:, None] * w)
    law = np.zeros((len(joint), k + 1))
    np.add.at(law, (selected[:, -1] // 2, rewards.sum(1)), mass)
    return coeff.reshape(joint.shape), law


@pytest.mark.parametrize(
    "p,n,k",
    [
        ([[0.05, 0.15], [0.1, 0.7]], 8, 4),
        ([[0, 0.13], [0.17, 0], [0, 0], [0.09, 0.61]], 7, 3),
        ([[0.25, 0.75]], 6, 2),
        ([[0.25, 0], [0.75, 0]], 5, 4),
        ([[0, 0.5], [0, 0.5]], 6, 6),
    ],
)
def test_tied_order_statistic_contractions(p, n, k):
    p = np.array(p, dtype=float)
    actual, law = integrate(p, n, k)
    other, dist = cutoff(p, n, k)
    np.testing.assert_allclose(actual, other, rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(law, dist, rtol=1e-11, atol=1e-13)
    expected, ref = discrete(p, n, k)
    np.testing.assert_allclose(actual * p, expected, atol=1e-12)
    np.testing.assert_allclose(law, ref, atol=1e-12)


def test_sign_reversal_population_includes_every_draw():
    mass = np.array([[0, 1], [1, 0], [0, 1]]) / 3
    scores = np.array([0, 1, 3]) - 4 / 3
    c, _ = contracts(mass, n=4, k=2)
    np.testing.assert_allclose((c * mass).sum(2) @ scores, [1 / 9, -10 / 81], atol=1e-14)


def test_uniform_limit_including_rare_events_and_random_durations():
    rng = np.random.default_rng(319)
    for k in (2, 4, 5, 8, 16):
        for q in (0.0, 1e-14, 0.2, 0.61, 0.999999, 1.0):
            duration = rng.dirichlet(np.ones(6))
            mass = duration[:, None] * [1 - q, q]
            c, law = integrate(mass, k, k)
            # Coefficients can differ by a constant along the unit simplex.
            np.testing.assert_allclose(c - c[0], 0, atol=1e-12)
            assert c[0, 1] - c[0, 0] == pytest.approx(multiplier(q, k))
            # Durations independent of outcomes preserve the entire retained
            # count law. Within-duration scores may still depend on duration.
            _, race = integrate(mass, k + 3, k)
            np.testing.assert_allclose(law.sum(0), race.sum(0), atol=1e-12)
    with pytest.raises(ValueError):
        integrate(np.ones((2, 2)))


@pytest.mark.parametrize(
    "task, prompt",
    [
        (Arithmetic(), [1, 3, 5, 6, 11, 14]),
        (Grid(), [2, 0, 3, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]),
    ],
)
def test_policy_trie_matches_unshared_neural_paths_and_derivatives(task, prompt):
    import torch

    from hedge.model import Policy, Shape, configure

    configure(6238)
    policy = Policy(task, Shape(12, 1, 2)).eval().double()
    tree = enumerate_paths(task, prompt)
    if task.name == "arithmetic":
        assert tree.counts().sum(1).tolist() == [0, 0, 60, 540, 3240, 9720]
    else:
        # One horizontal corridor. The agent may return to the start.
        assert tree.rewards.sum() == 5
    row, actual = population(policy, prompt, chunk=903, tree=tree)
    coeff = row["contraction"][:, tree.lengths - 1, tree.rewards]
    # Recompute from scratch on every complete path with ordinary causal
    # attention, cross entropy, padding and no attention cache.
    joint = np.zeros_like(row["joint"])
    full = np.zeros_like(actual)
    for i in range(0, len(tree.lengths), 512):
        s = slice(i, i + 512)
        a = torch.as_tensor(tree.actions[s], dtype=torch.long)
        legal = torch.as_tensor(tree.legal[s], dtype=torch.long)
        prompts = torch.as_tensor(prompt).expand(len(a), -1)
        y = policy(prompts, a, legal).exp()
        np.add.at(joint, (tree.lengths[s] - 1, tree.rewards[s]), y.detach().numpy())
        v = torch.from_numpy(coeff[:, s]) @ y
        for j in (0, 1):
            g = torch.autograd.grad(v[j], tuple(policy.parameters()), retain_graph=j == 0)
            full[j] += torch.cat([x.ravel() for x in g]).numpy()
    np.testing.assert_allclose(joint, row["joint"], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(full, actual, rtol=1e-9, atol=2e-13)
    assert joint.sum() == pytest.approx(1, abs=1e-13)
