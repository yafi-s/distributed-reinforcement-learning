import numpy as np
import pytest
import torch

from hedge.decode import pick, replay, sample
from hedge.model import Policy, Shape, configure
from hedge.records import load_policy, save_policy
from hedge.tasks import Arithmetic, Grid
from hedge.train import loss_for, optimizer, update

BOARD = [2, 0, 3, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
SUM = [1, 2, 4, 8, 16, 6]


@pytest.mark.parametrize(("task", "prompt"), [(Arithmetic(), SUM), (Grid(), BOARD)])
def test_cache_and_forced_gradient(task, prompt, tmp_path):
    configure(991)
    policy = Policy(task, Shape(32, 2, 2))
    x = np.tile(prompt, (32, 1))
    u = np.random.default_rng(123).random((len(x), task.horizon))
    y = sample(policy, x, u)
    played = replay(task, x, y.actions)
    np.testing.assert_array_equal(y.rewards, played.rewards)
    np.testing.assert_array_equal(y.lengths, played.lengths)
    tokens = torch.from_numpy(x)
    actions = torch.from_numpy(y.actions)
    legal = torch.from_numpy(y.legal)
    full = policy.logits(tokens, actions, legal)
    cache = None
    for t in range(task.horizon):
        logits, cache = policy.next(tokens, cache, legal[:, t])
        # The padding after termination is never used.
        live = y.lengths > t
        torch.testing.assert_close(logits[live], full[live, t], atol=1e-6, rtol=1e-5)
        tokens = actions[:, t : t + 1].clamp_min(0) + task.vocab
    scores = policy(torch.from_numpy(x), actions, legal)
    slow = torch.stack(
        [
            sum(row[t].log_softmax(0)[a] for t, a in enumerate(acts) if a >= 0)
            for row, acts in zip(full, actions, strict=True)
        ]
    )
    torch.testing.assert_close(scores, slow)
    p = tmp_path / "model.npz"
    before = save_policy(p, policy)
    restored = load_policy(p)
    np.testing.assert_array_equal(sample(restored, x, u).actions, y.actions)
    weights = np.arange(32, dtype=float).reshape(4, 8) / 32
    torch.testing.assert_close(
        loss_for(policy, x, y, weights),
        -(slow * torch.from_numpy(weights.flatten()).float()).sum() / 4,
    )
    assert update(policy, optimizer(policy, 0.0001), x, y, weights) > 0
    assert before != save_policy(p, policy)


def test_arithmetic_constraints():
    x = np.array([SUM])
    assert replay(Arithmetic(), x, np.array([[2, 8, 0, -1, -1, -1]])).rewards[0] == 1
    for bad in [[2, 7, 0, -1, -1, -1], [2, 0, -1, -1, -1, -1], [2, 8, 0, -1, 9, -1]]:
        with pytest.raises(ValueError):
            replay(Arithmetic(), x, np.array([bad]))


def test_maze_and_row_boundary():
    x = np.array([BOARD, BOARD, BOARD])
    y = np.array([[1, 1], [0, -1], [3, -1]])
    np.testing.assert_array_equal(replay(Grid(), x, y).rewards, [1, 0, 0])
    # Moving right from the last column must not enter the next row.
    board = np.zeros((1, 16), int)
    board[0, 3:5] = [2, 3]
    assert replay(Grid(), board, np.array([[1]])).rewards[0] == 0


def test_inverse_cdf_never_selects_padding():
    scores = torch.tensor([[-torch.inf, 0.0, -torch.inf], [-torch.inf, 0.0, -torch.inf]])
    np.testing.assert_array_equal(pick(scores, np.array([0.0, np.nextafter(1.0, 0.0)])), [1, 1])
