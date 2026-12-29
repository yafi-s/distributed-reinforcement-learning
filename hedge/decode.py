"""Incremental, batched sampling with an explicit random tape per sample."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .model import Cache, Policy
from .tasks import Examples, Task


@dataclass
class Trajectories:
    actions: np.ndarray  # [batch, horizon], -1 after termination
    legal: np.ndarray  # grammar state before each action
    rewards: np.ndarray  # binary verifier outcomes
    lengths: np.ndarray  # completion tokens, including any stop token


def replay(task: Task, prompts: np.ndarray, actions: np.ndarray) -> Trajectories:
    """Check demonstrations or a worker result, without running the model."""
    size = len(prompts)
    state = task.initial(prompts)
    ended = np.zeros(size, dtype=bool)
    reward = np.zeros(size, dtype=np.int8)
    legal = np.zeros_like(actions, dtype=np.int64)
    for t, act in enumerate(actions.T):
        if not np.array_equal(ended, act == -1):
            raise ValueError("Padding differs from episode termination")
        if ended.all():
            break
        legal[:, t] = state[:, 0]
        if np.any((act < -1) | (act >= task.actions)) or not np.all(
            task.legal[state[:, 0], act] | ended
        ):
            raise ValueError("Action outside the grammar")
        done, win = task.advance(prompts, state, act.clip(min=0), t)
        reward += win & ~ended
        ended |= done
    # Verify the rest of the row even if all trajectories terminated early.
    if not ended.all() or ((actions == -1).cumsum(1).astype(bool) & (actions != -1)).any():
        raise ValueError("Missing termination or non-contiguous padding")
    return Trajectories(actions, legal, reward, (actions != -1).sum(axis=1))


def pick(logits: torch.Tensor, uniforms: np.ndarray | None) -> np.ndarray:
    if uniforms is None:
        return logits.argmax(dim=-1).numpy()
    probs = torch.softmax(logits.double(), dim=-1).numpy()
    cdf = np.cumsum(probs, axis=1)
    # Renormalize after the cumulative sum to avoid selecting a zero-probability
    # action if the last legal entry precedes trailing masked entries.
    cdf /= cdf[:, -1:]
    return np.count_nonzero(cdf <= uniforms[:, None], axis=1)


@torch.inference_mode()
def sample(model: Policy, prompts: np.ndarray, draws: np.ndarray | None) -> Trajectories:
    """Generate complete potential outcomes. Draws [batch,time], or None for greedy."""
    task = model.task
    n = len(prompts)
    if draws is not None and (
        draws.shape != (n, task.horizon) or not np.all((draws >= 0) & (draws < 1))
    ):
        raise ValueError("One U[0,1) variate per token is required")
    state = task.initial(prompts)
    tokens = torch.from_numpy(prompts)
    cache: Cache | None = None
    rewards = np.zeros(n, dtype=np.int8)
    active = np.ones(n, dtype=bool)
    actions = np.full((n, task.horizon), -1, dtype=np.int64)
    legal = np.zeros_like(actions)
    for t in range(task.horizon):
        legal[:, t] = state[:, 0]
        logits, cache = model.next(tokens, cache, torch.from_numpy(state[:, 0]))
        action = pick(logits, None if draws is None else draws[:, t])
        actions[active, t] = action[active]
        done, win = task.advance(prompts, state, action, t)
        rewards += win & active
        active &= ~done
        if not active.any():
            break
        tokens = torch.from_numpy(action[:, None] + task.vocab)
    if active.any():
        raise RuntimeError("Verifier failed to end every episode")
    return Trajectories(actions, legal, rewards, (actions != -1).sum(axis=1))


def evaluate(
    model: Policy,
    dataset: Examples,
    *,
    samples: int = 1,
    seed: int | None = None,
    batch_size: int = 256,
) -> dict:
    """Greedy (no seed) or mean sampled success at temperature one."""
    prompts = np.repeat(dataset.prompts, samples, axis=0)
    rng = None if seed is None else np.random.default_rng(seed)
    chunks = []
    for i in range(0, len(prompts), batch_size):
        x = prompts[i : i + batch_size]
        u = None if rng is None else rng.random((len(x), model.task.horizon))
        chunks.append(sample(model, x, u))
    r = np.concatenate([p.rewards for p in chunks]).reshape(len(dataset), samples)
    lengths = np.concatenate([p.lengths for p in chunks])
    return dict(
        success=float(r.mean()),
        length=float(lengths.mean()),
        correct=int(r.sum()),
        total=r.size,
        by_level={
            str(d): [int(r[dataset.level == d].sum()), int(r[dataset.level == d].size)]
            for d in np.unique(dataset.level)
        },
    )
