"""Load an archived QA endpoint into an ordinary Hugging Face T5 model."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from ..wire import check, sha
from . import archive, evaluate, learn, policy


@torch.no_grad()
def merge(model):
    """Replace each adapter with W + (alpha / rank) BA on this model only."""
    adapters = [(name, m) for name, m in model.named_modules() if isinstance(m, policy.Adapter)]
    check(adapters, "No LoRA modules found")
    for name, layer in adapters:
        weight = layer.frozen.weight + layer.scale * (layer.b @ layer.a)
        projection = nn.Linear(weight.shape[1], weight.shape[0], bias=False, device="meta")
        projection.weight = nn.Parameter(weight, requires_grad=False)
        model.set_submodule(name, projection)
    return model.eval().requires_grad_(False)


def restore(root: Path, folder: Path, weights: Path, cfg, seed, arm, endpoint):
    """Call data.fetch(root, model_only=True) once before using this loader."""
    check(seed in cfg["seeds"] and arm in cfg["arms"], "Unrecognized policy")
    name = archive.key(seed, arm, endpoint)
    path = weights / (name + ".npz")
    meta = archive.get_fit(folder, cfg, seed, arm)["checkpoints"]
    check(endpoint in meta, "No such budget for this policy")
    check(path.is_file(), f"Missing {path}. See docs/qa-reproduce.md for the full adapter kit.")
    check(sha(path) == meta[endpoint]["sha256"], "Corrupt adapter weights")
    model = learn.build(root, seed, cfg)
    params = learn.trainable(model)
    evaluate.install(params, evaluate.adapter(path, params))
    check(
        learn.weight_id(model) == meta[endpoint]["model"], "Adapter does not match recorded update"
    )
    return merge(model)
