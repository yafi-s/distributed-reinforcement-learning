"""Small, portable records and weights. No pickle on the artifact path."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .model import Policy, Shape
from .tasks import task_for


def checksum(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def system() -> dict:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        sha = None
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "torch": torch.__version__,
        "platform": platform.platform(),
        "threads": torch.get_num_threads(),
        "git": sha,
    }


def write_json(path: Path, obj: Any) -> None:
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")
    os.replace(temp, path)


def append(path: Path, obj: Any) -> None:
    with path.open("a") as f:
        f.write(json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n")


def save_policy(path: Path, model: Policy) -> str:
    weights = {key: v.detach().numpy() for key, v in model.state_dict().items()}
    meta = json.dumps({"task": model.task.name, "shape": asdict(model.shape)})
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as file:
        np.savez(file, metadata=meta, **weights)
    os.replace(tmp, path)
    return checksum(path)


def load_policy(path: Path) -> Policy:
    with np.load(path, allow_pickle=False) as state:
        info = json.loads(str(state["metadata"]))
        model = Policy(task_for(info["task"]), Shape(**info["shape"]))
        model.load_state_dict(
            {k: torch.from_numpy(state[k]) for k in state.files if k != "metadata"}
        )
    return model
