"""Content-addressed compressed records shared by the study and the live traces."""

import gzip
import hashlib
import json
import math
from pathlib import Path


def check(ok: bool, message: str):
    if not ok:
        raise ValueError(message)


def sha(path: Path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(text: str):
    return hashlib.sha256(text.encode()).hexdigest()


def read(path: Path):
    return json.loads(path.read_text())


def dump(path: Path, x):
    path.write_text(json.dumps(x, sort_keys=True, indent=2, allow_nan=False) + "\n")


def pack(path: Path, obj: dict):
    """Deterministic gzip header, including when two files have different names."""
    tmp = path.with_suffix(".partial")
    with (
        tmp.open("wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as f,
    ):
        f.write(json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode())
    tmp.replace(path)
    return sha(path)


def unpack(path: Path):
    with gzip.open(path, "rt") as file:
        return json.load(file)


def equivalent(a, b):
    """Exact structure and counts, tight tolerance on floating-point reductions."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(equivalent(v, b[k]) for k, v in a.items())
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(equivalent(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, float) and isinstance(b, float):
        return math.isfinite(a) and math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-12)
    return type(a) is type(b) and a == b
