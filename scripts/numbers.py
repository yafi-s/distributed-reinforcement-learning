"""Make or verify the separate numerical Qwen training kit without a model loader."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from hedge.wire import check, read, sha

from .results import DATA, ROOT


def prefix(words):
    return "word-cache/" if words else "number-cache/"


def members(evidence, *, words=False):
    meta = evidence / ("words" if words else "numbers") / "inputs.json"
    digests = {name + ".npy": h for name, h in read(meta)["arrays"].items()}
    digests["inputs.json"] = sha(meta)
    docs = {
        "README.md": ROOT / ("docs/word-kit.md" if words else "docs/number-kit.md"),
        "NOTICE.md": ROOT / "NOTICE.md",
        "licenses/GSM8K.txt": ROOT / "licenses/GSM8K.txt",
        "licenses/Qwen3.txt": ROOT / "licenses/Qwen3.txt",
        "LICENSE": ROOT / "LICENSE",
    }
    return digests, docs


def verify(path, evidence=DATA, *, words=False):
    digests, docs = members(evidence, words=words)
    files = {**digests, **{k: sha(p) for k, p in docs.items()}}
    with ZipFile(path) as archive:
        check(
            sorted(archive.namelist()) == sorted(prefix(words) + k for k in files),
            "Cache manifest differs",
        )
        for name, digest in files.items():
            with archive.open(prefix(words) + name) as f:
                check(
                    hashlib.file_digest(f, "sha256").hexdigest() == digest, "Changed member " + name
                )
    return len(files)


def pack(path, cache, evidence=DATA, *, words=False):
    digests, docs = members(evidence, words=words)
    files = {k: cache / k for k in digests}
    temp = path.with_suffix(".partial")
    with ZipFile(temp, "w") as z:
        for name, source in sorted({**files, **docs}.items()):
            info = ZipInfo(prefix(words) + name, (2026, 12, 26, 0, 0, 0))
            info.external_attr = 0o100644 << 16
            z.writestr(info, source.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=4)
    n = verify(temp, evidence, words=words)
    temp.replace(path)
    return n


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--pack", type=Path, metavar="CACHE")
    parser.add_argument("--words", action="store_true", help="Use the alternate instruction")
    args = parser.parse_args()
    n = (
        pack(args.path, args.pack, words=args.words)
        if args.pack
        else verify(args.path, words=args.words)
    )
    print("Verified", n, "members", sha(args.path))
