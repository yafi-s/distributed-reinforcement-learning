"""Make or verify the separate numerical Qwen training kit without a model loader."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from hedge.wire import check, read, sha

from .results import DATA, ROOT

# The first two kits predate the language extension to NOTICE.md. Preserve
# exact verification for those archives without allowing arbitrary text.
ORIGINAL_EXPORTS = {
    False: (
        "694a700284d1c81812366427962cfd4f48a5cc9ec4ba8765fc7b983abf82c601",
        "ff3e2de8a32a44dcaf41d8355dc695b83fa2425eb5687b036eadee00ca28b03a",
    ),
    True: (
        "d10cffc5c1dc4625c208169bdbe4629ff58b29e75c5486604f781e30b32fa4bf",
        "7af87755db5a69c563a4aed979bcf0840b94874db7d1b56bc6b3485e2fafb973",
    ),
}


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
    original, guide = ORIGINAL_EXPORTS[words]
    if sha(path) == original:
        files["README.md"] = guide
        files["NOTICE.md"] = "3c37ab6120612f1ed8ded6ea9534cdc534b09f1db246131d345dc4c26ccbb020"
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
