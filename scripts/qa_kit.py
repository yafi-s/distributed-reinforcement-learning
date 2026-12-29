"""Export and independently check the low-rank QA weight files."""

from __future__ import annotations

import argparse
import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np

from hedge.qa import archive, rates
from hedge.wire import check, read, sha

EXAMPLES = Path("examples/qa-adapters")
PREFIX = "qa-adapters/"
EXAMPLE_ARMS = ("uniform", "race", "audit")
NOTES = {
    "README.md": Path("docs/qa-adapters.md"),
    "LICENSE.txt": Path("licenses/Apache-2.0.txt"),
    "NOTICE.md": Path("NOTICE.md"),
}


def exports(folder, cfg):
    models = {}
    for s in cfg["seeds"]:
        for arm in cfg["arms"]:
            meta = archive.get_fit(folder, cfg, s, arm)
            for _, endpoint in archive.endpoints([arm]):
                models[archive.key(s, arm, endpoint) + ".npz"] = meta["checkpoints"][endpoint]
    return models


def check_bytes(content, meta):
    check(hashlib.sha256(content).hexdigest() == meta["sha256"], "Adapter bytes differ")
    identity = hashlib.sha256()
    with np.load(io.BytesIO(content), allow_pickle=False) as weights:
        check(len(weights) == 40, "Adapter matrix count")
        count = 0
        for key in sorted(weights.files):
            x = weights[key]
            check(
                x.dtype == np.float32 and x.ndim == 2 and np.isfinite(x).all(),
                "Invalid adapter matrix",
            )
            count += x.size
            identity.update(key.encode())
            identity.update(x.astype("<f4", copy=False).tobytes())
        check(count == 163840, "Adapter parameter count")
    check(
        identity.hexdigest() == meta["model"],
        "Adapter values differ from the recorded training step",
    )


def demo(folder, cfg, source=None, output=EXAMPLES):
    """Include all six primary endpoints from the first numbered seed, without score selection."""
    if source:
        output.mkdir(exist_ok=True, parents=True)
    examples = set()
    for arm, endpoint in archive.endpoints(EXAMPLE_ARMS):
        seed = cfg["seeds"][0]
        filename = archive.key(seed, arm, endpoint) + ".npz"
        examples.add(filename)
        meta = archive.get_fit(folder, cfg, seed, arm)["checkpoints"][endpoint]
        content = ((source or output) / filename).read_bytes()
        check_bytes(content, meta)
        if source:
            (output / filename).write_bytes(content)
    check(examples == {p.name for p in output.glob("*.npz")}, "Unexpected demo adapters")
    return len(examples)


def weight_file(source, streaming, file):
    parts = Path(file).parts
    if parts[0] == "stream":
        return streaming / parts[1]
    if parts[0] == "rates":
        _, tag, name = parts
        return source.parent / "rates" / tag / "adapters" / name
    return source / file


def build(output, models, source, streaming=None):
    check(source is not None, "Specify --source to build the kit")
    if streaming is None:
        streaming = source.parent / "stream/adapters"
    tmp = output.with_suffix(".part")
    with zipfile.ZipFile(tmp, mode="w") as z:
        for file in [*NOTES, *models]:
            path = weight_file(source, streaming, file)
            content = NOTES.get(file, path).read_bytes()
            if file in models:
                check_bytes(content, models[file])
            info = zipfile.ZipInfo(PREFIX + file, (2026, 1, 1, 0, 0, 0))
            info.external_attr = 0o100644 << 16
            z.writestr(info, content)
    tmp.replace(output)


def inspect(output, models):
    if output.is_dir():
        names = {f.relative_to(output).as_posix() for f in output.rglob("*") if f.is_file()}
        check(names == set(NOTES) | set(models), "Different kit contents")
        for file, path in NOTES.items():
            check((output / file).read_bytes() == path.read_bytes(), "Adapter notes changed")
        for file, meta in models.items():
            check_bytes((output / file).read_bytes(), meta)
        return
    with zipfile.ZipFile(output) as z:
        check(
            z.namelist() == [PREFIX + file for file in [*NOTES, *models]],
            "Different archive contents",
        )
        for file, path in NOTES.items():
            check(z.read(PREFIX + file) == path.read_bytes(), "Adapter notes changed")
        for file, meta in models.items():
            check_bytes(z.read(PREFIX + file), meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=Path("evidence/qa"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--stream-source", type=Path)
    parser.add_argument("--examples", action="store_true")
    parser.add_argument("--kit", type=Path, help="Kit ZIP or an extracted qa-adapters directory")
    parser.add_argument(
        "--extensions",
        action="store_true",
        help="Also include the optional full live and rate trials, if you ran both designs",
    )
    cli = parser.parse_args()
    config = read(Path("configs/qa.json"))
    if cli.examples:
        print(demo(cli.records, config, cli.source), "example adapters verified")
    if cli.kit:
        models = exports(cli.records, config)
        if cli.extensions:
            streamed = exports(cli.records / "stream", read(Path("configs/qa-stream.json")))
            models.update({"stream/" + k: v for k, v in streamed.items()})
            for tag in rates.RATES:
                extra = exports(
                    cli.records / "rates" / tag, rates.configuration(Path("configs"), tag)
                )
                models.update({f"rates/{tag}/{name}": value for name, value in extra.items()})
        if cli.source:
            check(not cli.kit.is_dir(), "Choose a ZIP path when creating a kit")
            build(cli.kit, models, cli.source, cli.stream_source)
        inspect(cli.kit, models)
        print(len(models), "adapter files verified", sha(cli.kit) if cli.kit.is_file() else cli.kit)
    if not cli.examples and not cli.kit:
        parser.error("Select --examples or --kit FILE")
