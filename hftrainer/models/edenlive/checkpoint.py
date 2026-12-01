"""Validate the pinned public release before interpreting any of its files."""

import hashlib
import json
from pathlib import Path


def verify(root, manifest):
    for name, entry in manifest.items():
        path = root / name
        if path.stat().st_size != entry["size"]:
            raise ValueError(f"Invalid size for {name}")
        expected = entry["digest"]
        hasher = (
            hashlib.sha256()
            if len(expected) == 64
            else hashlib.sha1(f"blob {entry['size']}\0".encode())
        )
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 << 20), b""):
                hasher.update(block)
        if hasher.hexdigest() != expected:
            raise ValueError(f"Invalid digest for {name}")


def official_manifest(model_size="5b"):
    if model_size not in {"5b", "14b"}:
        raise ValueError(f"Unknown EdenLive model size: {model_size}")
    name = "official.json" if model_size == "5b" else "official_14b.json"
    return json.loads(Path(__file__).with_name(name).read_text())
