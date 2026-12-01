"""Compare the local Preview model with pinned upstream safetensors headers."""
import argparse
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import subprocess

import torch

from hftrainer.models.magi2_preview import Magi2PreviewTransformer
from hftrainer.models.magi2_preview.checkpoint import INDEX_NAME, OFFICIAL_WEIGHTS_REVISION


ROOT = f"https://huggingface.co/sand-ai/MAGI-2-preview/resolve/{OFFICIAL_WEIGHTS_REVISION}"
HEADER_LIMIT = 65536


def check_shard(root, name, expected):
    payload = subprocess.check_output([
        "curl", "--fail", "--silent", "--show-error", "--location", "--retry", "2", "--max-time", "30",
        "--range", f"0-{HEADER_LIMIT - 1}", "--max-filesize", str(2 * HEADER_LIMIT),
        "--write-out", "%{http_code}", f"{root}/{name}",
    ])
    prefix, status = payload[:-3], payload[-3:]
    if status != b"206" or len(prefix) > HEADER_LIMIT:
        raise ValueError(f"{name} did not return the requested partial response")
    header_length = int.from_bytes(prefix[:8], "little")
    if not 0 < header_length <= len(prefix) - 8:
        raise ValueError(f"{name} has an incomplete safetensors header")
    header = json.loads(prefix[8:8 + header_length])
    header.pop("__metadata__", None)
    if header.keys() != expected.keys():
        raise ValueError(f"{name} does not match its pinned weight index")
    for key, info in header.items():
        tensor = expected[key]
        dtype = {torch.float32: "F32", torch.bfloat16: "BF16"}[tensor.dtype]
        if info["shape"] != list(tensor.shape) or info["dtype"] != dtype:
            raise ValueError(f"{name}: {key} does not match {list(tensor.shape)} / {dtype}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--component", choices=("preview", "refiner"), default="preview")
    component = parser.parse_args().component
    root = f"{ROOT}/{component}"
    raw_index = subprocess.check_output([
        "curl", "--fail", "--silent", "--show-error", "--location", "--retry", "2", "--max-time", "30",
        f"{root}/{INDEX_NAME}",
    ])
    index = json.loads(raw_index)["weight_map"]
    with torch.device("meta"):
        if component == "preview":
            model = Magi2PreviewTransformer()
        else:
            from hftrainer.models.magi2_preview.network.refiner import Magi2PreviewRefiner

            model = Magi2PreviewRefiner()
    expected = model.state_dict()
    if index.keys() != expected.keys():
        raise ValueError("The upstream index and local denoiser disagree on tensor keys")

    shards = defaultdict(dict)
    for key, name in index.items():
        shards[name][key] = expected[key]
    with ThreadPoolExecutor(max_workers=8) as executor:
        checks = [executor.submit(check_shard, root, name, keys) for name, keys in shards.items()]
        for check in checks:
            check.result()
    print(json.dumps({
        "component": component,
        "revision": OFFICIAL_WEIGHTS_REVISION,
        "index_sha256": hashlib.sha256(raw_index).hexdigest(),
        "tensors": len(index),
        "shards": len(shards),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
    }, indent=2))


if __name__ == "__main__":
    main()
