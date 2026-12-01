"""Strict local storage for the Preview denoiser."""
import json
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .network import Magi2PreviewTransformer


INDEX_NAME = "model.safetensors.index.json"
OFFICIAL_WEIGHTS_REVISION = "2dea51b64db47ee5b4402d36fd90829a0c58913b"


def load_transformer(directory, config, *, use_router_ema=False, transformer_type=Magi2PreviewTransformer):
    root = Path(directory)
    weight_map = json.loads((root / INDEX_NAME).read_text())["weight_map"]
    with torch.device("meta"):
        model = transformer_type(config)
    expected = model.state_dict()
    if weight_map.keys() != expected.keys():
        missing = sorted(expected.keys() - weight_map.keys())
        unexpected = sorted(weight_map.keys() - expected.keys())
        raise ValueError(f"Invalid MAGI-2 checkpoint keys: missing={missing}, unexpected={unexpected}")

    shards = defaultdict(set)
    for key, name in weight_map.items():
        if not isinstance(name, str) or Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError(f"Invalid MAGI-2 shard name: {name!r}")
        shards[name].add(key)

    state = {}
    for name, keys in shards.items():
        path = root / name
        with safe_open(str(path), framework="pt", device="cpu") as shard:
            if set(shard.keys()) != keys:
                raise ValueError(f"MAGI-2 index does not match shard {path.name}")
            for key in keys:
                tensor = shard.get_tensor(key)
                target = expected[key]
                if tensor.shape != target.shape or tensor.dtype != target.dtype:
                    raise ValueError(
                        f"Invalid MAGI-2 tensor {key}: expected {target.shape} / {target.dtype}, "
                        f"got {tensor.shape} / {tensor.dtype}"
                    )
                state[key] = tensor
    if use_router_ema:
        # Keep the two buffers independent when training and saving the native artifact.
        for key in state:
            if key.endswith(".router.expert_bias"):
                state[key] = state[f"{key}_ema"].clone()
    model.load_state_dict(state, strict=True, assign=True)
    return model


def save_transformer(model, directory, *, max_shard_bytes=4_000_000_000):
    if max_shard_bytes <= 0:
        raise ValueError("max_shard_bytes must be positive")
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    shards = [{}]
    shard_bytes = 0
    for key, tensor in model.state_dict().items():
        size = tensor.numel() * tensor.element_size()
        if shards[-1] and shard_bytes + size > max_shard_bytes:
            shards.append({})
            shard_bytes = 0
        shards[-1][key] = tensor
        shard_bytes += size

    weight_map = {}
    for index, tensors in enumerate(shards, 1):
        name = f"model-{index:05d}-of-{len(shards):05d}.safetensors"
        save_file({key: tensor.detach().cpu().contiguous() for key, tensor in tensors.items()}, str(root / name))
        weight_map.update(dict.fromkeys(tensors, name))
    (root / INDEX_NAME).write_text(json.dumps({"weight_map": weight_map}, sort_keys=True, indent=2) + "\n")
