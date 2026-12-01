"""Sharded safetensors for locally registered autoregressive backbones."""
import json
import struct
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def load_shards(model, directory, *, auxiliary_prefix=None):
    root = Path(directory)
    index = root / "model.safetensors.index.json"
    groups = defaultdict(set)
    if index.exists():
        for key, name in json.loads(index.read_text())["weight_map"].items():
            if Path(name).name != name or not name.endswith(".safetensors"):
                raise ValueError(f"Invalid weight shard {name!r}")
            groups[name].add(key)
    else:
        with safe_open(root / "model.safetensors", framework="pt") as handle:
            groups["model.safetensors"] = set(handle.keys())
    targets = model.state_dict(keep_vars=True)
    seen = set()
    for name, keys in groups.items():
        with safe_open(root / name, framework="pt", device="cpu") as handle:
            if set(handle.keys()) != keys:
                raise ValueError(f"Weight index disagrees with {name}")
            for key in keys:
                if auxiliary_prefix and key.startswith(auxiliary_prefix):
                    continue
                target = targets.get(key)
                if target is None or list(target.shape) != handle.get_slice(key).get_shape():
                    raise ValueError(f"Unexpected weight or shape for {key}")
                value = handle.get_tensor(key)
                if not value.is_floating_point() or value.element_size() < 2:
                    raise ValueError(f"Unsupported native weight dtype for {key}: {value.dtype}")
                owner, _, field = key.rpartition(".")
                module = model.get_submodule(owner)
                if isinstance(target, torch.nn.Parameter):
                    value = torch.nn.Parameter(value, requires_grad=target.requires_grad)
                setattr(module, field, value)
                seen.add(key)
    missing = set(targets) - seen
    if missing:
        raise ValueError(f"Missing network weights: {sorted(missing)[:5]}")


def save_shards(model, root, limit=2_000_000_000):
    """Keep at most one shard of materialized CPU tensors in memory."""
    weights = model.state_dict()
    groups, group, size = [], [], 0
    total = 0
    for key, value in weights.items():
        nbytes = value.numel() * value.element_size()
        if size and size + nbytes > limit:
            groups.append(group)
            group, size = [], 0
        group.append(key)
        size += nbytes
        total += nbytes
    if group:
        groups.append(group)
    index = {}
    for number, keys in enumerate(groups, 1):
        name = f"model-{number:05}-of-{len(groups):05}.safetensors"
        if len(keys) == 1 and weights[keys[0]].nbytes > limit:
            key = keys[0]
            _save_large_tensor(weights[key], key, root / name)
            index[key] = name
            continue
        tensors = {}
        pointers = set()
        for key in keys:
            value = weights[key].detach().cpu().contiguous()
            pointer = value.untyped_storage().data_ptr()
            if pointer in pointers:
                value = value.clone()
            pointers.add(pointer)
            tensors[key] = value
            index[key] = name
        save_file(tensors, root / name)
    (root / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": total}, "weight_map": index,
    }, sort_keys=True, indent=2) + "\n")


def _save_large_tensor(value, key, path):
    """Serialize a single oversized contiguous matrix using bounded host memory."""
    dtypes = {torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32", torch.float64: "F64"}
    header = json.dumps({key: {"dtype": dtypes[value.dtype], "shape": list(value.shape),
                              "data_offsets": [0, value.nbytes]}}, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    # Row slices also support non-contiguous matrices without copying the full value.
    data = value.detach()
    if not data.ndim:
        data = data.reshape(1)
    rows = max(1, (32 << 20) // max(1, data[0].nbytes))
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(header)))
        handle.write(header)
        for block in data.split(rows):
            handle.write(memoryview(block.contiguous().cpu().view(torch.uint8).numpy()).cast("B"))
