"""Read the official DeepSeek-V4.1-Flash quantized checkpoint in bounded row chunks.

Pinned source: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/314113f8a7dadb388215396ba5fbee2c610a04d6
The audit verifies the index and tensor header schema. Set verify_payload=True to
also hash the 510 GB of shard payloads against the upstream LFS objects.
"""

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import torch
from .shard import OfficialShard


OFFICIAL_REVISION = "314113f8a7dadb388215396ba5fbee2c610a04d6"
CONFIG_SHA256 = "8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879"
INDEX_SHA256 = "74b0686a3d2891980d5e303251b075a3bccae2c2ff650747db2620a649b98fa8"
HEADER_SCHEMA_SHA256 = "38cf89ad50616da8549dd347208602c18b1967d244caf06fda5a6d5871f1c7b1"
SHARD_HASHES_SHA256 = "b063f5f38868abb6d04ee248cb5550d646c7154d4d1075bbeb1625c95fb73efe"
_BLOCK = 32
_FP4_VALUES = (0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6)


def _digest_mapping(mapping):
    serialized = json.dumps(mapping, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(serialized).hexdigest()


def audit_official_checkpoint(directory, *, verify_payload=False):
    """Return shard-to-keys mapping after checking the complete pinned release."""
    shards, _ = _audited_schema(Path(directory), verify_payload)
    return shards


def _audited_schema(root, verify_payload):
    if hashlib.sha256((root / "config.json").read_bytes()).hexdigest() != CONFIG_SHA256:
        raise ValueError("DeepSeek V4.1 config differs from the pinned official file")
    index = (root / "model.safetensors.index.json").read_bytes()
    if hashlib.sha256(index).hexdigest() != INDEX_SHA256:
        raise ValueError("DeepSeek V4.1 index differs from the pinned official file")

    shards = defaultdict(list)
    for name, shard in json.loads(index)["weight_map"].items():
        shards[shard].append(name)
    if set(shards) != {file.name for file in root.glob("*.safetensors")}:
        raise ValueError("DeepSeek V4.1 official checkpoint shard set differs from index")

    schema = {}
    hashes = {}
    for filename, names in shards.items():
        path = root / filename
        with OfficialShard(path) as shard:
            if set(shard.keys()) != set(names):
                raise ValueError(f"DeepSeek V4.1 index differs from {filename}")
            for name in names:
                header = shard.get_slice(name)
                schema[name] = [header.get_dtype(), header.get_shape()]
        if verify_payload:
            hasher = hashlib.sha256()
            with path.open("rb") as source:
                for chunk in iter(lambda: source.read(8 << 20), b""):
                    hasher.update(chunk)
            hashes[filename] = hasher.hexdigest()
    if _digest_mapping(schema) != HEADER_SCHEMA_SHA256:
        raise ValueError("DeepSeek V4.1 tensor shapes or dtypes differ from official release")
    if verify_payload and _digest_mapping(hashes) != SHARD_HASHES_SHA256:
        raise ValueError("DeepSeek V4.1 shard hashes differ from the official LFS objects")
    return dict(shards), schema


def _rows_per_scale(name, dtype):
    if dtype == "I8" or name.endswith(".engram.embed.weight"):
        # Packed routed experts and Engram embeddings each scale a single row.
        return 1
    return _BLOCK


def _dequantize(name, weight, scale, start_row, dtype):
    """Decode rows using the published E2M1 nibble order and E8M0 multipliers."""
    if scale.dtype not in (torch.uint8, getattr(torch, "float8_e8m0fnu", None)):
        raise ValueError(f"Expected UE8M0 scale for {name}")
    if weight.ndim != 2 or scale.ndim != 2:
        raise ValueError(f"Expected matrix weight and scales for {name}")
    if weight.dtype == torch.int8:
        if ".ffn.experts." not in name:
            raise ValueError(f"Unexpected packed expert weight {name}")
        packed = weight.view(torch.uint8)
        codebook = torch.tensor(_FP4_VALUES, dtype=torch.float32, device=weight.device)
        values = torch.stack(
            (codebook[(packed & 15).long()], codebook[(packed >> 4).long()]), dim=-1
        ).flatten(-2)
        row_block = 1
    elif weight.dtype == torch.float8_e4m3fn:
        values = weight.float()
        row_block = _rows_per_scale(name, "F8_E4M3")
    else:
        raise ValueError(f"Unexpected quantized weight dtype {weight.dtype} for {name}")
    nrows, width = values.shape
    offset = start_row % row_block
    expected = ((offset + nrows + row_block - 1) // row_block, width // _BLOCK)
    if width % _BLOCK or tuple(scale.shape) != expected:
        raise ValueError(f"Wrong scale shape for {name}: expected {expected}, got {scale.shape}")
    if scale.dtype == torch.uint8:
        exponent = scale.to(torch.int32)
        bits = exponent << 23
        # E8M0 byte 0 encodes 2**-127 (subnormal in FP32), and 255
        # encodes NaN. All other exponents are the FP32 biased exponent.
        bits = torch.where(exponent == 0, 0x00400000, bits)
        bits = torch.where(exponent == 255, 0x7fc00000, bits)
        factors = bits.contiguous().view(torch.float32)
    else:
        factors = scale.float()
    if row_block > 1:
        factors = factors.repeat_interleave(row_block, dim=0)[offset:offset + nrows]
    return (values.unflatten(-1, (-1, _BLOCK)) * factors.unsqueeze(-1)).flatten(-2).to(dtype)


def _iter_shard(shard, names, dtype, rows_per_chunk, decode_device=None):
    for name in names:
        if name.endswith(".scale"):
            continue
        view = shard.get_slice(name)
        stored_dtype = view.get_dtype()
        quantized = stored_dtype in ("I8", "F8_E4M3")
        if quantized:
            scale_view = shard.get_slice(name.removesuffix(".weight") + ".scale")
            row_block = _rows_per_scale(name, stored_dtype)
        nrows = view.get_shape()[0]
        for start in range(0, nrows, rows_per_chunk):
            end = min(start + rows_per_chunk, nrows)
            tensor = view[start:end]
            if quantized:
                scale = scale_view[start // row_block:(end + row_block - 1) // row_block]
                if decode_device is not None:
                    tensor, scale = tensor.to(decode_device), scale.to(decode_device)
                tensor = _dequantize(name, tensor, scale, start, dtype)
            elif tensor.dtype == torch.bfloat16:
                tensor = tensor.to(dtype)
            yield name, start, tensor


def iter_dequantized_rows(directory, *, dtype=torch.bfloat16, rows_per_chunk=256,
                          verify_payload=False):
    """Yield (official parameter name, first row, dense chunk) in shard order.

    Includes vision, Engram and MTP. FP32 source tensors keep their precision.
    Trainable masters should be constructed by the receiving model or exporter.
    UE8M0 scales are decoded from their on-disk bytes.
    """
    if rows_per_chunk < 1 or dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("Expected positive rows_per_chunk and a BF16 or FP32 output dtype")
    root = Path(directory)
    shards = audit_official_checkpoint(root, verify_payload=verify_payload)
    for filename, names in shards.items():
        with OfficialShard(root / filename) as shard:
            yield from _iter_shard(shard, names, dtype, rows_per_chunk)


def _released_key(name):
    if name.startswith("embed_tokens."):
        return "embed." + name.removeprefix("embed_tokens.")
    if name.startswith("lm_head."):
        return "head." + name.removeprefix("lm_head.")
    if name.endswith(".sinks_param.weight"):
        return name.removesuffix(".sinks_param.weight") + ".attn_sink"
    name = name.removeprefix("visual.")
    return re.sub(r"^(layers\.\d+)\.(attn|ffn)_hc\.(fn|base|scale)$", r"\1.hc_\2_\3", name)


def _backbone_slots(model, schema):
    slots = {}
    ids = set()
    for path, tensor in model.state_dict(keep_vars=True).items():
        name = _released_key(path)
        if name in slots or id(tensor) in ids:
            raise ValueError(f"Duplicate DeepSeek V4.1 weight ownership at {path}")
        if not tensor.is_meta:
            raise ValueError(f"Expected a meta destination for {path}")
        parent_path, _, attr = path.rpartition(".")
        module = model.get_submodule(parent_path)
        if getattr(module, attr) is not tensor:
            raise ValueError(f"Expected a registered parameter or buffer at {path}")
        slots[name] = (module, attr, tensor)
        ids.add(id(tensor))

    backbone = {name for name in schema if not name.startswith("mtp.") and not name.endswith(".scale")}
    if slots.keys() != backbone:
        missing = sorted(backbone - slots.keys())[:8]
        extra = sorted(slots.keys() - backbone)[:8]
        raise ValueError(f"DeepSeek V4.1 backbone ownership mismatch: missing={missing}, extra={extra}")
    for name, (_, _, target) in slots.items():
        stored_dtype, logical_shape = schema[name]
        if stored_dtype == "I8":
            logical_shape = [logical_shape[0], logical_shape[1] * 2]
        if tuple(logical_shape) != tuple(target.shape):
            raise ValueError(f"DeepSeek V4.1 shape mismatch at {name}: {logical_shape} vs {target.shape}")
        if target.dtype not in (torch.float32, torch.bfloat16) or (
            stored_dtype == "F32" and target.dtype != torch.float32
        ):
            raise ValueError(f"DeepSeek V4.1 dtype mismatch at {name}: {stored_dtype} to {target.dtype}")
    return slots


class FrozenBanks:
    """Read only the routed expert or hashed Engram rows selected by the current batch."""

    def __init__(self, directory, shards):
        self.directory = Path(directory)
        self.weight_map = {name: filename for filename, names in shards.items() for name in names}
        self.readers = {}

    def _pair(self, name):
        filename = self.weight_map[name]
        if filename not in self.readers:
            self.readers[filename] = OfficialShard(self.directory / filename)
        reader = self.readers[filename]
        return reader.get_tensor(name), reader.get_tensor(name.removesuffix(".weight") + ".scale")

    def expert(self, layer, index, projection, reference):
        name = f"layers.{layer}.ffn.experts.{index}.{projection}.weight"
        weight, scale = self._pair(name)
        return _dequantize(name, weight.to(reference.device), scale.to(reference.device), 0, reference.dtype)

    def embedding(self, layer, indices, reference):
        name = f"layers.{layer}.engram.embed.weight"
        weight, scale = self._pair(name)
        rows = indices.flatten().to(device="cpu")
        # Index the storage bytes since PyTorch CPU advanced indexing has
        # limited float8 support. Only selected rows cross the device boundary.
        w = weight.view(torch.uint8)[rows].view(weight.dtype).to(reference.device)
        s = scale.view(torch.uint8)[rows].view(scale.dtype).to(reference.device)
        decoded = _dequantize(name, w, s, 0, reference.dtype)
        return decoded.reshape(*indices.shape, -1)


def _is_bank_weight(name):
    return ".ffn.experts." in name or name.endswith(".engram.embed.weight")


@torch.no_grad()
def load_official_backbone(model, directory, *, device="cpu", rows_per_chunk=256, verify_payload=False,
                           stream_banks=False, bank_storage=None, decode_device=None):
    """Materialize a meta backbone, preserving gradients, registered buffers and FP32 parameters.

    Every vision/text/Engram/expert weight must have exactly one owner. The three
    auxiliary MTP layers are specific to speculative decoding and are excluded.
    One destination tensor is allocated for each slot and filled in row chunks.
    The caller can safely retry with the same meta module if loading fails.
    """
    if rows_per_chunk < 1 or torch.device(device).type == "meta":
        raise ValueError("Expected positive rows_per_chunk and a concrete device")
    root = Path(directory)
    shards, schema = _audited_schema(root, verify_payload)
    slots = _backbone_slots(model, schema)
    installed = []
    try:
        for filename, names in shards.items():
            with OfficialShard(root / filename) as shard:
                for name in names:
                    if name not in slots or (stream_banks and _is_bank_weight(name)):
                        continue
                    module, attr, original = slots[name]
                    dest = (bank_storage.allocate(name, original)
                            if bank_storage is not None and _is_bank_weight(name)
                            else torch.empty_like(original, device=device))
                    for _, start, chunk in _iter_shard(shard, [name], dest.dtype, rows_per_chunk, decode_device):
                        dest.narrow(0, start, len(chunk)).copy_(chunk)
                    if isinstance(original, torch.nn.Parameter):
                        dest = torch.nn.Parameter(dest, requires_grad=original.requires_grad)
                    else:
                        dest.requires_grad_(original.requires_grad)
                    setattr(module, attr, dest)
                    installed.append(name)
    except BaseException:
        for name in installed:
            module, attr, original = slots[name]
            setattr(module, attr, original)
        raise
    if stream_banks:
        banks = FrozenBanks(root, shards)
        for layer_id, layer in enumerate(model.layers):
            layer.ffn.experts = None
            layer.ffn.frozen_banks = banks
            layer.ffn.layer_id = layer_id
            if layer.engram is not None:
                layer.engram.embed = None
                layer.engram.frozen_banks = banks
        model.frozen_banks = banks
        model.requires_grad_(False)
    return model
