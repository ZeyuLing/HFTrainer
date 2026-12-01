"""Official DeepSeek quantization dialects, checked without a full-size model."""
import json

import pytest
import torch
from safetensors.torch import save_file

from hftrainer.models.deepseek_v41 import checkpoint


def test_pinned_index_and_config_required(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="config"):
        checkpoint.audit_official_checkpoint(tmp_path)


@pytest.fixture
def release(tmp_path, monkeypatch):
    if not hasattr(torch, "float8_e8m0fnu"):
        pytest.skip("Reading official UE8M0 scales requires newer PyTorch")
    fp8 = torch.float8_e4m3fn
    ue8 = torch.float8_e8m0fnu
    fixture = {
        "layers.5.ffn.experts.1.w2.weight": torch.arange(16, dtype=torch.int8)
            .mul(17).flip(0).expand(3, -1).contiguous(),
        "layers.5.ffn.experts.1.w2.scale": torch.tensor([[2], [1], [.5]]).to(ue8),
        "layers.1.engram.embed.weight": torch.ones(35, 64).to(fp8),
        "layers.1.engram.embed.scale": torch.tensor([[2., 4.], [8., 16.]] * 18)[:35].to(ue8),
        "layers.5.attn.wo_b.weight": torch.full((64, 64), .5).to(fp8),
        "layers.5.attn.wo_b.scale": torch.tensor([[2., 1.], [8., .5]]).to(ue8),
        "image_start": torch.tensor([1.0031]),
        "vision.norm.weight": torch.tensor([.5, .25]).bfloat16(),
        "mtp.0.norm.weight": torch.ones(5, dtype=torch.bfloat16),
    }
    name = "model-00001-of-00001.safetensors"
    save_file(fixture, tmp_path / name)
    config = tmp_path / "config.json"
    index = tmp_path / "model.safetensors.index.json"
    config.write_text("{}")
    index.write_text(json.dumps({"weight_map": dict.fromkeys(fixture, name)}))

    # Use file metadata as expressed by the safetensors format. Production
    # digests are calculated from the pinned Hub config, index and 48 headers.
    import hashlib

    def sha(data):
        return hashlib.sha256(data).hexdigest()
    data = (tmp_path / name).read_bytes()
    header = json.loads(data[8:8 + int.from_bytes(data[:8], "little")])
    schema = {key: [value["dtype"], value["shape"]] for key, value in header.items()}
    monkeypatch.setattr(checkpoint, "CONFIG_SHA256", sha(config.read_bytes()))
    monkeypatch.setattr(checkpoint, "INDEX_SHA256", sha(index.read_bytes()))
    monkeypatch.setattr(checkpoint, "HEADER_SCHEMA_SHA256", checkpoint._digest_mapping(schema))
    monkeypatch.setattr(checkpoint, "SHARD_HASHES_SHA256", checkpoint._digest_mapping({name: sha(data)}))
    return tmp_path, fixture, name


def test_packed_experts_and_both_fp8_scale_layouts(release):
    root, source, _ = release
    values = {}
    for name, row, tensor in checkpoint.iter_dequantized_rows(root, rows_per_chunk=17, verify_payload=True):
        chunks = values.setdefault(name, [])
        assert row == sum(len(chunk) for chunk in chunks)
        chunks.append(tensor)
    values = {key: torch.cat(chunks) for key, chunks in values.items()}
    assert values.keys() == {key for key in source if not key.endswith(".scale")}
    fp4 = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6., 0., -.5, -1., -1.5, -2., -3., -4., -6.])
    expert = fp4.flip(0).repeat_interleave(2).expand(3, -1) * torch.tensor([[2.], [1.], [.5]])
    torch.testing.assert_close(values["layers.5.ffn.experts.1.w2.weight"], expert.bfloat16())
    scale = torch.tensor([[2., 1.], [8., .5]]).repeat_interleave(32, 0).repeat_interleave(32, 1)
    torch.testing.assert_close(values["layers.5.attn.wo_b.weight"], (.5 * scale).bfloat16())
    engram = torch.tensor([[2., 4.], [8., 16.]] * 18)[:35].repeat_interleave(32, 1)
    torch.testing.assert_close(values["layers.1.engram.embed.weight"], engram.bfloat16())
    torch.testing.assert_close(values["image_start"], source["image_start"])


def test_low_nibble_precedes_high_nibble():
    if not hasattr(torch, "float8_e8m0fnu"):
        pytest.skip("Reading official UE8M0 scales requires newer PyTorch")
    values = torch.full((1, 16), 0xb2, dtype=torch.uint8).view(torch.int8)
    scale = torch.ones(1, 1).to(torch.float8_e8m0fnu)
    result = checkpoint._dequantize("mtp.2.ffn.experts.0.w1.weight", values, scale, 0, torch.float32)
    torch.testing.assert_close(result, torch.tensor([[1., -1.5] * 16]))


def test_payload_hash_catches_value_changes(release):
    root, _, name = release
    with (root / name).open("r+b") as file:
        file.seek(-1, 2)
        last = file.read(1)[0]
        file.seek(-1, 2)
        file.write(bytes([last ^ 1]))
    checkpoint.audit_official_checkpoint(root)
    with pytest.raises(ValueError, match="LFS"):
        checkpoint.audit_official_checkpoint(root, verify_payload=True)


def test_audit_rejects_edited_index_and_missing_shard(release):
    root, _, shard = release
    (root / shard).unlink()
    with pytest.raises(ValueError, match="shard set"):
        checkpoint.audit_official_checkpoint(root)
    (root / "model.safetensors.index.json").write_text("{}")
    with pytest.raises(ValueError, match="index"):
        checkpoint.audit_official_checkpoint(root)


def _meta_model(tensors, *, skip=None):
    root = torch.nn.Module()
    for name, value in tensors.items():
        if name.endswith(".scale") or name.startswith("mtp.") or name == skip:
            continue
        parts = name.split(".")
        if name.startswith("vision."):
            parts.insert(0, "visual")
        module = root
        for part in parts[:-1]:
            if not hasattr(module, part):
                module.add_module(part, torch.nn.Module())
            module = getattr(module, part)
        shape = list(value.shape)
        if value.dtype == torch.int8:
            shape[-1] *= 2
        dtype = torch.float32 if value.dtype == torch.float32 else torch.bfloat16
        target = torch.empty(shape, dtype=dtype, device="meta")
        if name == "image_start":
            module.register_buffer(parts[-1], target)
        else:
            module.register_parameter(parts[-1], torch.nn.Parameter(target))
    return root


def test_load_meta_backbone_preserves_grads_buffers_and_omits_mtp(release):
    root, source, _ = release
    model = _meta_model(source)
    checkpoint.load_official_backbone(model, root, rows_per_chunk=17)
    expected = {}
    for key, _, chunk in checkpoint.iter_dequantized_rows(root, rows_per_chunk=13):
        expected.setdefault(key, []).append(chunk)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, torch.cat(expected[checkpoint._released_key(name)]))
    assert dict(model.named_buffers())["image_start"].dtype == torch.float32
    assert all(p.requires_grad and not p.is_meta for p in model.parameters())
    loss = sum(param.float().square().mean() for param in model.parameters())
    loss.backward()
    assert all(p.grad is not None for p in model.parameters())
    assert not hasattr(model, "mtp")


@pytest.mark.parametrize("defect", ["missing", "shape", "dtype", "aliased"])
def test_meta_ownership_checked_before_materialization(release, defect):
    root, source, _ = release
    model = _meta_model(source, skip="image_start" if defect == "missing" else None)
    if defect == "shape":
        model.image_start = torch.empty(2, device="meta")
    if defect == "dtype":
        model.image_start = model.image_start.bfloat16()
    if defect == "aliased":
        model.register_parameter("extra", next(model.parameters()))
    with pytest.raises(ValueError, match="ownership|shape mismatch|dtype mismatch"):
        checkpoint.load_official_backbone(model, root)
    assert all(v.is_meta for v in model.state_dict().values())


def test_meta_model_restored_after_mid_load_error(release, monkeypatch):
    root, source, _ = release
    model = _meta_model(source)
    initial = model.state_dict(keep_vars=True)
    original_iteration = checkpoint._iter_shard
    def fail(shard, names, dtype, rows_per_chunk, decode_device=None):
        if names == ["layers.5.attn.wo_b.weight"]:
            raise RuntimeError("Failed shard read")
        yield from original_iteration(shard, names, dtype, rows_per_chunk, decode_device)
    monkeypatch.setattr(checkpoint, "_iter_shard", fail)
    with pytest.raises(RuntimeError, match="Failed shard read"):
        checkpoint.load_official_backbone(model, root)
    assert all(initial[k] is v for k, v in model.state_dict(keep_vars=True).items())


def test_raw_e8m0_exponents_without_native_scale_dtype():
    # The least exponent is a subnormal in IEEE FP32. The reserved last
    # byte is NaN. Test both independently of PyTorch's native E8M0 support.
    scale = torch.tensor([[0, 1, 126, 127, 128, 253, 254, 255]], dtype=torch.uint8)
    weight = torch.ones(1, 32 * scale.numel()).to(torch.float8_e4m3fn)
    decoded = checkpoint._dequantize("layers.0.attn.wo_a.weight", weight, scale, 0, torch.float32)
    expected = torch.tensor([2. ** (i - 127) for i in (0, 1, 126, 127, 128, 253, 254)] + [float("nan")])
    torch.testing.assert_close(decoded[0, ::32], expected, rtol=0, atol=0, equal_nan=True)
