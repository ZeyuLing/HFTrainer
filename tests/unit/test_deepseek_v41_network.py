"""Reduced-size multimodal DeepSeek V4.1 backbone execution and gradient coverage."""
import pytest
import torch
from torch.nn import functional as F

from hftrainer.models.deepseek_v41.image_processor import image_token_types
from hftrainer.models.deepseek_v41.network import DeepSeekV41ForCausalLM
from hftrainer.models.lora import apply_lora


def tiny_config():
    return {
        "model_type": "deepseek_v41", "image_token_id": 63,
        "text_config": {
            "model_type": "deepseek_v41_text", "scoring_func": "sqrtsoftplus",
            "topk_method": "noaux_tc", "norm_topk_prob": True, "hidden_act": "silu",
            "num_key_value_heads": 1, "tie_word_embeddings": False, "attention_bias": False,
            "vocab_size": 64, "hidden_size": 32, "moe_intermediate_size": 32,
            "num_hidden_layers": 3, "num_attention_heads": 4, "head_dim": 8,
            "qk_rope_head_dim": 4, "q_lora_rank": 16, "o_lora_rank": 8,
            "o_groups": 2, "swiglu_limit": 10., "rms_norm_eps": 1e-6,
            "attention_dropout": 0., "initializer_range": .02, "max_position_embeddings": 64,
            "rope_theta": 10000., "rope_scaling": {}, "n_routed_experts": 2,
            "n_shared_experts": 1, "num_experts_per_tok": 2, "routed_scaling_factor": 1.5,
            "sliding_window": 4, "compress_ratios": [0, 2, 1], "compress_rope_theta": 160000.,
            "kv_source_layer_ids": [1, 2], "index_source_layer_ids": [1, 2],
            "index_n_heads": 2, "index_head_dim": 8, "index_topk": 2,
            "candidate_source_layer_id": 2, "candidate_topk_blocks": 2, "candidate_block_size": 2,
            "hc_mult": 2, "hc_sinkhorn_iters": 3, "hc_eps": 1e-6,
            "engram_layer_ids": [1], "engram_num_embeddings": [18], "engram_max_ngram_size": 2,
            "engram_vocab_size": 7, "engram_n_heads": 2, "engram_head_dim": 4,
            "engram_pad_token_id": 2, "engram_compressed_vocab_size": 64,
        },
        "vision_config": {
            "num_hidden_layers": 1, "hidden_size": 16, "num_attention_heads": 2,
            "intermediate_size": 24, "patch_size": 2, "rope_theta": 10000.,
            "downsample_ratio": 2, "max_image_tokens": 16, "min_pixels": 16, "max_wh_ratio": None,
        },
    }


class TinyTokenizer:
    def __len__(self):
        return 64

    def decode(self, ids, skip_special_tokens=False):
        return f"token-{ids[0]}"


@pytest.fixture
def model():
    torch.manual_seed(17)
    model = DeepSeekV41ForCausalLM(tiny_config())
    model.prepare_tokenizer(TinyTokenizer())
    return model


def _multimodal_inputs():
    types = image_token_types(1, 1).tolist()
    ids = torch.tensor([[3, 9, *[63 for _ in types], 11, 7, 13]])
    batch = dict(vision_token_types=torch.tensor([[-1, -1, *types, -1, -1, -1]]),
                 pixel_values=torch.linspace(-1., 1., 48, dtype=torch.bfloat16).view(4, 3, 2, 2),
                 image_grid_hws=torch.tensor([[2, 2]]))
    return ids, batch


def test_fp32_head_and_mixed_precision_runner_agree(model):
    ids, inputs = _multimodal_inputs()
    captured = []
    handle = model.lm_head.register_forward_pre_hook(lambda _, args: captured.append(args[0]))
    try:
        with torch.no_grad():
            baseline = model(ids, **inputs)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                autocast_output = model(ids, **inputs)
    finally:
        handle.remove()
    expected = F.linear(captured[0].float(), model.lm_head.weight.float())
    assert expected.dtype == baseline.dtype == torch.float32
    torch.testing.assert_close(baseline, expected, atol=0, rtol=0)
    torch.testing.assert_close(autocast_output, baseline, atol=0, rtol=0)


def test_full_multimodal_update_and_dense_reload(model):
    ids, inputs = _multimodal_inputs()
    logits = model(ids, **inputs)
    loss = F.cross_entropy(logits[:, :-1].flatten(0, 1).float(), ids[:, 1:].flatten())
    assert torch.isfinite(loss)
    loss.backward()
    params = dict(model.named_parameters())
    checked = [
        "layers.1.ffn.experts.0.w1.weight", "layers.1.ffn.experts.1.w2.weight",
        "layers.1.engram.embed.weight", "visual.vision.patch_embed.proj.weight",
        "visual.aligner.w2.weight", "layers.1.attn.wq_b.weight", "lm_head.weight",
    ]
    before = {name: params[name].detach().clone() for name in checked}
    for name in checked:
        grad = params[name].grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().max() > 0, name
    torch.optim.AdamW(model.parameters(), lr=.01).step()
    for name in checked:
        assert not torch.equal(params[name], before[name]), name
    fresh = DeepSeekV41ForCausalLM(tiny_config())
    fresh.load_state_dict(model.state_dict(), strict=True)
    fresh.prepare_tokenizer(TinyTokenizer())
    with torch.no_grad():
        torch.testing.assert_close(fresh(ids, **inputs), model(ids, **inputs), rtol=0, atol=0)


def test_lora_updates_and_right_padded_causal_inference(model):
    model.requires_grad_(False)
    apply_lora(model, dict(r=4, alpha=8, target_modules=["wq_a", "wo_b"]))
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in name for name, _ in trainable)
    ids = torch.tensor([[3, 5, 7, 9, 11]])
    logits = model(ids)
    F.cross_entropy(logits[:, :-1].flatten(0, 1).float(), ids[:, 1:].flatten()).backward()
    assert any(p.grad is not None and p.grad.abs().max() > 0 for _, p in trainable)
    torch.optim.SGD([p for _, p in trainable], lr=.1).step()
    with torch.no_grad():
        before = model(ids)
        pad = F.pad(ids, (0, 3), value=2)
        mask = F.pad(torch.ones_like(ids), (0, 3))
        full = model(pad, mask)
        torch.testing.assert_close(full[:, :ids.size(1)], before, rtol=.02, atol=.015)
        pred = before[:, -1].argmax(-1, keepdim=True)
        second = model(torch.cat((ids, pred), 1))
        torch.testing.assert_close(second[:, :ids.size(1)], before, rtol=.02, atol=.015)
        left_ids = F.pad(ids, (3, 0), value=2)
        left_mask = F.pad(torch.ones_like(ids), (3, 0))
        torch.testing.assert_close(model(left_ids, left_mask)[:, 3:], before, rtol=.02, atol=.015)
    mask[0, 1] = 0
    with pytest.raises(ValueError, match="contiguous"):
        model(pad, mask)


def test_multimodal_batch_matches_single_inputs(model):
    ids, inputs = _multimodal_inputs()
    ids2 = ids.clone()
    ids2[0, -1] = 18
    patches = inputs["pixel_values"]
    with torch.no_grad():
        expected = torch.cat((model(ids, **inputs), model(ids2, **{**inputs, "pixel_values": -patches})))
        got = model(torch.cat((ids, ids2)),
                    vision_token_types=inputs["vision_token_types"].expand(2, -1),
                    pixel_values=torch.cat((patches, -patches)), image_grid_hws=inputs["image_grid_hws"].expand(2, -1))
        torch.testing.assert_close(got, expected, rtol=.025, atol=.02)


def test_streamed_banks_match_dense_and_export(tmp_path, monkeypatch):
    import hashlib
    import json
    from safetensors.torch import save_file
    from hftrainer.models.deepseek_v41 import checkpoint, DeepSeekV41Bundle
    from hftrainer.models.deepseek_v41.bundle import LocalDeepSeekV41

    if not hasattr(torch, "float8_e8m0fnu"):
        pytest.skip("Reading official scales requires PyTorch with UE8M0 support")
    torch.manual_seed(34)
    cfg = tiny_config()
    cfg["text_config"]["engram_head_dim"] = 32
    cfg["quantization_config"] = {"quant_method": "fp8"}
    initial = DeepSeekV41ForCausalLM(cfg)
    root = tmp_path / "upstream"
    root.mkdir()
    config = json.dumps(cfg).encode()
    (root / "config.json").write_bytes(config)
    tensors = {}
    for path, target in initial.state_dict().items():
        name = checkpoint._released_key(path)
        weight = target
        if ".ffn.experts." in name:
            rows, cols = weight.shape
            weight = torch.randint(-128, 128, (rows, cols // 2), dtype=torch.int8)
            tensors[name.removesuffix(".weight") + ".scale"] = torch.full((rows, cols // 32), .03125).to(torch.float8_e8m0fnu)
        if name.endswith(".engram.embed.weight"):
            weight = weight.to(torch.float8_e4m3fn)
            tensors[name.removesuffix(".weight") + ".scale"] = torch.ones(len(weight), 1).to(torch.float8_e8m0fnu)
        tensors[name] = weight
    shard = "model-00001-of-00001.safetensors"
    save_file(tensors, root / shard)
    index = json.dumps({"weight_map": dict.fromkeys(tensors, shard)}).encode()
    (root / "model.safetensors.index.json").write_bytes(index)
    shard_data = (root / shard).read_bytes()
    header = json.loads(shard_data[8:8 + int.from_bytes(shard_data[:8], "little")])
    schema = {name: [v["dtype"], v["shape"]] for name, v in header.items()}
    monkeypatch.setattr(checkpoint, "HEADER_SCHEMA_SHA256", checkpoint._digest_mapping(schema))
    monkeypatch.setattr(checkpoint, "CONFIG_SHA256", hashlib.sha256(config).hexdigest())
    monkeypatch.setattr(checkpoint, "INDEX_SHA256", hashlib.sha256(index).hexdigest())
    # Export includes the standalone tokenizer. This fixture substitutes a fixed
    # hash vocabulary so it can test the small architecture with ordinary IDs.
    monkeypatch.setattr("hftrainer.tasks.causal_language_modeling.autoregressive_bundle.LocalTokenizer.from_pretrained",
                        lambda *a, **kw: TinyTokenizer())
    (root / "tokenizer.json").write_text("{}")
    dense = LocalDeepSeekV41.from_pretrained(root, bank_mode="dense")
    dense.prepare_tokenizer(TinyTokenizer())
    bundle = DeepSeekV41Bundle.from_pretrained(str(root), model_kwargs={"bank_mode": "streamed"},
        model_overrides={"trainable": "lora", "lora_cfg": {"r": 4, "alpha": 8, "target_modules": ["wq_a"]}})
    ids, inputs = _multimodal_inputs()
    with torch.no_grad():
        torch.testing.assert_close(bundle.model(ids, **inputs), dense(ids, **inputs), rtol=0, atol=0)
    loss = bundle.forward_logits(ids, torch.ones_like(ids), ids, **inputs).loss
    loss.backward()
    torch.optim.AdamW(bundle.trainable_parameters(), lr=.01).step()
    bundle.save_pretrained(tmp_path / "export")
    root.rename(tmp_path / "retired-source")
    reload = LocalDeepSeekV41.from_pretrained(tmp_path / "export")
    reload.prepare_tokenizer(TinyTokenizer())
    with torch.no_grad():
        torch.testing.assert_close(reload(ids, **inputs), bundle.model(ids, **inputs), rtol=0, atol=0)
    dense_reload = LocalDeepSeekV41.from_pretrained(tmp_path / "export", bank_mode="dense")
    dense_reload.prepare_tokenizer(TinyTokenizer())
    with torch.no_grad():
        torch.testing.assert_close(dense_reload(ids, **inputs), reload(ids, **inputs), rtol=0, atol=0)
    from hftrainer.models.deepseek_v41.offload import LocalOffloadedDeepSeekV41

    offloaded = LocalOffloadedDeepSeekV41.from_pretrained(tmp_path / "export", scratch_directory=tmp_path)
    offloaded.prepare_tokenizer(TinyTokenizer())
    with torch.no_grad():
        torch.testing.assert_close(offloaded(ids, **inputs), reload(ids, **inputs), rtol=0, atol=0)
    reload.requires_grad_(True)
    with pytest.raises(RuntimeError, match="requires bank_mode='dense'"):
        reload(ids, **inputs)



def test_offloaded_expert_projection_uses_same_quantized_inputs_and_gradients(model):
    import copy
    from hftrainer.models.deepseek_v41.offload import install_offload_modules

    offloaded = copy.deepcopy(model)
    install_offload_modules(offloaded)
    ids, inputs = _multimodal_inputs()
    outputs = []
    grads = []
    for net in (model, offloaded):
        result = net(ids, **inputs)
        result.square().mean().backward()
        outputs.append(result.detach())
        grads.append(net.layers[1].ffn.experts[0].w1.weight.grad.clone())
    torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
    torch.testing.assert_close(grads[0], grads[1], rtol=0, atol=0)
    assert torch.count_nonzero(grads[0]) > 0


def test_sparse_attention_rounding_and_padding():
    from hftrainer.models.deepseek_v41.network.sparse_attention import indexed_sparse_attention

    torch.manual_seed(41)
    q = torch.randn(1, 2, 2, 16, dtype=torch.bfloat16, requires_grad=True)
    kv = torch.randn(1, 90, 16, dtype=torch.bfloat16, requires_grad=True)
    sink = torch.tensor([.2, -.3], requires_grad=True)
    # The second block has a new maximum. Padded queries have no valid slots.
    indices = torch.arange(90, dtype=torch.long).expand(1, 2, -1).clone()
    indices[:, 1] = -1
    got = indexed_sparse_attention(q, kv, sink, indices, scale=.25)
    expected = []
    for head in range(2):
        scores = (q[0, 0, head].double() @ kv[0].double().T * .25).float()
        left, right = scores[:64], scores[64:]
        a, b = left.max(), scores.max()
        l, r = (left-a).exp(), (right-b).exp()
        factor = (a-b).exp()
        num = (l.bfloat16().double() @ kv[0,:64].double())*factor + r.bfloat16().double() @ kv[0,64:].double()
        den = l.sum()*factor + r.sum() + (sink[head]-b).exp()
        expected.append((num / den).bfloat16())
    torch.testing.assert_close(got[0,0], torch.stack(expected), atol=0, rtol=0)
    assert not got[0,1].count_nonzero()
    dq, dk, ds = torch.autograd.grad(got.float().sum(), (q, kv, sink))
    assert all(torch.isfinite(v).all() for v in (dq, dk, ds))
    assert not dq[0,1].count_nonzero()
