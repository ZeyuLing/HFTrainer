"""Training and causality regressions for the dense Qwen3.8 backbone."""
import json

import pytest
import torch

from safetensors.torch import save_file

from hftrainer.artifacts import config_from_pretrained
from hftrainer.models.qwen3_8 import Qwen38Bundle
from hftrainer.tasks.causal_language_modeling import CausalLMPipeline, CausalLMTrainer
from hftrainer.models.qwen3_8.network import Qwen38ForCausalLM
from hftrainer.models.qwen3_8.network.text import gated_delta_rule


def tiny_model():
    return Qwen38ForCausalLM({
        "vocab_size": 48, "hidden_size": 16, "intermediate_size": 32,
        "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1,
        "head_dim": 8, "layer_types": ["linear_attention", "full_attention"],
        "linear_conv_kernel_dim": 4, "linear_num_key_heads": 1, "linear_num_value_heads": 2,
        "linear_key_head_dim": 4, "linear_value_head_dim": 4, "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000000,
                            "partial_rotary_factor": 0.25, "mrope_section": [1, 0, 0]},
    })


@pytest.mark.parametrize("mode", ["full", "lora"])
def test_update_merge_and_strict_reload(mode, tmp_path):
    torch.manual_seed(37)
    source = tmp_path / "upstream"
    source.mkdir()
    initial = tiny_model()
    config = dict(initial.config, model_type="qwen3_5_text")
    (source / "config.json").write_text(json.dumps(config))
    save_file(initial.state_dict(), source / "model.safetensors")
    vocab = {f"word{i}": i for i in range(1, config["vocab_size"])}
    (source / "tokenizer.json").write_text(json.dumps({
        "model": {"type": "WordPiece", "unk_token": "[UNK]", "vocab": {"[UNK]": 0, **vocab}},
    }))
    overrides = {"trainable": True}
    if mode == "lora":
        overrides = dict(trainable="lora", lora_cfg=dict(rank=2, alpha=4, target_modules=["q_proj", "in_proj_qkv"]))
    bundle = Qwen38Bundle.from_pretrained(str(source), model_overrides=overrides)
    model = bundle.model
    trainable = dict((name, p) for name, p in model.named_parameters() if p.requires_grad)
    if mode == "lora":
        assert trainable and all(".lora_" in name for name in trainable)
    else:
        assert set(trainable) == set(dict(model.named_parameters()))
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    ids = torch.tensor([[1, 3, 6, 9, 12, 15]])
    batch = dict(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids)
    loss = CausalLMTrainer(bundle).train_step(batch)["loss"]
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable.values())
    torch.optim.AdamW(trainable.values(), lr=1e-3).step()
    changed = {name for name, p in model.named_parameters() if not torch.equal(before[name], p)}
    assert changed and changed <= set(trainable)
    if mode == "full":
        assert {"model.language_model.embed_tokens.weight", "lm_head.weight"} <= changed
        assert any(".linear_attn." in name for name in changed)
        assert any(".self_attn." in name for name in changed)
    model.eval()
    with torch.no_grad():
        expected = model(ids)
        prompt = "word1 word3 word6"
        completion = CausalLMPipeline(bundle)(prompt, max_new_tokens=3, do_sample=False)
        destination = tmp_path / "export"
        bundle.save_pretrained(destination)
        cfg = config_from_pretrained(destination)
        assert cfg.model.type == "Qwen38Bundle"
        restored_bundle = Qwen38Bundle.from_pretrained(str(destination)).eval()
        restored = restored_bundle.model
        torch.testing.assert_close(expected, restored(ids), atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(restored(ids[:, :3]), restored(ids)[:, :3], atol=2e-6, rtol=1e-5)
        assert CausalLMPipeline(restored_bundle)(prompt, max_new_tokens=3, do_sample=False) == completion


def test_chunk_boundary_matches_token_recurrence_and_gradients():
    torch.manual_seed(18)
    shape = (2, 73, 3, 5)
    q, k, v = [torch.randn(shape, requires_grad=True) for _ in range(3)]
    beta = torch.rand(shape[:-1], requires_grad=True)
    decay = (-torch.rand(shape[:-1]) * 8).requires_grad_()
    actual = gated_delta_rule(q, k, v, decay, beta)
    qn = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) * shape[-1] ** -0.5
    kn = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    state = q.new_zeros(shape[0], shape[2], shape[3], shape[3])
    sequence = []
    for position in range(shape[1]):
        state = state * decay[:, position, :, None, None].exp()
        key = kn[:, position, :, :, None]
        update = v[:, position, :, None, :] - key.transpose(-2, -1) @ state
        state = state + key @ (beta[:, position, :, None, None] * update)
        sequence.append((qn[:, position, :, None, :] @ state).squeeze(-2))
    expected = torch.stack(sequence, dim=1)
    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=1e-5)
    for left, right in zip(torch.autograd.grad(actual.square().sum(), (q, k, v, decay, beta)),
                           torch.autograd.grad(expected.square().sum(), (q, k, v, decay, beta))):
        torch.testing.assert_close(left, right, atol=6e-6, rtol=1e-4)
