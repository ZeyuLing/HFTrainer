import json

import pytest
import torch
from mmengine.config import Config
from PIL import Image
from safetensors.torch import save_file

from hftrainer.datasets.instruction_sft import BeansImageSFTDataset
from hftrainer.models.deepseek_v41 import DeepSeekV41Bundle
from hftrainer.models.qwen3_8 import Qwen38Bundle
from hftrainer.models.qwen3_8.network import Qwen38ForCausalLM
from hftrainer.tasks.causal_language_modeling import CausalLMTrainer


def prepare_assets(root, family):
    specials = (["<|im_start|>", "<|im_end|>", "<|image_pad|>", "<|vision_start|>", "<|vision_end|>"]
                if family == "qwen3_8" else
                ["<｜User｜>", "<｜end▁of▁sentence｜>", "<｜deepseek_image｜>", "<｜Assistant｜>", "<｜begin▁of▁sentence｜>"])
    vocab = {"[UNK]": 0, "healthy": 1, **{token: idx for idx, token in enumerate(specials, 2)}}
    (root / "tokenizer.json").write_text(json.dumps(dict(
        model={"type": "WordPiece", "vocab": vocab, "unk_token": "[UNK]"},
        added_tokens=[dict(content=token, id=vocab[token], special=True) for token in specials],
    )))
    (root / "tokenizer_config.json").write_text(json.dumps(dict(unk_token="[UNK]", eos_token=specials[1])))
    if family == "qwen3_8":
        config = {
            "model_type": "qwen3_5", "image_token_id": 4, "video_token_id": 7,
            "text_config": dict(vocab_size=8, hidden_size=16, intermediate_size=24,
                                num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                                head_dim=8, layer_types=["linear_attention", "full_attention"],
                                linear_conv_kernel_dim=4, linear_num_key_heads=1, linear_num_value_heads=2,
                                linear_key_head_dim=4, linear_value_head_dim=4, hidden_act="silu",
                                rms_norm_eps=1e-6, rope_parameters=dict(rope_theta=10000,
                                    partial_rotary_factor=0.25, mrope_section=[1, 0, 0])),
            "vision_config": dict(hidden_size=16, depth=1, num_heads=2, intermediate_size=24,
                                  out_hidden_size=16, patch_size=2, temporal_patch_size=2,
                                  spatial_merge_size=2, in_channels=3, num_position_embeddings=16,
                                  hidden_act="gelu_pytorch_tanh"),
        }
        (root / "preprocessor_config.json").write_text(json.dumps(dict(size=dict(shortest_edge=16, longest_edge=64))))
    else:
        config = {
            "model_type": "deepseek_v41", "image_token_id": 4, "text_config": {"hidden_size": 16},
            "vision_config": dict(num_hidden_layers=1, hidden_size=16, num_attention_heads=2,
                                  intermediate_size=24, patch_size=2, rope_theta=10000,
                                  downsample_ratio=2, max_image_tokens=16, min_pixels=16, max_wh_ratio=None),
        }
    (root / "config.json").write_text(json.dumps(config))
    return config


@pytest.mark.parametrize("family,bundle_cls", [
    ("qwen3_8", Qwen38Bundle), ("deepseek_v41", DeepSeekV41Bundle),
])
def test_beans_images_assistant_only_labels_and_recipe(tmp_path, repo_root, family, bundle_cls):
    config = prepare_assets(tmp_path, family)
    split = tmp_path / "train"
    split.mkdir()
    Image.new("RGB", (8, 6), (40, 60, 80)).save(split / "leaf.png")
    (split / "metadata.jsonl").write_text(json.dumps(dict(image="leaf.png", class_name="healthy")))
    recipe = Config.fromfile(repo_root / "configs" / family / "train_vision.py")
    assert recipe.model.from_pretrained.model_overrides.trainable is True
    assert recipe.train_dataloader.batch_size == 1
    assert recipe.train_dataloader.bundle_type == bundle_cls.__name__
    dataset = BeansImageSFTDataset(split, tmp_path, bundle_cls.__name__, max_length=256)
    batch = dataset.collate_fn([dataset[0]])
    assert torch.equal(batch["labels"][0, -2:], torch.tensor([1, 3]))
    assert (batch["labels"][0, :-2] == -100).all()
    assert batch["pixel_values"].numel() > 0
    if family == "deepseek_v41":
        assert batch["vision_token_types"].shape == batch["input_ids"].shape
        assert (batch["vision_token_types"][0, -2:] == -1).all()
        assert batch["image_grid_hws"].shape == (1, 2)
        return
    torch.manual_seed(12)
    save_file(Qwen38ForCausalLM(config).state_dict(), tmp_path / "model.safetensors")
    bundle = bundle_cls.from_pretrained(str(tmp_path))
    loss = CausalLMTrainer(bundle).train_step(batch)["loss"]
    loss.backward()
    gradient = bundle.model.model.visual.patch_embed.proj.weight.grad
    assert gradient is not None and gradient.abs().max() > 0 and torch.isfinite(gradient).all()
    torch.optim.AdamW(bundle.parameters(), lr=1e-4).step()
    dest = tmp_path / "trained"
    bundle.save_pretrained(dest)
    restored = bundle_cls.from_pretrained(str(dest))
    with torch.no_grad():
        torch.testing.assert_close(CausalLMTrainer(bundle).train_step(batch)["loss"],
                                   CausalLMTrainer(restored).train_step(batch)["loss"], rtol=0, atol=0)
