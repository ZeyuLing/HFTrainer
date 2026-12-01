"""Compare the local Qwen3.8 stack with an isolated Transformers 5.8.1 reference.

Run `reference DIR` in a reference environment and `compare DIR` in a native
HFTrainer environment. This uses tiny random weights, checks both language and
vision gradients, and does not measure released-weight quality or performance.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file


def tiny_config():
    return {
        "model_type": "qwen3_5",
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "image_token_id": 60,
        "video_token_id": 61,
        "vision_start_token_id": 58,
        "vision_end_token_id": 59,
        "tie_word_embeddings": False,
        "text_config": {
            "model_type": "qwen3_5_text",
            "vocab_size": 64, "hidden_size": 32, "intermediate_size": 48,
            "num_hidden_layers": 4, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 32, "attention_bias": False,
            "layer_types": ["linear_attention"] * 3 + ["full_attention"],
            "linear_conv_kernel_dim": 4, "linear_num_key_heads": 2,
            "linear_num_value_heads": 6, "linear_key_head_dim": 8,
            "linear_value_head_dim": 4, "max_position_embeddings": 256,
            "rms_norm_eps": 1e-6, "hidden_act": "silu",
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000000,
                                "partial_rotary_factor": 0.25, "mrope_interleaved": True,
                                "mrope_section": [2, 1, 1]},
            "pad_token_id": 0, "eos_token_id": 2, "use_cache": False,
            "tie_word_embeddings": False,
        },
        "vision_config": {
            "model_type": "qwen3_5", "depth": 2, "num_heads": 4, "hidden_size": 32,
            "intermediate_size": 48, "out_hidden_size": 32, "patch_size": 2,
            "temporal_patch_size": 2, "spatial_merge_size": 2,
            "num_position_embeddings": 64, "in_channels": 3,
            "hidden_act": "gelu_pytorch_tanh", "deepstack_visual_indexes": [],
        },
    }


def examples():
    ids = torch.tensor([[1, 13, 9, 42, 11, 12, 7], [0, 0, 1, 42, 9, 12, 5]])
    text = {"input_ids": ids, "attention_mask": ids.ne(0).long()}
    # An asymmetric grid exercises both spatial axes and the transition back to text.
    image_ids = torch.tensor([[1, 58] + [60] * 6 + [59, 42, 7]])
    image = dict(input_ids=image_ids, attention_mask=torch.ones_like(image_ids),
                 image_grid_thw=torch.tensor([[1, 4, 6]]),
                 pixel_values=torch.linspace(-1, 1, 24 * 24).reshape(24, 24))
    video_ids = torch.tensor([[1, 58] + [61] * 4 + [59, 8, 58] + [61] * 4 + [59, 7]])
    video = dict(input_ids=video_ids, attention_mask=torch.ones_like(video_ids),
                 video_grid_thw=torch.tensor([[2, 4, 4]]),
                 pixel_values_videos=torch.linspace(1, -1, 32 * 24).reshape(32, 24))
    return text, image, video


def measurements(forward, model):
    text, image, video = examples()
    text_out = forward(**text)
    image_out = forward(**image)
    video_out = forward(**video)
    outputs = {"video_logits": video_out.detach(), "text_logits": text_out[text["attention_mask"].bool()].detach(),
               "image_logits": image_out.detach()}
    # Use text next-token labels and a text continuation after the image. The
    # latter sends gradients through the entire vision encoder and merger.
    labels = text["input_ids"][:, 1:].clone()
    labels[~(text["attention_mask"][:, 1:] & text["attention_mask"][:, :-1]).bool()] = -100
    loss = F.cross_entropy(text_out[:, :-1].flatten(0, 1), labels.flatten())
    loss = loss + F.cross_entropy(image_out[:, -3:-1].flatten(0, 1), image["input_ids"][:, -2:].flatten())
    loss = loss + F.cross_entropy(video_out[:, -2], video["input_ids"][:, -1])
    loss.backward()
    outputs["loss"] = loss.detach()
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            raise AssertionError(f"No gradient for {name}")
        outputs["grad." + name] = parameter.grad.detach().contiguous()
    with torch.inference_mode():
        ids = text["input_ids"][:1]
        for _ in range(4):
            logits = forward(input_ids=ids, attention_mask=torch.ones_like(ids))
            ids = torch.cat((ids, logits[:, -1].argmax(dim=-1, keepdim=True)), dim=1)
        outputs["greedy_ids"] = ids
    return outputs


def run_reference(folder):
    import transformers
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    if transformers.__version__ != "5.8.1":
        raise ValueError("Reference generation requires transformers==5.8.1")
    config = tiny_config()
    ref_config = Qwen3_5Config(**config, attn_implementation="eager")
    model = Qwen3_5ForConditionalGeneration(ref_config).eval()

    def forward(**kwargs):
        if "pixel_values" in kwargs:
            kwargs["mm_token_type_ids"] = kwargs["input_ids"].eq(config["image_token_id"]).long()
        if "pixel_values_videos" in kwargs:
            kwargs["mm_token_type_ids"] = kwargs["input_ids"].eq(config["video_token_id"]).long() * 2
        return model(**kwargs, use_cache=False).logits

    measurements_ref = measurements(forward, model)
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps(config, indent=2))
    save_file(model.state_dict(), folder / "model.safetensors")
    save_file(measurements_ref, folder / "expected.safetensors",
              metadata={"transformers": transformers.__version__, "torch": torch.__version__})
    print(f"Saved {len(measurements_ref)} reference tensors to {folder}")


def compare(folder, report_path):
    from hftrainer.models.qwen3_8.network import Qwen38ForCausalLM

    model = Qwen38ForCausalLM(json.loads((folder / "config.json").read_text())).eval()
    model.load_state_dict(load_file(folder / "model.safetensors"), strict=True)
    actual = measurements(model, model)
    expected = load_file(folder / "expected.safetensors")
    if actual.keys() != expected.keys():
        raise AssertionError(f"Unmatched tensors: {actual.keys() ^ expected.keys()}")
    errors = {}
    for name, output in actual.items():
        torch.testing.assert_close(output, expected[name], rtol=2e-4, atol=3e-6,
                                   msg=lambda msg: name + "\n" + msg)
        errors[name] = (output - expected[name]).abs().max().item()
    report = {
        "scope": "Tiny CPU float32 random-weight conditional generation and backpropagation",
        "architecture_source": "Qwen/Qwen3.8-27B@37561816e66b5b9153b1b64c10968c18c1e6f4a0",
        "reference": "transformers==5.8.1 Qwen3_5ForConditionalGeneration (eager)",
        "torch": torch.__version__,
        "seed": 20261201,
        "fixtures_sha256": {
            name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
            for name in ("config.json", "model.safetensors", "expected.safetensors")
        },
        "text_logits_max_abs": errors["text_logits"],
        "image_logits_max_abs": errors["image_logits"],
        "video_logits_max_abs": errors["video_logits"],
        "joint_loss_reference": expected["loss"].item(),
        "joint_loss_local": actual["loss"].item(),
        "gradients_compared": sum(k.startswith("grad.") for k in errors),
        "max_gradient_abs": max(e for k, e in errors.items() if k.startswith("grad.")),
        "greedy_continuation_ids": actual["greedy_ids"][0, -4:].tolist(),
    }
    output = json.dumps(report, indent=2)
    if report_path:
        report_path.write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("reference", "compare"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--report", type=Path, help="Write the local comparison metrics to JSON")
    args = parser.parse_args()
    torch.manual_seed(20261201)
    torch.set_num_threads(1)
    if args.action == "reference":
        run_reference(args.directory)
    else:
        compare(args.directory, args.report)
