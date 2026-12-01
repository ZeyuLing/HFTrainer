"""Train and generate using the dense DeepSeek V4.1-Flash backbone."""
import json
import os
import shutil
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open

from hftrainer.artifacts import write_artifact_config
from hftrainer.registry import MODEL_BUNDLES, MODEL_COMPONENTS
from hftrainer.tasks.causal_language_modeling.autoregressive_bundle import AutoregressiveBundle
from hftrainer.tasks.causal_language_modeling.checkpoint import load_shards, save_shards
from .checkpoint import load_official_backbone
from .network import DeepSeekV41ForCausalLM
from .image_processor import prepare_vl_inputs
from .encoding import encode_messages
from .vision import vision_args


@MODEL_COMPONENTS.register_module()
class LocalDeepSeekV41(DeepSeekV41ForCausalLM):
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *, bank_mode=None, device="cpu"):
        root = Path(pretrained_model_name_or_path)
        config = json.loads((root / "config.json").read_text())
        if config.get("model_type") != "deepseek_v41":
            raise ValueError("Expected DeepSeek V4.1 architecture")
        layout = config.get("_hftrainer_weight_layout")
        if layout not in (None, "upstream_shards_v1", "dense_offloaded_v1"):
            raise ValueError(f"Unknown DeepSeek checkpoint layout {layout!r}")
        upstream = layout == "upstream_shards_v1"
        source = root / "weights" if upstream else root
        architecture = json.loads((source / "config.json").read_text()) if upstream else config
        mode = bank_mode or ("streamed" if upstream else "dense")
        if mode not in ("streamed", "dense"):
            raise ValueError("DeepSeek bank_mode must be 'streamed' or 'dense'")
        with torch.device("meta"):
            model = cls(architecture)
        if architecture.get("quantization_config"):
            load_official_backbone(model, source, device=device, stream_banks=(mode == "streamed"))
        else:
            mapped = mode == "streamed" or (layout == "dense_offloaded_v1" and bank_mode is None)
            if mapped:
                from .offload import install_offload_modules
                install_offload_modules(model)
                model.native_export_layout = layout
            load_shards(model, root)
            if mapped:
                model.read_only_banks = True
                model.requires_grad_(False)
            model.to(device)
        if config.get("_hftrainer_resident_weights"):
            if not upstream:
                raise ValueError("Resident overrides require the base shard directory")
            _load_resident(model, root / "resident")
        return model


@MODEL_BUNDLES.register_module()
class DeepSeekV41Bundle(AutoregressiveBundle):
    network_type = LocalDeepSeekV41
    PRETRAINED_SPEC = {
        "components": {"model": {"default_type": "LocalDeepSeekV41"}},
        "init_args": {"tokenizer_path": {"default": "__pretrained__"}, "max_length": 4096},
    }

    def forward_logits(self, input_ids, attention_mask, labels=None, **media):
        if (labels is not None and torch.is_grad_enabled() and self.training
                and self.model.has_read_only_banks and not self.is_lora_module("model")):
            raise RuntimeError("Select LoRA adapters or use bank_mode='dense' for full DeepSeek training")
        return super().forward_logits(input_ids, attention_mask, labels=labels, **media)

    def save_pretrained(self, save_directory, merge_lora=True, **kwargs):
        if self.model.frozen_banks is None:
            return super().save_pretrained(save_directory, merge_lora=merge_lora, **kwargs)
        dest = Path(save_directory)
        if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
            raise FileExistsError(f"Export requires an empty directory: {dest}")
        if self.is_lora_module("model") and not merge_lora:
            raise ValueError("Standalone export requires merging the adapter")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            root = Path(tmp) / "export"
            weights = root / "weights"
            weights.mkdir(parents=True)
            banks = self.model.frozen_banks
            files = {"config.json", "model.safetensors.index.json", *banks.weight_map.values()}
            for name in files:
                source = (banks.directory / name).resolve(strict=True)
                try:
                    os.link(source, weights / name)
                except OSError:
                    shutil.copyfile(source, weights / name)
            if self.is_lora_module("model"):
                self.merge_lora_weights(["model"])
            resident = root / "resident"
            resident.mkdir()
            save_shards(self.model, resident)
            for name in ("tokenizer.json", "tokenizer_config.json", "generation_config.json",
                         "chat_template.jinja", "source_revision.json", "LICENSE"):
                source = self.asset_root / name
                if source.is_file():
                    shutil.copyfile(source, root / name)
            config = dict(self.architecture, _hftrainer_weight_layout="upstream_shards_v1",
                          _hftrainer_resident_weights=True)
            (root / "config.json").write_text(json.dumps(config, indent=2) + "\n")
            write_artifact_config(root, type(self).__name__)
            root.replace(dest)

    @staticmethod
    def image_prompt(model, tokenizer, text, images):
        return DeepSeekV41Bundle._image_prompt(model.visual.args, tokenizer, text, images)

    @staticmethod
    def image_sft_prompt(config, processor, tokenizer, text, images):
        return DeepSeekV41Bundle._image_prompt(vision_args(config), tokenizer, text, images)

    @staticmethod
    def _image_prompt(args, tokenizer, text, images):
        content = [{"type": "image_url", "image_url": str(path)} for path in images]
        content.append({"type": "text", "text": text})
        prompt, media = encode_messages([{"role": "user", "content": content}],
                                        thinking_mode="chat", return_multi_modal_data=True)
        ids, types, inputs = prepare_vl_inputs(prompt, media["images"], tokenizer, args)
        return ids, {
            "vision_token_types": torch.tensor([types]),
            "pixel_values": torch.cat([image.patches for image in inputs]),
            "image_grid_hws": torch.tensor([[image.n_vit_h, image.n_vit_w] for image in inputs]),
        }


@torch.no_grad()
def _load_resident(model, directory):
    """Overlay the complete resident state, including merged LoRA updates."""
    index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    targets = {name: value for name, value in model.state_dict(keep_vars=True).items()
               if ".ffn.experts." not in name and not name.endswith(".engram.embed.weight")}
    if targets.keys() != index.keys():
        raise ValueError("DeepSeek resident overlay differs from declared backbone")
    names_by_shard = {}
    for name, filename in index.items():
        if Path(filename).name != filename or not filename.endswith(".safetensors"):
            raise ValueError(f"Invalid resident shard {filename}")
        names_by_shard.setdefault(filename, set()).add(name)
    for filename, names in names_by_shard.items():
        with safe_open(directory / filename, framework="pt", device="cpu") as shard:
            if set(shard.keys()) != names:
                raise ValueError(f"Resident index differs from {filename}")
            for name in names:
                value = shard.get_tensor(name)
                target = targets[name]
                if value.shape != target.shape or value.dtype != target.dtype:
                    raise ValueError(f"Invalid resident tensor {name}")
                target.copy_(value)
