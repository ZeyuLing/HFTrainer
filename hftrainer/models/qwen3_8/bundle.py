"""Qwen3.8-27B native weight loading and multimodal execution."""
import json
from pathlib import Path

from accelerate import init_empty_weights

from hftrainer.registry import MODEL_BUNDLES, MODEL_COMPONENTS
from hftrainer.tasks.causal_language_modeling.autoregressive_bundle import AutoregressiveBundle
from hftrainer.tasks.causal_language_modeling.checkpoint import load_shards
from .network import Qwen38ForCausalLM


@MODEL_COMPONENTS.register_module()
class LocalQwen38(Qwen38ForCausalLM):
    @property
    def architecture(self):
        return self.config

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path):
        root = Path(pretrained_model_name_or_path)
        config = json.loads((root / "config.json").read_text())
        if config.get("_hftrainer_weight_layout") == "upstream_shards_v1":
            root = root / "weights"
            config = json.loads((root / "config.json").read_text())
        if config.get("model_type") not in {"qwen3_5", "qwen3_5_text"} or config.get("quantization_config"):
            raise ValueError("Expected the dense unquantized Qwen3.8 architecture")
        with init_empty_weights(include_buffers=False):
            model = cls(config)
        load_shards(model, root, auxiliary_prefix=None if "_hftrainer" in config else "mtp.")
        return model


@MODEL_BUNDLES.register_module()
class Qwen38Bundle(AutoregressiveBundle):
    network_type = LocalQwen38
    PRETRAINED_SPEC = {
        "components": {"model": {"default_type": "LocalQwen38"}},
        "init_args": {"tokenizer_path": {"default": "__pretrained__"}, "max_length": 4096},
    }

    @staticmethod
    def image_prompt(model, tokenizer, text, images):
        from .processing import image_prompt
        return image_prompt(model, tokenizer, text, images)

    @staticmethod
    def image_sft_prompt(config, processor, tokenizer, text, images):
        from .processing import image_prompt_from_config
        return image_prompt_from_config(config, processor, tokenizer, text, images, for_supervision=True)
