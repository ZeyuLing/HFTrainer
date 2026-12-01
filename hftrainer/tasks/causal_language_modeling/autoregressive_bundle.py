"""Shared HFTrainer training, generation and export for autoregressive backbones."""
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from hftrainer.artifacts import write_artifact_config
from hftrainer.models.base_model_bundle import ModelBundle
from hftrainer.tokenization import LocalTokenizer
from .checkpoint import save_shards


class AutoregressiveBundle(ModelBundle):
    network_type = None

    def __init__(self, model, tokenizer_path, max_length=4096):
        super().__init__()
        self.max_length = max_length
        self.asset_root = Path(tokenizer_path)
        self.tokenizer = LocalTokenizer.from_pretrained(self.asset_root)
        self._build_modules({"model": model})
        if not isinstance(self.model, self.network_type):
            raise TypeError(f"Expected {self.network_type.__name__}")
        if hasattr(self.model, "prepare_tokenizer"):
            self.model.prepare_tokenizer(self.tokenizer)
        self.architecture = self.model.architecture
        processor = self.asset_root / "preprocessor_config.json"
        if processor.is_file():
            self.model.processor_config = json.loads(processor.read_text())

    def forward_logits(self, input_ids, attention_mask, labels=None, **media):
        logits = self.model(input_ids, attention_mask=attention_mask, **media)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1))
        return SimpleNamespace(logits=logits, loss=loss)

    @torch.no_grad()
    def generate(self, prompts, max_new_tokens=128, temperature=1., do_sample=False, images=None):
        if max_new_tokens < 0 or (do_sample and temperature <= 0):
            raise ValueError("Invalid generation length or sampling temperature")
        if isinstance(images, (str, Path)):
            images = [images]
        if images and len(prompts) != 1:
            raise ValueError("Conditioning images require a single input prompt")
        device = next(self.model.parameters()).device
        results = []
        for prompt in prompts:
            if images:
                ids, media = self.image_prompt(self.model, self.tokenizer, prompt, images)
            else:
                ids = self.tokenizer.encode(prompt)
                media = {}
            if not ids or len(ids) + max_new_tokens > self.max_length:
                raise ValueError(f"Prompt and requested continuation must fit the {self.max_length}-token context")
            tokens = torch.tensor([ids], device=device)
            media = {key: value.to(device) for key, value in media.items()}
            stops = self.generation_config.get("eos_token_id", self.tokenizer.eos_token_id)
            stops = set(stops if isinstance(stops, list) else [stops])
            generated = []
            for _ in range(max_new_tokens):
                logits = self.model(tokens, **media)[:, -1].float()
                following = torch.multinomial((logits / temperature).softmax(-1), 1) if do_sample else logits.argmax(-1, keepdim=True)
                token = following.item()
                if token in stops:
                    break
                generated.append(token)
                tokens = torch.cat((tokens, following), dim=1)
                if "vision_token_types" in media:
                    media["vision_token_types"] = F.pad(media["vision_token_types"], (0, 1), value=-1)
            results.append(self.tokenizer.decode(generated, skip_special_tokens=True))
        return results

    @property
    def generation_config(self):
        path = self.asset_root / "generation_config.json"
        return json.loads(path.read_text()) if path.is_file() else {}

    def save_pretrained(self, save_directory, merge_lora=True, **kwargs):
        destination = Path(save_directory)
        if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
            raise FileExistsError(f"Export requires an empty directory: {destination}")
        if self.is_lora_module("model"):
            if not merge_lora:
                raise ValueError("Standalone export requires merging the adapter")
            self.merge_lora_weights(["model"])
        self.write_native_artifact(self.model, self.asset_root, destination)

    @classmethod
    def write_native_artifact(cls, model, asset_root, destination):
        """Write the native backbone and its processor as one atomic directory."""
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            root = Path(tmp) / "export"
            root.mkdir()
            save_shards(model, root)
            config = dict(model.architecture)
            config.pop("quantization_config", None)
            config.pop("_hftrainer_weight_layout", None)
            config.pop("_hftrainer_resident_weights", None)
            if getattr(model, "native_export_layout", None):
                config["_hftrainer_weight_layout"] = model.native_export_layout
            (root / "config.json").write_text(json.dumps(config, indent=2) + "\n")
            for name in ("tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja",
                         "preprocessor_config.json", "video_preprocessor_config.json", "LICENSE"):
                source = asset_root / name
                if source.is_file():
                    shutil.copyfile(source, root / name)
            write_artifact_config(root, cls.__name__)
            root.replace(destination)
