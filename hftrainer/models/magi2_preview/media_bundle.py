"""Checkpoint-owned components for MAGI-2 Preview audio-video generation."""
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

import torch

from hftrainer.registry import MODEL_BUNDLES

from .bundle import Magi2PreviewDenoiserBundle
from .checkpoint import OFFICIAL_WEIGHTS_REVISION
from .network.codecs import Magi2PreviewVideoDecoder, Magi2PreviewVideoEncoder, load_audio_codec
from .network.prompts import json_to_compact_markdown
from .network.refiner import Magi2PreviewRefiner
from .network.text_encoder import Magi2PreviewTextEncoder
from .network.tokenizer import Magi2PreviewTokenizer


@MODEL_BUNDLES.register_module()
class Magi2PreviewMediaBundle(Magi2PreviewDenoiserBundle):
    COMPONENT_DIRS = ("text_encoder", "turbo_vae", "stable-audio-open-1.0", "vae", "refiner")

    def __init__(self, transformer, asset_root):
        super().__init__(transformer=transformer)
        self.asset_root = Path(asset_root)
        self.tokenizer = Magi2PreviewTokenizer.from_pretrained(self.asset_root / "text_encoder")
        self.text_encoder = Magi2PreviewTextEncoder.from_pretrained(self.asset_root / "text_encoder")
        self.video_encoder = Magi2PreviewVideoEncoder.from_pretrained(self.asset_root / "vae")
        self.video_decoder = Magi2PreviewVideoDecoder.from_pretrained(self.asset_root / "turbo_vae")
        self.audio_codec = load_audio_codec(self.asset_root / "stable-audio-open-1.0")
        self.refiner = Magi2PreviewRefiner.from_pretrained(self.asset_root / "refiner")

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path):
        root = Path(pretrained_model_name_or_path)
        config = json.loads((root / "config.json").read_text())
        if config.get("format") != "hftrainer.magi2_preview.media" or config.get("version") != 1:
            raise ValueError("Expected an HFTrainer MAGI-2 Preview media checkpoint")
        source = root / "denoiser" / "config.json"
        denoiser_config = json.loads(source.read_text())["transformer"]
        return cls(
            transformer={"from_pretrained": {"directory": root / "denoiser", "config": denoiser_config}},
            asset_root=root,
        )

    @classmethod
    def from_upstream(cls, directory):
        root = Path(directory)
        return cls(
            transformer={"from_pretrained": {"directory": root / "preview", "use_router_ema": True}},
            asset_root=root,
        )

    def save_pretrained(self, save_directory, *, max_shard_bytes=4_000_000_000):
        from hftrainer.artifacts import write_artifact_config

        root = Path(save_directory)
        root.parent.mkdir(parents=True, exist_ok=True)
        if root.exists() and (not root.is_dir() or any(root.iterdir())):
            raise FileExistsError(f"Save MAGI-2 Preview to an empty directory: {root}")
        with TemporaryDirectory(dir=root.parent) as temporary:
            stage = Path(temporary)
            super().save_pretrained(stage / "denoiser", max_shard_bytes=max_shard_bytes)
            for component in self.COMPONENT_DIRS:
                copytree(self.asset_root / component, stage / component)
            settings = {"format": "hftrainer.magi2_preview.media", "version": 1, "source_revision": OFFICIAL_WEIGHTS_REVISION}
            (stage / "config.json").write_text(json.dumps(settings, indent=2) + "\n")
            write_artifact_config(stage, type(self).__name__)
            stage.replace(root)

    @staticmethod
    def normalize_prompt(prompt):
        try:
            structured = json.loads(prompt)
        except (ValueError, TypeError):
            structured = None
        if isinstance(structured, (dict, list)):
            prompt = json_to_compact_markdown(prompt)
        return prompt

    @torch.no_grad()
    def encode_prompt(self, prompt, *, device):
        prompt = self.normalize_prompt(prompt)
        if not prompt:
            return torch.empty((0, self.transformer.config.text_in_channels), device=device)
        tokens = self.tokenizer.encode(prompt, add_special_tokens=True)[:7000]
        if not tokens:
            return torch.empty((0, self.transformer.config.text_in_channels), device=device)
        ids = torch.tensor([tokens], dtype=torch.long, device=device)
        return self.text_encoder(ids)[0]

    def encode_reference(self, image_tensor):
        scale = (self.video_decoder.mean.to(image_tensor), self.video_decoder.std.to(image_tensor).reciprocal())
        return self.video_encoder.encode(image_tensor, scale)
