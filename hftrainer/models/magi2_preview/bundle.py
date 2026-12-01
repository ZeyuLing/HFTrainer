"""HFTrainer bundle for the MAGI-2 Preview latent denoiser."""
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from hftrainer.models import ModelBundle
from hftrainer.registry import MODEL_BUNDLES

from .checkpoint import save_transformer
from .network import Magi2PreviewTransformer
from .network.layout import pack_t2av, unpack_t2av


@MODEL_BUNDLES.register_module()
class Magi2PreviewDenoiserBundle(ModelBundle):
    """Predict joint audio-video velocity from noisy latents and cached text features."""

    def __init__(self, transformer):
        super().__init__()
        transformer = dict(transformer)
        component = transformer.setdefault("type", "Magi2PreviewTransformer")
        if component not in ("Magi2PreviewTransformer", Magi2PreviewTransformer):
            raise TypeError("Expected the local Magi2PreviewTransformer")
        if transformer.get("trainable") == "lora" or transformer.get("module_dtype"):
            raise ValueError("The Preview denoiser requires unwrapped weights with their configured dtypes")
        self._build_modules({"transformer": transformer})

    def predict_velocity(self, video, audio, text, timestep, text_lengths=None, reference_images=()):
        # The denoiser controls mixed precision explicitly. In particular, its
        # mHC maps and expert routing run in FP32 even under runner autocast.
        with torch.autocast(device_type=video.device.type, enabled=False):
            packed = pack_t2av(self.transformer.config, video, audio, text, timestep, text_lengths, reference_images)
            return unpack_t2av(self.transformer(packed), packed, video.shape, audio.shape)

    def forward(self, video, audio, text, timestep, text_lengths=None):
        return self.predict_velocity(video, audio, text, timestep, text_lengths)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path):
        root = Path(pretrained_model_name_or_path)
        config = json.loads((root / "config.json").read_text())
        if config.get("format") != "hftrainer.magi2_preview.denoiser" or config.get("version") != 1:
            raise ValueError("Expected an HFTrainer MAGI-2 Preview denoiser checkpoint")
        return cls(transformer={"from_pretrained": {"directory": root, "config": config["transformer"]}})

    @classmethod
    def from_upstream(cls, directory):
        """Load the official unmodified Preview denoiser directory with EMA routing."""
        return cls(transformer={"from_pretrained": {"directory": directory, "use_router_ema": True}})

    def save_pretrained(self, save_directory, *, max_shard_bytes=4_000_000_000):
        root = Path(save_directory)
        root.parent.mkdir(parents=True, exist_ok=True)
        if root.exists() and (not root.is_dir() or any(root.iterdir())):
            raise FileExistsError(f"Save the Preview denoiser to an empty directory: {root}")
        config = {
            "format": "hftrainer.magi2_preview.denoiser",
            "version": 1,
            "transformer": asdict(self.transformer.config),
        }
        with TemporaryDirectory(dir=root.parent) as temporary:
            staged = Path(temporary)
            save_transformer(self.transformer, staged, max_shard_bytes=max_shard_bytes)
            (staged / "config.json").write_text(json.dumps(config, sort_keys=True, indent=2) + "\n")
            staged.replace(root)
