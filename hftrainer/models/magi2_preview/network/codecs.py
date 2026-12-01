"""Strict loaders for the Preview video and audio codecs."""
import json
from pathlib import Path

import torch
from safetensors import safe_open

from hftrainer.registry import MODEL_COMPONENTS

from .audio_codec import create_model_from_config
from .turbo_decoder import TurboVAED
from .video_encoder import WanVAE_


@MODEL_COMPONENTS.register_module()
class Magi2PreviewVideoDecoder(TurboVAED):
    @classmethod
    def from_pretrained(cls, directory):
        root = Path(directory)
        configuration = json.loads((root / "TurboV3-Wan22-TinyShallow_7_7.json").read_text())
        with torch.device("meta"):
            model = cls(**configuration)
        raw = torch.load(root / "checkpoint.ckpt", map_location="cpu", weights_only=True, mmap=True)
        state = raw.get("ema_state_dict", raw.get("state_dict", raw))
        state = {key.removeprefix("module."): value for key, value in state.items()}
        if set(state) == set(model.decoder.state_dict()):
            model.decoder.load_state_dict(state, strict=True, assign=True)
        else:
            missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
            # The published student also contains feature-alignment heads.
            # Neither those heads nor the encoder participates in decoding.
            if missing or any(not key.startswith(("encoder.", "aligned_feature_projection_heads.")) for key in unexpected):
                raise ValueError(f"Turbo decoder checkpoint mismatch: {missing=}, {unexpected=}")
        return model.eval().requires_grad_(False)


@MODEL_COMPONENTS.register_module()
class Magi2PreviewVideoEncoder(WanVAE_):
    @classmethod
    def from_pretrained(cls, directory):
        with torch.device("meta"):
            model = cls(z_dim=48, temporal_downsample=[False, True, True])
        state = torch.load(
            Path(directory) / "Wan2.2_VAE.pth", map_location="cpu", weights_only=True, mmap=True
        )
        model.load_state_dict(state, strict=True, assign=True)
        return model.eval().requires_grad_(False)


def load_audio_codec(directory):
    root = Path(directory)
    config = json.loads((root / "model_config.json").read_text())
    model = create_model_from_config({
        "model_type": "autoencoder", "sample_rate": config["sample_rate"],
        "model": config["model"]["pretransform"]["config"],
    })
    prefix = "pretransform.model."
    with safe_open(str(root / "model.safetensors"), framework="pt", device="cpu") as source:
        weights = {key[len(prefix):]: source.get_tensor(key) for key in source.keys() if key.startswith(prefix)}
    # Preserve reference module dtypes and let the legacy weight_norm hook
    # recompute the effective weights from loaded weight_g and weight_v.
    model.load_state_dict(weights, strict=True)
    return model.eval().requires_grad_(False)
