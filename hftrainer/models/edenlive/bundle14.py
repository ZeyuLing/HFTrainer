"""Native Wan2.1 14B conditioning, checkpoint and video codec."""

import json
import shutil
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from safetensors.torch import load_file

from hftrainer.models.wan.network.vae import AutoencoderKLWan
from hftrainer.registry import MODEL_BUNDLES
from .bundle import EdenLiveBundle
from .network.clip14 import EdenLiveCLIP
from .network.i2v import EdenLive14BTransformer
from .network.wan21_vae import convert_wan21_vae_keys


class I2VCodec(AutoencoderKLWan):
    def encode(self, x, scale):
        z = super().encode(x).latent_dist.mode()
        return (z - scale[0].view(1, -1, 1, 1, 1)) * scale[1].view(1, -1, 1, 1, 1)

    def decode(self, z, scale):
        z = z / scale[1].view(1, -1, 1, 1, 1) + scale[0].view(1, -1, 1, 1, 1)
        return super().decode(z).sample


@MODEL_BUNDLES.register_module()
class EdenLive14BBundle(EdenLiveBundle):
    model_size = "14b"
    transformer_class = EdenLive14BTransformer
    proxy_resize_mode = "bicubic"
    vae_filename = "Wan2.1_VAE.pth"

    @staticmethod
    def copy_notices(root):
        EdenLiveBundle.copy_notices(root)
        shutil.copyfile(Path(__file__).with_name("NOTICE-14B"), Path(root) / "NOTICE")

    def make_vae(self, codec):
        return I2VCodec(**{k: v for k, v in codec.items() if not k.startswith("_")})

    def vae_state_dict(self, state):
        return convert_wan21_vae_keys(state)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if self.media:
            with torch.device("meta"):
                self.clip = EdenLiveCLIP(
                    json.loads(
                        (self.root / "clip/image_encoder/config.json").read_text()
                    )
                )
            self.clip.load_state_dict(
                load_file(str(self.root / "clip/image_encoder/model.safetensors")),
                strict=True,
                assign=True,
            )
            self.clip.requires_grad_(False).eval().to(self.latent_mean)
            self._frozen_modules.append("clip")
            self.clip_processor = json.loads(
                (
                    self.root / "clip/image_processor/preprocessor_config.json"
                ).read_text()
            )

    @torch.no_grad()
    def image_conditions(self, first, frames):
        image = first.to(self.latent_mean) * 2 - 1
        b, c, h, w = image.shape
        pixels = torch.cat(
            (image.unsqueeze(2), image.new_zeros(b, c, frames - 1, h, w)), 2
        )
        encoded = self.vae.encode(pixels, self.scale)
        mask = encoded.new_zeros(b, 4, *encoded.shape[2:])
        mask[:, :, 0] = 1
        cfg = self.clip_processor
        rgb = (
            (first.float().clamp(0, 1) * 255)
            .round()
            .byte()
            .permute(0, 2, 3, 1)
            .cpu()
            .numpy()
        )
        size = cfg["size"]
        inputs = np.stack(
            [
                np.asarray(
                    Image.fromarray(a).resize(
                        (size["width"], size["height"]), Image.Resampling.BICUBIC
                    )
                )
                for a in rgb
            ]
        )
        clip_input = (
            torch.from_numpy(inputs).permute(0, 3, 1, 2).float() * cfg["rescale_factor"]
        )
        mean = clip_input.new_tensor(cfg["image_mean"]).view(1, 3, 1, 1)
        std = clip_input.new_tensor(cfg["image_std"]).view(1, 3, 1, 1)
        return torch.cat((mask, encoded), 1), self.clip(
            ((clip_input - mean) / std).to(self.latent_mean)
        )
