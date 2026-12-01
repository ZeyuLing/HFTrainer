"""HFTrainer-owned EdenLive 5B bidirectional media and latent operations."""

import hashlib
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from hftrainer.artifacts import write_artifact_config
from hftrainer.models.base_model_bundle import ModelBundle
from hftrainer.models.wan.network import WanTokenizer, UMT5EncoderModel
from hftrainer.registry import MODEL_BUNDLES

from .checkpoint import official_manifest, verify
from .network.dino import DinoBackbone
from .network.proxy import (
    DINOv3CheckpointEncoder,
    encode_proxy_dino,
    extract_shared_encoder_state_dict,
)
from .network.transformer import EdenLiveTransformer


def _json(root, name):
    return json.loads((root / name).read_text())


@MODEL_BUNDLES.register_module()
class EdenLiveBundle(ModelBundle):
    model_size = '5b'
    transformer_class = EdenLiveTransformer
    proxy_resize_mode = 'bilinear'
    vae_filename = 'Wan2.2_VAE.pth'

    def component_manifest(self):
        return official_manifest(self.model_size)

    @property
    def format_name(self):
        return f"edenlive-{self.model_size}-bidir-v1"

    def make_vae(self, codec):
        from .network.vae import WanVAE_
        return WanVAE_(dim=160, z_dim=48, temperal_downsample=[False, True, True])

    def vae_state_dict(self, state):
        return state

    def __init__(
        self, *, root=None, transformer_config=None, device="cpu", dtype="float32"
    ):
        super().__init__()
        self.root = Path(root) if root is not None else None
        self.media = False
        state = None
        if self.root:
            if transformer_config is not None:
                raise ValueError(
                    "Specify either a release/artifact or a transformer config"
                )
            if (self.root / "edenlive.json").exists():
                manifest = _json(self.root, "edenlive.json")
                if manifest["format"] != self.format_name:
                    raise ValueError("Unsupported artifact")
                verify(
                    self.root,
                    {
                        p: manifest["files"][p]
                        for p in ("transformer.json", "transformer.safetensors")
                    },
                )
                transformer_config = _json(self.root, "transformer.json")
                state = load_file(str(self.root / "transformer.safetensors"))
                if manifest["media"]:
                    self._load_media(self.component_manifest(), verify_files=True)
            else:
                files = self.component_manifest()
                verify(self.root, files)
                transformer_config = {
                    k: v
                    for k, v in _json(self.root, f"dit-{self.model_size}-bidir/config.json").items()
                    if not k.startswith("_")
                }
                transformer_config["control_dim"] = 1024
                state = load_file(
                    str(self.root / f"dit-{self.model_size}-bidir/diffusion_pytorch_model.safetensors")
                )
                self._load_media(files, verify_files=False)
        if not transformer_config:
            raise ValueError("Missing transformer configuration")
        self.transformer_config = dict(transformer_config)
        if state is None:
            model = self.transformer_class(**self.transformer_config)
        else:
            with torch.device("meta"):
                model = self.transformer_class(**self.transformer_config)
            model.load_state_dict(state, strict=True, assign=True)
        self.attach_trainable_module("transformer", model)
        self._save_ckpt_modules.append("transformer")
        model_dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[dtype]
        self.transformer.to(device=device, dtype=model_dtype)
        if self.media:
            self.text_encoder.to(device=device, dtype=model_dtype)
            self.vae.to(device=device, dtype=model_dtype)
            self.proxy.to(device=device, dtype=torch.float32)
            self.latent_mean = self.latent_mean.to(device=device, dtype=model_dtype)
            self.latent_invstd = self.latent_invstd.to(device=device, dtype=model_dtype)

    def _load_media(self, files, *, verify_files):
        if verify_files:
            verify(
                self.root, {k: v for k, v in files.items() if not k.startswith("dit-")}
            )
        config = _json(self.root, "vision-encoder/backbone/config.json")
        text_config = _json(self.root, "umt5/text_encoder/config.json")
        codec = _json(self.root, f"vae-{self.model_size}/config.json")
        with torch.device("meta"):
            self.proxy = DINOv3CheckpointEncoder(DinoBackbone(config))
            self.text_encoder = UMT5EncoderModel(**text_config)
            self.vae = self.make_vae(codec)
        # The published projection contains the full fine-tuned backbone.
        weights = load_file(str(self.root / "vision-encoder/projection.safetensors"))
        self.proxy.load_state_dict(
            extract_shared_encoder_state_dict(weights), assign=True, strict=True
        )
        # Rotary frequencies are computed constants, absent from safetensors.
        self.proxy.backbone.rope_embeddings = type(self.proxy.backbone.rope_embeddings)(
            self.proxy.backbone.config
        )
        weights = load_file(str(self.root / "umt5/text_encoder/model.safetensors"))
        weights["encoder.embed_tokens.weight"] = weights["shared.weight"]
        self.text_encoder.load_state_dict(weights, assign=True, strict=True)
        self.text_encoder.encoder.embed_tokens = self.text_encoder.shared
        self.vae.load_state_dict(
            self.vae_state_dict(torch.load(
                self.root / f"vae-{self.model_size}" / self.vae_filename,
                map_location="cpu",
                weights_only=True,
                mmap=True,
            )),
            assign=True,
            strict=True,
        )
        self.tokenizer = WanTokenizer.from_pretrained(str(self.root / "umt5/tokenizer"))
        for name in ("proxy", "text_encoder", "vae"):
            getattr(self, name).requires_grad_(False).eval()
            self._frozen_modules.append(name)
        self.register_buffer(
            "latent_mean", torch.tensor(codec["latents_mean"]), persistent=False
        )
        self.register_buffer(
            "latent_invstd",
            torch.tensor(codec["latents_std"]).reciprocal(),
            persistent=False,
        )
        self.media = True

    @property
    def scale(self):
        return self.latent_mean, self.latent_invstd

    @torch.no_grad()
    def encode_text(self, prompts):
        texts = self.tokenizer(
            prompts,
            padding="max_length",
            max_length=512,
            truncation=True,
            return_tensors="pt",
        )
        texts = texts.to(self.latent_mean.device)
        hidden = self.text_encoder(**texts).last_hidden_state
        return hidden * texts.attention_mask[:, :, None]

    @torch.no_grad()
    def encode_proxy(self, frames):
        if (frames.shape[2] - 1) % 4:
            raise ValueError("Expected 4k+1 decoded proxy frames")
        grids = [
            encode_proxy_dino(
                self.proxy,
                frame.float(),
                image_size=(480, 832),
                resize_mode=self.proxy_resize_mode,
                projection_autocast=True,
            )
            for frame in frames[:, :, ::4].unbind(2)
        ]
        return torch.cat(grids, dim=2)

    def save_pretrained(self, save_directory, **kwargs):
        root = Path(save_directory)
        root.mkdir(parents=True, exist_ok=True)
        if any(root.iterdir()):
            raise ValueError("Export requires an empty destination")
        (root / "transformer.json").write_text(json.dumps(self.transformer_config))
        save_file(
            {
                k: v.detach().cpu().contiguous()
                for k, v in self.transformer.state_dict().items()
            },
            str(root / "transformer.safetensors"),
        )
        if self.media:
            for name in self.component_manifest():
                if not name.startswith("dit-"):
                    (root / name).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(self.root / name, root / name)
        manifest = {}
        for name in ("transformer.json", "transformer.safetensors"):
            with (root / name).open("rb") as stream:
                digest = hashlib.sha256()
                for block in iter(lambda: stream.read(8 << 20), b""):
                    digest.update(block)
            manifest[name] = dict(
                size=(root / name).stat().st_size, digest=digest.hexdigest()
            )
        (root / "edenlive.json").write_text(
            json.dumps(
                dict(format=self.format_name, media=self.media, files=manifest)
            )
        )
        if self.media:
            write_artifact_config(root, type(self).__name__)
            self.copy_notices(root)
        return str(root)

    @staticmethod
    def copy_notices(root):
        for name in ("LICENSE", "NOTICE", "DINOv3-LICENSE.md", "DINOv3-NOTICE.md"):
            shutil.copyfile(Path(__file__).with_name(name), root / name)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        return cls(root=pretrained_model_name_or_path, **kwargs)
