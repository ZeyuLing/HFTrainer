# Copyright (c) 2026 SandAI. All Rights Reserved.
# Adapted from SandAI MAGI-2-preview (Apache-2.0). See ../UPSTREAM.md.
from contextlib import nullcontext
from dataclasses import dataclass
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

from hftrainer.registry import MODEL_COMPONENTS

from .configuration import Magi2PreviewConfig
from .layers import Attention, DenseMLP, FourierCoordinates, OffsetRMSNorm, SparseMLP


@dataclass
class PackedMagi2Tokens:
    features: torch.Tensor
    coordinates: torch.Tensor
    modalities: torch.Tensor
    lengths: tuple[int, ...]
    time_embedding: torch.Tensor


class PreAdapter(nn.Module):
    def __init__(self, config: Magi2PreviewConfig):
        super().__init__()
        width = config.hidden_size * config.num_streams
        self.video_embedder = nn.Linear(config.video_in_channels, width, dtype=torch.float32)
        self.audio_embedder = nn.Linear(config.audio_in_channels, width, dtype=torch.float32)
        self.text_embedder = nn.Linear(config.text_in_channels, width, dtype=torch.float32)
        self.rope = FourierCoordinates(config.head_dim)

    def forward(self, features, coordinates, sizes, order):
        embedders = (self.video_embedder, self.audio_embedder, self.text_embedder)
        hidden = torch.cat([
            embedder(tokens[:, :embedder.in_features].float())
            for tokens, embedder in zip(features[order].split(sizes), embedders)
        ])
        return hidden, self.rope(coordinates)


class PostAdapter(nn.Module):
    def __init__(self, config: Magi2PreviewConfig):
        super().__init__()
        width = config.hidden_size * config.num_streams
        self.final_norm_video = OffsetRMSNorm(width)
        self.final_norm_audio = OffsetRMSNorm(width)
        self.final_linear_video = nn.Linear(width, config.video_in_channels, bias=False, dtype=torch.float32)
        self.final_linear_audio = nn.Linear(width, config.audio_in_channels, bias=False, dtype=torch.float32)

    def forward(self, x, sizes, inverse):
        video, audio, text = x.split(sizes)
        video = self.final_linear_video(self.final_norm_video(video, fp32=True))
        audio = self.final_linear_audio(self.final_norm_audio(audio, fp32=True))
        width = max(video.shape[-1], audio.shape[-1])
        return torch.cat((
            F.pad(video, (0, width - video.shape[-1])),
            F.pad(audio, (0, width - audio.shape[-1])),
            video.new_zeros(text.shape[0], width),
        ))[inverse]


class TransformerLayer(nn.Module):
    def __init__(self, config: Magi2PreviewConfig, index: int):
        super().__init__()
        streams, width = config.num_streams, config.hidden_size
        self.streams = streams
        self.scale = 1 / sqrt(streams * width)
        groups = 3 if index in config.mm_layers else 1
        self.attention = Attention(config, groups)
        self.mlp = SparseMLP(config) if index in config.moe_layers else DenseMLP(config, groups)
        self.mhc_norm = OffsetRMSNorm(streams * width, groups)
        for name in ("attn", "mlp"):
            for mapping in ("pre", "post", "res"):
                shape = (streams, streams) if mapping == "res" else (streams,)
                self.register_parameter(f"mhc_alpha_{mapping}_{name}", nn.Parameter(
                    torch.full((1,), config.alpha_init, dtype=torch.float32)
                ))
                self.register_parameter(f"mhc_bias_{mapping}_{name}", nn.Parameter(
                    torch.zeros(shape, dtype=torch.float32)
                ))
            self.register_parameter(f"mhc_phi_fused_{name}", nn.Parameter(
                torch.zeros(streams * width, 2 * streams + streams**2, dtype=torch.float32)
            ))

    def _mix(self, x, sizes, branch):
        projected = self.mhc_norm(x.flatten(1), sizes, fp32=True) @ getattr(self, f"mhc_phi_fused_{branch}")
        pre, post, residual = projected.split((self.streams, self.streams, self.streams**2), dim=-1)
        residual = residual.reshape(-1, self.streams, self.streams)

        def affine(value, mapping):
            return getattr(self, f"mhc_alpha_{mapping}_{branch}") * self.scale * value + getattr(
                self, f"mhc_bias_{mapping}_{branch}"
            )

        pre = affine(pre, "pre").sigmoid().to(x.dtype)
        post = (2 * affine(post, "post").sigmoid()).to(x.dtype)
        residual = affine(residual, "res")
        residual = (residual - residual.amax(dim=(-2, -1), keepdim=True)).exp()
        for _ in range(20):
            residual = residual / (residual.sum(dim=-2, keepdim=True) + 1e-12)
            residual = residual / (residual.sum(dim=-1, keepdim=True) + 1e-12)
        return torch.einsum("tn,tnc->tc", pre, x), post, residual.to(x.dtype)

    def forward(self, x, sizes, order, inverse, rope, lengths):
        x = x.reshape(x.shape[0], self.streams, -1)
        mixed, post, residual = self._mix(x, sizes, "attn")
        attention = self.attention(mixed, sizes, order, inverse, rope, lengths)
        x = (residual @ x) + post[..., None] * attention[:, None, :]
        mixed, post, residual = self._mix(x, sizes, "mlp")
        mlp = self.mlp(mixed, sizes)
        return ((residual @ x) + post[..., None] * mlp[:, None, :]).flatten(1)


class TransformerBlock(nn.Module):
    def __init__(self, config: Magi2PreviewConfig):
        super().__init__()
        self.layers = nn.ModuleList(TransformerLayer(config, index) for index in range(config.num_layers))

    def forward(self, x, sizes, order, inverse, rope, lengths):
        for layer in self.layers:
            device = next(layer.parameters()).device
            if x.device != device:
                x, order, inverse = x.to(device), order.to(device), inverse.to(device)
                rope = tuple(value.to(device) for value in rope)
            x = layer(x, sizes, order, inverse, rope, lengths)
        return x


@MODEL_COMPONENTS.register_module()
class Magi2PreviewTransformer(nn.Module):
    """Single-rank PyTorch backbone with the published Preview checkpoint layout."""

    def __init__(self, config: dict | Magi2PreviewConfig | None = None):
        super().__init__()
        self.config = config if isinstance(config, Magi2PreviewConfig) else Magi2PreviewConfig(**(config or {}))
        self.pre_adapter = PreAdapter(self.config)
        self.block = TransformerBlock(self.config)
        self.post_adapter = PostAdapter(self.config)

    def place_layers(self, devices):
        """Place contiguous layer groups on devices in this process."""
        devices = tuple(torch.device(device) for device in devices)
        if not devices:
            raise ValueError("At least one denoiser device is required")
        self.pre_adapter.to(devices[0])
        last_device = devices[0]
        for index, layer in enumerate(self.block.layers):
            last_device = devices[index * len(devices) // len(self.block.layers)]
            layer.to(last_device)
        self.post_adapter.to(last_device)
        return self

    @classmethod
    def from_pretrained(cls, directory, config=None, *, use_router_ema=False):
        from ..checkpoint import load_transformer

        return load_transformer(directory, config, use_router_ema=use_router_ema)

    def forward(self, packed: PackedMagi2Tokens) -> torch.Tensor:
        features, coords, modalities = packed.features, packed.coordinates, packed.modalities
        count = features.shape[0]
        if min(packed.lengths, default=0) <= 0 or sum(packed.lengths) != count:
            raise ValueError("Packed sequence lengths must be positive and cover every token")
        if coords.shape != (count, 9) or modalities.shape != (count,):
            raise ValueError("Packed coordinate or modality shape does not match token count")
        if (modalities < 0).any() or (modalities > 2).any():
            raise ValueError("Expected video (0), audio (1), or text (2) token IDs")
        if features.ndim != 2 or features.shape[1] != max(
            self.config.video_in_channels, self.config.audio_in_channels, self.config.text_in_channels
        ):
            raise ValueError("Packed features must be padded to the largest modality width")
        if packed.time_embedding.shape != (count, self.config.time_channels):
            raise ValueError("Packed timestep embedding does not match model config")
        order = modalities.argsort()
        inverse = order.argsort()
        sizes = tuple(modalities.bincount(minlength=3).tolist())
        context = torch.no_grad() if getattr(self, "freeze_backbone", False) else nullcontext()
        with context:
            x, rope = self.pre_adapter(features, coords, sizes, order)
            x = torch.cat((packed.time_embedding[order].to(x.dtype), x[:, self.config.time_channels:]), dim=-1)
            x = self.block(x.to(self.config.dtype), sizes, order, inverse, rope, packed.lengths)
        return self.post_adapter(x, sizes, inverse.to(x.device)).to(features.device)
