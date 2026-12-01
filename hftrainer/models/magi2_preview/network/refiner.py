"""Dense MAGI-2 refiner with the released spatiotemporal block window."""
# Copyright (c) 2026 SandAI. All Rights Reserved.
# Adapted from SandAI MAGI-2-preview (Apache-2.0). See ../UPSTREAM.md.
from dataclasses import dataclass
from itertools import product
from math import ceil, prod

import torch
from torch import nn
from torch.nn import functional as F

from hftrainer.registry import MODEL_COMPONENTS

from .configuration import Magi2PreviewConfig
from .layers import DenseMLP, ModalityLinear, OffsetRMSNorm, apply_rotary
from .layout import pack_t2av
from .transformer import PostAdapter, PreAdapter


@dataclass(frozen=True)
class RefinerConfig(Magi2PreviewConfig):
    num_layers: int = 30
    hidden_size: int = 4096
    num_query_groups: int = 8
    mm_layers: tuple[int, ...] = (0, 1, 28, 29)
    moe_layers: tuple[int, ...] = ()
    moe_heads: int = 1
    num_streams: int = 1
    time_channels: int = 0

    @property
    def dense_intermediate_size(self):
        return (self.hidden_size * self.intermediate_factor * 2 // 3) // 4 * 4


@dataclass(frozen=True)
class BlockWindow:
    shape: tuple[int, int, int]
    block: tuple[int, int, int] = (8, 4, 4)
    radius: tuple[int, int, int] = (2, 2, 2)

    def attention(self, q, k, v):
        n_video = prod(self.shape)
        bounds = tuple(ceil(size / block) for size, block in zip(self.shape, self.block))
        grid = torch.arange(n_video, device=q.device).reshape(self.shape)
        tail = torch.arange(n_video, q.shape[0], device=q.device)
        outputs = torch.empty_like(q)
        q, k, v = [value.transpose(0, 1).unsqueeze(0) for value in (q, k, v)]

        def apply(indices, kv_indices=None):
            keys = k if kv_indices is None else k.index_select(2, kv_indices)
            values = v if kv_indices is None else v.index_select(2, kv_indices)
            result = F.scaled_dot_product_attention(
                q.index_select(2, indices), keys, values, enable_gqa=q.shape[1] != k.shape[1],
            )
            outputs.index_copy_(0, indices, result[0].transpose(0, 1))

        for index in product(*(range(limit) for limit in bounds)):
            q_indices = grid[tuple(slice(i * b, (i + 1) * b) for i, b in zip(index, self.block))]
            extent = tuple(
                slice(max(0, i - r) * b, (i + r + 1) * b)
                for i, r, b in zip(index, self.radius, self.block)
            )
            apply(q_indices.flatten(), torch.cat((grid[extent].flatten(), tail)))
        for indices in tail.split(128):
            if indices.numel():
                apply(indices)
        return outputs


class RefinerAttention(nn.Module):
    def __init__(self, config, groups):
        super().__init__()
        width, dim = config.hidden_size, config.head_dim
        self.q_heads, self.kv_heads, self.dim = config.query_heads, config.num_query_groups, dim
        self.pre_norm = OffsetRMSNorm(width, groups)
        self.q_norm = OffsetRMSNorm(dim, groups)
        self.k_norm = OffsetRMSNorm(dim, groups)
        self.linear_qkv = ModalityLinear(width, width + 2 * dim * self.kv_heads, groups, config.dtype)
        self.linear_g = ModalityLinear(width, self.q_heads, groups, config.dtype)
        self.linear_proj = ModalityLinear(width, width, groups, config.dtype)

    def forward(self, x, sizes, order, inverse, rope, window):
        value = self.pre_norm(x, sizes).to(self.linear_qkv.weight.dtype)
        gate = self.linear_g(value, sizes).float().sigmoid().unsqueeze(-1)
        kv_width = self.kv_heads * self.dim
        q, k, v = self.linear_qkv(value, sizes).float().split((x.shape[-1], kv_width, kv_width), dim=-1)
        q = self.q_norm(q.reshape(-1, self.q_heads, self.dim), sizes)
        k = self.k_norm(k.reshape(-1, self.kv_heads, self.dim), sizes)
        q = apply_rotary(q[inverse], *rope).to(value.dtype)
        k = apply_rotary(k[inverse], *rope).to(value.dtype)
        v = v.reshape(-1, self.kv_heads, self.dim)[inverse].to(value.dtype)
        out = window.attention(q, k, v)
        return self.linear_proj((gate * out[order]).flatten(1).to(value.dtype), sizes)


class RefinerLayer(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        groups = 3 if index in config.mm_layers else 1
        self.attention = RefinerAttention(config, groups)
        self.mlp = DenseMLP(config, groups)

    def forward(self, x, sizes, order, inverse, rope, window):
        x = x + self.attention(x, sizes, order, inverse, rope, window)
        return self._feed_forward(x, sizes)

    def _feed_forward(self, x, sizes, chunk_size=8192):
        # MLP tokens are independent. A full 1080p latent grid would otherwise
        # materialize multiple 20-GiB SwiGLU intermediates at once.
        dtype = self.mlp.up_gate_proj.weight.dtype
        if x.shape[0] <= chunk_size:
            return x + self.mlp(x.to(dtype), sizes).float()
        result = torch.empty_like(x, dtype=torch.float32)
        offset = 0
        for modality, count in enumerate(sizes):
            for start in range(offset, offset + count, chunk_size):
                end = min(start + chunk_size, offset + count)
                part = x[start:end]
                local_sizes = [0] * len(sizes)
                local_sizes[modality] = end - start
                result[start:end] = part + self.mlp(part.to(dtype), local_sizes).float()
            offset += count
        return result


class RefinerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layers = nn.ModuleList(RefinerLayer(config, index) for index in range(config.num_layers))

    def forward(self, x, sizes, order, inverse, rope, window):
        for layer in self.layers:
            x = layer(x, sizes, order, inverse, rope, window)
        return x


@MODEL_COMPONENTS.register_module()
class Magi2PreviewRefiner(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config if isinstance(config, RefinerConfig) else RefinerConfig(**(config or {}))
        self.pre_adapter = PreAdapter(self.config)
        self.block = RefinerBlock(self.config)
        self.post_adapter = PostAdapter(self.config)

    def forward(self, video, text):
        audio = video.new_empty((1, 0, self.config.audio_in_channels))
        packed = pack_t2av(self.config, video, audio, text[None], video.new_zeros((1,)))
        order = packed.modalities.argsort()
        inverse = order.argsort()
        sizes = tuple(packed.modalities.bincount(minlength=3).tolist())
        x, rope = self.pre_adapter(packed.features, packed.coordinates, sizes, order)
        del packed
        shape = tuple(video.shape[-3:])
        x = self.block(x.to(self.config.dtype), sizes, order, inverse, rope, BlockWindow(shape))
        out = self.post_adapter(x, sizes, inverse)
        return out[:prod(shape), :video.shape[1]].T.reshape_as(video)

    @classmethod
    def from_pretrained(cls, directory):
        from ..checkpoint import load_transformer

        return load_transformer(directory, None, transformer_type=cls).eval().requires_grad_(False)
