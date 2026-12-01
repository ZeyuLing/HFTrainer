"""Wan2.1 image and text cross-attention for the EdenLive 14B bidirectional release."""

import torch
from torch import nn
from torch.nn import functional as F

from hftrainer.models.wan.network.transformer import (
    WanAttention,
    WanFP32LayerNorm,
    WanRMSNorm,
    WanTransformer3DModel,
)


class ImageCrossAttention(WanAttention):
    def __init__(self, dim, heads, dim_head, eps):
        super().__init__(dim, heads=heads, dim_head=dim_head, eps=eps)
        self.add_k_proj = nn.Linear(dim, dim)
        self.add_v_proj = nn.Linear(dim, dim)
        self.norm_added_k = WanRMSNorm(dim, eps)

    def forward(self, hidden_states, encoder_hidden_states, attention_mask=None):
        image, text = encoder_hidden_states

        def heads(tensor):
            return tensor.unflatten(-1, (self.heads, self.dim_head)).transpose(1, 2)

        query = heads(self.norm_q(self.to_q(hidden_states)))
        text_out = F.scaled_dot_product_attention(
            query, heads(self.norm_k(self.to_k(text))), heads(self.to_v(text))
        )
        image_out = F.scaled_dot_product_attention(
            query,
            heads(self.norm_added_k(self.add_k_proj(image))),
            heads(self.add_v_proj(image)),
        )
        out = (text_out + image_out).transpose(1, 2).flatten(2)
        return self.to_out[1](self.to_out[0](out))


class ImageProjection(nn.Module):
    def __init__(self, width, dim):
        super().__init__()
        self.norm1 = WanFP32LayerNorm(width)
        self.ff = nn.Module()
        activation = nn.Module()
        activation.proj = nn.Linear(width, width)
        self.ff.net = nn.ModuleList([activation, nn.Dropout(0), nn.Linear(width, dim)])
        self.norm2 = WanFP32LayerNorm(dim)

    def forward(self, x):
        x = F.gelu(self.ff.net[0].proj(self.norm1(x)))
        return self.norm2(self.ff.net[2](x))


class EdenLive14BTransformer(WanTransformer3DModel):
    def __init__(self, *, control_dim, **config):
        super().__init__(**config)
        self.control_dim = control_dim
        dim = self.inner_dim
        conv = self.patch_embedding
        self.patch_embedding = nn.Conv3d(
            conv.in_channels + control_dim, dim, conv.kernel_size, conv.stride
        )
        self.patch_embedding.condition_norm = nn.RMSNorm(control_dim, eps=1e-6)
        self.condition_embedder.image_embedder = ImageProjection(
            config["image_dim"], dim
        )
        for block in self.blocks:
            block.attn2 = ImageCrossAttention(
                dim,
                config["num_attention_heads"],
                config["attention_head_dim"],
                config.get("eps", 1e-6),
            )

    def forward(self, noisy, timestep, text, proxy, first, clip):
        proxy = F.interpolate(
            proxy.to(noisy), size=noisy.shape[2:], mode="trilinear", align_corners=False
        )
        proxy = self.patch_embedding.condition_norm(
            proxy.movedim(1, -1).float()
        ).movedim(-1, 1)
        tokens, grid, shape = self._patchify(
            torch.cat((noisy, first.to(noisy), proxy.to(noisy)), dim=1)
        )
        temb, modulation, text = self.condition_embedder(timestep, text, tokens.dtype)
        modulation = modulation.float().reshape(noisy.shape[0], 6, -1)
        image = self.condition_embedder.image_embedder(clip)
        rope = self.rope(grid, tokens.device)
        for block in self.blocks:
            shift, scale, gate, shift_ff, scale_ff, gate_ff = (
                modulation + block.scale_shift_table.float()
            ).unbind(1)
            norm = (
                block.norm1(tokens.float()) * (1 + scale[:, None]) + shift[:, None]
            ).to(tokens.dtype)
            tokens = (
                tokens.float()
                + gate[:, None] * block.attn1(norm, rotary_embedding=rope)
            ).to(tokens.dtype)
            tokens = tokens + block.attn2(
                block.norm2(tokens.float()).to(tokens.dtype), (image, text)
            )
            norm = (
                block.norm3(tokens.float()) * (1 + scale_ff[:, None])
                + shift_ff[:, None]
            ).to(tokens.dtype)
            tokens = (tokens.float() + gate_ff[:, None] * block.ffn(norm)).to(
                tokens.dtype
            )
        shift, scale = (self.scale_shift_table.float() + temb.float()[:, None]).unbind(
            1
        )
        tokens = (
            self.norm_out(tokens.float()) * (1 + scale[:, None]) + shift[:, None]
        ).to(tokens.dtype)
        return self._unpatchify(self.proj_out(tokens), grid, shape)
