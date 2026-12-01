"""EdenLive 5B bidirectional DiT with a clean first frame and spatial proxy features."""

import torch
import torch.nn.functional as F
from hftrainer.models.wan.network.transformer import WanTransformer3DModel
from hftrainer.registry import MODEL_COMPONENTS


@MODEL_COMPONENTS.register_module()
class EdenLiveTransformer(WanTransformer3DModel):
    def __init__(self, *, control_dim, **config):
        self.control_dim = control_dim
        super().__init__(**config)
        conv = self.patch_embedding
        self.patch_embedding = torch.nn.Conv3d(
            conv.in_channels + control_dim,
            conv.out_channels,
            conv.kernel_size,
            conv.stride,
        )

    def forward(self, noisy, timestep, text, proxy, first):
        if (
            noisy.ndim != 5
            or first.shape != noisy[:, :, :1].shape
            or noisy.shape[2] < 2
        ):
            raise ValueError(
                "Expected BCTHW noisy latents and one matching reference latent frame"
            )
        if proxy.ndim != 5 or proxy.shape[:3] != (
            noisy.shape[0],
            self.control_dim,
            noisy.shape[2],
        ):
            raise ValueError("Proxy batch, channels and latent frame count must match")
        if any(n % p for n, p in zip(noisy.shape[2:], self.config.patch_size)):
            raise ValueError("Latents must tile into whole patches")
        proxy = F.interpolate(
            proxy, size=noisy.shape[2:], mode="trilinear", align_corners=False
        )
        latent = torch.cat((first, noisy[:, :, 1:]), dim=2)
        tokens, grid, shape = self._patchify(
            torch.cat((latent, proxy.to(latent)), dim=1)
        )
        # Only two distinct timestep embeddings per clip. Broadcast each over its spatial grid.
        times = torch.stack((torch.zeros_like(timestep), timestep), dim=1)
        temb, modulation, text = self.condition_embedder(
            times.flatten(), text, tokens.dtype
        )
        index = (
            torch.arange(grid[0], device=tokens.device)
            .clamp(max=1)
            .repeat_interleave(grid[1] * grid[2])
        )
        modulation = modulation.view(noisy.shape[0], 2, 6, -1)[:, index].float()
        rope = self.rope(grid, tokens.device)
        for block in self.blocks:
            shift, scale, gate, shift_ff, scale_ff, gate_ff = (
                modulation + block.scale_shift_table.float()
            ).unbind(2)
            norm = (block.norm1(tokens.float()) * (1 + scale) + shift).to(tokens.dtype)
            tokens = (
                tokens.float() + gate * block.attn1(norm, rotary_embedding=rope)
            ).to(tokens.dtype)
            tokens = tokens + block.attn2(
                block.norm2(tokens.float()).to(tokens.dtype), text
            )
            norm = (block.norm3(tokens.float()) * (1 + scale_ff) + shift_ff).to(
                tokens.dtype
            )
            tokens = (tokens.float() + gate_ff * block.ffn(norm)).to(tokens.dtype)
        temb = temb.view(noisy.shape[0], 2, -1)[:, index, None].float()
        shift, scale = (self.scale_shift_table.float() + temb).unbind(2)
        tokens = (self.norm_out(tokens.float()) * (1 + scale) + shift).to(tokens.dtype)
        return self._unpatchify(self.proj_out(tokens), grid, shape)
