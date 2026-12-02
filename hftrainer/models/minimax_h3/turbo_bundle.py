"""Local readers for the Comfy-Org H3 Ref2VA Turbo inference distribution."""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

from hftrainer.registry import MODEL_BUNDLES

from .network.processor import MiniMaxH3Processor
from .network.qwen3_vl.modeling import (
    BaseModelOutputWithDeepstackFeatures,
    MiniMaxH3Qwen3VLEncoder,
    Qwen3VLTextAttention,
    Qwen3VLTextRMSNorm,
    Qwen3VLVisionAttention,
    Qwen3VLVisionModel,
    _vision_interpolation_indices_and_weights,
)
from .network.tokenizer import MiniMaxH3Tokenizer
from .network.turbo import PoseControl, Ref2VATurboDenoiser
from .network.video_vae import AutoencoderKLMiniMaxH3


def _rotate(x, cos, sin):
    left, right = x.chunk(2, dim=-1)
    c, s = cos[..., : left.shape[-1]], sin[..., : left.shape[-1]]
    return torch.cat(
        ((left * c).addcmul(right, -s), (right * c).addcmul(left, s)), dim=-1
    )


def _text_rotary(q, k, cos, sin):
    return _rotate(q, cos.unsqueeze(1), sin.unsqueeze(1)), _rotate(
        k, cos.unsqueeze(1), sin.unsqueeze(1)
    )


class _TurboVisionAttention(Qwen3VLVisionAttention):
    def forward(
        self, hidden_states, cu_seqlens, position_embeddings, output_attentions=False
    ):
        # Each call contains the patches for exactly one timestamp.
        q, k, v = (
            self.qkv(hidden_states)
            .reshape(-1, 3, self.num_heads, self.head_dim)
            .unbind(1)
        )
        cos, sin = (v.unsqueeze(1) for v in position_embeddings)
        q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)
        out = F.scaled_dot_product_attention(
            *(v.transpose(0, 1).unsqueeze(0) for v in (q, k, v))
        )
        return self.proj(out.transpose(1, 2).reshape(-1, self.dim)), None


class _TurboVision(Qwen3VLVisionModel):
    def _position_embedding(self, grid_thw):
        indices, weights = _vision_interpolation_indices_and_weights(
            grid_thw, self.num_grid_per_side, self.spatial_merge_size
        )
        # This release interpolates the learned positions in the stored BF16
        # precision and rounds after each addition, before the FP32 vision blocks.
        positions = (
            self.pos_embed(indices) * weights.to(self.pos_embed.weight)[:, :, None]
        )
        a, b, c, d = positions.unbind(1)
        return a + b + c + d

    def forward(self, hidden_states, grid_thw, **kwargs):
        results = []
        offset = 0
        for time, height, width in grid_thw.tolist():
            count = height * width
            grid = grid_thw.new_tensor([[1, height, width]])
            for _ in range(time):
                results.append(
                    super().forward(
                        hidden_states[offset : offset + count], grid, **kwargs
                    )
                )
                offset += count
        return BaseModelOutputWithDeepstackFeatures(
            last_hidden_state=torch.cat([r.last_hidden_state for r in results]),
            pooler_output=torch.cat([r.pooler_output for r in results]),
            deepstack_features=[
                torch.cat(rows)
                for rows in zip(*(r.deepstack_features for r in results))
            ],
        )


class _RotatedInt8Linear(nn.Module):
    """ConvRot INT8 storage with full-precision text-encoding matmul."""

    def __init__(self, weight, scale, group_size):
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("scale", scale)
        self.group_size = group_size

    def forward(self, x):
        # Dequantize one projection at a time so a 32B FP32 encoder fits on one H20.
        # The reference text-encoding path preserves FP32 activations.
        import comfy_kitchen as ck

        with ck.use_backend("eager"):
            weight = torch.ops.comfy_kitchen.dequantize_int8_convrot_weight_dtype(
                self.weight, self.scale, self.group_size, 0
            )
        return F.linear(x, weight)


def _text_encoder(path, device):
    import comfy_kitchen  # noqa: F401 - registers the INT8 kernel

    with torch.device("meta"):
        encoder = MiniMaxH3Qwen3VLEncoder(
            text_config={
                "hidden_size": 5120,
                "intermediate_size": 25600,
                "num_hidden_layers": 50,
                "num_attention_heads": 64,
                "num_key_value_heads": 8,
                "rope_theta": 5000000,
            },
            vision_config={"out_hidden_size": 5120},
        )
        # Layer 50 is consumed before final normalization and vocabulary projection.
        encoder.model.visual = _TurboVision(encoder.config.vision_config)
        for block in encoder.model.visual.blocks:
            block.attn = _TurboVisionAttention(encoder.config.vision_config)
        for name, layer in list(encoder.model.language_model.named_modules()):
            if isinstance(layer, Qwen3VLTextRMSNorm):
                parent, _, attr = name.rpartition(".")
                setattr(
                    encoder.model.language_model.get_submodule(parent),
                    attr,
                    nn.RMSNorm(layer.weight.shape, eps=layer.variance_epsilon),
                )
            elif isinstance(layer, Qwen3VLTextAttention):
                layer.apply_rotary = _text_rotary
                layer.attention_backend = "sdpa_repeat_kv"
        del encoder.lm_head
        encoder.model.language_model.norm = nn.Identity()
    state = {}
    with safe_open(str(path), framework="pt", device="cpu") as weights:
        for key in weights.keys():  # noqa: SIM118 - safetensors reader
            if key.endswith((".weight_scale", ".comfy_quant")):
                continue
            name = (
                "model." + key
                if key.startswith("visual.")
                else key.replace("model.", "model.language_model.", 1)
            )
            tensor = weights.get_tensor(key).to(device)
            if tensor.dtype == torch.int8:
                prefix = key.removesuffix(".weight")
                meta = json.loads(
                    bytes(weights.get_tensor(prefix + ".comfy_quant").tolist())
                )
                if meta["format"] != "int8_tensorwise" or not meta.get("convrot"):
                    raise ValueError(f"Unsupported INT8 format for {key}")
                scale = weights.get_tensor(prefix + ".weight_scale").to(device)
                module_name = name.removesuffix(".weight")
                parent, leaf = module_name.rsplit(".", 1)
                setattr(
                    encoder.get_submodule(parent),
                    leaf,
                    _RotatedInt8Linear(tensor, scale, meta["convrot_groupsize"]),
                )
                state[name] = tensor
                state[module_name + ".scale"] = scale
            else:
                state[name] = (
                    tensor if key == "visual.pos_embed.weight" else tensor.float()
                )
    encoder.load_state_dict(state, assign=True, strict=True)
    encoder._materialize_nonpersistent_buffers(device)
    patch = encoder.model.visual.patch_embed.proj
    patch.to(memory_format=torch.channels_last_3d)
    # CUDA pow rounds differently from the reference CPU frequency table.
    vision_rope = encoder.model.visual.rotary_pos_emb
    vision_rope.reset_inv_freq("cpu")
    vision_rope.to(device)
    return encoder.eval()


class _TurboVideoBlock(nn.Module):
    """Decode the release's head-interleaved QKV with FP16 residual arithmetic."""

    def __init__(self, block):
        super().__init__()
        self.norm1, self.norm2 = block.norm1, block.norm2
        self.scale1, self.scale2 = block.scale1, block.scale2
        self.ff = block.ff
        self.attn = block.attn
        dim = self.attn.to_q.in_features
        self.attn.to_qkv = nn.Linear(dim, dim * 3)
        del self.attn.to_q, self.attn.to_k, self.attn.to_v

    def forward(self, x, rotary_emb):
        qkv = self.attn.to_qkv(self.norm1(x))
        q, k, v = qkv.unflatten(-1, (self.attn.heads, 3, -1)).unbind(-2)
        cos, sin = (t.to(q.dtype) for t in rotary_emb)
        rot_dim = cos.shape[-1]

        def norm_rotate(t, norm):
            t = norm(t)
            return torch.cat(
                (_rotate(t[..., :rot_dim], cos, sin), t[..., rot_dim:]), -1
            )

        q = norm_rotate(q, self.attn.norm_q)
        k = norm_rotate(k, self.attn.norm_k)
        out = F.scaled_dot_product_attention(*(t.transpose(1, 2) for t in (q, k, v)))
        out = self.attn.to_out[0](out.transpose(1, 2).flatten(2).nan_to_num())
        x = torch.addcmul(x, out, self.scale1)
        return torch.addcmul(x, self.ff(self.norm2(x)), self.scale2)


class _TurboVideoCodec(AutoencoderKLMiniMaxH3):
    """Blend decoder tiles against the already composited left and upper strips."""

    def _decode_clip(self, z):
        if not self.use_tiling:
            return super()._decode_clip(z)
        ratio = self.spatial_compression_ratio
        ys, heights, overlaps_y = self._split_tiles(
            z.size(-2) * ratio,
            self.tile_sample_min_height,
            self.tile_sample_min_overlap_height,
        )
        xs, widths, overlaps_x = self._split_tiles(
            z.size(-1) * ratio,
            self.tile_sample_min_width,
            self.tile_sample_min_overlap_width,
        )
        rows = []
        previous_strip = None
        for i, (y, h) in enumerate(zip(ys, heights)):
            strip = z[..., y // ratio : (y + h) // ratio, :]
            tiles = [
                strip[..., x // ratio : (x + w) // ratio] for x, w in zip(xs, widths)
            ]
            pieces = []
            left = None
            group_size = 4
            if z.is_cuda:
                free, _ = torch.cuda.mem_get_info(z.device)
                group_size = max(1, min(4, free // (128 * 2**20 * z.size(0))))
            for start in range(0, len(tiles), group_size):
                group = tiles[start : start + group_size]
                decoded = self.decoder(self.post_quant_conv(torch.cat(group)))
                for j, tile in enumerate(decoded.chunk(len(group)), start):
                    if previous_strip is not None:
                        above = previous_strip[..., xs[j] : xs[j] + widths[j]]
                        tile = self._blend(above, tile, overlaps_y[i - 1], -2)
                    if left is not None:
                        tile = self._blend(left, tile, overlaps_x[j - 1], -1)
                    if j < len(xs) - 1:
                        left = tile[..., -overlaps_x[j] :]
                        tile = tile[..., : -overlaps_x[j]]
                    pieces.append(tile)
            row = torch.cat(pieces, -1)
            if i < len(ys) - 1:
                previous_strip = row[..., -overlaps_y[i] :, :]
                row = row[..., : -overlaps_y[i], :]
            rows.append(row)
        return torch.cat(rows, -2)


def _video_vae(path, device):
    with safe_open(str(path), framework="pt", device="cpu") as weights:
        with torch.device("meta"):
            model = _TurboVideoCodec(
                latents_mean=weights.get_tensor("latents_mean").tolist(),
                latents_std=weights.get_tensor("latents_std").tolist(),
            )
            model.decoder.transformer_blocks = nn.ModuleList(
                _TurboVideoBlock(block) for block in model.decoder.transformer_blocks
            )
            model.decoder.position_dtype = None
        state = {}
        for key in weights.keys():  # noqa: SIM118 - safetensors reader
            if key in {"latents_mean", "latents_std", "decoder.mask_token"}:
                continue
            name = (
                key.replace("encoder.down.", "encoder.down_blocks.")
                .replace(".block.", ".resnets.")
                .replace(".downsample.", ".downsamplers.0.")
                .replace(".nin_shortcut.", ".conv_shortcut.")
                .replace("decoder.x_embedder.", "decoder.proj_in.")
            )
            tensor = weights.get_tensor(key).to(device)
            if ".ff.w1." in name:
                gate, value = tensor.chunk(2)
                tensor = torch.cat((value, gate))
            name = (
                name.replace(".ff.w1.", ".ff.net.0.proj.")
                .replace(".ff.w2.", ".ff.net.2.")
                .replace(".attn.to_out.", ".attn.to_out.0.")
            )
            state[name] = tensor
    model.load_state_dict(state, assign=True, strict=True)
    model._materialize_nonpersistent_buffers(device)
    model.decoder.rope.materialize("cpu")
    model.decoder.rope.to(device=device, dtype=next(model.decoder.parameters()).dtype)
    if torch.device(device).type == "cuda":
        # Match the released VAE's cuDNN convolution layout and FP16 rounding.
        for layer in model.encoder.modules():
            if isinstance(layer, nn.Conv3d):
                layer.weight = nn.Parameter(
                    layer.weight.contiguous(memory_format=torch.channels_last_3d),
                    requires_grad=False,
                )
    return model.eval()


@MODEL_BUNDLES.register_module()
class MiniMaxH3TurboBundle(nn.Module):
    """Load each inference stage on demand to fit a single accelerator."""

    def __init__(self, root, tokenizer_path, device="cuda"):
        super().__init__()
        self.root = Path(root)
        self.register_buffer("_device", torch.empty(0, device=device), persistent=False)
        self.processor = MiniMaxH3Processor(
            tokenizer=MiniMaxH3Tokenizer.from_pretrained(tokenizer_path),
            pad_short_video=True,
        )

    @property
    def device(self):
        return self._device.device

    def load_text(self):
        return _text_encoder(
            self.root / "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
            self.device,
        )

    def load_codec(self):
        return _video_vae(
            self.root / "vae/minimax_h3_video_vae_fp16.safetensors", self.device
        )

    def load_denoiser(self):
        return Ref2VATurboDenoiser.load(
            self.root / "diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors",
            self.root
            / "loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
            self.device,
        )

    def load_pose(self, config):
        return PoseControl.load(
            self.root
            / "model_patches/minimax_h3_fun_controlnet_union_2.0_pruned_bf16.safetensors",
            config,
            self.device,
        )
