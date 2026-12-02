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
    """Row-scaled INT8 projection with input rotation and dynamic quantization."""

    def __init__(self, weight, scale, group_size):
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("scale", scale)
        self.group_size = group_size

    def forward(self, x):
        # comfy-kitchen provides the low-level INT8 GEMM, not a model runtime.
        import comfy_kitchen as ck

        with ck.use_backend("eager"):
            output = torch.ops.comfy_kitchen.int8_linear(
                x.reshape(-1, x.shape[-1]).contiguous(),
                self.weight,
                self.scale,
                None,
                0,
                True,
                self.group_size,
            )
        return output.view(*x.shape[:-1], self.weight.shape[0])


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
    return encoder.eval()


def _split_video_vae_qkv(tensor, config):
    # The decoder packs Q, K, V inside each head, for both weights and biases.
    heads = config.decoder_num_attention_heads
    head_dim = config.decoder_attention_head_dim
    parts = tensor.unflatten(0, (heads, 3, head_dim)).unbind(1)
    return [part.flatten(0, 1).contiguous() for part in parts]


def _video_vae(path, device):
    with safe_open(str(path), framework="pt", device="cpu") as weights:
        with torch.device("meta"):
            model = AutoencoderKLMiniMaxH3(
                latents_mean=weights.get_tensor("latents_mean").tolist(),
                latents_std=weights.get_tensor("latents_std").tolist(),
            )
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
            if ".attn.to_qkv." in name:
                for letter, part in zip(
                    "qkv", _split_video_vae_qkv(tensor, model.config)
                ):
                    state[name.replace("to_qkv", "to_" + letter)] = part
                continue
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
