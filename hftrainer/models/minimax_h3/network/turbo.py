"""Inference for the curve-basis Ref2VA denoiser and its Fun Union pose branch."""

import json

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

from .transformer import (
    MiniMaxH3Attention,
    MiniMaxH3AttnProcessor,
    MiniMaxH3Transformer3DModel,
    MiniMaxH3TransformerBlock,
)


class _TurboAttention(MiniMaxH3AttnProcessor):
    @staticmethod
    def apply_rotary(x, cos, sin):
        # The pruned model rounds the first product before the fused multiply-add.
        width = cos.shape[-1]
        left, right = x[..., :width].chunk(2, dim=-1)
        cos = cos[:, None, : width // 2].to(x.dtype)
        sin = sin[:, None, : width // 2].to(x.dtype)
        return torch.cat(
            (
                (left * cos).addcmul(right, -sin),
                (right * cos).addcmul(left, sin),
                x[..., width:],
            ),
            dim=-1,
        )


def _convert(key, tensor, config):
    # Comfy-Org publishes contiguous Q, K, V (raw upstream shards interleave heads).
    if key.endswith(".attn.qkv_proj.weight"):
        prefix = key.removesuffix("qkv_proj.weight").replace(
            "token_refiner.blocks.", "token_refiner.refiner_blocks."
        )
        if prefix.startswith("blocks."):
            prefix = "transformer_blocks." + prefix[len("blocks.") :]
        return {
            prefix + f"to_{name}.weight": part
            for name, part in zip("qkv", tensor.chunk(3))
        }
    return MiniMaxH3Transformer3DModel._convert_checkpoint_tensor(key, tensor, config)


def load_weights(module, path, config, device, lora_path=None):
    """Merge the fused adapter in its published basis, then convert to local names."""
    state = {}
    with safe_open(str(path), framework="pt", device="cpu") as weights:
        adapter = {}
        if lora_path:
            with safe_open(str(lora_path), framework="pt", device="cpu") as source:
                adapter = {k: source.get_tensor(k) for k in source.keys()}  # noqa: SIM118
        for key in weights.keys():  # noqa: SIM118 - safetensors reader
            tensor = weights.get_tensor(key).to(device)
            prefix = "diffusion_model." + key.removesuffix(".weight")
            down_key = prefix + ".lora_A.weight"
            if key.endswith(".weight") and down_key in adapter:
                down = adapter.pop(down_key).to(device, torch.float32)
                up = adapter.pop(prefix + ".lora_B.weight").to(device, torch.float32)
                scale = float(adapter.pop(prefix + ".alpha")) / down.shape[0]
                tensor = (tensor.half() + ((up @ down) * scale).half()).to(tensor.dtype)
            if ".adaln_proj." in key:
                tensor = tensor.float()
            state.update(_convert(key, tensor, config))
        if adapter:
            raise ValueError(f"Unmatched Ref2VA adapter keys: {list(adapter)[:3]}")
    module.load_state_dict(state, assign=True, strict=True)
    for layer in module.modules():
        if isinstance(layer, MiniMaxH3Attention):
            layer.set_processor(_TurboAttention())
    return module.eval()


def _segments(indices):
    # The text, reference, audio and generated rows form a handful of long runs.
    ends = (indices[1:] != indices[:-1]).nonzero().flatten().add(1).tolist()
    starts = [0, *ends]
    return list(zip(starts, [*ends, indices.numel()], indices[starts].tolist()))


def _curve_block(block, hidden, embedding, segments, rotary):
    modulation = block.adaln_proj.linear(embedding).reshape(-1, 6, hidden.shape[-1])
    modulation = modulation.to(hidden.dtype)
    for offset, norm in ((0, block.norm1), (3, block.norm2)):
        normalized = norm(hidden)
        for start, end, row in segments:
            shift, scale = modulation[row, offset : offset + 2]
            normalized[:, start:end].mul_(1 + scale).add_(shift)
        update = block.attn(normalized, rotary) if offset == 0 else block.ff(normalized)
        for start, end, row in segments:
            hidden[:, start:end].addcmul_(
                update[:, start:end], modulation[row, offset + 2]
            )
    return hidden


class PoseControl(nn.Module):
    """Union 2.0 control blocks operate on the same packed stream as the denoiser."""

    def __init__(self, config, layers, input_width):
        super().__init__()
        self.layers = tuple(layers)
        if not layers or layers[0] != 0 or sorted(set(layers)) != list(layers):
            raise ValueError("Control injection layers must increase from zero")
        hidden = config.hidden_size
        self.control_proj_in = nn.Linear(input_width, hidden)
        self.control_blocks = nn.ModuleList()
        for layer in layers:
            if layer >= config.num_layers:
                raise ValueError("Control injection layer exceeds denoiser depth")
            block = MiniMaxH3TransformerBlock(
                hidden,
                config.num_attention_heads,
                config.attention_head_dim,
                config.ffn_dim,
                config.time_embed_dim,
                config.norm_eps,
                config.qk_norm_eps,
            )
            if layer == 0:
                block.before_proj = nn.Linear(hidden, hidden)
            block.after_proj = nn.Linear(hidden, hidden)
            self.control_blocks.append(block)

    @classmethod
    def load(cls, path, config, device):
        with safe_open(str(path), framework="pt", device="cpu") as weights:
            metadata = weights.metadata() or {}
            if metadata.get("minimax_h3_fun_controlnet") != "adaln_basis":
                raise ValueError("Expected a curve-basis H3 Fun ControlNet")
            layers = json.loads(metadata["control_blocks_places"])
            width = weights.get_slice("control_proj_in.weight").get_shape()[1]
        with torch.device("meta"):
            model = cls(config, layers, width)
        return load_weights(model, path, config, device)

    def start(self, hidden, hint_rows, layout):
        rows = F.pad(
            hint_rows,
            (
                0,
                self.control_proj_in.in_features - hint_rows.shape[-1],
                layout.num_condition_video_rows,
                0,
            ),
        )
        stream = hidden.clone()
        stream[:, layout.video_indices] = self.control_proj_in(rows.float()).to(
            hidden.dtype
        )
        return self.control_blocks[0].before_proj(stream) + hidden


class Ref2VATurboDenoiser(MiniMaxH3Transformer3DModel):
    """The pruned distribution replaces the time MLP with a tabulated 8D curve."""

    @classmethod
    def load(cls, base, lora, device):
        with safe_open(str(base), framework="pt", device="cpu") as weights:
            grid, dim = weights.get_slice("adaln_t_table").get_shape()
            inv_freq = weights.get_tensor("rope.inv_freq").to(device)
        with torch.device("meta"):
            model = cls(time_embed_dim=dim)
            del model.time_embedder
            model.register_buffer("adaln_t_table", torch.empty(grid, dim))
        load_weights(model, base, model.config, device, lora)
        model.rope.inv_freq = inv_freq
        return model

    def velocity(
        self,
        video_rows,
        audio_rows,
        text,
        layout,
        times,
        inverse,
        control=None,
        hint_rows=None,
        strength=1.0,
    ):
        hidden = text.new_empty(1, layout.sequence_length, text.shape[-1])
        hidden[:, layout.text_indices] = text
        hidden[:, layout.video_indices] = self.proj_in(video_rows).to(text.dtype)
        hidden[:, layout.audio_indices] = self.audio_proj_in(audio_rows).to(text.dtype)
        position = times * (self.adaln_t_table.shape[0] - 1)
        lower = position.long().clamp(0, self.adaln_t_table.shape[0] - 2)
        embedding = torch.lerp(
            self.adaln_t_table[lower],
            self.adaln_t_table[lower + 1],
            (position - lower)[:, None],
        )
        segments = _segments(inverse * 3 + layout.token_tags)
        rotary = self.rope(layout.position_ids)
        if control is not None:
            stream = control.start(hidden, hint_rows, layout)
        for index, block in enumerate(self.transformer_blocks):
            hidden = _curve_block(block, hidden, embedding, segments, rotary)
            if control is not None and index in control.layers:
                branch = control.control_blocks[control.layers.index(index)]
                stream = _curve_block(branch, stream, embedding, segments, rotary)
                skip = branch.after_proj(stream)
                skip[:, layout.audio_indices] = 0
                hidden.add_(skip, alpha=strength)
        shift, scale = self.norm_out.linear(embedding).chunk(2, dim=-1)

        def project(indices, head):
            row = inverse[indices[0]]
            normalized = self.norm_out.norm(hidden[:, indices])
            return head(normalized * (1 + scale[row]) + shift[row])[0]

        return project(layout.target_video_indices, self.proj_out), project(
            layout.target_audio_indices, self.audio_proj_out
        )
