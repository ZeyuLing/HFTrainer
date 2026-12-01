"""Dense Qwen3.8 autoregressive text and vision-language backbone."""
from types import SimpleNamespace
import itertools

import torch
from torch import nn

from .text import Qwen38DecoderLayer, Qwen38RMSNorm
from .vision import Qwen38VisionModel


class Qwen38ForCausalLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        text = SimpleNamespace(**config.get("text_config", config))
        if len(text.layer_types) != text.num_hidden_layers or set(text.layer_types) - {"linear_attention", "full_attention"}:
            raise ValueError("Invalid Qwen3.8 layer schedule")
        if text.rope_parameters.get("rope_type", "default") != "default" or text.hidden_act != "silu":
            raise ValueError("Unsupported Qwen3.8 RoPE or MLP variant")
        text.attention_dropout = getattr(text, "attention_dropout", 0.)
        text.attention_bias = getattr(text, "attention_bias", False)
        self.text_config = text
        self.model = nn.Module()
        lm = self.model.language_model = nn.Module()
        lm.embed_tokens = nn.Embedding(text.vocab_size, text.hidden_size)
        lm.layers = nn.ModuleList(Qwen38DecoderLayer(text, i) for i in range(text.num_hidden_layers))
        lm.norm = Qwen38RMSNorm(text.hidden_size, text.rms_norm_eps)
        self.lm_head = nn.Linear(text.hidden_size, text.vocab_size, bias=False)
        if getattr(text, "tie_word_embeddings", False):
            self.lm_head.weight = lm.embed_tokens.weight
        if config.get("vision_config"):
            self.model.visual = Qwen38VisionModel(SimpleNamespace(**config["vision_config"]))

    def _embed_media(self, ids, valid, x, positions, media):
        vision = self.model.visual
        merge = vision.spatial_merge_size
        modality = torch.zeros_like(ids)
        grids = {}
        for kind, token, pixels, grid in media:
            if pixels is None:
                continue
            if grid.ndim != 2 or grid.size(1) != 3 or not grid.numel():
                raise ValueError("Expected a nonempty (items, 3) visual grid")
            entries = grid.tolist()
            for frames, height, width in entries:
                if min(frames, height, width) < 1 or height % merge or width % merge:
                    raise ValueError("Invalid visual grid for the configured spatial merge")
                if kind == 1 and frames != 1:
                    raise ValueError("An image must have a single temporal grid cell")
            expected_patches = sum(t * h * w for t, h, w in entries)
            if pixels.ndim != 2 or pixels.size(0) != expected_patches:
                raise ValueError("Patch count differs from visual grid")
            slots = ids.eq(token) & valid
            if int(slots.sum()) != expected_patches // merge ** 2:
                raise ValueError("Visual feature count differs from placeholder count")
            x = x.masked_scatter(slots.unsqueeze(-1), vision(pixels, grid).to(x))
            modality[slots] = kind
            # The processor wraps each temporal video slice in its own timestamped
            # text span. Each span gets an independent spatial mRoPE origin.
            grids[kind] = iter((h // merge, w // merge) for t, h, w in entries for _ in range(t))

        for batch in range(len(ids)):
            active = valid[batch].nonzero().flatten()
            cursor = offset = 0
            for kind, group in itertools.groupby(modality[batch, active].tolist()):
                length = sum(1 for _ in group)
                indices = active[offset:offset + length]
                if kind:
                    grid = next(grids[kind], None)
                    if grid is None or grid[0] * grid[1] != length:
                        raise ValueError("Each visual placeholder span must match one merged frame")
                    height, width = grid
                    hw = torch.arange(length, device=x.device)
                    coords = torch.stack((torch.zeros_like(hw), hw // width, hw % width))
                    positions[:, batch, indices] = cursor + coords
                    cursor += max(height, width)
                else:
                    positions[:, batch, indices] = cursor + torch.arange(length, device=x.device)
                    cursor += length
                offset += length
        return x

    def forward(self, input_ids, attention_mask=None, *, pixel_values=None, image_grid_thw=None,
                pixel_values_videos=None, video_grid_thw=None):
        lm = self.model.language_model
        valid = torch.ones_like(input_ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
        x = lm.embed_tokens(input_ids)
        positions = valid.long().cumsum(-1).sub(1).clamp_min(0).expand(3, -1, -1).clone()
        if (pixel_values is None) != (image_grid_thw is None) or (pixel_values_videos is None) != (video_grid_thw is None):
            raise ValueError("Each visual input needs matching pixels and grid_thw")
        if pixel_values is not None or pixel_values_videos is not None:
            if not hasattr(self.model, "visual"):
                raise ValueError("Visual inputs require a vision encoder")
            media = ((1, self.config.get("image_token_id"), pixel_values, image_grid_thw),
                     (2, self.config.get("video_token_id"), pixel_values_videos, video_grid_thw))
            x = self._embed_media(input_ids, valid, x, positions, media)
        c = self.text_config
        rope = c.rope_parameters
        dim = int(c.head_dim * rope.get("partial_rotary_factor", 1.))
        inv = rope["rope_theta"] ** (-torch.arange(0, dim, 2, device=x.device).float() / dim)
        angles = positions.unsqueeze(-1).float() * inv
        freqs = angles[0].clone()
        sections = rope.get("mrope_section", [11, 11, 10])
        for axis in (1, 2):
            indices = slice(axis, sections[axis] * 3, 3)
            freqs[..., indices] = angles[axis, ..., indices]
        angles = torch.cat((freqs, freqs), dim=-1)
        rotary = angles.cos().to(x), angles.sin().to(x)
        length = input_ids.size(1)
        causal = torch.ones(length, length, device=x.device, dtype=torch.bool).tril() & valid[:, None, None, :]
        for layer in lm.layers:
            x = layer(x, rotary, valid, causal)
        return self.lm_head(lm.norm(x))
