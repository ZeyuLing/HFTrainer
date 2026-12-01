"""Repository-native, full DeepSeek V4.1 Flash SFT backbone."""
import math

import torch
from torch import distributed as dist
from torch import nn
from torch.nn import functional as F

from ..image_processor import IMAGE, IMAGE_END, IMAGE_NEW_LINE, IMAGE_START, image_token_types
from ..vision import DeepSeekV41Vision
from .attention import DeepseekV41Attention, DeepseekV41AttentionState
from .decoder_config import DecoderConfig
from .experts import MixtureOfExperts
from .memory import EngramHasher, EngramMemory
from .residual import DeepseekV41HyperConnection, DeepseekV41RMSNorm


class LanguageHead(nn.Linear):
    """Compute logits in FP32 from the BF16 checkpoint head, as in ParallelHead."""

    def forward(self, hidden):
        return F.linear(hidden.float(), self.weight.float())


class DecoderBlock(nn.Module):
    def __init__(self, config, layer):
        super().__init__()
        self.attn = DeepseekV41Attention(config, layer)
        self.ffn = MixtureOfExperts(config)
        self.attn_hc = DeepseekV41HyperConnection(config)
        self.ffn_hc = DeepseekV41HyperConnection(config)
        self.attn_norm = DeepseekV41RMSNorm(config.hidden_size, config.rms_norm_eps, config.dtype)
        self.ffn_norm = DeepseekV41RMSNorm(config.hidden_size, config.rms_norm_eps, config.dtype)
        self.engram = EngramMemory(config, layer) if layer in config.engram_layer_ids else None

    def forward(self, streams, coefficients, state, positions, valid, image_mask, hashes, cp_group):
        if self.engram is not None:
            streams = self.engram(streams, hashes, valid & ~image_mask)
        mix = self.attn_hc(streams)
        collapsed = self.attn_hc.collapse(streams, coefficients)
        attended = self.attn(self.attn_norm(collapsed), position_ids=positions, state=state,
                             attention_mask=valid, cp_group=cp_group)
        streams = self.attn_hc.expand(attended.hidden_states, streams, mix)
        ffn_mix = self.ffn_hc(streams)
        collapsed = self.ffn_hc.collapse(streams, mix.pre)
        updated = self.ffn(self.ffn_norm(collapsed), image_mask)
        return self.ffn_hc.expand(updated, streams, ffn_mix), ffn_mix.pre, attended.state


class DeepSeekV41ForCausalLM(nn.Module):
    """Autoregressive multimodal backbone with floating-point trainable experts and Engram tables."""

    def __init__(self, config):
        super().__init__()
        self.architecture = config
        config = self.config = DecoderConfig.from_checkpoint(config)
        self.context_parallel_size = 1
        self.pad_multiple = math.lcm(2, *[value for value in config.compress_ratios if value])
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, dtype=config.dtype)
        self.layers = nn.ModuleList(DecoderBlock(config, stage) for stage in range(config.num_hidden_layers))
        self.norm = DeepseekV41RMSNorm(config.hidden_size, config.rms_norm_eps, config.dtype)
        self.lm_head = LanguageHead(config.hidden_size, config.vocab_size, bias=False, dtype=config.dtype)
        self.visual = DeepSeekV41Vision(self.architecture)
        for name in ("image_start", "image_end", "image_newline"):
            tensor = torch.empty(config.hidden_size, dtype=config.dtype)
            self.register_parameter(name, nn.Parameter(nn.init.normal_(tensor, std=config.initializer_range)))
        self.frozen_banks = None
        self.read_only_banks = False
        self.hashes = None
        self.hash_slots = {layer: index for index, layer in enumerate(config.engram_layer_ids)}

    @property
    def has_read_only_banks(self):
        return self.frozen_banks is not None or self.read_only_banks

    def prepare_tokenizer(self, tokenizer):
        if self.hash_slots:
            self.hashes = EngramHasher(self.config, tokenizer).to(self.embed_tokens.weight.device)

    def _fuse_images(self, token_ids, local_ids, token_types, pixels, grids, start):
        embeddings = self.embed_tokens(local_ids)
        if pixels is None:
            if torch.any(token_types >= 0):
                raise ValueError("Visual token layout has no pixel data")
            return embeddings
        if grids is None or grids.ndim != 2 or grids.size(1) != 2:
            raise ValueError("Expected height and width for each image in batch order")
        ratio = self.visual.args.vision_downsample_ratio
        starts = (token_types == IMAGE_START).nonzero().tolist()
        if len(starts) != len(grids):
            raise ValueError("Image grids and start markers differ")
        patch_start = 0
        visual_positions = 0
        indices, replacements = [], []
        for (batch, position), (height, width) in zip(starts, grids.tolist(), strict=True):
            if min(height, width) < 1:
                raise ValueError("Image grid dimensions must be positive")
            patch_stop = patch_start + height * width
            # The aligner right/bottom-pads partial patch groups before pooling.
            rows, columns = (height + ratio - 1) // ratio, (width + ratio - 1) // ratio
            types = image_token_types(rows, columns).to(token_types.device)
            stop = position + types.numel()
            visual_positions += types.numel()
            if (not torch.equal(token_types[batch, position:stop], types)
                    or torch.any(token_ids[batch, position:stop] != self.visual.args.image_token_id)):
                raise ValueError("Checkpoint image token layout differs from the trajectory")
            if position < start + local_ids.size(1) and stop > start:
                features = self.visual(pixels[patch_start:patch_stop], height, width).to(embeddings.dtype)
                span = features.new_empty((types.numel(), embeddings.shape[-1]))
                span[types == IMAGE] = features
                span[types == IMAGE_START] = self.image_start
                span[types == IMAGE_END] = self.image_end
                span[types == IMAGE_NEW_LINE] = self.image_newline
                start_overlap, stop_overlap = max(start, position), min(start + local_ids.size(1), stop)
                idx = torch.arange(start_overlap - start, stop_overlap - start, device=embeddings.device)
                indices.append(batch * local_ids.size(1) + idx)
                replacements.append(span[start_overlap-position:stop_overlap-position])
            patch_start = patch_stop
        if visual_positions != (token_types >= 0).sum().item():
            raise ValueError("Unexpected visual tokens outside image spans")
        if patch_start != pixels.shape[0]:
            raise ValueError("Unused image patches in trajectory")
        if indices:
            embeddings = embeddings.flatten(0, 1).index_copy(0, torch.cat(indices), torch.cat(replacements)).reshape_as(embeddings)
        return embeddings

    def _context(self):
        size = self.context_parallel_size
        if size == 1:
            return None, 0
        if not dist.is_initialized() or dist.get_world_size() != size:
            raise RuntimeError("Launch one process per context shard for DeepSeek V4.1 SFT")
        return dist.group.WORLD, dist.get_rank()

    # The official graph chooses precision per operator. The runner may enable
    # mixed precision globally, which would downcast FP32 router/mHC projections.
    @torch.autocast(device_type="cuda", enabled=False)
    @torch.autocast(device_type="cpu", enabled=False)
    def forward(self, input_ids, attention_mask=None, *, vision_token_types=None,
                pixel_values=None, image_grid_hws=None):
        if self.has_read_only_banks and torch.is_grad_enabled() and any(
            p.requires_grad and ".lora_" not in name for name, p in self.named_parameters()
        ):
            raise RuntimeError("Full DeepSeek training requires bank_mode='dense'")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        if input_ids.ndim != 2 or not input_ids.size(1) or attention_mask.shape != input_ids.shape:
            raise ValueError("Expected [batch, sequence] IDs and attention mask")
        if torch.any((attention_mask != 0) & (attention_mask != 1)):
            raise ValueError("Expected a binary attention mask")
        if input_ids.size(1) > self.config.max_position_embeddings:
            raise ValueError("Input exceeds the model context")
        if self.hash_slots and self.hashes is None:
            raise RuntimeError("Initialize the Engram hash mapping from the checkpoint tokenizer")
        types = torch.full_like(input_ids, -1) if vision_token_types is None else vision_token_types
        if types.shape != input_ids.shape:
            raise ValueError("Image token metadata must match the full input sequence")
        # CSA2 compression groups begin at the first real token, even in a
        # left-padded batch. Compact contiguous spans before constructing groups
        # and restore the original column positions for the caller's labels.
        offsets = None
        if attention_mask.shape[1] > 1 and torch.any(attention_mask[:, 1:].bool() & ~attention_mask[:, :-1].bool()):
            if self.context_parallel_size != 1:
                raise ValueError("Context parallelism requires right padding")
            active = attention_mask.bool()
            first = active.to(torch.long).argmax(1, keepdim=True)
            columns = torch.arange(input_ids.size(1), device=input_ids.device).expand_as(input_ids)
            order = (columns + first) % input_ids.size(1)
            attention_mask = attention_mask.gather(1, order)
            if torch.any(attention_mask[:, 1:].bool() & ~attention_mask[:, :-1].bool()):
                raise ValueError("Each attention mask must contain one contiguous token span")
            input_ids = input_ids.gather(1, order)
            types = types.gather(1, order)
            offsets = (columns - first) % input_ids.size(1)
        group, rank = self._context()
        block = self.context_parallel_size * self.pad_multiple
        pad = (-input_ids.shape[1]) % block
        token_ids = F.pad(input_ids, (0, pad), value=0)
        types = F.pad(types, (0, pad), value=-1)
        valid = F.pad(attention_mask.bool(), (0, pad), value=False)
        width = token_ids.size(1) // self.context_parallel_size
        start = rank * width
        local = slice(start, start + width)
        images = types[:, local] >= 0
        embeddings = self._fuse_images(token_ids, token_ids[:, local], types, pixel_values, image_grid_hws, start)
        streams = embeddings.unsqueeze(2).expand(-1, -1, self.config.hc_mult, -1)
        coefficients = embeddings.new_zeros((*embeddings.shape[:2], self.config.hc_mult), dtype=torch.float32)
        coefficients[..., 0] = 1
        positions = torch.arange(start, start + width, device=embeddings.device).unsqueeze(0)
        hashes = None if self.hashes is None else self.hashes(token_ids, valid & (types < 0), start, width)
        state = DeepseekV41AttentionState()
        for index, layer in enumerate(self.layers):
            layer_hashes = hashes[:, :, self.hash_slots[index]] if index in self.hash_slots else None
            streams, coefficients, state = layer(streams, coefficients, state, positions, valid[:, local], images,
                                                  layer_hashes, group)
        hidden = self.norm(DeepseekV41HyperConnection.collapse(streams, coefficients))
        hidden = hidden[:, :input_ids.size(1)]
        if offsets is not None:
            hidden = hidden.gather(1, offsets.unsqueeze(-1).expand_as(hidden))
        return self.lm_head(hidden)
