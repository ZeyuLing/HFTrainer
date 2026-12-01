"""Stateless Engram lookup and the released signed square-root residual gate."""

import numpy as np
import torch
from torch import nn

from .engram import EngramLayout, build_compressed_token_map, compute_hash_multipliers
from .quantization import quantize_linear_input


class EngramHasher(nn.Module):
    def __init__(self, config, tokenizer):
        super().__init__()
        layout = EngramLayout.from_args(config)
        self.depth = layout.max_ngram_size
        token_map, compressed_vocab = build_compressed_token_map(tokenizer)
        if compressed_vocab != config.engram_compressed_vocab_size:
            raise ValueError(f"Expected {config.engram_compressed_vocab_size} compressed tokens, got {compressed_vocab}")
        self.pad = token_map[config.engram_pad_token_id]
        self.register_buffer("token_map", torch.as_tensor(token_map), persistent=False)
        self.register_buffer("primes", torch.tensor(layout.primes), persistent=False)
        prime_groups = [[value for group in layer for value in group] for layer in layout.primes]
        offsets = np.array([np.cumsum([0, *group[:-1]]) for group in prime_groups])
        self.register_buffer("offsets", torch.from_numpy(offsets), persistent=False)
        multipliers = compute_hash_multipliers(layout.layer_ids, self.depth, compressed_vocab)
        self.register_buffer("multipliers", multipliers, persistent=False)

    @torch.no_grad()
    def forward(self, token_ids, valid, start, length):
        compressed = self.token_map[token_ids].masked_fill(~valid, -1)
        positions = torch.arange(start, start + length, device=token_ids.device).expand_as(token_ids[:, :length])
        blocks = torch.zeros_like(positions, dtype=torch.bool)
        history = []
        for offset in range(self.depth):
            values = compressed.gather(1, (positions - offset).clamp_min(0))
            blocks = blocks | (positions < offset) | (values < 0)
            history.append(torch.where(blocks, self.pad, values))
        products = torch.stack(history, dim=-1).unsqueeze(2) * self.multipliers
        rolling = products[..., 0]
        hashes = []
        for offset in range(1, self.depth):
            rolling = torch.bitwise_xor(rolling, products[..., offset])
            hashes.append(rolling.unsqueeze(-1) % self.primes[:, offset - 1])
        return torch.cat(hashes, dim=-1) + self.offsets


class EngramMemory(nn.Module):
    def __init__(self, config, layer):
        super().__init__()
        self.layer = layer
        rows = config.engram_num_embeddings[config.engram_layer_ids.index(layer)]
        self.frozen_banks = None
        self.embed = nn.Embedding(rows, config.engram_head_dim, dtype=config.dtype)
        self.width = config.hidden_size
        self.streams = config.hc_mult
        self.eps = config.rms_norm_eps
        channels = (config.engram_max_ngram_size - 1) * config.engram_n_heads * config.engram_head_dim
        self.wkv = nn.Linear(channels, self.width * (self.streams + 1), bias=False, dtype=config.dtype)
        self.q_weight = nn.Parameter(torch.ones(self.streams, self.width, dtype=config.dtype))
        self.k_weight = nn.Parameter(torch.ones(self.streams, self.width, dtype=config.dtype))

    def forward(self, streams, hash_ids, valid):
        if self.frozen_banks is None:
            entries = self.embed(hash_ids)
        else:
            entries = self.frozen_banks.embedding(self.layer, hash_ids, streams)
        entries = entries.flatten(-2)
        key, value = self.wkv(quantize_linear_input(entries)).split((self.streams * self.width, self.width), dim=-1)
        key = key.float().unflatten(-1, (self.streams, self.width))
        streams_fp32 = streams.float()
        weights = self.q_weight.float() * self.k_weight.float()
        rms = torch.rsqrt(streams_fp32.square().mean(-1) + self.eps)
        rms = rms * torch.rsqrt(key.square().mean(-1) + self.eps)
        dot = (streams_fp32 * weights * key).sum(-1) * rms * self.width**-0.5
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
        gate = gate.masked_fill(~valid.unsqueeze(-1), 0)
        return (streams_fp32 + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(streams.dtype)
