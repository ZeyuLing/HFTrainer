# Copyright (c) 2026 SandAI. All Rights Reserved.
# Adapted from SandAI MAGI-2-preview (Apache-2.0). See ../UPSTREAM.md.
from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .configuration import Magi2PreviewConfig


def swiglu7(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    gate = gate.float().clamp(max=7)
    return gate * torch.sigmoid(1.702 * gate) * (up.float().clamp(-7, 7) + 1)


class ModalityLinear(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, groups: int, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(groups * output_dim, input_dim, dtype=dtype))
        self.groups = groups
        nn.init.normal_(self.weight, std=input_dim ** -0.5)

    def forward(self, x: torch.Tensor, sizes: Sequence[int]) -> torch.Tensor:
        if self.groups == 1:
            return F.linear(x, self.weight)
        return torch.cat([
            F.linear(part, weight)
            for part, weight in zip(x.split(tuple(sizes)), self.weight.chunk(self.groups))
        ])


class OffsetRMSNorm(nn.Module):
    def __init__(self, width: int, groups: int = 1):
        super().__init__()
        self.groups = groups
        self.weight = nn.Parameter(torch.zeros(groups * width, dtype=torch.float32))

    def forward(self, x: torch.Tensor, sizes: Sequence[int] = (), *, fp32: bool = False):
        norm = x.float()
        norm = norm * (norm.square().mean(dim=-1, keepdim=True) + 1e-6).rsqrt()
        if self.groups == 1:
            norm = norm * (1 + self.weight)
        else:
            norm = torch.cat([
                part * (1 + weight)
                for part, weight in zip(norm.split(tuple(sizes)), self.weight.chunk(self.groups))
            ])
        return norm if fp32 else norm.to(x.dtype)


class FourierCoordinates(nn.Module):
    def __init__(self, head_dim: int):
        super().__init__()
        count = head_dim // 8
        self.register_buffer("bands", 1 / (10000 ** (torch.arange(count, dtype=torch.float32) / count)))

    def forward(self, coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        position, size, reference = coords.split(3, dim=-1)
        singleton = (size == 1) & (reference == 1)
        scale = torch.where(singleton, 1, (reference - 1) / (size - 1))
        center = F.pad((size[:, 1:] - 1) / 2, (1, 0))
        angle = ((position - center) * scale).unsqueeze(-1) * self.bands
        return angle.sin().flatten(1), angle.cos().flatten(1)


def apply_rotary(x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
    width = 2 * sin.shape[-1]
    first, second = x[..., :width].chunk(2, dim=-1)
    sin, cos = sin[:, None], cos[:, None]
    return torch.cat((first * cos - second * sin, second * cos + first * sin, x[..., width:]), dim=-1)


def attention_with_sinks(q, k, v, sinks, lengths):
    """Packed attention with extra softmax logits whose value vectors are zero."""
    groups = q.shape[1] // k.shape[1]
    outputs = []
    for query, key, value in zip(q.split(lengths), k.split(lengths), v.split(lengths)):
        if q.is_cuda and q.dtype == torch.bfloat16 and torch.cuda.get_device_capability(q.device)[0] >= 8 and not torch.is_grad_enabled():
            query = query.transpose(0, 1).unsqueeze(0)
            key = key.transpose(0, 1).repeat_interleave(groups, dim=0).unsqueeze(0)
            value = value.transpose(0, 1).repeat_interleave(groups, dim=0).unsqueeze(0)
            out, log_sum, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
                query, key, value, dropout_p=0.0, is_causal=False,
            )
            probability = (log_sum[..., :out.shape[-2]].float() - sinks.float().logsumexp(dim=0)[None, :, None]).sigmoid()
            outputs.append((out.float() * probability[..., None]).to(q.dtype)[0].transpose(0, 1))
            continue
        query = query.transpose(0, 1)
        key = key.transpose(0, 1).repeat_interleave(groups, dim=0).float()
        value = value.transpose(0, 1).repeat_interleave(groups, dim=0).float()
        # Bound the memory of the eager reference path for long clips.
        chunk_size = max(1, min(256, 2**22 // (query.shape[0] * key.shape[1])))
        heads = []
        for chunk in query.split(chunk_size, dim=1):
            logits = (chunk.float() @ key.transpose(1, 2)) * (q.shape[-1] ** -0.5)
            sink_logits = sinks.T[:, None, :].expand(-1, chunk.shape[1], -1)
            weights = torch.cat((logits, sink_logits), dim=-1).softmax(dim=-1)
            heads.append((weights[..., :key.shape[1]] @ value).to(q.dtype))
        outputs.append(torch.cat(heads, dim=1).transpose(0, 1))
    return torch.cat(outputs, dim=0)


class Attention(nn.Module):
    def __init__(self, config: Magi2PreviewConfig, groups: int):
        super().__init__()
        width, dim = config.hidden_size, config.head_dim
        self.query_heads = config.query_heads
        self.kv_heads = config.num_query_groups
        self.head_dim = dim
        self.pre_norm = OffsetRMSNorm(width, groups)
        self.q_norm = OffsetRMSNorm(dim, groups)
        self.k_norm = OffsetRMSNorm(dim, groups)
        self.linear_g = ModalityLinear(width, self.query_heads, groups, config.dtype)
        self.linear_qkv = ModalityLinear(width, width + 2 * dim * self.kv_heads, groups, config.dtype)
        self.linear_proj = ModalityLinear(width, width, groups, config.dtype)
        self.sinks = nn.Parameter(torch.zeros(config.sink_token_num, self.query_heads, dtype=torch.float32))

    def forward(self, x, sizes, order, inverse, rope, lengths):
        x = self.pre_norm(x, sizes)
        gate = self.linear_g(x, sizes).unsqueeze(-1)
        kv_width = self.kv_heads * self.head_dim
        q, k, v = self.linear_qkv(x, sizes).split((x.shape[-1], kv_width, kv_width), dim=-1)
        q = self.q_norm(q.reshape(-1, self.query_heads, self.head_dim), sizes, fp32=True)
        k = self.k_norm(k.reshape(-1, self.kv_heads, self.head_dim), sizes, fp32=True)
        q = apply_rotary(q[inverse], *rope).to(x.dtype)
        k = apply_rotary(k[inverse], *rope).to(x.dtype)
        v = v.reshape(-1, self.kv_heads, self.head_dim)[inverse]
        out = attention_with_sinks(q, k, v, self.sinks, lengths)
        return self.linear_proj((out[order] * gate.sigmoid()).flatten(1), sizes)


class DenseMLP(nn.Module):
    def __init__(self, config: Magi2PreviewConfig, groups: int):
        super().__init__()
        width, inner = config.hidden_size, config.dense_intermediate_size
        self.pre_norm = OffsetRMSNorm(width, groups)
        self.up_gate_proj = ModalityLinear(width, 2 * inner, groups, config.dtype)
        self.down_proj = ModalityLinear(inner, width, groups, config.dtype)

    def forward(self, x, sizes):
        up = self.up_gate_proj(self.pre_norm(x, sizes), sizes)
        return self.down_proj(swiglu7(up[..., ::2], up[..., 1::2]).to(x.dtype), sizes)


class RouterBias(nn.Module):
    def __init__(self, size: int):
        super().__init__()
        self.register_buffer("expert_bias", torch.zeros(size, dtype=torch.float32))
        self.register_buffer("expert_bias_ema", torch.zeros(size, dtype=torch.float32))


class HeadMoE(nn.Module):
    def __init__(self, config: Magi2PreviewConfig):
        super().__init__()
        count = config.moe_heads * config.num_experts
        width = config.hidden_size // config.moe_heads
        inner = config.expert_intermediate_size
        self.config = config
        self.gate = nn.Parameter(torch.empty(count, width, dtype=torch.float32))
        self.W_gate = nn.Parameter(torch.empty(count, width, inner, dtype=config.dtype))
        self.W_up = nn.Parameter(torch.empty_like(self.W_gate))
        self.W_down = nn.Parameter(torch.empty(count, inner, width, dtype=config.dtype))
        self.router = RouterBias(count)
        nn.init.normal_(self.gate, std=width ** -0.5)
        nn.init.normal_(self.W_gate, std=width ** -0.5)
        nn.init.normal_(self.W_up, std=width ** -0.5)
        nn.init.normal_(self.W_down, std=inner ** -0.5)

    def route(self, heads: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        num_heads, num_experts = self.config.moe_heads, self.config.num_experts
        gate = self.gate.reshape(num_heads, num_experts, -1)
        scores = torch.einsum("thd,hed->hte", heads.float(), gate).sigmoid()
        bias = self.router.expert_bias.reshape(num_heads, 1, num_experts)
        selected = (scores + bias).topk(self.config.top_k, dim=-1).indices
        weights = F.normalize(scores.gather(-1, selected), p=1, dim=-1, eps=1e-12)
        return selected, weights * self.config.route_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        config = self.config
        heads = x.reshape(x.shape[0], config.moe_heads, -1)
        selected, weights = self.route(heads)
        offsets = torch.arange(config.moe_heads, device=x.device)[:, None, None] * config.num_experts
        expert_ids = (selected + offsets).flatten()
        sorted_ids, order = expert_ids.sort(stable=True)
        token_ids = order // config.top_k % x.shape[0]
        counts = torch.bincount(sorted_ids, minlength=self.gate.shape[0])
        if (
            x.is_cuda and x.dtype == torch.bfloat16 and not torch.is_grad_enabled()
            and torch.cuda.get_device_capability(x.device)[0] >= 9
            and heads.shape[-1] % 64 == 0 and self.W_down.shape[1] % 32 == 0
        ):
            from .moe_kernel import mh_moe_fwd_func

            offsets = F.pad(counts.cumsum(0), (1, 0))
            with torch.cuda.device(x.device):
                output = mh_moe_fwd_func(
                    heads, token_ids.to(torch.int32), weights.flatten()[order].float(), offsets,
                    self.W_gate, self.W_up, self.W_down, deterministic=True,
                )
            return output.reshape_as(x)
        head_ids = sorted_ids // config.num_experts
        sizes = counts.tolist()
        positions = token_ids * config.moe_heads + head_ids
        routed = heads[token_ids, head_ids]
        result = []
        for index, (inputs, probs) in enumerate(zip(routed.split(sizes), weights.flatten()[order].split(sizes))):
            if inputs.shape[0]:
                inputs = inputs.float()
                hidden = swiglu7(
                    inputs @ self.W_gate[index].float(), inputs @ self.W_up[index].float()
                ).to(x.dtype)
                expert_out = hidden.float() @ self.W_down[index].float()
                result.append((expert_out * probs[:, None]).to(x.dtype))
        return x.new_zeros((x.shape[0] * config.moe_heads, heads.shape[-1])).index_add(
            0, positions, torch.cat(result)
        ).reshape_as(x)


class SparseMLP(nn.Module):
    def __init__(self, config: Magi2PreviewConfig):
        super().__init__()
        width, dtype = config.hidden_size, config.dtype
        shared = config.shared_expert_intermediate_size
        specific = config.modality_specific_expert_intermediate_size
        self.pre_norm = OffsetRMSNorm(width, 3)
        self.split_linear = ModalityLinear(width, width, 1, dtype)
        self.merge_linear = ModalityLinear(width, width, 1, dtype)
        self.moe_mlp = HeadMoE(config)
        self.shared_expert_fc1 = ModalityLinear(width, 2 * shared, 1, dtype)
        self.shared_expert_fc2 = ModalityLinear(shared, width, 1, dtype)
        self.modality_specific_shared_expert_fc1 = ModalityLinear(width, 2 * specific, 3, dtype)
        self.modality_specific_shared_expert_fc2 = ModalityLinear(specific, width, 3, dtype)

    def forward(self, x, sizes):
        x = self.pre_norm(x, sizes)
        routed = self.merge_linear(self.moe_mlp(self.split_linear(x, sizes)), sizes)
        shared = self.shared_expert_fc1(x, sizes)
        specific = self.modality_specific_shared_expert_fc1(x, sizes)
        shared = self.shared_expert_fc2(swiglu7(shared[..., ::2], shared[..., 1::2]).to(x.dtype), sizes)
        specific = self.modality_specific_shared_expert_fc2(
            swiglu7(specific[..., ::2], specific[..., 1::2]).to(x.dtype), sizes
        )
        return routed + (shared + specific)
