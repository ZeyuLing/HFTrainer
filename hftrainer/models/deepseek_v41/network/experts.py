"""Trainable dequantized experts with modality-aware native routing."""
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .quantization import quantize_linear_input


def swiglu(gate, value, limit):
    gate, value = gate.float(), value.float()
    if limit > 0:
        gate, value = gate.clamp_max(limit), value.clamp(-limit, limit)
    return F.silu(gate) * value


class ExpertGate(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(config.n_routed_experts, config.hidden_size, dtype=torch.float32))
        nn.init.normal_(self.weight, std=config.initializer_range)
        self.register_buffer("bias", torch.zeros(config.n_routed_experts, dtype=torch.float32))
        self.register_buffer("bias_vl", torch.zeros(config.n_routed_experts, dtype=torch.float32))
        self.fanout = config.num_experts_per_tok
        self.scale = config.routed_scaling_factor

    def forward(self, states, is_image):
        scores = F.softplus(F.linear(states.float(), self.weight.float())).sqrt()
        bias = torch.where(is_image[:, None], self.bias_vl, self.bias)
        selection = (scores + bias).topk(self.fanout).indices
        weights = scores.gather(-1, selection)
        if self.fanout > 1:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        return selection, weights * self.scale


class SharedExpert(nn.Module):
    def __init__(self, config):
        super().__init__()
        dim, inner = config.hidden_size, config.moe_intermediate_size
        self.w1 = nn.Linear(dim, inner, bias=False, dtype=config.dtype)
        self.w3 = nn.Linear(dim, inner, bias=False, dtype=config.dtype)
        self.w2 = nn.Linear(inner, dim, bias=False, dtype=config.dtype)
        self.limit = config.swiglu_limit

    def forward(self, states):
        inner = swiglu(self.w1(states), self.w3(states), self.limit).to(states.dtype)
        return self.w2(quantize_linear_input(inner))


class MixtureOfExperts(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate = ExpertGate(config)
        self.frozen_banks = None
        self.shared_experts = SharedExpert(config)
        self.experts = nn.ModuleList(SharedExpert(config) for _ in range(config.n_routed_experts))
        self.limit = config.swiglu_limit

    def _run_expert(self, states, mixing, *, index):
        if self.frozen_banks is not None:
            def project(values, name):
                weight = self.frozen_banks.expert(self.layer_id, index, name, states)
                return F.linear(values, weight)
            inner = swiglu(project(states, "w1"), project(states, "w3"), self.limit)
            return project(quantize_linear_input((inner * mixing.float()).to(states.dtype)), "w2")
        expert = self.experts[index]
        inner = swiglu(expert.w1(states), expert.w3(states), self.limit)
        return expert.w2(quantize_linear_input((inner * mixing.float()).to(states.dtype)))

    def forward(self, states, image_mask):
        flat = states.flatten(0, 1)
        indices, weights = self.gate(flat, image_mask.flatten())
        # The router uses the original FP32-promoted hidden state. All expert
        # up projections consume the same FP8-quantized activation.
        flat = quantize_linear_input(flat)
        sorted_experts, assignment = indices.flatten().sort(stable=True)
        experts, counts = sorted_experts.unique_consecutive(return_counts=True)
        offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        result = torch.zeros_like(flat, dtype=torch.float32)
        for expert, start, end in zip(experts.tolist(), offsets[:-1].tolist(), offsets[1:].tolist(), strict=True):
            selected = assignment[start:end]
            rows = selected // indices.shape[-1]
            expert_input = flat.index_select(0, rows)
            mixing = weights.flatten()[selected, None]
            run = partial(self._run_expert, index=expert)
            if torch.is_grad_enabled() and (expert_input.requires_grad or mixing.requires_grad):
                expert_output = checkpoint(run, expert_input, mixing, use_reentrant=False)
            else:
                expert_output = run(expert_input, mixing)
            result.index_add_(0, rows, expert_output.float())
        result = result + self.shared_experts(flat).float()
        return result.to(states.dtype).view_as(states)
