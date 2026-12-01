"""Qwen3.5 text-only conditioner for the published Preview checkpoint."""
# Adapted from the Apache-2.0 Hugging Face Qwen3.5 reference at v5.5.0.
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

from hftrainer.registry import MODEL_COMPONENTS


class QwenOffsetNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width))
        self.eps = eps

    def forward(self, x):
        value = x.float()
        value = value * (value.square().mean(dim=-1, keepdim=True) + self.eps).rsqrt()
        return (value * (1 + self.weight.float())).to(x.dtype)


def _rotate(x, sin, cos):
    width = cos.shape[-1]
    left, right = x[..., :width].chunk(2, dim=-1)
    rotated = torch.cat((-right, left), dim=-1)
    return torch.cat(((x[..., :width] * cos + rotated * sin).to(x.dtype), x[..., width:]), dim=-1)


class QwenCausalAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.dim = cfg.head_dim
        self.heads = cfg.num_attention_heads
        self.kv_heads = cfg.num_key_value_heads
        self.q_proj = nn.Linear(cfg.hidden_size, self.heads * self.dim * 2, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.kv_heads * self.dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.kv_heads * self.dim, bias=False)
        self.o_proj = nn.Linear(self.heads * self.dim, cfg.hidden_size, bias=False)
        self.q_norm = QwenOffsetNorm(self.dim, cfg.rms_norm_eps)
        self.k_norm = QwenOffsetNorm(self.dim, cfg.rms_norm_eps)

    def forward(self, x, sin, cos):
        batch, length, _ = x.shape
        q, gate = self.q_proj(x).reshape(batch, length, self.heads, 2 * self.dim).chunk(2, dim=-1)
        k = self.k_proj(x).reshape(batch, length, self.kv_heads, self.dim)
        v = self.v_proj(x).reshape(batch, length, self.kv_heads, self.dim)
        q = _rotate(self.q_norm(q), sin, cos).transpose(1, 2)
        k = _rotate(self.k_norm(k), sin, cos).transpose(1, 2)
        groups = self.heads // self.kv_heads
        out = F.scaled_dot_product_attention(
            q, k.repeat_interleave(groups, dim=1), v.transpose(1, 2).repeat_interleave(groups, dim=1),
            is_causal=True,
        ).transpose(1, 2)
        return self.o_proj((out * gate.sigmoid()).flatten(2))


class QwenGatedNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x, gate):
        value = x.float()
        value = value * (value.square().mean(dim=-1, keepdim=True) + self.eps).rsqrt()
        return (self.weight * value.to(x.dtype) * F.silu(gate.float())).to(x.dtype)


class QwenGatedDelta(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.key_heads = cfg.linear_num_key_heads
        self.value_heads = cfg.linear_num_value_heads
        self.key_dim = cfg.linear_key_head_dim
        self.value_dim = cfg.linear_value_head_dim
        self.key_width = self.key_heads * self.key_dim
        self.value_width = self.value_heads * self.value_dim
        total = self.key_width * 2 + self.value_width
        kernel = cfg.linear_conv_kernel_dim
        self.conv1d = nn.Conv1d(total, total, kernel, groups=total, padding=kernel - 1, bias=False)
        self.in_proj_qkv = nn.Linear(cfg.hidden_size, total, bias=False)
        self.in_proj_z = nn.Linear(cfg.hidden_size, self.value_width, bias=False)
        self.in_proj_b = nn.Linear(cfg.hidden_size, self.value_heads, bias=False)
        self.in_proj_a = nn.Linear(cfg.hidden_size, self.value_heads, bias=False)
        self.dt_bias = nn.Parameter(torch.ones(self.value_heads))
        self.A_log = nn.Parameter(torch.zeros(self.value_heads))
        self.norm = QwenGatedNorm(self.value_dim, cfg.rms_norm_eps)
        self.out_proj = nn.Linear(self.value_width, cfg.hidden_size, bias=False)

    def forward(self, x):
        batch, length, _ = x.shape
        qkv = F.silu(self.conv1d(self.in_proj_qkv(x).transpose(1, 2))[..., :length]).transpose(1, 2)
        q, k, v = qkv.split((self.key_width, self.key_width, self.value_width), dim=-1)
        groups = self.value_heads // self.key_heads
        q, k = [
            value.reshape(batch, length, self.key_heads, self.key_dim).repeat_interleave(groups, dim=2)
            for value in (q, k)
        ]
        v = v.reshape(batch, length, self.value_heads, self.value_dim)
        gate = self.in_proj_z(x).reshape_as(v)
        beta = self.in_proj_b(x).sigmoid()
        decay = -self.A_log.float().exp() * F.softplus(self.in_proj_a(x).float() + self.dt_bias)
        attended = _delta_rule(q, k, v, decay, beta)
        return self.out_proj(self.norm(attended, gate).flatten(2))


class QwenMLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class QwenLayer(nn.Module):
    def __init__(self, cfg, kind):
        super().__init__()
        self.kind = kind
        if kind == "linear_attention":
            self.linear_attn = QwenGatedDelta(cfg)
        elif kind == "full_attention":
            self.self_attn = QwenCausalAttention(cfg)
        else:
            raise ValueError(f"Unsupported Qwen3.5 layer type {kind!r}")
        self.mlp = QwenMLP(cfg)
        self.input_layernorm = QwenOffsetNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = QwenOffsetNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(self, x, sin, cos):
        normalized = self.input_layernorm(x)
        if self.kind == "linear_attention":
            x = x + self.linear_attn(normalized)
        else:
            x = x + self.self_attn(normalized, sin, cos)
        return x + self.mlp(self.post_attention_layernorm(x))


@MODEL_COMPONENTS.register_module()
class Magi2PreviewTextEncoder(nn.Module):
    """Unpadded causal prompt encoding, with a shared position on all RoPE axes."""

    def __init__(self, config):
        super().__init__()
        self.config = dict(config)
        cfg = SimpleNamespace(**config)
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(QwenLayer(cfg, kind) for kind in cfg.layer_types)
        self.norm = QwenOffsetNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(self, input_ids):
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("Qwen3.5 requires nonempty unpadded BLC token sequences")
        cfg = self.config
        params = cfg["rope_parameters"]
        dim = int(cfg["head_dim"] * params["partial_rotary_factor"])
        frequencies = 1 / (params["rope_theta"] ** (
            torch.arange(0, dim, 2, device=input_ids.device, dtype=torch.float32) / dim
        ))
        angle = torch.outer(torch.arange(input_ids.shape[1], device=input_ids.device).float(), frequencies)
        x = self.embed_tokens(input_ids)
        sin = torch.cat((angle.sin(), angle.sin()), dim=-1)[None, :, None, :].to(x.dtype)
        cos = torch.cat((angle.cos(), angle.cos()), dim=-1)[None, :, None, :].to(x.dtype)
        # Preview uses Qwen hidden_states[-3], before the last two blocks
        # and before the final RMSNorm. Keep the full checkpoint layout.
        for layer in self.layers[:-2]:
            x = layer(x, sin, cos)
        return x

    @classmethod
    def from_pretrained(cls, directory):
        root = Path(directory)
        config = json.loads((root / "config.json").read_text())
        config = config.get("text_config", config)
        index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        with torch.device("meta"):
            model = cls(config)
        expected = model.state_dict()
        shard_map = defaultdict(dict)
        for file_key, shard in index.items():
            key = file_key.removeprefix("model.language_model.")
            if key in expected:
                if Path(shard).name != shard or not shard.endswith(".safetensors"):
                    raise ValueError(f"Invalid Qwen3.5 shard {shard!r}")
                if any(key in keys for keys in shard_map.values()):
                    raise ValueError(f"Duplicate Qwen3.5 tensor {key!r}")
                shard_map[shard][key] = file_key
        weights = {}
        for name, keys in shard_map.items():
            with safe_open(str(root / name), framework="pt", device="cpu") as shard:
                for key, file_key in keys.items():
                    tensor = shard.get_tensor(file_key)
                    if tensor.shape != expected[key].shape or not tensor.is_floating_point():
                        raise ValueError(f"Invalid Qwen3.5 tensor {key!r}")
                    weights[key] = tensor
        model.load_state_dict(weights, strict=True, assign=True)
        return model.eval().requires_grad_(False)


def l2norm(x: torch.FloatTensor, dim: int = -1, eps: float = 1e-6):
    """This function is intended to align with the l2norm implementation in the FLA library."""
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def _chunk_gated_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
):
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    # reshape to chunks
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)

    # chunk decay
    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim).to(value)
        if initial_state is None
        else initial_state.to(value)
    )
    core_attn_out = torch.zeros_like(value)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1)

    # for each chunk
    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = (q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]).masked_fill_(mask, 0)
        v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn @ v_new
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1])
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def _delta_rule(query, key, value, decay, beta):
    out, _ = _chunk_gated_delta_rule(
        query, key, value, decay, beta, use_qk_l2norm_in_kernel=True
    )
    return out
