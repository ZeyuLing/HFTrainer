from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Magi2PreviewConfig:
    num_layers: int = 40
    hidden_size: int = 3072
    head_dim: int = 128
    num_query_groups: int = 24
    video_in_channels: int = 48
    audio_in_channels: int = 64
    text_in_channels: int = 5120
    params_dtype: str = "bfloat16"
    intermediate_factor: int = 4
    mm_layers: tuple[int, ...] = (0, 1, 38, 39)
    moe_layers: tuple[int, ...] = tuple(range(2, 38))
    moe_heads: int = 12
    num_experts: int = 256
    top_k: int = 6
    route_scale: float = 4.9
    expert_intermediate_size: int = 1280
    shared_expert_intermediate_size: int = 1280
    modality_specific_expert_intermediate_size: int = 1280
    num_streams: int = 4
    alpha_init: float = 0.01
    sink_token_num: int = 1
    time_channels: int = 64

    def __post_init__(self):
        if self.params_dtype not in {"float32", "bfloat16"}:
            raise ValueError("MAGI-2 Preview supports float32 and bfloat16")
        if self.head_dim < 8 or self.hidden_size % self.head_dim:
            raise ValueError("hidden_size must be divisible by head_dim, which must be at least 8")
        if self.num_query_groups <= 0 or self.query_heads % self.num_query_groups:
            raise ValueError("query heads must be divisible by num_query_groups")
        if self.moe_heads <= 0 or self.hidden_size % self.moe_heads:
            raise ValueError("hidden_size must be divisible by moe_heads")
        if not 0 < self.top_k <= self.num_experts:
            raise ValueError("top_k must be between 1 and num_experts")
        if self.num_layers < 1 or any(
            not 0 <= layer < self.num_layers for layer in (*self.mm_layers, *self.moe_layers)
        ):
            raise ValueError("layer indices must refer to configured transformer layers")
        if self.num_streams < 1 or self.sink_token_num < 1:
            raise ValueError("MAGI-2 Preview requires residual streams and attention sinks")
        if not 0 <= self.time_channels <= self.hidden_size * self.num_streams:
            raise ValueError("time_channels must fit the residual stream width")
        if self.dense_intermediate_size < 1:
            raise ValueError("dense intermediate width must be positive")

    @property
    def query_heads(self) -> int:
        return self.hidden_size // self.head_dim

    @property
    def dense_intermediate_size(self) -> int:
        return (self.hidden_size * self.intermediate_factor * 2 // 3) // 128 * 128

    @property
    def dtype(self) -> torch.dtype:
        return getattr(torch, self.params_dtype)
