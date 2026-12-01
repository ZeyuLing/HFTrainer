"""Language configuration for the released DeepSeek V4.1 Flash checkpoint."""
from dataclasses import dataclass, fields, field

import torch


@dataclass(frozen=True)
class DecoderConfig:
    vocab_size: int
    hidden_size: int
    moe_intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    head_dim: int
    qk_rope_head_dim: int
    q_lora_rank: int
    o_lora_rank: int
    o_groups: int
    swiglu_limit: float
    rms_norm_eps: float
    attention_dropout: float
    initializer_range: float
    max_position_embeddings: int
    rope_theta: float
    rope_scaling: dict
    n_routed_experts: int
    n_shared_experts: int
    num_experts_per_tok: int
    routed_scaling_factor: float
    sliding_window: int
    compress_ratios: list[int]
    compress_rope_theta: float
    kv_source_layer_ids: list[int]
    index_source_layer_ids: list[int]
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    candidate_source_layer_id: int
    candidate_topk_blocks: int
    candidate_block_size: int
    hc_mult: int
    hc_sinkhorn_iters: int
    hc_eps: float
    engram_layer_ids: list[int]
    engram_num_embeddings: list[int]
    engram_max_ngram_size: int
    engram_vocab_size: int
    engram_n_heads: int
    engram_head_dim: int
    engram_pad_token_id: int
    engram_compressed_vocab_size: int
    dtype: torch.dtype = field(default=torch.bfloat16, init=False)

    @classmethod
    def from_checkpoint(cls, config):
        text = config["text_config"]
        expected = {"model_type": "deepseek_v41_text", "scoring_func": "sqrtsoftplus",
                    "topk_method": "noaux_tc", "norm_topk_prob": True, "hidden_act": "silu",
                    "num_key_value_heads": 1, "tie_word_embeddings": False, "attention_bias": False}
        for name, value in expected.items():
            if text.get(name) != value:
                raise ValueError(f"Unsupported DeepSeek V4.1 text option {name}={text.get(name)!r}")
        args = cls(**{item.name: text[item.name] for item in fields(cls) if item.init})
        if len(args.compress_ratios) < args.num_hidden_layers or args.n_shared_experts != 1:
            raise ValueError("Unsupported DeepSeek V4.1 layer/compression layout")
        return args
