"""PyTorch attention and activation checkpointing used by the native Wan graphs."""

from functools import lru_cache

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@lru_cache(maxsize=1)
def _compiled_flex():
    from torch.nn.attention.flex_attention import flex_attention

    return torch.compile(flex_attention, dynamic=False)


def attention_forward(q, k, v, *, use_flex=False, attn_mask=None, score_mod=None, **layout):
    # All callers use [batch, sequence, heads, channels].
    q, k, v = (x.transpose(1, 2) for x in (q, k, v))
    if use_flex:
        from torch.nn.attention.flex_attention import flex_attention

        kernel = _compiled_flex() if q.is_cuda else flex_attention
        out = kernel(q, k, v, block_mask=attn_mask, score_mod=score_mod)
    else:
        out = F.scaled_dot_product_attention(q, k, v)
    return out.transpose(1, 2)


def gradient_checkpoint_forward(model, use_checkpoint, offload, *args, **kwargs):
    if offload:
        with torch.autograd.graph.save_on_cpu():
            return checkpoint(model, *args, use_reentrant=False, **kwargs)
    if use_checkpoint:
        return checkpoint(model, *args, use_reentrant=False, **kwargs)
    return model(*args, **kwargs)
