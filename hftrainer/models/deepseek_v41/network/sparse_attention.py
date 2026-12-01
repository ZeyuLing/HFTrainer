"""Indexed MLA attention with bounded forward and backward workspace."""

import torch
from torch.utils.checkpoint import checkpoint


def _attention_tile(query, kv, sinks, indices, scale):
    batch_index = torch.arange(query.shape[0], device=query.device)[:, None, None]
    # Match the released online-softmax kernel. Its BF16 cast applies to the
    # *unnormalized* exponentials in blocks of 64 sparse slots. The sink only
    # enters the final FP32 denominator.
    maximum = torch.full(query.shape[:-1], -1e30, device=query.device, dtype=torch.float32)
    denominator = torch.zeros_like(maximum)
    numerator = torch.zeros_like(query, dtype=torch.float32)
    query_fp32 = query.float()
    for block in indices.split(64, dim=-1):
        selected = kv[batch_index, block.clamp_min(0)].float()
        score = torch.einsum("bqhd,bqkd->bqhk", query_fp32, selected) * scale
        score = score.masked_fill(block[:, :, None, :] < 0, -torch.inf)
        next_maximum = torch.maximum(maximum, score.amax(dim=-1))
        rescale = (maximum - next_maximum).exp()
        exponentials = (score - next_maximum.unsqueeze(-1)).exp()
        denominator = denominator * rescale + exponentials.sum(dim=-1)
        weighted_values = torch.einsum("bqhk,bqkd->bqhd", exponentials.to(query.dtype).float(), selected)
        numerator = numerator * rescale.unsqueeze(-1) + weighted_values
        maximum = next_maximum
    # No keys are visible for padded queries. Give these rows a finite sink
    # normalization so both their outputs and their gradients are zero.
    maximum = torch.where(denominator > 0, maximum, sinks.float())
    denominator = denominator + (sinks.float() - maximum).exp()
    return (numerator / denominator.unsqueeze(-1)).to(query.dtype)


def indexed_sparse_attention(query, kv, sinks, indices, *, scale, tile_size=128):
    """Compute attention over causal indices prepared by the CSA2 router.

    Query is [batch, tokens, heads, dim]. Shared key/values are [batch, keys,
    dim]. Each index row lists visible key positions, padded with -1. Sinks
    add probability mass with zero value. Recompute tiles on backward so
    gathered key/values do not accumulate across a full trajectory.
    """
    if query.ndim != 4 or kv.ndim != 3 or indices.ndim != 3:
        raise ValueError("Unexpected query, key/value or index rank")
    if query.shape[:2] != indices.shape[:2] or query.shape[0] != kv.shape[0]:
        raise ValueError("Attention batch or token shape mismatch")
    if query.shape[-1] != kv.shape[-1] or sinks.shape != (query.shape[2],):
        raise ValueError("Attention head dimensions do not agree")
    if indices.dtype not in (torch.int32, torch.int64) or tile_size <= 0 or not kv.shape[1]:
        raise ValueError("Expected indexed attention with valid keys and a positive tile size")
    if torch.any((indices < -1) | (indices >= kv.shape[1])):
        raise ValueError("Sparse attention index lies outside the key/value sequence")
    if query.shape[1] == 0:
        return query
    use_recompute = torch.is_grad_enabled() and any(t.requires_grad for t in (query, kv, sinks))
    tiles = []
    for start in range(0, query.shape[1], tile_size):
        stop = start + tile_size
        args = (query[:, start:stop], kv, sinks, indices[:, start:stop], scale)
        if use_recompute:
            tiles.append(checkpoint(_attention_tile, *args, use_reentrant=False))
        else:
            tiles.append(_attention_tile(*args))
    return torch.cat(tiles, dim=1)
