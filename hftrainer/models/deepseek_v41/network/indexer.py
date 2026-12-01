"""CSA2 candidate selection without a whole-trajectory score matrix."""

import torch
import torch.nn.functional as F


@torch.no_grad()
def select_csa2_indices(
    queries, keys, weights, visible_counts, *, top_k, tile_size=32,
    candidate_block_size=None, candidate_top_k=None, candidate_blocks=None,
):
    """Return top key IDs and, for the candidate producer, block IDs.

    All retained IDs are relative to the shared compressed key sequence.
    A value of -1 is padding. Candidate producers retain the newest visible
    block, matching the released two-stage indexer. Consumers accept exactly
    those block IDs. Only one query tile holds logits over the whole key axis.
    """
    if queries.ndim != 4 or keys.ndim != 3:
        raise ValueError("Expected queries [B,S,H,D] and compressed keys [B,K,D]")
    batch_size, sequence, heads, dim = queries.shape
    if keys.shape[0] != batch_size or keys.shape[2] != dim:
        raise ValueError("Indexer batch or key dimensions do not agree")
    if weights.shape != (batch_size, sequence, heads) or visible_counts.shape != (batch_size, sequence):
        raise ValueError("Indexer weights and causal counts must match query tokens")
    if top_k <= 0 or tile_size <= 0 or (candidate_top_k is not None and candidate_top_k <= 0):
        raise ValueError("Top-k and tile sizes must be positive")
    if candidate_top_k is not None and candidate_blocks is not None:
        raise ValueError("The same indexer cannot produce and consume candidate blocks")
    if candidate_top_k is not None or candidate_blocks is not None:
        if candidate_block_size is None or candidate_block_size <= 0:
            raise ValueError("A positive block size is required for two-stage selection")
    width = keys.shape[1]
    if torch.any((visible_counts < 0) | (visible_counts > width)):
        raise ValueError("Causal visibility exceeds the compressed key sequence")
    if candidate_blocks is not None and candidate_blocks.shape[:2] != (batch_size, sequence):
        raise ValueError("Candidate blocks must be aligned to query tokens")
    if width == 0 or sequence == 0:
        empty = visible_counts.new_empty((batch_size, sequence, 0))
        return empty, empty if candidate_top_k is not None else None

    key_ids = torch.arange(width, device=keys.device)
    candidate_mode = candidate_top_k is not None or candidate_blocks is not None
    if candidate_mode:
        block_count = (width + candidate_block_size - 1) // candidate_block_size
        block_ids = key_ids // candidate_block_size
        if candidate_blocks is not None and torch.any((candidate_blocks < -1) | (candidate_blocks >= block_count)):
            raise ValueError("Candidate block ID is outside the compressed sequence")
    out_indices, out_blocks = [], []
    for begin in range(0, sequence, tile_size):
        end = min(begin + tile_size, sequence)
        query_tile = queries[:, begin:end].float()
        logits = torch.einsum("bqhd,bkd->bqhk", query_tile, keys.float())
        logits = (logits.relu_() * weights[:, begin:end, :, None].float()).sum(dim=2)
        counts = visible_counts[:, begin:end]
        logits.masked_fill_(key_ids >= counts[..., None], -torch.inf)
        if candidate_top_k is not None:
            pad = block_count * candidate_block_size - width
            block_scores = F.pad(logits, (0, pad), value=-torch.inf)
            block_scores = block_scores.unflatten(-1, (block_count, candidate_block_size)).amax(-1)
            newest = (counts[..., None] - 1) // candidate_block_size
            all_blocks = torch.arange(block_count, device=keys.device)
            block_scores.masked_fill_(all_blocks == newest, torch.inf)
            candidate_scores, selected_blocks = block_scores.topk(min(candidate_top_k, block_count), dim=-1)
            out_blocks.append(selected_blocks.masked_fill(candidate_scores == -torch.inf, -1))
        if candidate_blocks is not None:
            block_plan = candidate_blocks[:, begin:end]
            allowed = torch.zeros((*counts.shape, block_count + 1), device=keys.device, dtype=torch.bool)
            allowed.scatter_(-1, block_plan.masked_fill(block_plan < 0, block_count).long(), True)
            logits.masked_fill_(~allowed[..., block_ids], -torch.inf)

        scores, positions = logits.topk(min(top_k, width), dim=-1, sorted=False)
        positions = positions.masked_fill(scores == -torch.inf, width).sort(dim=-1).values
        out_indices.append(positions.masked_fill(positions == width, -1))
    return torch.cat(out_indices, dim=1), torch.cat(out_blocks, dim=1) if out_blocks else None
