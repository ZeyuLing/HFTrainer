"""Exercise Accelerate sharding on explicit sandbox-only Studio fixtures."""
import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from accelerate import Accelerator, DeepSpeedPlugin, FullyShardedDataParallelPlugin
from transformers import AutoModelForImageTextToText

from smoke_studio_vlm import studio_batch, apply_lora


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['fsdp', 'zero3'], required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--full-context', action='store_true')
    parser.add_argument('--steps', type=int, default=2)
    args = parser.parse_args()
    rank = int(os.environ['RANK'])
    size = int(os.environ['WORLD_SIZE'])
    if len(args.dataset) != size or args.steps < 1 or args.output.exists():
        raise ValueError('Supply one fixture per rank, a positive step count and a fresh output')
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.manual_seed(42)
    sample, batch, targets, _ = studio_batch(args.dataset[rank], args.checkpoint, device, args.full_context)
    n = targets.shape[-1]
    print(f'Rank {rank}: {sample}, {batch.input_ids.numel()} tokens', flush=True)
    model = AutoModelForImageTextToText.from_pretrained(args.checkpoint, dtype=torch.bfloat16,
        local_files_only=True, attn_implementation='sdpa', device_map={'':device}).train()
    model.requires_grad_(False)
    apply_lora(model.model.language_model, dict(r=16, alpha=32, target_modules=['q_proj','k_proj','v_proj','o_proj']))
    # ZeRO-3 gathers parameters around module calls during recomputation.
    if args.backend == 'zero3':
        model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': args.backend == 'zero3'})
    probes = [p for k,p in model.named_parameters() if '.lora_B.' in k]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    if args.backend == 'fsdp':
        plugin = FullyShardedDataParallelPlugin(fsdp_version=1, sharding_strategy='FULL_SHARD', use_orig_params=True,
            auto_wrap_policy='transformer_based_wrap', transformer_cls_names_to_wrap=['Qwen3_5DecoderLayer','Qwen3_5VisionBlock'])
        accelerator = Accelerator(fsdp_plugin=plugin, mixed_precision='bf16')
    else:
        config = dict(train_micro_batch_size_per_gpu=1, gradient_accumulation_steps=1, train_batch_size=size,
            bf16={'enabled':True}, zero_optimization={'stage':3,'reduce_bucket_size':8000000,
            'stage3_prefetch_bucket_size':8000000}, zero_allow_untested_optimizer=True)
        accelerator = Accelerator(deepspeed_plugin=DeepSpeedPlugin(hf_ds_config=config), mixed_precision='bf16')
    network, optimizer = accelerator.prepare(model, optimizer)
    actual = str(accelerator.distributed_type)
    if args.backend == 'fsdp':
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        assert isinstance(network, FSDP) and network.sharding_strategy.name == 'FULL_SHARD'
        shards = len(FSDP.fsdp_modules(network))
    else:
        assert network.zero_optimization_stage() == 3
        shards = sum(hasattr(p,'ds_id') for p in network.parameters())
    torch.cuda.reset_peak_memory_stats(device)
    history = []
    for step in range(args.steps):
        optimizer.zero_grad()
        logits = network(**batch, use_cache=False, logits_to_keep=n+1).logits
        loss = torch.nn.functional.cross_entropy(logits[0,:-1].float(), targets[0])
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite loss')
        accelerator.backward(loss)
        optimizer.step()
        history.append(loss.item())
        print(f'Rank {rank} update {step+1}: {history[-1]}', flush=True)
    nonzeros = sum(int((p.ds_tensor if args.backend=='zero3' else p.detach()).count_nonzero()) for p in probes)
    rows = [None]*size
    dist.all_gather_object(rows, dict(rank=rank,sample=sample,tokens=batch.input_ids.numel(),loss=history,
        local_updated_B_elements=nonzeros, peak_gib=torch.cuda.max_memory_allocated(device)/2**30))
    assert sum(r['local_updated_B_elements'] for r in rows)>0
    if rank==0:
        args.output.write_text(json.dumps(dict(backend=actual,wrapped_or_partitioned=shards,rows=rows),indent=2))
    dist.destroy_process_group()


if __name__=='__main__':
    main()
