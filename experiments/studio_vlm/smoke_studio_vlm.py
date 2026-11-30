"""Sandbox-only LoRA updates on explicitly named Studio quality-rejected artifacts.

Each rank projects one recorded final response to a short visual debugging fixture.
Never use the resulting adapter as a production training release.
"""
import argparse
import json
import os
from pathlib import Path
import sys

import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoModelForImageTextToText, AutoProcessor

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT.parent / 'MotionAI')]
from hftrainer.models.lora import apply_lora, get_lora_state_dict, set_lora_state_dict
from tasks.game_agent.synthesis.responses_sft import read_rows, render, training_exclusion


def studio_batch(dataset, checkpoint, device, full_context):
    row, = read_rows(dataset)
    reason = training_exclusion(row)
    if reason not in {'independent_review_missing_or_changed', 'step_selection_review_required'}:
        raise ValueError(f'Fixture is outside the quality-only smoke scope: {reason}')
    example, = row['examples']
    original_prefix, images, target = render(example)
    commands = [c['text'] for item in example['context']['input'] if item.get('role')=='user'
                for c in item['content'] if c.get('type')=='input_text' and c['text'].startswith('$studio-')]
    command = commands[-1]
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    messages = [{'role':'user','content':[{'type':'text','text':command},{'type':'image'}]}]
    prefix = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    selected_images = images if full_context else [images[-1]]
    if full_context:
        prefix = original_prefix
    batch = processor(text=[prefix], images=selected_images, return_tensors='pt').to(device)
    target_ids = processor.tokenizer(target + '<|im_end|>', add_special_tokens=False, return_tensors='pt').input_ids.to(device)
    grid = batch['image_grid_thw']
    image_id = processor.tokenizer.convert_tokens_to_ids('<|image_pad|>')
    slots = int(batch.input_ids.eq(image_id).sum())
    if len(grid) != len(selected_images) or slots <= 0 or slots != int(grid.prod(dim=1).sum()) // processor.image_processor.merge_size**2:
        raise ValueError('Visual tokens do not match the recorded frame')
    n = target_ids.shape[1]
    batch['input_ids'] = torch.cat([batch.input_ids, target_ids], dim=1)
    batch['attention_mask'] = torch.ones_like(batch.input_ids)
    if 'mm_token_type_ids' in batch:
        batch['mm_token_type_ids'] = torch.cat([batch.mm_token_type_ids, torch.zeros_like(target_ids)], dim=1)
    return row['id'], batch, target_ids, slots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--dataset', required=True, type=Path, action='append')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--sync-backend', choices=('nccl','gloo'), default='nccl')
    parser.add_argument('--steps', type=int, default=1)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--full-context', action='store_true')
    args = parser.parse_args()
    if args.output.exists() or args.steps < 1:
        parser.error('Specify a fresh output and positive step count')
    rank = int(os.environ.get('RANK', 0))
    size = int(os.environ.get('WORLD_SIZE', 1))
    device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', 0)))
    torch.cuda.set_device(device)
    # cuDNN on the H20 host lacks the backward plan for these vision shapes.
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.manual_seed(42)
    if size > 1:
        dist.init_process_group(args.sync_backend)
    if len(args.dataset) != size:
        raise ValueError('Supply exactly one explicit fixture per rank')
    sample_id, batch, target_ids, slots = studio_batch(args.dataset[rank], args.checkpoint, device, args.full_context)
    n = target_ids.shape[1]
    model = AutoModelForImageTextToText.from_pretrained(args.checkpoint, torch_dtype=torch.bfloat16,
                local_files_only=True, attn_implementation='sdpa', device_map={'':device}).train()
    model.requires_grad_(False)
    language = model.model.language_model
    apply_lora(language, dict(r=16, alpha=32, target_modules=['q_proj','k_proj','v_proj','o_proj']))
    trainable = [p for p in language.parameters() if p.requires_grad]
    for param in trainable:
        param.data = param.data.float()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    cpu_sync = size > 1 and args.sync_backend == 'gloo'
    if cpu_sync:
        for param in trainable:
            initial = param.detach().cpu()
            dist.broadcast(initial, src=0)
            param.data.copy_(initial)
    network = DistributedDataParallel(model, device_ids=[device.index], broadcast_buffers=False) if size>1 and not cpu_sync else model
    optimizer = torch.optim.AdamW(trainable, lr=1e-4)
    signature = dict(checkpoint=str(args.checkpoint.resolve()), datasets=[str(p.resolve()) for p in args.dataset],
                     world_size=size, full_context=args.full_context)
    history = []
    if args.resume:
        saved = torch.load(args.resume, map_location='cpu', weights_only=True)
        if saved['signature'] != signature:
            raise ValueError('Resume configuration differs from checkpoint')
        set_lora_state_dict(language, saved['adapter'])
        optimizer.load_state_dict(saved['optimizer'])
        history = saved['history']
    if args.steps <= len(history):
        raise ValueError('Requested total steps already completed')
    for step in range(len(history)+1, args.steps+1):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = network(**batch, use_cache=False, logits_to_keep=n+1).logits
            loss = torch.nn.functional.cross_entropy(logits[0,:-1].float(), target_ids[0])
        loss.backward()
        if cpu_sync:
            for param in trainable:
                gradient = param.grad.cpu()
                dist.all_reduce(gradient)
                param.grad.copy_(gradient.div_(size))
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
        if not torch.isfinite(loss) or norm.item() <= 0:
            raise RuntimeError('Invalid optimizer input')
        optimizer.step()
        result = dict(sample=sample_id, tokens=batch.input_ids.numel(), image_tokens=slots, targets=n, loss=loss.item(), gradient_norm=norm.item(), peak_gpu_gib=torch.cuda.max_memory_allocated(device)/2**30)
        rows = [None]*size
        if size>1:
            dist.all_gather_object(rows, result)
        else:
            rows[0] = result
        history.append(rows)
        if rank == 0:
            print(f'Step {step}: {[r["loss"] for r in rows]}', flush=True)
    if rank==0:
        args.output.mkdir(parents=True, exist_ok=False)
        state = get_lora_state_dict(language)
        if not any(t.count_nonzero().item() for k,t in state.items() if '.lora_B.' in k):
            raise RuntimeError('Adapter did not update')
        torch.save({k:v.cpu() for k,v in state.items()}, args.output/'smoke-only-adapter.pt')
        torch.save(dict(adapter={k:v.cpu() for k,v in state.items()}, optimizer=optimizer.state_dict(),
                        signature=signature, history=history), args.output/'resume.pt')
        (args.output/'receipt.json').write_text(json.dumps(dict(checkpoint=str(args.checkpoint),
            world_size=size, sync_backend=args.sync_backend, lora_rank=16, lora_alpha=32, full_context=args.full_context, history=history, optimizer_steps=args.steps, rows=rows), indent=2))
    if size>1:
        dist.destroy_process_group()


if __name__=='__main__':
    main()
