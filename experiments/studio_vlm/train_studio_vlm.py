"""Audit or fine-tune Qwen-VL on currently admitted Motion Studio releases."""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['audit', 'train'])
    parser.add_argument('--motionai', type=Path, default=REPO.parent / 'MotionAI')
    parser.add_argument('--datasets', type=Path, required=True)
    parser.add_argument('--processor', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--token-budget', type=int, default=131072)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--mode', choices=['lora', 'full'], default='lora')
    parser.add_argument('--lr', type=float)
    args = parser.parse_args()
    if args.epochs < 1 or args.token_budget < 1:
        parser.error('epochs and token-budget must be positive')
    if args.action == 'train' and (not args.output or not args.checkpoint):
        parser.error('training requires --checkpoint and a new --output directory')
    if args.output and args.output.exists():
        parser.error('output already exists')
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        parser.error('this entry point supports a single process')
    sys.path.insert(0, str(args.motionai.resolve()))
    from tasks.game_agent.synthesis.responses_sft import (
        assistant_sft_loss, collate, qwen_profile, read_training_root,
    )

    processor, profile = qwen_profile(args.processor)
    limit = min(profile['max_length'], args.token_budget)
    model = optimizer = None
    receipts = []
    skipped = []
    for epoch in range(args.epochs if args.action == 'train' else 1):
        count = 0
        for row, publication in read_training_root(args.datasets, trainer_profile=profile, on_skip=skipped.append):
            for example in row['examples']:
                from tasks.game_agent.synthesis.responses_sft import ContextLimit
                try:
                    batch = collate(example, processor, max_length=limit)
                except ContextLimit:
                    skipped.append({'sample_id': row['id'], 'reason': 'runtime_token_budget'})
                    continue
                count += 1
                receipt = dict(sample=row['id'], session=Path(row['meta']['training_state']).parent.name, epoch=epoch,
                               tokens=batch['labels'].numel(), targets=int((batch['labels'] != -100).sum()),
                               images=len(batch['image_grid_thw']), publication=publication)
                if args.action == 'train':
                    if model is None:
                        from transformers import AutoModelForImageTextToText
                        from hftrainer.models.lora import apply_lora
                        model = AutoModelForImageTextToText.from_pretrained(
                            args.checkpoint, local_files_only=True, torch_dtype=torch.bfloat16,
                            attn_implementation='sdpa')
                        if model.config.model_type != profile['model_type']:
                            raise ValueError('checkpoint and processor architecture differ')
                        if model.config.text_config.max_position_embeddings < limit:
                            raise ValueError('token budget exceeds checkpoint context')
                        model.train()
                        if args.mode == 'lora':
                            model.requires_grad_(False)
                            apply_lora(model.model.language_model, dict(r=16, alpha=32,
                                       target_modules=['q_proj','k_proj','v_proj','o_proj']))
                        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
                        model.to('cuda' if torch.cuda.is_available() else 'cpu')
                        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                                      lr=args.lr or (1e-4 if args.mode=='lora' else 1e-5))
                    optimizer.zero_grad(set_to_none=True)
                    loss = assistant_sft_loss(model, batch.to(model.device))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    receipt['loss'] = float(loss.detach())
                receipts.append(receipt)
        if not count and args.action == 'train':
            raise ValueError('no eligible examples within runtime token budget')
    report = dict(profile=profile, token_budget=limit, rows=receipts, skipped=skipped)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as tmp:
            dest = Path(tmp)/'result'
            dest.mkdir()
            if model is not None:
                if args.mode == 'lora':
                    from hftrainer.models.lora import get_lora_state_dict
                    torch.save(dict(base=str(args.checkpoint.resolve()), r=16, alpha=32,
                                    target_modules=['q_proj','k_proj','v_proj','o_proj'],
                                    state_dict=get_lora_state_dict(model.model.language_model)), dest/'adapter.pt')
                else:
                    model.save_pretrained(dest)
                    processor.save_pretrained(dest)
            (dest/'receipt.json').write_text(json.dumps(report, indent=2))
            dest.rename(args.output)
    print(json.dumps(report))


if __name__ == '__main__':
    main()
