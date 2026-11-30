"""Full-step multimodal SFT on explicitly authorized quality-rejected Studio recordings."""
import argparse
import json
from pathlib import Path
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule
from smoke_studio_vlm import studio_batch, read_rows, apply_lora, get_lora_state_dict
from tasks.game_agent.synthesis.responses_sft import context_audit, render
from torch.utils.checkpoint import checkpoint


def tiled_delta(q, k, v, *, g, beta, initial_state, output_final_state, use_qk_l2norm_in_kernel):
    # Carry the recurrence across aligned tiles; never drop prefix history.
    parts = []
    for start in range(0, q.shape[1], 1024):
        span = slice(start, start+1024)
        part, initial_state = torch_chunk_gated_delta_rule(q[:,span], k[:,span], v[:,span],
            g[:,span], beta[:,span], initial_state=initial_state, output_final_state=True,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)
        parts.append(part)
    return torch.cat(parts, dim=1), initial_state if output_final_state else None


def build_batch(dataset, checkpoint_path, processor):
    sid,batch,answer,_ = studio_batch(dataset,checkpoint_path,torch.device('cuda:0'),True)
    row, = read_rows(dataset)
    example, = row['examples']
    prefix, _, _ = render(example)
    history = example['context']['input']
    audit = context_audit(history)
    failed = {r['call_id'] for key in ('tool_failures_in_context','tool_http_failures_in_context',
              'tool_network_failures_in_context') for r in audit[key]}
    # Reconstruct the processor's expansion before locating labels. Compare every ID
    # so no offset can silently land in a different tool return or visual token.
    marker = '<|image_pad|>'
    expanded = prefix.split(marker)
    grids = batch.image_grid_thw
    if len(expanded) != len(grids)+1:
        raise ValueError('Image marker count mismatch')
    fragments = [expanded[0]]
    for grid,part in zip(grids, expanded[1:]):
        fragments.extend([marker*(int(grid.prod())//processor.image_processor.merge_size**2),part])
    prefix = ''.join(fragments)
    prompt = processor.tokenizer(prefix, return_offsets_mapping=True)
    target_start = batch.input_ids.numel()-answer.numel()
    if prompt.input_ids != batch.input_ids[0,:target_start].tolist():
        raise ValueError('Context tokens changed while aligning supervision')
    spans = []
    cursor = 0
    from bisect import bisect_left
    starts = [x[0] for x in prompt.offset_mapping]
    chosen = []
    for call in history:
        if call['type'] not in ('function_call','custom_tool_call') or call['call_id'] in failed:
            continue
        text = json.dumps(call,ensure_ascii=False)
        where = prefix.index(text,cursor)
        cursor = where+len(text)
        count = 0
        for field in ('name','arguments' if call['type']=='function_call' else 'input'):
            payload = json.dumps(call[field],ensure_ascii=False)
            key = json.dumps(field)+': '
            lo = where+text.index(key+payload)+len(key)
            hi = lo+len(payload)
            for i in range(bisect_left(starts,lo),bisect_left(starts,hi)):
                if prompt.offset_mapping[i][1] <= hi:
                    chosen.append(i)
                    count += 1
        spans.append(dict(call_id=call['call_id'],tokens=count))
    if not chosen:
        raise ValueError('No supervised tools')
    chosen.extend(range(target_start,batch.input_ids.numel()))
    indices = torch.tensor(sorted(set(chosen)),device='cuda:0')
    return batch, indices, dict(sample=sid, tokens=batch.input_ids.numel(), images=len(grids),
        final_tokens=answer.numel(), supervised_tokens=len(indices), calls=spans, masked_failures=sorted(failed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('checkpoint','output'):
        parser.add_argument('--'+field, type=Path, required=True)
    parser.add_argument('--dataset', type=Path, action='append', required=True)
    args = parser.parse_args()
    if args.output.exists() or len(set(args.dataset))!=len(args.dataset):
        raise ValueError('Supply unique datasets and a fresh output')
    torch.manual_seed(42)
    torch.backends.cuda.enable_cudnn_sdp(False)
    processor = AutoProcessor.from_pretrained(args.checkpoint,local_files_only=True)
    examples = [build_batch(p,args.checkpoint,processor) for p in args.dataset]
    cfg = json.loads((args.checkpoint/'config.json').read_text())
    depth = cfg['text_config']['num_hidden_layers']
    placement = {'model.visual':0,'model.language_model.embed_tokens':0,
        'model.language_model.rotary_emb':0,'model.language_model.norm':3,'lm_head':3}
    placement.update({f'model.language_model.layers.{i}':i*4//depth for i in range(depth)})
    model = AutoModelForImageTextToText.from_pretrained(args.checkpoint,device_map=placement,
        dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).train()
    model.requires_grad_(False)
    layers = model.model.language_model.layers
    for layer in layers:
        if hasattr(layer,'linear_attn'):
            layer.linear_attn.chunk_gated_delta_rule = tiled_delta
    # Restrict adaptation to the final full-attention layer; all prefix tokens still
    # participate in its attention. Frozen layers can run without a backward graph.
    apply_lora(layers[-1].self_attn,dict(r=16,alpha=32,target_modules=['q_proj','k_proj','v_proj','o_proj']))
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data=p.data.float()
    opt = torch.optim.AdamW(params,lr=1e-4)
    args.output.mkdir(parents=True)
    rows = []
    for step,(batch,indices,record) in enumerate(examples,1):
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            hidden = model.model(**batch,use_cache=False).last_hidden_state
            def token_loss(states,labels):
                return torch.nn.functional.cross_entropy(model.lm_head(states).float(),labels,reduction='sum')
            supervision = batch.input_ids[0,indices].to(hidden.device)
            states = hidden[0,indices.to(hidden.device)-1]
            loss = sum(checkpoint(token_loss,h,y,use_reentrant=False)
                       for h,y in zip(states.split(128),supervision.split(128)))/len(indices)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        if not torch.isfinite(loss) or norm.item()<=0:
            raise RuntimeError('Invalid update')
        opt.step()
        rows.append(dict(**record, loss=loss.item(),grad_norm=norm.item()))
        state = get_lora_state_dict(layers[-1].self_attn)
        assert any(x.count_nonzero() for k,x in state.items() if '.lora_B.' in k)
        path = args.output/f'step-{step}.pt'
        torch.save(dict(base=str(args.checkpoint),layer=depth-1,rank=16,alpha=32,
            targets=['q_proj','k_proj','v_proj','o_proj'],state_dict={k:v.cpu() for k,v in state.items()},
            optimizer=opt.state_dict(),step=step), path.with_suffix('.tmp'))
        path.with_suffix('.tmp').replace(path)
        receipt = args.output/'receipt.json'
        receipt.with_suffix('.tmp').write_text(json.dumps(dict(data_quality='not_admitted',steps=rows,
            peak_gib=[torch.cuda.max_memory_allocated(i)/2**30 for i in range(4)]),indent=2))
        receipt.with_suffix('.tmp').replace(receipt)
        print(step,record['sample'],record['tokens'],len(indices),loss.item(),norm.item(),flush=True)
        del loss,states,hidden


if __name__=='__main__':
    main()
