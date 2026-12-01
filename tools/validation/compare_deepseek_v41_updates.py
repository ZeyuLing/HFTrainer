"""Compare fixed slices of a full SGD checkpoint to the pinned quantized base."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch
from safetensors import safe_open

from hftrainer.datasets.instruction_sft import PlainTextDataset
from hftrainer.models.deepseek_v41.checkpoint import OFFICIAL_REVISION, _dequantize, _rows_per_scale
from hftrainer.models.deepseek_v41.network.decoder_config import DecoderConfig
from hftrainer.models.deepseek_v41.network.memory import EngramHasher
from hftrainer.models.deepseek_v41.shard import OfficialShard


def common_engram_rows(base, data, config):
    dataset = PlainTextDataset(str(data), str(base), max_length=16, max_samples=256)
    hasher = EngramHasher(config, dataset.tokenizer)
    counts = [Counter() for _ in config.engram_layer_ids]
    for sample in dataset:
        ids = sample["input_ids"][None]
        valid = sample["attention_mask"][None].bool()
        hashes = hasher(ids, valid, 0, ids.shape[1])[valid]
        for index, counter in enumerate(counts):
            counter.update(hashes[:, index].flatten().tolist())
    return {f"layers.{layer}.engram.embed.weight": sorted(k for k, _ in counter.most_common(64))
            for layer, counter in zip(config.engram_layer_ids, counts, strict=True)}


def compare_export_rows(export, state, samples):
    index = json.loads((export / "model.safetensors.index.json").read_text())["weight_map"]
    elements = 0
    for name, positions in samples.items():
        with safe_open(export / index[name], framework="pt", device="cpu") as shard:
            matrix = shard.get_slice(name)
            for row in positions:
                saved = state[name][row:row + 1]
                external = matrix[row:row + 1]
                if saved.dtype != external.dtype or not torch.equal(saved, external):
                    raise ValueError(f"Standalone export differs from trainer state at {name} row {row}")
                elements += saved.numel()
    return {"matching_sampled_tensors": len(samples), "matching_sampled_elements": elements}


def compare(base, checkpoint, data, export=None):
    official = base / "weights" if (base / "weights").is_dir() else base
    config = DecoderConfig.from_checkpoint(json.loads((official / "config.json").read_text()))
    index = json.loads((official / "model.safetensors.index.json").read_text())["weight_map"]
    state = torch.load(checkpoint / "model.pt", weights_only=True, map_location="cpu", mmap=True)
    if state["__hftrainer_meta__"]["modules"]["model"]["checkpoint_format"] != "full":
        raise ValueError("Expected a full training checkpoint")
    state = state["model"]

    rows = common_engram_rows(base, data, config)
    for layer in (0, config.num_hidden_layers // 2, config.num_hidden_layers - 1):
        rows[f"layers.{layer}.attn.wq_a.weight"] = range(8)
        for expert in range(min(24, config.n_routed_experts)):
            rows[f"layers.{layer}.ffn.experts.{expert}.w1.weight"] = range(8)
    readers, results = {}, {}
    for name, positions in rows.items():
        filename = index[name]
        if filename not in readers:
            readers[filename] = OfficialShard(official / filename)
        reader = readers[filename]
        weight = reader.get_slice(name)
        scale = reader.get_slice(name.removesuffix(".weight") + ".scale")
        block = _rows_per_scale(name, weight.get_dtype())
        current = state[name]
        count, changed, largest = 0, 0, 0.
        for row in positions:
            reference = _dequantize(name, weight[row:row + 1], scale[row // block:row // block + 1],
                                    row, current.dtype)
            delta = (current[row:row + 1].float() - reference.float()).abs()
            if not delta.isfinite().all():
                raise ValueError(f"Nonfinite update at {name} row {row}")
            count += delta.numel()
            changed += delta.count_nonzero().item()
            largest = max(largest, delta.max().item())
        results[name] = dict(rows=list(positions), elements=count, changed=changed, max_abs_delta=largest)
    record = dict(revision=OFFICIAL_REVISION, data_revision="e9aaa6354f59bf18cb8d0fe53cd2e0dce1dd9aa4",
                expert_selection="First eight W1 rows of the first 24 experts in layers 0, 20 and 39",
                engram_selection="64 most frequent hash rows per table in the first 256 WikiText training prefixes",
                results=results)
    if export is not None:
        record["export_comparison"] = compare_export_rows(export, state, rows)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--export", type=Path, help="Also verify each sampled row of the standalone export")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.base, args.checkpoint, args.data, args.export)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
