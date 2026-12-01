"""Compare the native Engram vocabulary and a reduced visual tower to pinned official code.

Pass the official DeepSeek-V4.1-Flash snapshot, including its inference directory.
The development environment needs the Rust tokenizers package.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer

from hftrainer.models.deepseek_v41 import checkpoint
from hftrainer.models.deepseek_v41.encoding import encode_messages
from hftrainer.models.deepseek_v41.image_processor import prepare_vl_inputs
from hftrainer.models.deepseek_v41.network.decoder_config import DecoderConfig
from hftrainer.models.deepseek_v41.network.engram import build_compressed_token_map
from hftrainer.models.deepseek_v41.network.memory import EngramHasher
from hftrainer.models.deepseek_v41.vision import DeepSeekV41Vision, vision_args
from hftrainer.tokenization import LocalTokenizer


DIGESTS = {
    "config.json": checkpoint.CONFIG_SHA256,
    "inference/image_processor.py": "482759e3bcc4e9bb5ee582b244cc563f5d0e163d8b48dda91ebb7106e62f9272",
    "encoding/encoding.py": "13231c592e958fb39e2af6001dae69d90e7a36b265702b9b390236fb387599e2",
    "inference/examples/images/carrots.jpeg": "5df896a4a07e127281c60fc957f8b3d73f4735b3258a0bf762b4383557f8fa9a",
    "inference/engram.py": "11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897",
    "inference/vision.py": "5d49edc196a4ef22384abe76d35a40098cbe1e74b586c8f66a2edff4f076b26c",
    "tokenizer.json": "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b",
    "tokenizer_config.json": "6ac8c8dc065ed118161d02dd532749ae3f52c243deac27872134fae2f50d8547",
}


def source_module(root, stem, folder="inference"):
    spec = importlib.util.spec_from_file_location(f"official_deepseek_{stem}", root / folder / f"{stem}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class OfficialTokenizer:
    def __init__(self, path):
        self.backend_tokenizer = Tokenizer.from_file(str(path))

    unk_token_id = None

    def convert_tokens_to_ids(self, name):
        return self.backend_tokenizer.token_to_id(name)

    def encode(self, text, add_special_tokens=False):
        return self.backend_tokenizer.encode(text, add_special_tokens=add_special_tokens).ids

    def __len__(self):
        return self.backend_tokenizer.get_vocab_size()


def compare(root):
    for name, expected in DIGESTS.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"{name} differs from the pinned comparison source")
    local_tokenizer = LocalTokenizer.from_pretrained(root)
    tokenizer = OfficialTokenizer(root / "tokenizer.json")
    messages = [{"role":"user","content":[{"type":"image_url","image_url":str(root/"inference/examples/images/carrots.jpeg")},
                                         {"type":"text","text":"Name the vegetable. Answer in English."}]}]
    upstream_encoding = source_module(root, "encoding", folder="encoding")
    official_prompt, official_media = upstream_encoding.encode_messages(messages, thinking_mode="chat",
                                                                        return_multi_modal_data=True)
    prompt, media = encode_messages(messages, thinking_mode="chat", return_multi_modal_data=True)
    assert (prompt, media) == (official_prompt, official_media)
    args = vision_args(json.loads((root / "config.json").read_text()))
    local_ids, local_types, local_images = prepare_vl_inputs(prompt, media["images"], local_tokenizer, args)
    with patch.dict(sys.modules, {"encoding": upstream_encoding}):
        ref_ids, ref_types, ref_images = source_module(root, "image_processor").prepare_vl_inputs(
            official_prompt, official_media["images"], tokenizer, args)
    assert (local_ids, local_types) == (ref_ids, ref_types)
    actual_image, expected_image = local_images[0], ref_images[0]
    grid = [actual_image.n_vit_h, actual_image.n_vit_w]
    assert grid == [expected_image.n_vit_h, expected_image.n_vit_w]
    torch.testing.assert_close(actual_image.patches, expected_image.patches, rtol=0, atol=0)
    for text in ("Homarus gammarus , known as the European lobster or common",
                 "数字 123456 １２３; 日本語 and café e\u0301...  ❤️\n", prompt):
        assert tokenizer.encode(text) == local_tokenizer.encode(text, add_special_tokens=False)
    ids, compressed = build_compressed_token_map(local_tokenizer)
    ref_ids, ref_size = source_module(root, "engram").build_compressed_token_map(OfficialTokenizer(root / "tokenizer.json"))
    assert ids == ref_ids and compressed == ref_size
    source_engram = source_module(root, "engram")
    cfg = DecoderConfig.from_checkpoint(json.loads((root/"config.json").read_text()))
    native_hash = EngramHasher(cfg, local_tokenizer)
    args = SimpleNamespace(**vars(cfg), engram_pad_id=cfg.engram_pad_token_id,
                           max_batch_size=2, max_seq_len=16)
    reference_hash = source_engram.NgramHashState(args, source_engram.EngramLayout.from_args(args),
                                                  OfficialTokenizer(root / "tokenizer.json"))
    tokens = torch.tensor([[0, 12, 659, 129264, 129264, 921, 1032, 458, 829, 103, 231, 1],
                           [0, 84, 252, 1010, 829, 129264, 10, 145, 87, 299, 29, 1]])
    is_text = tokens != 129264
    hashes = native_hash(tokens, is_text, 0, tokens.size(1))
    prefill = reference_hash(tokens, 0, is_text)
    prefix = 7
    decoded = [reference_hash(tokens[:, :prefix], 0, is_text[:, :prefix])]
    for i in range(prefix, tokens.size(1)):
        decoded.append(reference_hash(tokens[:, i:i+1], i, is_text[:, i:i+1]))
    torch.testing.assert_close(hashes, prefill, atol=0, rtol=0)
    torch.testing.assert_close(hashes, torch.cat(decoded, dim=1), atol=0, rtol=0)
    source = source_module(root, "vision")
    torch.manual_seed(41)
    config = dict(image_token_id=63, text_config=dict(hidden_size=32), vision_config=dict(
        num_hidden_layers=2, hidden_size=16, num_attention_heads=2, intermediate_size=24,
        patch_size=2, rope_theta=10000., downsample_ratio=2, max_image_tokens=16,
        min_pixels=16, max_wh_ratio=None))
    native = DeepSeekV41Vision(config)
    tower, aligner = source.ViT(native.args), source.Aligner(native.args)
    for reference, local in ((tower, native.vision), (aligner, native.aligner)):
        reference.load_state_dict(local.state_dict(), strict=True, assign=True)
    patches = torch.randn(15, 3, 2, 2, dtype=torch.bfloat16, requires_grad=True)
    actual = native(patches, 3, 5)
    expected = aligner(tower(patches, 3, 5), 3, 5)
    grad = torch.randn_like(actual)
    native_grad = torch.autograd.grad(actual, patches, grad)[0]
    reference_grad = torch.autograd.grad(expected, patches, grad)[0]
    for a, b in ((actual, expected), (native_grad, reference_grad)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    return dict(revision=checkpoint.OFFICIAL_REVISION, raw_vocab_size=len(ids), visual_prompt_tokens=len(local_ids),
                visual_span_tokens=sum(t>=0 for t in local_types), visual_patch_grid=grid,
                visual_processor_patch_max_abs=(actual_image.patches-expected_image.patches).abs().max().item(),
                compressed_vocab_size=compressed,
                compared_ngram_buckets=hashes.numel(), engram_prefill_and_cached_decode_equal=True,
                compressed_ids_sha256=hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest(),
                visual_tower="random tiny, 3x5 patches, 2 layers",
                visual_max_abs_error=(actual - expected).abs().max().item(),
                visual_input_grad_max_abs_error=(native_grad - reference_grad).abs().max().item())


def compare_validation_tokens(snapshot, validation):
    """Cross-check the public evaluation denominator and the tokenizer for every evaluated row."""
    from hftrainer.datasets.instruction_sft import PlainTextDataset

    expected = "3f72579ee36bd34cd4e2070886d71a4d2c749c4e91136732dde2981ca669b1b7"
    if hashlib.sha256(validation.read_bytes()).hexdigest() != expected:
        raise ValueError("Expected the pinned WikiText validation release")
    dataset = PlainTextDataset(str(validation), str(snapshot), max_length=256, max_samples=128)
    tokenizer = OfficialTokenizer(snapshot / "tokenizer.json")
    records = (json.loads(line)["text"] for line in validation.read_text().splitlines() if line.strip())
    texts = [text for text in records if text.strip()][:128]
    counts = []
    for i, text in enumerate(texts):
        ids = tokenizer.encode(text)[:256]
        if len(ids) < 256 and (not ids or ids[-1] != 1):
            ids.append(1)  # EOS for the pinned DeepSeek vocabulary
        sample = dataset[i]
        assert ids == sample["input_ids"][sample["attention_mask"].bool()].tolist()
        assert len(ids) - 1 == int((sample["labels"][1:] != -100).sum())
        counts.append(len(ids) - 1)
    assert len(texts) == len(dataset) == 128
    return {"rows": len(texts), "shifted_targets": sum(counts), "first_two_shifted_targets": sum(counts[:2]),
            "validation_sha256": expected, "native_rust_tokenization_identical": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--validation-jsonl", type=Path, help="Pinned WikiText-2 validation.jsonl")
    args = parser.parse_args()
    result = compare(args.snapshot)
    if args.validation_jsonl:
        result["validation_tokens"] = compare_validation_tokens(args.snapshot, args.validation_jsonl)
    print(json.dumps(result, indent=2))
