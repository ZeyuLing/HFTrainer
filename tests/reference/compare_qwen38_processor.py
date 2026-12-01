"""Compare Qwen3.8 image patches and exact single-turn IDs using pinned local assets.

The directory must contain the Qwen/Qwen3.8-27B processor and tokenizer files
at revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0. Run in a development
environment with Transformers 5.8.1. No model weights are needed.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, __version__

from hftrainer.models.qwen3_8 import Qwen38Bundle
from hftrainer.models.qwen3_8.processing import image_prompt
from hftrainer.tokenization import LocalTokenizer


def compare(root):
    if __version__ != "5.8.1":
        raise ValueError("Expected transformers==5.8.1")
    config = json.loads((root / "config.json").read_text())
    local_model = SimpleNamespace(config=config, processor_config=json.loads(
        (root / "preprocessor_config.json").read_text()))
    local_tokenizer = LocalTokenizer.from_pretrained(root)
    reference = AutoProcessor.from_pretrained(root, local_files_only=True)
    rng = np.random.default_rng(23)
    images = [Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))
              for h, w in [(127, 271), (337, 163)]]
    text = "  比较两幅图。\nWhich has more green?  "
    contents = [dict(type="image", image=image) for image in images]
    contents.append(dict(type="text", text=text))
    rendered = reference.apply_chat_template([dict(role="user", content=contents)],
                                             tokenize=False, add_generation_prompt=True)
    ref = reference(images=images, text=rendered, return_tensors="pt")
    ids, kwargs = image_prompt(local_model, local_tokenizer, text, images)
    torch.testing.assert_close(torch.tensor(ids), ref.input_ids[0], rtol=0, atol=0)
    torch.testing.assert_close(kwargs["image_grid_thw"], ref.image_grid_thw, rtol=0, atol=0)
    torch.testing.assert_close(kwargs["pixel_values"], ref.pixel_values, rtol=0, atol=0)
    sft_prompt = reference.apply_chat_template([dict(role="user", content=contents)], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
    sft_ref = reference(images=images, text=sft_prompt, return_tensors="pt")
    sft_ids, _ = Qwen38Bundle.image_sft_prompt(config, local_model.processor_config,
                                                local_tokenizer, text, images)
    torch.testing.assert_close(torch.tensor(sft_ids), sft_ref.input_ids[0], rtol=0, atol=0)
    print(json.dumps(dict(reference=__version__, token_count=len(ids), sft_token_count=len(sft_ids),
                          grids=ref.image_grid_thw.tolist(), pixels=list(ref.pixel_values.shape),
                          max_pixel_abs=(ref.pixel_values - kwargs["pixel_values"]).abs().max().item())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset_dir", type=Path)
    args = parser.parse_args()
    compare(args.asset_dir)
