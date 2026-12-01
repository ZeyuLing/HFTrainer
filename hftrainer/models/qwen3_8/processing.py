"""Single-turn image prompt and patch processing for Qwen3.8-27B."""
from math import ceil, floor, sqrt
from os import PathLike

import torch
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2 import functional as tvf


# The default single-turn rendering of the release's chat_template.jinja.
_REASONING = (
    "Reasoning effort is set to xhigh. Please think carefully through the task, "
    "validate key assumptions, consider plausible alternatives, and prioritize "
    "correctness, consistency, and clarity in the final answer."
)


def _resize_shape(height, width, factor, min_area, max_area):
    if max(height, width) > 200 * min(height, width):
        raise ValueError("Qwen3.8 images require an aspect ratio of at most 200")
    h, w = (round(x / factor) * factor for x in (height, width))
    if h * w > max_area:
        scale = sqrt(max_area / (height * width))
        return tuple(max(factor, floor(x * scale / factor) * factor) for x in (height, width))
    if h * w < min_area:
        scale = sqrt(min_area / (height * width))
        return tuple(ceil(x * scale / factor) * factor for x in (height, width))
    return h, w


def _rgb_tensor(image):
    if isinstance(image, (str, PathLike)):
        with Image.open(image) as opened:
            return tvf.pil_to_tensor(opened.convert("RGB"))
    if isinstance(image, Image.Image):
        return tvf.pil_to_tensor(image.convert("RGB"))
    raise TypeError("Expected a PIL image or a local image path")


def image_prompt(model, tokenizer, text, images):
    """Return one prompt's unbatched IDs and CPU visual tensors.

    With images, use one user turn containing images in input order followed
    by text and the default assistant generation prefix. Without images the
    input is a literal completion prefix.
    """
    return image_prompt_from_config(model.config, getattr(model, "processor_config", {}),
                                    tokenizer, text, images)


def image_prompt_from_config(config, processor, tokenizer, text, images, *, for_supervision=False):
    """Build prompts without allocating weights; label supervision uses the no-thinking template."""
    if isinstance(images, (Image.Image, str, PathLike)):
        images = [images]
    if not images:
        return tokenizer.encode(text, add_special_tokens=False), {}
    if "<|image_pad|>" in text or "<|video_pad|>" in text:
        raise ValueError("Provide visual inputs through images, outside prompt text")
    vision = config["vision_config"]
    patch = vision["patch_size"]
    merge = vision["spatial_merge_size"]
    temporal = vision["temporal_patch_size"]
    expected = {"patch_size": patch, "temporal_patch_size": temporal, "merge_size": merge}
    if any(processor.get(key, val) != val for key, val in expected.items()):
        raise ValueError("Qwen3.8 processor and model disagree on patch geometry")
    size = processor.get("size", {"shortest_edge": 65536, "longest_edge": 16777216})
    mean = torch.tensor(processor.get("image_mean", [0.5] * 3)).view(3, 1, 1) * 255
    std = torch.tensor(processor.get("image_std", [0.5] * 3)).view(3, 1, 1) * 255
    grids, pixels, placeholders = [], [], []
    for image in images:
        rgb = _rgb_tensor(image)
        height, width = _resize_shape(*rgb.shape[-2:], patch * merge,
                                      size["shortest_edge"], size["longest_edge"])
        resized = tvf.resize(rgb, [height, width], interpolation=InterpolationMode.BICUBIC,
                             antialias=True)
        normalized = (resized.float() - mean) / std
        gh, gw = height // patch, width // patch
        # Every merged block is contiguous in patch order. Still images repeat
        # the RGB patch along the temporal dimension of the 3-D patch encoder.
        blocks = normalized.reshape(3, gh // merge, merge, patch, gw // merge, merge, patch)
        blocks = blocks.permute(1, 4, 2, 5, 0, 3, 6).unsqueeze(5)
        pixels.append(blocks.expand(-1, -1, -1, -1, -1, temporal, -1, -1)
                      .reshape(gh * gw, 3 * temporal * patch ** 2))
        grids.append([1, gh, gw])
        slots = "<|image_pad|>" * (gh * gw // merge ** 2)
        placeholders.append("<|vision_start|>" + slots + "<|vision_end|>")
    content = "".join(placeholders) + text.rstrip()
    prompt = (f"<|im_start|>system\n{_REASONING}<|im_end|>\n"
              f"<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n<think>\n")
    if for_supervision:
        prompt = (f"<|im_start|>user\n{content}<|im_end|>\n"
                  "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    return ids, {"pixel_values": torch.cat(pixels), "image_grid_thw": torch.tensor(grids)}
