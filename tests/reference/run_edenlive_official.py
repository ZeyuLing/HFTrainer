"""Run the independently installed VAST adapter on the static-prompt audit inputs."""

import argparse
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image
from edenlive.core.config import load_config
from edenlive.core.factory import build_model_adapter
from edenlive.core.types import ConditionBundle, ModalityPayload, RuntimeContext
from edenlive.inference.request import GenerationRequest
from edenlive.inference.strategies.diffusion import DiffusionStrategy
from edenlive.runtime.precision import attach_runtime_precision


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("upstream-config", "root", "proxy", "reference", "prompt", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--frames", type=int, help="Read the first N decoded proxy frames")
    args = parser.parse_args()
    with av.open(args.proxy) as container:
        from itertools import islice
        frames = [frame.to_ndarray(format="rgb24") for frame in islice(container.decode(video=0), args.frames)]
    proxy = torch.from_numpy(np.stack(frames[::4])).permute(3, 0, 1, 2)[None].float() / 127.5 - 1
    image = torch.from_numpy(np.array(Image.open(args.reference).convert("RGB"))).permute(2, 0, 1)[None].float() / 127.5 - 1
    config = load_config(args.upstream_config)
    config["model"].update(pretrained_dir=args.root, teacher_forcing_attention_backend="triton")
    config["model"]["dynamic_prompt"]["enabled"] = False
    ctx = RuntimeContext(device=torch.device("cuda"))
    ctx.extras["mode"] = "inference"
    attach_runtime_precision(ctx, compute_dtype=torch.bfloat16, param_dtype=torch.bfloat16)
    adapter = build_model_adapter(config)
    adapter.load_components(ctx)
    conditions = ConditionBundle(items={
        "text": ModalityPayload("text", [args.prompt]),
        "image": ModalityPayload("image", image),
        "video_context": ModalityPayload("video_context", proxy),
    })
    params = dict(config["inference"])
    params.update(height=image.shape[-2], width=image.shape[-1], num_frames=len(frames),
                  num_inference_steps=args.steps, seed=args.seed, negative_prompt="", guidance_scale=3.0)
    result = DiffusionStrategy().generate(adapter, GenerationRequest(conditions=conditions, params=params), ctx)
    rgb = (result.outputs.items["video"].data.float() / 2 + 0.5).clamp(0, 1)
    np.save(Path(args.output), rgb.cpu().numpy())


if __name__ == "__main__":
    main()
