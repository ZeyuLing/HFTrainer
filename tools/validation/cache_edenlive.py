"""Cache one aligned proxy/target pair for the HFTrainer EdenLive trainer."""

import argparse
from pathlib import Path
import torch
from safetensors.torch import save_file
from hftrainer.models.edenlive import EdenLiveBundle, EdenLive14BBundle
from hftrainer.pipelines.edenlive.media import read_proxy


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "proxy", "target", "first-frame", "prompt", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--model-size", choices=("5b", "14b"), default="5b")
    args = parser.parse_args()
    proxy, first, fps = read_proxy(args.proxy, args.first_frame)
    target, _, target_fps = read_proxy(args.target, args.first_frame)
    if proxy.shape != target.shape or abs(fps - target_fps) > 0.001:
        raise ValueError(
            "Target and proxy must match in resolution, frame count and frame rate"
        )
    bundle_type = EdenLiveBundle if args.model_size == "5b" else EdenLive14BBundle
    bundle = bundle_type(root=args.root, device="cuda", dtype="bfloat16").eval()
    features = dict(
        proxy=bundle.encode_proxy(proxy.cuda()),
        text=bundle.encode_text([args.prompt]),
        latents=bundle.vae.encode(target.to(bundle.latent_mean) * 2 - 1, bundle.scale),
    )
    if args.model_size == "14b":
        features["first"], features["clip"] = bundle.image_conditions(first, target.shape[2])
    else:
        features["first"] = bundle.vae.encode((first.to(bundle.latent_mean) * 2 - 1).unsqueeze(2), bundle.scale)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v[0].cpu().contiguous() for k, v in features.items()}, str(output))


if __name__ == "__main__":
    main()
