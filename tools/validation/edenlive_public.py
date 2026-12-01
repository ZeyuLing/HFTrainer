"""Prepare the public EdenLive paired-video execution check from CREMA-D."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image
from safetensors.torch import save_file

from hftrainer.models.edenlive import EdenLiveBundle, EdenLive14BBundle
from hftrainer.pipelines.edenlive.media import read_video, write_video


def decode_pair(path):
    target, fps = read_video(path, height=128, width=128, frames=9)
    grey = (target * target.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1, 1)).sum(1, keepdim=True)
    proxy = (grey * 255).round().div(255).expand_as(target)
    return target, proxy, fps


@torch.inference_mode()
def prepare(checkpoint, data, output, *, model_size="5b"):
    """Publish the entire cache atomically. Frozen media weights are release-pinned."""
    data, output = Path(data), Path(output)
    rows = [json.loads(line) for line in (data / "manifest.jsonl").read_text().splitlines()]
    record = dict(version=1, videos=[row["video"] for row in rows])
    if model_size == "14b":
        record["model_size"] = model_size
    if output.is_dir():
        if (output / "complete.json").is_file() and json.loads((output / "complete.json").read_text()) == record and all(
            (output / row["split"] / (Path(row["video"]).stem + ".safetensors")).is_file() for row in rows
        ):
            return output
        raise ValueError(f"Incomplete or incompatible EdenLive cache at {output}")
    bundle_type = {"5b": EdenLiveBundle, "14b": EdenLive14BBundle}[model_size]
    bundle = bundle_type(root=checkpoint, device="cuda", dtype="bfloat16").eval()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        cache = Path(tmp) / "edenlive"
        for row in rows:
            split = row["split"]
            target, proxy, fps = decode_pair(data / row["video"])
            features = dict(
                proxy=bundle.encode_proxy(proxy.to(bundle.latent_mean.device)),
                text=bundle.encode_text([row["caption"]]),
                latents=bundle.vae.encode(target.to(bundle.latent_mean) * 2 - 1, bundle.scale),
            )
            if model_size == "14b":
                features["first"], features["clip"] = bundle.image_conditions(target[:, :, 0], target.shape[2])
            dst = cache / split / (Path(row["video"]).stem + ".safetensors")
            dst.parent.mkdir(parents=True, exist_ok=True)
            save_file({k: v[0].cpu().contiguous() for k, v in features.items()}, str(dst))
            if split == "validation" and not (cache / "reference.png").exists():
                pixels = (target[0, :, 0].permute(1, 2, 0) * 255).round().byte().numpy()
                Image.fromarray(pixels).save(cache / "reference.png")
                write_video(cache / "proxy.mp4", proxy, fps)
                (cache / "example.json").write_text(json.dumps(row, indent=2))
            print(f"Cached {row['video']}", flush=True)
        (cache / "complete.json").write_text(json.dumps(record))
        cache.rename(output)
    return output
