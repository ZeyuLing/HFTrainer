"""Capture and compare MAGI-2 Preview outputs in independent inference environments."""
import argparse
import json
import os
from pathlib import Path
import sys


def save_latents(directory, video, audio):
    from safetensors.torch import save_file

    save_file(
        {"video": video.detach().cpu().contiguous(), "audio": audio.detach().cpu().contiguous()},
        str(directory / "latents.safetensors"),
    )


def capture_native(args):
    from unittest.mock import patch

    from hftrainer.pipelines.magi2_preview.pipeline import Magi2PreviewLatentPipeline
    from tools.infer import main

    sample = Magi2PreviewLatentPipeline.__call__

    def capture(pipeline, *inputs, **kwargs):
        video, audio = sample(pipeline, *inputs, **kwargs)
        save_latents(args.output_dir, video, audio)
        return video, audio

    cli = ["tools.infer", "--model", str(args.model), "--device", "cuda", "--prompt", args.prompt,
           "--seed", str(args.seed), "--num-steps", str(args.steps),
           "--output", str(args.output_dir / "sample_000.mp4")]
    with patch.object(Magi2PreviewLatentPipeline, "__call__", capture), patch.object(sys, "argv", cli):
        main()


def capture_reference(args):
    from unittest.mock import patch

    # Import the pinned reference only in its own torchrun processes.
    os.environ["MAGI2_CKPT_ROOT"] = str(args.model.resolve())
    os.chdir(args.source)
    sys.path.insert(0, os.getcwd())
    from inference.pipeline.entry import main
    from inference.pipeline.inference_engine import Magi2InferenceEngine

    decode = Magi2InferenceEngine.post_process

    def capture(engine, latent_video, latent_audio=None):
        if int(os.environ["RANK"]) == 0:
            save_latents(args.output_dir, latent_video, latent_audio)
        return decode(engine, latent_video, latent_audio)

    cli = ["entry.py", "--resolution", "272p", "--deterministic", "--seconds", "10",
           "--prompt", args.prompt, "--seed", str(args.seed), "--num-inference-steps",
           str(args.steps), "--output", str(args.output_dir)]
    if args.config:
        cli.extend(["--config", str(args.config)])
    with patch.object(Magi2InferenceEngine, "post_process", capture), patch.object(sys, "argv", cli):
        main()


def compare(native, reference):
    import torch
    from safetensors.torch import load_file

    actual = load_file(str(native / "latents.safetensors"))
    expected = load_file(str(reference / "latents.safetensors"))
    result = {}
    for name in ("video", "audio"):
        a, b = actual[name], expected[name]
        if a.shape != b.shape or not (a.isfinite().all() and b.isfinite().all()):
            raise ValueError(f"{name} requires finite tensors of identical shape: {a.shape} vs {b.shape}")
        x, y = a.flatten().double(), b.flatten().double()
        delta = x - y
        if y.norm() == 0 or x.norm() == 0:
            raise ValueError(f"{name} has zero norm")
        result[name] = {
            "shape": list(a.shape), "max_abs": delta.abs().max().item(),
            "rmse": delta.square().mean().sqrt().item(), "relative_l2": (delta.norm() / y.norm()).item(),
            "cosine": torch.nn.functional.cosine_similarity(x, y, dim=0).item(),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("native", "reference"):
        p = sub.add_parser(name)
        p.add_argument("--model", type=Path, required=True)
        p.add_argument("--output-dir", type=Path, required=True)
        p.add_argument("--prompt", default="A person speaks with a sad expression.")
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--steps", type=int, default=4)
        if name == "reference":
            p.add_argument("--source", type=Path, required=True, help="Pinned upstream source checkout")
            p.add_argument("--config", type=Path, help="Optional upstream parallelism configuration")
    p = sub.add_parser("compare")
    p.add_argument("--native", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "compare":
        print(json.dumps(compare(args.native, args.reference), indent=2))
        return
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.command == "reference":
        if args.config:
            args.config = args.config.resolve()
        capture_reference(args)
    else:
        capture_native(args)


if __name__ == "__main__":
    main()
