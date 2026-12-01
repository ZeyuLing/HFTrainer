"""Measure held-out velocity MSE on identical noise and time draws."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from hftrainer.models.edenlive import EdenLiveBundle, EdenLive14BBundle
from hftrainer.trainers.edenlive import EdenLiveTrainer


@torch.inference_mode()
def evaluate(root, clips, seed):
    family = json.loads((Path(root) / "config.json").read_text())["_hftrainer"]["family"]
    bundle_cls = EdenLive14BBundle if family == "edenlive_14b" else EdenLiveBundle
    bundle = bundle_cls(root=root, device="cuda", dtype="bfloat16").eval()
    trainer = EdenLiveTrainer(bundle)
    result = {}
    for i, path in enumerate(clips):
        batch = {k: v[None].cuda() for k, v in load_file(str(path)).items()}
        torch.manual_seed(seed + i)
        loss = trainer.val_step(batch)["loss"]
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite held-out loss on {path.name}")
        result[path.stem] = loss.item()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--trained", required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    clips = sorted(args.features.glob("*.safetensors"))
    if not clips:
        raise ValueError("No validation clips")
    variants = {key: evaluate(getattr(args, key), clips, args.seed) for key in ("base", "trained")}
    metrics = dict(seed=args.seed, clips=len(clips), velocity_mse=variants,
                   mean={k: sum(v.values()) / len(v) for k, v in variants.items()})
    args.output.write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
