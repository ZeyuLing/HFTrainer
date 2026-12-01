"""Export a pinned EdenLive bidirectional base or trained checkpoint for checkpoint-only inference."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from hftrainer.artifacts import write_artifact_config
from hftrainer.models.edenlive import EdenLiveBundle, EdenLive14BBundle
from hftrainer.models.edenlive.checkpoint import official_manifest, verify


def export(root, output, training_checkpoint=None, *, model_size=None):
    root, output = Path(root), Path(output)
    if model_size is None:
        cfg = root / "config.json"
        family = json.loads(cfg.read_text()).get("_hftrainer", {}).get("family") if cfg.is_file() else None
        model_size = "14b" if family == "edenlive_14b" else "5b"
    bundle_type = {"5b": EdenLiveBundle, "14b": EdenLive14BBundle}[model_size]
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp) / "artifact"
        staging.mkdir()
        if training_checkpoint or model_size == "14b":
            # The 14B FP32 source tensor file exceeds the Hub single-file limit.
            # Store the BF16 denoiser used for both training and inference.
            bundle = bundle_type(root=root, dtype="bfloat16")
            if training_checkpoint:
                bundle.load_training_checkpoint(training_checkpoint)
            bundle.save_pretrained(staging)
        else:
            for name in official_manifest(model_size):
                dst = staging / name
                dst.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(root / name, dst)
            verify(staging, official_manifest(model_size))
            bundle_type.copy_notices(staging)
            write_artifact_config(staging, bundle_type.__name__)
        staging.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--training-checkpoint")
    parser.add_argument("--model-size", choices=["5b", "14b"])
    args = parser.parse_args()
    export(args.root, args.output, args.training_checkpoint, model_size=args.model_size)
