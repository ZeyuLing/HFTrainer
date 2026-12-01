"""Export a pinned EdenLive 5B base or trained checkpoint for checkpoint-only inference."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from hftrainer.artifacts import write_artifact_config
from hftrainer.models.edenlive import EdenLiveBundle
from hftrainer.models.edenlive.checkpoint import official_manifest, verify


def export(root, output, training_checkpoint=None):
    root, output = Path(root), Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp) / "artifact"
        staging.mkdir()
        if training_checkpoint:
            bundle = EdenLiveBundle(root=root, dtype="bfloat16")
            bundle.load_training_checkpoint(training_checkpoint)
            bundle.save_pretrained(staging)
        else:
            for name in official_manifest():
                dst = staging / name
                dst.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(root / name, dst)
            verify(staging, official_manifest())
            EdenLiveBundle.copy_notices(staging)
            write_artifact_config(staging, "EdenLiveBundle")
        staging.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--training-checkpoint")
    args = parser.parse_args()
    export(args.root, args.output, args.training_checkpoint)
