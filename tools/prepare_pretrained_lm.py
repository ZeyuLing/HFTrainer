"""Build a portable native base artifact from the pinned upstream safetensors."""
import argparse
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hftrainer.artifacts import FAMILIES, write_artifact_config


def verify(path, record):
    size = record["size"]
    if path.stat().st_size != size:
        raise ValueError(f"Incorrect file size for {path}")
    if "sha256" in record:
        digest, expected = hashlib.sha256(), record["sha256"]
    else:
        digest, expected = hashlib.sha1(f"blob {size}\0".encode()), record["git_blob_sha1"]
    with path.open("rb") as handle:
        while chunk := handle.read(8 << 20):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"File digest differs from the pinned upstream revision: {path.name}")


def write_base_model_card(directory, family, record):
    repo_id, revision = record["repo_id"], record["revision"]
    license_id = {"qwen3_8": "apache-2.0", "deepseek_v41": "mit"}[family]
    text = f"""---
base_model: {repo_id}
license: {license_id}
library_name: hftrainer
pipeline_tag: image-text-to-text
---

# {repo_id.split("/")[-1]} for HFTrainer

This directory contains the native autoregressive base checkpoint prepared from
the [upstream release](https://huggingface.co/{repo_id}/tree/{revision}).
The upstream weights are under `weights/`. The root configuration selects the
HFTrainer implementation and the tokenizer and processor assets are local.
The original license accompanies the weights in `LICENSE`.

From a checkout of HFTrainer, use the downloaded directory for generation or
full fine-tuning on the pinned public data.

```bash
python tools/infer.py --model /path/to/downloaded-checkpoint --device cuda --seed 42 --prompt "The capital of France is" --max-new-tokens 4
python tools/run_public_demo.py {family} --checkpoint /path/to/downloaded-checkpoint
```

See the [HFTrainer model card](https://github.com/ZeyuLing/HFTrainer/blob/main/docs/en/models/{family}.md)
for hardware requirements, image inputs, LoRA, evaluation and dataset attribution.
"""
    (directory / "README.md").write_text(text)


def prepare(family, output, source=None):
    output = Path(output).resolve()
    record = json.loads((ROOT / f"configs/pretrained/sources/{family}.json").read_text())
    if source is None:
        from huggingface_hub import snapshot_download
        source = snapshot_download(record["repo_id"], revision=record["revision"],
                                   allow_patterns=list(record["files"]))
    source = Path(source).resolve(strict=True)
    if output.exists():
        raise FileExistsError(f"Use a new native checkpoint directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "artifact"
        weights = stage / "weights"
        weights.mkdir(parents=True)
        for name, spec in record["files"].items():
            path = (source / name).resolve(strict=True)
            target = (weights if name.endswith(".safetensors") or name in {
                "config.json", "model.safetensors.index.json"} else stage) / name
            # Shards in the pinned upstream cache are immutable. Hard links on
            # the same filesystem leave the new directory independent of its path.
            if name.endswith(".safetensors"):
                try:
                    os.link(path, target)
                except OSError as exc:
                    if exc.errno not in {errno.EXDEV, errno.EPERM, errno.EOPNOTSUPP}:
                        raise
                    shutil.copyfile(path, target)
            else:
                shutil.copyfile(path, target)
            verify(target, spec)
        config = json.loads((weights / "config.json").read_text())
        config["_hftrainer_weight_layout"] = "upstream_shards_v1"
        (stage / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        (stage / "source_revision.json").write_text(json.dumps(record, indent=2) + "\n")
        write_artifact_config(stage, FAMILIES[family][0])
        write_base_model_card(stage, family, record)
        stage.rename(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=("qwen3_8", "deepseek_v41"))
    parser.add_argument("--source", type=Path, help="Existing copy of the official pinned revision")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(prepare(args.family, args.output, args.source))
