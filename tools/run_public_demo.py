"""Download pinned checkpoint/data, prepare features, and run a public training recipe."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK_DATA = {
    "edenlive": "crema_d_mini",
    "vit": "beans",
    "llama": "wikitext2",
    "qwen3_8": "wikitext2",
    "deepseek_v41": "wikitext2",
    "sd15": "smithsonian_butterflies",
    "dmd": "smithsonian_butterflies",
    "stylegan2": "smithsonian_butterflies",
    "wan": "crema_d_mini",
    "ltx_video": "crema_d_mini",
    "minimax_h3": "crema_d_mini",
    "magi2_preview": "crema_d_mini",
}


def download_dataset(name):
    from huggingface_hub import snapshot_download

    record = json.loads((ROOT / "configs/public_data/datasets.json").read_text())[name]
    path = ROOT / record["local_dir"]

    def verified():
        manifest = path / "SHA256SUMS.json"
        if (
            not manifest.is_file()
            or hashlib.sha256(manifest.read_bytes()).hexdigest()
            != record["manifest_sha256"]
        ):
            return False
        for relative, expected in json.loads(manifest.read_text()).items():
            target = (path / relative).resolve()
            if not target.is_relative_to(path.resolve()):
                raise ValueError(f"Invalid dataset manifest path: {relative}")
            if (
                not target.is_file()
                or hashlib.sha256(target.read_bytes()).hexdigest() != expected
            ):
                return False
        return True

    if not verified():
        snapshot_download(
            record["repo_id"],
            repo_type="dataset",
            revision=record["revision"],
            local_dir=path,
            force_download=path.exists(),
        )
    if not verified():
        raise ValueError(f"Dataset integrity check failed: {name}")
    return path


def prepare_video_features(model, checkpoint, data):
    cache = data / ".cache"
    cache.mkdir(exist_ok=True)
    rows = [
        json.loads(line) for line in (data / "manifest.jsonl").read_text().splitlines()
    ]
    for row in rows:
        row["video"] = str(data / row["video"])
    manifest = cache / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    if model == "minimax_h3":
        output = cache / "h3"
        if (
            not (output / "train.jsonl").is_file()
            or not (output / "validation.jsonl").is_file()
        ):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "tools.validation.preprocess_h3",
                    "--model-root",
                    str(checkpoint),
                    "--manifest",
                    str(manifest),
                    "--output",
                    str(output),
                    "--size",
                    "128",
                    "--frames",
                    "56",
                ],
                check=True,
            )
    else:
        output = cache / "ltx/train"
        marker = output / ".hftrainer_complete"
        if not marker.exists():
            manifest = cache / "train.jsonl"
            manifest.write_text(
                "".join(
                    json.dumps({"video": r["video"], "caption": r["caption"]}) + "\n"
                    for r in rows
                    if r["split"] == "train"
                )
            )
            config = json.loads((checkpoint / "ltx_video_bundle.json").read_text())[
                "model"
            ]
            args = []
            for flag, key in [
                ("model", "transformer"),
                ("text-encoder", "text_encoder"),
                ("video-vae", "video_vae"),
                ("audio-vae", "audio_vae"),
            ]:
                args.extend([f"--{flag}-path", str(checkpoint / config[f"{key}_path"])])
            subprocess.run(
                [
                    sys.executable,
                    "tools/preprocess_ltx_video.py",
                    str(manifest),
                    "--resolution-buckets",
                    "256x256x49",
                    *args,
                    "--output-dir",
                    str(output),
                ],
                check=True,
            )
            marker.touch()


def prepare_edenlive_base():
    from huggingface_hub import snapshot_download
    from hftrainer.models.edenlive.checkpoint import official_manifest
    from tools.validation.export_edenlive import export

    revision = "4efc2c4c33af7863f6048e36c2bceb2c30bfae97"
    output = ROOT / "checkpoints/hftrainer/edenlive" / revision
    if not output.exists():
        upstream = snapshot_download("VAST-AI/EdenLive", revision=revision,
                                     allow_patterns=list(official_manifest()))
        export(upstream, output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=TASK_DATA)
    parser.add_argument(
        "--checkpoint", type=Path, help="Reuse a complete local native checkpoint"
    )
    parser.add_argument("--work-dir", help="Override training output directory")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--mode", choices=("full", "lora", "vision", "full-offload", "vision-offload"),
                        help="Training recipe for Qwen3.8 and DeepSeek V4.1 (default: full)")
    args = parser.parse_args()
    os.chdir(ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    native_lm = args.model in {"qwen3_8", "deepseek_v41"}
    if args.mode and not native_lm:
        parser.error("--mode applies to qwen3_8 and deepseek_v41")
    if args.mode in {"full-offload", "vision-offload"} and args.model != "deepseek_v41":
        parser.error("Disk-backed full training requires deepseek_v41")
    data = download_dataset("beans" if args.mode in {"vision", "vision-offload"} else TASK_DATA[args.model])
    releases = json.loads((ROOT / "configs/pretrained/checkpoints.json").read_text())

    if args.checkpoint:
        checkpoint = args.checkpoint.expanduser().resolve(strict=True)
    elif native_lm and args.model not in releases:
        from tools.prepare_pretrained_lm import prepare
        source = json.loads((ROOT / f"configs/pretrained/sources/{args.model}.json").read_text())
        checkpoint = ROOT / "checkpoints/hftrainer" / args.model / source["revision"]
        if not checkpoint.exists():
            prepare(args.model, checkpoint)
        elif json.loads((checkpoint / "source_revision.json").read_text()) != source:
            raise ValueError("Cached base checkpoint has a different source revision")
    elif args.model == "edenlive" and args.model not in json.loads(
        (ROOT / "configs/pretrained/checkpoints.json").read_text()
    ):
        checkpoint = prepare_edenlive_base()
    elif args.model == "magi2_preview" and args.model not in json.loads(
        (ROOT / "configs/pretrained/checkpoints.json").read_text()
    ):
        from huggingface_hub import snapshot_download

        from hftrainer.models.magi2_preview.checkpoint import OFFICIAL_WEIGHTS_REVISION
        from hftrainer.models.magi2_preview.media_bundle import Magi2PreviewMediaBundle

        checkpoint = ROOT / "checkpoints/hftrainer/magi2_preview" / OFFICIAL_WEIGHTS_REVISION
        if not checkpoint.exists():
            upstream = snapshot_download("sand-ai/MAGI-2-preview", revision=OFFICIAL_WEIGHTS_REVISION)
            Magi2PreviewMediaBundle.from_upstream(upstream).save_pretrained(checkpoint)
    else:
        from huggingface_hub import snapshot_download

        record = releases[args.model]
        checkpoint = Path(
            snapshot_download(
                record["repo_id"],
                revision=record["revision"],
                local_dir=ROOT / record["local_dir"],
            )
        ).resolve()
    if args.model == "edenlive":
        from tools.validation.edenlive_public import prepare
        prepare(checkpoint, data, data / ".cache/edenlive")
    if args.model in {"minimax_h3", "ltx_video"}:
        prepare_video_features(args.model, checkpoint, data)
    if not args.prepare_only:
        recipe = (f"configs/{args.model}/train_{args.mode}.py" if args.mode in {"lora", "vision"}
                  else f"configs/public_data/{args.model}.py")
        if args.mode == "full-offload":
            recipe = "configs/deepseek_v41/train_offload.py"
        elif args.model == "deepseek_v41" and args.mode in {"vision", "vision-offload"}:
            recipe = "configs/deepseek_v41/train_vision_offload.py"
        command = [
            sys.executable,
            "tools/train.py",
            recipe,
        ]
        if args.work_dir:
            command.extend(["--work-dir", args.work_dir])
        env = dict(os.environ, HFTRAINER_CHECKPOINT=str(checkpoint))
        if args.model == "deepseek_v41" and args.mode != "lora":
            work_names = {"vision": "deepseek_v41_vision_offload", "vision-offload": "deepseek_v41_vision_offload",
                          "full-offload": "deepseek_v41_full_offload"}
            output_dir = Path(args.work_dir or f"work_dirs/public_data/{work_names.get(args.mode, args.model)}")
            env.setdefault("HFTRAINER_BANK_SCRATCH", str((output_dir / "scratch").resolve()))
        subprocess.run(
            command,
            env=env,
            check=True,
        )


if __name__ == "__main__":
    main()
