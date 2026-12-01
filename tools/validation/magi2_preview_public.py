"""Train the Preview output heads on pinned CREMA-D audio-video clips."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file

from hftrainer.models.magi2_preview.checkpoint import OFFICIAL_WEIGHTS_REVISION
from hftrainer.models.magi2_preview.media_bundle import Magi2PreviewMediaBundle
from hftrainer.trainers.magi2_preview import Magi2PreviewDenoiserTrainer
from tools.run_public_demo import ROOT, download_dataset


def read_clip(path, height=64, width=64, frames=17):
    import av

    with av.open(str(path)) as reader:
        stream = reader.streams.video[0]
        timestamps, raw_frames = [], []
        for frame in reader.decode(stream):
            if frame.pts is None:
                continue
            timestamps.append(float(frame.pts * frame.time_base))
            raw_frames.append(frame.to_image())
            if timestamps[-1] - timestamps[0] >= (frames - 1) / 12.5:
                break
    if len(raw_frames) < 2 or timestamps[-1] - timestamps[0] < (frames - 1) / 12.5:
        raise ValueError(f"Cannot extract {frames} aligned video frames from {path}")
    sample_times = np.arange(frames) / 12.5 + timestamps[0]
    indices = np.searchsorted(timestamps, sample_times).clip(0, len(raw_frames) - 1)
    pixels = np.stack([
        np.asarray(raw_frames[index].resize((width, height), Image.Resampling.LANCZOS))
        for index in indices
    ])
    video = torch.from_numpy(pixels).permute(3, 0, 1, 2)[None].float().div(127.5).sub(1)

    with av.open(str(path)) as reader:
        audio = []
        resampler = av.AudioResampler(format="fltp", layout="stereo", rate=51200)
        for frame in reader.decode(audio=0):
            audio.extend(out.to_ndarray() for out in resampler.resample(frame))
        audio.extend(out.to_ndarray() for out in resampler.resample(None))
    samples = (frames - 1) * 51200 * 2 // 25
    if not audio or sum(frame.shape[1] for frame in audio) < samples:
        raise ValueError(f"Cannot extract aligned audio from {path}")
    waveform = torch.from_numpy(np.concatenate(audio, axis=1)[:, :samples].copy())[None]
    return video, waveform


def public_split(root, split):
    manifest = root / "manifest.jsonl"
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["split"] == split:
            yield (root / row["video"]).resolve(), row["caption"]


@torch.no_grad()
def prepare(bundle, root, cache, device):
    bundle.text_encoder.to(device)
    bundle.video_encoder.to(device)
    bundle.audio_codec.to(device)
    result = {}
    try:
        for split in ("train", "validation"):
            result[split] = []
            for number, (path, prompt) in enumerate(public_split(root, split)):
                video, audio = read_clip(path)
                cache_file = cache / f"{split}-{number:03d}.safetensors"
                features = {
                    "video_latents": bundle.encode_reference(video.to(device)).float().cpu().contiguous(),
                    "audio_latents": bundle.audio_codec.encode(audio.to(device)).transpose(1, 2).float().cpu().contiguous(),
                    "prompt_embeds": bundle.encode_prompt(prompt, device=device)[None].cpu().contiguous(),
                }
                if any(not torch.isfinite(value).all() for value in features.values()):
                    raise ValueError(f"Non-finite native features for {path}")
                save_file(features, str(cache_file))
                result[split].append(cache_file.name)
    finally:
        bundle.text_encoder.to("cpu")
        bundle.video_encoder.to("cpu")
        bundle.audio_codec.to("cpu")
    return result


def load_public_data(path):
    if path is None:
        return download_dataset("crema_d_mini")
    data = Path(path).resolve()
    record = json.loads((ROOT / "configs/public_data/datasets.json").read_text())["crema_d_mini"]
    manifest = data / "SHA256SUMS.json"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != record["manifest_sha256"]:
        raise ValueError("CREMA-D manifest differs from the pinned revision")
    for name, digest in json.loads(manifest.read_text()).items():
        target = (data / name).resolve()
        if not target.is_relative_to(data) or hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Invalid CREMA-D file {name}")
    return data


def train_public(*, model, data, work_dir, steps, resume=False, out_model=None, lr=1e-5, seed=42):
    import os

    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("MAGI-2 places layers over all visible GPUs in one process. Launch with plain Python.")
    if steps <= 0 or not torch.cuda.is_available():
        raise ValueError("Positive step count and visible CUDA devices are required")
    torch.manual_seed(seed)
    devices = [torch.device(f"cuda:{index}") for index in range(torch.cuda.device_count())]
    root = Path(work_dir)
    root.mkdir(parents=True, exist_ok=True)
    model_path = Path(model).resolve()
    identity = {
        "model": str(model_path),
        "text_conditioning": "qwen35.hidden_states[-3]",
        "upstream_revision": OFFICIAL_WEIGHTS_REVISION,
        "config_hash": hashlib.sha256((model_path / "config.json").read_bytes()).hexdigest(),
    }
    bundle = Magi2PreviewMediaBundle.from_pretrained(model_path)
    data = load_public_data(data)
    cache = root / "features"
    cache.mkdir(exist_ok=True)
    manifest = cache / "manifest.json"
    if manifest.is_file():
        record = json.loads(manifest.read_text())
        if record["identity"] != identity:
            raise ValueError("Cached MAGI-2 features were created with a different checkpoint")
        splits = record["splits"]
    else:
        splits = prepare(bundle, data, cache, devices[0])
        manifest.write_text(json.dumps({"identity": identity, "splits": splits}, indent=2))
    if not all(splits[split] for split in ("train", "validation")):
        raise ValueError("The public train and validation splits must be nonempty")

    transformer = bundle.transformer
    transformer.place_layers(devices)
    bundle.requires_grad_(False)
    transformer.freeze_backbone = True
    head_names = ("final_linear_video", "final_linear_audio")
    heads = torch.nn.ModuleDict({name: getattr(transformer.post_adapter, name) for name in head_names})
    heads.requires_grad_(True)
    optimizer = torch.optim.AdamW(heads.parameters(), lr=lr)
    trainer = Magi2PreviewDenoiserTrainer(bundle)
    state_file = root / "training_state.pt"
    start = 0
    if resume:
        state = torch.load(state_file, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError("Resume checkpoint identity differs from the base media bundle")
        heads.load_state_dict(state["heads"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        start = state["step"]
        if steps < start:
            raise ValueError(f"Requested {steps} steps but checkpoint already contains {start}")
    elif state_file.exists():
        raise FileExistsError(f"Training state already exists. Use --resume with {root}.")

    with (root / "train_metrics.jsonl").open("a") as metrics:
        for step in range(start, steps):
            batch = load_file(str(cache / splits["train"][step % len(splits["train"])]))
            optimizer.zero_grad(set_to_none=True)
            result = trainer.train_step(batch)
            if not torch.isfinite(result["loss"]):
                raise RuntimeError(f"Training loss is non-finite at step {step + 1}")
            result["loss"].backward()
            optimizer.step()
            record = {"step": step + 1, **{key: float(value.detach()) for key, value in result.items()}}
            metrics.write(json.dumps(record) + "\n")
            metrics.flush()
            print(json.dumps(record), flush=True)
            staged = state_file.with_suffix(".tmp")
            torch.save({
                "identity": identity, "step": step + 1, "heads": heads.state_dict(), "optimizer": optimizer.state_dict(),
                "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
            }, staged)
            staged.replace(state_file)

    items = [trainer.val_step(load_file(str(cache / file))) for file in splits["validation"]]
    summary = {key: float(torch.stack([item[key] for item in items]).mean()) for key in items[0]}
    (root / "validation.json").write_text(json.dumps({"steps": steps, **summary}, indent=2))
    print(json.dumps({"held_out": summary}), flush=True)
    if out_model:
        bundle.save_pretrained(out_model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local native media bundle")
    parser.add_argument("--data", help="Directory containing the pinned CREMA-D snapshot")
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--out-model", help="Export the full finetuned media bundle after validation")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    train_public(**vars(args))


if __name__ == "__main__":
    main()
