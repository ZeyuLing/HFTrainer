# MAGI-2 Preview 114B

HFTrainer implements text- and first-frame-conditioned generation of synchronized
video and audio. The released weights passed native conversion and strict reload. A two-H200 run generated a synchronized MP4 and updated both output heads on real clips. Official output equivalence remains under evaluation.

## At a glance

| Component | Implementation and verification |
| :--- | :--- |
| Preview denoiser | 113,934,732,336 parameters. The loader validates published tensor names, shapes and dtypes. One process can distribute contiguous layer groups over visible GPUs. |
| Text conditioning | Native Qwen3.5 tokenizer and encoder. Preview consumes the hidden state before the final two blocks. |
| Media generation | Flow UniPC, Wan reference encoder, Turbo video decoder, Stable Audio codec and a 1080p refiner. Full-weight media comparison is pending. |
| Fine-tuning | Experimental rectified-flow objective on cached paired audio/video features. The CREMA-D recipe updates both output heads with the backbone frozen. |

## Sources

- Official technical overview by Sand.ai. [Scaling Video Generation Models Efficiently](https://sand.ai/blog/magi-2-preview/)
- Official inference reference, pinned to `f68a0f9bbccbea56e0177a9bd912abc3b18ffe61`. [SandAI-org/MAGI-2-preview](https://github.com/SandAI-org/MAGI-2-preview/tree/f68a0f9bbccbea56e0177a9bd912abc3b18ffe61)
- Official checkpoint snapshot, pinned to `2dea51b64db47ee5b4402d36fd90829a0c58913b`. [sand-ai/MAGI-2-preview](https://huggingface.co/sand-ai/MAGI-2-preview/tree/2dea51b64db47ee5b4402d36fd90829a0c58913b)

## Settings and checkpoints

| Setting | Weights | Access | Scope |
| :--- | :--- | :--- | :--- |
| 114B Preview denoiser | Upstream snapshot `preview/` | Public | Strict local import with the EMA router bias. Published tensor schema verified. |
| Preview plus refiner | Upstream snapshot `refiner/` and auxiliary components | Public | Native 1080p refiner, verified against all three published shard headers. |
| HFTrainer processed bundle | Local conversion | Private Hub revision pending | The full denoiser, text encoder, tokenizer, audio/video codecs and refiner reloaded from the converted directory. |

The upstream distribution includes roughly 307 GB across the denoiser, refiner,
Qwen3.5 text encoder and audio/video codecs. Its documented reference setup uses
eight Hopper GPUs with Python 3.12, CUDA and FFmpeg. The local eager denoiser
does not currently implement head or context parallelism.

## Setup

Install HFTrainer. On a CPU development machine, run the focused checks and
compare all published shard headers using `curl`:

```bash
python -m pip install -e ".[dev,magi2-preview]"
OMP_NUM_THREADS=1 python -m pytest -q tests/unit/test_magi2_preview.py
python -m tools.validation.check_magi2_preview_schema
python -m tools.validation.check_magi2_preview_schema --component refiner
```

The header check fetches the pinned index and at most 64 KiB per shard. It does
not download full tensors.

## Data

The training and validation clips come from
[`ZeyuLing/hftrainer_crema_d_mini`](https://huggingface.co/datasets/ZeyuLing/hftrainer_crema_d_mini/tree/1188c5d5fac3e69ea014831ab4409f729f8eda81).
It has 24 training and 8 validation clips in an actor-disjoint split. Its
license, transformations and checksum records are in [Demo data](demo-data.md).
The public training tool verifies the pinned checksums, samples 17 video frames at 12.5 fps and prepares matching stereo audio at 51.2 kHz. It caches both latent streams and the caption features.

## Train

`Magi2PreviewDenoiserTrainer` consumes clean video latents `[B,C,T,H,W]`, clean
audio latents `[B,L,C]`, and cached prompt embeddings `[B,N,C]` with optional
`text_lengths`. It uses a shared uniform timestep and separate flow losses for
audio and video. The public recipe downloads the pinned upstream weights, converts them once, and verifies CREMA-D. Allow space for both the upstream snapshot and the processed bundle (roughly 615 GB combined). The measured run used PyTorch 2.8.0+cu128 and two H200 GPUs visible to one process.

```bash
python -m tools.run_public_demo magi2_preview --work-dir work_dirs/magi2-public
```

To reuse an existing processed checkpoint, add `--checkpoint weights/magi2-native`.
For an interrupted run, point the training entry at the same checkpoint and work directory:

```bash
HFTRAINER_CHECKPOINT=weights/magi2-native python tools/train.py configs/public_data/magi2_preview.py --work-dir work_dirs/magi2-public --auto-resume
```

The runner writes `training_state.pt` (both heads, AdamW and random-generator state), `train_metrics.jsonl`, and `validation.json`. Use `--cfg-options export_directory=weights/magi2-tuned` on the training entry to export a complete fine-tuned bundle. [Public training configuration](https://github.com/ZeyuLing/HFTrainer/blob/main/configs/public_data/magi2_preview.py)

## Infer

`Magi2PreviewLatentPipeline` takes positive and negative text embeddings and
returns jointly denoised audio and video latents. The published defaults use
100 steps, shift 7, and guidance scales 5 for video and 7 for audio. Run the checkpoint-only media CLI with a converted bundle:

```bash
python -m tools.infer --model weights/magi2-native --device cuda --prompt "A person speaks with a sad expression." --seed 42 --output outputs/magi2.mp4
```

Use `--first-frame image.png` to condition on an image. The base preset uses
256 × 448. Use `--height 1088 --width 1920` for the released refiner grid.

## Evidence and loss

| Check | Result |
| :--- | :--- |
| Published Preview schema | All 1,371 tensor keys, shapes and dtypes match across 56 safetensors shards. |
| Published refiner schema | All 281 keys, shapes and dtypes match across three shards (6,720,075,264 parameters). |
| Tiny CPU exercise | Seed 42, joint forward and backward, finite flow loss, optimizer update, and identical outputs after strict shard reload. |
| Tiny latent sampling | Seed 42, four steps, finite output and identical outputs on repeat. |
| Flow UniPC against pinned source | Sigma and timestep schedules are identical across 1, 2, 4, 5, 25 and 100 steps with shifts 5 and 7. Maximum FP32 per-step absolute difference was `3.58e-7` with fixed velocity inputs. |

The schema check records index SHA-256
`1ae1259f181e33df1237331a57d7372487b5623757d280918c145f1d7420177c`.
The full upstream snapshot contains 89 files (306,721,986,476 bytes). The native bundle strictly reloaded all components, including 113,934,732,336 denoiser parameters.

The measured CREMA-D run used 64 × 64 frames resized from the full image, 17 frames per clip, seed 42 and AdamW at `1e-5`. The process saved after step 5 and resumed at step 6. Validation used all eight held-out clips with fixed noise and timesteps. Both heads reached Adam step 20 and changed relative to their base weights. A separate invocation of `tools/train.py` resumed from that state, took step 21, and measured held-out loss 2.833655.

| Saved step | Total validation loss | Video | Audio |
| ---: | ---: | ---: | ---: |
| 5 | 2.844104 | 1.001393 | 1.842711 |
| 20 | 2.836792 | 1.000812 | 1.835981 |

![All 20 training steps, with total, audio and video loss](evidence/public_data/magi2_preview_loss.png)

[Per-step measurements, held-out evaluation, head updates and checkpoint digests](evidence/public_data/magi2_preview.json)

## Demos

![First, middle and final frame from the 100-step base-checkpoint video](evidence/public_data/magi2_preview_poster.jpg)

[Play the 100-step sample with audio](evidence/public_data/magi2_preview_demo.mp4). The unmodified processed base generated 125 frames at 448 × 256 and stereo audio at 44.1 kHz, using seed 42, 100 UniPC steps and the following prompt.

> A medium shot of a woman in a light blue shirt standing in a sunlit room. She looks at the camera and says hello in a clear, warm voice. Daylight illuminates her face. The camera remains still.

The base checkpoint generated a 10-second, 448 × 256 diagnostic clip at 12.5 fps with stereo AAC at 44.1 kHz. The four-step sample with seed 42 and prompt “A person speaks with a sad expression.” was very dark (mean decoded RGB value 3.6/255). [Official demo inputs](https://github.com/SandAI-org/MAGI-2-preview/blob/f68a0f9bbccbea56e0177a9bd912abc3b18ffe61/assets/demo_samples.json)

## Limitations

Twenty output-head updates establish that training, checkpointing and validation execute on the public split. Convergence, prompt fidelity, official full-weight numerical parity, and 1080p refiner output quality remain unverified. The upstream inference code carries an Apache 2.0 license. See the data card for the separate restrictions on CREMA-D.

## Citation

```bibtex
@misc{sandai2026magi2preview,
  author = {{Sand.ai}},
  title = {{MAGI-2 Preview}: Scaling Video Generation Models Efficiently},
  year = {2026},
  url = {https://sand.ai/blog/magi-2-preview/}
}
```
