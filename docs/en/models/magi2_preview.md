# MAGI-2 Preview 114B

HFTrainer has a repository-owned Preview denoiser and a T2V-with-audio latent
sampling path. Full reproduction is in progress. The current path accepts
cached text features and produces video and audio latents.

## At a glance

| Component | HFTrainer status |
| :--- | :--- |
| Preview denoiser | Local PyTorch, single rank, 113,934,732,336 parameters at release size |
| Cached-feature fine-tuning | Local rectified-flow trainer, tiny CPU optimizer-step evidence |
| Latent sampling | Local two-stream classifier-free guidance and Flow UniPC |
| Media generation | Pending native text conditioning, codecs, I2V, 1080p refiner and GPU validation |

## Sources

- Official technical overview by Sand.ai. [Scaling Video Generation Models Efficiently](https://sand.ai/blog/magi-2-preview/)
- Official inference reference, pinned to `f68a0f9bbccbea56e0177a9bd912abc3b18ffe61`. [SandAI-org/MAGI-2-preview](https://github.com/SandAI-org/MAGI-2-preview/tree/f68a0f9bbccbea56e0177a9bd912abc3b18ffe61)
- Official checkpoint snapshot, pinned to `2dea51b64db47ee5b4402d36fd90829a0c58913b`. [sand-ai/MAGI-2-preview](https://huggingface.co/sand-ai/MAGI-2-preview/tree/2dea51b64db47ee5b4402d36fd90829a0c58913b)

## Settings and checkpoints

| Setting | Weights | Access | Scope |
| :--- | :--- | :--- | :--- |
| 114B Preview denoiser | Upstream snapshot `preview/` | Public | Strict local import with the EMA router bias. Published tensor schema verified. |
| Preview plus refiner | Upstream snapshot `refiner/` and auxiliary components | Public | Official 1080p workflow. HFTrainer media pipeline pending. |
| HFTrainer processed bundle | Pending | — | Current native export contains the denoiser and its architecture config. |

The upstream distribution includes roughly 307 GB across the denoiser, refiner,
Qwen3.5 text encoder and audio/video codecs. Its documented reference setup uses
eight Hopper GPUs with Python 3.12, CUDA and FFmpeg. The local eager denoiser
does not currently implement head or context parallelism.

## Setup

Install HFTrainer. On a CPU development machine, run the focused checks and
compare all published shard headers using `curl`:

```bash
python -m pip install -e ".[dev]"
OMP_NUM_THREADS=1 python -m pytest -q tests/unit/test_magi2_preview.py
python -m tools.validation.check_magi2_preview_schema
```

The header check fetches the pinned index and at most 64 KiB per shard. It does
not download full tensors.

## Data

The public audio-video demo candidate is
[`ZeyuLing/hftrainer_crema_d_mini`](https://huggingface.co/datasets/ZeyuLing/hftrainer_crema_d_mini/tree/1188c5d5fac3e69ea014831ab4409f729f8eda81).
It has 24 training and 8 validation clips in an actor-disjoint split. Its
license, transformations and checksum records are in [Demo data](demo-data.md).
Native MAGI-2 cache generation and a verified public-data run are pending.

## Train

`Magi2PreviewDenoiserTrainer` consumes clean video latents `[B,C,T,H,W]`, clean
audio latents `[B,L,C]`, and cached prompt embeddings `[B,N,C]` with optional
`text_lengths`. It uses a shared uniform timestep and separate flow losses for
audio and video. The focused test runs an optimizer step, exports the denoiser,
and reloads it. A public-data launch recipe and resume evidence remain pending.

## Infer

`Magi2PreviewLatentPipeline` takes positive and negative text embeddings and
returns jointly denoised audio and video latents. The published defaults use
100 steps, shift 7, and guidance scales 5 for video and 7 for audio. The
checkpoint-only CLI for prompt-to-media inference is pending.

## Evidence and loss

| Check | Result |
| :--- | :--- |
| Published Preview schema | All 1,371 tensor keys, shapes and dtypes match across 56 safetensors shards. |
| Tiny CPU exercise | Seed 42, joint forward and backward, finite flow loss, optimizer update, and identical outputs after strict shard reload. |
| Tiny latent sampling | Seed 42, four steps, finite output and identical outputs on repeat. |
| Flow UniPC against pinned source | Sigma and timestep schedules are identical across 1, 2, 4, 5, 25 and 100 steps with shifts 5 and 7. Maximum FP32 per-step absolute difference was `3.58e-7` with fixed velocity inputs. |

The schema check records index SHA-256
`1ae1259f181e33df1237331a57d7372487b5623757d280918c145f1d7420177c`.
Full-weight output comparison, held-out metrics and real-data loss traces are
pending.

## Demos

HFTrainer media is pending. The upstream repository includes official demo
inputs for T2V and I2V. [Pinned demo inputs](https://github.com/SandAI-org/MAGI-2-preview/blob/f68a0f9bbccbea56e0177a9bd912abc3b18ffe61/assets/demo_samples.json)

## Limitations

This record covers the 114B Preview release. The current verification covers
the tensor schema, small-model execution and scheduler arithmetic. Full release
requires native text/codec and refiner execution, full-weight comparisons and a
processed checkpoint with a tested public-data recipe. The upstream repository
publishes its inference code under Apache 2.0.

## Citation

```bibtex
@misc{sandai2026magi2preview,
  author = {{Sand.ai}},
  title = {{MAGI-2 Preview}: Scaling Video Generation Models Efficiently},
  year = {2026},
  url = {https://sand.ai/blog/magi-2-preview/}
}
```
