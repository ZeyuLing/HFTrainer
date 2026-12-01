# MAGI-2 Preview 114B

HFTrainer implements text- and first-frame-conditioned generation of synchronized
video and audio. The released weights passed native conversion and strict reload. Two H200s ran text-to-video, first-frame-conditioned generation, the 1080p refiner and training of both output heads on CREMA-D. Four-step and 100-step samples were compared with independent upstream runs.

## At a glance

| Component | Implementation and verification |
| :--- | :--- |
| Preview denoiser | 113,934,732,336 parameters. The loader validates published tensor names, shapes and dtypes. One process can distribute contiguous layer groups over visible GPUs. |
| Text conditioning | Native Qwen3.5 tokenizer and encoder. Preview consumes the hidden state before the final two blocks. |
| Media generation | Flow UniPC, Wan reference encoder, Turbo video decoder, Stable Audio codec and a 1080p refiner. Full-weight 272p comparison and 1080p output decoding completed. |
| Fine-tuning | Experimental rectified-flow objective on cached paired audio/video features. The CREMA-D recipe updates both output heads with the backbone frozen. |

## Sources

- Official technical overview by Sand.ai. [Scaling Video Generation Models Efficiently](https://sand.ai/blog/magi-2-preview/)
- Official inference reference, pinned to `f68a0f9bbccbea56e0177a9bd912abc3b18ffe61`. [SandAI-org/MAGI-2-preview](https://github.com/SandAI-org/MAGI-2-preview/tree/f68a0f9bbccbea56e0177a9bd912abc3b18ffe61)
- Official checkpoint snapshot, pinned to `2dea51b64db47ee5b4402d36fd90829a0c58913b`. [sand-ai/MAGI-2-preview](https://huggingface.co/sand-ai/MAGI-2-preview/tree/2dea51b64db47ee5b4402d36fd90829a0c58913b)

## Settings and checkpoints

| Setting | Weights | Access | Scope |
| :--- | :--- | :--- | :--- |
| 114B Preview denoiser | Upstream snapshot `preview/` | Public | Strict local import with the EMA router bias. Published tensor schema verified. |
| Preview plus refiner | Upstream snapshot `refiner/` and auxiliary components | Public | All three shards loaded. The 1080p run decoded 249 frames at 1920 × 1088 and 25 fps. |
| HFTrainer processed bundle | [ZeyuLing/hftrainer_magi2_preview](https://huggingface.co/ZeyuLing/hftrainer_magi2_preview/tree/3d7bf9b069407ee5e1d817b196e647c046dbfa3f) | Public, revision `3d7bf9b069407ee5e1d817b196e647c046dbfa3f` | The full denoiser, text encoder, tokenizer, audio/video codecs and refiner reloaded from the converted directory. |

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
audio and video. The public recipe downloads the pinned HFTrainer base checkpoint and verifies CREMA-D. Allow about 307 GB for the checkpoint, plus space for feature caches and training outputs. The measured run used PyTorch 2.8.0+cu128 and two H200 GPUs visible to one process.

```bash
python tools/run_public_demo.py magi2_preview --work-dir work_dirs/magi2-public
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
100 steps, shift 7, and guidance scales 5 for video and 7 for audio. Run the checkpoint-only media CLI with the public base model. A complete local model directory is also supported.

```bash
python tools/infer.py --model ZeyuLing/hftrainer_magi2_preview --revision 3d7bf9b069407ee5e1d817b196e647c046dbfa3f --device cuda --prompt "A person speaks with a sad expression." --seed 42 --output outputs/magi2.mp4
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

The 20-step heads were exported into a complete 141-file media checkpoint (306,721,970,420 bytes). Both head tensors reloaded exactly from that directory. The native tokenizer matches all 32 CREMA-D captions and all 429 token IDs of the default negative prompt. On the same IDs, the positive and negative CPU text features have cosine similarity 0.99991 and 0.99987 against the independent Qwen reference.

The diagnostic prompt was “A person speaks with a sad expression.” Both pipelines used the same base checkpoint, 4 steps, seed 42 and the default guidance. Both produced dark videos. Each row compares the given native implementation with the same official output.

| Native tokenizer | Video latent cosine | Audio latent cosine | Decoded video PSNR | Decoded waveform cosine | Waveform RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before fix | 0.998771 | 0.820816 | 48.85 dB | 0.2204 | 0.01366 |
| Released fix | 0.999485 | 0.992532 | 51.54 dB | 0.1366 | 0.00431 |

After the fix, decoded RGB differed by 0.255 on average on the 0–255 scale. Raw audio latents moved closer to the reference, and the decoded waveform retained low sample-wise correlation. As a control, the native and upstream audio decoders received the same official audio latent on CPU. All 1,024,000 FP32 waveform values matched exactly before resampling and encoding.

A second independent run used the default eight-way context and expert parallelism on eight H200s. The four-step row uses the diagnostic prompt above. The 100-step row uses the daylight portrait prompt in Demos and the original daylight portrait clip linked there.

| Steps | Video latent cosine | Audio latent cosine | Decoded video PSNR | Decoded waveform cosine | Waveform RMSE |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 0.999355 | 0.984070 | 50.61 dB | 0.1068 | 0.00761 |
| 100 | 0.975394 | 0.995727 | 27.15 dB | 0.9895 | 0.00556 |

![First, middle and final frames of the same 100-step clip, with the official eight-GPU output above the HFTrainer two-GPU output](evidence/public_data/magi2_preview_100step_comparison.jpg)

Changing only upstream parallelism from four to eight on the diagnostic prompt gave 50.92 dB video PSNR, 0.98209 audio latent cosine and 0.1097 decoded waveform cosine between the two official runs. The native and eight-GPU runs drew identical initial noise in both modalities (SHA-256). Replaying the four official per-step velocity tensors through the native scheduler reproduced the final latents within 4.77e-7 maximum absolute error.

The independent reference used the pinned upstream repository in its official image on four H200s, with context and expert parallelism both set to four. To reproduce the comparison, run each capture in its own environment. The default upstream configuration uses eight processes. For four processes, set `engine_config.cp_size` and `engine_config.ep_size` to 4 in a copy of the upstream configuration and pass it using `--config`.

```bash
python -m tools.validation.magi2_preview_parity native --model weights/magi2-native --output-dir outputs/magi2-native
torchrun --standalone --nproc-per-node=8 tools/validation/magi2_preview_parity.py reference --source /path/to/MAGI-2-preview --model weights/magi2-upstream --output-dir outputs/magi2-official
python -m tools.validation.magi2_preview_parity compare --native outputs/magi2-native --reference outputs/magi2-official
```

[Reference settings, latent and decoded measurements, tokenizer verification, and tuned reload](evidence/public_data/magi2_preview_reference.json)

## Demos

<video controls preload="metadata" width="896" style="max-width: 100%; height: auto;" src="https://huggingface.co/ZeyuLing/hftrainer_magi2_preview/resolve/771400b5aeb12132b0c23d84e2051a3f2871407a/demo/hftrainer_workshop.mp4"></video>

[Open the HFTrainer workshop MP4](https://huggingface.co/ZeyuLing/hftrainer_magi2_preview/resolve/771400b5aeb12132b0c23d84e2051a3f2871407a/demo/hftrainer_workshop.mp4) · [Full generation prompt](https://huggingface.co/ZeyuLing/hftrainer_magi2_preview/resolve/771400b5aeb12132b0c23d84e2051a3f2871407a/demo/hftrainer_workshop_prompt.txt)

The public base checkpoint generated this 10-second workshop sample at 896 × 512 with 125 frames and 44.1 kHz stereo audio. It used seed 42 and 100 UniPC steps on two H200s. The robot, moving miniature train, sign reading “HFTrainer,” and the line “Welcome to HFTrainer” are generated. The sample cuts to the sign close-up, although the prompt requests one continuous shot.

The [original 100-step portrait MP4](https://huggingface.co/ZeyuLing/hftrainer_magi2_preview/resolve/771400b5aeb12132b0c23d84e2051a3f2871407a/demo/magi2_preview.mp4) is the clip used in the official comparison. It is 448 × 256 and uses seed 42 and the following prompt.

> A medium shot of a woman in a light blue shirt standing in a sunlit room. She looks at the camera and says hello in a clear, warm voice. Daylight illuminates her face. The camera remains still.

A separate 100-step first-frame-conditioned run used a held-out CREMA-D frame and generated 125 frames with stereo audio. The high-resolution run used 4 base steps and 5 refiner steps. Its H.264 stream decoded to 249 frames at 1920 × 1088 and 25 fps (9.96 s), with a 10-second 44.1 kHz stereo AAC track. Both used the earlier tokenizer. The four-step high-resolution sample was dark (mean RGB 16.56/255). [Official demo inputs](https://github.com/SandAI-org/MAGI-2-preview/blob/f68a0f9bbccbea56e0177a9bd912abc3b18ffe61/assets/demo_samples.json)

## Limitations

Twenty output-head updates establish that training, checkpointing and validation execute on the public split. The eight-GPU comparison covers two prompts with one seed and one clip per setting. Waveform agreement varied by prompt and sampling length. Refiner quality and training convergence require separate evaluation. The upstream inference code carries an Apache 2.0 license. See the data card for the separate restrictions on CREMA-D.

## Citation

```bibtex
@misc{sandai2026magi2preview,
  author = {{Sand.ai}},
  title = {{MAGI-2 Preview}: Scaling Video Generation Models Efficiently},
  year = {2026},
  url = {https://sand.ai/blog/magi-2-preview/}
}
```
