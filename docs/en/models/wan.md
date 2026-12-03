# Wan training and inference

HFTrainer loads the original Wan weights and builds the tokenizer, frozen encoders, VAE, denoiser and task conditions locally. The same release selector drives training and inference. The pinned revisions and exact filenames are in the [release catalog](https://github.com/ZeyuLing/HFTrainer/blob/main/hftrainer/models/wan/releases.py).

| Release selector (`WAN_RELEASE`) | Task inputs in addition to the prompt |
| --- | --- |
| `Wan2.1-T2V-1.3B`, `Wan2.1-T2V-14B` | Text. The 14B checkpoint also supports T2I with `num_frames=1` and PNG output. |
| `Wan2.1-I2V-14B-480P`, `Wan2.1-I2V-14B-720P` | `input_image` |
| `Wan2.1-FLF2V-14B-720P` | `input_image`, `end_image` |
| `VACE-Wan2.1-1.3B-Preview`, `Wan2.1-VACE-1.3B`, `Wan2.1-VACE-14B` | Any combination of `vace_video`, `vace_video_mask` and `vace_reference_image`. References accept one image or a list. White mask pixels select the region to edit. |
| `Wan2.2-T2V-A14B`, `Wan2.2-I2V-A14B` | Text or `input_image`, respectively. Both experts load, and training and sampling route by noise level. |
| `Wan2.2-TI2V-5B` | Optional `input_image`. The 48-channel VAE uses 16× spatial compression. |
| `Wan2.2-S2V-14B` | `input_image`, `input_audio`, optional `s2v_pose_video`. The output contains the driven frames and source audio. |
| `Wan2.2-Animate-14B` | `input_image`, aligned `animate_pose_video` and `animate_face_video`. For replacement add `animate_inpaint_video` and `animate_mask_video`. Set `WAN_RELIGHTING=1` to merge the official replacement LoRA before training or sampling. |
| `Wan2.2-Animate-2-14B`, `Wan2.2-Animate-2-14B-Distilled` | `animate2_reference_image`, `animate2_reference_video`, optional `animate2_prompt_ref`. The distilled preset uses ten Euler steps and guidance 1. |
| `Wan-Dancer-14B-Global`, `Wan-Dancer-14B-Local` | `wantodance_reference_image` and `wantodance_music_path`. Global plans keyframes. For local refinement pass the global video as `wantodance_keyframes`. Its frames are placed every fourth frame. Supply a binary `wantodance_keyframes_mask` for custom placement. |

The catalog covers the [Wan-AI public weights](https://huggingface.co/Wan-AI), including separate parameter sets published in the same repository, and the [VACE team's preview](https://huggingface.co/ali-vilab/VACE-Wan2.1-1.3B-Preview). Upstream task references include [Wan2.1](https://github.com/Wan-Video/Wan2.1), [Wan2.2](https://github.com/Wan-Video/Wan2.2), [Animate-2](https://github.com/Wan-Video/Wan-Animate-2) and [Dancer](https://github.com/Wan-Video/Wan-Dancer).

## Train and sample an official checkpoint

```bash
python -m pip install -e '.[wan]'
export WAN_RELEASE=Wan2.1-VACE-1.3B
export WAN_MANIFEST=/datasets/wan/train.jsonl
python tools/train.py configs/wan/official.py --work-dir work_dirs/vace
```

Each JSONL row contains a target `video`, a `prompt` and the task fields above. Media paths resolve relative to the manifest. Use frame-aligned clips at the intended frame rate. A video field also accepts an ordered list of image paths. For I2V and FLF2V training, omitted endpoints come from the target clip. TI2V training selects the text-only or image-conditioned objective according to whether the row supplies an image. The trainer fine-tunes the denoiser and its task adapter with a flow-matching loss. Fine-tuning the distilled model uses the same supervised objective.

```json
{"video":"target.mp4","prompt":"A person walks along a path.","vace_video":"depth.mp4","vace_video_mask":"mask.mp4","vace_reference_image":["subject.png"],"num_frames":17,"height":480,"width":832}
```

For inference, place the same conditions in a JSON object, omitting the target `video`. The CLI resolves media paths relative to this JSON file. For example, with `request.json` beside the media files:

```json
{"prompt":"A person walks along a path.","vace_video":"depth.mp4","vace_reference_image":"subject.png","num_frames":17,"height":480,"width":832}
```

```bash
python tools/infer.py --config configs/wan/official.py --wan-inputs request.json \
  --seed 42 --device cuda --output outputs/vace.mp4

python tools/infer.py --config configs/wan/official.py --wan-inputs request.json \
  --checkpoint work_dirs/vace/checkpoint-iter_1000 --output outputs/vace-tuned.mp4
```

The config downloads the selected original-format assets at their registered revision. Set `WAN_CHECKPOINT` to a local original-format snapshot to run offline. Unique first-party Hub IDs also work with `tools/infer.py --model`. For the shared Animate-2 and Dancer repositories, the Hub ID selects the base and global models respectively. Select the distilled or local weights through `WAN_RELEASE`. A complete tuned export can be reloaded via `--model`:

```bash
python tools/export_model.py --config configs/wan/official.py \
  --checkpoint work_dirs/vace/checkpoint-iter_1000 --output exports/vace
python tools/infer.py --model exports/vace --wan-inputs request.json --output outputs/exported.mp4
```

Use dimensions divisible by 16 (32 for TI2V) and a `4k+1` frame count. S2V reserves the first frame for its reference and returns `4k` driven frames. Dancer global uses framewise VAE encoding, so a request of 149 frames supervises or produces 38 keyframes. Use the local stage to produce the 30 fps video. Euler sampling, resolution and device precision can affect results. Memory must accommodate the frozen encoders and VAE, the selected denoiser (both experts for A14B), and optimizer state during training.

## Published Wan 2.1 T2V 1.3B demo

Text-to-video generation with repository-owned model, trainer and inference code.

**Verified:** 20 real-data training steps, saved checkpoint and native checkpoint-only base inference. **Convergence is not established.**

[All models](index.md) · [Settings](#settings-and-checkpoints) · [Train](#train) · [Infer](#infer) · [Evidence](#evidence-and-loss) · [Demos](#demos)

## At a glance

| Property | Released setting |
| :--- | :--- |
| Model | Wan 2.1 T2V · 1.3B |
| Training | Full transformer; frozen UMT5 and VAE |
| Training input | 128 × 128 × 17 frames; video only |
| Public dataset | [crema_d_mini](https://huggingface.co/datasets/ZeyuLing/hftrainer_crema_d_mini) |
| Runtime | Local HFTrainer implementation; supporting PyTorch/media libraries and model assets remain dependencies |

## Sources

[Original paper / report](https://arxiv.org/abs/2503.20314) · [Original code](https://github.com/Wan-Video/Wan2.1)

The original repository is provenance, not a runtime checkout requirement. [Third-party notices](https://github.com/ZeyuLing/HFTrainer/blob/main/THIRD_PARTY_NOTICES.md) preserve implementation and asset terms.

## Settings and checkpoints

| Setting | Training config | Processed checkpoint | Access |
| :--- | :--- | :--- | :--- |
| Wan 2.1 T2V · 1.3B | [config.py](https://github.com/ZeyuLing/HFTrainer/blob/main/configs/public_data/wan.py) | [HFTrainer-Wan2.1-T2V-1.3B](https://huggingface.co/ZeyuLing/HFTrainer-Wan2.1-T2V-1.3B) | Public |

Only the setting above is a released HFTrainer artifact. Its [root config.json](https://huggingface.co/ZeyuLing/HFTrainer-Wan2.1-T2V-1.3B/resolve/f4a5bc6cd9b9bdc801eac0585963b0365ab22e9f/config.json), weights and all task-required component configs, processors and schedulers are included together. Inference needs **only the checkpoint path or Hub ID**, plus task inputs.

Pinned weight revision: [`f4a5bc6cd9b9`](https://huggingface.co/ZeyuLing/HFTrainer-Wan2.1-T2V-1.3B/tree/f4a5bc6cd9b9bdc801eac0585963b0365ab22e9f). [Original conversion evidence](evidence/checkpoints/wan.json) describes the initial export; the current revision adds checkpoint-only dispatch metadata without changing tensors.

## Setup

Run from the repository root:

```bash
python -m pip install -e .
python -m pip install "huggingface_hub>=0.34,<2" "av>=14,<17"
```

Verified on one NVIDIA H200 with PyTorch 2.8.0+cu128. This is the tested environment, not a measured minimum-memory requirement. Install system FFmpeg (`ffmpeg` and `ffprobe`) for media preparation.

## Data

The recipe downloads [`ZeyuLing/hftrainer_crema_d_mini`](https://huggingface.co/datasets/ZeyuLing/hftrainer_crema_d_mini/tree/1188c5d5fac3e69ea014831ab4409f729f8eda81) to `data/hftrainer_crema_d_mini`. Split counts: **24 train / 8 validation / 0 test**. Dataset source, license, transformations and checksum verification are documented in [Public demo datasets](demo-data.md).

Model features are cached locally when required. The script never substitutes synthetic samples for missing real media.

## Train

One command downloads pinned data and weights, prepares required caches, and runs the 20-step recipe:

```bash
python tools/run_public_demo.py wan
```

Reuse downloaded weights with `--checkpoint path/to/complete_bundle`; change the output directory with `--work-dir path/to/run`. The underlying command is `python tools/train.py configs/public_data/wan.py`. Seed: **42**. Training logs and checkpoints are saved under `work_dirs/public_data/wan/`. If you reused a custom checkpoint directory, set `HFTRAINER_CHECKPOINT` to that directory before directly invoking training, resume or export commands.

The final resumable checkpoint is `work_dirs/public_data/wan/checkpoint-iter_20`. For a longer resumed run, keep the same checkpoint/data setting:

```bash
python tools/train.py configs/public_data/wan.py --auto-resume \
  --cfg-options train_cfg.max_iters=40
```

## Infer

Run the processed **pretrained base**, independently of any training config:

```bash
python tools/infer.py --model ZeyuLing/HFTrainer-Wan2.1-T2V-1.3B \
  --revision f4a5bc6cd9b9bdc801eac0585963b0365ab22e9f --device cuda --seed 42 \
  --prompt "A butterfly rests on a flower. The camera is steady in natural daylight." \
  --height 480 --width 832 --num-frames 17 --num-steps 50 --output outputs/wan.mp4
```

`--model` also accepts a local complete checkpoint directory. A resumable training checkpoint is not a standalone model: export with `tools/export_model.py` using the matching training config, then pass the exported directory to `--model`. [Artifact and configuration contract](standard.md#checkpoint-and-execution-contract).

To package this training run as a complete checkpoint (including its frozen base components):

```bash
python tools/export_model.py --config configs/public_data/wan.py \
  --checkpoint work_dirs/public_data/wan/checkpoint-iter_20 --output exports/wan
```

Then run the inference command above with `--model exports/wan` and omit `--revision`. Complete exports duplicate the base weights; allow sufficient disk space.

## Evidence and loss

Complete 1.3B transformer, UMT5 and causal VAE weights load strictly. Full components match across export/reload; tiny UMT5/VAE reference outputs match exactly, and tiny transformer FP32 maximum error is 3.58e-7.

![Wan 2.1 · T2V 1.3B raw 20-step training losses on crema_d_mini](evidence/public_data/wan_loss.png)

[Raw training record](evidence/public_data/wan.json) · [Training log](evidence/public_data/wan.log)

These are raw, unsmoothed objectives on the public dataset. Twenty steps establish pipeline execution, not convergence. Loss values are not comparable across models.

No held-out perceptual quality metric was measured for this short run.

## Demos

[![Wan 2.1 · T2V 1.3B video preview, pretrained base and seed 42](evidence/public_data/wan_poster.jpg)](evidence/public_data/wan_demo.mp4)

[Play/download the generated video](evidence/public_data/wan_demo.mp4). Untouched published base, seed 42; prompt and sampler settings match the inference command above. Video-only preview: 480 × 832, 17 frames; CFG 5 and flow shift 3. This is separate from the short public-data fine-tuning run.

## Limitations

The public training run is reduced-resolution and uses only CREMA-D video, not its audio. The preview uses 480 × 832, 17 frames, 50 Euler steps, CFG 5 and flow shift 3. Euler sampling is not the official UniPC/DPM++ solver, so no official quality-parity result is claimed. UMT5 tokenization uses an NFKC approximation of the precompiled SentencePiece normalizer; arbitrary-text parity is unestablished.

## Citation

```bibtex
@misc{wan2025,
  title = {Wan: Open and Advanced Large-Scale Video Generative Models},
  author = {Team Wan and others},
  year = {2025},
  eprint = {2503.20314},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2503.20314}
}
```

Also retain the [dataset citation and attribution](demo-data.md#provenance-and-transformations).
