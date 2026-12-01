# EdenLive 5B bidirectional

Render a proxy video using a styled first frame and a single text prompt. The 5B bidirectional offline model completed training, checkpoint reload and inference on one NVIDIA H200. The standalone pretrained base is publicly downloadable from Hugging Face.

## At a glance

VAST calls this profile bidirectional because the denoiser uses non-causal self-attention over the video latents. Each latent frame can attend to earlier and later frames in the same video window. VAST also publishes a separate few-step model for chunk-autoregressive rendering. [Upstream profiles](https://github.com/VAST-AI-Research/EdenLive/tree/2ea01626e6eaa32592a3b466d99d9739ceca35b0#model-weights)

The transformer, text encoder, visual control encoder, VAE and flow UniPC sampler run locally. The public recipe fine-tunes the denoising transformer. The text encoder, visual encoder and VAE stay frozen. The execution check uses one H200, BF16, batch size one and 20 Adafactor steps at learning rate 0.001. Training convergence and real-time performance are unmeasured.

## Sources

- [EdenLive project and paper](https://vast-eden.ai/?p=edenlive)
- [Official source at the audited revision](https://github.com/VAST-AI-Research/EdenLive/tree/2ea01626e6eaa32592a3b466d99d9739ceca35b0)
- [Pinned component provenance](https://github.com/ZeyuLing/HFTrainer/blob/main/hftrainer/models/edenlive/UPSTREAM.md)

## Settings and checkpoints

| Setting | Checkpoint | Recipe |
| --- | --- | --- |
| 5B bidirectional, static prompt | [ZeyuLing/HFTrainer-EdenLive-5B-Bidirectional](https://huggingface.co/ZeyuLing/HFTrainer-EdenLive-5B-Bidirectional/tree/6d0583177a211e84ae25c4180481099edc37bb8e) (public) | [configs/public_data/edenlive.py](https://github.com/ZeyuLing/HFTrainer/blob/main/configs/public_data/edenlive.py) |

The public recipe pins revision `6d0583177a211e84ae25c4180481099edc37bb8e` of the standalone base. Its root metadata selects the local bundle and pipeline. The [upstream component weights](https://huggingface.co/VAST-AI/EdenLive/tree/4efc2c4c33af7863f6048e36c2bceb2c30bfae97) and [export manifest](evidence/public_data/edenlive/base-files.json) identify its contents.

The [standalone CREMA-D step-20 weights](https://huggingface.co/ZeyuLing/HFTrainer-EdenLive-5B-Bidirectional/tree/deeb1ed214b4e81ec128038661aa5382de2edd68) under revision `deeb1ed214b4e81ec128038661aa5382de2edd68` reproduce the short training demonstration. Select this revision with the same `--model` argument to render from the trained weights directly. Both revisions and their measured artifact sizes are listed in the [release verification record](evidence/checkpoints/edenlive.json).

## Setup

Install a CUDA-enabled PyTorch build with BF16 and the PyTorch Adafactor optimizer. The measured environment used Python 3.12.3, PyTorch 2.6.0a0+ecf3bae40a.nv25.01, CUDA 12.8, MMEngine 0.10.7, Accelerate 1.10.1 and PyAV 16.0.1. Allow space for the standalone base (about 35.5 GB), the training state and any fine-tuned export.

```bash
python -m pip install -e ".[edenlive]" "huggingface_hub>=0.34,<2"
```

## Data

[ZeyuLing/hftrainer_crema_d_mini](https://huggingface.co/datasets/ZeyuLing/hftrainer_crema_d_mini/tree/1188c5d5fac3e69ea014831ab4409f729f8eda81) provides 24 training clips and eight validation clips from disjoint actors. The launcher verifies the published checksums under `data/hftrainer_crema_d_mini/`. It decodes nine consecutive RGB frames at 128 × 128 and makes a time-aligned grayscale proxy from the same clip. The original color first frame supplies the style condition. Captions are dataset templates. This exercise tests reconstruction of real speech footage from grayscale conditioning. The original model's game-render training pairs are outside this dataset. CREMA-D uses ODbL for the database and DbCL for individual contents. See the [source, attribution and split procedure](demo-data.md).

## Train

```bash
python tools/run_public_demo.py edenlive
```

The public recipe runs 20 optimizer steps with batch size one. It caches 5B conditioning features under `.cache/edenlive/` in the dataset directory and writes logs and `checkpoint-iter_20` under `work_dirs/public_data/edenlive/`. To continue from a saved step with the same assets, export `HFTRAINER_CHECKPOINT` pointing at the complete base model, then resume in the same output directory:

```bash
export HFTRAINER_CHECKPOINT=checkpoints/hftrainer/edenlive
python tools/train.py configs/public_data/edenlive.py --work-dir work_dirs/public_data/edenlive --auto-resume --cfg-options train_cfg.max_iters=21
```

For custom pairs, use `python -m tools.validation.cache_edenlive --help`. Each target and proxy must share dimensions, timestamps and frame count. Supply the exact styled first frame used for the pair. Training excludes the conditioned first latent from the velocity loss.

## Infer

Run the released base directly with a proxy video and a corresponding styled first frame.

```bash
python tools/infer.py --model ZeyuLing/HFTrainer-EdenLive-5B-Bidirectional \
  --revision 6d0583177a211e84ae25c4180481099edc37bb8e \
  --input proxy.mp4 --first-frame styled.png --prompt 'A volcanic cavern' \
  --num-frames 25 --num-steps 48 --seed 42 --output outputs/edenlive-base.mp4
```

The public training launcher downloads the same base under `checkpoints/hftrainer/edenlive`. After fine-tuning, export the updated weights and render the held-out example.

```bash
BASE=checkpoints/hftrainer/edenlive
python -m tools.validation.export_edenlive --root "$BASE" \
  --training-checkpoint work_dirs/public_data/edenlive/checkpoint-iter_20 \
  --output checkpoints/edenlive-finetuned

DATA=data/hftrainer_crema_d_mini/.cache/edenlive
PROMPT=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["caption"])' "$DATA/example.json")
python tools/infer.py --model checkpoints/edenlive-finetuned \
  --input "$DATA/proxy.mp4" --first-frame "$DATA/reference.png" \
  --prompt "$PROMPT" --seed 42 --num-steps 8 --output outputs/edenlive.mp4
```

For another input, supply a proxy of at least five frames with length `4k+1` and spatial dimensions divisible by 32. Supply one RGB first frame at matching aspect ratio. The CLI preserves the input frame rate by default.

## Evidence and loss

On CREMA-D, all 20 training losses were finite. Step 1 measured 1.8348 and step 20 measured 0.3208. A fresh trainer loaded the step-10 checkpoint and continued at step 11. After export and reload, 104,221 of 589,824 values in the output projection differed from the BF16 base. Both standalone exports produced decodable nine-frame clips through the public inference CLI. [Raw training loss](evidence/public_data/edenlive/loss.csv) · [Weight changes](evidence/public_data/edenlive/weight-update.json)

![Raw training velocity MSE for all 20 steps, with the restart after step ten](evidence/public_data/edenlive/loss.png)

| Evaluation | Protocol | Result |
| --- | --- | --- |
| Held-out velocity MSE | Eight unseen clips from two held-out actors. Base and trained weights use identical noise and timestep draws, one per clip, seeds 42–49. | Base 0.713216, step 20 0.572970. [Per-clip values](evidence/public_data/edenlive/heldout.json) |
| Base versus upstream, CREMA-D | Same inputs, seed 42, CFG 3, eight steps. Compare decoded RGB floats in [0, 1] before video compression across all nine 128 × 128 frames. | RMSE 0.06021, PSNR 24.41 dB. [Frame-level measurements](evidence/public_data/edenlive/comparison.json) |
| Base versus upstream, Cryo Crossing | First 25 frames, 1280 × 704, seed 42, CFG 3, empty negative prompt and 48 steps, using the same upstream inputs. | RGB RMSE 0.05007, PSNR 26.01 dB. [Frame-level measurements](evidence/public_data/edenlive/cryo-comparison.json) |

The public launcher also completed an uninterrupted 20-step run with the verified dataset and exported base already present. Its final loss was 0.3302. Resumed and uninterrupted trajectories differed after step 10. [Uninterrupted training losses](evidence/public_data/edenlive/launcher.csv)

On a second H200 machine, the standard inference CLI loaded both immutable public Hub revisions from a fresh anonymous cache. Decoded RGB matched the corresponding original nine-frame renders pixel for pixel (RMSE 0 on the 0–255 scale). [Base replay](evidence/public_data/edenlive/hub-base-6d0583177a211e84ae25c4180481099edc37bb8e.json) · [Step-20 replay](evidence/public_data/edenlive/hub-trained-deeb1ed214b4e81ec128038661aa5382de2edd68.json)

The reference ran the pinned VAST adapter and diffusion strategy independently with Diffusers 0.39.0 and Transformers 4.57.3. The measured differences include the full conditioning, sampling and decoding paths. The reference runner and the separate tiny transformer and scheduler comparison live in [tests/reference](https://github.com/ZeyuLing/HFTrainer/tree/main/tests/reference). File-level SHA-256 manifests identify the [base export](evidence/public_data/edenlive/base-files.json), [resumable training state](evidence/public_data/edenlive/checkpoint-iter_20-files.json) and [trained export](evidence/public_data/edenlive/trained-files.json).

## Demos

**Cryo Crossing** · [Play HFTrainer MP4](https://cdn.jsdelivr.net/gh/ZeyuLing/HFTrainer@b826efe6336b6756d2e301b6e1f328703047d072/docs/en/models/evidence/public_data/edenlive/cryo-crossing-base.mp4) · [Play upstream MP4](https://cdn.jsdelivr.net/gh/ZeyuLing/HFTrainer@b826efe6336b6756d2e301b6e1f328703047d072/docs/en/models/evidence/public_data/edenlive/cryo-crossing-official.mp4)

<video aria-label="EdenLive 5B Cryo Crossing" controls playsinline preload="metadata" width="832" style="max-width: 100%; height: auto;" src="../evidence/public_data/edenlive/cryo-crossing-base.mp4"></video>

The upstream prompt describes a volcanic cavern, glowing lava and a first-person cryo-blaster. Both renderers use the supplied cover and proxy recording. The preview contains frames 1, 13 and 25. Both videos preserve the camera framing, lava field and timing of the cyan discharge. Fine textures and the shape of the discharge differ. [Exact prompt and settings](evidence/public_data/edenlive/cryo-crossing-run.json) · [Source inputs](https://github.com/VAST-AI-Research/EdenLive/tree/2ea01626e6eaa32592a3b466d99d9739ceca35b0/examples/samples/cryo-crossing) · [Frame sheet](evidence/public_data/edenlive/cryo.jpg)

**CREMA-D, held-out actor 1005** · [Play base MP4](https://cdn.jsdelivr.net/gh/ZeyuLing/HFTrainer@b826efe6336b6756d2e301b6e1f328703047d072/docs/en/models/evidence/public_data/edenlive/base.mp4) · [Play step-20 MP4](https://cdn.jsdelivr.net/gh/ZeyuLing/HFTrainer@b826efe6336b6756d2e301b6e1f328703047d072/docs/en/models/evidence/public_data/edenlive/trained.mp4) · [Play upstream base MP4](https://cdn.jsdelivr.net/gh/ZeyuLing/HFTrainer@b826efe6336b6756d2e301b6e1f328703047d072/docs/en/models/evidence/public_data/edenlive/official-preview.mp4)

<video aria-label="EdenLive 5B CREMA-D base" controls playsinline preload="metadata" width="256" style="max-width: 100%; height: auto;" src="../evidence/public_data/edenlive/base.mp4"></video>
<video aria-label="EdenLive 5B CREMA-D step 20" controls playsinline preload="metadata" width="256" style="max-width: 100%; height: auto;" src="../evidence/public_data/edenlive/trained.mp4"></video>

“A person speaks with a neutral expression.” Both checkpoints used seed 42, eight steps and the same grayscale proxy and color reference. The first frame shows the speaker. Subsequent frames have severe color blocks and lose recognizable facial detail. This short run demonstrates an optimizer update and checkpoint reuse. The generated clips have poor visual quality. The frame sheet shows proxy input, base and step-20 output from top to bottom, and zero-based frames 0, 4 and 8 from left to right. [Frame sheet](evidence/public_data/edenlive/contact.jpg)

## Limitations

The packaged profile covers a single static prompt and a caller-provided styled first frame. The [14B bidirectional profile](edenlive_14b.md) uses Wan2.1 image conditioning. Chunk-causal streaming, timeline prompts and FLUX first-frame generation use additional execution paths. The visual backbone and projection are subject to the [DINOv3 license](https://huggingface.co/VAST-AI/EdenLive/blob/4efc2c4c33af7863f6048e36c2bceb2c30bfae97/vision-encoder/LICENSE.md). The decoder and transformer weights use Apache-2.0. Research using the vision components should acknowledge DINOv3.

## Citation

```bibtex
@misc{huang2026edenlive,
  title = {EdenLive: Real-Time Generative Rendering from Any Visual Reference},
  author = {Huang, Zehuan and Xu, Tianxing and Peng, Chunli and Zhang, Cheng and
            Zheng, Zeyi and Song, Yifei and Gu, Zekai and Yu, Zhipeng and
            Wang, Peng and Cao, Yanpei},
  year = {2026},
  url = {https://vast-eden.ai/?p=edenlive}
}
```
