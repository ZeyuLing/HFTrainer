# EdenLive 14B bidirectional

The HFTrainer Wan2.1 I2V profile renders a proxy recording from a supplied styled first frame and a static prompt. The public base contains the BF16 denoiser and frozen conditioning components.

## At a glance

VAST calls this profile bidirectional because the denoiser uses non-causal self-attention over the video latents. Each latent frame can attend to earlier and later frames in the same video window. VAST also publishes a separate few-step model for chunk-autoregressive rendering. [Upstream profiles](https://github.com/VAST-AI-Research/EdenLive/tree/2ea01626e6eaa32592a3b466d99d9739ceca35b0#model-weights)

The native 14B denoiser combines noisy video latents, a first-frame mask, masked-video VAE latents and DINOv3 proxy features. Separate cross-attention conditions on UMT5 text and the penultimate CLIP visual layer. The public training recipe updates the complete denoiser with BF16 Adafactor. The codec and conditioning encoders are frozen.

## Sources

- [Official EdenLive project and paper](https://vast-eden.ai/?p=edenlive)
- [Pinned official Wan2.1 14B bidirectional settings](https://github.com/VAST-AI-Research/EdenLive/blob/2ea01626e6eaa32592a3b466d99d9739ceca35b0/edenlive/configs/wan21_14b_480p_bidir.yaml)
- [Pinned upstream component weights](https://huggingface.co/VAST-AI/EdenLive/tree/4efc2c4c33af7863f6048e36c2bceb2c30bfae97)

## Settings and checkpoints

The bidirectional profile targets 832 × 480 with a 16-channel latent, spatial compression of eight, UniPC with shift 3, guidance 3 and 40 sampling steps. The [ZeyuLing/HFTrainer-EdenLive-14B-Bidirectional pretrained base](https://huggingface.co/ZeyuLing/HFTrainer-EdenLive-14B-Bidirectional/tree/625a0647ae4649adc9824db0bcc105eb2019a9af) is public. The launcher pins revision `625a0647ae4649adc9824db0bcc105eb2019a9af`. The [CREMA-D step-20 checkpoint](https://huggingface.co/ZeyuLing/HFTrainer-EdenLive-14B-Bidirectional/tree/f20996cd619ef4616c75c87bd1b4eb002a431930) pins revision `f20996cd619ef4616c75c87bd1b4eb002a431930`. Both checkpoints load through the same inference command. [Release and integrity record](evidence/checkpoints/edenlive_14b.json)

## Setup

Install a CUDA-enabled PyTorch build with BF16, then install HFTrainer from the repository.

```bash
python -m pip install -e '.[edenlive]' 'huggingface_hub>=0.34,<2'
```

## Data

The public [CREMA-D mini release](https://huggingface.co/datasets/ZeyuLing/hftrainer_crema_d_mini/tree/1188c5d5fac3e69ea014831ab4409f729f8eda81) provides 24 training and eight held-out validation clips, split by actor. Each sample uses nine consecutive frames at 128 × 128, an aligned grayscale proxy, the original first color frame and an emotion-template caption. The default dataset directory is `data/hftrainer_crema_d_mini/`. CREMA-D uses ODbL for the database and DbCL for the contents. [Source and attribution](demo-data.md)

## Train

The [14B recipe](https://github.com/ZeyuLing/HFTrainer/blob/main/configs/public_data/edenlive_14b.py) uses batch size one, seed 42 and 20 updates at learning rate 0.001. Flow-matching loss covers all latent frames. 14B first-frame conditioning is a separate input and CLIP context.

```bash
python tools/run_public_demo.py edenlive_14b
```

The work directory is `work_dirs/public_data/edenlive_14b/`. Feature caches are isolated from the 5B recipe under `.cache/edenlive_14b/`. To resume, set `HFTRAINER_CHECKPOINT` to the native base, then run the normal trainer in the same work directory with `--auto-resume`.

## Infer

```bash
python tools/infer.py --model ZeyuLing/HFTrainer-EdenLive-14B-Bidirectional \
  --revision 625a0647ae4649adc9824db0bcc105eb2019a9af \
  --input proxy.mp4 --first-frame styled.png --prompt 'A volcanic cavern' \
  --height 480 --width 832 --num-frames 25 --num-steps 40 --seed 42 \
  --output outputs/edenlive_14b.mp4
```

The upstream FP32 denoiser file is 65.66 GB. The native export stores the denoiser in its BF16 execution precision and includes the frozen components and root dispatch metadata. After fine-tuning, export the standalone checkpoint.

```bash
python -m tools.validation.export_edenlive --model-size 14b \
  --root checkpoints/hftrainer/edenlive_14b \
  --training-checkpoint work_dirs/public_data/edenlive_14b/checkpoint-iter_20 \
  --output checkpoints/edenlive_14b_finetuned
```

## Evidence and loss

On one NVIDIA H200 with PyTorch 2.6.0a0 (NGC 25.01) and CUDA 12.8, BF16 Adafactor updated the complete 16,415,851,328-parameter denoiser. A second trainer process loaded the step-10 optimizer and model state and continued from step 11 to 20. All 20 losses were finite. The output projection changed in 45,962 of 327,680 entries. The public training launcher also completed an uninterrupted 20-step run. The two logged loss traces differ from step 3, before the restart. The published step-20 checkpoint comes from the resumed run. [Resumed trace](evidence/public_data/edenlive_14b/loss.csv) · [Public launcher trace](evidence/public_data/edenlive_14b/public-launcher.csv) · [Parameter differences](evidence/public_data/edenlive_14b/weight-update.json) · [Training state](evidence/public_data/edenlive_14b/training-state-files.json)

![Velocity prediction loss by optimizer step](evidence/public_data/edenlive_14b/loss.png)

With matched noise and timestep draws on eight held-out clips, mean velocity MSE changed from 0.153359 to 0.112789 (26.5% lower). Both native checkpoints rendered a nine-frame 128 × 128 clip. Loading the immutable releases by Hub ID from a fresh anonymous cache gave decoded RGB RMSE of 0 for the base and 0 for step 20 against their respective local renders on a 0–255 scale. [Per-clip loss](evidence/public_data/edenlive_14b/heldout.json) · [Base replay](evidence/public_data/edenlive_14b/hub14-base-625a0647ae4649adc9824db0bcc105eb2019a9af.json) · [Step-20 replay](evidence/public_data/edenlive_14b/hub14-trained-f20996cd619ef4616c75c87bd1b4eb002a431930.json)

Strict shape and parameter-name checks matched all 1,304 denoiser tensors, 520 CLIP tensors and 194 Wan2.1 VAE tensors with the release. For a deterministic tiny model, the maximum absolute denoiser difference against Diffusers was 3.58 × 10⁻⁷. CLIP penultimate states matched Transformers exactly for the tested tiny input. A seeded 25-update single-sample test checks the training objective and image cross-attention gradients. [Reference comparison](https://github.com/ZeyuLing/HFTrainer/blob/main/tests/reference/compare_edenlive_14b_components.py)

## Demos

**Cryo Crossing** · [Play HFTrainer MP4](https://cdn.jsdelivr.net/gh/ZeyuLing/HFTrainer@b826efe6336b6756d2e301b6e1f328703047d072/docs/en/models/evidence/public_data/edenlive_14b/cryo-base.mp4) · [Play upstream MP4](https://cdn.jsdelivr.net/gh/ZeyuLing/HFTrainer@b826efe6336b6756d2e301b6e1f328703047d072/docs/en/models/evidence/public_data/edenlive_14b/cryo-official.mp4)

<video aria-label="EdenLive 14B Cryo Crossing" controls playsinline preload="metadata" width="832" style="max-width: 100%; height: auto;" src="../evidence/public_data/edenlive_14b/cryo-base.mp4"></video>

The native base and the independently installed VAST implementation rendered 25 frames at 832 × 480, 16 fps, with 40 UniPC steps, guidance 3, seed 42 and an empty negative prompt. Both used the same crop of the official cover image and the same proxy frames from the 24 fps recording. The lava cavern, distant arch and ice effect align across the sampled frames. Pre-encoding RGB RMSE on [0, 1] was 0.01976 (PSNR 34.09 dB). [Official input](https://github.com/VAST-AI-Research/EdenLive/tree/2ea01626e6eaa32592a3b466d99d9739ceca35b0/examples/samples/cryo-crossing) · [Per-frame measurements](evidence/public_data/edenlive_14b/comparison.json) · [Frame sheet](evidence/public_data/edenlive_14b/cryo.jpg)

**CREMA-D, held-out actor 1005** · [Play base MP4](https://cdn.jsdelivr.net/gh/ZeyuLing/HFTrainer@b826efe6336b6756d2e301b6e1f328703047d072/docs/en/models/evidence/public_data/edenlive_14b/base.mp4) · [Play step-20 MP4](https://cdn.jsdelivr.net/gh/ZeyuLing/HFTrainer@b826efe6336b6756d2e301b6e1f328703047d072/docs/en/models/evidence/public_data/edenlive_14b/trained.mp4)

<video aria-label="EdenLive 14B CREMA-D base" controls playsinline preload="metadata" width="256" style="max-width: 100%; height: auto;" src="../evidence/public_data/edenlive_14b/base.mp4"></video>
<video aria-label="EdenLive 14B CREMA-D step 20" controls playsinline preload="metadata" width="256" style="max-width: 100%; height: auto;" src="../evidence/public_data/edenlive_14b/trained.mp4"></video>

The base and step-20 exports rendered the same grayscale proxy and first color frame with eight sampling steps. In this clip the base loses facial detail and develops block artifacts. The step-20 render keeps a more recognizable face and backdrop, with visible blur and blocks late in the clip. This example and the eight-clip validation set establish short-run behavior only. [Frame sheet](evidence/public_data/edenlive_14b/crema.jpg)

## Limitations

This implementation covers bidirectional offline rendering with one static prompt. The few-step chunk-autoregressive model, dynamic prompt scheduling and realtime server have separate execution paths. The visual proxy components retain the [DINOv3 license](https://huggingface.co/VAST-AI/EdenLive/blob/4efc2c4c33af7863f6048e36c2bceb2c30bfae97/vision-encoder/LICENSE.md). The CLIP tower retains its [component license](https://huggingface.co/VAST-AI/EdenLive/blob/4efc2c4c33af7863f6048e36c2bceb2c30bfae97/clip/LICENSE.md).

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
