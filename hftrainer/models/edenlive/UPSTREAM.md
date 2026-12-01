# EdenLive

HFTrainer implements the 5B and 14B bidirectional offline renderers with a single static prompt. It accepts a decoded RGB proxy and a styled reference frame. The chunk-causal, dynamic-timeline and realtime server profiles require different execution graphs.

Source: VAST-AI-Research/EdenLive at 2ea01626e6eaa32592a3b466d99d9739ceca35b0 (Apache-2.0). The proxy feature functions are adapted from that release. The DiT uses HFTrainer's local Wan blocks, per-token first-frame modulation and the widened checkpoint embedding. Flow UniPC uses order 2, BH2 and flow shift 5. Codec layers are adapted from Wan-Video/Wan2.2 at 1ea34ff48f87168174e12956e200b1d908b1c5ff (Apache-2.0). The DINOv3 ViT is adapted from Hugging Face Transformers v4.57.3 (47b0e478f324b54f177ea7998a0791870fdd0324), with a local SDPA execution path. Its weights and derivatives have a separate DINOv3 license. Preserve the component notices distributed in the model repository.

Weights: VAST-AI/EdenLive at 4efc2c4c33af7863f6048e36c2bceb2c30bfae97. official.json pins the used components by content. The released projection includes the fitted visual backbone. The first frame is supplied by the caller.

Set EDENLIVE_ROOT to the pinned release directory. Run python tools/infer.py --config configs/edenlive/infer.py --input greybox.mp4 --first-frame styled.png --prompt "A dancer in a studio" --output render.mp4. The proxy needs 4k+1 frames with k >= 1, and dimensions divisible by 32.

Training uses aligned target and proxy clips. Run python -m tools.validation.cache_edenlive with --root, --proxy, --target, --first-frame, --prompt and --output data/edenlive/sample.safetensors. Set EDENLIVE_FEATURES to the feature directory and run python tools/train.py configs/edenlive/train.py. The clean first latent is excluded from the velocity loss.

The 14B bidirectional profile uses Wan2.1 I2V (16 latent channels), masked-video VAE conditioning, the penultimate CLIP ViT-H visual tokens, separate image cross-attention, learned proxy RMSNorm and a flow shift of 3.0. The local Wan2.1 VAE key translation derives from Hugging Face Diffusers 0.39.0 (Apache-2.0). CLIP weights retain the MIT license and attribution under `clip/`; the exported projection retains the DINOv3 terms. The component manifest for this profile is `official_14b.json`.
