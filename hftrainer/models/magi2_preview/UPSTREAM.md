# MAGI-2 Preview source provenance

The Preview backbone, packed T2V-with-audio latent layout, and Flow UniPC math
are adapted from SandAI's
[MAGI-2-preview](https://github.com/SandAI-org/MAGI-2-preview/tree/f68a0f9bbccbea56e0177a9bd912abc3b18ffe61)
at commit `f68a0f9bbccbea56e0177a9bd912abc3b18ffe61`. The corresponding official
weight snapshot is
[`2dea51b64db47ee5b4402d36fd90829a0c58913b`](https://huggingface.co/sand-ai/MAGI-2-preview/tree/2dea51b64db47ee5b4402d36fd90829a0c58913b).

- `inference/model/magi2_preview.py` and `inference/flash_mh_moe/` inform the
  local eager PyTorch model. The local checkpoint names and tensor layout
  follow the upstream Preview denoiser. Attention, mHC, and the routed
  expert training path use PyTorch with autograd support. Frozen-backbone CUDA execution uses the local Triton multi-head MoE forward from the same upstream implementation.
- `inference/pipeline/preview_data_proxy.py` informs the local packed
  text-conditioned latent layout.
- `inference/pipeline/sampler.py` supplies the order-two, BH2 flow UniPC
  formulation. The local scheduler implements the fixed flow-prediction
  configuration used by Preview.
- The reference image encoder, Turbo decoder, audio autoencoder and refiner follow upstream `vae2_2.py`, `turbo_vaed.py`, `sa_audio_vae.py`, and `magi2_refiner.py` in `inference/model/`. Local wrappers load the components stored alongside the native denoiser.
- The text encoder adapts the [Transformers v5.5.0 Qwen3.5 implementation](https://github.com/huggingface/transformers/tree/v5.5.0/src/transformers/models/qwen3_5) and selects the layer used by upstream `qwen35.py`. The tokenizer uses the repository’s Qwen BPE and mirrors the released pre-tokenizer. The reference engine interprets the final escape in its CJK expression as the ASCII interval U+0030–U+0055. Matching that behavior affects the shared English negative prompt.
- The strict shard reader and cached-feature rectified-flow trainer are
  HFTrainer contributions. The training objective is experimental.

See the [Apache 2.0 license](LICENSE.apache-2.0).
