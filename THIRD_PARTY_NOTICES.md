# Third-party notices

## Qwen3.8-27B

HFTrainer adapts the Qwen3.5-family dense text and vision modules from Hugging Face Transformers for the Qwen3.8-27B checkpoint. The local changes include a differentiable chunked delta recurrence and integration with HFTrainer's training, checkpoint and generation paths. The code retains the Qwen and Hugging Face copyright notices. The published checkpoint and reference modules use Apache-2.0. [Checkpoint revision](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0) · [Transformers Qwen3.5 reference](https://github.com/huggingface/transformers/tree/cc832f9055ba11c8c55f918ab4bda9472b910d48/src/transformers/models/qwen3_5) · [Included Apache license](hftrainer/models/qwen3_8/LICENSE).

## DeepSeek-V4.1-Flash

The image processor, prompt encoding, vision backbone and Engram hashing code adapt DeepSeek's MIT-licensed release. The native training path also adapts attention, context gathering, cache quantization and residual layers from NVIDIA NeMo AutoModel v0.7.0 under Apache-2.0. Source copyright notices and both license texts accompany the implementation. [DeepSeek reference revision](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/314113f8a7dadb388215396ba5fbee2c610a04d6) · [NeMo AutoModel](https://github.com/NVIDIA-NeMo/Automodel/tree/48c88e16798246e8c7f1b9ea3974bfc488bd0849) · [Included MIT license](hftrainer/models/deepseek_v41/LICENSE) · [Included Apache license](hftrainer/models/deepseek_v41/LICENSE.apache-2.0).

## MiniMax-H3

`hftrainer/models/minimax_h3` contains a repository-local, modified
implementation of the public MiniMax-H3 Base 768p execution path. The code was
adapted from Apache-2.0 Hugging Face Diffusers and Transformers references;
the exact commits and modification record are documented in
`hftrainer/models/minimax_h3/UPSTREAM.md`.
The Apache License text shipped with those reference implementations is
included at `hftrainer/models/minimax_h3/LICENSE.apache-2.0`.

MiniMax model materials are governed by the MiniMax H3 Community License
Agreement. The complete agreement and required notice are included at
`hftrainer/models/minimax_h3/LICENSE.minimax-h3` and
`hftrainer/models/minimax_h3/NOTICE.minimax-h3`. The agreement contains
territorial exclusions, use restrictions, redistribution obligations, and
additional commercial terms. HFTrainer does not bundle pretrained weights or
tokenizer/config artifacts; downloading or using them requires accepting and
complying with the upstream agreement.

## LTX-2.x

The directories below contain a modified, pinned snapshot of Lightricks'
LTX-2 implementation:

- `hftrainer/models/ltx_video/network`
- `hftrainer/pipelines/ltx_video/backend`
- `hftrainer/trainers/ltx_video/native`
- `hftrainer/trainers/ltx_video/preprocess_scripts`

Source: https://github.com/Lightricks/LTX-2 at commit
`400fd31054597515f47125691032c04b1c3ee24e`.

These files and LTX-derived artifacts are governed by the LTX-2.x Community
License Agreement, not by an implied permissive license. The complete license
is included at `hftrainer/models/ltx_video/LICENSE.ltx-2.x`; it contains use
restrictions and commercial-license requirements. See
`hftrainer/models/ltx_video/UPSTREAM.md` for the modification record.

## Gemma reference implementation

The repository-local Gemma text runtime is a rewrite informed by the
Apache-2.0 Transformers implementation at commit
`a08ace4bbd97e721c98751deec37d87b026acadc`. It does not require that package
at runtime. Copyright and license details for the reference project are at
https://github.com/huggingface/transformers/blob/a08ace4bbd97e721c98751deec37d87b026acadc/LICENSE

## Wan

The original-format Wan training and inference graphs adapt the Apache-2.0 Wan implementation in ModelScope DiffSynth-Studio. The [Wan provenance](hftrainer/models/wan/UPSTREAM.md) records the revision and local modifications.

The checkpoint-compatible Wan VAE incorporates modified Apache-2.0 source from
Hugging Face Diffusers and the Wan team. See
[hftrainer/models/wan/UPSTREAM.md](hftrainer/models/wan/UPSTREAM.md) and its
[Apache-2.0 license](hftrainer/models/wan/LICENSE.apache-2.0).

## StyleGAN2-ADA

The real-checkpoint graph and reference operators under
`hftrainer/models/stylegan2/network/ada` are modified NVIDIA StyleGAN2-ADA
source. They are subject to the **NVIDIA Source Code License**, including its
non-commercial research/evaluation restriction. The repository's general
license does not replace those terms. See the
[license](hftrainer/models/stylegan2/LICENSE.nvidia) and
[provenance](hftrainer/models/stylegan2/UPSTREAM.md).

## MAGI-2 Preview

The Preview denoiser, latent layout and flow sampler under
`hftrainer/models/magi2_preview/` adapt Apache-2.0 SandAI source. See the
[provenance](hftrainer/models/magi2_preview/UPSTREAM.md) and
[license](hftrainer/models/magi2_preview/LICENSE.apache-2.0).

## EdenLive

The 5B offline renderer incorporates Apache-2.0 code from VAST, Wan2.2 and Hugging Face Transformers. The visual backbone and projection weights carry Meta's DINOv3 license. Exported media checkpoints include the separate component license and notice. See the [pinned sources](hftrainer/models/edenlive/UPSTREAM.md).
