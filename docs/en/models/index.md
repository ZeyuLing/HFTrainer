# Model cards

Released model settings include a processed Hugging Face checkpoint, public training data, training and inference commands, and measured evidence. Start with a model below.

| Model / released setting | Task | Public dataset | Evidence |
| :--- | :--- | :--- | :--- |
| [ViT-B/16 · 224](vit.md) | Classification | Beans | 20 steps; held-out accuracy |
| [TinyLlama · 1.1B Chat](llama.md) | Plain-text causal LM | WikiText-2 | LoRA loss; held-out line-wise perplexity |
| [Stable Diffusion · 1.5](sd15.md) | Text to image | Smithsonian butterflies | UNet loss; base image |
| [DMD · DMD2 SD1.5 initialization](dmd.md) | One-step image distillation | Butterfly captions | Generator/fake-score loss; base image |
| [StyleGAN2-ADA · FFHQ 1024](stylegan2.md) | Unconditional images | Smithsonian butterflies | G/D losses; official base parity |
| [Wan 2.1, 2.2 and Dancer](wan.md) | Text, image, VACE, speech, pose and music conditioning | Aligned media manifests | Official checkpoint training and inference, published T2V 1.3B demo |
| [LTX-Video · 2.5 22B Dev](ltx_video_2_5.md) | Video + audio | CREMA-D audio-video | LoRA loss; official base comparison |
| [MiniMax-H3 · Base FL2VA](minimax_h3.md) | Video + audio | CREMA-D audio-video | LoRA/held-out loss; official T2VA comparison |
| [EdenLive · 5B bidirectional](edenlive.md) | Proxy and reference to video | CREMA-D video | Held-out velocity MSE, checkpoint reload and 1280 × 704 upstream comparison |
| [EdenLive · 14B bidirectional](edenlive_14b.md) | Proxy and reference to video | CREMA-D video | Held-out velocity MSE, checkpoint reload and 832 × 480 upstream comparison |
| [Qwen3.8-27B](qwen3_8.md) | Text and image generation | WikiText-2 and Beans | Full text, LoRA and image training, held-out evaluation and native reload |
| [DeepSeek-V4.1-Flash](deepseek_v41.md) | Text and image generation | WikiText-2 and Beans | 20-step full and LoRA WikiText training, one-step full Beans training, text and image export inference |
| [MAGI-2 · Preview 114B](magi2_preview.md) | Text or first frame to video + audio | CREMA-D audio-video | Output-head training and resume, official 8-H200 comparison, 1080p refiner |

## Read the evidence precisely

**Short training** verifies real inputs, optimizer updates and saved checkpoints. All public recipes run 20 steps; this does not establish convergence. Raw traces remain unsmoothed, including fluctuations.

**Base demos** come from the published pretrained checkpoints, unless explicitly labeled as fine-tuned. They are separate from the public-data training experiments. Official numerical parity applies only to the settings and comparison protocol named on each card.

**Checkpoint-only inference** reads the root `config.json` and uses an allowlisted repository-owned implementation. Infrastructure libraries and checkpoint assets remain dependencies; the original code repository is not a runtime requirement.

[Public datasets](demo-data.md) · [Public training records](evidence/public_data/index.md) · [Historical video evidence](evidence/index.md) · [Model-card standard](standard.md)
