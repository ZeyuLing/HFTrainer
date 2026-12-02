# DeepSeek-V4.1-Flash

Native multimodal autoregressive generation and fine-tuning. The official base, a merged LoRA export and standalone full-training exports have all run on Koala H200 hardware. The processed base is publicly available on Hugging Face.

## At a glance

The 40-layer backbone includes the causal encoder and decoder, CSA2, routed experts, Engram tables, manifold-constrained hyper-connections, the vision encoder and the image projector. Dense fine-tuning updates the differentiable backbone parameters, including the routed experts and Engram embeddings. The hard top-k indexers stay frozen under the cross-entropy objective. The public text examples train on WikiText-2. The image-conditioned Beans recipe also exercises visual parameters. LoRA is a separate training configuration.

## Sources

[DeepSeek-V4.1-Flash technical report](https://arxiv.org/abs/2609.19969) · [Official inference source](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/314113f8a7dadb388215396ba5fbee2c610a04d6/inference) · [Official model release](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/314113f8a7dadb388215396ba5fbee2c610a04d6).

## Settings and checkpoints

| Setting | Source revision | Native training config | Native checkpoint |
| --- | --- | --- | --- |
| DeepSeek-V4.1-Flash, autoregressive | [`314113f8a7dadb388215396ba5fbee2c610a04d6`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/314113f8a7dadb388215396ba5fbee2c610a04d6) | [Full training](https://github.com/ZeyuLing/HFTrainer/blob/main/configs/public_data/deepseek_v41.py) · [LoRA](https://github.com/ZeyuLing/HFTrainer/blob/main/configs/deepseek_v41/train_lora.py) | Public · [ZeyuLing/HFTrainer-DeepSeek-V4.1-Flash](https://huggingface.co/ZeyuLing/HFTrainer-DeepSeek-V4.1-Flash) · [`3776c0f749fd8801d8bac1e6952391f352eb9882`](https://huggingface.co/ZeyuLing/HFTrainer-DeepSeek-V4.1-Flash/tree/3776c0f749fd8801d8bac1e6952391f352eb9882) |

The [Flash-1017 release](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518) has the same configuration, index, tokenizer files and all 96,085 tensor names, shapes and storage types. Its 48 weight payloads and chat template differ. The public converter pins the original Flash payloads. All training and generation measurements below use that original revision.

## Setup

Install HFTrainer with its Hub download helper. The measured full recipe uses a Koala H200 and local NVMe. Allow about 3 TB for writable BF16 expert and Engram masters and their gradient mappings, plus 1.50 TB each for the full trainer checkpoint and standalone export. The compact source needs an additional 510 GB.

```bash
python -m pip install -e . 'huggingface_hub>=0.34,<2'
hf download ZeyuLing/HFTrainer-DeepSeek-V4.1-Flash --revision 3776c0f749fd8801d8bac1e6952391f352eb9882 --local-dir checkpoints/hftrainer/deepseek_v41/base
```

To rebuild the Hub artifact from its pinned upstream source, run `python tools/prepare_pretrained_lm.py deepseek_v41 --output /path/to/new/base`. The converter verifies file sizes and pinned hashes and writes the architecture, local dispatch metadata, tokenizer and complete weight shards. Pass `--source /path/to/official/revision` to reuse an existing download. The 48 official shards occupy 510.30 GB. With the two Engram tables included, the dense autoregressive graph has 748,979,922,544 parameter elements. Its BF16/FP32 parameters occupy 1.50 TB before gradients, optimizer state and activations. A compact base permits on-demand decoding of frozen expert weights and selected Engram rows for inference and LoRA.

## Data

The public launcher verifies [WikiText-2](https://huggingface.co/datasets/ZeyuLing/hftrainer_wikitext2/tree/e9aaa6354f59bf18cb8d0fe53cd2e0dce1dd9aa4) in `data/hftrainer_wikitext2` and [Beans](https://huggingface.co/datasets/ZeyuLing/hftrainer_beans/tree/712f72df3166cf40eacae68df26330f7096b0685) in `data/hftrainer_beans` for image supervision. WikiText uses disjoint published line splits. Beans retains the image splits and supervises the disease label plus turn ending. [Data provenance and licenses](demo-data.md).

## Train

```bash
python tools/run_public_demo.py deepseek_v41
python tools/run_public_demo.py deepseek_v41 --mode lora
python tools/run_public_demo.py deepseek_v41 --mode vision
```

The default public recipe runs 20 full SGD optimizer steps with seed 42 and a 16-token limit. MasterSGD clips the global gradient norm to 1.0 and uses a learning rate of 1e-5. Dense BF16 weights with gradients have FP32 master copies on local disk. Engram keeps FP32 masters for updated rows. Allow four additional bytes per dense element with a gradient for scratch and again for the optimizer checkpoint. The masters and row IDs are included in optimizer checkpoints for full resume. To initialize from an earlier plain-SGD run, load its model weights and start a new optimizer. The public launcher creates scratch mappings under the chosen work directory by default. Set `HFTRAINER_BANK_SCRATCH` to place them on another local NVMe volume. Use `--checkpoint` to reuse a prepared base. For direct training, resume or export, set `HFTRAINER_CHECKPOINT` to the same base used for training.

```bash
export HFTRAINER_CHECKPOINT=checkpoints/hftrainer/deepseek_v41/base
export HFTRAINER_BANK_SCRATCH=/path/to/local/nvme/scratch
python tools/train.py configs/public_data/deepseek_v41.py --auto-resume --cfg-options train_cfg.max_iters=40
python tools/export_model.py --config configs/public_data/deepseek_v41.py \
  --checkpoint work_dirs/public_data/deepseek_v41/checkpoint-iter_20 --output exports/deepseek_v41
```

The explicit offload commands below select the same single-process SGD implementations. The in-memory AdamW alternatives are `configs/deepseek_v41/train.py` and `configs/deepseek_v41/train_vision.py`. The recorded official-weight full runs use the disk-backed recipes.

```bash
export HFTRAINER_BANK_SCRATCH=/path/to/local/nvme/scratch
python tools/run_public_demo.py deepseek_v41 --mode full-offload \
  --checkpoint checkpoints/hftrainer/deepseek_v41/base --work-dir /path/to/local/nvme/run
python tools/run_public_demo.py deepseek_v41 --mode vision-offload \
  --checkpoint checkpoints/hftrainer/deepseek_v41/base --work-dir /path/to/local/nvme/vision-run
```

To reproduce the recorded one-step Beans execution check, prepare the pinned data and run the normal training entry point with the exact overrides:

```bash
python tools/run_public_demo.py deepseek_v41 --mode vision --prepare-only
export HFTRAINER_CHECKPOINT=checkpoints/hftrainer/deepseek_v41/base
export HFTRAINER_BANK_SCRATCH=/path/to/local/nvme/scratch
python tools/train.py configs/deepseek_v41/train_vision_offload.py \
  --work-dir /path/to/local/nvme/beans-run --cfg-options train_cfg.max_iters=1 \
  default_hooks.checkpoint.interval=1 train_dataloader.shuffle=False
```

## Infer

```bash
python tools/infer.py --model ZeyuLing/HFTrainer-DeepSeek-V4.1-Flash --revision 3776c0f749fd8801d8bac1e6952391f352eb9882 \
  --device cuda --seed 42 --prompt "The capital of France is" --max-new-tokens 4
python tools/infer.py --model exports/deepseek_v41 --image /path/to/bean-leaf.jpg \
  --device cuda --seed 42 --prompt "Describe this leaf." --max-new-tokens 16
```

## Evidence and loss

An anonymous client verified all 48 public shard sizes and SHA-256 identifiers against the pinned upstream release, then read and matched the first and last 64 bytes of every shard. The architecture, tokenizer, processor assets and weight index match the Koala base used in the measured runs. [Hub verification](https://github.com/ZeyuLing/HFTrainer/blob/main/docs/validation/deepseek_v41_hub.json).

The FP32-master SGD recipe completed 20 WikiText updates on the original Flash weights. The streamed base and writable training model produced identical logits for all 64 input positions across four validation prefixes before the first update. On their 60 next-token targets, perplexity was 157.66 before training, 51.34 after one update, and 52.96 after twenty. The standalone export reproduced the training model's final logits exactly and continued `The capital of France is` with ` Paris.` using the public inference CLI. On the first 128 nonempty WikiText validation lines (13,007 shifted targets, up to 256 tokens per line), the exported model scored NLL 1.956786 and perplexity 7.076543, compared with the base NLL 1.942645 and perplexity 6.977180. The full model checkpoint occupied 1.50 TB and its optimizer checkpoint 1.39 TB. [Per-step training loss, validation and reload measurements](https://github.com/ZeyuLing/HFTrainer/blob/main/docs/validation/deepseek_v41_master_sgd.json).

The original plain BF16 SGD recipe completed all 20 WikiText-2 full updates on one Koala H200. The optimizer contained 748,936,406,128 of 748,979,922,544 backbone parameters. With a 16-token limit and learning rate 2e-4, raw minibatch losses ranged from 3.8890 to 13.4255 and ended at 9.8843. The plotted values use the individual training batches. In a comparison of fixed slices against the official quantized base, 238,758 of 2,949,120 sampled routed-expert elements changed across 50 of 72 probed matrices. Both Engram tables changed (61 of 32,768 sampled elements), as did all three probed attention matrices. All 3,104,768 sampled elements from the 77 tensors matched the standalone export exactly. [Fixed row selections and elementwise measurements](https://github.com/ZeyuLing/HFTrainer/blob/main/docs/validation/deepseek_v41_full_updates.json).

The standalone full export contained 47,272 tensors in 561 shards. On four matched WikiText-2 validation prefixes (60 next-token targets in total), perplexity increased from 157.66 to 27,127.85. Greedy inference from the export on `The capital of France is` produced only commas and spaces. The 20-step full recipe exercises the training and export paths, but its language-model quality degraded on this check.

On one NVIDIA H200 with PyTorch 2.6.0a0, the WikiText-2 LoRA recipe completed 20 AdamW updates with seed 42, batch size one, maximum length 128 and learning rate 1e-5. Minibatch loss ranged from 1.7322 to 7.8916. The 88 target modules contained 26,574,848 adapter parameters. All 80 attention B matrices changed, while all eight hard-indexer B matrices remained zero. Two independently recomputed slices from layers 0 and 39 matched the merged export exactly.

[![Raw optimizer-step losses from the DeepSeek-V4.1-Flash reproduction runs](evidence/public_data/deepseek_v41_loss.png)](evidence/public_data/deepseek_v41_loss.png)

[Per-step loss, learning rates, source revisions, merge checks and evaluation](evidence/public_data/deepseek_v41_training.json).

The original plain BF16 SGD Beans run completed one full update on the first training image, labeled `angular leaf spot`. The example contained 1,521 image patches and 217 input tokens, with four supervised label and turn-ending tokens. Its cross-entropy was 1.0569324493. In the reloaded full checkpoint, 183,297 of 602,112 vision patch-projection elements changed, as did 245,383 and 270,760 elements of the two image-to-text projector matrices. A language shared-expert matrix also changed. All four audited tensors matched their counterparts in the standalone export by SHA-256.

On the first 128 nonempty WikiText validation lines, independently truncated to 256 tokens, the base scored NLL 1.942645 and perplexity 6.977180. After 20 LoRA updates the scores were 1.972721 and 7.190215. Both evaluations used the same 13,007 shifted targets, independently checked against the pinned tokenizer. The earlier two-line check (167 targets) also showed higher post-LoRA perplexity, 2.5233 versus 2.4514.

All 96,085 official tensor headers were checked. Representative FP4 expert, FP8 linear and Engram blocks matched the reference decoder. A reduced-width multimodal test checks optimizer updates to the router-selected experts, Engram table, vision encoder, projector, attention and language head. [Checkpoint audit](https://github.com/ZeyuLing/HFTrainer/blob/main/docs/validation/deepseek_v41_checkpoint.json).

Two real 4×64 blocks from the official FP4 expert and FP8 attention weights matched an independent scalar reference for rounded outputs, input straight-through gradients and dense weight gradients. [Block-level comparison](https://github.com/ZeyuLing/HFTrainer/blob/main/docs/validation/deepseek_v41_linears.json).

The official and local visual towers agreed exactly on the reduced-size patch test for both outputs and patch-input gradients. The local Engram mapping agreed on all 129,280 tokenizer IDs and on prefill and incremental decoding across image spans. A public carrot-image prompt matched the official processor on all 457 token IDs, 444 visual token types and every patch value in its 51×74 grid. [Component measurements](https://github.com/ZeyuLing/HFTrainer/blob/main/docs/validation/deepseek_v41_components.json).

Full SGD with file-backed expert weights and sparse Engram gradients was exercised on a reduced-width model through the production trainer, one-step resume, native export and checkpoint-only inference. [Resume test](https://github.com/ZeyuLing/HFTrainer/blob/main/docs/validation/deepseek_v41_offload_resume.json).

Three image-conditioned updates on real Beans images were also checked with a reduced-width model, including native export and image inference in a new process. [Image SFT execution records](https://github.com/ZeyuLing/HFTrainer/blob/main/docs/validation/beans_image_sft.json).

## Demos

On one Koala H200, the official base completed the held-out WikiText prefix `Homarus gammarus , known as the European lobster or common` with ` lobster, is a` (four greedy tokens). The public Hub ID with its pinned revision and the standalone merged LoRA export both gave the same continuation. The Hub-ID test fetched 10 metadata files anonymously and reused 48 independently verified shards in a read-only cache. With the official carrots JPEG and the prompt `Name the vegetable. Answer in English.`, the base returned `Carrot` using greedy decoding, seed 42 and a three-token limit. [Input image](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/examples/images/carrots.jpeg).

The one-step full Beans export returned `angular leaf spot` for its training image using only the exported checkpoint, image and classification prompt (seed 42, four generated tokens allowed). This checks reloading and image-conditioned generation on the supervised example. Held-out Beans accuracy was not measured.

## Limitations

The autoregressive graph excludes the three auxiliary DSpark draft layers. Cross-entropy reaches the router-selected experts; hard top-k index selection has no differentiable scoring objective in this recipe. The raw scale reader supports the Koala PyTorch 2.6 build. The official low-precision reference uses hardware-specific kernels. Numerical comparisons need a stated precision and protocol. Current training evidence does not establish convergence. The upstream checkpoint license is MIT.

## Citation

```bibtex
@misc{deepseekv41flash,
  author = {{DeepSeek-AI}},
  title = {{DeepSeek-V4.1-Flash}: Pushing the Limits of KV Cache Compression},
  year = {2026},
  eprint = {2609.19969},
  archivePrefix = {arXiv}
}
```
