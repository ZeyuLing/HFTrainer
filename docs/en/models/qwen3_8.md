# Qwen3.8-27B

Native multimodal autoregressive generation and fine-tuning. The BF16 27B base, full text and image fine-tunes, and merged LoRA export have been exercised on a Koala H200. The processed base is publicly available on Hugging Face.

## At a glance

The local backbone owns the gated delta network, interleaved rotary embeddings, gated full attention, vision encoder and autoregressive output head. Full training exposes the autoregressive backbone parameters to the optimizer. On one Koala H200, the full WikiText-2 run placed all 27,356,728,560 backbone parameters in the optimizer and completed 20 steps. The image-conditioned Beans recipe also exercises visual parameters. LoRA is a separate training configuration.

## Sources

[Qwen technical overview](https://qwen.ai/blog?id=qwen3.8) · [Qwen3.5 reference implementation](https://github.com/huggingface/transformers/tree/v5.8.1/src/transformers/models/qwen3_5) · [Official model release](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0).

## Settings and checkpoints

| Setting | Source revision | Native training config | Native checkpoint |
| --- | --- | --- | --- |
| Qwen3.8-27B, autoregressive | [`37561816e66b5b9153b1b64c10968c18c1e6f4a0`](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0) | [Full training](https://github.com/ZeyuLing/HFTrainer/blob/main/configs/public_data/qwen3_8.py) · [LoRA](https://github.com/ZeyuLing/HFTrainer/blob/main/configs/qwen3_8/train_lora.py) | Public · [ZeyuLing/HFTrainer-Qwen3.8-27B](https://huggingface.co/ZeyuLing/HFTrainer-Qwen3.8-27B) · [`9a088a29fe832d5c48a2b5700ca9d581b2c79528`](https://huggingface.co/ZeyuLing/HFTrainer-Qwen3.8-27B/tree/9a088a29fe832d5c48a2b5700ca9d581b2c79528) |

The measurements on this card cover the BF16 27B checkpoint pinned above. Upstream also publishes [27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8), [Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next), [2.4T-A95B](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B) and FP8 editions of both larger architectures. The network reads the dense layer schedule and dimensions from the configuration. Compatible native full and merged exports can be retrained and reloaded. The FP8 release requires a quantized weight loader, while Flash-Next and 2.4T-A95B declare different model types. The public converter pins the BF16 27B release.

## Setup

Install HFTrainer with its Hub download helper. The full-recipe and inference memory requirements differ.

```bash
python -m pip install -e . 'huggingface_hub>=0.34,<2'
hf download ZeyuLing/HFTrainer-Qwen3.8-27B --revision 9a088a29fe832d5c48a2b5700ca9d581b2c79528 --local-dir checkpoints/hftrainer/qwen3_8/base
```

To rebuild the Hub artifact from its pinned upstream source, run `python tools/prepare_pretrained_lm.py qwen3_8 --output /path/to/new/base`. The converter verifies file sizes and pinned hashes and writes the architecture, local dispatch metadata, tokenizer and complete weight shards. Pass `--source /path/to/official/revision` to reuse an existing download. The 18 upstream weight shards occupy 55.56 GB. The Koala run used an NVIDIA H200 and PyTorch 2.6.0a0+ecf3bae40a.nv25.01. The 20-step full recipe uses BF16 SGD without momentum. LoRA uses AdamW.

## Data

The public launcher verifies [WikiText-2](https://huggingface.co/datasets/ZeyuLing/hftrainer_wikitext2/tree/e9aaa6354f59bf18cb8d0fe53cd2e0dce1dd9aa4) in `data/hftrainer_wikitext2` and [Beans](https://huggingface.co/datasets/ZeyuLing/hftrainer_beans/tree/712f72df3166cf40eacae68df26330f7096b0685) in `data/hftrainer_beans` for image supervision. WikiText uses disjoint published line splits. Beans retains the image splits and supervises the disease label plus turn ending. [Data provenance and licenses](demo-data.md).

## Train

```bash
python tools/run_public_demo.py qwen3_8
python tools/run_public_demo.py qwen3_8 --mode lora
python tools/run_public_demo.py qwen3_8 --mode vision
```

The default `configs/public_data/qwen3_8.py` recipe runs 20 optimizer steps with seed 42. Use `--checkpoint` to reuse a prepared base. For direct training, resume or export, set `HFTRAINER_CHECKPOINT` to the same base used for training.

```bash
export HFTRAINER_CHECKPOINT=checkpoints/hftrainer/qwen3_8/base
python tools/train.py configs/public_data/qwen3_8.py --auto-resume --cfg-options train_cfg.max_iters=40
python tools/export_model.py --config configs/public_data/qwen3_8.py \
  --checkpoint work_dirs/public_data/qwen3_8/checkpoint-iter_20 --output exports/qwen3_8
```

## Infer

```bash
python tools/infer.py --model ZeyuLing/HFTrainer-Qwen3.8-27B --revision 9a088a29fe832d5c48a2b5700ca9d581b2c79528 \
  --device cuda --seed 42 --prompt "The capital of France is" --max-new-tokens 4
python tools/infer.py --model exports/qwen3_8 --image /path/to/bean-leaf.jpg \
  --device cuda --seed 42 --prompt "Describe this leaf." --max-new-tokens 16
```

## Evidence and loss

An anonymous client verified all 18 public shard sizes and SHA-256 identifiers against the pinned upstream release, then read and matched the first and last 64 bytes of every shard. The architecture, tokenizer, processor assets and weight index match the Koala base used in the measured runs. The anonymous Hub-ID CLI fetched 13 metadata files, reused 18 verified weight shards in a read-only cache, and reproduced the four-token continuation ` Paris.\nThe` on a Koala H200. [Hub verification](https://github.com/ZeyuLing/HFTrainer/blob/main/docs/validation/qwen38_hub.json).

Each real-weight run used seed 42, batch size one and 20 optimizer updates on one Koala H200. With WikiText-2, full BF16 SGD ended at a minibatch loss of 2.9103, and rank-16 LoRA AdamW ended at 4.2055. The full Beans image-supervision run ended at 0.1217. Both text runs used a maximum length of 128 tokens. Beans loss covers the target label and turn ending. The traces describe these short runs and their respective training samples.

[![Qwen3.8-27B training losses for WikiText full, WikiText LoRA and Beans full](evidence/public_data/qwen3_8_loss.png)](evidence/public_data/qwen3_8_loss.png)

[Raw training, validation, parameter changes and checkpoint-only inference records](evidence/public_data/qwen3_8_training.json).

The two WikiText models were evaluated on the first 128 nonempty validation lines, each truncated independently to 256 tokens. Both covered 13,494 shifted target tokens. The Beans evaluation used all 133 public validation images and teacher-forced the label and turn ending (399 target tokens).

| Validation objective | Base | Full | LoRA |
| --- | ---: | ---: | ---: |
| WikiText-2 token NLL | 2.27230 | 2.18728 | 2.22964 |
| WikiText-2 line-wise perplexity | 9.70166 | 8.91091 | 9.29652 |
| Beans label-token NLL | 0.57938 | 0.18759 | — |

The full Beans export changed 1,157,235 of 1,572,864 compared visual patch-projection weights and 80,779 elements in the sampled language MLP. LoRA trained 6,029,312 parameters.

The FP32 reduced-size reference compared text, image and video logits, cross-entropy, parameter gradients and four greedy tokens with Transformers 5.8.1. The two-image processor comparison covered the complete token sequence and pixel tensor. [Tiny reference receipt](https://github.com/ZeyuLing/HFTrainer/blob/main/docs/validation/qwen38_reference.json).

Three image-conditioned updates on real Beans images were also checked with a reduced-width model, including native export and image inference in a new process. [Image SFT execution records](https://github.com/ZeyuLing/HFTrainer/blob/main/docs/validation/beans_image_sft.json).

## Demos

One real-weight H200 probe used the prefix `The capital of France is`. The native and independent BF16 reference produced the same four tokens, decoding to ` Paris.\nThe`. The largest absolute logit difference was 0.125. [Real-weight comparison](https://github.com/ZeyuLing/HFTrainer/blob/main/docs/validation/qwen38_27b_koala.json).

The same greedy text probe returned ` Paris.\nThe` after standalone reload of each of the three trained exports. For the fixed held-out Beans image, the base generated the correct label `angular leaf spot` within 512 tokens using the default thinking prompt. The Beans-trained export reached the same correct final label with a 1,536-token limit. Its 512-token run ended before a final class was produced. The held-out NLL above uses the label-supervision template. [Prompts, image hash and recorded outputs](evidence/public_data/qwen3_8_training.json).

## Limitations

The autoregressive runtime omits the auxiliary speculative MTP head. The public CLI accepts plain text and still images. Model-level video tensor parity was tested at reduced size. Long-context throughput and downstream quality have separate validation requirements. Current training evidence does not establish convergence. The upstream checkpoint license is Apache-2.0.

## Citation

```bibtex
@misc{qwen38,
  author = {{Qwen Team}},
  title = {{Qwen3.8-Max}: A New Bar for Coding and Cowork},
  year = {2026},
  url = {https://qwen.ai/blog?id=qwen3.8}
}
```
