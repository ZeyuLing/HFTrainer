"""Full-backbone training on pinned WikiText-2 examples."""
_base_ = ["../_base_/default_runtime.py"]

custom_imports = dict(imports=["hftrainer.models.qwen3_8", "hftrainer.tasks.causal_language_modeling",
                               "hftrainer.datasets.instruction_sft"], allow_failed_imports=False)
root = __import__("os").environ.get("HFTRAINER_CHECKPOINT", "checkpoints/hftrainer/qwen3_8/base")
model = dict(type="Qwen38Bundle", from_pretrained=dict(pretrained_model_name_or_path=root,
                                                   model_overrides=dict(trainable=True)))
trainer = dict(type="CausalLMTrainer")
pipeline = dict(type="CausalLMPipeline", do_sample=False)
inference = dict(task="text_generation")
train_dataloader = dict(type="PlainTextDataset", data_path="data/hftrainer_wikitext2/train.jsonl",
                        tokenizer_name_or_path=root, max_length=128, batch_size=1, num_workers=0, shuffle=True)
optimizer = dict(type="SGD", lr=2e-4, momentum=0, foreach=False)
lr_scheduler = dict(type="constant")
accelerator = dict(mixed_precision="bf16")
randomness = dict(seed=42)
train_cfg = dict(by_epoch=False, max_iters=20, val_interval=None)
default_hooks = dict(checkpoint=dict(interval=20, save_last=False), logger=dict(interval=1))
work_dir = "work_dirs/public_data/qwen3_8"
