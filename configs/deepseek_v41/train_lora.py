"""LoRA fine-tuning on the same public-data recipe."""
_base_ = ["./train.py"]
model = dict(from_pretrained=dict(model_kwargs=dict(bank_mode="streamed"), model_overrides=dict(trainable="lora", checkpoint_format="lora",
                                                       lora_cfg=dict(rank=16, alpha=32, target_modules=['wq_a', 'wq_b']))))
work_dir = "work_dirs/public_data/deepseek_v41_lora"
