"""LoRA fine-tuning on the same public-data recipe."""
_base_ = ["./train.py"]
model = dict(from_pretrained=dict(model_overrides=dict(trainable="lora", checkpoint_format="lora",
                                                       lora_cfg=dict(rank=16, alpha=32, target_modules=['q_proj', 'v_proj']))))
optimizer = dict(_delete_=True, type="AdamW", lr=1e-4, weight_decay=0.01)
work_dir = "work_dirs/public_data/qwen3_8_lora"
