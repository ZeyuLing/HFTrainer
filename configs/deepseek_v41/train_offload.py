"""Full fine-tuning with BF16 expert masters on local NVMe and sparse Engram gradients."""
_base_ = ["./train.py"]
custom_imports = dict(imports=["hftrainer.models.deepseek_v41.offload", "hftrainer.tasks.causal_language_modeling",
                               "hftrainer.datasets.instruction_sft"], allow_failed_imports=False)
scratch = __import__("os").environ.get("HFTRAINER_BANK_SCRATCH")
model = dict(from_pretrained=dict(model_type="LocalOffloadedDeepSeekV41",
                                  model_kwargs=dict(_delete_=True, scratch_directory=scratch)))
optimizer = dict(_delete_=True, type="SGD", lr=2e-4, momentum=0, weight_decay=0, foreach=False)
train_dataloader = dict(max_length=16)
work_dir = "work_dirs/public_data/deepseek_v41_full_offload"
