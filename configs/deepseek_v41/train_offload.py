"""Full fine-tuning with BF16 expert masters on local NVMe and sparse Engram gradients."""
_base_ = ["./train.py"]
custom_imports = dict(imports=["hftrainer.models.deepseek_v41.offload", "hftrainer.tasks.causal_language_modeling",
                               "hftrainer.datasets.instruction_sft"], allow_failed_imports=False)
scratch = __import__("os").environ.get("HFTRAINER_BANK_SCRATCH")
model = dict(from_pretrained=dict(model_type="LocalOffloadedDeepSeekV41",
                                  model_kwargs=dict(_delete_=True, scratch_directory=scratch)))
optimizer = dict(_delete_=True, type="hftrainer.optim.master_sgd.MasterSGD", lr=1e-5,
                 scratch_directory=scratch, max_grad_norm=1.0)
train_dataloader = dict(max_length=16)
work_dir = "work_dirs/public_data/deepseek_v41_full_offload"
