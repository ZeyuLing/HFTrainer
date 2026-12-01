"""Full-parameter image-conditioned label supervision on the pinned public Beans dataset."""
_base_ = ["./train_offload.py"]
# Quantized weight blocks are decoded on the selected GPU before they are
# written to private BF16 CPU mappings. Use "cpu" on a CPU-only installation.
model = dict(from_pretrained=dict(model_kwargs=dict(decode_device="cuda")))
root = __import__("os").environ.get("HFTRAINER_CHECKPOINT", "checkpoints/hftrainer/deepseek_v41/base")
train_dataloader = dict(
    _delete_=True, type="BeansImageSFTDataset", data_root="data/hftrainer_beans/train",
    checkpoint=root, bundle_type="DeepSeekV41Bundle", max_length=4096,
    batch_size=1, num_workers=0, shuffle=True,
)
work_dir = "work_dirs/public_data/deepseek_v41_vision_offload"
