"""Full-parameter image-conditioned label supervision on the pinned public Beans dataset."""
_base_ = ["./train.py"]
root = __import__("os").environ.get("HFTRAINER_CHECKPOINT", "checkpoints/hftrainer/qwen3_8/base")
train_dataloader = dict(
    _delete_=True, type="BeansImageSFTDataset", data_root="data/hftrainer_beans/train",
    checkpoint=root, bundle_type="Qwen38Bundle", max_length=4096,
    batch_size=1, num_workers=0, shuffle=True,
)
work_dir = "work_dirs/public_data/qwen3_8_vision"
