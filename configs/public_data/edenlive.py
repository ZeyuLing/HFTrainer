"""20 optimizer updates on real CREMA-D frames and aligned grayscale proxies."""
_base_ = "../edenlive/train.py"

model = dict(root=__import__("os").environ.get("HFTRAINER_CHECKPOINT", "checkpoints/hftrainer/edenlive"))
train_dataloader = dict(data_root=__import__("os").environ.get("EDENLIVE_FEATURES", "data/hftrainer_crema_d_mini/.cache/edenlive/train"))
work_dir = "work_dirs/public_data/edenlive"
randomness = dict(seed=42)
auto_resume = False
train_cfg = dict(max_iters=20, val_interval=None)
optimizer = dict(type="Adafactor", lr=1e-3)
default_hooks = dict(checkpoint=dict(interval=20, max_keep_ckpts=1, save_last=False))
