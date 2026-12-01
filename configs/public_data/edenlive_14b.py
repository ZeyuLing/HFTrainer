"""Full 14B denoiser updates on actor-disjoint CREMA-D video pairs."""
_base_ = "./edenlive.py"
model = dict(type="EdenLive14BBundle", root=__import__("os").environ.get("HFTRAINER_CHECKPOINT", "checkpoints/hftrainer/edenlive_14b"))
train_dataloader = dict(data_root=__import__("os").environ.get("EDENLIVE_FEATURES", "data/hftrainer_crema_d_mini/.cache/edenlive_14b/train"))
pipeline = dict(type="EdenLive14BPipeline")
work_dir = "work_dirs/public_data/edenlive_14b"
