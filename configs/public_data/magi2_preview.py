"""Train the MAGI-2 Preview video and audio heads on actor-disjoint CREMA-D clips."""
custom_imports = dict(imports=["hftrainer.trainers.magi2_preview"], allow_failed_imports=False)
model = dict(checkpoint=__import__("os").environ.get("HFTRAINER_CHECKPOINT", "checkpoints/hftrainer/magi2_preview"))
dataset_root = __import__("os").environ.get("HFTRAINER_MAGI2_DATA")
trainer = dict(type="Magi2PreviewPublicRunner")
train_cfg = dict(max_iters=20)
optimizer = dict(lr=1e-5)
randomness = dict(seed=42)
work_dir = "work_dirs/public_data/magi2_preview"
