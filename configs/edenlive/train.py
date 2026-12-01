_base_ = "./infer.py"

custom_imports = dict(
    imports=[
        "hftrainer.models.edenlive",
        "hftrainer.trainers.edenlive",
        "hftrainer.pipelines.edenlive",
        "hftrainer.datasets.edenlive",
    ],
    allow_failed_imports=False,
)
trainer = dict(type="EdenLiveTrainer")
train_dataloader = dict(
    type="EdenLiveFeatureDataset",
    data_root=__import__("os").environ.get("EDENLIVE_FEATURES", "data/edenlive"),
    batch_size=1,
    num_workers=0,
    shuffle=True,
)
optimizer = dict(type="Adafactor", lr=1e-5)
train_cfg = dict(by_epoch=False, max_iters=1000)
accelerator = dict(mixed_precision="bf16", gradient_accumulation_steps=1)
work_dir = "work_dirs/edenlive"
default_hooks = dict(
    checkpoint=dict(type="CheckpointHook", interval=100),
    logger=dict(type="LoggerHook", interval=1),
)
