custom_imports = dict(
    imports=["hftrainer.models.edenlive", "hftrainer.pipelines.edenlive"],
    allow_failed_imports=False,
)
model = dict(
    type="EdenLiveBundle",
    root=__import__("os").environ.get("EDENLIVE_ROOT", "checkpoints/EdenLive"),
    device="cuda",
    dtype="bfloat16",
)
pipeline = dict(type="EdenLivePipeline")
inference = dict(task="proxy_to_video")
