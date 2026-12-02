"""Video-only Ref2VA 4-step Turbo LoRA, with optional Fun Union 2.0 pose input."""

# ruff: noqa: C408

custom_imports = dict(
    imports=[
        "hftrainer.models.minimax_h3.turbo_bundle",
        "hftrainer.pipelines.minimax_h3.turbo",
    ],
    allow_failed_imports=False,
)
root = __import__("os").environ.get(
    "MINIMAX_H3_TURBO_ROOT", "checkpoints/MiniMax-H3-Turbo"
)
model = dict(
    type="MiniMaxH3TurboBundle",
    root=root,
    device="cuda",
    tokenizer_path=__import__("os").environ.get(
        "MINIMAX_H3_TOKENIZER", f"{root}/tokenizer"
    ),
)
pipeline = dict(type="MiniMaxH3TurboPipeline")
inference = dict(task="multimodal_to_audio_video")
