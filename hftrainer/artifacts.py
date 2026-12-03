"""Checkpoint-only dispatch for repository-owned model implementations.

Hub metadata selects a member of a fixed allowlist; it cannot import remote
Python or supply executable configuration. Architecture stays in the native
component configs next to the weights.
"""

from __future__ import annotations

import json
from pathlib import Path

FAMILIES = {
    "edenlive_14b": ("EdenLive14BBundle", "EdenLive14BPipeline", "proxy_to_video", "hftrainer.pipelines.edenlive"),
    "edenlive": ("EdenLiveBundle", "EdenLivePipeline", "proxy_to_video", "hftrainer.pipelines.edenlive"),
    "vit": (
        "ViTBundle",
        "ClassificationPipeline",
        "image_classification",
        "hftrainer.tasks.image_classification",
    ),
    "llama": (
        "LlamaBundle",
        "CausalLMPipeline",
        "text_generation",
        "hftrainer.tasks.causal_language_modeling",
    ),
    "qwen3_8": ("Qwen38Bundle", "CausalLMPipeline", "text_generation", "hftrainer.tasks.causal_language_modeling"),
    "deepseek_v41": ("DeepSeekV41Bundle", "CausalLMPipeline", "text_generation", "hftrainer.tasks.causal_language_modeling"),
    "sd15": ("SD15Bundle", "SD15Pipeline", "text_to_image", "hftrainer.pipelines.sd15"),
    "dmd": ("DMDBundle", "DMDPipeline", "text_to_image", "hftrainer.pipelines.dmd"),
    "stylegan2": (
        "StyleGAN2Bundle",
        "StyleGAN2Pipeline",
        "unconditional_image_generation",
        "hftrainer.pipelines.stylegan2",
    ),
    "wan_family": ("WanFamilyBundle", "WanFamilyPipeline", "wan_video", "hftrainer.pipelines.wan.family"),
    "wan": ("WanBundle", "WanPipeline", "text_to_video", "hftrainer.pipelines.wan"),
    "ltx_video": (
        "LTXVideoBundle",
        "LTXVideoPipeline",
        "text_to_video",
        "hftrainer.pipelines.ltx_video",
    ),
    "magi2_preview": (
        "Magi2PreviewMediaBundle",
        "Magi2PreviewMediaPipeline",
        "magi2_preview_audio_video",
        "hftrainer.pipelines.magi2_preview.media_pipeline",
    ),
    "minimax_h3": (
        "MiniMaxH3Bundle",
        "MiniMaxH3Pipeline",
        "multimodal_to_audio_video",
        "hftrainer.pipelines.minimax_h3",
    ),
}


def write_artifact_config(directory, bundle_name):
    """Add dispatch metadata while preserving any root architecture config."""
    family = next((k for k, v in FAMILIES.items() if v[0] == bundle_name), None)
    if family is None:
        raise ValueError(f"Unknown native bundle: {bundle_name}")
    path = Path(directory) / "config.json"
    config = json.loads(path.read_text()) if path.exists() else {}
    config["_hftrainer"] = {
        "format_version": 1,
        "family": family,
        "bundle": bundle_name,
        "pipeline": FAMILIES[family][1],
        "task": FAMILIES[family][2],
    }
    if family == "minimax_h3":
        root = Path(directory)
        config["_hftrainer"]["inference_ready"] = all(
            (root / name).is_dir() for name in ("text_encoder", "vae", "audio_vae")
        )
    path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    return path


def config_from_pretrained(model, *, revision=None, device=None):
    """Resolve a local directory or pinned Hub snapshot to a safe runtime config."""
    import torch
    from mmengine.config import Config

    if str(model).startswith(("Wan-AI/", "ali-vilab/")):
        from hftrainer.models.wan.releases import RELEASES

        for name, release in RELEASES.items():
            if str(model) == release.repo:
                import hftrainer.models.wan.family
                import hftrainer.pipelines.wan.family

                return Config(dict(
                    model=dict(type="WanFamilyBundle", release=name, revision=revision),
                    pipeline=dict(type="WanFamilyPipeline"),
                    inference=dict(task="wan_video"),
                ))

    root = Path(model).expanduser()
    if not root.is_dir():
        from huggingface_hub import snapshot_download

        root = Path(snapshot_download(str(model), revision=revision))
    path = root / "config.json"
    if not path.is_file():
        raise ValueError(
            f"{root} has no config.json; export a complete HFTrainer checkpoint first."
        )
    metadata = json.loads(path.read_text()).get("_hftrainer", {})
    family = metadata.get("family")
    if metadata.get("format_version") != 1 or family not in FAMILIES:
        raise ValueError("Unsupported HFTrainer checkpoint metadata in config.json")
    if metadata.get("inference_ready") is False:
        raise ValueError(
            "This checkpoint contains training-only components. Export the complete "
            "H3 bundle with configs/pretrained/export_minimax_h3.py before inference."
        )
    bundle, pipeline, task, _pipeline_module = FAMILIES[family]
    if family == "vit":
        import hftrainer.models.vit
        import hftrainer.tasks.image_classification
    elif family == "llama":
        import hftrainer.models.llama
        import hftrainer.tasks.causal_language_modeling
    elif family == "qwen3_8":
        import hftrainer.models.qwen3_8
        import hftrainer.tasks.causal_language_modeling
    elif family == "deepseek_v41":
        import hftrainer.models.deepseek_v41
        import hftrainer.tasks.causal_language_modeling
    elif family == "sd15":
        import hftrainer.models.sd15
        import hftrainer.pipelines.sd15
    elif family == "dmd":
        import hftrainer.models.dmd
        import hftrainer.pipelines.dmd
    elif family == "stylegan2":
        import hftrainer.models.stylegan2
        import hftrainer.pipelines.stylegan2
    elif family == "wan_family":
        import hftrainer.models.wan.family
        import hftrainer.pipelines.wan.family
    elif family == "wan":
        import hftrainer.models.wan
        import hftrainer.pipelines.wan
    elif family == "ltx_video":
        import hftrainer.models.ltx_video
        import hftrainer.pipelines.ltx_video
    elif family in {"edenlive", "edenlive_14b"}:
        import hftrainer.models.edenlive
        import hftrainer.pipelines.edenlive
    elif family == "magi2_preview":
        import hftrainer.models.magi2_preview.media_bundle
        import hftrainer.pipelines.magi2_preview.media_pipeline
    elif family == "minimax_h3":
        import hftrainer.models.minimax_h3
        import hftrainer.pipelines.minimax_h3  # noqa: F401 — registers the local implementation
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model_cfg = {"type": bundle, "from_pretrained": str(root)}
    pipeline_cfg = {"type": pipeline}
    if family in {"qwen3_8", "deepseek_v41"}:
        pipeline_cfg["do_sample"] = False
    if family in {"minimax_h3", "magi2_preview"}:
        # Place complete components sequentially; all weights remain local.
        pipeline_cfg["cpu_offload_device"] = device
    elif family in {"edenlive", "edenlive_14b"}:
        model_cfg = dict(type=bundle, root=str(root), device=device, dtype="bfloat16")
    elif family == "wan_family":
        model_cfg = dict(type=bundle, checkpoint_dir=str(root), release=metadata["release"])
    elif family == "wan":
        model_cfg["shared_pretrained_kwargs"] = {"torch_dtype": "bf16"}
    elif family == "ltx_video":
        model_cfg["device"] = device
        pipeline_cfg.update(
            height=512,
            width=768,
            num_frames=121,
            num_inference_steps=30,
            negative_prompt="blurry, distorted, low quality, artifacts",
        )
    return Config(
        {"model": model_cfg, "pipeline": pipeline_cfg, "inference": {"task": task}}
    )
