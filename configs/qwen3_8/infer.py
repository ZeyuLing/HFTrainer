"""Local autoregressive inference using the shared training backbone."""
custom_imports = dict(imports=["hftrainer.models.qwen3_8", "hftrainer.tasks.causal_language_modeling"],
                      allow_failed_imports=False)
root = __import__("os").environ.get("HFTRAINER_CHECKPOINT", "checkpoints/hftrainer/qwen3_8/base")
model = dict(type="Qwen38Bundle", from_pretrained=root)
pipeline = dict(type="CausalLMPipeline", do_sample=False)
inference = dict(task="text_generation")
