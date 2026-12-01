"""Local autoregressive inference using the shared training backbone."""
custom_imports = dict(imports=["hftrainer.models.deepseek_v41", "hftrainer.tasks.causal_language_modeling"],
                      allow_failed_imports=False)
root = __import__("os").environ.get("HFTRAINER_CHECKPOINT", "checkpoints/hftrainer/deepseek_v41/base")
model = dict(type="DeepSeekV41Bundle", from_pretrained=root)
pipeline = dict(type="CausalLMPipeline", do_sample=False)
inference = dict(task="text_generation")
