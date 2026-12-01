import torch
from hftrainer.registry import PIPELINES
from hftrainer.pipelines.base_pipeline import BasePipeline
from hftrainer.models.edenlive.network.scheduler import FlowUniPC


@PIPELINES.register_module()
class EdenLive14BPipeline(BasePipeline):
    @torch.inference_mode()
    def __call__(
        self,
        prompt,
        proxy_video,
        first_frame,
        *,
        steps=40,
        seed=42,
        negative_prompt="",
        guidance=3.0,
    ):
        bundle = self.bundle
        if proxy_video.ndim != 5 or first_frame.shape != proxy_video[:, :, 0].shape:
            raise ValueError("Proxy and style frame must have matching RGB geometry")
        if any(dim % 16 for dim in first_frame.shape[-2:]) or proxy_video.shape[2] < 5:
            raise ValueError(
                "14B requires at least five frames and dimensions divisible by 16"
            )
        prompts = [prompt] if isinstance(prompt, str) else prompt
        if len(prompts) != len(first_frame):
            raise ValueError("One prompt per clip required")
        proxy = bundle.encode_proxy(proxy_video.to(bundle.latent_mean.device))
        cond, clip = bundle.image_conditions(first_frame, proxy_video.shape[2])
        pos = bundle.encode_text(prompts)
        neg = (
            bundle.encode_text([negative_prompt] * len(prompts))
            if guidance != 1
            else None
        )
        shape = (
            len(prompts),
            bundle.transformer_config["out_channels"],
            *cond.shape[2:],
        )
        latent = torch.randn(
            shape,
            device=cond.device,
            dtype=cond.dtype,
            generator=torch.Generator(device=cond.device).manual_seed(seed),
        )
        sampler = FlowUniPC(steps, cond.device, shift=3.0)
        for i, timestep in enumerate(sampler.timesteps):
            args = (latent.to(cond), timestep.expand(len(prompts)))
            pred = bundle.transformer(*args, pos, proxy, cond, clip).float()
            if neg is not None:
                uncond = bundle.transformer(*args, neg, proxy, cond, clip).float()
                pred = uncond + guidance * (pred - uncond)
            latent = sampler.step(i, pred, latent.float())
        return (
            (bundle.vae.decode(latent.to(cond), bundle.scale).float() + 1) / 2
        ).clamp(0, 1)
