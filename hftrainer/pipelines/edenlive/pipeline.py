import torch
from hftrainer.registry import PIPELINES
from hftrainer.pipelines.base_pipeline import BasePipeline
from hftrainer.models.edenlive.network.scheduler import FlowUniPC


@PIPELINES.register_module()
class EdenLivePipeline(BasePipeline):
    @torch.inference_mode()
    def sample(
        self, noise, text, proxy, first, *, steps=48, negative=None, guidance=3.0
    ):
        sampler = FlowUniPC(steps, noise.device)
        latent = noise.float()
        for i, t in enumerate(sampler.timesteps):
            args = (latent.to(first), t.expand(noise.shape[0]))
            velocity = self.bundle.transformer(*args, text, proxy, first).float()
            if negative is not None and guidance != 1:
                uncond = self.bundle.transformer(*args, negative, proxy, first).float()
                velocity = uncond + guidance * (velocity - uncond)
            latent = sampler.step(i, velocity, latent)
        return torch.cat([first, latent[:, :, 1:].to(first)], dim=2)

    @torch.inference_mode()
    def __call__(
        self,
        prompt,
        proxy_video,
        first_frame,
        *,
        steps=48,
        seed=42,
        negative_prompt="",
        guidance=3.0,
    ):
        """RGB tensors in [0,1], BCTHW and BCHW. Returns BCTHW in [0,1]."""
        b = self.bundle
        if not b.media:
            raise ValueError("A full media artifact is required")
        if (
            proxy_video.ndim != 5
            or proxy_video.shape[1] != 3
            or first_frame.shape != proxy_video[:, :, 0].shape
        ):
            raise ValueError("Proxy and reference RGB geometry must match")
        if any(n % 32 for n in proxy_video.shape[-2:]):
            raise ValueError("Frame dimensions must be multiples of 32")
        prompt = [prompt] if isinstance(prompt, str) else prompt
        if len(prompt) != len(proxy_video):
            raise ValueError("One prompt per sample required")
        proxy = b.encode_proxy(proxy_video.to(b.latent_mean.device))
        first = b.vae.encode(
            (first_frame.to(b.latent_mean) * 2 - 1).unsqueeze(2), b.scale
        )
        noise = torch.randn(
            (*first.shape[:2], proxy.shape[2], *first.shape[3:]),
            device=first.device,
            dtype=first.dtype,
            generator=torch.Generator(device=first.device).manual_seed(seed),
        )
        output = self.sample(
            noise,
            b.encode_text(prompt),
            proxy,
            first,
            steps=steps,
            negative=b.encode_text([negative_prompt] * len(prompt)),
            guidance=guidance,
        )
        return ((b.vae.decode(output, b.scale).float() + 1) / 2).clamp(0, 1)
