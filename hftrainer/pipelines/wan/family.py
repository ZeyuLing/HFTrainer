"""Sampling for first-party Wan checkpoints with the repository's flow Euler solver."""

import torch

from hftrainer.models.wan.conditioning import Conditions
from hftrainer.models.wan.network import FlowMatchEulerDiscreteScheduler
from hftrainer.pipelines.base_pipeline import BasePipeline
from hftrainer.registry import PIPELINES


@PIPELINES.register_module()
class WanFamilyPipeline(BasePipeline):
    @torch.no_grad()
    def generate(self, example):
        example = dict(example)
        release = self.bundle.release
        steps = example.pop('num_inference_steps', release.steps)
        scale = example.pop('guidance_scale', None)
        high = release.guidance if scale is None else scale
        low = release.low_guidance if scale is None and release.low_guidance is not None else high
        scheduler = FlowMatchEulerDiscreteScheduler(shift=release.shift)
        scheduler.set_timesteps(steps)
        conditions = Conditions(self.bundle, scheduler)
        data, pos, neg = conditions.prepare(example, cfg_scale=max(high, low), training=False)
        latents = data['latents'].float()
        for t in scheduler.timesteps:
            data['latents'] = latents.to(conditions.torch_dtype)
            step = t.reshape(1).to(conditions.device)
            prediction = self.bundle.denoiser(step, **data, **pos).float()
            guidance = low if t.item() < release.boundary * 1000 else high
            if guidance != 1:
                uncond = self.bundle.denoiser(step, **data, **neg).float()
                prediction = uncond + guidance * (prediction - uncond)
            latents = scheduler.step(prediction, t, latents).prev_sample
            if 'first_frame_latents' in data:
                latents[:, :, :1] = data['first_frame_latents']
        prefix = data.get('vace_reference_image')
        count = len(prefix) if isinstance(prefix, list) else int(prefix is not None)
        if release.task in ('animate', 'animate2', 'distilled'):
            count = 1
        latents = latents[:, :, count:].to(conditions.torch_dtype)
        if data['framewise_decoding']:
            pixels = self.bundle.vae.decode_framewise(latents, conditions.device)
        else:
            pixels = self.bundle.vae.decode(latents, conditions.device, tiled=data['tiled'])
        if release.task == 's2v':
            pixels = pixels[:, :, 1:]
        return (pixels.float().clamp(-1, 1) * 0.5 + 0.5).transpose(1, 2).cpu()

    def __call__(self, row, root=None):
        from pathlib import Path
        from hftrainer.datasets.text_to_video.wan_media import prepare_media

        return self.generate(prepare_media(row, Path(root or '.'), self.bundle.release))
