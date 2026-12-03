"""Prepare the same frozen task conditions for training and sampling."""

import numpy as np
import torch
from .native import conditions as units
from .native.audio import process_waveform
from .native.units import PipelineUnitRunner

_TASK_UNITS = {
    't2v': (),
    'i2v': ('ImageEmbedderVAE', 'ImageEmbedderCLIP'),
    'flf2v': ('ImageEmbedderVAE', 'ImageEmbedderCLIP'),
    'ti2v': ('ImageEmbedderFused',),
    'vace': ('VACE',),
    's2v': ('ImageEmbedderFused', 'S2V'),
    'animate': (
        'ImageEmbedderVAE',
        'ImageEmbedderCLIP',
        'AnimatePoseLatents',
        'AnimateFacePixelValues',
        'AnimateInpaint',
    ),
    'animate2': (
        'Animate2RefPromptEmbedder',
        'Animate2CLIPEmbedder',
        'Animate2VAEEmbedder',
        'Animate2RefKVCacheEmbedder',
    ),
    'global': (
        'WanToDance_ProcessInputs',
        'WanToDance_RefImageEmbedder',
        'WanToDance_ImageKeyframesEmbedder',
    ),
}
_TASK_UNITS['local'] = _TASK_UNITS['global']
_TASK_UNITS['distilled'] = _TASK_UNITS['animate2']


class Conditions:
    def __init__(self, bundle, scheduler):
        graph = getattr(bundle.denoiser, 'module', bundle.denoiser)
        self.dit, self.vace = graph.dit, graph.vace
        self.vae, self.tokenizer, self.text_encoder = bundle.vae, bundle.tokenizer, bundle.text_encoder
        self.image_encoder, self.audio_encoder = bundle.image_encoder, bundle.audio_encoder
        self.audio_processor = process_waveform if self.audio_encoder is not None else None
        self.task, self.scheduler = bundle.release.task, scheduler
        self.device, self.torch_dtype = (
            self.text_encoder.token_embedding.weight.device,
            self.text_encoder.token_embedding.weight.dtype,
        )

    def preprocess_image(self, image, min_value=-1, max_value=1):
        pixels = torch.from_numpy(np.array(image.convert('RGB'), copy=True)).permute(2, 0, 1)[None]
        return (
            pixels.to(self.device, self.torch_dtype).mul((max_value - min_value) / 255).add(min_value)
        )

    def preprocess_video(self, video, **kwargs):
        return torch.stack([self.preprocess_image(frame, **kwargs) for frame in video], dim=2)

    def generate_noise(self, shape, seed, rand_device):
        generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        return torch.randn(shape, device=rand_device, generator=generator).to(
            self.device, self.torch_dtype
        )

    @torch.no_grad()
    def prepare(self, example, *, cfg_scale, training):
        data = dict(example)
        prompt = data.pop('prompt')
        positive = dict(prompt=prompt, positive=True)
        negative = dict(negative_prompt=data.pop('negative_prompt', ''), positive=False)
        data.update(
            rand_device=self.device,
            cfg_scale=cfg_scale,
            tiled=data.get('tiled', False),
            tile_size=(30, 52),
            tile_stride=(15, 26),
            vace_scale=data.get('vace_scale', 1.0),
            framewise_decoding=self.task == 'global',
            wantodance_fps=7.5 if self.task == 'global' else 30,
            animate2_log_scale=-1.3 if self.task == 'distilled' else 0.0,
            animate2_prompt_ref=data.get('animate2_prompt_ref', ' '),
            animate2_offload_kv=False,
        )
        self.scheduler.training = training
        if self.task == 'animate':
            # The graph consumes a reference latent before the driven frames.
            data['num_frames'] += 4
        sequence = ('NoiseInitializer', 'PromptEmbedder', 'InputVideoEmbedder', *_TASK_UNITS[self.task])
        runner = PipelineUnitRunner()
        for name in sequence:
            unit = getattr(units, 'WanVideoUnit_' + name)()
            data, positive, negative = runner(unit, self, data, positive, negative)
        if training and self.task == 'animate':
            image = self.preprocess_video([data['input_image']])
            ref = self.vae.encode(image, self.device).to(data['input_latents'])
            data['input_latents'] = torch.cat((ref, data['input_latents']), dim=2)
        return data, positive, negative
