"""Flow-matching fine-tuning with aligned multimodal Wan conditions."""

import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from hftrainer.datasets.text_to_video.wan_media import prepare_media
from hftrainer.models.wan.conditioning import Conditions
from hftrainer.registry import TRAINERS
from hftrainer.trainers.base_trainer import BaseTrainer


@TRAINERS.register_module()
class WanFamilyTrainer(BaseTrainer):
    def __init__(self, bundle, gradient_checkpointing=True):
        super().__init__(bundle)
        self.gradient_checkpointing = gradient_checkpointing

    def train_step(self, batch):
        samples, targets = [], []
        for row, root in zip(batch['row'], batch['root'], strict=True):
            example = prepare_media(json.loads(row), Path(root), self.bundle.release, training=True)
            conditions = Conditions(self.bundle, SimpleNamespace(training=True))
            data, pos, _ = conditions.prepare(example, cfg_scale=1, training=True)
            clean = data.pop('input_latents')
            noise = data.pop('noise').to(clean)
            t = torch.randint(1, 1001, (1,), device=clean.device)
            noisy = torch.lerp(clean.float(), noise.float(), t.float() / 1000).to(clean)
            target = noise.float() - clean.float()
            if 'first_frame_latents' in data:
                noisy[:, :, :1] = data['first_frame_latents']
                if noisy.size(2) <= 1:
                    raise ValueError('Conditioned training requires at least two latent frames')
            data.update(latents=noisy, use_gradient_checkpointing=self.gradient_checkpointing)
            samples.append((t, dict(data, **pos)))
            targets.append((target, int('first_frame_latents' in data)))
        predictions = self.bundle.denoiser(samples=samples)
        losses = [
            F.mse_loss(pred[:, :, skip:].float(), target[:, :, skip:])
            for pred, (target, skip) in zip(predictions, targets, strict=True)
        ]
        loss = torch.stack(losses).mean()
        return dict(loss=loss, loss_flow=loss.detach())

    def val_step(self, batch):
        from hftrainer.pipelines.wan.family import WanFamilyPipeline

        row = json.loads(batch['row'][0])
        # Use the same first/last frame convention as training, and omit the supervision video.
        example = prepare_media(row, Path(batch['root'][0]), self.bundle.release, training=True)
        example.pop('input_video')
        with torch.no_grad():
            video = WanFamilyPipeline(self.bundle).generate(example)
        return dict(preds=video, prompts=[row['prompt']])
