"""Experimental rectified-flow fine-tuning on cached synchronized MAGI-2 features."""
import math

import torch
from torch.nn import functional as F

from hftrainer.registry import TRAINERS
from hftrainer.trainers.base_trainer import BaseTrainer


@TRAINERS.register_module()
class Magi2PreviewDenoiserTrainer(BaseTrainer):
    def __init__(self, bundle, *, audio_loss_weight=1.0, **kwargs):
        super().__init__(bundle, **kwargs)
        if not math.isfinite(audio_loss_weight) or audio_loss_weight < 0:
            raise ValueError("audio_loss_weight must be finite and nonnegative")
        self.audio_loss_weight = audio_loss_weight

    def _loss(self, batch, generator=None):
        device = next(self.bundle.parameters()).device
        video = batch["video_latents"].to(device=device, dtype=torch.float32)
        audio = batch["audio_latents"].to(device=device, dtype=torch.float32)
        text = batch["prompt_embeds"].to(device=device)
        timestep = torch.rand(video.shape[0], device=device, generator=generator)
        video_noise = torch.randn(video.shape, device=device, generator=generator)
        audio_noise = torch.randn(audio.shape, device=device, generator=generator)
        video_input = video.lerp(video_noise, timestep[:, None, None, None, None])
        audio_input = audio.lerp(audio_noise, timestep[:, None, None])
        dtype = self.bundle.transformer.config.dtype
        velocity_video, velocity_audio = self.bundle.predict_velocity(
            video_input.to(dtype), audio_input.to(dtype), text, timestep, batch.get("text_lengths")
        )
        video_loss = F.mse_loss(velocity_video.float(), video_noise - video)
        audio_loss = F.mse_loss(velocity_audio.float(), audio_noise - audio)
        return {
            "loss": video_loss + self.audio_loss_weight * audio_loss,
            "video_loss": video_loss.detach(),
            "audio_loss": audio_loss.detach(),
        }

    def train_step(self, batch):
        return self._loss(batch)

    @torch.no_grad()
    def val_step(self, batch):
        # Draw the same noise and timesteps on repeated evaluations of a batch.
        device = next(self.bundle.parameters()).device
        return self._loss(batch, torch.Generator(device=device).manual_seed(42))


@TRAINERS.register_module()
class Magi2PreviewPublicRunner:
    """Single-process model-parallel training of the two published output heads."""

    def __init__(self, cfg):
        self.cfg = cfg

    @classmethod
    def build_framework_runner(cls, cfg):
        if cfg.get("load_from"):
            raise ValueError("Resume the MAGI-2 head checkpoint using --auto-resume and its work directory")
        return cls(cfg)

    def train(self):
        from pathlib import Path

        from tools.validation.magi2_preview_public import train_public

        cfg = self.cfg
        train_public(
            model=cfg.model.checkpoint, data=cfg.get("dataset_root"),
            work_dir=cfg.work_dir, steps=cfg.train_cfg.max_iters,
            resume=cfg.get("auto_resume", False) and (Path(cfg.work_dir) / "training_state.pt").is_file(),
            out_model=cfg.get("export_directory"), lr=cfg.optimizer.lr, seed=cfg.randomness.seed,
        )
