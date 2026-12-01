"""Seeded T2V-with-audio sampling in latent space using cached text conditioning."""
import torch
from torch.nn import functional as F

from hftrainer.models.magi2_preview.network.scheduler import Magi2PreviewFlowUniPC
from hftrainer.pipelines.base_pipeline import BasePipeline
from hftrainer.registry import PIPELINES


@PIPELINES.register_module()
class Magi2PreviewLatentPipeline(BasePipeline):
    @torch.no_grad()
    def __call__(
        self,
        prompt_embeds: torch.Tensor,
        negative_prompt_embeds: torch.Tensor,
        *,
        video_grid: tuple[int, int, int],
        audio_length: int,
        seed: int = 42,
        num_inference_steps: int = 100,
        shift: float = 7.0,
        video_guidance: float = 5.0,
        audio_guidance: float = 7.0,
        reference_images=(),
        generator=None,
        sequential_guidance=False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample a single clip as video BCTHW and audio BLC latent tensors."""
        config = self.bundle.transformer.config
        device = next(self.bundle.parameters()).device
        if len(video_grid) != 3 or min(*video_grid, audio_length) < 1:
            raise ValueError("Expected positive video (T, H, W) and audio latent dimensions")
        if any(prompt.ndim != 2 or prompt.shape[1] != config.text_in_channels
               for prompt in (prompt_embeds, negative_prompt_embeds)):
            raise ValueError("Expected separate positive and negative [tokens, channels] embeddings")
        lengths = (prompt_embeds.shape[0], negative_prompt_embeds.shape[0])
        text = torch.stack([
            F.pad(prompt.to(device), (0, 0, 0, max(lengths) - prompt.shape[0]))
            for prompt in (prompt_embeds, negative_prompt_embeds)
        ])

        generator = generator if generator is not None else torch.Generator(device=device).manual_seed(seed)
        video = torch.randn(1, config.video_in_channels, *video_grid, generator=generator, device=device)
        audio = torch.randn(1, audio_length, config.audio_in_channels, generator=generator, device=device)
        video_scheduler = Magi2PreviewFlowUniPC(num_inference_steps, shift)
        audio_scheduler = Magi2PreviewFlowUniPC(num_inference_steps, shift)
        for timestep in video_scheduler.timesteps:
            time = timestep.to(device=device, dtype=video.dtype).expand(2) / 1000
            if sequential_guidance:
                video_cond, audio_cond = self.bundle.predict_velocity(
                    video, audio, text[:1], time[:1], lengths[:1], reference_images,
                )
                video_null, audio_null = self.bundle.predict_velocity(
                    video, audio, text[1:], time[1:], lengths[1:], reference_images,
                )
            else:
                video_flow, audio_flow = self.bundle.predict_velocity(
                    video.expand(2, -1, -1, -1, -1),
                    audio.expand(2, -1, -1),
                    text,
                    time,
                    lengths,
                    reference_images,
                )
                video_cond, video_null = video_flow[:1], video_flow[1:]
                audio_cond, audio_null = audio_flow[:1], audio_flow[1:]
            video = video_scheduler.step(video_null + video_guidance * (video_cond - video_null), video)
            audio = audio_scheduler.step(audio_null + audio_guidance * (audio_cond - audio_null), audio)
        return video, audio
