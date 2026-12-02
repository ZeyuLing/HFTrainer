"""Four-step reference-video rendering with optional framewise pose control."""

import math

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from hftrainer.models.minimax_h3.network.layout import (
    FPS,
    MiniMaxH3ReferenceGeometry,
    align_num_frames,
    audio_latent_num_frames,
    build_ref2va_layout,
    build_row_timesteps,
    patchify_video_latents,
    resolve_canvas_size,
    unpatchify_video_latents,
    video_latent_num_frames,
)
from hftrainer.pipelines.base_pipeline import BasePipeline
from hftrainer.registry import PIPELINES

from .pipeline import MiniMaxH3PipelineOutput, _frames_to_numpy
from .references import MiniMaxH3VideoReference


def _res_step(x, denoised, sigmas, i, previous):
    """Deterministic second-order exponential integrator (RES multistep)."""
    sigma, following = sigmas[i : i + 2]
    if previous is None or i == len(sigmas) - 2:
        return x + ((x - denoised) / sigma) * (following - sigma)
    h = sigma.log() - following.log()
    c = (sigma.log() - sigmas[i - 1].log()) / h
    phi1 = torch.expm1(-h) / -h
    b2 = ((phi1 - 1) / -h) / c
    return (-h).exp() * x + h * ((phi1 - b2) * denoised + b2 * previous)


def _rgb_stats(tensor):
    mean = tensor.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1, 1)
    std = tensor.new_tensor((0.229, 0.224, 0.225)).view_as(mean)
    return mean, std


def _latent_stats(vae, tensor):
    return tuple(
        tensor.new_tensor(vae.config[key]).reshape(1, -1, 1, 1, 1)
        for key in ("latents_mean", "latents_std")
    )


def _encode(vae, frames):
    parameter = next(vae.parameters())
    pixels = frames.permute(1, 0, 2, 3)[None].to(parameter.device)
    pixels = (pixels.float() * 2 - 1).to(parameter.dtype)
    mean, std = _rgb_stats(pixels)
    pixels = ((pixels + 1) * 0.5 - mean) / std
    z = vae.encode(pixels).latent_dist.mode().float()
    mean, std = _latent_stats(vae, z)
    return (z - mean) / std


def _decode(vae, z):
    z = z.to(next(vae.parameters()))
    mean, std = _latent_stats(vae, z)
    decoded = vae.decode(z * std + mean).sample.float()
    mean, std = _rgb_stats(z)
    return (decoded * std.float() + mean.float()).clamp_(0, 1).transpose(1, 2).cpu()


def _reference_frames(video, length):
    if not math.isclose(video.fps, FPS, abs_tol=0.01):
        raise ValueError(
            "Ref2VA Turbo expects reference and pose videos sampled at 24 fps"
        )
    if isinstance(video.frames, np.ndarray) and np.issubdtype(
        video.frames.dtype, np.floating
    ):
        frames = (video.frames[:length].clip(0, 1) * 255).astype(np.uint8)
    else:
        frames = _frames_to_numpy(video.frames)[:length]
    n = len(frames) - (len(frames) - 5) % 17
    if n < 5:
        raise ValueError("The reference video needs at least five frames")
    height, width = frames.shape[1:3]
    h, w = resolve_canvas_size(width, height)
    if h * w > height * width:
        h, w = (max(32, round(d / 32) * 32) for d in (height, width))
    if (h, w) != (height, width):
        frames = np.stack(
            [
                np.asarray(Image.fromarray(f).resize((w, h), Image.Resampling.LANCZOS))
                for f in frames[:n]
            ]
        )
    return torch.from_numpy(frames[:n]).permute(0, 3, 1, 2).float().div_(255)


def _pose_frames(video, length, height, width):
    if not math.isclose(video.fps, FPS, abs_tol=0.01):
        raise ValueError("Ref2VA Turbo expects pose video sampled at 24 fps")
    if isinstance(video.frames, np.ndarray) and np.issubdtype(
        video.frames.dtype, np.floating
    ):
        pixels = torch.from_numpy(video.frames).permute(0, 3, 1, 2)
    else:
        pixels = (
            torch.from_numpy(_frames_to_numpy(video.frames))
            .permute(0, 3, 1, 2)
            .float()
            .div_(255)
        )
    if not len(pixels):
        raise ValueError("Empty pose video")
    pixels = pixels[torch.arange(length).clamp_max(len(pixels) - 1)]
    h, w = pixels.shape[-2:]
    if w * height > width * h:
        crop = round((w - h * width / height) / 2)
        pixels = pixels[..., crop : w - crop]
    else:
        crop = round((h - w * height / width) / 2)
        pixels = pixels[..., crop : h - crop, :]
    return F.interpolate(pixels, (height, width), mode="bilinear", align_corners=False)


@PIPELINES.register_module()
class MiniMaxH3TurboPipeline(BasePipeline):
    @staticmethod
    def load_video_reference(path):
        return MiniMaxH3VideoReference.from_file(path, float_rgb=True)

    @torch.inference_mode()
    def sample(
        self,
        model,
        text,
        tags,
        reference,
        height,
        width,
        length,
        seed,
        control=None,
        pose=None,
        strength=1.0,
    ):
        device = reference.device
        frames = video_latent_num_frames(length)
        latent_h, latent_w = height // 16, width // 16
        audio_t = audio_latent_num_frames(length)
        layout_cpu = build_ref2va_layout(
            tags.cpu(),
            [MiniMaxH3ReferenceGeometry("video", *reference.shape[-3:])],
            num_latent_frames=frames,
            latent_height=latent_h,
            latent_width=latent_w,
            num_audio_latents=audio_t,
        )
        layout = layout_cpu.to(device)
        text = model.token_refiner(
            model.context_embedder(text.to(model.context_embedder.weight))
        )
        shape = (1, model.config.in_channels, frames, latent_h, latent_w)
        rng = torch.Generator("cpu").manual_seed(seed)
        video = patchify_video_latents(torch.randn(shape, generator=rng).to(device))[0]
        noise = torch.randn(1, 32, 2, audio_t, generator=rng)
        audio = noise[0].permute(1, 2, 0).reshape(-1, 32).to(device)
        ref = patchify_video_latents(reference)[0]
        rng.manual_seed(seed)
        ref = 0.999 * ref + 0.001 * torch.randn(ref.shape, generator=rng).to(device)
        hint = patchify_video_latents(pose)[0] if pose is not None else None

        base = torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0], device=device)
        sigmas = 12 * base / (1 + 11 * base)
        previous_v = previous_a = None
        for i, sigma in enumerate(sigmas[:-1]):
            # The packed sampler carries audio at shift_video / shift_audio = 4.
            base_sigma = sigma / (12 - 11 * sigma)
            audio_sigma = 3 * base_sigma / (1 + 2 * base_sigma)
            times, inverse = build_row_timesteps(
                layout_cpu,
                video_timestep=float(1 - sigma),
                audio_timestep=float(1 - audio_sigma),
            )
            audio_input = audio.bfloat16() * (audio_sigma / sigma).bfloat16()
            v, a = model.velocity(
                torch.cat((ref, video.bfloat16().float())),
                audio_input.float(),
                text,
                layout,
                times.to(device),
                inverse.to(device),
                control,
                hint,
                strength,
            )
            dv = video + sigma * v.bfloat16().float()
            audio_direction = (
                3 * audio_input + (1 + 3 * audio_sigma).bfloat16() * a.bfloat16()
            )
            da = audio + sigma * audio_direction.float()
            video = _res_step(video, dv, sigmas, i, previous_v)
            audio = _res_step(audio, da, sigmas, i, previous_a)
            previous_v, previous_a = dv, da
        return unpatchify_video_latents(
            video,
            channels=shape[1],
            num_frames=frames,
            height=latent_h,
            width=latent_w,
            patch_size=(1, 2, 2),
        )

    @torch.inference_mode()
    def __call__(
        self,
        prompt,
        *,
        references,
        pose_video=None,
        pose_strength=1.0,
        height=544,
        width=960,
        num_frames=None,
        duration=None,
        seed=42,
        mode="ref2va",
        num_inference_steps=4,
    ):
        if mode != "ref2va" or num_inference_steps != 4:
            raise ValueError("The Turbo adapter uses four Ref2VA denoising steps")
        if len(references) != 1 or not isinstance(
            references[0], MiniMaxH3VideoReference
        ):
            raise ValueError("Supply one body-motion reference video")
        if min(height, width) <= 0 or height % 32 or width % 32:
            raise ValueError("Target dimensions must be positive multiples of 32")
        if duration is not None and num_frames is not None:
            raise ValueError("Specify duration or num_frames, once")
        if references[0].has_audio:
            raise ValueError(
                "Use a silent motion reference for this video-only workflow"
            )
        if not math.isfinite(pose_strength) or pose_strength < 0:
            raise ValueError("Pose strength must be finite and nonnegative")
        length = align_num_frames(
            num_frames
            if num_frames is not None
            else round(duration * FPS)
            if duration is not None
            else len(references[0].frames)
        )
        frames = _reference_frames(references[0], length)
        # Encode the reference first, matching the release's cuDNN initialization
        # before the visual patch projection runs in the text encoder.
        vae = self.bundle.load_codec()
        reference = _encode(vae, frames)
        presentation = self.bundle.processor.encode_presentation(
            prompt, mode="ref2va", references=[MiniMaxH3VideoReference(frames, FPS)]
        )
        encoder = self.bundle.load_text()
        text = encoder.encode(
            presentation.token_ids,
            processor=self.bundle.processor,
            vision_inputs=presentation.vision_inputs,
            dtype=torch.bfloat16,
        )
        del encoder
        hint = (
            _encode(vae, _pose_frames(pose_video, length, height, width))
            if pose_video is not None
            else None
        )
        model = self.bundle.load_denoiser()
        control = self.bundle.load_pose(model.config) if hint is not None else None
        z = self.sample(
            model,
            text,
            torch.tensor(presentation.token_tags),
            reference,
            height,
            width,
            length,
            seed,
            control,
            hint,
            pose_strength,
        )
        del model, control
        return MiniMaxH3PipelineOutput(
            videos=_decode(vae, z),
            audio=None,
            num_frames=length,
            height=height,
            width=width,
            seed=seed,
            video_latents=z.cpu(),
        )
