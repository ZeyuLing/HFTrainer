"""Generate and decode native MAGI-2 Preview audio-video clips."""
from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from hftrainer.models.magi2_preview.network.prompts import DEFAULT_NEGATIVE_PROMPT
from hftrainer.models.magi2_preview.network.scheduler import Magi2PreviewFlowUniPC
from hftrainer.registry import PIPELINES

from .pipeline import Magi2PreviewLatentPipeline


@dataclass(frozen=True)
class Magi2PreviewMediaOutput:
    videos: torch.Tensor
    audio: torch.Tensor
    fps: float
    sampling_rate: int


@PIPELINES.register_module()
class Magi2PreviewMediaPipeline(Magi2PreviewLatentPipeline):
    def __init__(self, bundle, *, cpu_offload_device=None):
        super().__init__(bundle=bundle)
        self.device = torch.device(cpu_offload_device or next(bundle.parameters()).device)
        if self.device.type == "cuda" and self.device.index is None:
            self.devices = tuple(torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count()))
        else:
            self.devices = (self.device,)
        self.device = self.devices[0]

    def _encode_image(self, image, *, height, width):
        if not isinstance(image, Image.Image):
            with Image.open(Path(image)) as source:
                image = source.convert("RGB")
        ratio = max(height, width) / max(image.size)
        size = tuple(max(32, int(dimension * ratio) // 32 * 32) for dimension in image.size)
        image = image.convert("RGB").resize(size, Image.Resampling.LANCZOS)
        pixels = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1)
        pixels = pixels.to(self.device, dtype=torch.float32).div(127.5).sub(1)[None, :, None]
        self.bundle.video_encoder.to(self.device)
        try:
            return self.bundle.encode_reference(pixels)[0, :, 0]
        finally:
            self.bundle.video_encoder.to("cpu")

    def _refine(self, video, positive, negative, height, width, generator):
        video = F.interpolate(
            video, size=(video.shape[2] * 2 - 1, height // 16, width // 16),
            mode="trilinear", align_corners=True,
        )
        betas = torch.linspace(0.00085**0.5, 0.012**0.5, 1000, dtype=torch.float64).square()
        alpha = (1 - betas).cumprod(dim=0).float().sqrt()
        sigma = ((alpha - alpha[-1]) * (alpha[0] / (alpha[0] - alpha[-1])))[220].to(video.device)
        noise = torch.randn(video.shape, device=video.device, generator=generator)
        video = video * sigma + noise * (1 - sigma.square()).sqrt()
        solver = Magi2PreviewFlowUniPC(num_steps=5, shift=5)
        self.bundle.refiner.to(self.device)
        try:
            for _ in solver.timesteps:
                null = self.bundle.refiner(video, negative)
                conditioned = self.bundle.refiner(video, positive)
                video = solver.step(null + 2 * (conditioned - null), video)
        finally:
            self.bundle.refiner.to("cpu")
        return video

    @torch.inference_mode()
    def __call__(
        self, prompt, *, negative_prompt=DEFAULT_NEGATIVE_PROMPT, first_frame=None,
        height=256, width=448, duration=10, num_inference_steps=100, seed=42,
    ):
        if duration != 10:
            raise ValueError("The released MAGI-2 Preview supports 10-second clips")
        if min(height, width) < 16 or height % 16 or width % 16:
            raise ValueError("Preview height and width must be positive multiples of 16")
        refiner_size = (height, width) if (height, width) == (1088, 1920) else None
        if refiner_size is not None:
            height, width = 512, 896
        if first_frame is not None and "<Figure 1>" not in prompt:
            try:
                structured = json.loads(prompt)
            except ValueError:
                structured = None
            if isinstance(structured, dict):
                structured["reference_layer"] = ["The first frame refers to <Figure 1>"]
                prompt = json.dumps(structured, ensure_ascii=False)
            else:
                prompt += "reference_layer:The first frame refers to <Figure 1>"
        self.bundle.text_encoder.to(self.device)
        try:
            positive = self.bundle.encode_prompt(prompt, device=self.device)
            negative = self.bundle.encode_prompt(negative_prompt, device=self.device)
        finally:
            self.bundle.text_encoder.to("cpu")

        references = ()
        if first_frame is not None:
            ref_image = self._encode_image(first_frame, height=height, width=width)
            positions = self.bundle.tokenizer.figure_indices(self.bundle.normalize_prompt(prompt))
            positions = [index for index in positions if index < positive.shape[0]]
            features = positive[positions].mean(dim=0) if positions else positive.new_zeros(positive.shape[1])
            references = ((ref_image, features),)

        generator = torch.Generator(device=self.device).manual_seed(seed)
        self.bundle.transformer.place_layers(self.devices)
        try:
            video, audio = super().__call__(
                positive, negative, video_grid=(32, height // 16, width // 16),
                audio_length=250, seed=seed, num_inference_steps=num_inference_steps,
                reference_images=references, generator=generator,
                # The 540p base and refiner grid exceed the two-H200 activation
                # budget when the positive and negative batches run together.
                sequential_guidance=height * width >= 512 * 896,
            )
        finally:
            self.bundle.transformer.to("cpu")
        if refiner_size is not None:
            video = self._refine(video, positive, negative, *refiner_size, generator)
        self.bundle.video_decoder.decoder.to(dtype=self.bundle.transformer.config.dtype)
        self.bundle.video_decoder.to(self.device)
        try:
            dtype = next(self.bundle.video_decoder.parameters()).dtype
            frames = self.bundle.video_decoder.decode(video.to(dtype), output_offload=True)
        finally:
            self.bundle.video_decoder.to("cpu")
        frames = frames.float().mul(0.5).add(0.5).clamp(0, 1).transpose(1, 2)
        self.bundle.audio_codec.to(self.device)
        try:
            waveform = self.bundle.audio_codec.decode(audio.transpose(1, 2).float()).float().cpu()
        finally:
            self.bundle.audio_codec.to("cpu")
        from scipy.signal import resample

        samples = int(waveform.shape[-1] * (441 / 512))
        waveform = torch.from_numpy(resample(waveform.numpy(), samples, axis=-1))
        return Magi2PreviewMediaOutput(frames, waveform, fps=25.0 if refiner_size else 12.5, sampling_rate=44100)
