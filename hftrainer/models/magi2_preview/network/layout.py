# Copyright (c) 2026 SandAI. All Rights Reserved.
# Adapted from SandAI MAGI-2-preview (Apache-2.0). See ../UPSTREAM.md.
import math

import torch
from torch.nn import functional as F

from .configuration import Magi2PreviewConfig
from .transformer import PackedMagi2Tokens


def _grid(shape, reference, device, dtype, time_offset=0):
    time, height, width = [torch.arange(size, device=device, dtype=dtype) for size in shape]
    position = torch.stack(torch.meshgrid(time + time_offset, height, width, indexing="ij"), dim=-1)
    metadata = torch.tensor((*shape, *reference), device=device, dtype=dtype)
    position = position.reshape(-1, 3)
    return torch.cat((position, metadata.expand(position.shape[0], -1)), dim=-1)


def _time_embedding(timesteps, width):
    if width <= 1:
        return timesteps[:, None][:, :width]
    half = width // 2
    frequencies = torch.exp(
        -math.log(10000) * torch.arange(half, device=timesteps.device, dtype=torch.float32) / half
    )
    angles = timesteps.float()[:, None] * 1000 * frequencies
    return F.pad(torch.cat((angles.cos(), angles.sin()), dim=-1), (0, width % 2))


def pack_t2av(
    config: Magi2PreviewConfig,
    video: torch.Tensor,
    audio: torch.Tensor,
    text: torch.Tensor,
    timestep: torch.Tensor,
    text_lengths: tuple[int, ...] | None = None,
    reference_images=(),
) -> PackedMagi2Tokens:
    """Pack T2V-with-audio latents and cached text features using the Preview layout.

    Video is BCTHW, audio is BLC, text is BLC, and timestep is normalized to [0, 1].
    """
    if video.ndim != 5 or audio.ndim != 3 or text.ndim != 3 or timestep.ndim != 1:
        raise ValueError("Expected video BCTHW, audio BLC, text BLC, and timestep B")
    batch, video_channels, frames, height, width = video.shape
    if batch == 0 or (audio.shape[0], text.shape[0], timestep.shape[0]) != (batch, batch, batch):
        raise ValueError("MAGI-2 latent and feature batch sizes must match and be nonempty")
    if (video_channels, audio.shape[-1], text.shape[-1]) != (
        config.video_in_channels, config.audio_in_channels, config.text_in_channels
    ):
        raise ValueError("MAGI-2 latent and text channels must match the transformer config")
    if min(frames, height, width) <= 0:
        raise ValueError("Video requires a nonempty latent grid")
    if text_lengths is None:
        text_lengths = (text.shape[1],) * batch
    if len(text_lengths) != batch or any(not 0 <= size <= text.shape[1] for size in text_lengths):
        raise ValueError("Expected one valid text length per latent sample")
    if any(tensor.device != video.device for tensor in (audio, text, timestep)):
        raise ValueError("All MAGI-2 inputs must be on the same device")

    audio_length = audio.shape[1]
    video_shape = (frames, height, width)
    video_grid = _grid(video_shape, video_shape, video.device, video.dtype)
    audio_grid = _grid(
        (audio_length, 1, 1), ((audio_length - 1) // 8 + 1, 1, 1), video.device, video.dtype
    )
    for image, marker in reference_images:
        if image.ndim != 3 or image.shape[0] != video_channels or min(image.shape[1:]) < 1:
            raise ValueError("A reference image latent must be [channels, height, width]")
        if marker.shape != (text.shape[-1],):
            raise ValueError("Reference marker channels must match the text encoder")
        if image.device != video.device or marker.device != video.device:
            raise ValueError("Reference image latents and markers must share the video device")
    feature_width = max(video_channels, audio.shape[-1], text.shape[-1])
    features, coordinates, modalities, time, lengths = [], [], [], [], []
    for index, text_length in enumerate(text_lengths):
        video_tokens = video[index].flatten(1).T
        coordinates.extend((video_grid, audio_grid, _grid(
            (text_length, 1, 1), (1, 1, 1), video.device, video.dtype, -text_length
        )))
        chunks = (video_tokens, audio[index], text[index, :text_length])
        for modality, tokens in enumerate(chunks):
            count = tokens.shape[0]
            features.append(F.pad(tokens.to(video.dtype), (0, feature_width - tokens.shape[1])))
            modalities.append(torch.full((count,), modality, dtype=torch.long, device=video.device))
            t = timestep[index].to(video.dtype)
            time.append(t.expand(count) if modality < 2 else t.new_zeros(count))
        sample_length = video_tokens.shape[0] + audio_length + text_length
        for ref_index, (image, marker) in enumerate(reference_images):
            _, ref_h, ref_w = image.shape
            offset = frames + 2 + ref_index
            coordinates.append(video.new_tensor([[offset, -1, -1, 1, ref_h, ref_w, 1, ref_h, ref_w]]))
            coordinates.append(_grid((1, ref_h, ref_w), (1, ref_h, ref_w), video.device, video.dtype, offset))
            image_tokens = image.flatten(1).T.to(video.dtype)
            features.extend((
                F.pad(marker.to(video.dtype)[None], (0, feature_width - marker.shape[-1])),
                F.pad(image_tokens, (0, feature_width - video_channels)),
            ))
            modalities.extend((
                torch.full((1,), 2, dtype=torch.long, device=video.device),
                torch.zeros(image_tokens.shape[0], dtype=torch.long, device=video.device),
            ))
            time.append(video.new_zeros(1 + image_tokens.shape[0]))
            sample_length += 1 + image_tokens.shape[0]
        lengths.append(sample_length)
    return PackedMagi2Tokens(
        torch.cat(features), torch.cat(coordinates), torch.cat(modalities),
        tuple(lengths), _time_embedding(torch.cat(time), config.time_channels)
    )


def unpack_t2av(prediction, packed: PackedMagi2Tokens, video_shape, audio_shape):
    batch, channels, frames, height, width = video_shape
    token_count = frames * height * width
    video, audio = [], []
    for sample in prediction.split(packed.lengths):
        video.append(sample[:token_count, :channels].T.reshape(channels, frames, height, width))
        audio.append(sample[token_count:token_count + audio_shape[1], :audio_shape[2]])
    return torch.stack(video).reshape(video_shape), torch.stack(audio).reshape(audio_shape)
