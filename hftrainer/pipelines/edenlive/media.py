"""Decode and encode the media consumed by the EdenLive renderer."""

from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image


def read_video(path, *, height=None, width=None, frames=None):
    data = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate or stream.guessed_rate)
        for frame in container.decode(stream):
            image = frame.to_image()
            size = (width or image.width, height or image.height)
            if image.size != size:
                image = image.resize(size, Image.Resampling.BILINEAR)
            data.append(np.asarray(image))
            if frames is not None and len(data) == frames:
                break
    if not data or (frames is not None and len(data) != frames):
        raise ValueError(f"Too few decodable frames in {path}")
    return torch.from_numpy(np.stack(data)).permute(3, 0, 1, 2)[None].float() / 255, fps


def read_proxy(path, reference, *, height=None, width=None, frames=None):
    video, fps = read_video(path, height=height, width=width, frames=frames)
    with Image.open(reference) as image:
        first = np.array(image.convert("RGB").resize((video.shape[-1], video.shape[-2]), Image.Resampling.BILINEAR))
    return video, torch.from_numpy(first).permute(2, 0, 1)[None].float() / 255, fps


def write_video(path, result, fps):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    frames = (result[0].permute(1, 2, 3, 0) * 255).round().byte().cpu().numpy()
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=Fraction(str(fps)).limit_denominator(100_000))
        stream.width, stream.height = frames.shape[2], frames.shape[1]
        stream.pix_fmt = "yuv420p"
        for rgb in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def run_cli(pipeline, args):
    if not (args.input and args.first_frame and args.prompt and args.output):
        raise ValueError(
            "proxy_to_video requires --input, --first-frame, --prompt and --output"
        )
    proxy, first, fps = read_proxy(
        args.input,
        args.first_frame,
        height=args.height,
        width=args.width,
        frames=args.num_frames,
    )
    result = pipeline(
        args.prompt,
        proxy,
        first,
        steps=args.num_steps or (40 if pipeline.bundle.model_size == "14b" else 48),
        seed=42 if args.seed is None else args.seed,
        negative_prompt=args.negative_prompt or "",
    )
    write_video(args.output, result, args.frame_rate or fps)
    return {"output_path": args.output}
