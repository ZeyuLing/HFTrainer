"""Aligned Wan conditions shared by training manifests and inference requests."""

from pathlib import Path
from itertools import islice

import numpy as np
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from hftrainer.registry import DATASETS


_IMAGES = {
    'input_image',
    'end_image',
    'vace_reference_image',
    'animate2_reference_image',
    'wantodance_reference_image',
}
_VIDEOS = {
    'vace_video',
    'vace_video_mask',
    's2v_pose_video',
    'animate_face_video',
    'animate_pose_video',
    'animate_inpaint_video',
    'animate_mask_video',
    'animate2_reference_video',
    'wantodance_keyframes',
}
_FIELDS = {
    't2v': (),
    'i2v': ('input_image',),
    'flf2v': ('input_image', 'end_image'),
    'ti2v': ('input_image',),
    'vace': ('vace_video', 'vace_video_mask', 'vace_reference_image', 'vace_scale'),
    's2v': ('input_image', 'input_audio', 's2v_pose_video'),
    'animate': (
        'input_image',
        'animate_pose_video',
        'animate_face_video',
        'animate_inpaint_video',
        'animate_mask_video',
    ),
    'animate2': (
        'animate2_reference_image',
        'animate2_reference_video',
        'animate2_prompt_ref',
    ),
    'local': (
        'wantodance_reference_image',
        'wantodance_music_path',
        'wantodance_keyframes',
        'wantodance_keyframes_mask',
    ),
}
_FIELDS['distilled'] = _FIELDS['animate2']
_FIELDS['global'] = _FIELDS['local']


def waveform(path, sample_rate=16000):
    import av
    from av.audio.resampler import AudioResampler

    resampler = AudioResampler(format='fltp', layout='mono', rate=sample_rate)
    with av.open(str(path)) as container:
        chunks = [
            f.to_ndarray().ravel()
            for frame in container.decode(audio=0)
            for f in resampler.resample(frame)
        ]
        chunks.extend(f.to_ndarray().ravel() for f in resampler.resample(None))
    if not chunks:
        raise ValueError(f'Empty audio file: {path}')
    return np.concatenate(chunks)


def _image(value, root, size, mask=False, pad=False):
    if isinstance(value, Image.Image):
        frame = value.convert('RGB')
    else:
        with Image.open(root / value) as image:
            frame = image.convert('RGB')
    if pad:
        return ImageOps.pad(
            frame, size, method=Image.Resampling.BILINEAR, color='white'
        )
    return frame.resize(
        size, Image.Resampling.NEAREST if mask else Image.Resampling.LANCZOS
    )


def _frames(value, root, size, count, mask=False, *, alternate_count=None):
    if isinstance(value, (str, Path)) and Path(value).suffix.lower() in {
        '.png',
        '.jpg',
        '.jpeg',
        '.webp',
    }:
        value = [value]
    if isinstance(value, (tuple, list)):
        frames = [_image(frame, root, size, mask) for frame in value[:count]]
    else:
        import av

        with av.open(str(root / value)) as container:
            frames = [
                _image(frame.to_image(), root, size, mask)
                for frame in islice(container.decode(video=0), count)
            ]
    if len(frames) != count and len(frames) != alternate_count:
        raise ValueError(f'Expected {count} aligned frames, received {len(frames)}')
    return frames


def prepare_media(row, root, release, *, training=False):
    data = dict(row)
    task = release.task
    allowed = {'prompt', 'height', 'width', 'num_frames', 'tiled', *_FIELDS[task]}
    allowed.update(
        {'video'}
        if training
        else {'seed', 'negative_prompt', 'num_inference_steps', 'guidance_scale'}
    )
    unknown = data.keys() - allowed
    if unknown:
        raise ValueError(f'Unsupported fields for {task}: {sorted(unknown)}')
    if not isinstance(data.get('prompt'), str):
        raise ValueError('Wan requires a prompt string')
    h, w, n = (
        data.setdefault(k, v)
        for k, v in (
            ('height', release.height),
            ('width', release.width),
            ('num_frames', release.frames),
        )
    )
    stride = 32 if task == 'ti2v' else 16
    if min(h, w, n) <= 0 or h % stride or w % stride or (n - 1) % 4:
        raise ValueError(
            f'Expected positive dimensions divisible by {stride} and 4k+1 frames'
        )
    if task in ('global', 'local') and (h // 16) * (w // 16) % 8:
        raise ValueError('Dancer requires a spatial patch count divisible by eight')
    if n == 1 and task in ('flf2v', 's2v'):
        raise ValueError(f'{task} needs at least five frames')

    if training:
        if 'video' not in data:
            raise ValueError('A training row needs a target video')
        sparse_count = (n - 1) // 4 + 1 if task == 'global' else None
        target = _frames(
            data.pop('video'), root, (w, h), n, alternate_count=sparse_count
        )
        data['input_video'] = (
            target[::4] if task == 'global' and len(target) == n else target
        )
        if task in ('i2v', 'flf2v', 's2v'):
            data.setdefault('input_image', data['input_video'][0])
        if task == 'flf2v':
            data.setdefault('end_image', data['input_video'][-1])

    required = {
        'i2v': ('input_image',),
        'flf2v': _FIELDS['flf2v'],
        's2v': ('input_image', 'input_audio'),
        'animate': _FIELDS['animate'][:3],
        'animate2': _FIELDS['animate2'][:2],
        'distilled': _FIELDS['animate2'][:2],
        'local': _FIELDS['local'][:3],
        'global': _FIELDS['local'][:2],
    }
    for field in required.get(task, ()):
        if data.get(field) is None:
            raise ValueError(f'{task} requires {field}')
    if ('animate_inpaint_video' in data) != ('animate_mask_video' in data):
        raise ValueError(
            'Animate replacement requires the background and mask together'
        )

    for key in _IMAGES & data.keys():
        source = data[key]
        if key == 'vace_reference_image' and isinstance(source, list):
            if not source:
                raise ValueError('Empty VACE reference image list')
            data[key] = [_image(x, root, (w, h), pad=True) for x in source]
        else:
            data[key] = _image(source, root, (w, h), pad=key == 'vace_reference_image')
    if 'wantodance_keyframes' in data:
        mask = data.setdefault(
            'wantodance_keyframes_mask', [int(i % 4 == 0) for i in range(n)]
        )
        if len(mask) != n or any(v not in (0, 1) for v in mask):
            raise ValueError(
                'Dancer requires a binary keyframe mask with one value per frame'
            )
        frames = _frames(
            data['wantodance_keyframes'], root, (w, h), n, alternate_count=sum(mask)
        )
        if len(frames) != n:
            sparse = iter(frames)
            blank = Image.new('RGB', (w, h))
            frames = [next(sparse) if selected else blank for selected in mask]
        data['wantodance_keyframes'] = frames
    for key in (_VIDEOS - {'wantodance_keyframes'}) & data.keys():
        size = (512, 512) if key == 'animate_face_video' else (w, h)
        data[key] = _frames(data[key], root, size, n, 'mask' in key)
    if 'input_audio' in data:
        data['input_audio'] = waveform(root / data['input_audio'])
        data['audio_sample_rate'] = 16000
    if 'wantodance_music_path' in data:
        data['wantodance_music_path'] = str(root / data['wantodance_music_path'])
    if task == 'global' and 'wantodance_keyframes' not in data:
        data['wantodance_keyframes'] = [data['wantodance_reference_image']] + [
            Image.new('RGB', (w, h))
        ] * (n - 1)
        if 'wantodance_keyframes_mask' in data:
            raise ValueError('A custom Dancer keyframe mask requires keyframes')
        data['wantodance_keyframes_mask'] = [1] + [0] * (n - 1)
    return data


@DATASETS.register_module()
class WanManifestDataset(Dataset):
    def __init__(self, manifest):
        path = Path(manifest).expanduser().resolve()
        self.root = str(path.parent)
        self.rows = [line for line in path.read_text().splitlines() if line.strip()]
        if not self.rows:
            raise ValueError(f'Empty Wan manifest: {path}')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return dict(root=self.root, row=self.rows[index])
