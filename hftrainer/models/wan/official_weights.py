"""Strict original-format loader for the Wan-AI releases."""

import json
from pathlib import Path

import torch
from accelerate import init_empty_weights
from safetensors.torch import load_file

from .native.wan_animate_2_dit import WanAnimate2Transformer
from .native.wan_video_animate_adapter import WanAnimateAdapter
from .native.wan_video_dit import WanModel
from .native.wan_video_dit_s2v import WanS2VModel
from .native.wan_video_vace import VaceWanModel


def read_weights(paths):
    values = {}
    for path in paths:
        if path.suffix == '.safetensors':
            part = load_file(str(path))
        else:
            try:
                part = torch.load(
                    path, map_location='cpu', weights_only=True, mmap=True
                )
            except RuntimeError as exc:
                if 'mmap' not in str(exc):
                    raise
                part = torch.load(path, map_location='cpu', weights_only=True)
            part = part.get('model_state', part)
        duplicate = values.keys() & part.keys()
        if duplicate:
            raise ValueError(f'Duplicate weights in {path}: {min(duplicate)}')
        values.update(part)
    return values


def materialize(cls, state, dtype, **kwargs):
    with init_empty_weights(include_buffers=False):
        model = cls(**kwargs)
    state = {k: v.to(dtype) if v.is_floating_point() else v for k, v in state.items()}
    model.load_state_dict(state, strict=True, assign=True)
    return model


def build_denoiser(release, cfg, state, dtype):
    task = release.task
    if task in ('animate2', 'distilled'):
        return materialize(WanAnimate2Transformer, state, dtype), None
    kwargs = {
        k: cfg[k]
        for k in (
            'dim',
            'ffn_dim',
            'freq_dim',
            'in_dim',
            'num_heads',
            'num_layers',
            'out_dim',
            'eps',
        )
    }
    kwargs.update(patch_size=(1, 2, 2), text_dim=4096)
    if task == 's2v':
        return materialize(
            WanS2VModel,
            state,
            dtype,
            **kwargs,
            cond_dim=16,
            audio_dim=1024,
            num_audio_token=4,
        ), None
    kwargs.update(
        has_image_input=release.uses_clip,
        has_image_pos_emb=task == 'flf2v',
        require_clip_embedding=release.uses_clip,
    )
    if task == 'ti2v':
        kwargs.update(
            seperated_timestep=True,
            require_vae_embedding=False,
            fuse_vae_embedding_in_latents=True,
        )
    if task in ('global', 'local'):
        kwargs.update(
            wantodance_enable_music_inject=True,
            has_ref_conv=True,
            wantodance_music_inject_layers=[0, 4, 8, 12, 16, 20, 24, 27],
            wantodance_enable_refimage=True,
            wantodance_enable_global=True,
            wantodance_enable_dynamicfps=True,
            wantodance_enable_unimodel=True,
        )
    adapter = None
    if task in ('vace', 'animate'):
        prefixes = (
            ('vace',)
            if task == 'vace'
            else (
                'pose_patch_embedding.',
                'face_adapter.',
                'face_encoder.',
                'motion_encoder.',
            )
        )
        adapter_state = {k: state.pop(k) for k in list(state) if k.startswith(prefixes)}
        if task == 'animate':
            adapter = materialize(WanAnimateAdapter, adapter_state, dtype)
        else:
            options = {
                k: cfg[k]
                for k in (
                    'dim',
                    'num_heads',
                    'ffn_dim',
                    'eps',
                    'vace_layers',
                    'vace_in_dim',
                )
            }
            adapter = materialize(VaceWanModel, adapter_state, dtype, **options)
    return materialize(WanModel, state, dtype, **kwargs), adapter


def checkpoint_root(release, path, *, revision=None, relighting=False):
    if path:
        root = Path(path).expanduser()
        if not root.is_dir():
            raise FileNotFoundError(root)
        return root
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            release.repo,
            revision=revision or release.revision,
            allow_patterns=[
                *release.assets.values(),
                *release.weights,
                'config.json',
                '*_noise_model/config.json',
                *(['relighting_lora/adapter*'] if relighting else []),
            ],
        )
    )


def load_dit(root, release, pattern, dtype):
    paths = sorted(root.glob(pattern))
    if not paths:
        raise FileNotFoundError(f'{root} has no files matching {pattern}')
    config_path = paths[0].parent / 'config.json'
    cfg = (
        {}
        if release.task in ('animate2', 'distilled')
        else json.loads(config_path.read_text())
    )
    return build_denoiser(release, cfg, read_weights(paths), dtype)


@torch.no_grad()
def merge_relighting(dit, directory):
    """Apply the optional first-party character-replacement LoRA before optimization."""
    config = json.loads((directory / 'adapter_config.json').read_text())
    state = load_file(str(directory / 'adapter_model.safetensors'))
    scale = config['lora_alpha'] / config['r']
    for key in list(state):
        if not key.endswith('.lora_A.weight'):
            continue
        base = key.removesuffix('.lora_A.weight')
        module = dit.get_submodule(base.removeprefix('base_model.model.'))
        a, b = state.pop(key), state.pop(base + '.lora_B.weight')
        module.weight.add_((b.float() @ a.float()).to(module.weight), alpha=scale)
    if state:
        raise ValueError(f'Unexpected relighting tensors: {next(iter(state))}')


def export_weights(bundle, directory):
    """Preserve original weight names and shard boundaries, including bundled adapters."""
    from shutil import copyfile
    from safetensors import safe_open
    from safetensors.torch import save_file
    from hftrainer.artifacts import write_artifact_config

    root, dest = bundle.checkpoint_dir, Path(directory)
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise FileExistsError(f'Wan export requires an empty directory: {dest}')
    for asset in bundle.release.assets.values():
        output = dest / asset
        output.parent.mkdir(parents=True, exist_ok=True)
        copyfile(root / asset, output)
    graph = bundle.denoiser
    for i, pattern in enumerate(bundle.release.weights):
        state = (graph.dit if i == 0 else graph.low_noise).state_dict()
        if i == 0:
            for adapter in (graph.vace, graph.animate_adapter):
                if adapter is not None:
                    state.update(adapter.state_dict())
        total_bytes = 0
        sources = sorted(root.glob(pattern))
        for original in sources:
            output = dest / original.relative_to(root)
            output.parent.mkdir(parents=True, exist_ok=True)
            with safe_open(original, framework='pt') as f:
                shard = {
                    k: state.pop(k).detach().to('cpu').contiguous() for k in f.keys()
                }
            total_bytes += sum(
                value.numel() * value.element_size() for value in shard.values()
            )
            save_file(shard, str(output))
            del shard
        if state:
            raise ValueError(
                f'Weights absent from the original shard layout: {next(iter(state))}'
            )
        index = sources[0].parent / 'diffusion_pytorch_model.safetensors.index.json'
        if index.is_file():
            metadata = json.loads(index.read_text())
            metadata.setdefault('metadata', {})['total_size'] = total_bytes
            (dest / index.relative_to(root)).write_text(
                json.dumps(metadata, indent=2) + '\n'
            )
    for source in [root / 'config.json', *root.glob('*_noise_model/config.json')]:
        if source.is_file():
            copyfile(source, dest / source.relative_to(root))
    config = write_artifact_config(dest, type(bundle).__name__)
    meta = json.loads(config.read_text())
    meta['_hftrainer']['release'] = bundle.release_name
    config.write_text(json.dumps(meta, indent=2) + '\n')
    return str(dest)
