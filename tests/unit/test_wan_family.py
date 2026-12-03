"""Exercise the shared conditioning, real DiT blocks, loss and sampler at CPU scale."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

pytest.importorskip('einops')
pytest.importorskip('torch.nn.attention.flex_attention')

from hftrainer.models.wan.family import Denoiser
from hftrainer.models.wan.native.wan_video_dit import WanModel
from hftrainer.models.wan.native.wan_video_vace import VaceWanModel
from hftrainer.models.wan.releases import RELEASES
from hftrainer.pipelines.wan.family import WanFamilyPipeline
from hftrainer.trainers.wan.family import WanFamilyTrainer
from hftrainer.datasets.text_to_video.wan_media import prepare_media


class Clip(nn.Module):
    def encode_image(self, images):
        return images[0].mean().expand(1, 257, 1280)


class Text(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(4, 16)

    def forward(self, ids, mask):
        return self.token_embedding(ids)


class Codec(nn.Module):
    def __init__(self, compression):
        super().__init__()
        self.upsampling_factor = compression
        self.model = SimpleNamespace(z_dim=48 if compression == 16 else 16)

    def encode(self, videos, device, *args, **kwargs):
        x = torch.stack(list(videos)).mean(1, keepdim=True)[:, :, ::4]
        x = F.avg_pool3d(x, (1, self.upsampling_factor, self.upsampling_factor))
        return x.repeat(1, self.model.z_dim, 1, 1, 1)

    def decode(self, latents, device, **kwargs):
        _, _, t, h, w = latents.shape
        return F.interpolate(
            latents[:, :3],
            ((t - 1) * 4 + 1, h * self.upsampling_factor, w * self.upsampling_factor),
        )


class TinyBundle(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.release = r = RELEASES[name]
        self.vae = Codec(16 if r.task == 'ti2v' else 8)
        self.text_encoder = Text()
        self.image_encoder = Clip() if r.uses_clip else None
        self.audio_encoder = None
        kwargs = dict(dim=32, ffn_dim=48, num_heads=4, patch_size=(1, 2, 2), eps=1e-6)
        channels = self.vae.model.z_dim
        dit_args = dict(
            **kwargs,
            in_dim=36 if r.task in ('i2v', 'flf2v') else channels,
            out_dim=channels,
            text_dim=16,
            freq_dim=16,
            num_layers=2,
            has_image_input=r.uses_clip,
            has_image_pos_emb=r.task == 'flf2v',
            require_clip_embedding=r.uses_clip,
            seperated_timestep=r.task == 'ti2v',
            fuse_vae_embedding_in_latents=r.task == 'ti2v',
        )
        if r.task in ('animate2', 'distilled'):
            from hftrainer.models.wan.native.wan_animate_2_dit import (
                WanAnimate2Transformer,
            )

            dit = WanAnimate2Transformer(
                dim=32, num_heads=4, ffn_dim=48, num_layers=1, freq_dim=16, text_dim=16
            )
        else:
            dit = WanModel(**dit_args)
        vace = VaceWanModel(**kwargs, vace_layers=(0, 1)) if r.task == 'vace' else None
        self.denoiser = Denoiser(
            dit, WanModel(**dit_args) if r.boundary else None, vace, None, r.boundary
        )

    @staticmethod
    def tokenizer(prompt, **kwargs):
        ids = torch.ones(1, 512, dtype=torch.long)
        return ids, ids


@pytest.mark.parametrize(
    'name',
    [
        'Wan2.1-T2V-14B',
        'Wan2.1-I2V-14B-480P',
        'Wan2.1-FLF2V-14B-720P',
        'Wan2.1-VACE-1.3B',
        'Wan2.2-T2V-A14B',
        'Wan2.2-I2V-A14B',
        'Wan2.2-TI2V-5B',
        'Wan2.2-Animate-2-14B-Distilled',
    ],
)
def test_task_training_and_sampling(name, tmp_path):
    torch.manual_seed(23)
    bundle = TinyBundle(name)
    r = bundle.release
    for i in range(5):
        Image.new('RGB', (32, 32), (i * 50, 42, 93)).save(tmp_path / f'{i}.png')
    files = [f'{i}.png' for i in range(5)]
    row = dict(prompt='test', num_frames=5, width=32, height=32)
    if r.task in ('flf2v', 'ti2v', 'i2v'):
        row['input_image'] = files[0]
    if r.task == 'distilled':
        row.update(animate2_reference_image=files[0], animate2_reference_video=files)
    if r.task == 'flf2v':
        row['end_image'] = files[-1]
    if r.task == 'vace':
        row.update(
            vace_reference_image=files[:3], vace_video=files, vace_video_mask=files
        )
    trainer = WanFamilyTrainer(bundle)
    result = trainer.train_step(
        dict(row=[json.dumps(dict(row, video=files))], root=[str(tmp_path)])
    )
    result['loss'].backward()
    assert torch.isfinite(result['loss'])
    assert any(p.grad is not None for p in bundle.denoiser.parameters())
    if r.task == 'vace':
        assert bundle.denoiser.vace.vace_patch_embedding.weight.grad.abs().sum() > 0
    seen = []
    if r.boundary:
        for key in ('dit', 'low_noise'):
            getattr(bundle.denoiser, key).patch_embedding.register_forward_hook(
                lambda *_, key=key: seen.append(key)
            )
    pipe = WanFamilyPipeline(bundle)
    out = pipe(dict(row, num_inference_steps=4, guidance_scale=1.0, seed=11), tmp_path)
    assert out.shape == (1, 5, 3, 32, 32) and torch.isfinite(out).all()
    if r.boundary:
        assert set(seen) == {'dit', 'low_noise'}
    if r.task == 'vace':
        without_control = pipe(
            dict(
                prompt='test',
                height=32,
                width=32,
                num_frames=5,
                num_inference_steps=4,
                guidance_scale=1.0,
                seed=11,
            ),
            tmp_path,
        )
        assert not torch.allclose(out, without_control)


@pytest.mark.parametrize(
    'name,field',
    [
        ('Wan2.1-FLF2V-14B-720P', 'input_image'),
        ('Wan2.2-S2V-14B', 'input_image'),
        ('Wan2.2-Animate-14B', 'input_image'),
        ('Wan2.2-Animate-2-14B', 'animate2_reference_image'),
        ('Wan-Dancer-14B-Local', 'wantodance_reference_image'),
    ],
)
def test_missing_condition_fails_before_sampling(name, field):
    with pytest.raises(ValueError, match=field):
        prepare_media({'prompt': ''}, Path('.'), RELEASES[name])


def test_native_graphs_match_pinned_official_tensor_headers(monkeypatch):
    import hashlib
    from hftrainer.models.wan import official_weights

    # Generated from the key names and shapes in all shards at RELEASES' pinned revisions.
    path = Path(__file__).parents[1] / 'fixtures/wan/denoiser_schemas.json'
    expected = json.loads(path.read_text())
    assert expected.keys() == RELEASES.keys()

    def allocate_meta(cls, state, dtype, **kwargs):
        with torch.device('meta'):
            return cls(**kwargs)

    monkeypatch.setattr(official_weights, 'materialize', allocate_meta)
    for name, release in RELEASES.items():
        spec = expected[name]
        dit, adapter = official_weights.build_denoiser(
            release, spec['config'], {}, torch.float32
        )
        shapes = {
            k: list(v.shape)
            for m in (dit, adapter)
            if m is not None
            for k, v in m.state_dict().items()
        }
        serialized = json.dumps(shapes, sort_keys=True, separators=(',', ':')).encode()
        assert len(shapes) == spec['tensors'], name
        assert hashlib.sha256(serialized).hexdigest() == spec['sha256'], name


@pytest.mark.parametrize(
    'name', ['Wan2.2-S2V-14B', 'Wan-Dancer-14B-Global', 'Wan-Dancer-14B-Local']
)
def test_audio_conditioned_flow(name, tmp_path, monkeypatch):
    import wave

    pytest.importorskip('av')
    from hftrainer.models.wan.native.conditions import (
        WanVideoUnit_WanToDance_ProcessInputs,
    )
    from hftrainer.models.wan.native.wan_video_dit_s2v import WanS2VModel

    bundle = TinyBundle(name)
    torch.manual_seed(10)
    r = bundle.release
    kwargs = dict(
        dim=32,
        ffn_dim=64,
        num_heads=4,
        patch_size=(1, 2, 2),
        eps=1e-6,
        text_dim=16,
        freq_dim=16,
        num_layers=2,
        out_dim=16,
    )
    frame = tmp_path / 'ref.jpg'
    Image.new('RGB', (64, 64), 'red').save(frame)
    wavpath = tmp_path / 'clip.wav'
    with wave.open(str(wavpath), 'wb') as wav:
        wav.setparams((1, 2, 16000, 0, 'NONE', ''))
        wav.writeframes(bytes(32000))
    n = 5
    row = dict(prompt='dance', height=64, width=64, num_frames=n)
    if r.task == 's2v':
        dit = WanS2VModel(
            **kwargs,
            in_dim=16,
            cond_dim=16,
            audio_dim=16,
            num_audio_token=4,
            audio_inject_layers=(0,),
        )

        class Speech(nn.Module):
            def get_audio_feats_per_inference(
                self, audio, rate, processor, *, fps, batch_frames, dtype, device
            ):
                return [torch.ones(1, 25, 16, batch_frames, device=device, dtype=dtype)]

        bundle.audio_encoder = Speech()
        row.update(input_image=frame.name, input_audio=wavpath.name)
    else:
        dit = WanModel(
            **kwargs,
            in_dim=36,
            has_image_input=True,
            wantodance_enable_music_inject=True,
            wantodance_music_inject_layers=(0,),
            wantodance_enable_refimage=True,
            has_ref_conv=True,
            wantodance_enable_global=True,
            wantodance_enable_dynamicfps=True,
            wantodance_enable_unimodel=True,
        )
        # Exercise the music network with an already extracted onset/MFCC/chroma/beat sequence.
        monkeypatch.setattr(
            WanVideoUnit_WanToDance_ProcessInputs,
            'get_music_base_feature',
            lambda self, path: torch.ones(16, 35),
        )
        row.update(
            wantodance_reference_image=frame.name, wantodance_music_path=wavpath.name
        )
        if r.task == 'local':
            row.update(
                wantodance_keyframes=[frame.name] * n,
                wantodance_keyframes_mask=[1, 0, 0, 0, 1],
            )
    bundle.denoiser = Denoiser(dit, None, None, None, 0)
    if r.task == 'global':
        bundle.vae.encode_framewise = lambda video, device: torch.cat(
            [bundle.vae.encode(f, device) for f in video.split(1, dim=2)], dim=2
        )
        bundle.vae.decode_framewise = lambda latents, device: torch.cat(
            [bundle.vae.decode(f, device) for f in latents.split(1, dim=2)], dim=2
        )
    target_count = 2 if r.task == 'global' else n
    batch = dict(
        row=[json.dumps(dict(row, video=[frame.name] * target_count))],
        root=[str(tmp_path)],
    )
    loss = WanFamilyTrainer(bundle).train_step(batch)['loss']
    loss.backward()
    assert torch.isfinite(loss)
    out = WanFamilyPipeline(bundle)(
        dict(row, num_inference_steps=1, guidance_scale=1), tmp_path
    )
    assert out.shape == (1, target_count - int(r.task == 's2v'), 3, 64, 64)


def test_animate_replacement_conditions(tmp_path):
    from hftrainer.models.wan.native.wan_video_animate_adapter import (
        FaceAdapter,
        FaceEncoder,
        WanAnimateAdapter,
    )

    class MotionFeatures(nn.Module):
        def get_motion(self, images):
            return images.mean(dim=(1, 2, 3))[:, None].expand(-1, 512)

    bundle = TinyBundle('Wan2.2-Animate-14B')
    adapter = WanAnimateAdapter.__new__(WanAnimateAdapter)
    nn.Module.__init__(adapter)
    adapter.motion_encoder = MotionFeatures()
    adapter.pose_patch_embedding = nn.Conv3d(16, 32, (1, 2, 2), (1, 2, 2))
    adapter.face_adapter = FaceAdapter(hidden_dim=32, heads_num=4, num_adapter_layers=1)
    adapter.face_encoder = FaceEncoder(in_dim=512, hidden_dim=32, num_heads=4)
    bundle.denoiser.animate_adapter = adapter
    bundle.denoiser.dit.patch_embedding = nn.Conv3d(36, 32, (1, 2, 2), (1, 2, 2))
    frame = tmp_path / 'frame.png'
    Image.new('RGB', (32, 32), 'blue').save(frame)
    frames = [frame.name] * 5
    row = dict(
        prompt='walk',
        input_image=frame.name,
        height=32,
        width=32,
        num_frames=5,
        animate_face_video=frames,
        animate_pose_video=frames,
        animate_inpaint_video=frames,
        animate_mask_video=frames,
    )
    batch = dict(row=[json.dumps(dict(row, video=frames))], root=[str(tmp_path)])
    loss = WanFamilyTrainer(bundle).train_step(batch)['loss']
    loss.backward()
    assert torch.isfinite(loss) and adapter.pose_patch_embedding.weight.grad is not None
    out = WanFamilyPipeline(bundle)(
        dict(row, num_inference_steps=1, guidance_scale=1), tmp_path
    )
    assert out.shape == (1, 5, 3, 32, 32)


def test_tuned_vace_export_preserves_shards_and_dispatch(tmp_path):
    from safetensors.torch import save_file

    from hftrainer.artifacts import config_from_pretrained
    from hftrainer.models.wan.family import WanFamilyBundle
    from hftrainer.models.wan.official_weights import export_weights, read_weights

    name = 'Wan2.1-VACE-1.3B'
    root = tmp_path / 'original'
    root.mkdir()
    bundle = WanFamilyBundle.__new__(WanFamilyBundle)
    nn.Module.__init__(bundle)
    bundle.checkpoint_dir = root
    bundle.release_name, bundle.release = name, RELEASES[name]
    bundle.denoiser = TinyBundle(name).denoiser.to(torch.bfloat16)
    for filename in bundle.release.assets.values():
        path = root / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'frozen original asset')
    (root / 'config.json').write_text('{"model_type":"vace"}')
    graph = bundle.denoiser
    weight_map = {}
    for i, module in enumerate([graph.dit, graph.vace], start=1):
        filename = f'diffusion_pytorch_model-{i:05d}-of-00002.safetensors'
        original = {k: v.float() for k, v in module.state_dict().items()}
        save_file(original, root / filename)
        weight_map.update(dict.fromkeys(original, filename))
    index_name = 'diffusion_pytorch_model.safetensors.index.json'
    (root / index_name).write_text(
        json.dumps({'weight_map': weight_map, 'metadata': {}})
    )
    with torch.no_grad():
        next(graph.vace.parameters()).add_(1)
    dest = tmp_path / 'export'
    export_weights(bundle, dest)
    restored = read_weights(sorted(dest.glob('*.safetensors')))
    expected = {**graph.dit.state_dict(), **graph.vace.state_dict()}
    assert restored.keys() == expected.keys()
    assert all(torch.equal(value, restored[key]) for key, value in expected.items())
    index = json.loads((dest / index_name).read_text())
    assert index['weight_map'] == weight_map
    assert index['metadata']['total_size'] == sum(
        v.numel() * v.element_size() for v in restored.values()
    )
    for filename in bundle.release.assets.values():
        assert (dest / filename).read_bytes() == (root / filename).read_bytes()
    cfg = config_from_pretrained(dest)
    assert cfg.model.checkpoint_dir == str(dest)
    assert (
        cfg.model.release
        == config_from_pretrained(bundle.release.repo).model.release
        == name
    )
    assert cfg.inference.task == 'wan_video'


def test_s2v_speech_encoder_matches_official_xlsr_layout():
    import hashlib

    from accelerate import init_empty_weights
    from hftrainer.models.wan.native.audio import SpeechModel

    with init_empty_weights(include_buffers=False):
        state = SpeechModel().state_dict()
    layout = {key: list(value.shape) for key, value in state.items()}
    # Official S2V XLSR-53 safetensors header, with PyTorch's current weight_norm names.
    digest = hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest()
    assert digest == '2069e54edd161d1b486446475226c9dd7e325b7f24b8a99b911328a5fa706c58'


def test_dancer_dense_targets_and_global_to_local_keyframes(tmp_path):
    paths = []
    for i in range(5):
        name = f'{i}.png'
        Image.new('RGB', (64, 64), (i, 0, 0)).save(tmp_path / name)
        paths.append(name)
    row = dict(
        prompt='dance',
        height=64,
        width=64,
        num_frames=5,
        wantodance_music_path='music.wav',
        wantodance_reference_image=paths[0],
    )
    global_frames = prepare_media(
        dict(row, video=paths),
        tmp_path,
        RELEASES['Wan-Dancer-14B-Global'],
        training=True,
    )['input_video']
    assert [frame.getpixel((0, 0))[0] for frame in global_frames] == [0, 4]
    local = prepare_media(
        dict(row, wantodance_keyframes=global_frames),
        tmp_path,
        RELEASES['Wan-Dancer-14B-Local'],
    )
    assert local['wantodance_keyframes_mask'] == [1, 0, 0, 0, 1]
    assert [frame.getpixel((0, 0))[0] for frame in local['wantodance_keyframes']] == [
        0,
        0,
        0,
        0,
        4,
    ]
