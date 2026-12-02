import torch

from hftrainer.models.minimax_h3.network.layout import (
    MiniMaxH3ReferenceGeometry,
    build_ref2va_layout,
)
from hftrainer.models.minimax_h3.network.turbo import PoseControl, Ref2VATurboDenoiser
from hftrainer.pipelines.minimax_h3.turbo import _res_step


def test_res_multistep_transports_constant_denoised_prediction():
    sigmas = torch.tensor([1.0, 36 / 37, 12 / 13, 0.8, 0.0])
    initial = torch.tensor([3.0, -2.0])
    target = torch.tensor([2.0, 5.0])
    sample, prev = initial, None
    for i, following in enumerate(sigmas[1:]):
        sample = _res_step(sample, target, sigmas, i, prev)
        torch.testing.assert_close(sample, target + following * (initial - target))
        prev = target


@torch.inference_mode()
def test_pose_skip_changes_video_and_zero_strength_reproduces_baseline():
    torch.manual_seed(1)
    model = Ref2VATurboDenoiser(
        num_attention_heads=1,
        attention_head_dim=8,
        hidden_size=8,
        num_layers=2,
        num_refiner_layers=0,
        ffn_dim=16,
        text_dim=8,
        in_channels=2,
        audio_in_channels=2,
        time_embed_dim=4,
        rope_freq_dim=1,
    )
    model.register_buffer("adaln_t_table", torch.randn(5, 4))
    control = PoseControl(model.config, [0, 1], 12)
    layout = build_ref2va_layout(
        torch.tensor([1]),
        [MiniMaxH3ReferenceGeometry("video", 1, 2, 2)],
        num_latent_frames=2,
        latent_height=2,
        latent_width=2,
        num_audio_latents=1,
    )
    v, a, text = torch.randn(3, 8), torch.randn(2, 2), torch.randn(1, 1, 8)
    inputs = (
        v,
        a,
        text,
        layout,
        torch.tensor([0.2]),
        torch.zeros(layout.sequence_length, dtype=torch.long),
    )
    hint = torch.randn(2, 8)
    expected = model.velocity(*inputs)
    disabled = model.velocity(*inputs, control, hint, 0)
    guided = model.velocity(*inputs, control, hint, 1)
    for plain, with_zero in zip(expected, disabled):
        torch.testing.assert_close(plain, with_zero, rtol=0, atol=0)
    assert not torch.equal(expected[0], guided[0])


def test_turbo_cli_preserves_silent_video_and_reads_float_color(tmp_path):
    import pytest

    av = pytest.importorskip("av")
    from hftrainer.pipelines.minimax_h3.turbo import MiniMaxH3TurboPipeline
    from tools.infer import _save_audio_video, parse_args

    path = tmp_path / "body.mp4"
    frames = torch.full((1, 5, 3, 32, 32), 0.5)
    _save_audio_video(frames, None, str(path), 24, 32000)
    with av.open(str(path)) as container:
        assert not container.streams.audio
        codec = container.streams.video[0].codec_context
        assert (
            codec.color_primaries,
            codec.colorspace,
            codec.color_trc,
            codec.color_range,
        ) == (1, 1, 13, 1)
        expected = next(container.decode(video=0)).to_ndarray(format="gbrpf32le")
    reference = MiniMaxH3TurboPipeline.load_video_reference(path)
    torch.testing.assert_close(
        torch.from_numpy(reference.frames[0]), torch.from_numpy(expected)
    )
    assert len(reference.frames) == 5 and reference.fps == 24
    args = parse_args(
        [
            "--config",
            "turbo.py",
            "--reference-video",
            "body.mp4",
            "--pose-video",
            "pose.mp4",
            "--pose-strength",
            "0.75",
        ]
    )
    assert args.pose_video == "pose.mp4" and args.pose_strength == 0.75
    assert args._ordered_references == [("video", "body.mp4")]


def test_turbo_video_block_uses_head_interleaved_qkv():
    from hftrainer.models.minimax_h3.network.video_vae import (
        MiniMaxH3VideoTransformerBlock,
    )
    from hftrainer.models.minimax_h3.turbo_bundle import _TurboVideoBlock

    block = _TurboVideoBlock(MiniMaxH3VideoTransformerBlock(12, 2, 6))
    x = torch.randn(1, 9, 12)
    block.scale1.data.fill_(1)
    q, k, v = block.attn.to_qkv(block.norm1(x)).reshape(1, 9, 2, 3, 6).unbind(-2)
    attended = torch.nn.functional.scaled_dot_product_attention(
        block.attn.norm_q(q).transpose(1, 2),
        block.attn.norm_k(k).transpose(1, 2),
        v.transpose(1, 2),
    )
    expected = x + block.attn.to_out[0](attended.transpose(1, 2).flatten(2))
    cos = torch.ones(1, 9, 1, 4)
    torch.testing.assert_close(block(x, (cos, torch.zeros_like(cos))), expected)


def test_convrot_text_projection_preserves_full_precision_activations():
    import pytest

    ck = pytest.importorskip("comfy_kitchen")
    from hftrainer.models.minimax_h3.turbo_bundle import _RotatedInt8Linear

    rng = torch.Generator().manual_seed(42)
    codes = torch.randint(-120, 121, (32, 256), dtype=torch.int8, generator=rng)
    scale = torch.rand(32, 1, generator=rng)
    x = torch.randn(2, 5, 256, generator=rng)
    with ck.use_backend("eager"):
        weight = torch.ops.comfy_kitchen.dequantize_int8_convrot_weight_dtype(
            codes, scale, 256, 0
        )
    expected = torch.nn.functional.linear(x, weight)
    assert torch.equal(_RotatedInt8Linear(codes, scale, 256)(x), expected)
