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


def test_video_vae_qkv_matches_interleaved_heads_for_weights_and_bias():
    from types import SimpleNamespace

    from hftrainer.models.minimax_h3.turbo_bundle import _split_video_vae_qkv

    heads, width = 2, 3
    cfg = SimpleNamespace(
        decoder_num_attention_heads=heads, decoder_attention_head_dim=width
    )
    tensor = torch.arange(heads * 3 * width * 4).reshape(-1, 4).float()
    bias = torch.arange(tensor.shape[0]).float()
    inputs = torch.randn(5, 4)
    fused = torch.nn.functional.linear(inputs, tensor, bias).reshape(5, heads, 3, width)
    for index, (w, b) in enumerate(
        zip(_split_video_vae_qkv(tensor, cfg), _split_video_vae_qkv(bias, cfg))
    ):
        torch.testing.assert_close(
            torch.nn.functional.linear(inputs, w, b), fused[:, :, index].flatten(1)
        )
