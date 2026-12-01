import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from hftrainer.models.magi2_preview import Magi2PreviewConfig, Magi2PreviewTransformer
from hftrainer.models.magi2_preview.checkpoint import INDEX_NAME
from hftrainer.models.magi2_preview.network.layers import HeadMoE, attention_with_sinks, swiglu7
from hftrainer.registry import MODEL_BUNDLES, TRAINERS
from hftrainer.trainers.magi2_preview import Magi2PreviewDenoiserTrainer


TINY = dict(
    num_layers=2, hidden_size=48, head_dim=16, num_query_groups=1,
    video_in_channels=4, audio_in_channels=6, text_in_channels=8,
    params_dtype="float32", mm_layers=(0,), moe_layers=(1,), moe_heads=3,
    num_experts=4, top_k=2, expert_intermediate_size=12,
    shared_expert_intermediate_size=12, modality_specific_expert_intermediate_size=8,
    num_streams=2, time_channels=8,
)


def _bundle():
    return MODEL_BUNDLES.build(dict(
        type="Magi2PreviewDenoiserBundle",
        transformer=dict(type="Magi2PreviewTransformer", config=TINY, trainable=True, save_ckpt=True),
    ))


def test_preview_routes_each_head_and_matches_explicit_experts():
    torch.manual_seed(42)
    model = HeadMoE(Magi2PreviewConfig(**TINY))
    x = torch.randn(5, TINY["hidden_size"], requires_grad=True)
    with torch.no_grad():
        model.router.expert_bias[0] = 3
    heads = x.reshape(5, 3, -1)
    indices, weights = model.route(heads)
    assert torch.all(indices[0, :, 0] == 0)
    torch.testing.assert_close(weights.sum(dim=-1), torch.full((3, 5), 4.9))

    outputs = []
    for token in range(5):
        token_heads = []
        for head in range(3):
            values = []
            h = heads[token, head]
            for expert, weight in zip(indices[head, token], weights[head, token]):
                index = head * TINY["num_experts"] + int(expert)
                hidden = swiglu7(h @ model.W_gate[index], h @ model.W_up[index])
                values.append(weight * (hidden @ model.W_down[index]))
            token_heads.append(sum(values))
        outputs.append(torch.cat(token_heads))
    expected = torch.stack(outputs)
    actual = model(x)
    torch.testing.assert_close(actual, expected)
    actual.square().mean().backward()
    assert model.W_gate.grad is not None and model.gate.grad.abs().sum() > 0


def test_preview_sink_attention_and_packed_boundaries():
    q = torch.zeros(3, 2, 4)
    k = torch.zeros(3, 1, 4)
    v = torch.tensor([2.0, 4.0, 12.0])[:, None, None].expand_as(k)
    sinks = torch.tensor([[0.0, torch.log(torch.tensor(2.0))]])
    actual = attention_with_sinks(q, k, v, sinks, (2, 1))
    expected = torch.tensor([[2.0, 1.5], [2.0, 1.5], [6.0, 4.0]])[..., None]
    torch.testing.assert_close(actual, expected.expand_as(actual))


def test_preview_cached_velocity_backward_and_artifact_roundtrip(tmp_path):
    torch.manual_seed(42)
    bundle = _bundle()
    assert type(bundle.transformer) is Magi2PreviewTransformer
    video = torch.randn(2, 4, 2, 2, 2)
    audio = torch.randn(2, 9, 6)
    text = torch.randn(2, 4, 8)
    times = torch.tensor([0.4, 0.8])
    args = (video, audio, text, times, (4, 0))
    video_out, audio_out = bundle(*args)
    assert video_out.shape == video.shape and audio_out.shape == audio.shape
    single = bundle(video[1:], audio[1:], text[1:], times[1:], (0,))
    torch.testing.assert_close(video_out[1:], single[0])
    torch.testing.assert_close(audio_out[1:], single[1])

    optimizer = torch.optim.SGD(bundle.trainable_parameters(), lr=0.01)
    weight = bundle.transformer.post_adapter.final_linear_video.weight
    before = weight.detach().clone()
    trainer = TRAINERS.build(dict(type="Magi2PreviewDenoiserTrainer"), default_args=dict(bundle=bundle))
    assert type(trainer) is Magi2PreviewDenoiserTrainer
    batch = dict(video_latents=video, audio_latents=audio, prompt_embeds=text, text_lengths=(4, 0))
    first_validation = trainer.val_step(batch)
    assert all(torch.isfinite(value) for value in first_validation.values())
    torch.testing.assert_close(first_validation["loss"], trainer.val_step(batch)["loss"], atol=0, rtol=0)
    loss = trainer.train_step(batch)["loss"]
    loss.backward()
    assert torch.isfinite(loss) and weight.grad.abs().sum() > 0
    optimizer.step()
    assert not torch.equal(weight, before)

    bundle.save_pretrained(tmp_path, max_shard_bytes=4096)
    with pytest.raises(FileExistsError):
        bundle.save_pretrained(tmp_path)
    loaded = MODEL_BUNDLES.build(dict(type="Magi2PreviewDenoiserBundle", from_pretrained=str(tmp_path)))
    for actual, expected in zip(loaded(*args), bundle(*args)):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    weight_map = json.loads((tmp_path / INDEX_NAME).read_text())["weight_map"]
    key = "post_adapter.final_linear_video.weight"
    shard = tmp_path / weight_map[key]
    state = load_file(shard)
    state[key] = state[key][:-1].contiguous()
    save_file(state, shard)
    with pytest.raises(ValueError, match="Invalid MAGI-2 tensor"):
        type(bundle).from_pretrained(tmp_path)


def test_preview_seeded_two_stream_sampling():
    from hftrainer.pipelines.magi2_preview import Magi2PreviewLatentPipeline

    torch.manual_seed(42)
    pipeline = Magi2PreviewLatentPipeline(_bundle())
    prompt = torch.randn(4, 8)
    negative = torch.randn(2, 8)
    kwargs = dict(video_grid=(1, 2, 2), audio_length=3, num_inference_steps=4)
    first = pipeline(prompt, negative, **kwargs)
    second = pipeline(prompt, negative, **kwargs)
    sequential = pipeline(prompt, negative, sequential_guidance=True, **kwargs)
    for fused, separate in zip(first, sequential):
        torch.testing.assert_close(fused, separate, atol=1e-5, rtol=1e-5)

    for actual, expected, shape in zip(first, second, ((1, 4, 1, 2, 2), (1, 3, 6))):
        assert actual.shape == shape and torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_media_conditioner_uses_reference_hidden_state():
    from hftrainer.models.magi2_preview.network.text_encoder import Magi2PreviewTextEncoder

    config = dict(
        vocab_size=16, hidden_size=8, head_dim=4, intermediate_size=16,
        num_attention_heads=2, num_key_value_heads=1, rms_norm_eps=1e-6,
        layer_types=["full_attention"] * 4,
        rope_parameters=dict(partial_rotary_factor=1.0, rope_theta=10000),
    )
    model = Magi2PreviewTextEncoder(config)
    ids = torch.tensor([[1, 2, 4]])
    captured = []
    hook = model.layers[1].register_forward_hook(lambda module, args, result: captured.append(result))
    try:
        result = model(ids)
    finally:
        hook.remove()
    torch.testing.assert_close(result, captured[0], atol=0, rtol=0)


def test_turbo_decoder_loads_published_alignment_heads(tmp_path):
    from hftrainer.models.magi2_preview.network.codecs import Magi2PreviewVideoDecoder

    class TinyDecoder(Magi2PreviewVideoDecoder):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.decoder = torch.nn.Linear(2, 3)

    (tmp_path / "TurboV3-Wan22-TinyShallow_7_7.json").write_text("{}")
    checkpoint = tmp_path / "checkpoint.ckpt"
    state = TinyDecoder().state_dict()
    state["aligned_feature_projection_heads.0.0.conv.weight"] = torch.ones(1)
    torch.save({"ema_state_dict": state}, checkpoint)
    loaded = TinyDecoder.from_pretrained(tmp_path)
    torch.testing.assert_close(loaded.decoder.weight, state["decoder.weight"])

    del state["decoder.bias"]
    torch.save({"ema_state_dict": state}, checkpoint)
    with pytest.raises(ValueError, match="decoder.bias"):
        TinyDecoder.from_pretrained(tmp_path)


def test_refiner_chunked_mlp_preserves_modality_weights():
    from hftrainer.models.magi2_preview.network.refiner import RefinerConfig, RefinerLayer

    cfg = RefinerConfig(hidden_size=16, head_dim=8, num_query_groups=2,
                        params_dtype="float32", mm_layers=(0,))
    x = torch.randn(12, 16)
    for index in (0, 1):
        layer = RefinerLayer(cfg, index)
        sizes = (7, 0, 5)
        expected = layer._feed_forward(x, sizes, chunk_size=12)
        actual = layer._feed_forward(x, sizes, chunk_size=3)
        torch.testing.assert_close(actual, expected)


def test_preview_prompt_segmentation_matches_released_splitter():
    from hftrainer.models.magi2_preview.network.tokenizer import _ISOLATED, _QWEN_PIECES

    text = "MP3: 中文𠀀V"
    assert list(filter(None, _ISOLATED.split(text))) == ["M", "P", "3", ":", " ", "中", "文", "𠀀V"]
    assert _QWEN_PIECES.findall(" café a\u0301") == [" café", " a\u0301"]
