import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from mmengine.config import Config
from hftrainer.models.edenlive import EdenLiveBundle
from hftrainer.pipelines.edenlive import EdenLivePipeline
from hftrainer.trainers.edenlive import EdenLiveTrainer
from hftrainer.registry import MODEL_BUNDLES, MODEL_COMPONENTS, PIPELINES, TRAINERS


def tiny():
    return EdenLiveBundle(
        transformer_config=dict(
            control_dim=3,
            in_channels=4,
            out_channels=4,
            num_layers=2,
            num_attention_heads=2,
            attention_head_dim=16,
            text_dim=12,
            ffn_dim=48,
            freq_dim=16,
        )
    )


def inputs():
    return torch.randn(2, 4, 3, 4, 4), torch.randn(2, 8, 12), torch.randn(2, 3, 3, 2, 2)


def test_train_sample_restore(tmp_path):
    torch.manual_seed(123)
    b = tiny()
    x, text, proxy = inputs()
    loss = EdenLiveTrainer(b).train_step(dict(latents=x, proxy=proxy, text=text))[
        "loss"
    ]
    loss.backward()
    assert (
        torch.isfinite(loss)
        and b.transformer.patch_embedding.weight.grad.abs().sum() > 0
    )
    first = x[:, :, :1].clone()
    sample = EdenLivePipeline(b).sample(x, text, proxy, first, steps=3)
    assert sample.shape == x.shape and torch.equal(sample[:, :, :1], first)
    assert torch.isfinite(sample).all()
    b.save_pretrained(tmp_path)
    restored = EdenLivePipeline(EdenLiveBundle.from_pretrained(tmp_path)).sample(
        x, text, proxy, first, steps=3
    )
    torch.testing.assert_close(sample, restored, rtol=0, atol=0)
    with pytest.raises(ValueError, match="Proxy"):
        b.transformer(x, torch.ones(2), text, proxy[:, :, :2], first)


@pytest.mark.parametrize("fault", ["missing", "byte", "schema"])
def test_reject_artifacts(tmp_path, fault):
    tiny().save_pretrained(tmp_path)
    weights = tmp_path / "transformer.safetensors"
    if fault == "missing":
        weights.unlink()
    elif fault == "byte":
        with weights.open("r+b") as stream:
            stream.write(b"x")
    else:
        p = tmp_path / "edenlive.json"
        manifest = json.loads(p.read_text())
        manifest["format"] = "unknown"
        p.write_text(json.dumps(manifest))
    with pytest.raises((ValueError, FileNotFoundError)):
        EdenLiveBundle.from_pretrained(tmp_path)


def test_config_registry():
    root = Path(__file__).resolve().parents[2]
    for name in ("train", "infer"):
        cfg = Config.fromfile(root / f"configs/edenlive/{name}.py")
        assert MODEL_BUNDLES.get(cfg.model.type) is EdenLiveBundle
        assert PIPELINES.get(cfg.pipeline.type) is EdenLivePipeline
        if name == "train":
            assert TRAINERS.get(cfg.trainer.type) is EdenLiveTrainer
    assert MODEL_COMPONENTS.get("EdenLiveTransformer") is not None


def test_isolated_import():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
class Block:
    def find_spec(self,fullname,*args):
        if fullname.split('.')[0] in {'transformers','diffusers','peft','edenlive','tokenizers'}:
            raise AssertionError(fullname)
sys.meta_path.insert(0,Block())
import hftrainer.models.edenlive, hftrainer.pipelines.edenlive, hftrainer.trainers.edenlive
""",
        ],
        check=True,
    )

def test_public_video_pair_and_media_roundtrip(tmp_path):
    pytest.importorskip("av")
    from PIL import Image
    from hftrainer.pipelines.edenlive.media import read_proxy, write_video
    from tools.validation.edenlive_public import decode_pair

    video = torch.zeros(1, 3, 9, 32, 32)
    video[:, 0] = 0.8
    video[:, 2] = torch.linspace(0.1, 0.9, 9).view(1, 9, 1, 1)
    path = tmp_path / "video.mp4"
    write_video(path, video, 25)
    reference = tmp_path / "reference.png"
    Image.new("RGB", (32, 32), "green").save(reference)
    rgb, first, fps = read_proxy(path, reference, frames=9)
    assert rgb.shape == video.shape and first.shape == (1, 3, 32, 32) and fps == 25
    target, proxy, _ = decode_pair(path)
    assert target.shape == proxy.shape == (1, 3, 9, 128, 128)
    assert torch.equal(proxy[:, 0], proxy[:, 2])
    assert not torch.equal(target[:, 0], target[:, 2])


def test_checkpoint_only_dispatch(tmp_path):
    from hftrainer.artifacts import config_from_pretrained, write_artifact_config

    write_artifact_config(tmp_path, "EdenLiveBundle")
    cfg = config_from_pretrained(tmp_path, device="cpu")
    assert cfg.model.root == str(tmp_path) and cfg.model.type == "EdenLiveBundle"
    assert cfg.pipeline.type == "EdenLivePipeline" and cfg.inference.task == "proxy_to_video"


def test_14b_mask_channels_clip_and_full_frame_objective():
    from hftrainer.models.edenlive import EdenLive14BBundle

    torch.manual_seed(42)
    bundle = EdenLive14BBundle(transformer_config=dict(
        control_dim=3, in_channels=12, out_channels=4, added_kv_proj_dim=32,
        image_dim=12, num_attention_heads=2, attention_head_dim=16, ffn_dim=64,
        freq_dim=16, num_layers=1, text_dim=16,
    ))
    batch = dict(latents=torch.randn(1, 4, 3, 4, 4), first=torch.randn(1, 8, 3, 4, 4),
                 text=torch.randn(1, 8, 16), proxy=torch.randn(1, 3, 3, 4, 4), clip=torch.randn(1, 5, 12))
    trainer = EdenLiveTrainer(bundle)
    optimizer = torch.optim.AdamW(bundle.transformer.parameters(), lr=0.005)
    trace = []
    for _ in range(25):
        torch.manual_seed(17)
        loss = trainer.train_step(batch)['loss']
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        trace.append(loss.item())
    assert all(torch.isfinite(torch.tensor(trace)))
    assert trace[-1] < trace[0] * 0.35
    assert bundle.transformer.blocks[0].attn2.add_k_proj.weight.grad.abs().sum() > 0
