"""Compare the native 14B conditioning components with independent tiny references."""

import torch
from diffusers import WanTransformer3DModel
from hftrainer.models.edenlive.network.i2v import EdenLive14BTransformer
from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection
from hftrainer.models.edenlive.network.clip14 import EdenLiveCLIP
from torch.nn import functional as F


def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    c = dict(
        in_channels=12,
        out_channels=4,
        added_kv_proj_dim=32,
        image_dim=12,
        num_attention_heads=2,
        attention_head_dim=16,
        ffn_dim=64,
        freq_dim=16,
        num_layers=2,
        text_dim=16,
        eps=1e-6,
    )
    local = EdenLive14BTransformer(control_dim=3, **c).eval()
    ref = WanTransformer3DModel(**{**c, "in_channels": 15}).eval()
    ref.load_state_dict(
        {k: v for k, v in local.state_dict().items() if "condition_norm" not in k},
        strict=True,
    )
    x = torch.randn(1, 4, 3, 4, 4)
    first = torch.randn(1, 8, 3, 4, 4)
    proxy = torch.randn(1, 3, 3, 4, 4)
    clip = torch.randn(1, 5, 12)
    text = torch.randn(1, 512, 16)
    t = torch.tensor([321.0])
    p = F.rms_norm(
        proxy.movedim(1, -1), (3,), local.patch_embedding.condition_norm.weight, 1e-6
    ).movedim(-1, 1)
    a = local(x, t, text, proxy, first, clip)
    b = ref(
        torch.cat((x, first, p), 1), t, text, encoder_hidden_states_image=clip
    ).sample
    print("DiT maxabs", (a - b).abs().max().item(), flush=True)
    torch.testing.assert_close(a, b, rtol=1e-4, atol=2e-5)
    cc = CLIPVisionConfig(
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        num_hidden_layers=3,
        projection_dim=8,
        image_size=16,
        patch_size=4,
        hidden_act="gelu",
    )
    ref = CLIPVisionModelWithProjection(cc).eval()
    local = EdenLiveCLIP(cc.to_dict()).eval()
    local.load_state_dict(ref.state_dict(), strict=True)
    x = torch.randn(1, 3, 16, 16)
    a = local(x)
    b = ref(x, output_hidden_states=True).hidden_states[-2]
    print("CLIP maxabs", (a - b).abs().max().item())
    torch.testing.assert_close(a, b, rtol=1e-4, atol=2e-5)


if __name__ == "__main__":
    main()
