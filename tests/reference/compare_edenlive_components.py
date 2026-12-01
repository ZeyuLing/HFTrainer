"""Optional isolated numerical check against the reference model frameworks."""

import torch
from diffusers import UniPCMultistepScheduler, WanTransformer3DModel
from hftrainer.models.edenlive.network.transformer import EdenLiveTransformer
from hftrainer.models.edenlive.network.scheduler import FlowUniPC


def main():
    torch.manual_seed(123)
    c = dict(
        in_channels=4,
        out_channels=4,
        num_layers=2,
        num_attention_heads=2,
        attention_head_dim=16,
        text_dim=12,
        ffn_dim=48,
        freq_dim=16,
    )
    model = EdenLiveTransformer(control_dim=3, **c)
    reference = WanTransformer3DModel(**{**c, "in_channels": 7})
    reference.load_state_dict(model.state_dict(), strict=True)
    x = torch.randn(1, 4, 3, 4, 4)
    proxy = torch.randn(1, 3, 3, 4, 4)
    context = torch.randn(1, 8, 12)
    t = torch.tensor([123.0])
    tref = t.expand(1, 12).clone()
    tref[:, :4] = 0
    local = model(x, t, context, proxy, x[:, :, :1])
    expected = reference(torch.cat([x, proxy], 1), tref, context).sample
    torch.testing.assert_close(local, expected, atol=1e-5, rtol=1e-5)
    print("DiT max absolute difference", (local - expected).abs().max().item())
    a = FlowUniPC(8, "cpu")
    b = UniPCMultistepScheduler(
        prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=5
    )
    b.set_timesteps(8)
    torch.testing.assert_close(a.timesteps, b.timesteps)
    y = z = x
    for i, t in enumerate(b.timesteps):
        v = torch.randn_like(x)
        y = a.step(i, v, y)
        z = b.step(v, t, z).prev_sample
        torch.testing.assert_close(y, z, rtol=1e-5, atol=1e-5)
    print("UniPC final max absolute difference", (y - z).abs().max().item())


if __name__ == "__main__":
    main()
