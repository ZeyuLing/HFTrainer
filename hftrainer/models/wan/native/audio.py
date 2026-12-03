"""Frozen XLSR-53 speech features in the state layout of Wan2.2-S2V."""

from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F


class SpeechConv(nn.Module):
    def __init__(self, channels, kernel, stride):
        super().__init__()
        self.conv = nn.Conv1d(channels, 512, kernel, stride, bias=True)
        self.layer_norm = nn.LayerNorm(512)

    def forward(self, x):
        return F.gelu(self.layer_norm(self.conv(x).transpose(1, 2))).transpose(1, 2)


class SpeechLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = nn.Module()
        for name in ('q_proj', 'k_proj', 'v_proj', 'out_proj'):
            setattr(self.attention, name, nn.Linear(1024, 1024))
        self.layer_norm = nn.LayerNorm(1024)
        self.final_layer_norm = nn.LayerNorm(1024)
        self.feed_forward = nn.Module()
        self.feed_forward.intermediate_dense = nn.Linear(1024, 4096)
        self.feed_forward.output_dense = nn.Linear(4096, 1024)

    def forward(self, x):
        h = self.layer_norm(x)
        q, k, v = (
            proj(h).unflatten(-1, (16, 64)).transpose(1, 2)
            for proj in (self.attention.q_proj, self.attention.k_proj, self.attention.v_proj)
        )
        h = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)
        x = x + self.attention.out_proj(h)
        h = F.gelu(self.feed_forward.intermediate_dense(self.final_layer_norm(x)))
        return x + self.feed_forward.output_dense(h)


class SpeechModel(nn.Module):
    def __init__(self):
        super().__init__()
        base = self.wav2vec2 = nn.Module()
        base.feature_extractor = nn.Module()
        base.feature_extractor.conv_layers = nn.ModuleList(
            SpeechConv(1 if i == 0 else 512, size, stride)
            for i, (size, stride) in enumerate(zip((10, 3, 3, 3, 3, 2, 2), (5, 2, 2, 2, 2, 2, 2)))
        )
        base.feature_projection = nn.Module()
        base.feature_projection.layer_norm = nn.LayerNorm(512)
        base.feature_projection.projection = nn.Linear(512, 1024)
        base.masked_spec_embed = nn.Parameter(torch.empty(1024))
        base.encoder = nn.Module()
        base.encoder.pos_conv_embed = nn.Module()
        base.encoder.pos_conv_embed.conv = nn.utils.parametrizations.weight_norm(
            nn.Conv1d(1024, 1024, 128, padding=64, groups=16), dim=2
        )
        base.encoder.layer_norm = nn.LayerNorm(1024)
        base.encoder.layers = nn.ModuleList(SpeechLayer() for _ in range(24))
        self.lm_head = nn.Linear(1024, 33)

    def forward(self, values, output_hidden_states=True):
        base = self.wav2vec2
        x = values[:, None]
        for conv in base.feature_extractor.conv_layers:
            x = conv(x)
        x = base.feature_projection.projection(base.feature_projection.layer_norm(x.transpose(1, 2)))
        pos = base.encoder.pos_conv_embed.conv(x.transpose(1, 2))[..., :-1]
        x = x + F.gelu(pos.transpose(1, 2))
        hidden = []
        for layer in base.encoder.layers:
            hidden.append(x)
            x = layer(x)
        hidden.append(base.encoder.layer_norm(x))
        return SimpleNamespace(hidden_states=hidden)


def process_waveform(waveform, sampling_rate, return_tensors):
    if sampling_rate != 16000:
        raise ValueError('S2V expects a 16 kHz mono waveform')
    x = torch.as_tensor(waveform, dtype=torch.float32)
    if x.ndim != 1 or not x.numel():
        raise ValueError('S2V expects a nonempty mono waveform')
    return SimpleNamespace(input_values=((x - x.mean()) * (x.var(unbiased=False) + 1e-7).rsqrt())[None])
