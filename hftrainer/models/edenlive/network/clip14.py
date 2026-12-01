"""CLIP ViT-H image tokens used by the Wan2.1 I2V checkpoint."""

import torch
from torch import nn
from torch.nn import functional as F


class VisionEmbeddings(nn.Module):
    def __init__(self, c):
        super().__init__()
        dim, patch = c["hidden_size"], c["patch_size"]
        self.class_embedding = nn.Parameter(torch.empty(dim))
        self.patch_embedding = nn.Conv2d(3, dim, patch, stride=patch, bias=False)
        self.position_embedding = nn.Embedding(1 + (c["image_size"] // patch) ** 2, dim)

    def forward(self, x):
        x = self.patch_embedding(x).flatten(2).transpose(1, 2)
        cls = self.class_embedding.expand(len(x), 1, -1)
        return torch.cat((cls, x), 1) + self.position_embedding.weight


class VisionAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c["hidden_size"]
        self.heads = c["num_attention_heads"]
        self.q_proj, self.k_proj, self.v_proj, self.out_proj = [
            nn.Linear(d, d) for _ in range(4)
        ]

    def forward(self, x):
        def heads(proj):
            return proj(x).unflatten(-1, (self.heads, -1)).transpose(1, 2)

        out = F.scaled_dot_product_attention(
            heads(self.q_proj), heads(self.k_proj), heads(self.v_proj)
        )
        return self.out_proj(out.transpose(1, 2).flatten(2))


class VisionLayer(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, m = c["hidden_size"], c["intermediate_size"]
        self.layer_norm1 = nn.LayerNorm(d, eps=c["layer_norm_eps"])
        self.layer_norm2 = nn.LayerNorm(d, eps=c["layer_norm_eps"])
        self.self_attn = VisionAttention(c)
        self.mlp = nn.Module()
        self.mlp.fc1, self.mlp.fc2 = nn.Linear(d, m), nn.Linear(m, d)

    def forward(self, x):
        x = x + self.self_attn(self.layer_norm1(x))
        return x + self.mlp.fc2(F.gelu(self.mlp.fc1(self.layer_norm2(x))))


class VisionTower(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.embeddings = VisionEmbeddings(c)
        self.pre_layrnorm = nn.LayerNorm(c["hidden_size"], eps=c["layer_norm_eps"])
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(
            VisionLayer(c) for _ in range(c["num_hidden_layers"])
        )
        self.post_layernorm = nn.LayerNorm(c["hidden_size"], eps=c["layer_norm_eps"])


class EdenLiveCLIP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.vision_model = VisionTower(c)
        self.visual_projection = nn.Linear(
            c["hidden_size"], c["projection_dim"], bias=False
        )

    def forward(self, pixel_values):
        model = self.vision_model
        x = model.pre_layrnorm(model.embeddings(pixel_values))
        for layer in model.encoder.layers[:-1]:
            x = layer(x)
        return x
