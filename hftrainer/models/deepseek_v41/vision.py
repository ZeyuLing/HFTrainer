"""DeepSeek's released visual encoder with a local checkpoint interface."""

from types import SimpleNamespace

import torch
from torch import nn

from hftrainer.registry import MODEL_COMPONENTS

from .network.vision import Aligner, ViT


def vision_args(config):
    vision = config["vision_config"]
    return SimpleNamespace(
        vision_n_layers=vision["num_hidden_layers"],
        vision_dim=vision["hidden_size"],
        vision_n_heads=vision["num_attention_heads"],
        vision_inter_dim=vision["intermediate_size"],
        vision_patch_size=vision["patch_size"],
        vision_rope_theta=vision["rope_theta"],
        vision_downsample_ratio=vision["downsample_ratio"],
        vision_max_n_token=vision["max_image_tokens"],
        vision_min_pixels=vision["min_pixels"],
        vision_max_wh_ratio=vision["max_wh_ratio"],
        image_token_id=config["image_token_id"],
        vision_enabled=True,
        dim=config["text_config"]["hidden_size"],
    )


@MODEL_COMPONENTS.register_module()
class DeepSeekV41Vision(nn.Module):
    """Visual tower and image projector used before language modeling."""

    def __init__(self, config):
        super().__init__()
        self.args = vision_args(config)
        self.vision = ViT(self.args)
        self.aligner = Aligner(self.args)
        for component in self.modules():
            if isinstance(component, nn.Linear):
                component.to(dtype=torch.bfloat16)

    def forward(self, patches, grid_height, grid_width):
        features = self.vision(patches, grid_height, grid_width)
        return self.aligner(features, grid_height, grid_width)
