"""Aligned EdenLive training features, one safetensors file per sample."""

from pathlib import Path
from torch.utils.data import Dataset
from safetensors.torch import load_file
from hftrainer.registry import DATASETS


@DATASETS.register_module()
class EdenLiveFeatureDataset(Dataset):
    def __init__(self, data_root):
        self.files = sorted(Path(data_root).glob("*.safetensors"))
        if not self.files:
            raise ValueError(f"No EdenLive features in {data_root}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        data = load_file(str(self.files[index]))
        if set(data) == {"latents", "proxy", "text", "first", "clip"}:
            return data
        if set(data) not in ({"latents", "proxy", "text"}, {"latents", "proxy", "text", "first"}):
            raise ValueError(f"Invalid EdenLive sample {self.files[index]}")
        data.setdefault("first", data["latents"][:, :1])
        return data
