"""Read-only access to the pinned DeepSeek safetensors storage, including raw UE8M0."""

import json
import math
import struct
from pathlib import Path

import torch


# Some CUDA builds support FP8 activations but cannot construct an E8M0
# tensor. Expose those scale bytes unchanged and decode them in the loader.
_STORAGE = {
    "I8": (torch.int8, 1),
    "F8_E4M3": (getattr(torch, "float8_e4m3fn", None), 1),
    "F8_E8M0": (torch.uint8, 1),
    "BF16": (torch.bfloat16, 2),
    "F32": (torch.float32, 4),
}


class _Slice:
    def __init__(self, owner, name):
        self.owner = owner
        self.name = name

    def get_shape(self):
        return self.owner.headers[self.name]["shape"]

    def get_dtype(self):
        return self.owner.headers[self.name]["dtype"]

    def __getitem__(self, index):
        return self.owner.get_tensor(self.name)[index]


class OfficialShard:
    """Check shapes and byte ranges before exposing private, memory-mapped views."""

    def __init__(self, path):
        self.path = Path(path)
        self.size = self.path.stat().st_size
        with self.path.open("rb") as source:
            prefix = source.read(8)
            if len(prefix) != 8:
                raise ValueError(f"Truncated DeepSeek shard {self.path.name}")
            length, = struct.unpack("<Q", prefix)
            if length > min(100_000_000, self.size - 8):
                raise ValueError(f"Invalid DeepSeek header length {length}")
            self.headers = json.loads(source.read(length))
        self.start = length + 8
        self.headers.pop("__metadata__", None)
        ranges = []
        for name, item in self.headers.items():
            fmt, shape = item["dtype"], item["shape"]
            if fmt not in _STORAGE or not isinstance(shape, list) or any(type(n) is not int or n < 0 for n in shape):
                raise ValueError(f"Invalid DeepSeek tensor header for {name}")
            begin, end = item["data_offsets"]
            size = _STORAGE[fmt][1]
            if (type(begin) is not int or type(end) is not int or begin < 0
                    or end - begin != math.prod(shape) * size or (self.start + begin) % size):
                raise ValueError(f"Invalid DeepSeek tensor byte range for {name}")
            ranges.append((begin, end))
        previous = 0
        for begin, end in sorted(ranges):
            if begin != previous:
                raise ValueError(f"Overlapping or missing data in {self.path.name}")
            previous = end
        if previous != self.size - self.start:
            raise ValueError(f"DeepSeek shard size disagrees with header in {self.path.name}")
        self.storage = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.storage = None

    def keys(self):
        return self.headers.keys()

    def get_slice(self, name):
        return _Slice(self, name)

    def get_tensor(self, name):
        if self.storage is None:
            self.storage = torch.from_file(str(self.path), shared=False, size=self.size, dtype=torch.uint8)
        item = self.headers[name]
        begin, end = item["data_offsets"]
        dtype = _STORAGE[item["dtype"]][0]
        if dtype is None:
            raise RuntimeError("Reading the official FP8 checkpoint requires PyTorch with float8_e4m3fn support")
        return self.storage[self.start + begin:self.start + end].view(dtype).reshape(item["shape"])
