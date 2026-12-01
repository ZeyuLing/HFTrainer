"""File-backed, trainable BF16 expert matrices and Engram rows for single-GPU SGD."""
import json
import os
import mmap
from pathlib import Path
import shutil
import tempfile

import torch
from torch import nn
from torch.nn import functional as F

from hftrainer.registry import MODEL_COMPONENTS
from .bundle import LocalDeepSeekV41, _load_resident
from .checkpoint import _is_bank_weight, load_official_backbone
from hftrainer.tasks.causal_language_modeling.checkpoint import load_shards


class DiskLinear(nn.Linear):
    def _apply(self, fn, recurse=True):
        # Module.to moves the resident transformer, while these master weights
        # and their optimizer gradients must stay in the writable CPU mapping.
        return self

    def forward(self, values):
        return F.linear(values, self.weight.to(values.device, non_blocking=False))


class DiskEmbedding(nn.Embedding):
    def _apply(self, fn, recurse=True):
        return self

    def forward(self, indices):
        # Hash IDs touch a small subset of 384M rows. Sparse gradients preserve
        # the exact SGD update on repeated IDs without allocating a dense gradient.
        rows = F.embedding(indices.cpu(), self.weight, sparse=True)
        return rows.to(indices.device)


class BankStorage:
    """Private master and gradient files for one run. Checkpoint export owns persistence."""

    def __init__(self, model, scratch):
        self.sizes = {}
        cursor = 0
        for name, weight in model.named_parameters():
            if _is_bank_weight(name):
                if weight.dtype != torch.bfloat16:
                    raise ValueError(f"Expected BF16 bank master: {name}")
                count = weight.numel()
                self.sizes[name] = (cursor, count)
                cursor += count
        root = Path(scratch).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        required = 2 * cursor * torch.bfloat16.itemsize
        if shutil.disk_usage(root).free < required:
            raise OSError(f"Master and gradient mappings require {required} bytes on {root}")
        self.directory = tempfile.TemporaryDirectory(prefix="deepseek-full-", dir=root)
        directory = Path(self.directory.name)
        self.mappings = {}
        for filename in ("weights", "gradients"):
            with (directory / filename).open("w+b") as handle:
                handle.truncate(cursor * torch.bfloat16.itemsize)
                self.mappings[filename] = mmap.mmap(handle.fileno(), 0)

    def _view(self, name, parameter, filename):
        start, length = self.sizes[name]
        # Each view has its own storage identity for portable torch.save.
        return torch.frombuffer(self.mappings[filename], dtype=parameter.dtype, count=length,
                                offset=start * parameter.element_size()).view(parameter.shape)

    def allocate(self, name, parameter):
        return self._view(name, parameter, "weights")

    def install_gradient_hook(self, name, parameter):
        backing = self._view(name, parameter, "gradients")

        def offload_gradient(weight):
            grad = weight.grad
            if grad is not None and grad.data_ptr() != backing.data_ptr():
                backing.copy_(grad)
                weight.grad = backing

        parameter.register_post_accumulate_grad_hook(offload_gradient)


def install_offload_modules(model):
    # Preserve module and parameter names used by the official schema.
    for layer in model.layers:
        for expert in layer.ffn.experts:
            for name in ("w1", "w2", "w3"):
                linear = getattr(expert, name)
                module = DiskLinear(linear.in_features, linear.out_features, bias=False,
                                    device="meta", dtype=linear.weight.dtype)
                module.weight = linear.weight
                setattr(expert, name, module)
        if layer.engram is not None:
            table = layer.engram.embed
            module = DiskEmbedding(table.num_embeddings, table.embedding_dim, sparse=True, device="meta",
                                   dtype=table.weight.dtype)
            module.weight = table.weight
            layer.engram.embed = module


@MODEL_COMPONENTS.register_module()
class LocalOffloadedDeepSeekV41(LocalDeepSeekV41):
    mmap_training_checkpoint = True
    native_export_layout = "dense_offloaded_v1"

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *, scratch_directory, decode_device=None):
        if int(os.environ.get("WORLD_SIZE", 1)) != 1:
            raise ValueError("The file-backed full SGD recipe runs in one process")
        if not scratch_directory:
            raise ValueError("Set HFTRAINER_BANK_SCRATCH to a private, sufficiently large local disk")
        root = Path(pretrained_model_name_or_path)
        config = json.loads((root / "config.json").read_text())
        resident = root / "resident" if config.get("_hftrainer_resident_weights") else None
        if resident is not None and config.get("_hftrainer_weight_layout") != "upstream_shards_v1":
            raise ValueError("Resident overrides require the base shard directory")
        if config.get("_hftrainer_weight_layout") == "upstream_shards_v1":
            root = root / "weights"
            config = json.loads((root / "config.json").read_text())
        with torch.device("meta"):
            model = cls(config)
        install_offload_modules(model)
        storage = BankStorage(model, scratch_directory)
        model.bank_storage = storage
        if config.get("quantization_config"):
            load_official_backbone(model, root, rows_per_chunk=2048, bank_storage=storage,
                                   decode_device=decode_device)
        else:
            load_shards(model, root)
            with torch.no_grad():
                for name, weight in model.named_parameters():
                    if name in storage.sizes:
                        master = storage.allocate(name, weight)
                        master.copy_(weight)
                        weight.data = master
        if resident is not None:
            _load_resident(model, resident)
        for name, weight in model.named_parameters():
            if name in storage.sizes and ".ffn.experts." in name:
                storage.install_gradient_hook(name, weight)
        return model


def export_full_training_checkpoint(assets, checkpoint, destination):
    """Map the saved trained tensors directly, without reconstructing the 1.5 TB base."""
    from .bundle import DeepSeekV41Bundle
    from hftrainer.tokenization import LocalTokenizer

    assets, checkpoint = Path(assets), Path(checkpoint)
    config = json.loads((assets / "config.json").read_text())
    if config.get("_hftrainer_weight_layout") == "upstream_shards_v1":
        config = json.loads((assets / "weights" / "config.json").read_text())
    path = checkpoint / "model.pt" if checkpoint.is_dir() else checkpoint
    saved = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    meta = saved.get("__hftrainer_meta__", {}).get("modules", {}).get("model", {})
    if meta.get("checkpoint_format") != "full" or meta.get("is_lora"):
        raise ValueError("Expected a full HFTrainer training checkpoint for disk-backed export")
    with torch.device("meta"):
        model = LocalOffloadedDeepSeekV41(config)
    tensors = saved["model"]
    for name, target in model.state_dict().items():
        value = tensors.get(name)
        if value is None or value.shape != target.shape or value.dtype != target.dtype:
            raise ValueError(f"Invalid training checkpoint tensor for {name}")
    model.load_state_dict(tensors, strict=True, assign=True)
    model.prepare_tokenizer(LocalTokenizer.from_pretrained(assets))
    DeepSeekV41Bundle.write_native_artifact(model, assets, destination)
