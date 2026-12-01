"""The file-backed optimizer must update the same weights as dense full SGD."""
import copy

import torch
from torch import nn

from hftrainer.models.deepseek_v41.offload import BankStorage, install_offload_modules


def test_offloaded_sgd_matches_dense_including_repeated_engram_ids(tmp_path):
    torch.manual_seed(7)
    model = nn.Module()
    layer = nn.Module()
    model.layers = nn.ModuleList([layer])
    layer.ffn = nn.Module()
    expert = nn.Module()
    layer.ffn.experts = nn.ModuleList([expert])
    for name in ("w1", "w2", "w3"):
        setattr(expert, name, nn.Linear(8, 8, bias=False, dtype=torch.bfloat16))
    layer.engram = nn.Module()
    layer.engram.embed = nn.Embedding(16, 8, dtype=torch.bfloat16)
    reference = copy.deepcopy(model)
    install_offload_modules(model)
    storage = BankStorage(model, tmp_path)
    for name, param in model.named_parameters():
        mapped = storage.allocate(name, param)
        mapped.copy_(param.detach())
        param.data = mapped
        if ".ffn.experts." in name:
            storage.install_gradient_hook(name, param)

    ids = torch.tensor([[2, 2, 5]])
    for network in (model, reference):
        optimizer = torch.optim.SGD(network.parameters(), lr=.125, foreach=False)
        for _ in range(2):
            layer = network.layers[0]
            states = layer.engram.embed(ids)
            expert = layer.ffn.experts[0]
            loss = expert.w2(expert.w1(states) * expert.w3(states)).float().sum()
            loss.backward()
            if network is model:
                assert layer.engram.embed.weight.grad.is_sparse
                assert expert.w1.weight.grad.data_ptr() == storage._view(
                    "layers.0.ffn.experts.0.w1.weight", expert.w1.weight, "gradients").data_ptr()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    for actual, expected in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(actual, expected, rtol=.01, atol=.002)


def test_large_shard_roundtrip(tmp_path):
    from hftrainer.tasks.causal_language_modeling.checkpoint import load_shards, save_shards

    source = nn.Linear(17, 13, dtype=torch.bfloat16)
    save_shards(source, tmp_path, limit=64)
    result = nn.Linear(17, 13, device="meta", dtype=torch.bfloat16)
    load_shards(result, tmp_path)
    for value, expected in zip(result.parameters(), source.parameters(), strict=True):
        torch.testing.assert_close(value, expected, rtol=0, atol=0)
