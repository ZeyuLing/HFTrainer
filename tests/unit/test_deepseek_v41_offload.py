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


def test_full_checkpoint_export_without_base_weight_files(tmp_path):
    import json

    from hftrainer.models.deepseek_v41.bundle import LocalDeepSeekV41
    from hftrainer.models.deepseek_v41.offload import export_full_training_checkpoint
    from test_deepseek_v41_network import tiny_config

    base = tmp_path / "base"
    base.mkdir()
    config = tiny_config()
    (base / "config.json").write_text(json.dumps(config))
    vocab = {"[UNK]": 0, **{f"word{i}": i for i in range(1, 64)}}
    (base / "tokenizer.json").write_text(json.dumps({
        "model": {"type": "WordPiece", "vocab": vocab, "unk_token": "[UNK]"},
    }))
    (base / "tokenizer_config.json").write_text(json.dumps({"unk_token": "[UNK]"}))

    network = LocalDeepSeekV41(config)
    state = network.state_dict()
    checkpoint = tmp_path / "model.pt"
    torch.save({
        "model": state,
        "__hftrainer_meta__": {"modules": {"model": {"checkpoint_format": "full", "is_lora": False}}},
    }, checkpoint)
    exported = tmp_path / "export"
    export_full_training_checkpoint(base, checkpoint, exported)
    reloaded = LocalDeepSeekV41.from_pretrained(exported)
    assert json.loads((exported / "config.json").read_text())["_hftrainer_weight_layout"] == "dense_offloaded_v1"
    assert state.keys() == reloaded.state_dict().keys()
    for name, value in reloaded.state_dict().items():
        torch.testing.assert_close(value, state[name], rtol=0, atol=0)

    from hftrainer.models.deepseek_v41.bundle import DeepSeekV41Bundle

    adapter = DeepSeekV41Bundle.from_pretrained(
        str(exported), model_kwargs=dict(bank_mode="streamed"),
        model_overrides=dict(trainable="lora", lora_cfg=dict(rank=2, target_modules=["attn.wq_a"])),
    )
    ids = torch.tensor([[1, 2, 3, 4]])
    loss = adapter.forward_logits(ids, torch.ones_like(ids), labels=ids).loss
    loss.backward()
    grads = [p.grad for p in adapter.trainable_parameters() if p.grad is not None]
    assert grads and any(torch.count_nonzero(g) for g in grads)


def test_master_sgd_accumulates_and_resumes(tmp_path):
    from hftrainer.optim.master_sgd import MasterSGD

    dense = nn.Parameter(torch.ones(3, dtype=torch.bfloat16))
    table = nn.Parameter(torch.ones(5, 2, dtype=torch.bfloat16))
    reference = [p.detach().float().clone() for p in (dense, table)]
    optimizer = MasterSGD([dense, table], lr=.001, scratch_directory=tmp_path)
    for step in range(12):
        indices = torch.tensor([[step % 3, 2]])
        values = torch.ones(2, 2, dtype=torch.bfloat16)
        table.grad = torch.sparse_coo_tensor(indices, values, table.shape)
        dense.grad = torch.ones_like(dense)
        gradients = [dense.grad.float(), table.grad.float().to_dense()]
        norm = torch.cat([g.flatten() for g in gradients]).norm().item()
        for master, grad in zip(reference, gradients, strict=True):
            master.add_(grad, alpha=-.001 / (norm + 1e-6))
        optimizer.step()
        for param, master in zip((dense, table), reference, strict=True):
            torch.testing.assert_close(param, master.bfloat16(), rtol=0, atol=0)
        if step == 4:
            path = tmp_path / "optimizer.bin"
            torch.save(optimizer.state_dict(), path)
            optimizer = MasterSGD([dense, table], lr=1, scratch_directory=tmp_path)
            optimizer.load_state_dict(torch.load(path, weights_only=True, mmap=True))
    assert torch.all(dense < 1)
    torch.testing.assert_close(optimizer.state[dense]["master"], reference[0], rtol=0, atol=0)
