"""Single-process SGD with disk-backed FP32 masters and row-sparse embedding state."""
import math
import os
from pathlib import Path
import tempfile

import torch


class MasterSGD(torch.optim.Optimizer):
    """Keep FP32 updates between steps, including when the BF16 weight does not change."""

    def __init__(self, params, lr, scratch_directory, max_grad_norm=1.0):
        if lr < 0 or max_grad_norm <= 0 or not scratch_directory:
            raise ValueError("Expected nonnegative lr, positive max_grad_norm and a scratch directory")
        super().__init__(params, dict(lr=lr, max_grad_norm=max_grad_norm))
        Path(scratch_directory).mkdir(parents=True, exist_ok=True)
        self.scratch = tempfile.TemporaryDirectory(prefix="master-sgd-", dir=scratch_directory)
        self.file_count = 0

    def _mapped_copy(self, source):
        path = Path(self.scratch.name) / str(self.file_count)
        self.file_count += 1
        # Exhausted scratch must raise OSError before touching the mapping.
        with path.open("xb") as file:
            os.posix_fallocate(file.fileno(), 0, source.numel() * torch.float32.itemsize)
        master = torch.from_file(str(path), shared=True, size=source.numel(),
                                 dtype=torch.float32).view(source.shape)
        master.copy_(source.detach())
        return master

    def load_state_dict(self, state_dict):
        # Optimizer.load_state_dict normally casts floating state to the parameter
        # dtype. Restore the master separately, retaining every FP32 bit.
        saved = state_dict["state"]
        super().load_state_dict(dict(state={}, param_groups=state_dict["param_groups"]))
        for group, incoming in zip(self.param_groups, state_dict["param_groups"], strict=True):
            for param, key in zip(group["params"], incoming["params"], strict=True):
                if key not in saved:
                    continue
                entry = saved[key]
                master = entry["master"]
                if master.dtype != torch.float32:
                    raise ValueError("Expected an FP32 master in MasterSGD checkpoint")
                if "rows" in entry:
                    self.state[param] = dict(master=master.cpu().clone(), rows=entry["rows"].cpu().clone())
                else:
                    if master.shape != param.shape:
                        raise ValueError("Master shape differs from parameter")
                    self.state[param]["master"] = self._mapped_copy(master)

    @staticmethod
    def _update_rows(param, grad, state, alpha):
        rows = grad.indices()[0].cpu()
        values = param.index_select(0, rows.to(param.device)).float().cpu()
        previous = state.get("rows", rows[:0])
        union = torch.unique(torch.cat((previous, rows)), sorted=True)
        masters = torch.empty((union.numel(), param.size(1)), dtype=torch.float32)
        positions = torch.searchsorted(union, rows)
        masters.index_copy_(0, positions, values)
        if previous.numel():
            masters.index_copy_(0, torch.searchsorted(union, previous), state["master"])
        values = masters.index_select(0, positions).add_(grad.values().cpu(), alpha=alpha)
        masters.index_copy_(0, positions, values)
        param.index_copy_(0, rows.to(param.device), values.to(param))
        state.update(rows=union, master=masters)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        norms = {}
        for group in self.param_groups:
            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                values = g.float().coalesce().values() if g.is_sparse else g
                norm = torch.linalg.vector_norm(values, dtype=torch.float32)
                norms.setdefault(norm.device, []).append(norm)
        total = sum(float(torch.stack(group_norms).square().sum()) for group_norms in norms.values()) ** .5
        if not math.isfinite(total):
            raise FloatingPointError("Nonfinite gradient norm before MasterSGD update")
        for group in self.param_groups:
            alpha = -group["lr"] * min(1., group["max_grad_norm"] / (total + 1e-6))
            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                if g.is_sparse:
                    self._update_rows(p, g.float().coalesce(), self.state[p], alpha)
                elif p.dtype == torch.float32:
                    p.add_(g, alpha=alpha)
                elif p.dtype == torch.bfloat16:
                    state = self.state[p]
                    if "master" not in state:
                        state["master"] = self._mapped_copy(p)
                    # Transfer bounded slices of resident gradients and updated weights.
                    master = state["master"].view(-1)
                    for w, v, grad in zip(p.view(-1).split(1 << 20), master.split(1 << 20),
                                          g.reshape(-1).split(1 << 20), strict=True):
                        v.add_(grad.to(device="cpu", dtype=torch.float32), alpha=alpha)
                        w.copy_(v)
                else:
                    raise TypeError(f"Unsupported MasterSGD dtype {p.dtype}")
        return loss
