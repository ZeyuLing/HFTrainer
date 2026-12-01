# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Contiguous context parallelism for the V4.1 text backbone."""

import contextlib
from collections.abc import Callable
from typing import Any

"""Rank-ordered sequence gather for multimodal context parallelism."""

import torch
import torch.distributed as dist
from torch.distributed.nn.functional import all_gather


def gather_sequence(tensor: torch.Tensor, group: dist.ProcessGroup | None) -> torch.Tensor:
    """Gather rank-ordered sequence shards, summing remote uses in backward.

    Args:
        tensor: Tensor of shape [batch, local_sequence, ...], with arbitrary
            trailing dimensions. Equal sequence lengths are required on every rank.
        group: CP process group, or None for an identity operation.

    Returns:
        Tensor of shape [batch, global_sequence, ...]. Floating activations retain
        autograd history; integer and boolean metadata are gathered without gradients.
        At CP1 the result aliases the input. No input is mutated.
    """
    if group is None or dist.get_world_size(group) == 1:
        return tensor
    if tensor.requires_grad:
        parts = all_gather(tensor.contiguous(), group=group)
    else:
        parts = [torch.empty_like(tensor) for _ in range(dist.get_world_size(group))]
        dist.all_gather(parts, tensor.contiguous(), group=group)
    return torch.cat(parts, dim=1)
