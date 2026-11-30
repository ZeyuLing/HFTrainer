# Copyright (c) 2026 SandAI. All Rights Reserved.
# Adapted from SandAI MAGI-2-preview (Apache-2.0). See ../UPSTREAM.md.
import math

import numpy as np
import torch

from hftrainer.registry import MODEL_COMPONENTS


@MODEL_COMPONENTS.register_module()
class Magi2PreviewFlowUniPC:
    """Order-two BH2 UniPC for the published Preview flow-prediction path."""

    def __init__(self, num_steps: int = 100, shift: float = 7.0):
        if num_steps < 1 or not math.isfinite(shift) or shift <= 0:
            raise ValueError("UniPC requires a positive step count and finite positive shift")
        sigmas = np.linspace(float(np.float32(0.999)), 0.0, num_steps + 1)[:-1]
        sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
        self.timesteps = torch.from_numpy((sigmas * 1000).astype(np.int64))
        self.sigmas = torch.from_numpy(np.concatenate((sigmas, [0.0])).astype(np.float32))
        self.log_snr = (1 - self.sigmas).log() - self.sigmas.log()
        self._index = 0
        self._last_order = 0
        self._last_sample = None
        self._previous_x0 = None
        self._last_x0 = None

    def _base_update(self, sample, x0, start, end):
        sigma, sigma_next = self.sigmas[start], self.sigmas[end]
        h = self.log_snr[end] - self.log_snr[start]
        coefficient = (1 - sigma_next) * torch.expm1(-h)
        return (sigma_next / sigma) * sample - coefficient * x0, coefficient, h

    def step(self, velocity: torch.Tensor, sample: torch.Tensor) -> torch.Tensor:
        index = self._index
        if index >= len(self.timesteps):
            raise ValueError("MAGI-2 UniPC schedule is exhausted")
        x0 = sample - self.sigmas[index] * velocity
        if index > 0:
            base, coefficient, h = self._base_update(self._last_sample, self._last_x0, index - 1, index)
            delta = x0 - self._last_x0
            if self._last_order == 1:
                correction = 0.5 * delta
            else:
                ratio = (self.log_snr[index - 2] - self.log_snr[index - 1]) / h
                phi = torch.expm1(-h)
                moment0 = (phi / (-h) - 1) / phi
                moment1 = ((phi / (-h) - 1) / (-h) - 0.5) * 2 / phi
                rho_old = (moment0 - moment1) / (1 - ratio)
                rho_new = moment0 - rho_old
                correction = (
                    rho_old.to(sample.dtype) * ((self._previous_x0 - self._last_x0) / ratio)
                    + rho_new.to(sample.dtype) * delta
                )
            sample = (base - coefficient * correction).to(sample.dtype)

        base, coefficient, h = self._base_update(sample, x0, index, index + 1)
        order = 1 if index in (0, len(self.timesteps) - 1) else 2
        if order == 2:
            ratio = (self.log_snr[index - 1] - self.log_snr[index]) / h
            base = base - coefficient * 0.5 * ((self._last_x0 - x0) / ratio)

        self._last_sample = sample
        self._previous_x0 = self._last_x0
        self._last_x0 = x0
        self._last_order = order
        self._index += 1
        return base.to(sample.dtype)
