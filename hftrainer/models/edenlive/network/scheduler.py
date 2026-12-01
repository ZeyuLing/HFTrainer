"""Order-two flow UniPC (BH2), specialized to the published bidirectional profile."""

import numpy as np
import torch


class FlowUniPC:
    def __init__(self, steps, device, shift=5.0):
        if steps < 1:
            raise ValueError("steps must be positive")
        sigma = 1 - np.linspace(1, 0.001, steps + 1)
        sigma = (shift * sigma / (1 + (shift - 1) * sigma))[::-1][:-1]
        self.timesteps = torch.as_tensor((sigma * 1000).astype("int64"), device=device)
        self.sigmas = torch.tensor([*sigma, 0.0], dtype=torch.float32)
        self.log_snr = torch.log1p(-self.sigmas) - self.sigmas.log()
        self.previous_clean = self.older_clean = self.previous_sample = None

    def step(self, i, velocity, sample):
        sigma = self.sigmas
        clean = sample - sigma[i] * velocity
        if i:
            h = self.log_snr[i] - self.log_snr[i - 1]
            phi = torch.expm1(-h)
            correction = (clean - self.previous_clean) * 0.5
            if i > 1:
                r = (self.log_snr[i - 2] - self.log_snr[i - 1]) / h
                b1 = (phi / (-h) - 1) / phi
                b2 = 2 * ((phi / (-h) - 1) / (-h) - 0.5) / phi
                w1 = (b2 - r * b1) / (1 - r)
                correction = (b1 - w1) * (
                    self.older_clean - self.previous_clean
                ) / r + w1 * (clean - self.previous_clean)
            sample = sigma[i] / sigma[i - 1] * self.previous_sample - (
                1 - sigma[i]
            ) * phi * (self.previous_clean + correction)
        h = self.log_snr[i + 1] - self.log_snr[i]
        prediction = clean
        if i and i + 1 < len(self.timesteps):
            ratio = (self.log_snr[i - 1] - self.log_snr[i]) / h
            prediction = clean + 0.5 * (self.previous_clean - clean) / ratio
        self.previous_sample = sample
        self.older_clean, self.previous_clean = self.previous_clean, clean
        return (
            sigma[i + 1] / sigma[i] * sample
            - (1 - sigma[i + 1]) * torch.expm1(-h) * prediction
        )
