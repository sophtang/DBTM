"""edm-style per-timestep loss weighting (karras edm2 / kendall-gal).

network w(t) used only in the loss: terms rescaled as delta_sq / exp(w(t)) +
w(t) so each noise level contributes equal-magnitude gradients and w(t) learns
log E[delta_sq | t]. linear (no-conv) path only.
"""

import math

import numpy as np
import torch
import torch.nn as nn


def _normalize(x, dim=None, eps=1e-4):
    if dim is None:
        dim = list(range(1, x.ndim))
    norm = torch.linalg.vector_norm(x, dim=dim, keepdim=True, dtype=torch.float32)
    norm = torch.add(eps, norm, alpha=np.sqrt(norm.numel() / x.numel()))
    return x / norm.to(x.dtype)


class _MPConv(nn.Module):
    # magnitude-preserving linear layer (weight-normalized matmul).
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels))

    def forward(self, x, gain=1):
        w = self.weight.to(torch.float32)
        w = _normalize(w)
        w = w * (gain / np.sqrt(w[0].numel()))
        return x @ w.t().to(x.dtype)


class _MPFourier(nn.Module):
    def __init__(self, num_channels, bandwidth=1):
        super().__init__()
        self.register_buffer(
            'freqs', 2 * np.pi * torch.randn(num_channels) * bandwidth)
        self.register_buffer('phases', 2 * np.pi * torch.rand(num_channels))

    def forward(self, x):
        y = x.to(torch.float32)
        y = y.ger(self.freqs.to(torch.float32))
        y = y + self.phases.to(torch.float32)
        y = y.cos() * np.sqrt(2)
        return y.to(x.dtype)


class LossWeightingNetwork(nn.Module):
    """maps a 1d time (and conditioning time) to a scalar weighting w(t)."""

    def __init__(self, channels=128, clamp_min=-10.0, clamp_max=10.0):
        super().__init__()
        self.emb_fourier = _MPFourier(channels)
        self.emb_noise_t = _MPConv(channels, channels)
        self.emb_noise_t_cond = _MPConv(channels, channels)
        self.linear = _MPConv(channels, 1)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, t, t_cond):
        # t, t_cond: 1d (N,). returns (N,) weighting.
        t_emb = self.emb_noise_t(self.emb_fourier(t))
        t_cond_emb = self.emb_noise_t_cond(self.emb_fourier(t_cond))
        combined = (t_emb + t_cond_emb) / math.sqrt(2.0)
        w = self.linear(combined).squeeze(-1)
        return torch.clamp(w, self.clamp_min, self.clamp_max)
