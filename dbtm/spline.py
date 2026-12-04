import numpy as np
import torch
import torch.nn as nn
from numpy.polynomial.hermite import hermgauss
from scipy.interpolate import CubicSpline
from scipy.special import log_ndtr


class TorchCubicSpline(nn.Module):
    # evaluates a scipy CubicSpline on device from its knots and coefficients
    def __init__(self, scipy_spline):
        super().__init__()
        self.register_buffer('_x', torch.from_numpy(
            np.ascontiguousarray(scipy_spline.x, dtype=np.float64)))
        self.register_buffer('_c', torch.from_numpy(
            np.ascontiguousarray(scipy_spline.c, dtype=np.float64)))

    def forward(self, t):
        dtype = t.dtype
        t = t.to(self._x.dtype)
        idx = (torch.searchsorted(self._x, t, right=True) - 1).clamp(
            0, self._c.shape[1] - 1)
        dt = t - self._x[idx]
        a, b, c, d = (self._c[i][idx] for i in range(4))
        return (((a * dt + b) * dt + c) * dt + d).to(dtype)


def build_argmax_schedule(K, n_points=10000):
    # maps the probability that argmax of a noised one-hot recovers the right
    # class (rescaled to [0, 1]) to the data weight that achieves it
    xh, wh = hermgauss(100)
    wh = wh / np.sqrt(np.pi)
    nodes = np.sqrt(2.0) * xh
    data_weight = np.linspace(0.0, 1.0, n_points)
    mean_shift = data_weight / np.maximum(1.0 - data_weight, 1e-12)
    log_cdf = log_ndtr(nodes[None, :] + mean_shift[:, None])
    prob_correct = np.sum(wh * np.exp((K - 1) * log_cdf), axis=-1)
    prob_level = (K / (K - 1.0)) * (prob_correct - 1.0 / K)
    prob_level += (data_weight - 1.0) * 1e-10
    prob_level = np.clip(prob_level, 0.0, 1.0)
    order = np.argsort(prob_level)
    prob_uniq, first = np.unique(prob_level[order], return_index=True)
    return CubicSpline(prob_uniq, data_weight[order][first])
