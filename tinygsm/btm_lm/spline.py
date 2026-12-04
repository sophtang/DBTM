"""GPU-native cubic spline and argmax-schedule utilities."""

import torch
import torch.nn as nn
import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.special import log_ndtr
from scipy.interpolate import CubicSpline


class TorchCubicSpline(nn.Module):
    """GPU-native cubic spline built from SciPy CubicSpline coefficients.

    stores knots and polynomial coefficients as GPU buffers so evaluation is
    on-device; supports value and first-derivative eval and is differentiable
    via PyTorch autograd (forward- and reverse-mode).
    """

    def __init__(self, scipy_spline):
        super().__init__()
        import numpy as np

        # knots: shape (n,), the x-breakpoints
        x = np.ascontiguousarray(scipy_spline.x, dtype=np.float64)
        # coefficients: shape (4, n-1), [a, b, c, d] per interval
        c = np.ascontiguousarray(scipy_spline.c, dtype=np.float64)

        self.register_buffer("_x", torch.from_numpy(x))
        self.register_buffer("_c", torch.from_numpy(c))

    def forward(self, t: torch.Tensor, nu: int = 0) -> torch.Tensor:
        """evaluate the spline (nu=0) or its first derivative (nu=1).

        query points t may be any shape; values outside the knot range are
        clamped to the boundary intervals.
        """
        orig_dtype = t.dtype
        t = t.to(self._x.dtype)

        # searchsorted gives insertion point, subtract 1 for the left knot, clamp
        idx = torch.searchsorted(self._x, t, right=True) - 1
        idx = idx.clamp(0, self._c.shape[1] - 1)

        # local coordinate within interval
        dt = t - self._x[idx]

        a = self._c[0][idx]
        b = self._c[1][idx]
        c = self._c[2][idx]
        d = self._c[3][idx]

        if nu == 0:
            # horner: ((a*dt + b)*dt + c)*dt + d
            out = ((a * dt + b) * dt + c) * dt + d
        elif nu == 1:
            # derivative: (3a*dt + 2b)*dt + c
            out = (3.0 * a * dt + 2.0 * b) * dt + c
        else:
            raise ValueError(f"Only nu=0 and nu=1 supported, got {nu}")

        return out.to(orig_dtype)


def build_argmax_schedule(K: int, n_points: int = 10000):
    """build a cubic spline for the argmax-probability time schedule.

    for vocab size K, integrates (via gauss-hermite) the probability that argmax
    of a gaussian-corrupted K-dim one-hot recovers the correct category, and
    returns a spline mapping prob_level (0..1) -> data_weight (0..1).
    """

    # gauss-hermite nodes/weights, converted to N(0,1) measure
    n_gh = 100
    xh, wh = hermgauss(n_gh)
    wh = wh / np.sqrt(np.pi)
    nodes = np.sqrt(2.0) * xh

    # evaluate recovery probability on a uniform grid of data weights
    data_weight = np.linspace(0.0, 1.0, n_points)
    noise_scale = np.maximum(1.0 - data_weight, 1e-12)
    mean_shift = data_weight / noise_scale

    # vectorised gh integration: shape (n_points, n_gh)
    log_cdf = log_ndtr(nodes[None, :] + mean_shift[:, None])
    prob_correct = np.sum(wh * np.exp((K - 1) * log_cdf), axis=-1)

    # rescale so prob=0 at random chance (1/K) and prob=1 at perfect recovery
    prob_level = (K / (K - 1.0)) * (prob_correct - 1.0 / K)
    prob_level += (data_weight - 1.0) * 1e-10             # monotonicity nudge
    prob_level = np.clip(prob_level, 0.0, 1.0)

    # inverse spline: prob_level -> data_weight (needs strictly increasing x)
    order = np.argsort(prob_level)
    prob_uniq, first = np.unique(prob_level[order], return_index=True)
    return CubicSpline(prob_uniq, data_weight[order][first])
