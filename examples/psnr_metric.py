"""Minimal numpy metrics in the uib signature f(ref, dis, ppd) -> distance (larger = more different).

    uib evaluate --metric examples/psnr_metric.py:psnr_distance --sizes 0.5,1,2
"""
import numpy as np


def psnr_distance(ref, dis, ppd):
    """Negative PSNR (dB): a distance. ppd is ignored (PSNR has no notion of viewing geometry)."""
    mse = np.mean((ref.astype(np.float64) - dis.astype(np.float64)) ** 2)
    return -10 * np.log10(255.0 ** 2 / max(mse, 1e-10))


def rmse_distance(ref, dis, ppd):
    return float(np.sqrt(np.mean((ref.astype(np.float64) - dis.astype(np.float64)) ** 2)))


def random_distance(ref, dis, ppd, _rng=np.random.default_rng(0)):
    """A metric that knows nothing: correlations should be ~0."""
    return float(_rng.random())
