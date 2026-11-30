"""Thin adapter: any torch model/metric that takes two image batches (N x 3 x H x W, float in [0, 1]) and returns a
distance becomes a UIB model f(ref, dis, ppd) -> float. torch is only needed for this example.

    uib evaluate --metric examples/torch_adapter.py:lpips_distance --device cuda --trained-on bapps
"""
import numpy as np


class TorchMetric:
    """Wraps model(x_dis, x_ref) -> distance (or similarity, with sign=-1). Batch-free: one pair per call.
    pass_ppd=True calls model(x_dis, x_ref, ppd) for models that use the viewing geometry."""

    def __init__(self, model, device='cpu', sign=1.0, pass_ppd=False, ref_first=False):
        import torch
        self.torch, self.device, self.sign, self.pass_ppd, self.ref_first = torch, torch.device(device), sign, pass_ppd, ref_first
        self.model = model.to(self.device).eval() if hasattr(model, 'to') else model
        self.__name__ = getattr(model, '__name__', type(model).__name__)

    def _t(self, a):
        return self.torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1)[None].float().div(255).to(self.device)

    def __call__(self, ref, dis, ppd):
        with self.torch.no_grad():
            x, y = self._t(ref), self._t(dis)
            args = (x, y) if self.ref_first else (y, x)
            v = self.model(*args, ppd) if self.pass_ppd else self.model(*args)
        return self.sign * float(v.detach().float().mean().cpu()) if hasattr(v, 'detach') else self.sign * float(v)


_cache = {}


def lpips_distance(ref, dis, ppd, device='cpu'):
    """LPIPS-Alex through pyiqa (pip install pyiqa). LPIPS was trained on BAPPS: declare --trained-on bapps."""
    if device not in _cache:
        import pyiqa
        _cache[device] = TorchMetric(pyiqa.create_metric('lpips', device=device, as_loss=False), device)
    return _cache[device](ref, dis, ppd)


def cvvdp_distance(ref, dis, ppd, device='cpu'):
    """ColorVideoVDP (pip install cvvdp) with the display geometry of the pair: JOD -> distance = 10 - JOD."""
    key = ('cvvdp', device, ppd)
    if key not in _cache:
        import pycvvdp
        _cache[key] = pycvvdp.cvvdp(display_name='standard_fhd', device=device, quiet=True,
                                    display_geometry=pycvvdp.vvdp_display_geometry((1920, 1080), ppd=ppd))
    return 10.0 - float(_cache[key].predict(dis, ref, dim_order='HWC')[0])
