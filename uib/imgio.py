"""Image I/O and resampling used both to build the cache and to evaluate.

All images are handled as uint8 RGB arrays (H x W x 3). The UIB uses the images as released; resampling (Pillow,
Lanczos, reference and distorted alike) is only used to test a model at other sizes (--sizes)."""
import hashlib

import numpy as np
from PIL import Image


def load_rgb(path):
    """uint8 array H x W x 3."""
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB'))


def resize_pil(im, factor):
    """Lanczos resize of a PIL image by `factor` (new size = round(size * factor)); factor 1 returns it unchanged."""
    if factor == 1.0:
        return im
    w, h = im.size
    return im.resize((max(1, round(w * factor)), max(1, round(h * factor))), Image.LANCZOS)


def resize(a, factor):
    """Lanczos resize of a uint8 RGB array by `factor` (same rule as resize_pil)."""
    if factor == 1.0:
        return a
    return np.asarray(resize_pil(Image.fromarray(a), factor))


def pixel_md5(a):
    """md5 of the decoded RGB pixels (independent of the file format and of the PNG encoder)."""
    a = np.ascontiguousarray(a, dtype=np.uint8)
    return hashlib.md5(a.tobytes() + str(a.shape).encode()).hexdigest()


def file_hash(path, algo='sha256', chunk=1 << 22):
    h = hashlib.new(algo)
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()
