"""Procedural traffic-sign dataset (stand-in for GTSRB; no download needed).

Ten sign classes are drawn from analytic shape predicates with random rotation, scale,
shift, brightness and noise. Swap `make_signs` for a GTSRB loader to use real photos.
"""
from __future__ import annotations

import numpy as np

CLASSES = ["stop", "yield", "no-entry", "speed-limit", "ahead", "turn-right", "turn-left",
           "warning", "priority", "no-parking"]
CLASSES_ZH = ["停車再開", "讓路", "禁止進入", "速限", "直行", "右轉", "左轉", "警告", "幹道先行", "禁止停車"]


def _tri(x, y, rho, up):
    s = 1.0 if up else -1.0
    y = y * s
    return (-y <= rho) & (0.866 * x + 0.5 * y <= rho) & (-0.866 * x + 0.5 * y <= rho)


def _arrow(xa, ya):
    """Arrow pointing along +ya."""
    shaft = (np.abs(xa) < 0.11) & (ya > -0.5) & (ya < 0.15)
    head = (ya >= 0.1) & (ya < 0.58) & (np.abs(xa) < (0.58 - ya) * 0.85)
    return shaft | head


def _shape(c: int, x, y):
    r = np.hypot(x, y)
    ax, ay = np.abs(x), np.abs(y)
    if c == 0:   # stop: octagon with a bar
        return (ax <= 0.8) & (ay <= 0.8) & ((ax + ay) / 1.41421 <= 0.8) & ~((ay < 0.13) & (ax < 0.5))
    if c == 1:   # yield: inverted triangle outline
        return _tri(x, y, 0.45, False) & ~_tri(x, y, 0.25, False)
    if c == 2:   # no entry: disc with a bar cut out
        return (r < 0.8) & ~((ay < 0.14) & (ax < 0.55))
    if c == 3:   # speed limit: ring + "10"
        e = np.hypot((x - 0.16) / 0.17, y / 0.3)
        return ((r > 0.62) & (r < 0.8)) | ((np.abs(x + 0.22) < 0.06) & (ay < 0.3)) | ((e > 0.6) & (e < 1.0))
    if c == 4:   # ahead only
        return (r < 0.8) & ~_arrow(x, y)
    if c == 5:   # turn right
        return (r < 0.8) & ~_arrow(-y, x)
    if c == 6:   # turn left
        return (r < 0.8) & ~_arrow(y, -x)
    if c == 7:   # warning: triangle outline + "!"
        mark = ((ax < 0.055) & (y > -0.02) & (y < 0.3)) | (np.hypot(x, y + 0.15) < 0.065)
        return (_tri(x, y, 0.45, True) & ~_tri(x, y, 0.27, True)) | mark
    if c == 8:   # priority road: diamond
        d = ax + ay
        return ((d > 0.6) & (d < 0.85)) | (d < 0.35)
    if c == 9:   # no parking: ring + diagonal
        return ((r > 0.62) & (r < 0.8)) | ((np.abs(x - y) / 1.41421 < 0.09) & (r < 0.8))
    raise ValueError(c)


def _render(c, size, rot, scale, dx, dy, ss=4):
    """Render class c for a batch of affine parameters (arrays of shape (B,))."""
    m = size * ss
    lin = (np.arange(m) + 0.5) / m * 2 - 1
    gx, gy = np.meshgrid(lin, -lin, indexing="xy")          # y up
    gx = gx[None] - dx[:, None, None]
    gy = gy[None] - dy[:, None, None]
    cr, sr = np.cos(rot)[:, None, None], np.sin(rot)[:, None, None]
    x = (cr * gx + sr * gy) / scale[:, None, None]
    y = (-sr * gx + cr * gy) / scale[:, None, None]
    img = _shape(c, x, y).astype(np.float32)
    return img.reshape(-1, size, ss, size, ss).mean((2, 4))


def templates(size: int = 32) -> np.ndarray:
    """Clean prototypes, shape (10, size, size) in [0, 1]."""
    one, zero = np.ones(1), np.zeros(1)
    return np.concatenate([_render(c, size, zero, 0.95 * one, zero, zero) for c in range(10)])


def make_signs(n_per_class: int, size: int = 32, seed: int = 0, jitter: float = 1.0,
               noise: float = 0.05):
    """Returns X (N, size, size) float32 in [0,1] and labels y (N,)."""
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for c in range(10):
        b = n_per_class
        rot = rng.uniform(-0.14, 0.14, b) * jitter
        scale = 0.92 + rng.uniform(-0.12, 0.1, b) * jitter
        dx, dy = rng.uniform(-0.12, 0.12, (2, b)) * jitter
        img = _render(c, size, rot, scale, dx, dy)
        img = img * rng.uniform(0.7, 1.0, (b, 1, 1))
        img = img + noise * rng.standard_normal(img.shape)
        xs.append(np.clip(img, 0, 1).astype(np.float32))
        ys.append(np.full(b, c))
    x, y = np.concatenate(xs), np.concatenate(ys)
    perm = rng.permutation(len(y))
    return x[perm], y[perm]
