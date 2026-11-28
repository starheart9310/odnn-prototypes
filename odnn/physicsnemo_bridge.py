"""NVIDIA PhysicsNeMo compatibility bridge & digital 2D FNO baseline for ODNN operators.

Wraps `DiffractiveNet` in a `physicsnemo.Module` subclass when NVIDIA PhysicsNeMo is
installed (with `MetaData` for checkpointing / Modulus-PhysicsNeMo pipelines), and falls
back cleanly to `torch.nn.Module` with the exact same API on CPU-only machines where
PhysicsNeMo is not installed.

Also provides a compact, standard 2D Fourier Neural Operator (`FNO2d`, Li et al. 2021)
in plain PyTorch as the digital neural-operator reference for head-to-head comparison.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .core import Optics, DiffractiveNet

try:
    import physicsnemo  # type: ignore
    from physicsnemo import Module as _BaseModule, MetaData as _MetaData  # type: ignore
    PHYSICSNEMO_AVAILABLE = True
except ImportError:
    PHYSICSNEMO_AVAILABLE = False
    _BaseModule = nn.Module

    @dataclass
    class _MetaData:
        name: str = "PhysicsNeMoDiffractiveOperator"
        jit: bool = False
        cuda_graphs: bool = False
        amp_cpu: bool = False
        amp_gpu: bool = False


class PhysicsNeMoDiffractiveOperator(_BaseModule):
    """PhysicsNeMo-compatible wrapper around a (single- or multi-stage) optical operator.

    Expects channel-first 2D field tensors `(B, 1, H, W)` following PhysicsNeMo/FNO
    convention and returns `(B, 1, H, W)`. Supports optional oversized phase masks
    (`mask_n > field_n`) to suppress aperture vignetting.
    """

    def __init__(self, field_n: int = 64, mask_n: int = 64, pad: int = 32, n_layers: int = 3,
                 init: str = "4f", flip: bool = True, seed: int = 0):
        if PHYSICSNEMO_AVAILABLE:
            super().__init__(meta=_MetaData(name="OpticalDiffractiveOperator"))
        else:
            super().__init__()
            self.meta = _MetaData(name="OpticalDiffractiveOperator")
        self.field_n = field_n
        self.mask_n = mask_n
        self.margin = (mask_n - field_n) // 2
        assert mask_n >= field_n and (mask_n - field_n) % 2 == 0
        self.optics = Optics(n=mask_n, pad=pad)
        self.net = DiffractiveNet(self.optics, n_layers=n_layers, init=init, seed=seed)
        self.theta = nn.Parameter(torch.zeros(()))
        self.log_gain = nn.Parameter(torch.zeros(()))
        self.flip = flip

    def _embed(self, f: torch.Tensor) -> torch.Tensor:
        if self.margin > 0:
            return F.pad(f, (self.margin, self.margin, self.margin, self.margin))
        return f

    def _crop(self, u: torch.Tensor) -> torch.Tensor:
        if self.margin > 0:
            m = self.margin
            return u[..., m:-m, m:-m]
        return u

    def field(self, f: torch.Tensor) -> torch.Tensor:
        """Accepts (B, H, W) or (B, 1, H, W) -> complex field (B, H, W) cropped to input field."""
        if f.ndim == 4:
            f = f[:, 0]
        u_full = self.net(self._embed(f).to(torch.complex64))
        u = self._crop(u_full)
        return torch.flip(u, (-1, -2)) if self.flip else u

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """PhysicsNeMo convention: (B, 1, H, W) -> (B, 1, H, W); also accepts (B, H, W)."""
        squeeze = x.ndim == 3
        u = self.field(x)
        y = (u * torch.exp(-1j * self.theta)).real * torch.exp(self.log_gain)
        return y if squeeze else y[:, None]

    def efficiency(self, f: torch.Tensor) -> torch.Tensor:
        if f.ndim == 4:
            f = f[:, 0]
        u = self.field(f)
        return u.abs().pow(2).sum((-1, -2)) / (f.pow(2).sum((-1, -2)) + 1e-12)


# ----------------------------------------------------------------------------------------
# Digital 2D Fourier Neural Operator (FNO) baseline
# ----------------------------------------------------------------------------------------
class SpectralConv2d(nn.Module):
    """2D Fourier layer: FFT -> multiply low-frequency modes by learned complex weights -> iFFT."""

    def __init__(self, in_ch: int, out_ch: int, modes1: int, modes2: int):
        super().__init__()
        self.in_ch, self.out_ch = in_ch, out_ch
        self.modes1, self.modes2 = modes1, modes2
        scale = 1.0 / (in_ch * out_ch)
        self.w1 = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes1, modes2, dtype=torch.cfloat))
        self.w2 = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes1, modes2, dtype=torch.cfloat))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        x_ft = torch.fft.rfft2(x)
        out_ft = torch.zeros(b, self.out_ch, h, w // 2 + 1, dtype=torch.cfloat, device=x.device)
        m1, m2 = self.modes1, self.modes2
        out_ft[:, :, :m1, :m2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, :m1, :m2], self.w1)
        out_ft[:, :, -m1:, :m2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, -m1:, :m2], self.w2)
        return torch.fft.irfft2(out_ft, s=(h, w))


class FNO2d(nn.Module):
    """Compact digital 2D FNO matching PhysicsNeMo's channel-first (B, 1, H, W) convention."""

    def __init__(self, modes: int = 12, width: int = 16, n_layers: int = 2):
        super().__init__()
        self.lift = nn.Conv2d(1, width, 1)
        self.spec = nn.ModuleList([SpectralConv2d(width, width, modes, modes) for _ in range(n_layers)])
        self.bypass = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(n_layers)])
        self.proj = nn.Sequential(nn.Conv2d(width, width, 1), nn.GELU(), nn.Conv2d(width, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        squeeze = x.ndim == 3
        if squeeze:
            x = x[:, None]
        h = self.lift(x)
        for sp, bp in zip(self.spec, self.bypass):
            h = F.gelu(sp(h) + bp(h))
        y = self.proj(h)
        return y[:, 0] if squeeze else y

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
