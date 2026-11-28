"""ODNN core: scalar diffraction (band-limited angular spectrum) + phase masks + detectors.

Physical picture
----------------
  input plane --z--> [phase mask 1] --z--> [phase mask 2] ... --z--> detector plane

* Free-space propagation is a fixed, unitary, fully-connecting linear layer.
* Each phase-mask pixel is one trainable "neuron" (weight = exp(i*phi)).
* The only nonlinearity is at the detector (|u|^2, or homodyne Re{u} with a reference beam).

Everything is plain PyTorch so the same model can be trained with backprop (in silico),
with local rules (BCM, in-situ adjoint), or wrapped into other frameworks (PhysicsNeMo).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Optics:
    """Geometry of one diffractive stage. Defaults: 532 nm, 16 um pixels, 64x64, 30 mm spacing.

    With these numbers the diffraction cone of one pixel (half-angle lambda/2p ~ 0.95 deg)
    spreads over ~1 mm after 30 mm, i.e. the whole 1.02 mm aperture: every pixel talks to
    every pixel of the next layer (a fully connected layer).
    """

    n: int = 64                # pixels per side of every mask / detector plane
    pad: int = 32              # zero padding per side during propagation (light leaving is lost)
    pitch: float = 16e-6       # pixel pitch [m]
    wavelength: float = 532e-9  # [m]
    z: float = 30e-3           # layer spacing [m]

    @property
    def grid(self) -> int:
        return self.n + 2 * self.pad

    def kernel(self, z: float | None = None) -> torch.Tensor:
        """Band-limited angular-spectrum transfer function H(fx, fy; z) on the padded grid."""
        z = self.z if z is None else z
        g, p, lam = self.grid, self.pitch, self.wavelength
        f = np.fft.fftfreq(g, d=p)
        fx, fy = np.meshgrid(f, f, indexing="xy")
        arg = 1.0 / lam**2 - fx**2 - fy**2
        # carrier exp(i 2 pi z / lambda) removed (float64 here, cast later)
        phase = 2 * np.pi * z * (np.sqrt(np.maximum(arg, 0.0)) - 1.0 / lam)
        h = np.exp(1j * phase) * (arg > 0)
        # Matsushima & Shimobaba band limit: avoid aliasing of the chirp
        df = 1.0 / (g * p)
        fmax = 1.0 / (lam * math.sqrt((2 * df * z) ** 2 + 1))
        h = h * ((np.abs(fx) < fmax) & (np.abs(fy) < fmax))
        return torch.from_numpy(h).to(torch.complex64)

    def to_dict(self) -> dict:
        return asdict(self)


def propagate(u: torch.Tensor, h: torch.Tensor, pad: int) -> torch.Tensor:
    """Free-space propagation of field u (..., n, n) with kernel h; crops back to (n, n).

    The crop models a finite aperture at every plane: energy diffracted outside is lost.
    """
    if pad:
        u = F.pad(u, (pad, pad, pad, pad))
    u = torch.fft.ifft2(torch.fft.fft2(u) * h)
    if pad:
        u = u[..., pad:-pad, pad:-pad]
    return u


class DiffractiveNet(nn.Module):
    """A stack of phase-only diffractive layers separated by free space."""

    def __init__(self, optics: Optics | None = None, n_layers: int = 3, init: str = "random",
                 seed: int | None = 0):
        super().__init__()
        self.optics = optics or Optics()
        self.n_layers = n_layers
        n = self.optics.n
        g = torch.Generator().manual_seed(seed) if seed is not None else None
        if init == "random":
            ph = 2 * math.pi * torch.rand(n_layers, n, n, generator=g)
        elif init == "zeros":
            ph = torch.zeros(n_layers, n, n)
        elif init == "4f":  # lens - free mask(s) - lens : a physics-informed start
            ph = torch.zeros(n_layers, n, n)
            ph[0] = lens_phase(self.optics)
            ph[-1] = lens_phase(self.optics)
        else:
            raise ValueError(init)
        self.phase = nn.Parameter(ph)
        self.register_buffer("h", self.optics.kernel(), persistent=False)

    def masks(self) -> torch.Tensor:
        return torch.exp(1j * self.phase)

    def forward(self, u: torch.Tensor, return_planes: bool = False):
        """u: complex field (..., n, n) at the input plane -> field at the detector plane."""
        u = u.to(torch.complex64)
        pad = self.optics.pad
        t = self.masks()
        planes = []
        for l in range(self.n_layers):
            u = propagate(u, self.h, pad)
            if return_planes:
                planes.append(u)
            u = u * t[l]
        u = propagate(u, self.h, pad)
        if return_planes:
            return u, planes
        return u

    def n_neurons(self) -> int:
        return self.phase.numel()


def lens_phase(o: Optics, f: float | None = None) -> torch.Tensor:
    """Thin-lens phase -pi r^2 / (lambda f), default f = layer spacing (2f/4f systems)."""
    f = o.z if f is None else f
    c = (torch.arange(o.n) - (o.n - 1) / 2) * o.pitch
    x, y = torch.meshgrid(c, c, indexing="xy")
    return torch.remainder(-math.pi * (x**2 + y**2) / (o.wavelength * f), 2 * math.pi)


# ----------------------------------------------------------------------------------------
# encoders / readouts
# ----------------------------------------------------------------------------------------
def upsample(x: torch.Tensor, n: int) -> torch.Tensor:
    """Nearest-neighbour upsample a (..., m, m) image to (..., n, n) (n multiple of m)."""
    k = n // x.shape[-1]
    return x.repeat_interleave(k, -1).repeat_interleave(k, -2)


def block_modes(n: int, m: int) -> torch.Tensor:
    """m*m 'macro-pixel' modes (each an (n/m)x(n/m) block) -> tensor (m*m, n, n)."""
    eye = torch.eye(m * m).reshape(m * m, m, m)
    return upsample(eye, n)


def detector_regions(n: int, k: int, size: int = 6, rows: tuple[int, ...] | None = None) -> torch.Tensor:
    """k square detector regions laid out in rows on the n x n output plane -> (k, n, n)."""
    if rows is None:
        rows = {10: (3, 4, 3), 4: (2, 2), 8: (3, 2, 3), 2: (2,), 1: (1,), 16: (4, 4, 4, 4), 6: (3, 3)}[k]
    reg = torch.zeros(k, n, n)
    i = 0
    for r, cnt in enumerate(rows):
        cy = int(round((r + 1) * n / (len(rows) + 1)))
        for c in range(cnt):
            cx = int(round((c + 1) * n / (cnt + 1)))
            reg[i, cy - size // 2: cy - size // 2 + size, cx - size // 2: cx - size // 2 + size] = 1
            i += 1
    return reg


def region_energy(u: torch.Tensor, regions: torch.Tensor) -> torch.Tensor:
    """Photodetector readout: integrated intensity in each region. (..., n, n) -> (..., k)."""
    return torch.einsum("...xy,kxy->...k", u.abs() ** 2, regions)


def homodyne(u: torch.Tensor, theta: torch.Tensor | float = 0.0) -> torch.Tensor:
    """Ideal balanced homodyne readout: Re{u e^{-i theta}} (signed, linear in the field).

    Physically: interfere u with a strong reference r e^{i theta}; (|u+r|^2 - |u-r|^2) / 4r.
    """
    if not torch.is_tensor(theta):
        theta = torch.tensor(theta)
    return (u * torch.exp(-1j * theta)).real


def transfer_matrix(net: DiffractiveNet, in_modes: torch.Tensor, out_modes: torch.Tensor) -> torch.Tensor:
    """Complex matrix T[o, i] = <out_o | net | in_i> seen between two sets of spatial modes.

    Because the optics is linear in the field, T fully characterises what the network
    computes between those mode sets. Used to *synthesise* a target synaptic matrix optically.
    """
    u = net(in_modes.to(torch.complex64))                      # (Mi, n, n)
    norm = out_modes.flatten(1).abs().pow(2).sum(1)             # (Mo,)
    t = torch.einsum("oxy,ixy->oi", out_modes.to(torch.complex64).conj(), u)
    return t / norm[:, None]


def matrix_fidelity(t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """|<T, W>|^2 / (|T|^2 |W|^2): 1 when T = c * W for some complex scalar c."""
    w = w.to(t.dtype)
    return (torch.vdot(w.flatten(), t.flatten()).abs() ** 2) / (
        t.abs().pow(2).sum() * w.abs().pow(2).sum())


def best_scale(t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Complex c minimising |T - c W|."""
    w = w.to(t.dtype)
    return torch.vdot(w.flatten(), t.flatten()) / w.abs().pow(2).sum()


def fit_operator(net: DiffractiveNet, in_modes, out_modes, target, steps=1500, lr=0.05,
                 eff_weight=0.0, log=None):
    """Train phase masks so that the mode-to-mode transfer matrix is proportional to `target`."""
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    hist = []
    for it in range(steps):
        t = transfer_matrix(net, in_modes, out_modes)
        fid = matrix_fidelity(t, target)
        loss = 1 - fid
        if eff_weight:
            loss = loss - eff_weight * torch.log(t.abs().pow(2).sum() + 1e-12)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        hist.append(float(fid.detach()))
        if log and (it % log == 0 or it == steps - 1):
            print(f"  step {it:5d}  fidelity {float(fid.detach()):.4f}  |T|^2 {float(t.detach().abs().pow(2).sum()):.3e}")
    return hist


def wrap_phase(p: torch.Tensor) -> np.ndarray:
    return torch.remainder(p.detach(), 2 * math.pi).cpu().numpy().astype(np.float32)
