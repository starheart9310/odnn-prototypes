"""Neurophysics Demo V: Optical Continuous Ring Attractor (Head-Direction Cells).

Arranges K = 16 head-direction neurons physically on a ring in the 64x64 optical plane
and trains 3 diffractive phase masks to synthesize the Ben-Yishai / Sompolinsky
Mexican-hat ring coupling matrix:

    W_{ij} = (2 / K) * (J0 + J1 * cos(theta_i - theta_j)),   J0 = -0.5, J1 = 1.6

Because W has a degenerate 2D leading eigenspace (cos theta, sin theta), recurrent
coherent homodyne feedback sustains a localized Gaussian-like activity bump at ANY
continuous heading angle theta in [0, 360 deg). Under hardware perturbations (coarse
SLM bit depth or lateral mask misalignment), the continuous SO(2) symmetry breaks and
the manifold corrugates into discrete pinned attractors (bump drift).

Exports:
  - results/neuro_ring.json
  - results/export/neuro_ring.json
"""
from __future__ import annotations

import math
import time

from common import *  # noqa: F401,F403
import torch
from odnn import (Optics, DiffractiveNet, transfer_matrix, matrix_fidelity,
                  best_scale, fit_operator, wrap_phase)

K = 16
PATCH_SIZE = 5
RING_RADIUS = 21.0
J0 = -0.55
J1 = 1.65


def quantise8(p: torch.Tensor) -> torch.Tensor:
    return torch.round(torch.remainder(p, 2 * math.pi) / (2 * math.pi) * 256) % 256 / 256 * 2 * math.pi


def ring_regions(n: int = 64, k: int = K, radius: float = RING_RADIUS, size: int = PATCH_SIZE):
    """Build K non-overlapping square patches arranged on a circle of radius `radius`."""
    reg = torch.zeros(k, n, n)
    boxes = []
    half = size // 2
    cx0 = (n - 1) / 2.0
    cy0 = (n - 1) / 2.0
    for i in range(k):
        ang = 2 * math.pi * i / k
        cx = int(round(cx0 + radius * math.cos(ang)))
        cy = int(round(cy0 + radius * math.sin(ang)))
        x0 = cx - half
        y0 = cy - half
        reg[i, y0:y0 + size, x0:x0 + size] = 1.0
        boxes.append([x0, y0, size])
    # Sanity check: patches must not overlap
    assert float(reg.sum(dim=0).max()) == 1.0, "Ring patches overlap!"
    return reg, boxes


def ring_matrix(k: int = K, j0: float = J0, j1: float = J1) -> torch.Tensor:
    ang = torch.arange(k, dtype=torch.float32) * (2 * math.pi / k)
    d = ang[:, None] - ang[None, :]
    return (2.0 / k) * (j0 + j1 * torch.cos(d))


def init_bump(angle_deg: float, k: int = K, width_deg: float = 40.0, noise: float = 0.0, seed: int = 0) -> torch.Tensor:
    ang = torch.arange(k, dtype=torch.float32) * (360.0 / k)
    diff = ((ang - angle_deg + 180.0) % 360.0) - 180.0
    r = torch.exp(-0.5 * (diff / width_deg) ** 2)
    if noise > 0:
        g = torch.Generator().manual_seed(seed)
        r = torch.clamp(r + noise * torch.randn(k, generator=g), min=0.0)
    return r / (r.sum() + 1e-12)


def decode_heading_deg(r: torch.Tensor) -> torch.Tensor:
    ang = torch.arange(r.shape[-1], dtype=torch.float32) * (2 * math.pi / r.shape[-1])
    vx = (r * torch.cos(ang)).sum(dim=-1)
    vy = (r * torch.sin(ang)).sum(dim=-1)
    return (torch.atan2(vy, vx) * (180.0 / math.pi)) % 360.0


def angular_diff_deg(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return ((a - b + 180.0) % 360.0) - 180.0


@torch.no_grad()
def eval_drift(net: DiffractiveNet, modes: torch.Tensor, theta: float, scale: float,
               steps: int = 25, alpha: float = 0.45) -> dict:
    """Measure bump drift across 36 initial headings (every 10 deg) over `steps` feedback passes."""
    norm = modes.flatten(1).pow(2).sum(1)
    rot = torch.exp(torch.tensor(-1j * theta, dtype=torch.complex64))
    angles = list(range(0, 360, 10))
    r = torch.stack([init_bump(float(a)) for a in angles], dim=0)
    for _ in range(steps):
        u_in = torch.einsum("bk,kxy->bxy", r, modes).to(torch.complex64)
        u_out = net(u_in)
        proj = torch.einsum("bxy,kxy->bk", u_out, modes.to(torch.complex64)) / norm
        h = (proj * rot).real / scale
        f = torch.clamp(h, min=0.0)
        f = f / (f.sum(dim=-1, keepdim=True) + 1e-12)
        r = (1.0 - alpha) * r + alpha * f
        r = r / (r.sum(dim=-1, keepdim=True) + 1e-12)
    final_deg = decode_heading_deg(r)
    init_t = torch.tensor(angles, dtype=torch.float32)
    drift = angular_diff_deg(final_deg, init_t).abs()
    return {
        "init_deg": angles,
        "final_deg": [round(float(v), 2) for v in final_deg],
        "mean_abs_drift_deg": float(drift.mean()),
        "max_abs_drift_deg": float(drift.max()),
    }


def main(steps: int = 900, seed: int = 0):
    t0 = time.time()
    seed_all(seed)
    o = Optics()
    modes, boxes = ring_regions(o.n, K, RING_RADIUS, PATCH_SIZE)
    w_target = ring_matrix(K, J0, J1)

    print("[neuro_ring] Fitting 3-layer optical Mexican-hat ring attractor (K=16) ...")
    net = DiffractiveNet(o, n_layers=3, init="4f", seed=seed)
    fit_operator(net, modes, modes, w_target, steps=steps, lr=0.05, eff_weight=0.015, log=300)

    with torch.no_grad():
        T = transfer_matrix(net, modes, modes)
        fid = float(matrix_fidelity(T, w_target))
        c = best_scale(T, w_target)
        theta = float(torch.angle(c))
        scale = float(c.abs())

        net8 = DiffractiveNet(o, n_layers=3, init="zeros")
        net8.load_state_dict(net.state_dict())
        net8.phase.data.copy_(quantise8(net.phase.data))
        T8 = transfer_matrix(net8, modes, modes)
        fid8 = float(matrix_fidelity(T8, w_target))
        c8 = best_scale(T8, w_target)
        theta8 = float(torch.angle(c8))
        scale8 = float(c8.abs())

        # Optical efficiency for a single bump
        r0 = init_bump(0.0).unsqueeze(0)
        u_in = torch.einsum("bk,kxy->bxy", r0, modes).to(torch.complex64)
        u_out = net8(u_in)
        eff_plane = float(u_out.abs().pow(2).sum() / u_in.abs().pow(2).sum())
        eff_det = float((u_out.abs().pow(2) * modes.sum(0)).sum() / u_in.abs().pow(2).sum())

        # Check drift under ideal 8-bit vs coarse 2-bit SLM (symmetry breaking!)
        drift_8bit = eval_drift(net8, modes, theta8, scale8, steps=25)
        net2 = DiffractiveNet(o, n_layers=3, init="zeros")
        net2.load_state_dict(net.state_dict())
        net2.phase.data.copy_(torch.round(torch.remainder(net.phase.data, 2 * math.pi) / (2 * math.pi) * 4) % 4 / 4 * 2 * math.pi)
        T2 = transfer_matrix(net2, modes, modes)
        fid2 = float(matrix_fidelity(T2, w_target))
        drift_2bit = eval_drift(net2, modes, theta8, scale8, steps=25)

    print(f"  fidelity={fid:.6f} (8-bit {fid8:.6f}, 2-bit {fid2:.4f})  eff_det={eff_det*100:.1f}%")
    print(f"  25-step mean drift: 8-bit={drift_8bit['mean_abs_drift_deg']:.2f} deg (max {drift_8bit['max_abs_drift_deg']:.2f}), "
          f"2-bit={drift_2bit['mean_abs_drift_deg']:.2f} deg (max {drift_2bit['max_abs_drift_deg']:.2f})")

    metrics = {
        "k": K, "j0": J0, "j1": J1, "radius": RING_RADIUS, "patch_size": PATCH_SIZE,
        "fidelity": fid, "fidelity_8bit": fid8, "fidelity_2bit": fid2,
        "theta_8bit": theta8, "scale_8bit": scale8,
        "eff_det": eff_det, "eff_plane": eff_plane,
        "drift_8bit": {k_: v for k_, v in drift_8bit.items() if "drift" in k_},
        "drift_2bit": {k_: v for k_, v in drift_2bit.items() if "drift" in k_},
        "elapsed_s": round(time.time() - t0, 1),
    }
    save_metrics("neuro_ring", metrics)

    save_export("neuro_ring", {
        "optics": o.to_dict(),
        "k": K, "layers": 3, "j0": J0, "j1": J1,
        "boxes": boxes,
        "phase": arr(wrap_phase(net.phase)),
        "theta": theta8,
        "scale": scale8,
        "fidelity": fid8,
        "eff_det": eff_det,
        "w_target": arr(w_target.numpy(), "f4"),
        "drift_8bit": drift_8bit,
        "drift_2bit": drift_2bit,
    })
    print(f"[neuro_ring] done in {metrics['elapsed_s']}s")


if __name__ == "__main__":
    main()
