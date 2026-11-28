"""Neurophysics Demo: Optical Hopfield Associative Memory on Canonical Bipolar Attractors.

Replaces correlated traffic signs with 6 low-correlation 8x8 canonical bipolar patterns
(Ring, Plus, Cross, Quadrants, Stripes, H) so both the spin-glass attractor dynamics and
optical depth-vs-fidelity physics are clean and interpretable.

Exports:
  - results/neuro_hopfield.json         (measured metrics)
  - results/export/neuro_hopfield.json  (3-layer & 1-layer 8-bit-ready masks, patterns, W_pinv, W_hebb)
"""
from __future__ import annotations

import math
import time

from common import *  # noqa: F401,F403
import torch
from odnn import (Optics, DiffractiveNet, block_modes, transfer_matrix, matrix_fidelity,
                  best_scale, fit_operator, wrap_phase)

M = 8
N = M * M

PATTERN_STRINGS = [
    ("ring", "Ring", "環形", [
        ".######.",
        "##....##",
        "##....##",
        "##....##",
        "##....##",
        "##....##",
        "##....##",
        ".######.",
    ]),
    ("plus", "Plus", "十字", [
        "...##...",
        "...##...",
        "...##...",
        "########",
        "########",
        "...##...",
        "...##...",
        "...##...",
    ]),
    ("cross", "Cross", "斜叉", [
        "##....##",
        ".##..##.",
        "..####..",
        "...##...",
        "...##...",
        "..####..",
        ".##..##.",
        "##....##",
    ]),
    ("quads", "Domains", "象限", [
        "####....",
        "####....",
        "####....",
        "####....",
        "....####",
        "....####",
        "....####",
        "....####",
    ]),
    ("stripes", "Stripes", "條紋", [
        "########",
        "########",
        "........",
        "........",
        "########",
        "########",
        "........",
        "........",
    ]),
    ("letter_h", "H-Bar", "H 形", [
        "##....##",
        "##....##",
        "##....##",
        "########",
        "########",
        "##....##",
        "##....##",
        "##....##",
    ]),
]


def quantise8(p: torch.Tensor) -> torch.Tensor:
    return torch.round(torch.remainder(p, 2 * math.pi) / (2 * math.pi) * 256) % 256 / 256 * 2 * math.pi


def canonical_patterns() -> tuple[torch.Tensor, list[str], list[str], list[str]]:
    keys, en, zh, mats = [], [], [], []
    for k, name_en, name_zh, rows in PATTERN_STRINGS:
        keys.append(k)
        en.append(name_en)
        zh.append(name_zh)
        grid = [[1.0 if ch == "#" else -1.0 for ch in row] for row in rows]
        mats.append(grid)
    t = torch.tensor(mats, dtype=torch.float32).reshape(len(mats), N)
    return t, keys, en, zh


def hebbian_weights(pat: torch.Tensor) -> torch.Tensor:
    w = (pat.T @ pat) / pat.shape[1]
    w.fill_diagonal_(0.0)
    return w


def pinv_weights(pat: torch.Tensor) -> torch.Tensor:
    g = pat @ pat.T
    w = pat.T @ torch.linalg.pinv(g) @ pat
    w.fill_diagonal_(0.0)
    return w


def corrupt_flips(pat: torch.Tensor, flip_rate: float, n_trials: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    p, n = pat.shape
    xs, ys = [], []
    k_flip = int(round(flip_rate * n))
    for mu in range(p):
        for _ in range(n_trials):
            s = pat[mu].clone()
            if k_flip > 0:
                idx = torch.randperm(n, generator=g)[:k_flip]
                s[idx] *= -1.0
            xs.append(s)
            ys.append(mu)
    return torch.stack(xs), torch.tensor(ys)


@torch.no_grad()
def recall_digital(w: torch.Tensor, s0: torch.Tensor, max_steps: int = 8):
    s = s0.clone()
    traj = [s.clone()]
    for _ in range(max_steps):
        h = s @ w.T
        s = torch.where(h >= 0, torch.ones_like(h), -torch.ones_like(h))
        traj.append(s.clone())
    return torch.stack(traj, dim=1)


@torch.no_grad()
def recall_optical(net: DiffractiveNet, modes: torch.Tensor, theta: float, s0: torch.Tensor, max_steps: int = 8):
    norm = modes.flatten(1).pow(2).sum(1)
    rot = torch.exp(torch.tensor(-1j * theta, dtype=torch.complex64))
    s = s0.clone()
    traj = [s.clone()]
    for _ in range(max_steps):
        u_in = torch.einsum("bn,nxy->bxy", s, modes).to(torch.complex64)
        u_out = net(u_in)
        proj = torch.einsum("bxy,nxy->bn", u_out, modes.to(torch.complex64)) / norm
        h = (proj * rot).real
        s = torch.where(h >= 0, torch.ones_like(h), -torch.ones_like(h))
        traj.append(s.clone())
    return torch.stack(traj, dim=1)


def exact_recall_rate(traj: torch.Tensor, pat: torch.Tensor, labels: torch.Tensor) -> float:
    final = traj[:, -1]
    overlap = (final * pat[labels]).mean(dim=-1)
    return float((overlap > 0.9999).float().mean())


def fit_hopfield(o: Optics, w: torch.Tensor, layers: int, steps: int = 500, eff_weight: float = 0.005, seed: int = 0):
    modes = block_modes(o.n, M)
    net = DiffractiveNet(o, n_layers=layers, init="4f" if layers >= 3 else "random", seed=seed)
    fit_operator(net, modes, modes, w, steps=steps, lr=0.05, eff_weight=eff_weight, log=None)
    with torch.no_grad():
        T = transfer_matrix(net, modes, modes)
        fid = float(matrix_fidelity(T, w))
        c = best_scale(T, w)
        theta = float(torch.angle(c))
        rel_err = float((T - c * w).abs().pow(2).sum().sqrt() / (c * w).abs().pow(2).sum().sqrt())
        g = torch.Generator().manual_seed(9)
        s_probe = torch.where(torch.rand(16, N, generator=g) > 0.5, 1.0, -1.0)
        u_in = torch.einsum("bn,nxy->bxy", s_probe, modes).to(torch.complex64)
        u_out = net(u_in)
        eff = float((u_out.abs().pow(2).sum((-1, -2)) / u_in.abs().pow(2).sum((-1, -2))).mean())

        net8 = DiffractiveNet(o, n_layers=layers, init="zeros")
        net8.load_state_dict(net.state_dict())
        net8.phase.data.copy_(quantise8(net.phase.data))
        T8 = transfer_matrix(net8, modes, modes)
        fid8 = float(matrix_fidelity(T8, w))
        c8 = best_scale(T8, w)
        theta8 = float(torch.angle(c8))
        # Homodyne-projected optical transfer matrix scaled to match W_pinv
        t_eff8 = ((T8 * torch.exp(torch.tensor(-1j * theta8, dtype=torch.complex64))).real / (c8.abs() + 1e-12)).numpy()
    return net, net8, modes, t_eff8, {
        "layers": layers,
        "neurons": net.n_neurons(),
        "fidelity": fid,
        "fidelity_8bit": fid8,
        "rel_frob_err": rel_err,
        "theta": theta,
        "theta_8bit": theta8,
        "optical_efficiency": eff,
    }


def main(seed: int = 0):
    t0 = time.time()
    seed_all(seed)
    o = Optics()
    pat, keys, names_en, names_zh = canonical_patterns()
    P = len(pat)
    gram = (pat @ pat.T) / N
    off = gram[~torch.eye(P, dtype=torch.bool)]
    print(f"[neuro_hopfield] P={P}, N={N}, mean |corr|={float(off.abs().mean()):.3f}, max |corr|={float(off.abs().max()):.3f}")

    w_pinv = pinv_weights(pat)
    w_hebb = hebbian_weights(pat)

    # Fit 3-layer (high fidelity) and 1-layer (under-parameterized comparison)
    net3, net3_8, modes, t_eff3, info3 = fit_hopfield(o, w_pinv, layers=3, steps=550, seed=seed)
    net1, net1_8, _, t_eff1, info1 = fit_hopfield(o, w_pinv, layers=1, steps=450, seed=seed)

    # Evaluate recall vs flip rate
    flip_rates = [0.0, 0.1, 0.2, 0.3, 0.4]
    recall_curve = {}
    for fr in flip_rates:
        s_q, y_q = corrupt_flips(pat, fr, n_trials=40, seed=100 + int(fr * 100))
        recall_curve[f"{int(fr*100)}"] = {
            "digital_pinv": exact_recall_rate(recall_digital(w_pinv, s_q), pat, y_q),
            "digital_hebb": exact_recall_rate(recall_digital(w_hebb, s_q), pat, y_q),
            "optical_L3_8bit": exact_recall_rate(recall_optical(net3_8, modes, info3["theta_8bit"], s_q), pat, y_q),
            "optical_L1_8bit": exact_recall_rate(recall_optical(net1_8, modes, info1["theta_8bit"], s_q), pat, y_q),
        }

    metrics = {
        "m": M, "N": N, "P": P,
        "pattern_keys": keys,
        "mean_abs_corr": float(off.abs().mean()),
        "max_abs_corr": float(off.abs().max()),
        "L3": info3,
        "L1": info1,
        "recall_vs_flips": recall_curve,
        "elapsed_s": round(time.time() - t0, 1),
    }
    save_metrics("neuro_hopfield", metrics)

    save_export("neuro_hopfield", {
        "optics": o.to_dict(),
        "m": M,
        "p": P,
        "keys": keys,
        "names_en": names_en,
        "names_zh": names_zh,
        "patterns": arr(pat.reshape(P, M, M).numpy().astype(np.int8), "i1"),
        "w_pinv": arr(w_pinv.numpy(), "f4"),
        "w_hebb": arr(w_hebb.numpy(), "f4"),
        "models": {
            "L3": {
                "layers": 3,
                "phase": arr(wrap_phase(net3.phase)),
                "t_eff": arr(t_eff3, "f4"),
                "theta": info3["theta_8bit"],
                "fidelity": info3["fidelity_8bit"],
                "optical_efficiency": info3["optical_efficiency"],
            },
            "L1": {
                "layers": 1,
                "phase": arr(wrap_phase(net1.phase)),
                "t_eff": arr(t_eff1, "f4"),
                "theta": info1["theta_8bit"],
                "fidelity": info1["fidelity_8bit"],
                "optical_efficiency": info1["optical_efficiency"],
            },
        },
        "recall_vs_flips": recall_curve,
        "mean_abs_corr": float(off.abs().mean()),
    })
    print(f"[neuro_hopfield] done in {metrics['elapsed_s']}s")


if __name__ == "__main__":
    main()
