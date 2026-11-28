"""Demo 5b - Deepened Optical Neural Operator: Vignetting Fix, Nonlinear PDE & Digital FNO.

Two investigations building directly on `d5_operator.py`:

Part A - Vignetting hypothesis test (linear PDE: u - kappa * lap(u) = f, kappa = 4 px^2)
  At z = 30 mm, pitch = 16 um, lambda = 532 nm, a Nyquist ray from the edge of the 64x64
  input (+/-32 px) diffracts laterally by z*lambda/(2p) ~ 31 px, reaching +/-63 px.
  A 64x64 phase mask therefore vignettes ~26% of broadband energy.
  We embed the exact same 64x64 input in larger phase masks (mask_n = 64, 96, 128) using
  `PhysicsNeMoDiffractiveOperator` and train with broadband GRFs (both supervised MSE and
  label-free Deep-Ritz energy).

Part B - Nonlinear 2D PDE: u - kappa * lap(u) + alpha * u^3 = f  (kappa = 4, alpha = 1.5)
  Inputs have broadband spectra AND variable RMS amplitude A in [0.5, 3.5] so the cubic
  term varies ~340x in strength, exposing the fundamental limit of single-pass linear optics.
  We compare on the exact same test set (plus low- vs high-amplitude stress tests):
    1. Single-pass linear ODNN (3 masks, 4f)
    2. 2-stage all-optical Kerr / saturable-absorber ODNN (3+3 masks, passive optical NL)
    3. 2-stage hybrid optoelectronic ODNN (3+3 masks, homodyne -> tanh/skip -> SLM),
       trained both supervised (`data`) and label-free (`nonlinear Ritz` energy)
    4. Digital 2D Fourier Neural Operator (`FNO2d`) via `odnn/physicsnemo_bridge.py`
"""
from __future__ import annotations

import math
import time

from common import *  # noqa: F401,F403
import torch
import torch.nn as nn
import torch.nn.functional as F

from odnn import Optics, DiffractiveNet, wrap_phase
from odnn.physicsnemo_bridge import (
    PHYSICSNEMO_AVAILABLE, PhysicsNeMoDiffractiveOperator, FNO2d,
)
import d5_operator as d5

N = d5.N
KAPPA = d5.KAPPA
ALPHA = 1.5


# ------------------------------------------------------------------ Nonlinear PDE solver
@torch.no_grad()
def solve_nonlinear(f: torch.Tensor, alpha: float = ALPHA, newton_steps: int = 8,
                    pcg_steps: int = 16) -> torch.Tensor:
    """High-precision Newton-PCG solver for u - kappa * lap_spec(u) + alpha * u^3 = f."""
    f64 = f.double()
    k2 = d5.K2.double()
    ht = (1.0 / (1.0 + KAPPA * k2))
    # Start from linear spectral solution
    u = torch.fft.ifft2(torch.fft.fft2(f64) * ht).real
    for _ in range(newton_steps):
        lu = torch.fft.ifft2(-k2 * torch.fft.fft2(u)).real
        res = u - KAPPA * lu + alpha * u.pow(3) - f64
        if float(res.pow(2).sum((-1, -2)).sqrt().max()) < 1e-10:
            break
        diag = 3.0 * alpha * u.pow(2)

        def Jv(v):
            lv = torch.fft.ifft2(-k2 * torch.fft.fft2(v)).real
            return v - KAPPA * lv + diag * v

        def Minv(r):
            return torch.fft.ifft2(torch.fft.fft2(r) * ht).real

        # Preconditioned CG for J * du = -res
        r = -res
        z = Minv(r)
        p = z.clone()
        rz = (r * z).sum((-1, -2), keepdim=True)
        du = torch.zeros_like(u)
        for _ in range(pcg_steps):
            Jp = Jv(p)
            denom = (p * Jp).sum((-1, -2), keepdim=True) + 1e-30
            a = rz / denom
            du = du + a * p
            r = r - a * Jp
            if float(r.pow(2).sum((-1, -2)).sqrt().max()) < 1e-11:
                break
            z = Minv(r)
            rz_new = (r * z).sum((-1, -2), keepdim=True)
            p = z + (rz_new / (rz + 1e-30)) * p
            rz = rz_new
        u = u + du
    return u.float()


def nonlinear_residual(y: torch.Tensor, f: torch.Tensor, alpha: float = ALPHA) -> torch.Tensor:
    return y - KAPPA * d5.lap_spec(y) + alpha * y.pow(3) - f


def nonlinear_ritz_loss(y: torch.Tensor, f: torch.Tensor, alpha: float = ALPHA) -> torch.Tensor:
    """Strictly convex energy functional whose unique minimiser solves u - kappa lap u + alpha u^3 = f."""
    Ay = y - KAPPA * d5.lap_spec(y)
    energy = 0.5 * y * Ay + 0.25 * alpha * y.pow(4) - f * y
    return energy.sum() / (f.pow(2).sum() + 1e-12)


def grf_nonlinear(m: int, seed: int, lo_kc: float = 0.3, hi_kc: float = 3.0,
                  lo_amp: float = 0.5, hi_amp: float = 3.5) -> torch.Tensor:
    """Broadband GRF with random RMS amplitude in [lo_amp, hi_amp] to span linear -> strong NL."""
    f = d5.grf_broad(m, seed, lo=lo_kc, hi=hi_kc)
    g = torch.Generator().manual_seed(seed + 999)
    amp = lo_amp + (hi_amp - lo_amp) * torch.rand(m, 1, 1, generator=g)
    return f * amp


# ------------------------------------------------------------------ Nonlinear optical models
class KerrOpticalOperator(nn.Module):
    """2-stage all-optical ODNN with passive Kerr + saturable-absorber plane between stages.

    Stage 1 (3 masks, 4f) -> u1 -> passive optical NL: u1 * exp(i*eta*|u1|^2) / (1 + gamma*|u1|^2)
    -> Stage 2 (3 masks, 4f) -> balanced homodyne readout.
    """

    def __init__(self, o: Optics, n_layers: int = 3, seed: int = 0):
        super().__init__()
        self.s1 = DiffractiveNet(o, n_layers, init="4f", seed=seed)
        self.s2 = DiffractiveNet(o, n_layers, init="4f", seed=seed + 100)
        self.log_gamma = nn.Parameter(torch.tensor(-1.5))  # saturable attenuation strength > 0
        self.eta = nn.Parameter(torch.tensor(0.2))         # optical Kerr phase shift
        self.theta = nn.Parameter(torch.zeros(()))
        self.log_gain = nn.Parameter(torch.zeros(()))

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        u1 = self.s1(f.to(torch.complex64))
        I = u1.abs().pow(2)
        gamma = F.softplus(self.log_gamma)
        # Passive saturable attenuation + Kerr nonlinear phase modulation (all-optical)
        u_nl = u1 * torch.exp(1j * self.eta * I) / (1.0 + gamma * I)
        u2 = self.s2(u_nl)
        return (u2 * torch.exp(-1j * self.theta)).real * torch.exp(self.log_gain)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class HybridOptoelectronicOperator(nn.Module):
    """2-stage hybrid optoelectronic ODNN (optical FNO-like block).

    Stage 1 (3 masks, 4f) -> homodyne y1 -> electronic pointwise nonlinearity
    z1 = w_lin * y1 + w_nl * tanh(s * y1) -> re-encoded on SLM -> Stage 2 (3 masks, 4f) ->
    homodyne readout + optional residual optical skip.
    """

    def __init__(self, o: Optics, n_layers: int = 3, seed: int = 0):
        super().__init__()
        self.s1 = DiffractiveNet(o, n_layers, init="4f", seed=seed)
        self.s2 = DiffractiveNet(o, n_layers, init="4f", seed=seed + 100)
        self.theta1 = nn.Parameter(torch.zeros(()))
        self.log_g1 = nn.Parameter(torch.zeros(()))
        self.w_lin = nn.Parameter(torch.tensor(0.5))
        self.w_nl = nn.Parameter(torch.tensor(0.5))
        self.nl_scale = nn.Parameter(torch.tensor(0.8))
        self.theta2 = nn.Parameter(torch.zeros(()))
        self.log_g2 = nn.Parameter(torch.zeros(()))
        self.skip = nn.Parameter(torch.tensor(0.2))

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        u1 = torch.flip(self.s1(f.to(torch.complex64)), (-1, -2))
        y1 = (u1 * torch.exp(-1j * self.theta1)).real * torch.exp(self.log_g1)
        z1 = self.w_lin * y1 + self.w_nl * torch.tanh(self.nl_scale * y1)
        u2 = torch.flip(self.s2(z1.to(torch.complex64)), (-1, -2))
        y2 = (u2 * torch.exp(-1j * self.theta2)).real * torch.exp(self.log_g2)
        return y2 + self.skip * y1

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ------------------------------------------------------------------ Training helpers
def train_linear_operator(model: PhysicsNeMoDiffractiveOperator, mode: str, ftr, utr, fva, uva,
                          steps: int = 500, bs: int = 64, lr: float = 0.05, seed: int = 0):
    opt = torch.optim.Adam([{"params": model.net.parameters(), "lr": lr},
                            {"params": [model.theta, model.log_gain], "lr": 0.05}])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        f0 = ftr[:128]
        z = model.field(f0)
        best0 = None
        for th in torch.linspace(0, 2 * math.pi, 25)[:-1]:
            y0 = (z * torch.exp(-1j * th)).real
            if mode == "ritz":
                den = float((y0 * (y0 - KAPPA * d5.lap_spec(y0))).sum())
                gs = float((f0 * y0).sum()) / (den + 1e-12)
                e = -0.5 * gs * gs * den
            else:
                gs = float((y0 * utr[:128]).sum() / ((y0 * y0).sum() + 1e-12))
                e = float((gs * y0 - utr[:128]).pow(2).sum())
            if best0 is None or e < best0[0]:
                best0 = (e, th, gs)
        _, th, gs = best0
        if gs < 0:
            th, gs = th + math.pi, -gs
        model.theta.fill_(float(th))
        model.log_gain.fill_(math.log(max(gs, 1e-3)))

    best = (float("inf"), None)
    for it in range(steps):
        idx = torch.randint(0, len(ftr), (bs,), generator=g)
        f = ftr[idx]
        y = model(f)
        loss = d5.loss_fn(mode, y, f, utr[idx] if mode == "data" else None)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if it % 50 == 0 or it == steps - 1:
            with torch.no_grad():
                yv = model(fva)
                crit = float(d5.loss_fn(mode, yv, fva, uva if mode == "data" else None))
            if crit < best[0]:
                best = (crit, {k: v.detach().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[1])


def train_nonlinear_model(model: nn.Module, mode: str, ftr, utr, fva, uva,
                          steps: int = 550, bs: int = 64, lr: float = 0.04, seed: int = 0):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(seed)
    best = (float("inf"), None)
    for it in range(steps):
        idx = torch.randint(0, len(ftr), (bs,), generator=g)
        f = ftr[idx]
        y = model(f)
        if mode == "data":
            loss = (y - utr[idx]).pow(2).sum() / (utr[idx].pow(2).sum() + 1e-12)
        elif mode == "ritz":
            loss = nonlinear_ritz_loss(y, f)
        else:
            raise ValueError(mode)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); sch.step()
        if it % 50 == 0 or it == steps - 1:
            with torch.no_grad():
                yv = model(fva)
                if mode == "data":
                    crit = float((yv - uva).pow(2).sum() / (uva.pow(2).sum() + 1e-12))
                else:
                    crit = float(nonlinear_ritz_loss(yv, fva))
            if crit < best[0]:
                best = (crit, {k: v.detach().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[1])


def quantise8_phases(model: nn.Module):
    """Clone model state, quantise every `phase` parameter to 8 bits, return restore callback."""
    saved = {}
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "phase" in name:
                saved[name] = p.data.clone()
                q = torch.remainder(p.data, 2 * math.pi)
                p.data.copy_(torch.round(q / (2 * math.pi) * 256) % 256 / 256 * 2 * math.pi)
    def restore():
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in saved:
                    p.data.copy_(saved[name])
    return restore


def main(seed: int = 0):
    t_start = time.time()
    seed_all(seed)
    print(f"[d5b] PhysicsNeMo installed: {PHYSICSNEMO_AVAILABLE}")

    # =========================================================================
    # PART A: Oversized-mask vignetting test on Linear PDE (same splits as d5)
    # =========================================================================
    print("\n[d5b] === Part A: Oversized-mask vignetting fix (linear PDE, broadband training) ===")
    fbt = d5.grf_broad(4000, 11); ubt = d5.solve(fbt)
    fbv = d5.grf_broad(256, 13); ubv = d5.solve(fbv)
    fbr = d5.grf_broad(512, 12); ubr = d5.solve(fbr)
    fte = d5.grf(512, d5.KC_TRAIN, 2); ute = d5.solve(fte)
    f_pt = d5.point_source(); u_pt = d5.solve(f_pt)
    f_sgn = d5.sign_input(); u_sgn = d5.solve(f_sgn)
    f_wht = d5.grf(128, 6.0, 44); u_wht = d5.solve(f_wht)

    vignetting = {}
    vig_models = {}
    for mask_n, pad, steps in [(64, 32, 500), (96, 32, 500), (128, 64, 500)]:
        for mode in ("data", "ritz"):
            key = f"mask{mask_n}_{mode}"
            ts = time.time()
            torch.manual_seed(seed)
            m = PhysicsNeMoDiffractiveOperator(field_n=64, mask_n=mask_n, pad=pad, n_layers=3, init="4f", seed=seed)
            train_linear_operator(m, mode, fbt, ubt, fbv, ubv, steps=steps, bs=64, lr=0.05, seed=seed)
            with torch.no_grad():
                # Test channel-first PhysicsNeMo API as well
                y_4d = m(fbr[:4, None])
                assert y_4d.shape == (4, 1, 64, 64)
                ybr = m(fbr)
                yte = m(fte)
                ypt = m(f_pt)
                ysgn = m(f_sgn)
                ywht = m(f_wht)
                eff_br = float(m.efficiency(fbr).mean())
                eff_pt = float(m.efficiency(f_pt)[0])
                restore = quantise8_phases(m)
                br_8b = float(d5.rel(m(fbr), ubr).mean())
                restore()
                rec = {
                    "mask_n": mask_n, "pad": pad, "mode": mode, "neurons": m.net.n_neurons(),
                    "broad_rel_l2": float(d5.rel(ybr, ubr).mean()),
                    "broad_rel_l2_center32": float(d5.rel(ybr, ubr, d5.CENTER).mean()),
                    "broad_rel_l2_8bit": br_8b,
                    "smooth_rel_l2": float(d5.rel(yte, ute).mean()),
                    "point_source_rel_l2": float(d5.rel(ypt, u_pt).mean()),
                    "near_white_rel_l2": float(d5.rel(ywht, u_wht).mean()),
                    "traffic_sign_rel_l2": float(d5.rel(ysgn, u_sgn).mean()),
                    "broad_optical_efficiency": eff_br,
                    "point_source_efficiency": eff_pt,
                    "train_seconds": round(time.time() - ts, 1),
                }
            vignetting[key] = rec
            vig_models[key] = m
            print(f"  {key:14s}  broad={rec['broad_rel_l2']*100:5.1f}% (c32 {rec['broad_rel_l2_center32']*100:4.1f}%)  "
                  f"pt={rec['point_source_rel_l2']*100:5.1f}%  white={rec['near_white_rel_l2']*100:5.1f}%  "
                  f"smooth={rec['smooth_rel_l2']*100:4.1f}%  eff={eff_br*100:5.1f}%  ({rec['train_seconds']}s)", flush=True)

    # =========================================================================
    # PART B: Nonlinear 2D PDE  u - kappa * lap(u) + alpha * u^3 = f
    # =========================================================================
    print("\n[d5b] === Part B: Nonlinear PDE (u - kappa*lap(u) + alpha*u^3 = f) vs Digital FNO ===")
    t_sol = time.time()
    fn_tr = grf_nonlinear(2400, 101); un_tr = solve_nonlinear(fn_tr)
    fn_va = grf_nonlinear(256, 102);  un_va = solve_nonlinear(fn_va)
    fn_te = grf_nonlinear(384, 103);  un_te = solve_nonlinear(fn_te)
    # Low- vs high-amplitude stress test (same shape, different amplitude -> tests true nonlinearity)
    fn_base = d5.grf_broad(128, 104, lo=0.3, hi=3.0)
    fn_lo = fn_base * 0.5; un_lo = solve_nonlinear(fn_lo)
    fn_hi = fn_base * 4.0; un_hi = solve_nonlinear(fn_hi)

    # Verify reference nonlinear solver residual & measure nonlinearity strength
    nl_ref_res = float(d5.nrel(nonlinear_residual(un_te, fn_te), fn_te).mean())
    u_lin_te = d5.solve(fn_te)
    linear_approx_err = float(d5.rel(u_lin_te, un_te).mean())
    linear_approx_hi = float(d5.rel(d5.solve(fn_hi), un_hi).mean())
    print(f"  solver residual={nl_ref_res:.2e} ({time.time()-t_sol:.1f}s) | "
          f"exact linear PDE err vs NL={linear_approx_err*100:.1f}% (hi-amp {linear_approx_hi*100:.1f}%)")

    o64 = Optics()
    nl_runs = {}
    nl_models = {}

    # 1. Single-pass linear ODNN (3 masks)
    # 2. 2-stage all-optical Kerr/saturable ODNN (3+3 masks)
    # 3. 2-stage hybrid optoelectronic ODNN (3+3 masks, data & label-free nonlinear Ritz)
    # 4. Digital FNO2d baseline (modes=16, width=16, 2 layers)
    nl_specs = [
        ("linear_odnn",         lambda: PhysicsNeMoDiffractiveOperator(64, 64, 32, 3, "4f", seed=seed), "data", 550, 0.05),
        ("kerr_optical_odnn",   lambda: KerrOpticalOperator(o64, 3, seed=seed),                         "data", 550, 0.04),
        ("hybrid_oe_odnn_data", lambda: HybridOptoelectronicOperator(o64, 3, seed=seed),                "data", 550, 0.04),
        ("hybrid_oe_odnn_ritz", lambda: HybridOptoelectronicOperator(o64, 3, seed=seed),                "ritz", 550, 0.04),
        ("digital_fno2d",       lambda: FNO2d(modes=16, width=16, n_layers=2),                          "data", 550, 0.008),
    ]
    for name, ctor, mode, steps, lr in nl_specs:
        ts = time.time()
        torch.manual_seed(seed)
        m = ctor()
        train_nonlinear_model(m, mode, fn_tr, un_tr, fn_va, un_va, steps=steps, bs=64, lr=lr, seed=seed)
        with torch.no_grad():
            yte = m(fn_te)
            ylo = m(fn_lo)
            yhi = m(fn_hi)
            res_rel = float(d5.nrel(nonlinear_residual(yte, fn_te), fn_te).mean())
            rec = {
                "mode": mode,
                "n_params": sum(p.numel() for p in m.parameters()),
                "test_rel_l2": float(d5.rel(yte, un_te).mean()),
                "test_rel_l2_center32": float(d5.rel(yte, un_te, d5.CENTER).mean()),
                "low_amp_0.5_rel_l2": float(d5.rel(ylo, un_lo).mean()),
                "high_amp_4.0_rel_l2": float(d5.rel(yhi, un_hi).mean()),
                "test_pde_residual_rel": res_rel,
                "train_seconds": round(time.time() - ts, 1),
            }
            if name != "digital_fno2d":
                restore = quantise8_phases(m)
                rec["test_rel_l2_8bit"] = float(d5.rel(m(fn_te), un_te).mean())
                restore()
        nl_runs[name] = rec
        nl_models[name] = m
        print(f"  {name:20s}  test={rec['test_rel_l2']*100:5.1f}% (c32 {rec['test_rel_l2_center32']*100:4.1f}%)  "
              f"A=0.5:{rec['low_amp_0.5_rel_l2']*100:5.1f}%  A=4.0:{rec['high_amp_4.0_rel_l2']*100:5.1f}%  "
              f"params={rec['n_params']}  ({rec['train_seconds']}s)", flush=True)

    # =========================================================================
    # Figures
    # =========================================================================
    # Figure 1: Vignetting fix (64 vs 96 vs 128 masks)
    fig, ax = plt.subplots(1, 3, figsize=(12.2, 3.8))
    masks = [64, 96, 128]
    x = np.arange(len(masks))
    w = 0.25
    for idx_m, (metric, lab, col) in enumerate([
        ("broad_rel_l2", "broadband full 64²", "#2f63c9"),
        ("broad_rel_l2_center32", "broadband centre 32²", "#1f8f5c"),
        ("point_source_rel_l2", "point source", "#c9602f"),
    ]):
        ax[0].bar(x + (idx_m - 1) * w, [vignetting[f"mask{mn}_data"][metric] * 100 for mn in masks], w, color=col, label=lab)
    ax[0].axhline(1.8, color="gray", ls="--", lw=0.9, label="FD vs spectral floor (1.8%)")
    ax[0].set_xticks(x); ax[0].set_xticklabels([f"{m}×{m}" for m in masks])
    ax[0].set_xlabel("phase-mask aperture size (input fixed at 64×64)")
    ax[0].set_ylabel("rel. L2 error [%]"); ax[0].set_title("Supervised (broadband data)")
    ax[0].legend(fontsize=6.8)

    for idx_m, (metric, lab, col) in enumerate([
        ("broad_rel_l2", "broadband full 64²", "#2f63c9"),
        ("broad_rel_l2_center32", "broadband centre 32²", "#1f8f5c"),
        ("point_source_rel_l2", "point source", "#c9602f"),
    ]):
        ax[1].bar(x + (idx_m - 1) * w, [vignetting[f"mask{mn}_ritz"][metric] * 100 for mn in masks], w, color=col, label=lab)
    ax[1].axhline(1.8, color="gray", ls="--", lw=0.9)
    ax[1].set_xticks(x); ax[1].set_xticklabels([f"{m}×{m}" for m in masks])
    ax[1].set_xlabel("phase-mask aperture size")
    ax[1].set_ylabel("rel. L2 error [%]"); ax[1].set_title("Label-free Deep-Ritz energy")

    ax[2].plot(masks, [vignetting[f"mask{mn}_data"]["broad_optical_efficiency"] * 100 for mn in masks], "o-", color="#2f63c9", lw=1.8, label="broadband eff. (data)")
    ax[2].plot(masks, [vignetting[f"mask{mn}_ritz"]["broad_optical_efficiency"] * 100 for mn in masks], "s--", color="#1f8f5c", lw=1.6, label="broadband eff. (Ritz)")
    ax[2].plot(masks, [vignetting[f"mask{mn}_data"]["point_source_efficiency"] * 100 for mn in masks], "^:", color="#c9602f", lw=1.5, label="point source eff.")
    ax[2].set_xticks(masks); ax[2].set_xlabel("phase-mask aperture size [px]")
    ax[2].set_ylabel("optical power reaching 64² output [%]"); ax[2].set_ylim(50, 102)
    ax[2].set_title("Aperture vignetting recovery"); ax[2].legend(fontsize=7)
    fig.suptitle(f"Vignetting Fix: Oversized Masks for 64×64 Input (Linear PDE) — "
                 f"broadband err {vignetting['mask64_data']['broad_rel_l2']*100:.1f}% (64²) → "
                 f"{vignetting['mask128_data']['broad_rel_l2']*100:.1f}% (128²), "
                 f"Ritz {vignetting['mask64_ritz']['broad_rel_l2']*100:.1f}% → {vignetting['mask128_ritz']['broad_rel_l2']*100:.1f}%", fontsize=9)
    fig.tight_layout()
    savefig(fig, "d5b_vignetting")

    # Figure 2: Nonlinear PDE comparison
    fig = plt.figure(figsize=(12.5, 6.8))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.05, 1.15], hspace=0.40, wspace=0.32)
    # Row 0: visual sample on a high-amplitude nonlinear field (A=4.0)
    f0, u0 = fn_hi[0:1], un_hi[0]
    with torch.no_grad():
        p_lin = nl_models["linear_odnn"](f0)[0]
        p_kerr = nl_models["kerr_optical_odnn"](f0)[0]
        p_hyb = nl_models["hybrid_oe_odnn_data"](f0)[0]
        p_fno = nl_models["digital_fno2d"](f0)[0]
    vm = float(u0.abs().max())
    vis = [
        (u0, "Exact NL solution\n(A=4.0)"),
        (p_lin, f"Linear ODNN\n({float(d5.rel(p_lin, u0))*100:.1f}%)"),
        (p_kerr, f"All-optical Kerr\n({float(d5.rel(p_kerr, u0))*100:.1f}%)"),
        (p_hyb, f"Hybrid OE ODNN\n({float(d5.rel(p_hyb, u0))*100:.1f}%)"),
        (p_fno, f"Digital FNO-2D\n({float(d5.rel(p_fno, u0))*100:.1f}%)"),
    ]
    for i, (im, tit) in enumerate(vis):
        a = fig.add_subplot(gs[0, i])
        a.imshow(im, cmap="RdBu_r", vmin=-vm, vmax=vm)
        a.set_xticks([]); a.set_yticks([]); a.set_title(tit, fontsize=8.5)

    # Row 1: bar chart of test / low-amp / high-amp error
    a_bar = fig.add_subplot(gs[1, 0:3])
    mkeys = ["linear_odnn", "kerr_optical_odnn", "hybrid_oe_odnn_data", "hybrid_oe_odnn_ritz", "digital_fno2d"]
    mlabs = ["Linear\nODNN", "All-opt\nKerr ODNN", "Hybrid OE\n(data)", "Hybrid OE\n(Ritz)", "Digital\nFNO-2D"]
    xm = np.arange(len(mkeys)); wb = 0.25
    a_bar.bar(xm - wb, [nl_runs[k]["test_rel_l2"] * 100 for k in mkeys], wb, color="#2f63c9", label="mixed test (A∈[0.5,3.5])")
    a_bar.bar(xm,      [nl_runs[k]["low_amp_0.5_rel_l2"] * 100 for k in mkeys], wb, color="#1f8f5c", label="low amp (A=0.5, near-linear)")
    a_bar.bar(xm + wb, [nl_runs[k]["high_amp_4.0_rel_l2"] * 100 for k in mkeys], wb, color="#c9602f", label="high amp (A=4.0, strong NL)")
    a_bar.set_xticks(xm); a_bar.set_xticklabels(mlabs, fontsize=8)
    a_bar.set_ylabel("rel. L2 error [%]"); a_bar.set_title("Nonlinear PDE accuracy across amplitude regimes", fontsize=9)
    a_bar.legend(fontsize=7)

    # Row 1 right: Amplitude response curve (slice mean |u| vs A)
    a_amp = fig.add_subplot(gs[1, 3:5])
    amps = [0.25, 0.5, 1.0, 2.0, 3.0, 4.0]
    f_ref = fn_base[:32]
    with torch.no_grad():
        ex_rms = [float(solve_nonlinear(f_ref * A).pow(2).mean().sqrt()) for A in amps]
        lin_rms = [float(nl_models["linear_odnn"](f_ref * A).pow(2).mean().sqrt()) for A in amps]
        kerr_rms = [float(nl_models["kerr_optical_odnn"](f_ref * A).pow(2).mean().sqrt()) for A in amps]
        hyb_rms = [float(nl_models["hybrid_oe_odnn_data"](f_ref * A).pow(2).mean().sqrt()) for A in amps]
        fno_rms = [float(nl_models["digital_fno2d"](f_ref * A).pow(2).mean().sqrt()) for A in amps]
    a_amp.plot(amps, ex_rms, "k-", lw=2.0, label="Exact NL PDE")
    a_amp.plot(amps, lin_rms, "--", color="#8a8f98", lw=1.4, label="Linear ODNN")
    a_amp.plot(amps, kerr_rms, "^-", color="#d4793b", lw=1.4, ms=4, label="All-opt Kerr ODNN")
    a_amp.plot(amps, hyb_rms, "o-", color="#2f63c9", lw=1.6, ms=4, label="Hybrid OE ODNN")
    a_amp.plot(amps, fno_rms, "s:", color="#1f8f5c", lw=1.5, ms=4, label="Digital FNO-2D")
    a_amp.set_xlabel("input source RMS amplitude A"); a_amp.set_ylabel("output field RMS ||u||")
    a_amp.set_title("Nonlinear saturation curve", fontsize=9); a_amp.legend(fontsize=7)

    fig.suptitle(f"Nonlinear PDE (u - κΔu + αu³ = f, κ={KAPPA:g}, α={ALPHA:g}): "
                 f"Linear ODNN {nl_runs['linear_odnn']['test_rel_l2']*100:.1f}% → "
                 f"Kerr {nl_runs['kerr_optical_odnn']['test_rel_l2']*100:.1f}% → "
                 f"Hybrid OE {nl_runs['hybrid_oe_odnn_data']['test_rel_l2']*100:.1f}% "
                 f"(Ritz {nl_runs['hybrid_oe_odnn_ritz']['test_rel_l2']*100:.1f}%) vs "
                 f"Digital FNO {nl_runs['digital_fno2d']['test_rel_l2']*100:.1f}%", fontsize=9)
    savefig(fig, "d5b_nonlinear")

    metrics = {
        "physicsnemo_installed": PHYSICSNEMO_AVAILABLE,
        "part_a_vignetting": vignetting,
        "part_b_nonlinear_pde": {
            "pde": f"u - {KAPPA}*lap(u) + {ALPHA}*u^3 = f on 64x64",
            "reference_solver_residual_rel": nl_ref_res,
            "exact_linear_pde_err_vs_nonlinear": linear_approx_err,
            "exact_linear_pde_err_high_amp": linear_approx_hi,
            "runs": nl_runs,
        },
        "total_seconds": round(time.time() - t_start, 1),
    }
    save_metrics("d5b_operator_deep", metrics)
    print(f"[d5b] done in {time.time() - t_start:.1f} s")


if __name__ == "__main__":
    main()
