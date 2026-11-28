"""Demo 4 - Optical Winner-Takes-All (WTA) via lateral inhibition + optoelectronic feedback.

    channel vector x (K=10) -> input plane (10 square patches) -> 3 phase masks ->
    homodyne readout on 10 detector regions -> rectify + square-law + normalise -> feed back.

The diffractive stack optically synthesises the lateral-inhibition matrix
    W = I - (beta / K) * 1 1^T
using `fit_operator` (transfer-matrix fitting). Subtracting a fraction of the mean across
channels stretches narrow margins between the top two competitors before the square-law
detector amplifies the winner.

We compare:
  1. Pure square-law feedback (no lateral inhibition, W = I): x <- x^2 / sum(x^2)
  2. Digital WTA with exact W = I - (beta/K) 1 1^T
  3. Optical WTA (3-layer ODNN synthesising W, homodyne readout, float and 8-bit phase)
  4. Optical WTA with intensity-only readout (no reference beam) — exposes sign-folding failure
  5. End-to-end cascade: noisy traffic-sign classifier (results/classify.pt) -> Optical WTA
"""
from __future__ import annotations

import math
import time

from common import *  # noqa: F401,F403
import torch
from odnn import (Optics, DiffractiveNet, detector_regions, transfer_matrix, matrix_fidelity,
                  best_scale, fit_operator, upsample, region_energy, wrap_phase, signs)

K = 10
BETA = 0.85
DET_SIZE = 6


def quantise8(p: torch.Tensor) -> torch.Tensor:
    return torch.round(torch.remainder(p, 2 * math.pi) / (2 * math.pi) * 256) % 256 / 256 * 2 * math.pi


def wta_matrix(k: int = K, beta: float = BETA) -> torch.Tensor:
    return torch.eye(k) - (beta / k) * torch.ones(k, k)


def make_margin_inputs(n_trials: int, margin: float, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate K-channel nonnegative inputs where top-1 exceeds top-2 by relative `margin`.

    Background channels are drawn in [0.5, 1.0 - margin] so the competition is genuinely tight
    (every channel carries substantial activity, where lateral inhibition matters most).
    """
    g = torch.Generator().manual_seed(seed)
    winners = torch.randint(0, K, (n_trials,), generator=g)
    x = torch.empty(n_trials, K)
    for i in range(n_trials):
        w = int(winners[i])
        runner = (w + int(torch.randint(1, K, (1,), generator=g))) % K
        vals = 0.65 + 0.30 * torch.rand(K, generator=g)
        vals = torch.clamp(vals, max=1.0 - margin * 1.15)
        vals[w] = 1.0
        vals[runner] = 1.0 - margin
        x[i] = vals / vals.sum()
    return x, winners


@torch.no_grad()
def run_wta_loop(x0: torch.Tensor, step_fn, max_steps: int = 12, dom_thresh: float = 0.90):
    """Iterate an optoelectronic feedback step; track trajectories, accuracy, and steps to dominance."""
    x = x0.clone()
    traj = [x.clone()]
    conv_step = torch.full((len(x0),), max_steps, dtype=torch.long)
    for t in range(1, max_steps + 1):
        x = step_fn(x)
        traj.append(x.clone())
        dom = x.max(dim=-1).values
        newly = (dom >= dom_thresh) & (conv_step == max_steps)
        conv_step[newly] = t
    return torch.stack(traj, dim=1), conv_step  # (B, T+1, K), (B,)


def make_optical_step(net: DiffractiveNet, modes: torch.Tensor, theta: float, readout: str = "homodyne",
                      gain_sign: float = 1.0):
    """Build one physical optical pass + optoelectronic square-law normalisation."""
    norm = modes.flatten(1).pow(2).sum(1)  # (K,)

    def step(x: torch.Tensor) -> torch.Tensor:
        # Encode channel amplitudes onto the K spatial patches on the input plane
        u_in = torch.einsum("bk,kxy->bxy", x, modes).to(torch.complex64)
        u_out = net(u_in)
        if readout == "homodyne":
            # Balanced homodyne field projection onto each detector patch
            proj = torch.einsum("bxy,kxy->bk", u_out, modes.to(torch.complex64)) / norm
            z = gain_sign * (proj * torch.exp(torch.tensor(-1j * theta))).real
            z = torch.clamp(z, min=0.0)
            y = z.pow(2)
        else:
            # Intensity-only detector (no reference beam): |u|^2 integrated per region
            y = region_energy(u_out, modes)
        return y / (y.sum(dim=-1, keepdim=True) + 1e-12)

    return step


def make_digital_step(w: torch.Tensor, square: bool = True):
    def step(x: torch.Tensor) -> torch.Tensor:
        z = torch.clamp(x @ w.T, min=0.0)
        y = z.pow(2) if square else z
        return y / (y.sum(dim=-1, keepdim=True) + 1e-12)
    return step


def main(steps: int = 800, seed: int = 0):
    t0 = time.time()
    seed_all(seed)
    o = Optics()
    modes = detector_regions(o.n, K, size=DET_SIZE)
    w_target = wta_matrix(K, BETA)

    # Train 3-layer optical lateral-inhibition operator with efficiency regularisation
    print("[d4_wta] Fitting 3-layer optical lateral-inhibition matrix W = I - (beta/K) 11^T ...")
    net = DiffractiveNet(o, n_layers=3, init="4f", seed=seed)
    hist = fit_operator(net, modes, modes, w_target, steps=steps, lr=0.05, eff_weight=0.015, log=200)

    with torch.no_grad():
        T = transfer_matrix(net, modes, modes)
        fid = float(matrix_fidelity(T, w_target))
        c = best_scale(T, w_target)
        theta = float(torch.angle(c))
        scale = float(c.abs())
        # Relative matrix Frobenius error after global complex scale c
        rel_mat_err = float((T - c * w_target).abs().pow(2).sum().sqrt() / (c * w_target).abs().pow(2).sum().sqrt())
        # Optical efficiency on a uniform input vector across the K modes
        u_test = torch.einsum("k,kxy->xy", torch.ones(K) / math.sqrt(K), modes).unsqueeze(0)
        u_out = net(u_test)
        opt_eff_plane = float(u_out.abs().pow(2).sum() / u_test.pow(2).sum())
        opt_eff_det = float(region_energy(u_out, modes).sum() / u_test.pow(2).sum())

        # 8-bit phase quantisation
        net8 = DiffractiveNet(o, n_layers=3, init="zeros")
        net8.load_state_dict(net.state_dict())
        net8.phase.data.copy_(quantise8(net.phase.data))
        T8 = transfer_matrix(net8, modes, modes)
        fid8 = float(matrix_fidelity(T8, w_target))
        c8 = best_scale(T8, w_target)
        theta8 = float(torch.angle(c8))

    print(f"  fidelity={fid:.6f} (8-bit {fid8:.6f})  rel_err={rel_mat_err:.4f}  "
          f"eff_det={opt_eff_det*100:.1f}%  eff_plane={opt_eff_plane*100:.1f}%")

    # Build step functions
    step_sq = make_digital_step(torch.eye(K), square=True)
    step_dig = make_digital_step(w_target, square=True)
    step_opt = make_optical_step(net, modes, theta, readout="homodyne")
    step_opt8 = make_optical_step(net8, modes, theta8, readout="homodyne")
    step_int = make_optical_step(net, modes, theta, readout="intensity")

    # Benchmark across competition margins
    margins = [0.01, 0.02, 0.05, 0.10, 0.20]
    methods = {
        "pure_square_law": step_sq,
        "digital_wta": step_dig,
        "optical_wta_homodyne": step_opt,
        "optical_wta_8bit": step_opt8,
        "optical_wta_intensity": step_int,
    }
    sweep = {}
    for mg in margins:
        x0, winners = make_margin_inputs(200, mg, seed=100 + int(mg * 1000))
        row = {}
        for mname, fn in methods.items():
            traj, cstep = run_wta_loop(x0, fn, max_steps=12, dom_thresh=0.90)
            pred = traj[:, -1].argmax(dim=-1)
            row[mname] = {
                "winner_acc": float((pred == winners).float().mean()),
                "mean_steps_to_90pct": float(cstep.float().mean()),
                "mean_dom_step3": float(traj[:, 3].max(dim=-1).values.mean()),
                "mean_dom_final": float(traj[:, -1].max(dim=-1).values.mean()),
                "converged_frac": float((traj[:, -1].max(dim=-1).values >= 0.90).float().mean()),
            }
        sweep[str(mg)] = row

    # End-to-end cascade with saved traffic-sign classifier (under added input noise)
    cascade = {}
    cls_path = RESULTS / "classify.pt"
    if cls_path.exists():
        cls_net = DiffractiveNet(o, n_layers=3, seed=0)
        cls_net.load_state_dict(torch.load(cls_path, map_location="cpu", weights_only=True))
        xte, yte = signs.make_signs(100, seed=2)
        xte_t = torch.from_numpy(xte)
        yte_t = torch.from_numpy(yte)
        with torch.no_grad():
            g = torch.Generator().manual_seed(7)
            x_noisy = torch.clamp(xte_t + 0.35 * torch.randn(xte_t.shape, generator=g), 0.0, 1.0)
            e_raw = region_energy(cls_net(upsample(x_noisy, o.n)), modes)
            p_raw = e_raw / (e_raw.sum(dim=-1, keepdim=True) + 1e-12)
            raw_acc = float((p_raw.argmax(-1) == yte_t).float().mean())
            raw_top1 = float(p_raw.max(-1).values.mean())
            raw_margin = float((p_raw.topk(2, dim=-1).values[:, 0] - p_raw.topk(2, dim=-1).values[:, 1]).mean())
            traj_c, cstep_c = run_wta_loop(p_raw, step_opt, max_steps=6, dom_thresh=0.90)
            wta_acc = float((traj_c[:, -1].argmax(-1) == yte_t).float().mean())
            wta_top1 = float(traj_c[:, -1].max(-1).values.mean())
            # Match rate between optical WTA winner and raw classifier argmax
            agree = float((traj_c[:, -1].argmax(-1) == p_raw.argmax(-1)).float().mean())
        cascade = {
            "input_noise_sigma": 0.35,
            "raw_classifier_acc": raw_acc,
            "raw_mean_top1_share": raw_top1,
            "raw_mean_top1_minus_top2": raw_margin,
            "after_optical_wta_acc": wta_acc,
            "after_optical_wta_mean_top1_share": wta_top1,
            "optical_wta_agrees_with_argmax": agree,
            "mean_steps_to_90pct": float(cstep_c.float().mean()),
        }
        print("  cascade (noisy signs):", cascade)

    # ---- figure
    fig, ax = plt.subplots(2, 2, figsize=(11, 8.2))
    # (0,0) Synthesised optical transfer matrix vs target
    T_scaled = (T / c).real.numpy()
    vm = float(np.abs(w_target.numpy()).max())
    im0 = ax[0, 0].imshow(T_scaled, cmap="RdBu_r", vmin=-vm, vmax=vm)
    ax[0, 0].set_title(f"Optical transfer matrix Re(T/c)\nfidelity {fid:.4f}, rel err {rel_mat_err*100:.2f}%")
    ax[0, 0].set_xlabel("input channel"); ax[0, 0].set_ylabel("output channel")
    plt.colorbar(im0, ax=ax[0, 0], fraction=0.046)

    # (0,1) Single-case trajectory comparison at 5% margin
    x_demo, w_demo = make_margin_inputs(1, 0.05, seed=42)
    win_idx = int(w_demo[0])
    t_sq, _ = run_wta_loop(x_demo, step_sq, max_steps=10)
    t_opt, _ = run_wta_loop(x_demo, step_opt, max_steps=10)
    t_dig, _ = run_wta_loop(x_demo, step_dig, max_steps=10)
    t_int, _ = run_wta_loop(x_demo, step_int, max_steps=10)
    ts = np.arange(11)
    ax[0, 1].plot(ts, t_dig[0, :, win_idx], "k--", lw=1.6, label="Digital WTA (exact W)")
    ax[0, 1].plot(ts, t_opt[0, :, win_idx], "o-", color="#2f63c9", lw=1.8, ms=4, label="Optical WTA (homodyne)")
    ax[0, 1].plot(ts, t_sq[0, :, win_idx], "s:", color="#6f7b89", lw=1.4, ms=3.5, label="Pure square-law (W = I)")
    ax[0, 1].plot(ts, t_int[0, :, win_idx], "^-", color="#c9602f", lw=1.3, ms=3.5, label="Optical intensity-only")
    ax[0, 1].axhline(0.90, color="gray", ls=":", lw=0.8)
    ax[0, 1].set_xlabel("feedback iteration"); ax[0, 1].set_ylabel("winner channel share")
    ax[0, 1].set_title("Convergence on 5% margin input")
    ax[0, 1].set_ylim(-0.02, 1.05); ax[0, 1].legend(fontsize=7.5)

    # (1,0) Mean steps to 90% dominance vs margin
    xs = np.arange(len(margins))
    for mname, col, ls, lab in [
        ("digital_wta", "#111111", "--", "Digital WTA"),
        ("optical_wta_homodyne", "#2f63c9", "-", "Optical WTA (homodyne)"),
        ("optical_wta_8bit", "#1f8f5c", ":", "Optical WTA (8-bit)"),
        ("pure_square_law", "#6f7b89", "-.", "Pure square-law (no opt. W)"),
    ]:
        ys = [sweep[str(m)][mname]["mean_steps_to_90pct"] for m in margins]
        ax[1, 0].plot(xs, ys, ls, marker="o", color=col, lw=1.6, label=lab)
    ax[1, 0].set_xticks(xs); ax[1, 0].set_xticklabels([f"{int(m*100)}%" for m in margins])
    ax[1, 0].set_xlabel("top-1 vs top-2 margin"); ax[1, 0].set_ylabel("iterations to ≥90% dominance")
    ax[1, 0].set_title("Speedup from optical lateral inhibition")
    ax[1, 0].legend(fontsize=7.5)

    # (1,1) Winner accuracy vs margin (highlights intensity-only failure & 1% precision limit)
    for mname, col, ls, lab in [
        ("digital_wta", "#111111", "--", "Digital WTA"),
        ("optical_wta_homodyne", "#2f63c9", "-", "Optical WTA (homodyne)"),
        ("optical_wta_8bit", "#1f8f5c", ":", "Optical WTA (8-bit)"),
        ("optical_wta_intensity", "#c9602f", "-", "Optical intensity-only"),
    ]:
        ys = [sweep[str(m)][mname]["winner_acc"] * 100 for m in margins]
        ax[1, 1].plot(xs, ys, ls, marker="o", color=col, lw=1.6, label=lab)
    ax[1, 1].set_xticks(xs); ax[1, 1].set_xticklabels([f"{int(m*100)}%" for m in margins])
    ax[1, 1].set_xlabel("top-1 vs top-2 margin"); ax[1, 1].set_ylabel("winner accuracy [%]")
    ax[1, 1].set_ylim(0, 105); ax[1, 1].set_title("Accuracy vs margin (200 trials each)")
    ax[1, 1].legend(fontsize=7.5)

    fig.suptitle(f"Optical Winner-Takes-All (K={K}, β={BETA}, 3 phase masks): "
                 f"matrix fidelity {fid:.4f}, 5%-margin acc {sweep['0.05']['optical_wta_homodyne']['winner_acc']*100:.0f}% "
                 f"in {sweep['0.05']['optical_wta_homodyne']['mean_steps_to_90pct']:.1f} iters vs "
                 f"{sweep['0.05']['pure_square_law']['mean_steps_to_90pct']:.1f} (no inhibition)", fontsize=9.5)
    fig.tight_layout()
    savefig(fig, "d4_wta")

    metrics = {
        "k": K, "beta": BETA, "layers": 3, "neurons": net.n_neurons(), "steps": steps,
        "matrix_fidelity": fid, "matrix_fidelity_8bit": fid8,
        "matrix_rel_frob_err": rel_mat_err, "theta": theta, "scale": scale,
        "optical_efficiency_detectors": opt_eff_det, "optical_efficiency_plane": opt_eff_plane,
        "sweep_by_margin": sweep, "classifier_cascade": cascade,
        "total_seconds": round(time.time() - t0, 1),
    }
    save_metrics("d4_wta", metrics)

    # Export preset test cases for the browser demo
    ex_x, ex_w = [], []
    ex_names = []
    for mg, lab in [(0.02, "2% 差距"), (0.05, "5% 差距"), (0.10, "10% 差距"), (0.20, "20% 差距")]:
        xi, wi = make_margin_inputs(1, mg, seed=500 + int(mg * 100))
        ex_x.append(xi[0]); ex_w.append(int(wi[0])); ex_names.append(lab)
    save_export("wta", {
        "optics": o.to_dict(), "k": K, "beta": BETA, "layers": 3,
        "phase": arr(wrap_phase(net.phase)), "regions": arr(modes, "u1"),
        "theta": theta, "fidelity": fid, "classes": signs.CLASSES, "classes_zh": signs.CLASSES_ZH,
        "presets": arr(torch.stack(ex_x)), "preset_winners": ex_w, "preset_names": ex_names,
        "transfer_real": T_scaled.tolist(),
    })
    print(f"[d4_wta] done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
