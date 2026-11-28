"""Demo 3 - Optical Hopfield Associative Memory via diffractive matrix synthesis + feedback loop.

    bipolar state s in {-1, +1}^N -> encoded on N macro-pixels (0 / pi phase) ->
    L phase masks (DiffractiveNet synthesising synaptic matrix W) ->
    balanced homodyne readout averaged over each macro-pixel -> sign() -> feed back to input.

We use binarised traffic-sign templates as correlated memory patterns and compare:
  1. Digital Hebbian rule (outer product, zero diagonal) — fails early on correlated signs
  2. Digital Pseudo-inverse / Kanter-Sompolinsky rule W = X^T (X X^T)^{-1} X (zero diagonal)
  3. Optical Pseudo-inverse (ODNN trained with `fit_operator`, float and 8-bit phase)

Experiments:
  A. Depth & resolution study: m=8 (N=64 neurons) for L=1..4, and m=16 (N=256 neurons) for L=3,4
     to empirically test the optical weight-synthesis limit noted in the feasibility analysis.
  B. Capacity & noise-recall sweep at m=8 (N=64): P in {2, 4, 6, 8, 10} stored traffic signs,
     tested under 0%..40% random bit flips and 50% spatial occlusion.
"""
from __future__ import annotations

import math
import time

from common import *  # noqa: F401,F403
import torch
from odnn import (Optics, DiffractiveNet, block_modes, transfer_matrix, matrix_fidelity,
                  best_scale, fit_operator, wrap_phase, signs)

SIGN_ORDER = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]


def quantise8(p: torch.Tensor) -> torch.Tensor:
    return torch.round(torch.remainder(p, 2 * math.pi) / (2 * math.pi) * 256) % 256 / 256 * 2 * math.pi


def sign_patterns(m: int, p: int) -> torch.Tensor:
    """First `p` traffic-sign templates binarised to {-1, +1} of shape (p, m*m)."""
    t = signs.templates(m)[:p]
    b = np.where(t > 0.35, 1.0, -1.0).astype(np.float32)
    return torch.from_numpy(b.reshape(p, m * m))


def hebbian_weights(pat: torch.Tensor) -> torch.Tensor:
    n = pat.shape[1]
    w = (pat.T @ pat) / n
    w.fill_diagonal_(0.0)
    return w


def pinv_weights(pat: torch.Tensor) -> torch.Tensor:
    """Kanter-Sompolinsky projection rule with zero diagonal."""
    g = pat @ pat.T
    w = pat.T @ torch.linalg.pinv(g) @ pat
    w.fill_diagonal_(0.0)
    return w


def corrupt_flips(pat: torch.Tensor, flip_rate: float, n_trials: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate `n_trials` corrupted queries per pattern with `flip_rate` random bit flips."""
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


def corrupt_half_occlude(pat: torch.Tensor, m: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero/invert the bottom half of each stored sign (set to -1 background)."""
    p = len(pat)
    x = pat.reshape(p, m, m).clone()
    x[:, m // 2:, :] = -1.0
    return x.reshape(p, m * m), torch.arange(p)


@torch.no_grad()
def recall_digital(w: torch.Tensor, s0: torch.Tensor, max_steps: int = 12):
    s = s0.clone()
    traj = [s.clone()]
    conv = torch.full((len(s0),), max_steps, dtype=torch.long)
    for t in range(1, max_steps + 1):
        h = s @ w.T
        sn = torch.where(h >= 0, torch.ones_like(h), -torch.ones_like(h))
        same = (sn == s).all(dim=-1)
        conv[same & (conv == max_steps)] = t - 1
        s = sn
        traj.append(s.clone())
    return torch.stack(traj, dim=1), conv


@torch.no_grad()
def recall_optical(net: DiffractiveNet, modes: torch.Tensor, theta: float, s0: torch.Tensor, max_steps: int = 12):
    """Run actual diffractive propagation + balanced homodyne projection + sign() feedback."""
    norm = modes.flatten(1).pow(2).sum(1)
    rot = torch.exp(torch.tensor(-1j * theta, dtype=torch.complex64))
    s = s0.clone()
    traj = [s.clone()]
    conv = torch.full((len(s0),), max_steps, dtype=torch.long)
    for t in range(1, max_steps + 1):
        u_in = torch.einsum("bn,nxy->bxy", s, modes).to(torch.complex64)
        u_out = net(u_in)
        proj = torch.einsum("bxy,nxy->bn", u_out, modes.to(torch.complex64)) / norm
        h = (proj * rot).real
        sn = torch.where(h >= 0, torch.ones_like(h), -torch.ones_like(h))
        same = (sn == s).all(dim=-1)
        conv[same & (conv == max_steps)] = t - 1
        s = sn
        traj.append(s.clone())
    return torch.stack(traj, dim=1), conv


def eval_recall(traj: torch.Tensor, pat: torch.Tensor, labels: torch.Tensor, conv: torch.Tensor) -> dict:
    final = traj[:, -1]
    targets = pat[labels]
    overlap = (final * targets).mean(dim=-1)  # in [-1, 1]
    exact = (overlap > 0.9999).float()
    # Also check whether final state is closest to the intended pattern (vs spurious/wrong attractor)
    sims = (final @ pat.T) / pat.shape[1]
    nearest_ok = (sims.argmax(dim=-1) == labels).float()
    return {
        "exact_recall": float(exact.mean()),
        "mean_overlap": float(overlap.mean()),
        "nearest_acc": float(nearest_ok.mean()),
        "mean_steps": float(conv.float().mean()),
    }


def fit_hopfield(o: Optics, m: int, w: torch.Tensor, layers: int, steps: int = 500, eff_weight: float = 0.005,
                 seed: int = 0, init: str = "4f"):
    modes = block_modes(o.n, m)
    net = DiffractiveNet(o, n_layers=layers, init=init, seed=seed)
    fit_operator(net, modes, modes, w, steps=steps, lr=0.05, eff_weight=eff_weight, log=None)
    with torch.no_grad():
        T = transfer_matrix(net, modes, modes)
        fid = float(matrix_fidelity(T, w))
        c = best_scale(T, w)
        theta = float(torch.angle(c))
        rel_err = float((T - c * w).abs().pow(2).sum().sqrt() / (c * w).abs().pow(2).sum().sqrt())
        # Optical efficiency averaged over stored/random bipolar patterns
        g = torch.Generator().manual_seed(9)
        s_probe = torch.where(torch.rand(16, m * m, generator=g) > 0.5, 1.0, -1.0)
        u_in = torch.einsum("bn,nxy->bxy", s_probe, modes).to(torch.complex64)
        u_out = net(u_in)
        eff = float((u_out.abs().pow(2).sum((-1, -2)) / u_in.abs().pow(2).sum((-1, -2))).mean())

        net8 = DiffractiveNet(o, n_layers=layers, init="zeros")
        net8.load_state_dict(net.state_dict())
        net8.phase.data.copy_(quantise8(net.phase.data))
        T8 = transfer_matrix(net8, modes, modes)
        fid8 = float(matrix_fidelity(T8, w))
        theta8 = float(torch.angle(best_scale(T8, w)))
    info = {
        "m": m, "N": m * m, "layers": layers, "neurons": net.n_neurons(), "steps": steps,
        "matrix_fidelity": fid, "matrix_fidelity_8bit": fid8,
        "matrix_rel_frob_err": rel_err, "theta": theta, "theta_8bit": theta8,
        "optical_efficiency": eff,
    }
    return net, net8, modes, info


def main(seed: int = 0):
    t0 = time.time()
    seed_all(seed)
    o = Optics()

    # Check template statistics at m=8 and m=16
    template_stats = {}
    for m in (8, 16):
        pat = sign_patterns(m, 10)
        gram = (pat @ pat.T) / (m * m)
        off = gram[~torch.eye(10, dtype=torch.bool)]
        template_stats[f"m{m}"] = {
            "N": m * m,
            "rank_10_signs": int(torch.linalg.matrix_rank(pat)),
            "max_abs_offdiag_corr": float(off.abs().max()),
            "mean_abs_offdiag_corr": float(off.abs().mean()),
        }
    print("[d3_hopfield] template stats:", template_stats)

    # ---- Experiment A: Depth & resolution synthesis study (P=6 signs)
    print("[d3_hopfield] Experiment A: synthesis fidelity vs depth L and resolution m (P=6) ...")
    depth_study = {}
    pat6_m8 = sign_patterns(8, 6)
    w6_m8 = pinv_weights(pat6_m8)
    for L in (1, 2, 3, 4):
        ts = time.time()
        net, net8, modes, info = fit_hopfield(o, 8, w6_m8, layers=L, steps=450, seed=seed)
        s_q, y_q = corrupt_flips(pat6_m8, 0.20, n_trials=20, seed=11)
        tr, cv = recall_optical(net, modes, info["theta"], s_q)
        info["recall_20pct_flips"] = eval_recall(tr, pat6_m8, y_q, cv)
        info["seconds"] = round(time.time() - ts, 1)
        depth_study[f"m8_L{L}"] = info
        print(f"  m=8  L={L}: fid={info['matrix_fidelity']:.4f} (8b {info['matrix_fidelity_8bit']:.4f})  "
              f"20%-flip exact={info['recall_20pct_flips']['exact_recall']*100:.1f}%  eff={info['optical_efficiency']*100:.1f}%  ({info['seconds']}s)")

    # Resolution scaling test: m=16 (N=256 neurons, 65,536 weight entries)
    pat6_m16 = sign_patterns(16, 6)
    w6_m16 = pinv_weights(pat6_m16)
    models_m16 = {}
    for L in (3, 4):
        ts = time.time()
        net, net8, modes, info = fit_hopfield(o, 16, w6_m16, layers=L, steps=350, eff_weight=0.002, seed=seed)
        s_q, y_q = corrupt_flips(pat6_m16, 0.20, n_trials=15, seed=12)
        tr, cv = recall_optical(net, modes, info["theta"], s_q)
        tr8, cv8 = recall_optical(net8, modes, info["theta_8bit"], s_q)
        tr_d, cv_d = recall_digital(w6_m16, s_q)
        info["recall_20pct_flips"] = eval_recall(tr, pat6_m16, y_q, cv)
        info["recall_20pct_flips_8bit"] = eval_recall(tr8, pat6_m16, y_q, cv8)
        info["digital_20pct_flips"] = eval_recall(tr_d, pat6_m16, y_q, cv_d)
        info["seconds"] = round(time.time() - ts, 1)
        depth_study[f"m16_L{L}"] = info
        models_m16[L] = (net, net8, modes, info)
        print(f"  m=16 L={L}: fid={info['matrix_fidelity']:.4f} (8b {info['matrix_fidelity_8bit']:.4f})  "
              f"20%-flip exact={info['recall_20pct_flips']['exact_recall']*100:.1f}% (dig {info['digital_20pct_flips']['exact_recall']*100:.1f}%)  "
              f"eff={info['optical_efficiency']*100:.1f}%  ({info['seconds']}s)")

    # ---- Experiment B: Capacity & corruption sweep at m=8 (L=3)
    print("[d3_hopfield] Experiment B: capacity sweep P in {2,4,6,8,10} at m=8, L=3 ...")
    capacity = {}
    flips = [0.0, 0.10, 0.20, 0.30, 0.40]
    best_export = None
    for P in (2, 4, 6, 8, 10):
        ts = time.time()
        pat = sign_patterns(8, P)
        w_hebb = hebbian_weights(pat)
        w_pinv = pinv_weights(pat)
        net, net8, modes, info = fit_hopfield(o, 8, w_pinv, layers=3, steps=550, eff_weight=0.005, seed=seed)

        by_flip = {}
        for fr in flips:
            s_q, y_q = corrupt_flips(pat, fr, n_trials=25, seed=200 + P * 10 + int(fr * 100))
            tr_h, cv_h = recall_digital(w_hebb, s_q)
            tr_p, cv_p = recall_digital(w_pinv, s_q)
            tr_o, cv_o = recall_optical(net, modes, info["theta"], s_q)
            tr_8, cv_8 = recall_optical(net8, modes, info["theta_8bit"], s_q)
            by_flip[str(fr)] = {
                "digital_hebbian": eval_recall(tr_h, pat, y_q, cv_h),
                "digital_pinv": eval_recall(tr_p, pat, y_q, cv_p),
                "optical_pinv": eval_recall(tr_o, pat, y_q, cv_o),
                "optical_pinv_8bit": eval_recall(tr_8, pat, y_q, cv_8),
            }
        # Half-occlusion test
        s_occ, y_occ = corrupt_half_occlude(pat, 8)
        tr_occ_d, cv_occ_d = recall_digital(w_pinv, s_occ)
        tr_occ_o, cv_occ_o = recall_optical(net, modes, info["theta"], s_occ)
        capacity[str(P)] = {
            "P": P, "load_P_over_N": P / 64.0,
            "synthesis": info,
            "by_flip_rate": by_flip,
            "half_occlusion_digital": eval_recall(tr_occ_d, pat, y_occ, cv_occ_d),
            "half_occlusion_optical": eval_recall(tr_occ_o, pat, y_occ, cv_occ_o),
            "seconds": round(time.time() - ts, 1),
        }
        r20 = by_flip["0.2"]
        print(f"  P={P:2d}: fid={info['matrix_fidelity']:.4f}  20%-flip exact: "
              f"Hebb {r20['digital_hebbian']['exact_recall']*100:4.1f}%  "
              f"DigPinv {r20['digital_pinv']['exact_recall']*100:5.1f}%  "
              f"OptPinv {r20['optical_pinv']['exact_recall']*100:5.1f}%  "
              f"Opt8b {r20['optical_pinv_8bit']['exact_recall']*100:5.1f}%  ({capacity[str(P)]['seconds']}s)")
        if P == 6:
            best_export = (net, modes, info, pat, w_pinv)

    # ---- figure
    net_ex, modes_ex, info_ex, pat_ex, w_ex = best_export
    fig = plt.figure(figsize=(12.5, 8.2))
    gs = fig.add_gridspec(3, 6, height_ratios=[1.15, 1.15, 1.25], hspace=0.45, wspace=0.35)

    # Top two rows: visual recall trajectory of 3 corrupted signs (P=6, m=8, 25% flips)
    s_vis, y_vis = corrupt_flips(pat_ex, 0.25, n_trials=1, seed=77)
    tr_vis, _ = recall_optical(net_ex, modes_ex, info_ex["theta"], s_vis, max_steps=5)
    for row_i, mu in enumerate([0, 3]):
        imgs = [pat_ex[mu], tr_vis[mu, 0], tr_vis[mu, 1], tr_vis[mu, 2], tr_vis[mu, 3], tr_vis[mu, 5]]
        titles = ["stored sign", "corrupted (25%)", "iter 1", "iter 2", "iter 3", "iter 5"]
        for c_i, (im, tit) in enumerate(zip(imgs, titles)):
            a = fig.add_subplot(gs[row_i, c_i])
            a.imshow(im.reshape(8, 8), cmap="gray", vmin=-1, vmax=1)
            a.set_xticks([]); a.set_yticks([])
            if row_i == 0:
                a.set_title(tit, fontsize=8.5)
            ov = float((im * pat_ex[mu]).mean())
            a.set_xlabel(f"m={ov:.2f}" if c_i > 0 else signs.CLASSES[mu], fontsize=7.5)

    # Bottom-left: Recall vs noise flip rate at P=6
    a1 = fig.add_subplot(gs[2, 0:2])
    c6 = capacity["6"]["by_flip_rate"]
    fx = [f * 100 for f in flips]
    a1.plot(fx, [c6[str(f)]["digital_hebbian"]["exact_recall"] * 100 for f in flips], "s--", color="#8a8f98", label="Digital Hebbian")
    a1.plot(fx, [c6[str(f)]["digital_pinv"]["exact_recall"] * 100 for f in flips], "k-", lw=1.8, label="Digital Pseudo-inv")
    a1.plot(fx, [c6[str(f)]["optical_pinv"]["exact_recall"] * 100 for f in flips], "o-", color="#2f63c9", lw=1.6, label="Optical ODNN (L=3)")
    a1.plot(fx, [c6[str(f)]["optical_pinv_8bit"]["exact_recall"] * 100 for f in flips], "^:", color="#1f8f5c", lw=1.4, label="Optical 8-bit")
    a1.set_xlabel("bit flip rate [%]"); a1.set_ylabel("exact recall [%]")
    a1.set_title("Recall vs corruption (P=6, N=64)", fontsize=9); a1.set_ylim(-3, 105); a1.legend(fontsize=7)

    # Bottom-mid: Capacity curve at 20% bit flips
    a2 = fig.add_subplot(gs[2, 2:4])
    ps = [2, 4, 6, 8, 10]
    a2.plot(ps, [capacity[str(p)]["by_flip_rate"]["0.2"]["digital_hebbian"]["exact_recall"] * 100 for p in ps], "s--", color="#8a8f98", label="Digital Hebbian")
    a2.plot(ps, [capacity[str(p)]["by_flip_rate"]["0.2"]["digital_pinv"]["exact_recall"] * 100 for p in ps], "k-", lw=1.8, label="Digital Pseudo-inv")
    a2.plot(ps, [capacity[str(p)]["by_flip_rate"]["0.2"]["optical_pinv"]["exact_recall"] * 100 for p in ps], "o-", color="#2f63c9", lw=1.6, label="Optical ODNN (L=3)")
    a2.set_xlabel("stored patterns P (N=64)"); a2.set_ylabel("exact recall @ 20% flips [%]")
    a2.set_title("Capacity scaling (correlated signs)", fontsize=9); a2.set_ylim(-3, 105); a2.legend(fontsize=7)

    # Bottom-right: Synthesis fidelity vs layers & resolution
    a3 = fig.add_subplot(gs[2, 4:6])
    keys = ["m8_L1", "m8_L2", "m8_L3", "m8_L4", "m16_L3", "m16_L4"]
    fids = [depth_study[k]["matrix_fidelity"] * 100 for k in keys]
    cols = ["#2f63c9"] * 4 + ["#c9602f"] * 2
    a3.bar(range(len(keys)), fids, color=cols)
    a3.set_xticks(range(len(keys))); a3.set_xticklabels(["8²\nL1", "8²\nL2", "8²\nL3", "8²\nL4", "16²\nL3", "16²\nL4"], fontsize=7.5)
    a3.set_ylabel("transfer matrix fidelity [%]"); a3.set_ylim(0, 105)
    a3.set_title("Optical weight-matrix fidelity (P=6)", fontsize=9)

    fig.suptitle(f"Optical Hopfield Associative Memory (m=8 -> 64 macro-pixels, 3 masks, homodyne sign loop): "
                 f"P=6 fidelity {info_ex['matrix_fidelity']:.3f}, 20%-flip exact recall "
                 f"{c6['0.2']['optical_pinv']['exact_recall']*100:.0f}% vs digital {c6['0.2']['digital_pinv']['exact_recall']*100:.0f}% "
                 f"(Hebbian {c6['0.2']['digital_hebbian']['exact_recall']*100:.0f}%)", fontsize=9)
    savefig(fig, "d3_hopfield")

    metrics = {
        "architecture": "bipolar pattern on m x m macro-pixels -> L phase masks synthesising W_pinv -> "
                        "balanced homodyne block projection -> sign() -> optoelectronic feedback to input",
        "optics": o.to_dict(),
        "template_stats": template_stats,
        "depth_and_resolution_study_P6": depth_study,
        "capacity_sweep_m8_L3": capacity,
        "total_seconds": round(time.time() - t0, 1),
    }
    save_metrics("d3_hopfield", metrics)

    save_export("hopfield", {
        "optics": o.to_dict(), "m": 8, "p": 6, "layers": 3,
        "phase": arr(wrap_phase(net_ex.phase)),
        "theta": info_ex["theta"], "fidelity": info_ex["matrix_fidelity"],
        "patterns": arr(pat_ex.reshape(6, 8, 8), "i1"),
        "classes": signs.CLASSES[:6], "classes_zh": signs.CLASSES_ZH[:6],
        "w_pinv": arr(w_ex),
    })
    print(f"[d3_hopfield] done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
