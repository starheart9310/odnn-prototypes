"""Demo 1 - Simulated In-Situ Optical BCM Plasticity (local phase-conjugate adjoint learning).

Physical model
--------------
In a passive reciprocal diffractive stack (L phase masks t_l = exp(i phi_l) separated by
free-space angular-spectrum propagation P, with P^T = P):

  1. Forward pass: input u_in propagates to detector plane -> fields a_l arriving at each mask l,
     and detector region energies E_c = sum_x R_c(x) |u_out(x)|^2.
  2. Normalised detector share y_c = E_c / sum_j E_j (total-power-normalised photocurrent):
     With target activity y0 = 1/K, a 1-hot class-selective detector has E[y_c^2] = 1/K ->
     sliding threshold theta_c = E[y_c^2] / y0 = 1.0 (exact stable fixed point), whereas a
     detector winning all K classes drives theta_c -> K > 1 -> strong LTD (anti-collapse).
  3. BCM modulatory factor: Phi_c = y_c * (y_c - theta_c), propagated through the local
     normalisation Jacobian: alpha_j = (Phi_j - sum_c Phi_c y_c) / sum_c E_c.
  4. In-situ optical backward (phase-conjugate) pass:
     Inject g_det^* = (sum_j alpha_j R_j u_out)^* at the detector plane and propagate backward
     through the exact same passive masks and free space -> arriving backward field q_l at mask l.
  5. Local optical eligibility at every mask pixel j:
         e_{l,j} = -2 Im(t_{l,j} a_{l,j} q_{l,j})
     which equals dJ / d(phi_{l,j}) WITHOUT digital backpropagation.

We test on 4 distinct traffic signs (stop, yield, ahead, priority):
  A. Exactness verification: optical phase-conjugate eligibility vs PyTorch autograd.
  B. Why raw unnormalised intensity BCM collapses (shared-mask power competition + DC bias) vs
     normalised-share BCM on raw and zero-mean (LGN-like) inputs (unsupervised, 5-seed check).
  C. Hardware sensitivity: 8-bit SLM quantisation during training & interferometric noise on e_{l,j}.
  D. Same in-situ optical adjoint engine driven by supervised cross-entropy vs digital backprop.
"""
from __future__ import annotations

import itertools
import math
import time

from common import *  # noqa: F401,F403
import torch
import torch.nn.functional as F
from odnn import Optics, DiffractiveNet, propagate, detector_regions, region_energy, upsample, signs

CLASS_IDS = [0, 1, 4, 8]  # stop, yield, ahead, priority
K = len(CLASS_IDS)


def quantise8(p: torch.Tensor) -> torch.Tensor:
    return torch.round(torch.remainder(p, 2 * math.pi) / (2 * math.pi) * 256) % 256 / 256 * 2 * math.pi


def make_subset(n_per_class: int, seed: int, jitter: float = 0.6, noise: float = 0.03):
    x, y = signs.make_signs(n_per_class, size=32, seed=seed, jitter=jitter, noise=noise)
    mask = np.isin(y, CLASS_IDS)
    x, y = x[mask], y[mask]
    remap = {c: i for i, c in enumerate(CLASS_IDS)}
    y = np.array([remap[int(v)] for v in y], dtype=np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)


def zero_mean_imgs(x: torch.Tensor) -> torch.Tensor:
    return x - x.mean(dim=(-1, -2), keepdim=True)


@torch.no_grad()
def insitu_optical_eligibility(net: DiffractiveNet, u_in: torch.Tensor, g_out: torch.Tensor) -> torch.Tensor:
    """Compute dJ/dphi via physical forward + phase-conjugate backward optical propagation."""
    _, planes = net(u_in, return_planes=True)
    pad = net.optics.pad
    t = net.masks()
    q = g_out.conj()
    grads = [None] * net.n_layers
    for l in range(net.n_layers - 1, -1, -1):
        q = propagate(q, net.h, pad)
        a_l = planes[l]
        grads[l] = (-2.0 * (t[l] * a_l * q).imag).sum(dim=0)
        q = q * t[l]
    return torch.stack(grads, dim=0)


def verify_optical_adjoint(o: Optics) -> dict:
    """Unit test: compare physical phase-conjugate eligibility against PyTorch autograd."""
    net = DiffractiveNet(o, n_layers=3, init="random", seed=123)
    regions = detector_regions(o.n, K, size=8)
    g = torch.Generator().manual_seed(42)
    u_in = torch.randn(4, o.n, o.n, generator=g)
    weights = torch.randn(4, K, generator=g)

    u_out = net(u_in)
    e = region_energy(u_out, regions)
    J = (weights * e).sum()
    (grad_auto,) = torch.autograd.grad(J, net.phase)

    with torch.no_grad():
        g_out = torch.einsum("bk,kxy,bxy->bxy", weights, regions, u_out)
        grad_opt = insitu_optical_eligibility(net, u_in, g_out)

    max_abs = float((grad_opt - grad_auto).abs().max())
    rel_l2 = float((grad_opt - grad_auto).norm() / (grad_auto.norm() + 1e-12))
    cos_sim = float(F.cosine_similarity(grad_opt.flatten(), grad_auto.flatten(), dim=0))
    return {"max_abs_err": max_abs, "rel_l2_err": rel_l2, "cosine_similarity": cos_sim}


@torch.no_grad()
def eval_selectivity(net: DiffractiveNet, regions: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> dict:
    """Evaluate unsupervised class selectivity and best 1-to-1 permutation accuracy."""
    u = net(upsample(x, net.optics.n))
    e = region_energy(u, regions)
    e_norm = e / (e.sum(dim=-1, keepdim=True) + 1e-12)
    M = torch.zeros(K, K)
    for c in range(K):
        M[c] = e_norm[y == c].mean(dim=0)
    best_acc, best_perm = 0.0, None
    preds_raw = e_norm.argmax(dim=-1)
    for perm in itertools.permutations(range(K)):
        mapped = torch.tensor([perm[int(p)] for p in preds_raw])
        acc = float((mapped == y).float().mean())
        if acc > best_acc:
            best_acc, best_perm = acc, list(perm)
    sels, pref_classes = [], []
    for d in range(K):
        col = M[:, d]
        c_star = int(col.argmax())
        pref_classes.append(c_star)
        others = torch.cat([col[:c_star], col[c_star + 1:]])
        sels.append(float((col[c_star] - others.mean()) / (col[c_star] + 1e-12)))
    eff = float((e.sum(dim=-1) / upsample(x, net.optics.n).pow(2).sum((-1, -2))).mean())
    return {
        "unsupervised_perm_acc": best_acc,
        "best_perm_det_to_class": best_perm,
        "distinct_preferred_classes": len(set(pref_classes)),
        "mean_selectivity_index": float(np.mean(sels)),
        "per_detector_selectivity": [round(s, 4) for s in sels],
        "response_matrix": [[round(float(v), 4) for v in row] for row in M],
        "detector_efficiency": eff,
    }


@torch.no_grad()
def train_insitu_bcm(o: Optics, regions: torch.Tensor, xtr: torch.Tensor, steps: int = 600, bs: int = 64,
                     lr: float = 0.015, mom: float = 0.9, normalised_share: bool = True,
                     meas_noise: float = 0.0, quant8_step: bool = False, seed: int = 0):
    """Train a 3-layer ODNN purely via in-situ optical BCM (zero labels, zero autograd)."""
    net = DiffractiveNet(o, n_layers=3, init="random", seed=seed)
    g = torch.Generator().manual_seed(seed + 10)
    y0 = 1.0 / K
    theta = torch.full((K,), y0)
    vel = torch.zeros_like(net.phase)
    hist = {"step": [], "theta_mean": [], "y_std": []}

    e0 = region_energy(net(upsample(xtr[:128], o.n)), regions)
    raw_scale = y0 / (float(e0.mean()) + 1e-12)

    for it in range(steps):
        idx = torch.randint(0, len(xtr), (bs,), generator=g)
        u_in = upsample(xtr[idx], o.n).to(torch.complex64)
        u_out = net(u_in)
        e = region_energy(u_out, regions)
        if normalised_share:
            s = e.sum(dim=-1, keepdim=True) + 1e-12
            y = e / s
            theta = 0.95 * theta + 0.05 * (y.pow(2).mean(dim=0) / y0)
            phi_bcm = y * (y - theta[None, :])
            # Exact Jacobian of y = e / sum(e)
            alpha = (phi_bcm - (phi_bcm * y).sum(dim=-1, keepdim=True)) / (s * bs)
        else:
            y = e * raw_scale
            theta = 0.95 * theta + 0.05 * (y.pow(2).mean(dim=0) / y0)
            phi_bcm = y * (y - theta[None, :])
            alpha = (raw_scale / bs) * phi_bcm

        g_out = torch.einsum("bk,kxy,bxy->bxy", alpha, regions, u_out)
        grad_phi = insitu_optical_eligibility(net, u_in, g_out)
        rms = float(grad_phi.pow(2).mean().sqrt()) + 1e-12
        if meas_noise > 0.0:
            grad_phi = grad_phi + (meas_noise * rms) * torch.randn(grad_phi.shape, generator=g)
        vel = mom * vel + (1.0 - mom) * (grad_phi / rms)
        net.phase.data.add_(lr * vel)
        if quant8_step:
            net.phase.data.copy_(quantise8(net.phase.data))

        if it % 50 == 0 or it == steps - 1:
            hist["step"].append(it)
            hist["theta_mean"].append(float(theta.mean()))
            hist["y_std"].append(float(y.std()))

    return net, hist


@torch.no_grad()
def train_insitu_supervised(o: Optics, regions: torch.Tensor, xtr: torch.Tensor, ytr: torch.Tensor,
                            steps: int = 400, bs: int = 64, lr: float = 0.03, mom: float = 0.9,
                            meas_noise: float = 0.0, seed: int = 0):
    """Exact same in-situ optical adjoint engine driven by supervised cross-entropy teaching signals."""
    net = DiffractiveNet(o, n_layers=3, init="random", seed=seed)
    g = torch.Generator().manual_seed(seed + 10)
    vel = torch.zeros_like(net.phase)
    temp = 12.0
    for _ in range(steps):
        idx = torch.randint(0, len(ytr), (bs,), generator=g)
        u_in = upsample(xtr[idx], o.n).to(torch.complex64)
        u_out = net(u_in)
        e = region_energy(u_out, regions)
        s = e.sum(dim=-1, keepdim=True) + 1e-12
        y = e / s
        probs = F.softmax(temp * y, dim=-1)
        onehot = F.one_hot(ytr[idx], K).float()
        # Ascent direction on -CE: d(-CE)/dy = temp * (onehot - probs)
        dJ_dy = temp * (onehot - probs)
        alpha = (dJ_dy - (dJ_dy * y).sum(dim=-1, keepdim=True)) / (s * bs)
        g_out = torch.einsum("bk,kxy,bxy->bxy", alpha, regions, u_out)
        grad_phi = insitu_optical_eligibility(net, u_in, g_out)
        rms = float(grad_phi.pow(2).mean().sqrt()) + 1e-12
        if meas_noise > 0.0:
            grad_phi = grad_phi + (meas_noise * rms) * torch.randn(grad_phi.shape, generator=g)
        vel = mom * vel + (1.0 - mom) * (grad_phi / rms)
        net.phase.data.add_(lr * vel)
    return net


def train_supervised_backprop(o: Optics, regions: torch.Tensor, xtr: torch.Tensor, ytr: torch.Tensor,
                              steps: int = 400, bs: int = 64, seed: int = 0):
    net = DiffractiveNet(o, n_layers=3, init="random", seed=seed)
    opt = torch.optim.Adam(net.parameters(), lr=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(seed + 10)
    for _ in range(steps):
        idx = torch.randint(0, len(ytr), (bs,), generator=g)
        e = region_energy(net(upsample(xtr[idx], o.n)), regions)
        lg = 12.0 * e / (e.sum(dim=-1, keepdim=True) + 1e-9)
        loss = F.cross_entropy(lg, ytr[idx])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net


def main(seed: int = 0):
    t0 = time.time()
    seed_all(seed)
    o = Optics()
    regions = detector_regions(o.n, K, size=8)

    adj_check = verify_optical_adjoint(o)
    print("[d1_bcm] optical phase-conjugate adjoint vs autograd:", adj_check)
    assert adj_check["rel_l2_err"] < 1e-5, f"Adjoint mismatch: {adj_check}"

    xtr_raw, ytr = make_subset(300, seed=1)
    xte_raw, yte = make_subset(100, seed=2)
    xtr_zm, xte_zm = zero_mean_imgs(xtr_raw), zero_mean_imgs(xte_raw)

    configs = [
        ("bcm_unnorm_raw",    xtr_raw, xte_raw, dict(normalised_share=False, meas_noise=0.0, quant8_step=False)),
        ("bcm_norm_raw",      xtr_raw, xte_raw, dict(normalised_share=True,  meas_noise=0.0, quant8_step=False)),
        ("bcm_norm_zeromean", xtr_zm,  xte_zm,  dict(normalised_share=True,  meas_noise=0.0, quant8_step=False)),
        ("bcm_8bit_slm",      xtr_zm,  xte_zm,  dict(normalised_share=True,  meas_noise=0.0, quant8_step=True)),
        ("bcm_noise_0.2",     xtr_zm,  xte_zm,  dict(normalised_share=True,  meas_noise=0.2, quant8_step=False)),
        ("bcm_noise_0.5",     xtr_zm,  xte_zm,  dict(normalised_share=True,  meas_noise=0.5, quant8_step=False)),
    ]
    runs, models = {}, {}
    for name, xt, xv, kw in configs:
        ts = time.time()
        net, hist = train_insitu_bcm(o, regions, xt, steps=600, bs=64, lr=0.005, mom=0.9, seed=seed, **kw)
        ev = eval_selectivity(net, regions, xv, yte)
        with torch.no_grad():
            full = net.phase.data.clone()
            net.phase.data.copy_(quantise8(full))
            ev8 = eval_selectivity(net, regions, xv, yte)
            net.phase.data.copy_(full)
        ev["post_8bit_perm_acc"] = ev8["unsupervised_perm_acc"]
        ev["config"] = kw
        ev["seconds"] = round(time.time() - ts, 1)
        runs[name] = ev
        models[name] = (net, hist)
        print(f"  {name:20s}  perm_acc={ev['unsupervised_perm_acc']*100:5.1f}%  "
              f"distinct={ev['distinct_preferred_classes']}/{K}  "
              f"sel={ev['mean_selectivity_index']:.3f}  eff={ev['detector_efficiency']*100:.2f}%  ({ev['seconds']}s)")

    # 5-seed honesty check on the main unsupervised BCM variant
    seed_accs, seed_dist, seed_sels = [], [], []
    for s in range(5):
        ns, _ = train_insitu_bcm(o, regions, xtr_zm, steps=600, bs=64, lr=0.005, mom=0.9, normalised_share=True, seed=s)
        es = eval_selectivity(ns, regions, xte_zm, yte)
        seed_accs.append(es["unsupervised_perm_acc"])
        seed_dist.append(es["distinct_preferred_classes"])
        seed_sels.append(es["mean_selectivity_index"])
    multiseed = {
        "seeds": list(range(5)),
        "perm_accs": [round(a, 4) for a in seed_accs],
        "mean_perm_acc": float(np.mean(seed_accs)),
        "min_perm_acc": float(np.min(seed_accs)),
        "max_perm_acc": float(np.max(seed_accs)),
        "distinct_classes_per_seed": seed_dist,
        "mean_selectivity": float(np.mean(seed_sels)),
    }
    print("  bcm_norm_zeromean 5-seed check:", multiseed)

    # Same in-situ optical adjoint engine with supervised labels (separates hardware vs unsupervised objective)
    ts = time.time()
    insitu_sup = train_insitu_supervised(o, regions, xtr_zm, ytr, steps=400, bs=64, lr=0.03, mom=0.9, seed=seed)
    ev_is = eval_selectivity(insitu_sup, regions, xte_zm, yte)
    ev_is["seconds"] = round(time.time() - ts, 1)
    runs["insitu_adjoint_supervised"] = ev_is
    print(f"  {'insitu_adjoint_sup':20s}  perm_acc={ev_is['unsupervised_perm_acc']*100:5.1f}%  "
          f"sel={ev_is['mean_selectivity_index']:.3f}  eff={ev_is['detector_efficiency']*100:.2f}%  ({ev_is['seconds']}s)")

    # Digital backprop baseline
    ts = time.time()
    sup_net = train_supervised_backprop(o, regions, xtr_zm, ytr, steps=400, bs=64, seed=seed)
    sup_ev = eval_selectivity(sup_net, regions, xte_zm, yte)
    sup_ev["seconds"] = round(time.time() - ts, 1)
    runs["digital_backprop_supervised"] = sup_ev
    print(f"  {'digital_backprop':20s}  perm_acc={sup_ev['unsupervised_perm_acc']*100:5.1f}%  "
          f"sel={sup_ev['mean_selectivity_index']:.3f}  eff={sup_ev['detector_efficiency']*100:.2f}%  ({sup_ev['seconds']}s)")

    # ---- figure
    fig, ax = plt.subplots(1, 3, figsize=(12.6, 3.9))
    cls_names = [signs.CLASSES[c] for c in CLASS_IDS]
    M = np.array(runs["bcm_norm_zeromean"]["response_matrix"])
    im = ax[0].imshow(M, cmap="inferno", vmin=0, vmax=max(0.7, float(M.max())))
    ax[0].set_xticks(range(K)); ax[0].set_xticklabels([f"det {i}" for i in range(K)])
    ax[0].set_yticks(range(K)); ax[0].set_yticklabels(cls_names)
    for i in range(K):
        for j in range(K):
            ax[0].text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                       color="w" if M[i, j] < M.max() * 0.65 else "k", fontsize=8)
    ax[0].set_title(f"Unsupervised optical BCM (seed 0)\nacc {runs['bcm_norm_zeromean']['unsupervised_perm_acc']*100:.1f}%, "
                    f"5-seed mean {multiseed['mean_perm_acc']*100:.1f}%")
    plt.colorbar(im, ax=ax[0], fraction=0.046)

    keys = ["bcm_unnorm_raw", "bcm_norm_raw", "bcm_norm_zeromean", "bcm_8bit_slm",
            "bcm_noise_0.2", "bcm_noise_0.5", "insitu_adjoint_supervised", "digital_backprop_supervised"]
    labs = ["Unnorm\nraw", "Norm\nraw", "Norm\nzero-mean", "8-bit\nSLM",
            "Noise\n0.2", "Noise\n0.5", "In-situ\nsupervised", "Digital\nbackprop"]
    vals = [runs[k]["unsupervised_perm_acc"] * 100 for k in keys]
    cols = ["#8a8f98", "#5b7fb8", "#2f63c9", "#1f8f5c", "#d4793b", "#c9602f", "#222222", "#555555"]
    ax[1].bar(range(len(keys)), vals, color=cols)
    ax[1].axhline(25.0, color="gray", ls=":", lw=0.8)
    ax[1].set_xticks(range(len(keys))); ax[1].set_xticklabels(labs, fontsize=6.5)
    ax[1].set_ylabel("test accuracy (best det-class map) [%]"); ax[1].set_ylim(0, 108)
    ax[1].set_title("In-situ optical BCM vs supervised")

    _, h_main = models["bcm_norm_zeromean"]
    ax[2].plot(h_main["step"], h_main["theta_mean"], "o-", color="#c9602f", lw=1.6, ms=3, label="sliding threshold θ")
    ax[2].plot(h_main["step"], h_main["y_std"], "s-", color="#2f63c9", lw=1.6, ms=3, label="detector share std")
    ax[2].set_xlabel("in-situ optical update step"); ax[2].set_ylabel("value")
    ax[2].set_title(f"BCM dynamics (adjoint err {adj_check['rel_l2_err']:.1e})")
    ax[2].legend(fontsize=7.5)

    fig.suptitle("In-Situ Optical BCM Learning (e = -2 Im(t·a·q), 4 traffic signs, no autograd)", fontsize=9.5)
    fig.tight_layout()
    savefig(fig, "d1_bcm")

    metrics = {
        "task": f"unsupervised 4-class traffic-sign selectivity ({cls_names})",
        "optics": o.to_dict(),
        "adjoint_verification_vs_autograd": adj_check,
        "runs": runs,
        "multiseed_bcm_norm_zeromean": multiseed,
        "total_seconds": round(time.time() - t0, 1),
    }
    save_metrics("d1_bcm", metrics)
    print(f"[d1_bcm] done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
