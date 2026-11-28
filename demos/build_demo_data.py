"""Pack all four Neurophysics ODNN primitives into demo/data.js and demo/parity.json.

Primitives:
  1. cable    — 2D passive neural cable equation V - lambda_m^2 lap(V) = I_inj (4f optical stack)
  2. wta      — Cortical lateral inhibition & Winner-Takes-All (homodyne vs intensity-only)
  3. hopfield — Optical Hopfield associative memory on 6 canonical 8x8 bipolar attractors (L=3 vs L=1)
  4. bcm      — V1 orientation selectivity via in-situ phase-conjugate optical BCM (oriented Gabor gratings)

All phase masks are stored as 8-bit SLM levels (0..255). Every exported model has exact PyTorch
reference outputs written to demo/parity.json and checked by `node demo/parity_test.js`.
"""
from __future__ import annotations

import math
from common import *  # noqa: F401,F403

from odnn import Optics, DiffractiveNet, upsample, region_energy
import d5_operator as d5
import neuro_bcm_v1 as nbcm

DEMO = ROOT / "demo"
DEMO.mkdir(exist_ok=True)


def unpack(a: dict) -> np.ndarray:
    return np.frombuffer(base64.b64decode(a["b64"]), dtype="<" + a["dtype"]).reshape(a["shape"]).copy()


def b64(a, dtype: str) -> str:
    return base64.b64encode(np.ascontiguousarray(np.asarray(a).astype("<" + dtype)).tobytes()).decode()


def q8(phase: np.ndarray) -> np.ndarray:
    """Radians -> 8-bit SLM level index (0..255)."""
    return (np.round(np.mod(phase, 2 * np.pi) / (2 * np.pi) * 256) % 256).astype(np.uint8)


def net_from_levels(o: Optics, lv: np.ndarray) -> DiffractiveNet:
    net = DiffractiveNet(o, len(lv), init="zeros")
    with torch.no_grad():
        net.phase.copy_(torch.from_numpy(lv.astype(np.float32)) / 256.0 * 2 * math.pi)
    return net


def make_cable_presets(n: int = 64) -> tuple[np.ndarray, list[dict]]:
    """Build 5 neurophysics-native 2D synaptic current injection presets on the 64x64 neural sheet."""
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    cx = cy = n / 2.0
    r2 = (xx - cx) ** 2 + (yy - cy) ** 2
    win = d5.WIN.numpy()

    presets = []
    meta = []

    # 1. Single excitatory synapse (delta impulse -> Green's function K_0(r/lambda_m))
    f0 = np.zeros((n, n), dtype=np.float32)
    f0[n // 2, n // 2] = 1.0
    presets.append(f0)
    meta.append({"key": "impulse", "en": "Single synapse (δ)", "zh": "單一興奮性突觸（δ）"})

    # 2. Excitatory-inhibitory synaptic dipole
    f1 = (np.exp(-((xx - (cx - 8)) ** 2 + (yy - cy) ** 2) / (2 * 2.2**2))
          - np.exp(-((xx - (cx + 8)) ** 2 + (yy - cy) ** 2) / (2 * 2.2**2)))
    presets.append((f1 * win).astype(np.float32))
    meta.append({"key": "dipole", "en": "E–I dipole", "zh": "興奮–抑制偶極"})

    # 3. Center-surround receptive drive (on-center / off-surround ring)
    f2 = np.exp(-r2 / (2 * 3.5**2)) - 0.45 * np.exp(-r2 / (2 * 8.5**2))
    presets.append((f2 * win).astype(np.float32))
    meta.append({"key": "surround", "en": "Center–surround", "zh": "中心–周邊環形"})

    # 4. Smooth cortical drive (low-k GRF, kc=0.6)
    f3 = d5.grf(1, 0.6, seed=21)[0].numpy().astype(np.float32)
    presets.append(f3)
    meta.append({"key": "smooth", "en": "Smooth cortical input", "zh": "平滑皮層輸入"})

    # 5. Broadband noisy synaptic background (kc=2.4)
    f4 = d5.grf(1, 2.4, seed=22)[0].numpy().astype(np.float32)
    presets.append(f4)
    meta.append({"key": "rough", "en": "Noisy synaptic drive", "zh": "高頻雜訊驅動"})

    arr_f = np.stack(presets, axis=0)
    return arr_f, meta


def main():
    op = json.loads((EXPORT / "operator.json").read_text())
    wta = json.loads((EXPORT / "wta.json").read_text())
    hop = json.loads((EXPORT / "neuro_hopfield.json").read_text())
    bcm = json.loads((EXPORT / "neuro_bcm_v1.json").read_text())
    ring = json.loads((EXPORT / "neuro_ring.json").read_text())

    o = Optics(**op["optics"])
    out = {"optics": op["optics"]}
    parity = {}

    # ------------------------------------------------------------------ 1. 2D Neural Cable Equation
    cable_order = ["ritz_broad", "data_broad", "data"]
    cable_labels = {
        "ritz_broad": {"en": "Variational energy (label-free Ritz)", "zh": "變分能量訓練（無標籤 Ritz）"},
        "data_broad": {"en": "Broadband supervised", "zh": "寬頻監督訓練"},
        "data": {"en": "Narrowband supervised (fails on impulses)", "zh": "窄頻監督（脈衝失真）"},
    }
    f_arr, f_meta = make_cable_presets(o.n)
    scale = np.abs(f_arr).reshape(len(f_arr), -1).max(1)
    fq = np.round(f_arr / scale[:, None, None] * 32767).astype(np.int16)
    fr = torch.from_numpy(fq.astype(np.float32) / 32767.0 * scale[:, None, None].astype(np.float32))

    cable_models = {}
    parity["cable_rel_l2"] = {}
    for key in cable_order:
        m = op["models"][key]
        lv = q8(unpack(m["phase"]))
        cable_models[key] = {
            "en": cable_labels[key]["en"],
            "zh": cable_labels[key]["zh"],
            "phase": b64(lv, "u1"),
            "layers": int(lv.shape[0]),
            "theta": float(m["theta"]),
            "gain": float(m["gain"]),
            "label_free": bool(m["mode"] != "data"),
            "test_rel_l2": float(m["test_rel_l2"]),
        }
        with torch.no_grad():
            u = net_from_levels(o, lv)(fr.to(torch.complex64))
            yy = (torch.flip(u, (-1, -2)) * np.exp(-1j * m["theta"])).real * m["gain"]
            parity["cable_rel_l2"][key] = d5.rel(yy, d5.solve(fr)).tolist()

    met_op = json.loads((RESULTS / "d5_operator.json").read_text())
    out["cable"] = {
        "kappa": float(op["kappa"]),
        "lambda_m": float(math.sqrt(op["kappa"])),
        "order": cable_order,
        "models": cable_models,
        "inputs": b64(fq, "i2"),
        "scales": scale.tolist(),
        "presets": f_meta,
        "kc_sweep": met_op["broadband"]["kc_sweep"],
        "err_vs_kc": {
            k_: [met_op["runs"][op["models"][k_]["name"]]["rel_l2_vs_kc"][str(c)]
                 for c in met_op["broadband"]["kc_sweep"]]
            for k_ in cable_order
        },
    }

    # ------------------------------------------------------------------ 2. WTA Lateral Inhibition
    lv_wta = q8(unpack(wta["phase"]))
    regs_wta = unpack(wta["regions"])
    boxes_wta = []
    for r in regs_wta:
        ys, xs = np.nonzero(r)
        boxes_wta.append([int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1)])
    presets_wta = unpack(wta["presets"])
    margin_labels = [
        {"en": "1% margin", "zh": "1% 差距"},
        {"en": "2% margin", "zh": "2% 差距"},
        {"en": "5% margin", "zh": "5% 差距"},
        {"en": "10% margin", "zh": "10% 差距"},
        {"en": "20% margin", "zh": "20% 差距"},
    ]
    n_p = len(presets_wta)
    out["wta"] = {
        "phase": b64(lv_wta, "u1"),
        "layers": int(wta["layers"]),
        "k": int(wta["k"]),
        "beta": float(wta["beta"]),
        "theta": float(wta["theta"]),
        "fidelity": float(wta["fidelity"]),
        "boxes": boxes_wta,
        "presets": presets_wta.tolist(),
        "preset_winners": wta["preset_winners"],
        "preset_labels": margin_labels[:n_p] if n_p <= len(margin_labels) else [
            {"en": s, "zh": s} for s in wta["preset_names"]
        ],
    }
    with torch.no_grad():
        net_w = net_from_levels(o, lv_wta)
        reg_t = torch.from_numpy(regs_wta.astype(np.float32))
        norm = reg_t.flatten(1).pow(2).sum(1)
        x_p = torch.from_numpy(presets_wta.astype(np.float32))
        u_in = torch.einsum("bk,kxy->bxy", x_p, reg_t).to(torch.complex64)
        u_out = net_w(u_in)
        proj = torch.einsum("bxy,kxy->bk", u_out, reg_t.to(torch.complex64)) / norm
        z = (proj * np.exp(-1j * wta["theta"])).real
        parity["wta_step1_homodyne"] = z.tolist()

    # ------------------------------------------------------------------ 3. Optical Hopfield Memory
    pats = unpack(hop["patterns"])  # (P, m, m) int8
    m_hop = int(hop["m"])
    w_pinv = unpack(hop["w_pinv"])  # (N, N) float32
    w_hebb = unpack(hop["w_hebb"])  # (N, N) float32

    hop_models = {}
    parity["hopfield_step1_field"] = {}
    for mk in ("L3", "L1"):
        hm = hop["models"][mk]
        lv_h = q8(unpack(hm["phase"]))
        hop_models[mk] = {
            "layers": int(hm["layers"]),
            "phase": b64(lv_h, "u1"),
            "t_eff": b64(unpack(hm["t_eff"]), "f4"),
            "theta": float(hm["theta"]),
            "fidelity": float(hm["fidelity"]),
            "optical_efficiency": float(hm["optical_efficiency"]),
        }
        with torch.no_grad():
            net_h = net_from_levels(o, lv_h)
            p_t = torch.from_numpy(pats.astype(np.float32))
            u_in = upsample(p_t, o.n).to(torch.complex64)
            u_out = net_h(u_in)
            y64 = (u_out * np.exp(-1j * hm["theta"])).real
            blk = o.n // m_hop
            h_blk = torch.nn.functional.avg_pool2d(y64[:, None], blk)[:, 0]
            parity["hopfield_step1_field"][mk] = h_blk.reshape(len(pats), -1).tolist()

    out["hopfield"] = {
        "m": m_hop,
        "p": int(hop["p"]),
        "keys": hop["keys"],
        "names_en": hop["names_en"],
        "names_zh": hop["names_zh"],
        "patterns": b64(pats, "i1"),
        "w_pinv": b64(w_pinv, "f4"),
        "w_hebb": b64(w_hebb, "f4"),
        "models": hop_models,
        "recall_vs_flips": hop["recall_vs_flips"],
        "mean_abs_corr": float(hop["mean_abs_corr"]),
    }

    # ------------------------------------------------------------------ 4. V1 Optical BCM Plasticity
    bcm_ckpts = {}
    for step_k, ph_packed in bcm["checkpoints"].items():
        bcm_ckpts[step_k] = b64(q8(unpack(ph_packed)), "u1")
    lv_bcm_final = q8(unpack(bcm["checkpoints"]["500"]))
    lv_bcm_raw = q8(unpack(bcm["collapsed_phase"]))

    # Parity check on 4 canonical noise-free gratings (0, 45, 90, 135 deg, phase=0.3 rad)
    regs_bcm = torch.zeros(bcm["k"], o.n, o.n)
    for idx_r, (x0, y0, s) in enumerate(bcm["boxes"]):
        regs_bcm[idx_r, y0:y0 + s, x0:x0 + s] = 1.0
    ang_test = torch.tensor(bcm["orientations_deg"], dtype=torch.float32)
    ph_test = torch.full((bcm["k"],), 0.3, dtype=torch.float32)
    g_test = nbcm.make_gabor(o.n, ang_test, ph_test, freq=bcm["freq"], sigma=bcm["sigma"], noise=0.0)
    with torch.no_grad():
        net_bcm_final = net_from_levels(o, lv_bcm_final)
        u_bcm = net_bcm_final(g_test.to(torch.complex64))
        e_bcm = region_energy(u_bcm, regs_bcm)
        e_raw = region_energy(net_from_levels(o, lv_bcm_raw)(g_test.to(torch.complex64)), regs_bcm)
        parity["bcm_final_energy"] = e_bcm.tolist()
        parity["bcm_collapsed_energy"] = e_raw.tolist()
        # Optical phase-conjugate adjoint parity check on grating 0 (0 deg) targeting detector 2
        alpha0 = torch.tensor([[0.0, 0.0, 1.0, 0.0]])
        g_out0 = torch.einsum("bk,kxy,bxy->bxy", alpha0, regs_bcm, u_bcm[:1])
        grad_opt0 = nbcm.insitu_optical_eligibility(net_bcm_final, g_test[:1].to(torch.complex64), g_out0)
        # Sample 16 stride points across layer 1 for crisp parity verification
        parity["bcm_adjoint_sample"] = grad_opt0[1].flatten()[::257].tolist()

    # ------------------------------------------------------------------ 5. Continuous Ring Attractor
    lv_ring = q8(unpack(ring["phase"]))
    regs_ring = torch.zeros(ring["k"], o.n, o.n)
    for idx_r, (x0, y0, s) in enumerate(ring["boxes"]):
        regs_ring[idx_r, y0:y0 + s, x0:x0 + s] = 1.0
    ang_r = torch.arange(ring["k"], dtype=torch.float32) * (360.0 / ring["k"])
    diff_r = ((ang_r - 45.0 + 180.0) % 360.0) - 180.0
    r_probe = torch.exp(-0.5 * (diff_r / 40.0) ** 2)
    r_probe = r_probe / r_probe.sum()
    with torch.no_grad():
        net_r = net_from_levels(o, lv_ring)
        norm_r = regs_ring.flatten(1).pow(2).sum(1)
        u_in_r = torch.einsum("k,kxy->xy", r_probe, regs_ring).unsqueeze(0).to(torch.complex64)
        u_out_r = net_r(u_in_r)
        proj_r = torch.einsum("bxy,kxy->bk", u_out_r, regs_ring.to(torch.complex64)) / norm_r
        h_r = (proj_r * np.exp(-1j * ring["theta"])).real / ring["scale"]
        parity["ring_step1_field"] = h_r[0].tolist()
        parity["ring_probe_init"] = r_probe.tolist()

    out["ring"] = {
        "k": int(ring["k"]),
        "layers": int(ring["layers"]),
        "j0": float(ring["j0"]),
        "j1": float(ring["j1"]),
        "boxes": ring["boxes"],
        "phase": b64(lv_ring, "u1"),
        "theta": float(ring["theta"]),
        "scale": float(ring["scale"]),
        "fidelity": float(ring["fidelity"]),
        "eff_det": float(ring["eff_det"]),
        "drift_8bit": ring["drift_8bit"],
        "drift_2bit": ring["drift_2bit"],
    }

    out["bcm"] = {
        "k": int(bcm["k"]),
        "layers": int(bcm["layers"]),
        "orientations_deg": bcm["orientations_deg"],
        "freq": float(bcm["freq"]),
        "sigma": float(bcm["sigma"]),
        "boxes": bcm["boxes"],
        "adjoint_rel_l2": float(bcm["adjoint_rel_l2"]),
        "checkpoints": bcm_ckpts,
        "checkpoint_steps": sorted(bcm_ckpts.keys(), key=int),
        "collapsed_phase": b64(lv_bcm_raw, "u1"),
        "history_bcm": bcm["history_bcm"],
        "history_raw": bcm["history_raw"],
        "tuning_angles_deg": bcm["tuning_angles_deg"],
        "tuning_bcm8": bcm["tuning_bcm8"],
        "tuning_raw8": bcm["tuning_raw8"],
        "metrics_bcm8": bcm["metrics_bcm8"],
        "metrics_raw": bcm["metrics_raw"],
        "parity_phase_rad": 0.3,
    }

    (DEMO / "data.js").write_text("window.ODNN_DATA = " + json.dumps(out, ensure_ascii=False) + ";\n")
    (DEMO / "parity.json").write_text(json.dumps(parity))
    print("data.js", (DEMO / "data.js").stat().st_size // 1024, "KB")
    for k_, v in parity["cable_rel_l2"].items():
        print("  cable", k_, [round(x, 3) for x in v])
    print("  bcm final parity shares:", [[round(v / sum(row), 3) for v in row] for row in parity["bcm_final_energy"]])


if __name__ == "__main__":
    main()
