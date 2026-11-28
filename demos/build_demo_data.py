"""Pack the trained masks and test samples into demo/data.js for the browser demo.

Reads results/export/{classify,pca,operator}.json (run d0, d2, d5 first). Phases are stored as
8-bit levels (what an SLM would display); the page re-simulates the optics from them.
Also writes demo/parity.json: reference numbers computed here with the same 8-bit masks, which
demo/parity_test.js checks the JavaScript simulator against.
"""
from common import *  # noqa: F401,F403
import math

from odnn import Optics, DiffractiveNet, upsample, region_energy, signs
import d2_pca
import d5_operator as d5

DEMO = ROOT / "demo"
DEMO.mkdir(exist_ok=True)


def unpack(a):
    return np.frombuffer(base64.b64decode(a["b64"]), dtype="<" + a["dtype"]).reshape(a["shape"]).copy()


def b64(a, dtype):
    return base64.b64encode(np.ascontiguousarray(np.asarray(a).astype("<" + dtype)).tobytes()).decode()


def q8(phase):
    """radians -> 8-bit level index (0..255)."""
    return (np.round(np.mod(phase, 2 * np.pi) / (2 * np.pi) * 256) % 256).astype(np.uint8)


def net_from_levels(o, lv):
    net = DiffractiveNet(o, len(lv), init="zeros")
    with torch.no_grad():
        net.phase.copy_(torch.from_numpy(lv.astype(np.float32)) / 256 * 2 * math.pi)
    return net


def main():
    cls, pca, op = (json.loads((EXPORT / f"{n}.json").read_text()) for n in ("classify", "pca", "operator"))
    o = Optics(**cls["optics"])
    out = {"optics": cls["optics"]}
    parity = {}

    # ---- classifier
    lv = q8(unpack(cls["phase"]))
    regions = unpack(cls["regions"])
    boxes = []
    for r in regions:
        ys, xs = np.nonzero(r)
        boxes.append([int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1)])
    samples = unpack(cls["samples"])
    out["classify"] = {"phase": b64(lv, "u1"), "layers": 3, "boxes": boxes, "samples": b64(samples, "u1"),
                       "n_samples": len(samples), "labels": cls["labels"], "classes": cls["classes"],
                       "classes_zh": cls["classes_zh"]}
    with torch.no_grad():
        net = net_from_levels(o, lv)
        x = torch.from_numpy(samples.astype(np.float32) / 255)
        e = region_energy(net(upsample(x, o.n)), torch.from_numpy(regions.astype(np.float32)))
    parity["classify_energy"] = e.tolist()

    # ---- PCA autoencoder
    enc, dec = q8(unpack(pca["encoder_phase"])), q8(unpack(pca["decoder_phase"]))
    bm = unpack(pca["bottleneck_mask"])
    ys, xs = np.nonzero(bm)
    win = [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1)]
    imgs = unpack(pca["images"])
    x = torch.from_numpy(imgs.astype(np.float32) / 255)
    xtr = torch.from_numpy(signs.make_signs(600, seed=1)[0])
    pu = d2_pca.PCA(xtr, centred=False)
    k = pca["k"]
    rk, r2k = pu.recon(x, k), pu.recon(x, 2 * k)
    with torch.no_grad():
        ne, nd = net_from_levels(o, enc), net_from_levels(o, dec)
        v = nd(ne(upsample(x, o.n)) * torch.from_numpy(bm.astype(np.float32)))
        y = (v * np.exp(-1j * pca["theta"])).real
        y = pca["gain"] * torch.nn.functional.avg_pool2d(y[:, None], 2)[:, 0]
    out["pca"] = {"enc": b64(enc, "u1"), "dec": b64(dec, "u1"), "window": win, "k": k, "theta": pca["theta"],
                  "gain": pca["gain"], "images": b64(imgs, "u1"), "n_images": len(imgs),
                  "pca_k": b64((rk.clamp(0, 1) * 255).round(), "u1"),
                  "pca_2k": b64((r2k.clamp(0, 1) * 255).round(), "u1"),
                  "pca_k_mse": [float(((a - b) ** 2).mean()) for a, b in zip(rk, x)],
                  "pca_2k_mse": [float(((a - b) ** 2).mean()) for a, b in zip(r2k, x)],
                  "test_metrics": pca["metrics"]}
    parity["pca_mse"] = [float(((a - b) ** 2).mean()) for a, b in zip(y, x)]
    parity["pca_recon0"] = y[0].flatten().tolist()

    # ---- neural operator
    names = {"data": "窄頻訓練 · 資料", "physics": "窄頻訓練 · PDE 殘差", "data_broad": "寬頻訓練 · 資料",
             "ritz_broad": "寬頻訓練 · Ritz 能量"}
    f = unpack(op["inputs"])
    scale = np.abs(f).reshape(len(f), -1).max(1)
    fq = np.round(f / scale[:, None, None] * 32767).astype(np.int16)
    fr = torch.from_numpy(fq.astype(np.float32) / 32767 * scale[:, None, None].astype(np.float32))
    models = {}
    parity["operator_rel_l2"] = {}
    for key, label in names.items():
        m = op["models"][key]
        lv = q8(unpack(m["phase"]))
        models[key] = {"label": label, "phase": b64(lv, "u1"), "layers": int(lv.shape[0]), "theta": m["theta"],
                       "gain": m["gain"], "label_free": m["mode"] != "data", "test_rel_l2": m["test_rel_l2"]}
        with torch.no_grad():
            u = net_from_levels(o, lv)(fr.to(torch.complex64))
            yy = (torch.flip(u, (-1, -2)) * np.exp(-1j * m["theta"])).real * m["gain"]
            parity["operator_rel_l2"][key] = d5.rel(yy, d5.solve(fr)).tolist()
    met = json.loads((RESULTS / "d5_operator.json").read_text())
    out["operator"] = {"kappa": op["kappa"], "models": models, "order": list(names),
                       "inputs": b64(fq, "i2"), "scales": scale.tolist(), "n_inputs": len(f),
                       "input_names": op["input_names"],
                       "kc_sweep": met["broadband"]["kc_sweep"],
                       "err_vs_kc": {k_: [met["runs"][op["models"][k_]["name"]]["rel_l2_vs_kc"][str(c)]
                                          for c in met["broadband"]["kc_sweep"]] for k_ in names}}

    # ---- Winner-Takes-All (optional if exported)
    wta_path = EXPORT / "wta.json"
    if wta_path.exists():
        wta = json.loads(wta_path.read_text())
        lv = q8(unpack(wta["phase"]))
        regs = unpack(wta["regions"])
        boxes = []
        for r in regs:
            ys, xs = np.nonzero(r)
            boxes.append([int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1)])
        presets = unpack(wta["presets"])
        out["wta"] = {
            "phase": b64(lv, "u1"), "layers": int(wta["layers"]), "k": int(wta["k"]),
            "beta": float(wta["beta"]), "theta": float(wta["theta"]), "fidelity": float(wta["fidelity"]),
            "boxes": boxes, "classes": wta["classes"], "classes_zh": wta["classes_zh"],
            "presets": presets.tolist(), "preset_winners": wta["preset_winners"], "preset_names": wta["preset_names"],
        }
        with torch.no_grad():
            net_w = net_from_levels(o, lv)
            reg_t = torch.from_numpy(regs.astype(np.float32))
            norm = reg_t.flatten(1).pow(2).sum(1)
            x_p = torch.from_numpy(presets.astype(np.float32))
            u_in = torch.einsum("bk,kxy->bxy", x_p, reg_t).to(torch.complex64)
            u_out = net_w(u_in)
            proj = torch.einsum("bxy,kxy->bk", u_out, reg_t.to(torch.complex64)) / norm
            z = (proj * np.exp(-1j * wta["theta"])).real
            parity["wta_step1_homodyne"] = z.tolist()

    # ---- Hopfield Associative Memory (optional if exported)
    hop_path = EXPORT / "hopfield.json"
    if hop_path.exists():
        hop = json.loads(hop_path.read_text())
        lv = q8(unpack(hop["phase"]))
        pats = unpack(hop["patterns"])  # (P, m, m) int8 in {-1, +1}
        m_hop = int(hop["m"])
        out["hopfield"] = {
            "phase": b64(lv, "u1"), "layers": int(hop["layers"]), "m": m_hop, "p": int(hop["p"]),
            "theta": float(hop["theta"]), "fidelity": float(hop["fidelity"]),
            "patterns": b64(pats, "i1"), "classes": hop["classes"], "classes_zh": hop["classes_zh"],
        }
        with torch.no_grad():
            net_h = net_from_levels(o, lv)
            p_t = torch.from_numpy(pats.astype(np.float32))
            u_in = upsample(p_t, o.n).to(torch.complex64)
            u_out = net_h(u_in)
            y64 = (u_out * np.exp(-1j * hop["theta"])).real
            blk = o.n // m_hop
            h_blk = torch.nn.functional.avg_pool2d(y64[:, None], blk)[:, 0]
            parity["hopfield_step1_field"] = h_blk.reshape(len(pats), -1).tolist()

    (DEMO / "data.js").write_text("window.ODNN_DATA = " + json.dumps(out, ensure_ascii=False) + ";\n")
    (DEMO / "parity.json").write_text(json.dumps(parity))
    print("data.js", (DEMO / "data.js").stat().st_size // 1024, "KB")
    print("classifier 8-bit acc on exported samples:",
          float((torch.tensor(parity["classify_energy"]).argmax(-1) == torch.tensor(cls["labels"])).float().mean()))
    print("pca mse (20 imgs) odnn/pca16/pca32:", np.mean(parity["pca_mse"]), np.mean(out["pca"]["pca_k_mse"]),
          np.mean(out["pca"]["pca_2k_mse"]))
    for k_, v in parity["operator_rel_l2"].items():
        print(k_, dict(zip(op["input_names"], np.round(v, 3))))


if __name__ == "__main__":
    main()
