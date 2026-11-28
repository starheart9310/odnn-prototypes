"""Demo 2 - an optical linear autoencoder does PCA-style encoding / decoding.

    image (amplitude) -> 2 phase masks (encoder) -> opaque bottleneck screen with a k-pixel
    window -> 2 phase masks (decoder) -> output plane -> balanced homodyne Re{u e^{-i theta}}
    -> electronic gain (+ optional electronic bias) -> 2x2 binning -> 32x32 reconstruction.

A linear autoencoder trained on MSE spans the PCA subspace (Baldi & Hornik 1989). Each
bottleneck pixel carries one complex amplitude (2 real numbers), so with homodyne readout the
end-to-end map is real-linear with rank <= 2k: we compare against PCA with k and 2k components.

Centering: the optics is linear with no bias. Variant "plain" (pure optics) is compared with
*uncentred* PCA (truncated SVD of the raw data = optimal rank-r linear map without bias).
Hyper-parameters (4f-lens initialisation of the masks, Adam lr 0.1, batch 64) were picked on a
separate validation split (seed 3, `--explore`); the test split (seed 2) is only used for reporting.

Variant "bias" adds a learnable electronic bias image after detection (affine map) and is
compared with ordinary mean-centred PCA (= optimal rank-r affine map).
"""
import math
import sys
import time

from common import *  # noqa: F401,F403
import torch.nn as nn
import torch.nn.functional as F
from odnn import Optics, DiffractiveNet, upsample, wrap_phase, signs

torch.set_num_threads(8)


# ----------------------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------------------
def window_mask(n: int, s: int) -> torch.Tensor:
    m = torch.zeros(n, n)
    a = n // 2 - s // 2
    m[a:a + s, a:a + s] = 1
    return m


class OpticalAE(nn.Module):
    def __init__(self, o: Optics, side: int, readout: str = "homodyne", bias: bool = False,
                 init: str = "4f", seed: int = 0, layers: int = 2):
        super().__init__()
        self.o, self.readout, self.side = o, readout, side
        self.enc = DiffractiveNet(o, layers, init=init, seed=seed)
        self.dec = DiffractiveNet(o, layers, init=init, seed=seed + 100)
        self.register_buffer("bmask", window_mask(o.n, side))
        self.theta = nn.Parameter(torch.zeros(()))
        self.log_gain = nn.Parameter(torch.zeros(()))
        self.bias = nn.Parameter(torch.zeros(32, 32)) if bias else None

    @property
    def k(self) -> int:
        return int(self.bmask.sum())

    def bottleneck(self, x):
        """complex field just behind the bottleneck screen, (B, n, n)"""
        return self.enc(upsample(x, self.o.n)) * self.bmask

    def code(self, x):
        """2k real numbers per image: Re and Im of the k transmitted bottleneck pixels."""
        c = self.bottleneck(x)[:, self.bmask > 0]
        return torch.cat([c.real, c.imag], -1)

    def detect(self, v):
        if self.readout == "homodyne":
            y = (v * torch.exp(-1j * self.theta)).real
        else:  # intensity only, no reference beam
            y = v.abs() ** 2
        return F.avg_pool2d(y[:, None], 2)[:, 0]            # 64x64 detector -> 32x32 image

    def forward(self, x, return_field=False):
        v = self.dec(self.bottleneck(x))
        y = torch.exp(self.log_gain) * self.detect(v)
        if self.bias is not None:
            y = y + self.bias
        return (y, v) if return_field else y


def quantise8(p):
    return torch.round(torch.remainder(p, 2 * math.pi) / (2 * math.pi) * 256) / 256 * 2 * math.pi


def train(model, xtr, steps, lr=0.1, batch=64, seed=0, log=250):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():  # closed-form initial gain (and bias) so training starts at a sane scale
        xb = xtr[:256]
        model.log_gain.zero_()
        t = xb
        if model.bias is not None:
            model.bias.copy_(xtr.mean(0))
            t = xb - model.bias
        y = model(xb) - (model.bias if model.bias is not None else 0)
        c = float((y * t).sum()) / float((y * y).sum())
        if c < 0 and model.readout == "homodyne":
            model.theta.fill_(math.pi)  # flip the reference instead of a negative gain
        model.log_gain.fill_(math.log(abs(c) + 1e-12))
    fast = [model.theta, model.log_gain] + ([model.bias] if model.bias is not None else [])
    opt = torch.optim.Adam([{"params": [model.enc.phase, model.dec.phase], "lr": lr},
                            {"params": fast, "lr": 0.02}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for it in range(steps):
        idx = torch.randint(0, len(xtr), (batch,), generator=g)
        loss = F.mse_loss(model(xtr[idx]), xtr[idx])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if log and (it % log == 0 or it == steps - 1):
            print(f"    step {it:4d}  mse {loss.item():.5f}", flush=True)
    return model


@torch.no_grad()
def predict(model, x, bs=500):
    return torch.cat([model(x[i:i + bs]) for i in range(0, len(x), bs)])


def mse(a, b):
    return float(((a - b) ** 2).mean())


# ----------------------------------------------------------------------------------------
# PCA references
# ----------------------------------------------------------------------------------------
class PCA:
    def __init__(self, xtr, centred):
        X = xtr.reshape(len(xtr), -1).double()
        self.mu = X.mean(0) if centred else torch.zeros(X.shape[1], dtype=X.dtype)
        _, s, vt = torch.linalg.svd(X - self.mu, full_matrices=False)
        self.v = vt
        self.s = s

    def recon(self, x, r):
        X = x.reshape(len(x), -1).double() - self.mu
        v = self.v[:r]
        return ((X @ v.T) @ v + self.mu).float().reshape(x.shape)


def lstsq_decoder(ztr, xtr, zte, affine):
    """best linear (or affine) decoder from code z to image, fit on train, applied to test."""
    def aug(z):
        z = z.double()
        return torch.cat([z, torch.ones(len(z), 1, dtype=z.dtype)], 1) if affine else z
    A = aug(ztr)
    B = xtr.reshape(len(xtr), -1).double()
    w = torch.linalg.lstsq(A, B, driver="gelsd").solution
    return (aug(zte) @ w).float().reshape(len(zte), *xtr.shape[1:])


@torch.no_grad()
def effective_matrix(model):
    """Probe the trained (homodyne) system with the 1024 one-pixel images -> real W (1024, 1024).
    Bias is removed so W is the linear part: model(x) = W x (+ bias)."""
    eye = torch.eye(1024).reshape(1024, 32, 32)
    y = predict(model, eye, bs=256)
    if model.bias is not None:
        y = y - model.bias
    return y.reshape(1024, 1024).T.double()           # column i = response to pixel i


def evaluate(model, xtr, xte, pca, energy_te, var_te, linear=True):
    """all metrics for one trained model"""
    m = {}
    yte, ytr = predict(model, xte), predict(model, xtr)
    m["test_mse"], m["train_mse"] = mse(yte, xte), mse(ytr, xtr)
    sse = float(((yte - xte) ** 2).sum())
    m["test_explained_variance"] = 1 - sse / var_te          # vs mean-centred total variance
    m["test_energy_captured"] = 1 - sse / energy_te          # vs raw (uncentred) energy
    with torch.no_grad():
        _, v = model(xte[:500], return_field=True)
        xin = upsample(xte[:500], model.o.n).pow(2).sum((-1, -2))
        b = model.bottleneck(xte[:500]).abs().pow(2).sum((-1, -2))
        m["optical_efficiency_output"] = float((v.abs().pow(2).sum((-1, -2)) / xin).mean())
        m["bottleneck_transmission"] = float((b / xin).mean())
        # 8-bit phase quantisation of all four masks
        full = (model.enc.phase.data.clone(), model.dec.phase.data.clone())
        model.enc.phase.data, model.dec.phase.data = quantise8(full[0]), quantise8(full[1])
        m["test_mse_8bit_phase"] = mse(predict(model, xte), xte)
        model.enc.phase.data, model.dec.phase.data = full
    # subspace quality: best linear/affine decoder from the 2k-dim optical code
    affine = model.bias is not None
    ztr = torch.cat([model.code(xtr[i:i + 500]) for i in range(0, len(xtr), 500)]).detach()
    zte = model.code(xte).detach()
    xb = lstsq_decoder(ztr, xtr, zte, affine)
    ref = pca.recon(xte, 2 * model.k)
    m["test_mse_best_decoder_from_code"] = mse(xb, xte)
    tot = var_te if affine else energy_te
    cap_code = 1 - float(((xb - xte) ** 2).sum()) / tot
    cap_pca = 1 - float(((ref - xte) ** 2).sum()) / tot
    cap_odnn = 1 - sse / tot
    m["subspace_quality_code"] = cap_code / cap_pca  # (captured by best decoder from code)/(PCA-2k optimum)
    m["subspace_quality_odnn"] = cap_odnn / cap_pca  # same for the ODNN's own optical decoder
    # the same two ratios measured in mean-centred variance (stricter: removes the big DC term)
    ev = lambda e: 1 - float(((e - xte) ** 2).sum()) / var_te
    m["subspace_quality_code_variance"] = ev(xb) / ev(ref)
    m["subspace_quality_odnn_variance"] = (1 - sse / var_te) / ev(ref)
    if linear:
        W = effective_matrix(model)
        X = xte[:200].reshape(200, -1).double()
        lin = (X @ W.T).float().reshape(200, 32, 32) + (model.bias if affine else 0)
        m["probe_consistency_max_abs_err"] = float((lin - predict(model, xte[:200])).abs().max())
        s = torch.linalg.svdvals(W)
        s = s / s[0]
        m["W_singular_values_rel"] = [float(f"{v:.3g}") for v in s[:2 * model.k + 6]]
        m["W_numerical_rank_1e-3"] = int((s > 1e-3).sum())
        m["W_numerical_rank_1e-5"] = int((s > 1e-5).sum())
        # overlap of W's column space (top 2k) with the PCA-2k subspace: 1 = identical subspaces
        u = torch.linalg.svd(W)[0][:, :2 * model.k]
        m["subspace_overlap_with_pca2k"] = float((u.T @ pca.v[:2 * model.k].T).pow(2).sum() / (2 * model.k))
    return m


# ----------------------------------------------------------------------------------------
def main(steps=1000, variant_steps=500, sweep_steps=400, seed=0, explore=False):
    t0 = time.time()
    seed_all(seed)
    o = Optics()
    xtr = torch.from_numpy(signs.make_signs(600, seed=1)[0])
    xte = torch.from_numpy(signs.make_signs(100, seed=2)[0])
    if explore:  # hyper-parameter exploration only ever sees a validation split
        xte = torch.from_numpy(signs.make_signs(50, seed=3)[0])
    pca_u, pca_c = PCA(xtr, centred=False), PCA(xtr, centred=True)
    energy_te = float((xte ** 2).sum())
    var_te = float(((xte - xtr.mean(0)) ** 2).sum())

    def pca_metrics(pca, r, x, tot):
        e = pca.recon(x, r)
        return mse(e, x), 1 - float(((e - x) ** 2).sum()) / tot

    ks = [1, 2, 4, 8, 9, 16, 18, 25, 32, 36, 50, 64, 72, 100, 128]
    pca_table = {}
    for name, pca in (("uncentred", pca_u), ("centred", pca_c)):
        rows = {}
        for r in ks:
            te, ev = pca_metrics(pca, r, xte, var_te)
            tr, _ = pca_metrics(pca, r, xtr, 1)
            rows[r] = {"test_mse": te, "train_mse": tr, "test_explained_variance": ev,
                       "test_energy_captured": 1 - te * xte.numel() / energy_te}
        tm = [rows[r]["test_mse"] for r in ks]
        assert all(a >= b - 1e-9 for a, b in zip(tm, tm[1:])), f"{name} PCA not monotone"
        pca_table[name] = rows
    print("PCA test MSE (uncentred):", {r: round(v["test_mse"], 5) for r, v in pca_table["uncentred"].items()})
    print("PCA test MSE (centred):  ", {r: round(v["test_mse"], 5) for r, v in pca_table["centred"].items()})

    results = {}
    models = {}

    def run(tag, side, readout, bias, n_steps, linear=True):
        print(f"[{tag}] side={side} k={side * side} readout={readout} bias={bias} steps={n_steps}", flush=True)
        t = time.time()
        torch.manual_seed(seed)
        m = OpticalAE(o, side, readout, bias, seed=seed)
        train(m, xtr, n_steps, seed=seed)
        pca = pca_c if bias else pca_u
        r = evaluate(m, xtr, xte, pca, energy_te, var_te, linear=linear)
        k = side * side
        r.update(k=k, readout=readout, electronic_bias=bias, steps=n_steps,
                 pca_reference="centred" if bias else "uncentred",
                 pca_k_test_mse=mse(pca.recon(xte, k), xte), pca_2k_test_mse=mse(pca.recon(xte, 2 * k), xte),
                 pca_k_train_mse=mse(pca.recon(xtr, k), xtr), pca_2k_train_mse=mse(pca.recon(xtr, 2 * k), xtr),
                 theta=m.theta.item(), gain=m.log_gain.exp().item(), train_seconds=round(time.time() - t, 1))
        tot = var_te
        r["pca_k_test_explained_variance"] = 1 - r["pca_k_test_mse"] * xte.numel() / tot
        r["pca_2k_test_explained_variance"] = 1 - r["pca_2k_test_mse"] * xte.numel() / tot
        # sanity: a rank-2k system cannot beat the rank-2k optimum on the data it was fit to
        r["train_mse_minus_pca2k_train_mse"] = r["train_mse"] - r["pca_2k_train_mse"]
        print("   ", {a: (round(b, 5) if isinstance(b, float) else b) for a, b in r.items()
                      if a != "W_singular_values_rel"}, flush=True)
        results[tag], models[tag] = r, m
        return m

    main_model = run("homodyne_k16", 4, "homodyne", False, steps)
    run("homodyne_bias_k16", 4, "homodyne", True, variant_steps)
    run("intensity_k16", 4, "intensity", False, variant_steps, linear=False)
    for side in (2, 3, 6):
        run(f"homodyne_k{side * side}", side, "homodyne", False, sweep_steps)

    # ---------------------------------------------------------------- figure
    mm = main_model
    rows = [0, 5, 7, 12, 21, 33]
    xs = xte[rows]
    with torch.no_grad():
        rec = mm(xs)
        rec_i = models["intensity_k16"](xs)
        bott = mm.bottleneck(xs).abs() ** 2
    pk, p2k = pca_u.recon(xs, 16), pca_u.recon(xs, 32)
    cols = [("original", xs), ("ODNN homodyne (k=16)", rec), ("uncentred PCA-16", pk),
            ("uncentred PCA-32", p2k), ("ODNN intensity (k=16)", rec_i)]
    fig = plt.figure(figsize=(13, 1.75 * len(rows) + 0.4))
    gs = fig.add_gridspec(len(rows), 8, width_ratios=[1] * 6 + [0.2, 2.6])
    for r in range(len(rows)):
        for c, (name, im) in enumerate(cols):
            a = fig.add_subplot(gs[r, c])
            a.imshow(im[r].clamp(0, 1), cmap="gray", vmin=0, vmax=1)
            a.set_xticks([]); a.set_yticks([])
            if r == 0:
                a.set_title(name, fontsize=8)
            if c > 0:
                a.set_xlabel(f"mse {mse(im[r], xs[r]):.4f}", fontsize=7)
        a = fig.add_subplot(gs[r, 5])
        a.imshow(bott[r, 26:38, 26:38], cmap="inferno")
        a.set_xticks([]); a.set_yticks([])
        if r == 0:
            a.set_title("bottleneck |u|^2\n(central 12x12 px)", fontsize=8)
    a = fig.add_subplot(gs[: len(rows) // 2, 7])
    kk = [results[f"homodyne_k{s * s}"]["k"] for s in (2, 3, 4, 6)]
    od = [results[f"homodyne_k{s * s}"]["test_mse"] for s in (2, 3, 4, 6)]
    bd = [results[f"homodyne_k{s * s}"]["test_mse_best_decoder_from_code"] for s in (2, 3, 4, 6)]
    kr = [r for r in ks if r <= 128]
    a.plot(kr, [pca_table["uncentred"][r]["test_mse"] for r in kr], "k-", label="uncentred PCA, r = k")
    a.plot(kk, [pca_table["uncentred"][2 * k]["test_mse"] for k in kk], "k--", label="uncentred PCA, r = 2k")
    a.plot(kk, od, "o-", color="#3b6fd4", label="ODNN homodyne")
    a.plot(kk, bd, "s:", color="#d4793b", label="best linear decoder from ODNN code")
    a.set_yscale("log"); a.set_xscale("log"); a.set_xlabel("bottleneck pixels k"); a.set_ylabel("test MSE")
    a.set_xlim(1.5, 80)
    a.set_xticks([2, 4, 9, 16, 36, 64]); a.set_xticklabels(["2", "4", "9", "16", "36", "64"])
    a.minorticks_off()
    a.text(0.02, 0.02, f"ODNN k=16: {steps} steps; k=4, 9, 36: {sweep_steps} steps", transform=a.transAxes, fontsize=6.5)
    a.legend(fontsize=7); a.set_title("MSE vs bottleneck size", fontsize=9)
    a = fig.add_subplot(gs[len(rows) // 2 + 1:, 7])
    sv = results["homodyne_k16"]["W_singular_values_rel"]
    a.semilogy(range(1, len(sv) + 1), sv, "o-", ms=3, color="#3b6fd4")
    a.axvline(32.5, color="gray", ls="--", lw=0.8)
    a.text(33, sv[0] * 0.3, "2k = 32", fontsize=7, color="gray")
    a.set_xlabel("index"); a.set_ylabel("singular value / max")
    a.set_title("spectrum of effective real matrix W (k=16)", fontsize=9)
    R = results["homodyne_k16"]
    fig.suptitle(f"Optical linear autoencoder (2 + 2 phase masks, k = 16 bottleneck pixels, homodyne readout): "
                 f"test MSE {R['test_mse']:.4f} vs PCA-16 {R['pca_k_test_mse']:.4f} / PCA-32 {R['pca_2k_test_mse']:.4f}",
                 fontsize=10)
    if not explore:
        savefig(fig, "d2_pca")
    else:
        plt.close(fig)

    metrics = {"architecture": "input amplitude 32x32 -> nearest upsample 64x64 -> [z, mask1, z, mask2, z] -> "
                               "bottleneck screen (central sxs window open) -> [z, mask3, z, mask4, z] -> "
                               "homodyne Re{u e^{-i theta}} (or |u|^2) per 16um pixel -> gain -> 2x2 binning -> 32x32",
               "optics": o.to_dict(), "n_train": len(xtr), "n_test": len(xte),
               "test_split": "validation (seed 3)" if explore else "test (seed 2)",
               "pca": {n: {str(r): v for r, v in t.items()} for n, t in pca_table.items()},
               "runs": results, "total_seconds": round(time.time() - t0, 1)}
    if explore:
        print(json.dumps({k: {a: b for a, b in v.items() if a != "W_singular_values_rel"} for k, v in results.items()}, indent=1))
        return
    save_metrics("d2_pca", metrics)

    idx = torch.arange(20)
    save_export("pca", {
        "optics": o.to_dict(), "k": mm.k, "readout": "homodyne",
        "encoder_phase": arr(wrap_phase(mm.enc.phase)), "decoder_phase": arr(wrap_phase(mm.dec.phase)),
        "bottleneck_mask": arr(mm.bmask, "u1"), "theta": mm.theta.item(), "gain": mm.log_gain.exp().item(),
        "detector_binning": 2, "images": arr((xte[idx] * 255).round(), "u1"),
        "odnn_recon": arr((predict(mm, xte[idx]).clamp(0, 1) * 255).round(), "u1"),
        "pca_k_recon": arr((pca_u.recon(xte[idx], mm.k).clamp(0, 1) * 255).round(), "u1"),
        "pca_2k_recon": arr((pca_u.recon(xte[idx], 2 * mm.k).clamp(0, 1) * 255).round(), "u1"),
        "pca_kind": "uncentred (no mean subtraction, matches bias-free optics)",
        "metrics": {a: R[a] for a in ("test_mse", "pca_k_test_mse", "pca_2k_test_mse", "test_mse_8bit_phase",
                                      "optical_efficiency_output", "subspace_quality_code")}})
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main(explore="--explore" in sys.argv)
