"""Demo 5 - an ODNN as a neural operator for a linear PDE (screened Poisson / implicit heat step).

    u - kappa * laplacian(u) = f   on the 64 x 64 plane,   exact: u_hat = f_hat / (1 + kappa |k|^2)

f (signed, windowed band-limited Gaussian random field) is written as a real amplitude
(0 / pi phase) on the input plane; the output is a balanced-homodyne readout
g * Re{u e^{-i theta}} with learnable reference phase theta and electronic gain g, read
through a flipped camera (a 4f relay images u(-x); flipping the camera image is free).

The same optics is trained two ways:
  (a) data-driven      : MSE against the spectral solution
  (b) physics-informed : label-free PDE residual || y - kappa * lap(y) - f ||^2 (spectral Laplacian)
and from two initialisations: random phases vs. a 4f lens - mask - lens relay.

Training-band study: the runs above see only smooth inputs (GRF k_c = 0.6), and the operator
they learn is wrong outside that band. The "_broad" runs are trained on GRFs whose spectral
width is drawn log-uniformly from [0.3, 6] rad/pixel (smooth ... white), with a third,
label-free loss:
  (c) Ritz energy      : 1/2 <y, (1 - kappa lap) y> - <f, y>   (Deep-Ritz; minimiser = solution)
which weights the error by (1 + kappa k^2) instead of the residual's (1 + kappa k^2)^2.

Error metrics are computed over the full 64 x 64 output plane (and, separately, the central
32 x 32 region). Inputs are windowed to zero at the aperture edge, so the periodic spectral
reference and the zero-padded (non-periodic) optics describe the same problem; this is checked
below against an independent finite-difference / Dirichlet conjugate-gradient solve.
"""
from common import *  # noqa: F401,F403
import math
import time

from odnn import Optics, DiffractiveNet, lens_phase, wrap_phase, signs

N = 64
KAPPA = 4.0             # [pixel^2]
KC_TRAIN = 0.6          # GRF spectral width [rad / pixel]
KC_OOD = 1.2            # out-of-distribution (rougher) GRF
KC_BROAD = (0.3, 6.0)   # broadband training set: k_c log-uniform in this range (6.0 ~ white)
KC_SWEEP = (0.3, 0.6, 1.2, 2.4, 6.0)
TAPER = 12              # window taper width [pixels]

_k = 2 * np.pi * np.fft.fftfreq(N)
_KX, _KY = np.meshgrid(_k, _k, indexing="xy")
K2 = torch.tensor(_KX**2 + _KY**2, dtype=torch.float32)       # spectral -laplacian symbol
HT = 1.0 / (1.0 + KAPPA * K2)                                  # exact transfer function
CENTER = (slice(16, 48), slice(16, 48))


# ------------------------------------------------------------------ problem definition
def window(n=N, taper=TAPER):
    x = np.arange(n) + 0.5
    r = np.clip(np.minimum(x, n - x) / taper, 0, 1)
    w = np.sin(np.pi / 2 * r) ** 2
    return torch.tensor(np.outer(w, w), dtype=torch.float32)


WIN = window()


def grf(m, kc, seed):
    """Windowed band-limited Gaussian random fields, unit RMS, shape (m, N, N)."""
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(m, N, N, generator=g)
    f = torch.fft.ifft2(torch.fft.fft2(w) * torch.exp(-K2 / (2 * kc**2))).real * WIN
    return f / f.pow(2).mean((-1, -2), keepdim=True).sqrt()


def grf_broad(m, seed, lo=KC_BROAD[0], hi=KC_BROAD[1]):
    """Like grf(), but every sample has its own spectral width, log-uniform in [lo, hi]."""
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(m, N, N, generator=g)
    kc = lo * (hi / lo) ** torch.rand(m, 1, 1, generator=g)
    f = torch.fft.ifft2(torch.fft.fft2(w) * torch.exp(-K2 / (2 * kc**2))).real * WIN
    return f / f.pow(2).mean((-1, -2), keepdim=True).sqrt()


def solve(f):
    """Spectral (periodic) solution of u - kappa lap u = f."""
    return torch.fft.ifft2(torch.fft.fft2(f) * HT).real


def lap_spec(u):
    return torch.fft.ifft2(-K2 * torch.fft.fft2(u)).real


def residual(y, f):
    """Strong-form PDE residual with the spectral Laplacian."""
    return y - KAPPA * lap_spec(y) - f


def lap_fd(u, periodic=True):
    if periodic:
        return (torch.roll(u, 1, -1) + torch.roll(u, -1, -1) + torch.roll(u, 1, -2)
                + torch.roll(u, -1, -2) - 4 * u)
    p = torch.nn.functional.pad(u, (1, 1, 1, 1))
    return p[..., 1:-1, 2:] + p[..., 1:-1, :-2] + p[..., 2:, 1:-1] + p[..., :-2, 1:-1] - 4 * u


def cg_fd_dirichlet(f, iters=400):
    """Independent solver: conjugate gradient on (I - kappa lap_FD) u = f, u = 0 outside the plane."""
    f = f.double()
    A = lambda v: v - KAPPA * lap_fd(v, periodic=False)
    x = torch.zeros_like(f); r = f.clone(); p = r.clone(); rs = (r * r).sum((-1, -2), keepdim=True)
    for _ in range(iters):
        Ap = A(p); a = rs / (p * Ap).sum((-1, -2), keepdim=True)
        x = x + a * p; r = r - a * Ap
        rn = (r * r).sum((-1, -2), keepdim=True)
        if float(rn.max()) < 1e-26:
            break
        p = r + rn / rs * p; rs = rn
    return x.float()


def rel(a, b, region=None):
    if region is not None:
        a, b = a[(...,) + region], b[(...,) + region]
    return ((a - b).pow(2).sum((-1, -2)) / b.pow(2).sum((-1, -2))).sqrt()


def nrel(r, b):
    """||r|| / ||b|| per sample."""
    return (r.pow(2).sum((-1, -2)) / b.pow(2).sum((-1, -2))).sqrt()


def verify_reference():
    f = grf(64, KC_TRAIN, 99)
    u = solve(f)
    out = {
        "spectral_residual_rel": float(nrel(residual(u, f), f).mean()),
        "fd_periodic_residual_rel": float(nrel(u - KAPPA * lap_fd(u) - f, f).mean()),
    }
    ucg = cg_fd_dirichlet(f)
    out["fd_dirichlet_cg_residual_rel"] = float(nrel(ucg - KAPPA * lap_fd(ucg, periodic=False) - f, f).mean())
    out["spectral_vs_fd_dirichlet_cg_rel_diff"] = float(rel(u, ucg).mean())
    # same check on a spectral solve of the FD symbol (isolates boundary vs discretisation effects)
    hfd = 1.0 / (1.0 + KAPPA * torch.tensor(4 * np.sin(_KX / 2) ** 2 + 4 * np.sin(_KY / 2) ** 2,
                                            dtype=torch.float32))
    ufdp = torch.fft.ifft2(torch.fft.fft2(f) * hfd).real
    out["periodic_fd_vs_dirichlet_fd_rel_diff"] = float(rel(ufdp, ucg).mean())
    out["spectral_vs_fd_symbol_rel_diff"] = float(rel(u, ufdp).mean())
    return out


# ------------------------------------------------------------------ optical model
class OpticalOperator(torch.nn.Module):
    def __init__(self, optics, n_layers, init, seed=0, flip=True):
        super().__init__()
        self.net = DiffractiveNet(optics, n_layers, init=init, seed=seed)
        self.theta = torch.nn.Parameter(torch.zeros(()))
        self.log_gain = torch.nn.Parameter(torch.zeros(()))
        self.flip = flip

    def field(self, f):
        u = self.net(f.to(torch.complex64))
        return torch.flip(u, (-1, -2)) if self.flip else u

    def forward(self, f):
        return (self.field(f) * torch.exp(-1j * self.theta)).real * torch.exp(self.log_gain)

    def efficiency(self, f):
        """Fraction of input optical power reaching the 64 x 64 output plane."""
        u = self.field(f)
        return u.abs().pow(2).sum((-1, -2)) / f.pow(2).sum((-1, -2))


def loss_fn(mode, y, f, u):
    if mode == "data":
        return (y - u).pow(2).sum() / u.pow(2).sum()
    if mode == "ritz":   # energy functional; equals 1/2 ||y - u||^2_energy + const, needs no u
        return (0.5 * y * (y - KAPPA * lap_spec(y)) - f * y).sum() / f.pow(2).sum()
    return residual(y, f).pow(2).sum() / f.pow(2).sum()


def train(model, mode, ftr, utr, fva, uva, steps, bs, lr, seed, log_every=50):
    opt = torch.optim.Adam([{"params": model.net.parameters(), "lr": lr},
                            {"params": [model.theta, model.log_gain], "lr": 0.05}])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():  # least-squares start for gain & reference phase (label-free in physics mode)
        f0 = ftr[:256]
        z = model.field(f0)
        best0 = None
        for th in torch.linspace(0, 2 * math.pi, 25)[:-1]:
            y0 = (z * torch.exp(-1j * th)).real
            if mode == "ritz":   # minimise the energy over the gain in closed form
                den = float((y0 * (y0 - KAPPA * lap_spec(y0))).sum())
                gs = float((f0 * y0).sum()) / den
                e = -0.5 * gs * gs * den
            else:
                if mode == "data":
                    a, b = y0, utr[:256]
                else:
                    a, b = y0 - KAPPA * lap_spec(y0), f0
                gs = float((a * b).sum() / (a * a).sum())
                e = float((gs * a - b).pow(2).sum())
            if best0 is None or e < best0[0]:
                best0 = (e, th, gs)
        _, th, gs = best0
        if gs < 0:
            th, gs = th + math.pi, -gs
        model.theta.fill_(float(th)); model.log_gain.fill_(math.log(max(gs, 1e-3)))
    hist = {"step": [], "loss": [], "val_rel_l2": []}
    best = (float("inf"), None)
    for it in range(steps):
        idx = torch.randint(0, len(ftr), (bs,), generator=g)
        f = ftr[idx]
        y = model(f)
        loss = loss_fn(mode, y, f, utr[idx] if mode == "data" else None)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if it % log_every == 0 or it == steps - 1:
            with torch.no_grad():
                yv = model(fva)
                # model selection uses the criterion the mode is allowed to see
                crit = float(loss_fn(mode, yv, fva, uva if mode == "data" else None))
                hist["step"].append(it); hist["loss"].append(float(loss.detach()))
                hist["val_rel_l2"].append(float(rel(yv, uva).mean()))
            if crit < best[0]:
                best = (crit, {k: v.detach().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[1])
    return hist


# ------------------------------------------------------------------ analysis helpers
def radial_profile(img2d, nb=24):
    """Radial mean of an (N, N) fft-ordered array; returns (k_centres, values)."""
    kr = K2.sqrt().flatten()
    edges = torch.linspace(0, math.pi, nb + 1)
    v = img2d.flatten()
    kc, out = [], []
    for i in range(nb):
        m = (kr >= edges[i]) & (kr < edges[i + 1])
        if m.any():
            kc.append(float(kr[m].mean())); out.append(float(v[m].mean()))
    return np.array(kc), np.array(out)


def point_source():
    d = torch.zeros(1, N, N); d[0, N // 2, N // 2] = 1.0
    return d


def transfer_function(model):
    """Effective H(k) from the point-source response (real part, origin shifted to 0)."""
    with torch.no_grad():
        y = model(point_source())[0]
    return torch.fft.fft2(torch.roll(y, (-N // 2, -N // 2), (0, 1)))


def quantised(model, bits=8):
    q = OpticalOperator(model.net.optics, model.net.n_layers, "zeros", flip=model.flip)
    q.load_state_dict(model.state_dict())
    lv = 2 ** bits
    with torch.no_grad():
        p = torch.remainder(q.net.phase, 2 * math.pi)
        q.net.phase.copy_(torch.round(p / (2 * math.pi) * lv) % lv / lv * 2 * math.pi)
    return q


def sign_input():
    t = torch.from_numpy(signs.templates()[3]).float()            # speed-limit sign, 32 x 32
    t = torch.nn.functional.interpolate(t[None, None], size=(48, 48), mode="bilinear",
                                        align_corners=False)[0, 0]
    f = torch.zeros(N, N); f[8:56, 8:56] = t                      # positive amplitude image
    return (f / f.pow(2).mean().sqrt())[None]


def evaluate(model, fte, ute, ood, fbr, sweep):
    with torch.no_grad():
        y = model(fte)
        r = {
            "test_rel_l2": float(rel(y, ute).mean()),
            "test_rel_l2_std": float(rel(y, ute).std()),
            "test_rel_l2_center32": float(rel(y, ute, CENTER).mean()),
            "test_pde_residual_rel": float(nrel(residual(y, fte), fte).mean()),
            "optical_efficiency": float(model.efficiency(fte).mean()),
            "theta": float(torch.remainder(model.theta.detach(), 2 * math.pi)),
            "gain": float(model.log_gain.detach().exp()),
        }
        q = quantised(model)
        r["test_rel_l2_8bit_phase"] = float(rel(q(fte), ute).mean())
        r["ood_rel_l2"] = {k: float(rel(model(f), solve(f)).mean()) for k, f in ood.items()}
        H = transfer_function(model).real
        kc, hp = radial_profile(H)
        _, ht = radial_profile(HT)
        lo = kc < 1.2
        r["transfer_rms_dev_k_lt_1.2"] = float(np.sqrt(np.mean((hp[lo] - ht[lo]) ** 2)))
        r["transfer_rms_dev_k_ge_1.2"] = float(np.sqrt(np.mean((hp[~lo] - ht[~lo]) ** 2)))
        r["optical_efficiency_point_source"] = float(model.efficiency(point_source())[0])
        r["transfer_profile"] = hp.tolist()
        ubr = solve(fbr); ybr = model(fbr)
        r["broad_test_rel_l2"] = float(rel(ybr, ubr).mean())
        r["broad_test_rel_l2_center32"] = float(rel(ybr, ubr, CENTER).mean())
        r["broad_test_rel_l2_8bit_phase"] = float(rel(q(fbr), ubr).mean())
        r["broad_optical_efficiency"] = float(model.efficiency(fbr).mean())
        r["rel_l2_vs_kc"] = {str(kc): float(rel(model(f), solve(f)).mean()) for kc, f in sweep.items()}
        r["rel_l2_vs_kc_center32"] = {str(kc): float(rel(model(f), solve(f), CENTER).mean())
                                      for kc, f in sweep.items()}
    return r


# ------------------------------------------------------------------ main
CONFIGS = [(L, init, mode, "narrow") for L in (3, 5) for init in ("random", "4f") for mode in ("data", "physics")]
CONFIGS += [(3, "4f", "ritz", "narrow")]
CONFIGS += [(L, "4f", mode, "broad") for L in (3, 5) for mode in ("data", "physics", "ritz")]
MODE_LABEL = {"data": "data-driven", "physics": "physics-informed", "ritz": "Ritz energy (label-free)"}
LABEL_FREE = ("physics", "ritz")


def main(steps=600, bs=64, lr=0.05, seed=0):
    t_start = time.time()
    seed_all(seed)
    o = Optics()
    ref_check = verify_reference()
    print("reference solver check:", ref_check)

    ftr = grf(4000, KC_TRAIN, 1); utr = solve(ftr)
    fva = grf(256, KC_TRAIN, 3); uva = solve(fva)       # model selection only
    fte = grf(512, KC_TRAIN, 2); ute = solve(fte)       # reported, never used for choices
    ood = {"point_source": point_source(), "traffic_sign": sign_input(),
           f"grf_rough_kc{KC_OOD}": grf(64, KC_OOD, 4), "grf_smooth_kc0.3": grf(64, 0.3, 5)}
    data = {"narrow": (ftr, utr, fva, uva)}
    fbt = grf_broad(4000, 11); fbv = grf_broad(256, 13)
    data["broad"] = (fbt, solve(fbt), fbv, solve(fbv))
    fbr = grf_broad(512, 12)                             # broadband test set
    sweep = {kc: grf(128, kc, 40 + i) for i, kc in enumerate(KC_SWEEP)}

    baseline = {"test_rel_l2_identity": float(rel(fte, ute).mean()),
                "test_rel_l2_identity_center32": float(rel(fte, ute, CENTER).mean()),
                "test_pde_residual_identity": float(nrel(residual(fte, fte), fte).mean()),
                "test_rel_l2_zero_output": 1.0,
                "ood_rel_l2_identity": {k: float(rel(f, solve(f)).mean()) for k, f in ood.items()},
                "broad_test_rel_l2_identity": float(rel(fbr, solve(fbr)).mean()),
                "rel_l2_vs_kc_identity": {str(kc): float(rel(f, solve(f)).mean()) for kc, f in sweep.items()}}

    runs, models = {}, {}
    for L, init, mode, band in CONFIGS:
        name = f"L{L}_{init}_{mode}" + ("_broad" if band == "broad" else "")
        t0 = time.time()
        torch.manual_seed(seed)
        m = OpticalOperator(o, L, init, seed=seed)
        dtr, dutr, dva, duva = data[band]
        hist = train(m, mode, dtr, dutr, dva, duva, steps, bs, lr, seed)
        with torch.no_grad():
            yv = m(dva)
            val_crit = float(loss_fn(mode, yv, dva, duva if mode == "data" else None))
        r = evaluate(m, fte, ute, ood, fbr, sweep)
        r.update({"layers": L, "init": init, "mode": mode, "band": band, "neurons": m.net.n_neurons(),
                  "val_selection_criterion": val_crit, "train_seconds": round(time.time() - t0, 1),
                  "history": hist})
        runs[name] = r; models[name] = m
        print(f"  {name:22s} test relL2 {r['test_rel_l2']:.4f}  broad {r['broad_test_rel_l2']:.4f}"
              f"  point {r['ood_rel_l2']['point_source']:.3f}  residual {r['test_pde_residual_rel']:.4f}"
              f"  eff {r['optical_efficiency']:.3f}  ({r['train_seconds']} s)", flush=True)

    # best model per training mode, chosen on the VALIDATION criterion that mode is allowed to see
    # (data loss for (a); label-free PDE residual for (b))
    def pick(mode, band):
        return min((n for n in runs if runs[n]["mode"] == mode and runs[n]["band"] == band),
                   key=lambda n: runs[n]["val_selection_criterion"])

    best = {mode: pick(mode, "narrow") for mode in ("data", "physics")}
    best_broad = {mode: pick(mode, "broad") for mode in ("data", "physics", "ritz")}
    print("selected:", best, best_broad)

    # ---------------- figure
    kc, ht = radial_profile(HT)
    cases = [("test GRF #0", fte[0:1]), ("test GRF #1", fte[1:2]),
             ("point source (Green's fn)", ood["point_source"]), ("traffic sign (OOD)", ood["traffic_sign"]),
             (f"rough GRF k_c={KC_OOD} (OOD)", ood[f"grf_rough_kc{KC_OOD}"][0:1])]
    fig = plt.figure(figsize=(13, 2.15 * len(cases) + 3.4))
    gs = fig.add_gridspec(len(cases) + 1, 6, height_ratios=[1] * len(cases) + [1.5], hspace=0.38, wspace=0.35,
                          top=0.94, bottom=0.04)
    md, mp = models[best["data"]], models[best["physics"]]
    with torch.no_grad():
        for r_, (title, f) in enumerate(cases):
            u = solve(f)[0]; yd = md(f)[0]; yp = mp(f)[0]
            ed, ep = float(rel(yd, u)), float(rel(yp, u))
            f0 = f[0]
            if "point" in title:   # zoom on the Green's function
                cz = (slice(N // 2 - 12, N // 2 + 12),) * 2
                f0, u, yd, yp = f0[cz], u[cz], yd[cz], yp[cz]
                title += "\n(central 24x24 zoom)"
            vmax = float(u.abs().max()); fmax = float(f0.abs().max())
            emax = float(torch.maximum((yd - u).abs().max(), (yp - u).abs().max()))
            panels = [(f0, "input f", fmax, "RdBu_r"), (u, "exact u (spectral)", vmax, "RdBu_r"),
                      (yd, f"ODNN data  ({ed * 100:.1f}%)", vmax, "RdBu_r"),
                      (yp, f"ODNN physics  ({ep * 100:.1f}%)", vmax, "RdBu_r"),
                      (yd - u, f"error, data (±{emax:.2g})", emax, "PuOr_r"),
                      (yp - u, f"error, physics (±{emax:.2g})", emax, "PuOr_r")]
            for c, (img, lab, vm, cm) in enumerate(panels):
                ax = fig.add_subplot(gs[r_, c])
                ax.imshow(img, cmap=cm, vmin=-vm, vmax=vm)
                ax.set_xticks([]); ax.set_yticks([])
                ax.set_title(lab, fontsize=8)
                if c == 0:
                    ax.set_ylabel(title, fontsize=8)
        ax = fig.add_subplot(gs[-1, 0:2])
        ax.semilogy(kc, ht, "k-", lw=2, label="target 1/(1+κk²)")
        for key, col in (("data", "#3b6fd4"), ("physics", "#d4663b")):
            n = best[key]
            ax.semilogy(kc, np.abs(runs[n]["transfer_profile"]), "o-", ms=3, color=col,
                        label=f"{MODE_LABEL[key]} ({n})")
        ax.set_xlabel("|k| [rad / pixel]"); ax.set_ylabel("|radial mean of Re H_eff(k)|")
        ax.set_title("transfer function from point-source response", fontsize=9)
        ax.axvspan(0, 1.2, color="0.92", zorder=0)
        ax.text(0.02, 0.03, "training band (GRF k_c=0.6)", fontsize=6, color="0.4", transform=ax.transAxes)
        ax.legend(fontsize=6.5, loc="upper right")
        ax = fig.add_subplot(gs[-1, 2:4])
        fig1_runs = {n: r for n, r in runs.items() if r["band"] == "narrow" and r["mode"] != "ritz"}
        for n, r in fig1_runs.items():
            ls = "-" if r["mode"] == "data" else "--"
            ax.semilogy(r["history"]["step"], r["history"]["val_rel_l2"], ls, lw=1.2,
                        label=n.replace("_", " "))
        ax.axhline(baseline["test_rel_l2_identity"], color="gray", lw=0.8, ls=":")
        ax.text(0, baseline["test_rel_l2_identity"] * 1.05, "do nothing (u=f)", fontsize=7, color="gray")
        ax.set_xlabel("training step"); ax.set_ylabel("validation rel. L2 error")
        ax.set_title("training curves (solid: data, dashed: physics)", fontsize=9)
        ax.legend(fontsize=5.5, ncol=2, loc="lower left")
        ax = fig.add_subplot(gs[-1, 4:6])
        names = list(fig1_runs)
        x = np.arange(len(names))
        ax.bar(x, [runs[n]["test_rel_l2"] * 100 for n in names],
               color=["#3b6fd4" if runs[n]["mode"] == "data" else "#d4663b" for n in names])
        ax.axhline(baseline["test_rel_l2_identity"] * 100, color="gray", ls=":", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=6)
        ax.set_ylabel("test rel. L2 error [%]"); ax.set_yscale("log")
        ax.set_title("all runs (blue data, orange physics)", fontsize=9)
    fig.suptitle(f"ODNN neural operator for u - κΔu = f  (κ = {KAPPA:g} px²), homodyne readout, flipped camera.  "
                 f"Best: data {best['data']} {runs[best['data']]['test_rel_l2'] * 100:.1f}%, "
                 f"physics-informed {best['physics']} {runs[best['physics']]['test_rel_l2'] * 100:.1f}% "
                 f"(do nothing: {baseline['test_rel_l2_identity'] * 100:.0f}%)", fontsize=9)
    savefig(fig, "d5_operator")

    # ---------------- figure 2: narrow-band vs broadband training
    sel = [("narrow, data", best["data"], "#8a8f98", "--"), ("broad, data", best_broad["data"], "#3b6fd4", "-"),
           ("broad, Ritz (label-free)", best_broad["ritz"], "#2e9e6b", "-"),
           ("broad, residual (label-free)", best_broad["physics"], "#d4663b", "-")]
    white = sweep[KC_SWEEP[-1]][0:1]
    cases2 = [("point source (Green's fn)\n(central 24x24 zoom)", ood["point_source"], True),
              (f"near-white GRF k_c={KC_SWEEP[-1]:g}", white, False),
              ("traffic sign", ood["traffic_sign"], False), ("smooth GRF k_c=0.6", fte[0:1], False)]
    fig = plt.figure(figsize=(13, 2.15 * len(cases2) + 3.6))
    gs = fig.add_gridspec(len(cases2) + 1, 6, height_ratios=[1.55] + [1] * len(cases2), hspace=0.42, wspace=0.35,
                          top=0.93, bottom=0.03)
    with torch.no_grad():
        ax = fig.add_subplot(gs[0, 0:2])
        ax.semilogy(kc, ht, "k-", lw=2, label="target 1/(1+κk²)")
        for lab, n, col, ls in sel:
            ax.semilogy(kc, np.abs(runs[n]["transfer_profile"]), ls, marker="o", ms=2.5, lw=1.2, color=col, label=lab)
        ax.set_xlabel("|k| [rad / pixel]"); ax.set_ylabel("|radial mean of Re H_eff(k)|")
        ax.set_title("transfer function from point-source response", fontsize=9)
        ax.legend(fontsize=6.5, loc="lower left")
        ax = fig.add_subplot(gs[0, 2:4])
        xs = np.arange(len(KC_SWEEP))
        for lab, n, col, ls in sel:
            ax.semilogy(xs, [runs[n]["rel_l2_vs_kc"][str(k)] * 100 for k in KC_SWEEP], ls, marker="o", ms=3.5,
                        lw=1.4, color=col, label=lab)
        ax.semilogy(xs, [baseline["rel_l2_vs_kc_identity"][str(k)] * 100 for k in KC_SWEEP], ":", color="gray",
                    lw=0.9, label="do nothing (u=f)")
        ax.set_xticks(xs); ax.set_xticklabels([f"{k:g}" for k in KC_SWEEP])
        ax.set_xlabel("input spectral width k_c [rad / pixel]   (smooth → white)")
        ax.set_ylabel("rel. L2 error, full plane [%]")
        ax.set_title("error vs. input roughness (held-out GRFs)", fontsize=9)
        ax.legend(fontsize=6, loc="upper left")
        ax = fig.add_subplot(gs[0, 4:6])
        groups = [("smooth test\n(k_c=0.6)", lambda r: r["test_rel_l2"]),
                  ("broadband\ntest", lambda r: r["broad_test_rel_l2"]),
                  ("broadband\n(centre 32²)", lambda r: r["broad_test_rel_l2_center32"]),
                  ("point\nsource", lambda r: r["ood_rel_l2"]["point_source"]),
                  ("traffic\nsign", lambda r: r["ood_rel_l2"]["traffic_sign"])]
        wbar = 0.2
        for i, (lab, n, col, ls) in enumerate(sel):
            ax.bar(np.arange(len(groups)) + (i - 1.5) * wbar, [g(runs[n]) * 100 for _, g in groups], wbar,
                   color=col, label=lab)
        ax.set_xticks(np.arange(len(groups))); ax.set_xticklabels([g for g, _ in groups], fontsize=6.5)
        ax.set_yscale("log"); ax.set_ylabel("rel. L2 error [%]")
        ax.set_title("same optics, different training inputs / loss", fontsize=9)
        for r_, (title, f, zoom) in enumerate(cases2):
            u = solve(f)[0]
            ys = [models[n](f)[0] for _, n, _, _ in sel[:3]]
            errs = [float(rel(y, u)) for y in ys]
            f0 = f[0]
            if zoom:
                cz = (slice(N // 2 - 12, N // 2 + 12),) * 2
                f0, u = f0[cz], u[cz]; ys = [y[cz] for y in ys]
            vmax = float(u.abs().max()); fmax = float(f0.abs().max())
            emax = float((ys[1] - u).abs().max())
            panels = [(f0, "input f", fmax, "RdBu_r"), (u, "exact u (spectral)", vmax, "RdBu_r"),
                      (ys[0], f"narrow-trained, data  ({errs[0] * 100:.1f}%)", vmax, "RdBu_r"),
                      (ys[1], f"broad-trained, data  ({errs[1] * 100:.1f}%)", vmax, "RdBu_r"),
                      (ys[2], f"broad-trained, Ritz  ({errs[2] * 100:.1f}%)", vmax, "RdBu_r"),
                      (ys[1] - u, f"error, broad data (±{emax:.2g})", emax, "PuOr_r")]
            for c, (img, lab, vm, cm) in enumerate(panels):
                ax = fig.add_subplot(gs[r_ + 1, c])
                ax.imshow(img, cmap=cm, vmin=-vm, vmax=vm)
                ax.set_xticks([]); ax.set_yticks([])
                ax.set_title(lab, fontsize=7.5)
                if c == 0:
                    ax.set_ylabel(title, fontsize=7.5)
    rb = runs[best_broad["data"]]; rn = runs[best["data"]]
    fig.suptitle("Training band decides where the optical operator is valid.  Point source: "
                 f"{rn['ood_rel_l2']['point_source'] * 100:.0f}% → {rb['ood_rel_l2']['point_source'] * 100:.0f}%,  "
                 f"smooth test: {rn['test_rel_l2'] * 100:.1f}% → {rb['test_rel_l2'] * 100:.1f}%  "
                 f"(narrow → broadband training, data loss, {best_broad['data']})", fontsize=9)
    savefig(fig, "d5_operator_broadband")

    # ---------------- metrics
    slim = {n: {k: v for k, v in r.items() if k not in ("history", "transfer_profile")} for n, r in runs.items()}
    metrics = {
        "pde": "u - kappa*laplacian(u) = f on 64x64; exact u_hat = f_hat/(1+kappa|k|^2)",
        "kappa_px2": KAPPA, "grf_kc_train": KC_TRAIN, "window_taper_px": TAPER,
        "laplacian_in_physics_loss": "spectral (periodic FFT, symbol -|k|^2)",
        "error_region": "full 64x64 output plane (center32 = central 32x32 also given)",
        "readout": "g*Re{u e^{-i theta}}, camera image flipped (x,y)->(-x,-y)",
        "steps": steps, "batch": bs, "lr": lr, "n_train": len(ftr), "n_val": len(fva), "n_test": len(fte),
        "reference_check": ref_check, "baseline": baseline,
        "best_data": best["data"], "best_physics": best["physics"],
        "broadband": {"kc_range": list(KC_BROAD), "kc_sweep": list(KC_SWEEP), "n_train": len(fbt),
                      "n_val": len(fbv), "n_test": len(fbr),
                      "best_data": best_broad["data"], "best_physics": best_broad["physics"],
                      "best_ritz": best_broad["ritz"],
                      "transfer_best_data": runs[best_broad["data"]]["transfer_profile"],
                      "transfer_best_ritz": runs[best_broad["ritz"]]["transfer_profile"],
                      "transfer_best_physics": runs[best_broad["physics"]]["transfer_profile"]},
        "runs": slim,
        "transfer_k": kc.tolist(), "transfer_target": ht.tolist(),
        "transfer_best_data": runs[best["data"]]["transfer_profile"],
        "transfer_best_physics": runs[best["physics"]]["transfer_profile"],
        "total_seconds": round(time.time() - t_start, 1),
    }
    save_metrics("d5_operator", metrics)

    # ---------------- export for the browser demo
    ex_in = torch.cat([fte[:8], ood["point_source"], ood["traffic_sign"], ood[f"grf_rough_kc{KC_OOD}"][:2],
                       sweep[2.4][:1], sweep[KC_SWEEP[-1]][:1]])
    ex_names = ([f"test GRF {i}" for i in range(8)] + ["point source", "traffic sign", "rough GRF 0", "rough GRF 1"]
                + ["rough GRF kc=2.4", "near-white GRF"])

    def model_export(n):
        m = models[n]
        return {"name": n, "layers": m.net.n_layers, "init": runs[n]["init"], "mode": runs[n]["mode"],
                "phase": arr(wrap_phase(m.net.phase)), "theta": float(torch.remainder(m.theta.detach(), 2 * math.pi)),
                "gain": float(m.log_gain.detach().exp()), "flip": bool(m.flip),
                "test_rel_l2": runs[n]["test_rel_l2"]}

    save_export("operator", {
        "optics": o.to_dict(), "kappa": KAPPA, "flip": True,
        "readout": "y = gain * Re{u e^{-i theta}}, then flip both axes if flip",
        "input_encoding": "signed real amplitude f (phase 0 / pi) on the input plane",
        "models": {"data": model_export(best["data"]), "physics": model_export(best["physics"]),
                   "data_broad": model_export(best_broad["data"]),
                   "ritz_broad": model_export(best_broad["ritz"]),
                   "physics_broad": model_export(best_broad["physics"])},
        "inputs": arr(ex_in), "solutions": arr(solve(ex_in)), "input_names": ex_names,
        "transfer": {"k": kc.tolist(), "target": ht.tolist(),
                     "data": runs[best["data"]]["transfer_profile"],
                     "physics": runs[best["physics"]]["transfer_profile"],
                     "data_broad": runs[best_broad["data"]]["transfer_profile"],
                     "ritz_broad": runs[best_broad["ritz"]]["transfer_profile"],
                     "physics_broad": runs[best_broad["physics"]]["transfer_profile"]},
    })
    print(f"total {time.time() - t_start:.0f} s")
    return runs


if __name__ == "__main__":
    main()
