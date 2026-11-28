"""Exploration: does broadband training fix the out-of-band failure? (validation split only)

Kept for the record. This ran before broadband training and the Ritz loss were written into
demos/d5_operator.py, which is now the authoritative version.

Run from the project root:   .venv/bin/python scratch/explore_broad.py demos
"""
import sys, math, time, json
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
import d5_operator as d
from d5_operator import *  # noqa


def grf_mix(m, seed, lo=0.3, hi=6.0):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(m, N, N, generator=g)
    kc = lo * (hi / lo) ** torch.rand(m, 1, 1, generator=g)
    f = torch.fft.ifft2(torch.fft.fft2(w) * torch.exp(-K2 / (2 * kc**2))).real * WIN
    return f / f.pow(2).mean((-1, -2), keepdim=True).sqrt()


def ritz_loss(y, f):
    # Deep-Ritz energy: E(y) = 1/2 <y, (1 - kappa lap) y> - <f, y>; label-free; minimiser = solution
    Ay = y - KAPPA * lap_spec(y)
    return ((0.5 * y * Ay - f * y).sum() / f.pow(2).sum())


def report(m, tag):
    with torch.no_grad():
        out = {}
        for kc in (0.3, 0.6, 1.2, 2.4, 6.0):
            f = grf(128, kc, 40 + int(kc * 10)); out[f"kc{kc}"] = float(rel(m(f), solve(f)).mean())
        f = grf_mix(256, 77); out["mix"] = float(rel(m(f), solve(f)).mean())
        out["mix_c32"] = float(rel(m(f), solve(f), CENTER).mean())
        f = point_source(); out["point"] = float(rel(m(f), solve(f)).mean())
        f = sign_input(); out["sign"] = float(rel(m(f), solve(f)).mean())
        H = transfer_function(m).real
        kc_, hp = radial_profile(H); _, ht = radial_profile(HT)
        out["H0"] = float(hp[0]); out["Hhi"] = float(hp[-1])
        out["eff"] = float(m.efficiency(grf_mix(64, 78)).mean())
    print(tag, " ".join(f"{k}={v:.3f}" for k, v in out.items()), flush=True)
    return out


if __name__ == "__main__":
    o = Optics()
    ftr = grf_mix(4000, 11); utr = solve(ftr)
    fva = grf_mix(256, 13); uva = solve(fva)
    orig_loss = d.loss_fn
    for L, mode, steps in [(3, "data", 600), (3, "physics", 600), (3, "ritz", 600), (3, "data", 1500),
                           (5, "data", 600), (5, "physics", 600), (5, "ritz", 600)]:
        if mode == "ritz":
            d.loss_fn = lambda md, y, f, u: ritz_loss(y, f)
            tmode = "physics"
        else:
            d.loss_fn = orig_loss; tmode = mode
        t0 = time.time()
        torch.manual_seed(0)
        m = OpticalOperator(o, L, "4f", seed=0)
        d.train(m, tmode, ftr, utr, fva, uva, steps, 64, 0.05, 0)
        report(m, f"L{L} {mode:8s} {steps:5d} ({time.time() - t0:.0f}s)")
