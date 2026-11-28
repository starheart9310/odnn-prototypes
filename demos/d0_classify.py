"""Demo 0 - baseline: a 3-layer ODNN classifies ten traffic signs.

Image -> amplitude on the input plane -> 3 phase masks -> 10 photodetector regions.
The class is the brightest detector. Trained in silico with backprop through the optics.
"""
from common import *  # noqa: F401,F403
import torch.nn.functional as F
from odnn import Optics, DiffractiveNet, detector_regions, region_energy, upsample, wrap_phase, signs


def main(steps=900, seed=0):
    seed_all(seed)
    o = Optics()
    net = DiffractiveNet(o, n_layers=3, seed=seed)
    regions = detector_regions(o.n, 10)

    xtr, ytr = signs.make_signs(600, seed=1)
    xte, yte = signs.make_signs(100, seed=2)
    xtr, ytr, xte, yte = map(torch.from_numpy, (xtr, ytr, xte, yte))

    def logits(x):
        u = net(upsample(x, o.n))
        e = region_energy(u, regions)
        return e, 12.0 * e / (e.sum(-1, keepdim=True) + 1e-9)

    opt = torch.optim.Adam(net.parameters(), lr=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    hist = []
    for it in range(steps):
        idx = torch.randint(0, len(ytr), (128,))
        e, lg = logits(xtr[idx])
        loss = F.cross_entropy(lg, ytr[idx])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        hist.append(float(loss))
        if it % 150 == 0:
            print(f"  step {it:4d} loss {float(loss):.3f}")

    with torch.no_grad():
        e, lg = logits(xte)
        pred = lg.argmax(-1)
        acc = float((pred == yte).float().mean())
        # share of the input light that lands on the detectors
        eff = float((e.sum(-1) / upsample(xte, o.n).pow(2).sum((-1, -2))).mean())
        conf = torch.zeros(10, 10)
        for t, p in zip(yte, pred):
            conf[t, p] += 1
        # 8-bit phase quantisation (what an SLM / printed mask would give)
        full = net.phase.data.clone()
        net.phase.data = torch.round(torch.remainder(full, 2 * torch.pi) / (2 * torch.pi) * 256) / 256 * 2 * torch.pi
        acc8 = float((logits(xte)[1].argmax(-1) == yte).float().mean())
        net.phase.data = full

    # ---- figure
    with torch.no_grad():
        sample = torch.from_numpy(signs.templates())[[0, 5, 7]]
        u, planes = net(upsample(sample, o.n), return_planes=True)
    fig, ax = plt.subplots(3, 6, figsize=(11, 5.4))
    for r in range(3):
        ax[r, 0].imshow(sample[r], cmap="gray"); ax[r, 0].set_title("input" if r == 0 else "")
        for l in range(3):
            ax[r, 1 + l].imshow(planes[l][r].abs() ** 2, cmap="inferno")
            ax[r, 1 + l].set_title(f"|u|² at mask {l + 1}" if r == 0 else "")
        ax[r, 4].imshow(u[r].abs() ** 2, cmap="inferno")
        ax[r, 4].contour(regions.sum(0), levels=[0.5], colors="w", linewidths=0.5)
        ax[r, 4].set_title("detector plane" if r == 0 else "")
        en = region_energy(u[r], regions)
        ax[r, 5].bar(range(10), en / en.sum(), color="#3b6fd4")
        ax[r, 5].set_xticks(range(10)); ax[r, 5].set_title("class energy" if r == 0 else "")
        for a in ax[r, :5]:
            a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"ODNN traffic-sign classifier - test accuracy {acc * 100:.1f}% ({net.n_neurons()} phase neurons)")
    savefig(fig, "d0_classify")

    save_metrics("d0_classify", {"test_acc": acc, "test_acc_8bit_phase": acc8, "detector_efficiency": eff,
                                 "neurons": net.n_neurons(), "steps": steps})
    idx = torch.cat([torch.nonzero(yte == c)[:3, 0] for c in range(10)])
    save_export("classify", {"optics": o.to_dict(), "phase": arr(wrap_phase(net.phase)),
                             "regions": arr(regions, "u1"), "samples": arr(xte[idx] * 255, "u1"),
                             "labels": [int(v) for v in yte[idx]], "classes": signs.CLASSES,
                             "classes_zh": signs.CLASSES_ZH,
                             "templates": arr(signs.templates() * 255, "u1"),
                             "confusion": conf.tolist(), "acc": acc})
    torch.save(net.state_dict(), RESULTS / "classify.pt")
    return net


if __name__ == "__main__":
    main()
