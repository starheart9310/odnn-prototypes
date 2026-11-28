# ODNN Prototypes — Optical Diffractive Neural Networks

Research prototypes and an interactive browser simulator evaluating how classical neural, signal-processing, and scientific-ML algorithms map onto **optical diffractive neural networks (ODNNs)**.

In an ODNN, **diffraction itself performs the computation**: free-space propagation (band-limited angular spectrum) acts as a fixed, unitary, fully connected linear layer, trainable phase masks ($\exp(i\phi)$) act as synaptic weights, and photodetection ($|u|^2$ or balanced homodyne $\operatorname{Re}\{u e^{-i\theta}\}$) provides the readout and nonlinearity.

---

## Summary of Prototypes & Feasibility Ranking

| Rank | Algorithm / Task | Status | Script | Headline Measured Result | Extra Hardware Beyond Passive Masks |
|---:|---|---|---|---|---|
| **0** | Traffic-Sign Classifier (baseline) | Verified | [`demos/d0_classify.py`](demos/d0_classify.py) | **100%** test acc (float & 8-bit) on 1,000 synthetic signs; **1.01%** detector eff. | None |
| **1** | PCA Optical Autoencoder | Verified | [`demos/d2_pca.py`](demos/d2_pca.py) | MSE **0.01908** (`k=16` complex bottleneck = rank 32) vs. PCA-16 `0.02022` / PCA-32 `0.01214`; **1.59%** eff. | Balanced homodyne reference |
| **2** | Linear & Nonlinear PDE Neural Operators | Verified | [`demos/d5_operator.py`](demos/d5_operator.py), [`demos/d5b_operator_deep.py`](demos/d5b_operator_deep.py) | Linear screened Poisson (`96×96` masks): **4.9%** broadband (`5.3%` label-free Deep-Ritz, **97.2%** eff.). Nonlinear cubic PDE: Linear ODNN `32.8%` → Kerr `24.8%` → Hybrid OE **`15.6%`** (`17.6%` Ritz) vs. digital FNO-2D `3.9%`. | Homodyne (+ Kerr or OE relay for nonlinear PDEs) |
| **3** | ICA Blind Source Separation | Paper analysis only | — | *Untested.* Same single-pass linear optics as PCA; kurtosis objective computed offline in software. | Balanced homodyne reference |
| **4** | Winner-Takes-All (WTA) | Verified | [`demos/d4_wta.py`](demos/d4_wta.py) | `10×10` lateral inhibition fidelity **0.99992** (**9.1%** det. eff.); 5%-margin **100%** acc in **3.24 iters** (vs. `6.0` without inhibition). Intensity-only fails (`36–46%`). | Homodyne + optoelectronic feedback loop |
| **5** | Hopfield Associative Memory | Verified | [`demos/d3_hopfield.py`](demos/d3_hopfield.py) | `m=8` (`64` neurons): fidelity **0.9999**, matches digital pseudo-inverse (`P=4`, 20% flips: **99.0%** vs. Hebbian `50.0%`). `m=16` (`256` neurons): fidelity saturates at **0.55–0.59**, still **86.7%** recall (digital `91.1%`). | Homodyne + `sign()` feedback loop |
| **6** | In-Situ Optical BCM Plasticity | Verified | [`demos/d1_bcm.py`](demos/d1_bcm.py) | Phase-conjugate adjoint matches autograd to **`2.45×10⁻⁷`**. Unsupervised 4-class signs: **100%** (seed 0, sel `0.986`), **90.0%** 5-seed mean; survives **8-bit SLM** & **50% gradient noise** (`100%`). | In-situ interferometry + rewritable SLM |
| **—** | NVIDIA PhysicsNeMo / FNO Bridge | Bridge + FNO verified | [`odnn/physicsnemo_bridge.py`](odnn/physicsnemo_bridge.py) | PhysicsNeMo `(B, 1, H, W)` wrapper + digital `FNO2d` baseline. `physicsnemo` package not installed on this CPU-only macOS machine (runs via drop-in `nn.Module` shim). | None (GPU optional for PhysicsNeMo) |

For full tables, failure modes, and hardware trade-offs, see [**`docs/FEASIBILITY_REPORT.md`**](docs/FEASIBILITY_REPORT.md). For optics math and dual-runtime JS/PyTorch architecture, see [**`docs/ARCHITECTURE.md`**](docs/ARCHITECTURE.md).

---

## Default Optical Bench Geometry

| Parameter | Default Value | Physical Meaning |
|---|---|---|
| Wavelength $\lambda$ | `532 nm` | Green continuous-wave laser |
| Pixel pitch $p$ | `16 µm` | Typical phase-only SLM / diffractive wafer pitch |
| Mask grid | `64 × 64` (oversized test: `96 × 96`, `128 × 128`) | `1.024 mm` aperture at `64 × 64` (`4,096` phase neurons/layer) |
| Zero padding | `32 px` per side (`128 × 128` FFT grid) | Finite-aperture boundary (light diffracting outside is lost) |
| Layer spacing $z$ | `30 mm` | Single-pixel diffraction cone ($\lambda / 2p \approx 0.95^\circ$) spans ~`1 mm`, giving full layer-to-layer connectivity |

---

## Quickstart

### 1. Environment Setup (CPU-only, Python 3.12)

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Tested with Python `3.12.13`, PyTorch `2.15.0`, NumPy `2.5.5`, Matplotlib `3.11.2` (Apple Silicon CPU; no GPU required). Node.js is used only for the JS–PyTorch parity test.

### 2. Verify Checkout & JS–PyTorch Parity

```bash
node demo/parity_test.js
```

Verifies the client-side JavaScript angular-spectrum simulator ([`demo/odnn_sim.js`](demo/odnn_sim.js)) against PyTorch reference outputs ([`demo/parity.json`](demo/parity.json)) across all five exported optical models (Classifier, PCA, PDE Operator, WTA, Hopfield). Must exit `0` (measured worst relative deviation: `4.91 × 10⁻⁶`).

### 3. Launch the Interactive Web Optical Bench

```bash
.venv/bin/python -m http.server 8765 --directory demo
```

Open `http://localhost:8765/` in a browser. The app runs live 2D angular-spectrum diffraction in JavaScript across five tabs (`號誌分類`, `PCA 編碼解碼`, `PDE 神經算子`, `光電回授（WTA / Hopfield）`, `六項演算法可行性`) with interactive drawing/occlusion/corruption controls and a shared hardware-error panel (phase quantization bit depth, wavelength drift, layer spacing error, and lateral mask misalignment).

### 4. Reproduce All Experiments

Run scripts from inside `demos/`:

```bash
cd demos
../.venv/bin/python d0_classify.py         # ~80 s  — baseline traffic-sign classifier
../.venv/bin/python d2_pca.py              # ~4 min — optical PCA autoencoder (--explore for val split)
../.venv/bin/python d5_operator.py         # ~9 min — linear PDE operator (15 runs: narrow/broad, data/residual/Ritz)
../.venv/bin/python d4_wta.py              # ~30 s  — optical Winner-Takes-All + classifier cascade
../.venv/bin/python d3_hopfield.py         # ~7 min — optical Hopfield (depth, m=8 vs m=16, capacity sweep)
../.venv/bin/python d1_bcm.py              # ~7 min — simulated in-situ optical BCM + hardware noise sweeps
../.venv/bin/python d5b_operator_deep.py   # ~10 min— oversized-mask vignetting fix + nonlinear PDE vs FNO-2D
../.venv/bin/python build_demo_data.py     # packs 8-bit masks & parity references into demo/data.js & demo/parity.json
cd .. && node demo/parity_test.js          # must exit 0
```

All scripts are deterministically seeded and write authoritative metrics to `results/*.json` and publication figures to `results/*.png`.

---

## Repository Map

```text
odnn-prototypes/
├── README.md                        # Project overview & quickstart (this file)
├── requirements.txt                 # Pinned Python dependencies (CPU-only)
├── docs/
│   ├── FEASIBILITY_REPORT.md        # Consolidated empirical feasibility study across all algorithms
│   └── ARCHITECTURE.md              # Diffraction physics, codebase architecture & JS-PyTorch parity
├── odnn/
│   ├── __init__.py                  # Public exports
│   ├── core.py                      # Optics, angular spectrum, DiffractiveNet, detectors, homodyne, fit_operator
│   ├── signs.py                     # Procedural 10-class traffic-sign generator (GTSRB stand-in)
│   └── physicsnemo_bridge.py        # PhysicsNeMo-compatible Module wrapper + digital FNO2d baseline
├── demos/
│   ├── common.py                    # Shared paths, seeding, base64 export & figure style
│   ├── d0_classify.py               # Baseline 10-class traffic-sign classifier
│   ├── d1_bcm.py                    # In-situ optical BCM plasticity (phase-conjugate adjoint)
│   ├── d2_pca.py                    # Optical PCA linear autoencoder
│   ├── d3_hopfield.py               # Optical Hopfield associative memory
│   ├── d4_wta.py                    # Optical Winner-Takes-All + classifier cascade
│   ├── d5_operator.py               # Linear PDE neural operator (narrow vs broadband, Ritz vs residual)
│   ├── d5b_operator_deep.py         # Oversized-mask vignetting fix + nonlinear PDE vs FNO-2D
│   └── build_demo_data.py           # Packs 8-bit masks & parity checks for browser demo
├── demo/
│   ├── index.html                   # Interactive optical bench UI (5 tabs + hardware error sliders)
│   ├── odnn_sim.js                  # Pure-JS port of odnn/core.py angular-spectrum engine
│   ├── data.js                      # Packed 8-bit phase masks & test samples (generated)
│   ├── parity.json                  # PyTorch reference outputs (generated)
│   └── parity_test.js               # Node verification suite (JS vs PyTorch)
├── results/
│   ├── *.json                       # Authoritative measured metrics for every demo
│   ├── *.png                        # Generated analysis figures
│   ├── classify.pt                  # Saved baseline classifier weights (used by d4_wta cascade)
│   └── export/*.json                # Float32 exported masks & samples feeding build_demo_data.py
└── scratch/
    └── explore_broad.py             # Historical broadband exploration script (validation split only)
```
