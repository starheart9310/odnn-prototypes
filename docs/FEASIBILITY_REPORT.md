# ODNN Algorithm Feasibility Report

**Date:** 2026-11-28  
**Scope:** Empirical and physical feasibility evaluation of implementing six target algorithms plus NVIDIA PhysicsNeMo integration on **Optical Diffractive Neural Networks (ODNNs)**, using procedural 10-class traffic signs (`odnn/signs.py`) and 2D PDE fields as benchmarks.  
**Data Integrity Policy:** Every number reported below is directly measured from the deterministic JSON outputs in `results/*.json`. Anything not experimentally tested is explicitly marked **Untested**.

---

## 1. Executive Summary & Feasibility Ranking

Because passive free-space diffraction and phase modulation are **strictly linear in the complex optical field** until detection, feasibility follows one governing principle:

> **The closer an algorithm is to a single-pass linear spatial/spectral transform, the cleaner and more efficient its optical realization.** Algorithms requiring signed linear readout need balanced homodyne detection; iterative dynamics or pointwise nonlinearities require an optoelectronic relay (or nonlinear optical media); and on-device learning requires in-situ field interference plus rewritable spatial light modulators (SLMs).

| Rank | Algorithm | Prototype Status | Optical Mechanism | Extra Hardware | Bottom-Line Verdict |
|---:|---|---|---|---|---|
| **0** | Traffic-Sign Classifier (baseline) | Verified (`d0_classify.py`) | 3 phase masks + 10 intensity detector regions | None | Trivial for synthetic signs (**100%** acc), but **1.01%** optical efficiency without efficiency loss. |
| **1** | **PCA** (Encoding / Decoding) | Verified (`d2_pca.py`) | 2+2 masks around `4×4` physical aperture bottleneck | Homodyne reference | **High feasibility.** Exact rank-$2k$ linear subspace (**0.0191** MSE vs. PCA-16 `0.0202` / PCA-32 `0.0121`); optical decoder is the bottleneck; low `1.59%` throughput. |
| **2** | **Deep Neural Operators (PINN / PDE)** | Verified (`d5_operator.py`, `d5b_operator_deep.py`) | `4f` lens–Fourier-mask–lens (linear); 2-stage + Kerr or OE `tanh` (nonlinear) | Homodyne (+ NL stage for nonlinear PDEs) | **Strongest physical fit for linear PDEs.** `96×96` masks hit **4.9%** broadband error (**5.3%** label-free Ritz, **97.2%** eff.). Nonlinear PDEs need nonlinear stages (**15.6%** hybrid OE vs. `3.9%` digital FNO-2D). |
| **3** | **ICA** (Blind Source Separation) | **Untested** (paper only) | Identical optical path to PCA; kurtosis loss offline | Homodyne reference | **High optical feasibility** (demixing is linear), but higher-order statistics must be computed electronically during offline training. |
| **4** | **Winner-Takes-All (WTA)** | Verified (`d4_wta.py`) | 3 masks synthesizing $I - \frac{\beta}{K}\mathbf{1}\mathbf{1}^\top$ + rectified square-law loop | Homodyne + OE feedback | **Feasible with feedback.** Fidelity **0.99992**, cuts iterations ~2× (`3.24` vs. `6.0` at 5% margin). Fails without homodyne (`36–46%` acc due to sign folding). |
| **5** | **Hopfield Associative Memory** | Verified (`d3_hopfield.py`) | 3 masks synthesizing $W_{\text{pinv}}$ on macro-pixels + `sign()` loop | Homodyne + OE feedback | **Feasible at small $N$, parameter-limited at large $N$.** `m=8` ($N=64$) matches digital exactly (**0.9999** fid.); `m=16` ($N=256$) hits phase-count ceiling (**0.55** fid.) yet still gets **86.7%** recall. |
| **6** | **BCM Learning Rule** | Verified in simulation (`d1_bcm.py`) | Forward × phase-conjugate backward beam $e = -2\operatorname{Im}(t a q)$ + normalized-share sliding threshold | In-situ interferometry + rewritable SLM | **Algorithmically viable, hardest hardware.** Adjoint matches autograd to **`2.45×10⁻⁷`**; normalized zero-mean BCM hits **90.0%** 5-seed mean unsupervised acc (up to **100%**), robust to 8-bit SLM & 50% gradient noise—but physical implementation requires layer-wise interferometric sensing. |
| **—** | **NVIDIA PhysicsNeMo** | Wrapper + FNO verified (`physicsnemo_bridge.py`) | Custom `Module` wrapper around `DiffractiveNet` + `FNO2d` reference | None (GPU for PhysicsNeMo) | Integration task, not an algorithm. Wrapper verified via `nn.Module` shim; live `physicsnemo` package install **untested** on CPU-only macOS. |

---

## 2. Per-Algorithm Detailed Findings

### 2.0 Baseline: Traffic-Sign Classifier (`d0_classify.py` · `results/d0_classify.json`)
- **Architecture:** `32×32` amplitude image upsampled to `64×64` → 3 phase masks (`12,288` phase neurons) → 10 square `6×6` detector regions; cross-entropy on normalized region energy.
- **Results:** **100.0%** test accuracy on 1,000 synthetic signs (both float32 and 8-bit quantized phase).
- **Limitations:** Synthetic signs (`odnn/signs.py`) are clean analytic templates with mild affine jitter and Gaussian noise ($\sigma = 0.05$). Detector efficiency is only **1.01%** (99% of light lands outside the 10 detector boxes). Real-world datasets (e.g., GTSRB) remain **untested**.

---

### 2.1 Rank 1 — Optical PCA Autoencoder (`d2_pca.py` · `results/d2_pca.json`)
- **Architecture:** 2 encoder phase masks → opaque screen with central $s \times s$ open window ($k = s^2$ complex pixels = $2k$ real degrees of freedom) → 2 decoder phase masks → balanced homodyne readout $\operatorname{Re}\{u e^{-i\theta}\}$ → scalar gain → `2×2` pixel binning to `32×32`.
- **Measured metrics (`k = 16`, 1,000 steps):**

| Variant | Test MSE | 8-bit Phase MSE | Explained Var. | Optical Eff. (Out / Bottleneck) | Reference PCA-16 / PCA-32 MSE |
|---|---:|---:|---:|---:|---:|
| Homodyne (`k=16`, plain) | **0.01908** | **0.01909** | `0.740` | `1.59%` / `3.46%` | `0.02022` / `0.01214` (uncentred) |
| Best linear decoder from optical code | **0.01438** | — | `0.804` | — | `0.01214` (uncentred PCA-32) |
| Intensity-only (`k=16`, 500 steps) | `0.02967` | `0.02968` | `0.596` | `15.84%` / `23.06%` | `0.02022` / `0.01214` |
| Homodyne + electronic bias (`k=16`, 500 steps) | `0.02103` | `0.02103` | `0.714` | `1.87%` / `3.57%` | `0.01980` / `0.01207` (centred) |

- **Key findings:**
  1. Probing the end-to-end effective linear matrix $W \in \mathbb{R}^{1024 \times 1024}$ confirms numerical rank is **exactly `32`** ($2k$, with singular value #33 at $4.69 \times 10^{-8}$).
  2. The least-squares digital decoder from the 32-number optical bottleneck code achieves `0.01438` MSE (`96.3%` of PCA-32 variance), proving the **optical encoder is near-optimal and the 2-mask optical decoder is the accuracy bottleneck**.
  3. Bottleneck sweep (`400` steps): `k=4` → `0.03465`, `k=9` → `0.02698`, `k=36` → `0.01546` (under-trained relative to `k=16` at 1,000 steps; `bias` run at 500 steps is likewise confounded).

---

### 2.2 Rank 2 — Deep Neural Operators: Linear & Nonlinear PDEs (`d5_operator.py`, `d5b_operator_deep.py`)

#### Part A: Linear Screened Poisson ($u - \kappa\nabla^2 u = f$, $\kappa = 4\text{ px}^2$)
In a `4f` optical relay (`lens – Fourier mask – lens`), the middle mask directly modulates spatial frequencies $H(k) = (1 + \kappa k^2)^{-1}$.

1. **Training bandwidth & loss study (`64×64` masks, 3 layers, `4f` init, `results/d5_operator.json`):**

| Test Input | Narrow + Data | Broad + Data | Broad + Deep-Ritz (label-free) | Broad + Residual (label-free) |
|---|---:|---:|---:|---:|
| Smooth GRF ($k_c=0.6$) | `6.3%` | `8.4%` | `6.8%` | `23.9%` |
| Broadband test ($k_c \in [0.3, 6]$) | `80.9%` | `16.0%` | `15.0%` | `26.4%` |
| Broadband central `32×32` | `78.7%` | `6.6%` | `6.9%` | `20.8%` |
| Point source (Green's fn.) | `298%` | `11.1%` | `10.2%` | `17.9%` |
| Near-white GRF ($k_c=6.0$) | `207%` | `26.7%` | `25.9%` | `31.7%` |
| Traffic sign (OOD) | `5.7%` | `3.4%` | `7.6%` | `32.6%` |

- **Findings:** Narrow-band training fails catastrophically out-of-band (`298%` point source); broadband training drops high-$k$ transfer-function RMS deviation from `0.225 → 0.004`. **Label-free Deep-Ritz energy** ($\frac{1}{2}\langle y, (1-\kappa\nabla^2)y\rangle - \langle f, y\rangle$) matches supervised training, whereas strong-form PDE residual loss overweights $k^4$ frequencies and distorts DC gain. Random initialization fails badly (`28.7%` at 3 masks; `82–99%` at 5 masks). Periodic spectral vs. Dirichlet finite-difference CG discrepancy sets an intrinsic reference floor of **`1.8%`**.

2. **Aperture vignetting hypothesis test (`results/d5b_operator_deep.json`):**
At $z=30\text{ mm}$, $\lambda=532\text{ nm}$, $p=16\ \mu\text{m}$, a Nyquist ray from the edge of the `64×64` input ($\pm 32\text{ px}$) diffracts laterally by $z\lambda/(2p) \approx 31\text{ px}$, leaving a `64×64` aperture (`~26%` broadband power loss). Embedding the fixed `64×64` input inside larger phase masks confirms this directly:

| Mask Aperture | Broadband Full (`data` / `Ritz`) | Centre `32²` (`data` / `Ritz`) | Point Source (`data` / `Ritz`) | Near-White (`data` / `Ritz`) | Traffic Sign (`data`) | Broadband Optical Eff. |
|---|---:|---:|---:|---:|---:|---:|
| `64 × 64` | `16.0%` / `15.0%` | `6.6%` / `6.9%` | `11.3%` / `10.1%` | `26.7%` / `25.9%` | `3.4%` | `74.0%` |
| **`96 × 96`** | **`4.9%`** / **`5.3%`** | **`2.3%`** / `3.4%` | `7.1%` / **`6.3%`** | `10.9%` / **`9.8%`** | **`0.77%`** | **`97.2%`** |
| `128 × 128` | `5.7%` / `9.5%` | `2.4%` / `6.3%` | `8.7%` / `11.4%` | `10.0%` / `12.5%` | `2.0%` | **`99.4%`** |

- **`96×96` masks (`1.5×` oversized) cut broadband error by >3×** and approach the `1.8%` discretization floor in the central `32×32` (`2.3%`), with `97.2%` optical efficiency. `128×128` reaches `99.4%` efficiency but slightly trails `96×96` at 500 steps due to steeper outer Fresnel-lens wrapping and `49,152` vs. `27,648` parameters.

#### Part B: Nonlinear 2D PDE ($u - 4\nabla^2 u + 1.5 u^3 = f$) vs. Digital FNO-2D (`results/d5b_operator_deep.json`)
Inputs span broadband spectra ($k_c \in [0.3, 3.0]$) and variable RMS amplitude $A \in [0.5, 3.5]$ so the cubic term varies ~340× in strength (Newton–PCG solver residual `6.59 × 10⁻⁷`; exact linear PDE fails by `78.0%` overall and `145.7%` at $A=4.0$).

| Architecture | Params | Mixed Test Rel. L2 | Centre `32²` | Low Amp ($A=0.5$) | High Amp ($A=4.0$) | PDE Residual | 8-bit Phase |
|---|---:|---:|---:|---:|---:|---:|---:|
| Single-pass Linear ODNN (3 masks) | `12,290` | `32.8%` | `28.2%` | `47.3%` | `37.5%` | `70.5%` | `32.8%` |
| 2-Stage All-Optical Kerr/Saturable ODNN | `24,580` | `24.8%` | `18.5%` | `30.1%` | `28.4%` | `58.2%` | `24.8%` |
| 2-Stage Hybrid OE ODNN (`data`) | `24,584` | **`15.6%`** | **`9.7%`** | `18.1%` | `18.6%` | `36.6%` | `15.7%` |
| 2-Stage Hybrid OE ODNN (label-free **Ritz**) | `24,584` | **`17.6%`** | **`10.2%`** | `23.7%` | `19.0%` | `32.3%` | `17.6%` |
| Digital **FNO-2D** (`modes=16, width=16`) | `263,009` | **`3.9%`** | `3.7%` | `4.6%` | `5.2%` | `15.3%` | — |

- **Key takeaway:** Passive Kerr/saturable attenuation genuinely improves over linear optics (`32.8% → 24.8%`) with zero electronics, and an optoelectronic `tanh` relay halves the error to **`15.6%`** (or **`17.6%`** completely label-free via nonlinear Deep-Ritz energy). Digital FNO-2D retains a ~4× accuracy lead due to 16 parallel latent channels (`10.7×` parameters) and zero `64×64` aperture vignetting.

---

### 2.3 Rank 3 — ICA Blind Source Separation *(Untested — Paper Analysis Only)*
- **Optical mapping:** Identical single-pass linear path as PCA (`d2_pca.py`), because linear demixing $s = W x$ is a matrix-vector product.
- **Training requirement:** Maximizing non-Gaussianity (kurtosis or negentropy) across output channels requires computing fourth-order statistics electronically during offline in-silico training. Not yet implemented or benchmarked.

---

### 2.4 Rank 4 — Optical Winner-Takes-All (`d4_wta.py` · `results/d4_wta.json`)
- **Architecture:** 10 competing channels encoded on `6×6` patches → 3 phase masks synthesizing lateral inhibition $W = I - \frac{0.85}{10}\mathbf{1}\mathbf{1}^\top$ → balanced homodyne readout → rectified square-law normalization $x \leftarrow \max(z, 0)^2 / \sum \max(z, 0)^2$ fed back to the input plane.
- **Synthesis:** Fidelity **`0.99992`** (8-bit: `0.99991`), Frobenius error **`0.89%`**, detector efficiency **`9.1%`** (plane `61.0%`).
- **Measured competition benchmark (200 trials per margin):**

| Top-1 vs Top-2 Margin | Pure Square-Law ($W=I$) Acc / Iters | Digital WTA Acc / Iters | Optical WTA (Homodyne) Acc / Iters | Optical WTA (8-bit) Acc / Iters | Optical Intensity-Only Acc / Iters |
|---:|---|---|---|---|---|
| **1%** | `100%` / `8.0` | `100%` / `5.0` | **`86.0%`** / `5.2` | `86.0%` / `5.1` | `40.0%` / `12.0` (0% conv.) |
| **2%** | `100%` / `7.0` | `100%` / `4.2` | **`100%`** / **`4.5`** | `100%` / `4.5` | `36.0%` / `12.0` (0% conv.) |
| **5%** | `100%` / `6.0` | `100%` / `3.0` | **`100%`** / **`3.2`** | `100%` / `3.2` | `40.0%` / `12.0` (0% conv.) |
| **10%** | `100%` / `5.2` | `100%` / `2.7` | **`100%`** / **`2.9`** | `100%` / `2.9` | `46.0%` / `12.0` (0% conv.) |
| **20%** | `100%` / `4.7` | `100%` / `2.0` | **`100%`** / **`2.0`** | `100%` / `2.0` | `100%` / `12.0` (0% conv.) |

- **Key insights:** (1) Optical lateral inhibition cuts feedback round-trips nearly in half; (2) the `0.89%` optical synthesis residual creates an honest precision floor right around `1%` input margin; (3) removing homodyne reference causes sign folding under $|u|^2$ and breaks convergence; (4) cascading directly onto the noisy traffic-sign classifier ($\sigma = 0.35$) sharpens top-1 energy share from **`30.2% → 99.91%`** in **`1.47` iterations** (`99.7%` argmax agreement).

---

### 2.5 Rank 5 — Optical Hopfield Associative Memory (`d3_hopfield.py` · `results/d3_hopfield.json`)
- **Architecture:** $N = m^2$ bipolar macro-pixels ($\pm 1$ via $0/\pi$ phase) → $L$ phase masks synthesizing zero-diagonal Kanter–Sompolinsky pseudo-inverse weights $W_{\text{pinv}}$ → balanced homodyne block average → `sign()` optoelectronic feedback.
- **Depth & parameter-capacity study (`P = 6` correlated traffic signs):**

| Grid ($N$ neurons) | Layers ($L$) | Phase Params vs. Matrix Entries | Matrix Fidelity (Float / 8-bit) | Optical Eff. | 20%-Flip Exact Recall (Opt / Dig) |
|---|---:|---:|---:|---:|---:|
| `m = 8` (`N = 64`) | `1` | `4,096` vs. `4,096` | `0.6544` / `0.6524` | `54.2%` | `49.2%` / `51.7%` |
| `m = 8` (`N = 64`) | `2` | `8,192` vs. `4,096` | `0.9861` / `0.9855` | `32.3%` | `51.7%` / `51.7%` |
| **`m = 8` (`N = 64`)** | **`3`** | `12,288` vs. `4,096` | **`0.9999`** / `0.9998` | `31.1%` | `51.7%` / `51.7%` |
| `m = 16` (`N = 256`) | `3` | `12,288` vs. `65,536` | **`0.5536`** / `0.5535` | `9.8%` | **`86.7%`** / `91.1%` |
| `m = 16` (`N = 256`) | `4` | `16,384` vs. `65,536` | **`0.5919`** / `0.5917` | `5.5%` | `84.4%` (`8b: 87.8%`) / `91.1%` |

- **Capacity sweep (`m = 8, L = 3`):** At `P = 4`, Optical Pseudo-inverse matches digital identically: **100%** at 10% flips, **99.0%** at 20% flips (vs. **50.0%** digital Hebbian), **97.0%** at 30% flips. Above `P = 6` on `8×8`, recall drops for *both* digital and optical identically (`49.3%` at `P=6`, `14.0%` at `P=10` under 20% flips) because the synthetic traffic signs are highly correlated (mean off-diagonal correlation `0.60`, and `stop`/`no-entry` binarize identically at `0.35`).
- **Key insight:** Optical Hopfield is **exact** when trainable phase pixels exceed $N^2$ (`m=8`, `L=3`), and gracefully degrades rather than collapsing when under-parameterized (`m=16`, `0.55` fidelity still gives `86.7%` recall).

---

### 2.6 Rank 6 — In-Situ Optical BCM Learning (`d1_bcm.py` · `results/d1_bcm.json`)
- **Physical learning mechanism:** Because free-space angular-spectrum propagation is complex-symmetric ($\mathcal{P}^\top = \mathcal{P}$) and phase masks are reciprocal, injecting the phase-conjugated detector teaching beam $q_{\text{det}} = (\sum_c \alpha_c R_c u_{\text{out}})^*$ backward through the exact same passive stack delivers $q_l$ to mask $l$, where local optical interference gives the exact gradient with zero digital backpropagation:
  $$e_{l,j} = -2\operatorname{Im}\!\big(t_{l,j} a_{l,j} q_{l,j}\big) = \frac{\partial J}{\partial \phi_{l,j}}$$
  Verified against PyTorch autograd to **`rel_l2_err = 2.45 × 10⁻⁷`** (`cosine_similarity = 1.000001`).
- **Unsupervised 4-class traffic-sign results (`stop`, `yield`, `ahead`, `priority`, zero labels):**

| Variant | Unsupervised Perm. Acc | Distinct Classes | Mean Selectivity | Detector Eff. |
|---|---:|---:|---:|---:|
| Unnormalized intensity BCM (raw `[0, 1]`) | `25.0%` (collapse) | `2 / 4` | `0.316` | `1.25%` |
| Normalized-share BCM ($y_c = E_c/\sum E_j$, raw `[0, 1]`) | `75.0%` | `4 / 4` | `0.779` | `3.93%` |
| **Normalized-share BCM (zero-mean signs, seed 0)** | **`100.0%`** | **`4 / 4`** | **`0.986`** | `3.57%` |
| — *5-seed check (seeds 0–4)* | **`90.0%` mean** (`75–100%`) | **`4 / 4` all seeds** | **`0.915`** | — |
| Normalized BCM + **8-bit SLM updates every step** | **`100.0%`** | `4 / 4` | `0.902` | `2.15%` |
| Normalized BCM + **20% RMS gradient noise** | **`100.0%`** | `4 / 4` | `0.984` | `3.65%` |
| Normalized BCM + **50% RMS gradient noise** | **`100.0%`** | `4 / 4` | `0.984` | `3.67%` |
| In-situ optical adjoint (supervised CE, zero autograd) | `100.0%` | `4 / 4` | `0.996` | `4.51%` |
| Digital backpropagation baseline (supervised CE) | `100.0%` | `4 / 4` | `0.931` | `2.90%` |

- **Key insights:** (1) Naive unnormalized intensity BCM collapses on shared unitary phase masks due to DC brightness competition; normalizing detector shares with $y_0 = 1/K$ turns 1-hot class selectivity into a stable fixed point while punishing multi-class dominance with LTD. (2) Momentum (`0.9`) with small phase steps (`0.005 rad`) makes in-situ optical BCM surprisingly resilient to both 8-bit SLM quantization and 50% interferometric gradient noise. (3) The barrier remains **hardware complexity**: measuring $a_l \cdot q_l$ interferometrically at every mask plane and updating 3 SLMs per batch is far more complex than offline-trained static masks.

---

### 2.7 Framework Integration — NVIDIA PhysicsNeMo (`odnn/physicsnemo_bridge.py`)
- `PhysicsNeMoDiffractiveOperator` subclasses `physicsnemo.Module` (with `MetaData`) when installed and falls back cleanly to `torch.nn.Module` otherwise, supporting `(B, 1, H, W)` tensors and oversized masks (`mask_n > field_n`).
- **Untested:** Actual installation and GPU execution of `physicsnemo` on CUDA hardware (verified via `nn.Module` shim on Apple Silicon CPU).

---

## 3. Open Limitations & Recommended Next Steps

1. **Synthetic vs. real data (Untested):** All vision demos (`d0`, `d1`, `d2`, `d3`) use procedural traffic signs (`odnn/signs.py`). Validating on GTSRB or natural grayscale datasets requires download approval.
2. **Hardware-aware robust training (Untested):** All masks were trained for ideal alignment; dragging the wavelength, spacing, or lateral-shift sliders in `demo/index.html` visibly degrades accuracy. Differentiable misalignment/noise augmentation + optical-efficiency regularization would directly quantify benchtop manufacturability.
3. **Oversized masks on nonlinear hybrid ODNN (Untested):** Combining `96×96` masks with the 2-stage hybrid OE operator (`d5b`) should close much of the full-plane (`15.6%`) vs. central (`9.7%`) gap on the cubic PDE.
4. **ICA (`Rank 3`, Untested):** Can be added directly on top of the `d2_pca.py` optical path if full 6-of-6 prototype coverage is desired.
5. **Web UI audit (Partially tested):** Verified live at desktop width in Chromium via `http://localhost:8765/`; phone width, light theme, and published artifact copy remain unchecked.
