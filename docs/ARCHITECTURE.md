# Architecture & Physical Simulation Reference

This document explains the scalar diffraction physics, module layout, and dual-runtime (PyTorch + JavaScript) verification pipeline in `odnn-prototypes`.

---

## 1. Physical Model (`odnn/core.py`)

Each optical stage consists of $L$ trainable phase-only diffractive layers separated by free-space propagation distance $z$:

$$\text{input } u_0 \xrightarrow{\;\mathcal{P}(z)\;} a_0 \xrightarrow{\;\times e^{i\phi_0}\;} v_0 \xrightarrow{\;\mathcal{P}(z)\;} \cdots \xrightarrow{\;\times e^{i\phi_{L-1}}\;} v_{L-1} \xrightarrow{\;\mathcal{P}(z)\;} u_{\text{out}}$$

### Band-Limited Angular Spectrum Propagation
`Optics.kernel(z)` implements the exact scalar Rayleigh–Sommerfeld transfer function in spatial frequency coordinates $(f_x, f_y)$ with carrier $\exp(i 2\pi z / \lambda)$ factored out:

$$H(f_x, f_y; z) = \exp\!\left(i 2\pi z \left[\sqrt{\lambda^{-2} - f_x^2 - f_y^2} - \lambda^{-1}\right]\right) \cdot \mathbb{1}_{\text{prop}} \cdot \mathbb{1}_{|f_x|, |f_y| < f_{\max}}$$

- **Evanescent cutoff:** $\mathbb{1}_{\text{prop}}$ zeros out non-propagating modes ($\lambda^{-2} - f_x^2 - f_y^2 \le 0$).
- **Matsushima & Shimobaba band limit:** $f_{\max} = \left[\lambda \sqrt{(2\,\Delta f\, z)^2 + 1}\right]^{-1}$ prevents circular aliasing of the quadratic chirp on the padded FFT grid (`g = n + 2 * pad`).
- **Finite-aperture cropping (`propagate`):** Every step zero-pads the `n × n` field to `g × g`, multiplies by $H$ in Fourier space, and crops back to `n × n`. Light diffracting outside the aperture is physically lost (which naturally models aperture vignetting).

### Diffraction Spread & Oversized Masks
For default parameters ($\lambda = 532\text{ nm}$, $p = 16\ \mu\text{m}$, $z = 30\text{ mm}$), the single-pixel Nyquist half-angle is $\theta_{\max} = \lambda / (2p) \approx 0.0166\text{ rad}$, producing a lateral spread per stage of:

$$\Delta x \approx z \cdot \frac{\lambda}{2p} \approx 0.50\text{ mm} \approx 31\text{ pixels}$$

- Across a `64×64` aperture (`1.024 mm`), every pixel's diffraction cone covers the full next mask (fully connected optical layer).
- However, high-frequency rays originating near the edge of a `64×64` input ($\pm 32\text{ px}$) spread up to $\pm 63\text{ px}$ at mask 1. Enlarging the phase masks to `96×96` or `128×128` via `PhysicsNeMoDiffractiveOperator` captures those rays, lifting broadband PDE optical efficiency from `74.0%` to `97.2%` (`96×96`) / `99.4%` (`128×128`).

### Physics-Informed `4f` Initialization
Setting `init="4f"` initializes the first and last masks with thin-lens quadratic phases (`lens_phase`, focal length $f = z = 30\text{ mm}$):

$$\phi_{\text{lens}}(x, y) = -\frac{\pi (x^2 + y^2)}{\lambda f} \pmod{2\pi}$$

Mask 1 maps the input plane into its optical Fourier transform at mask 2; mask 2 applies a spatial-frequency filter; mask 3 transforms back to an inverted image $u(-x, -y)$ at the detector plane (corrected for free by reading the camera upside-down).

### Readouts & Transfer-Matrix Synthesis
- **Intensity (`region_energy`):** $\sum_{x \in R_c} |u_{\text{out}}(x)|^2$ — nonnegative, quadratic nonlinearity, no reference beam.
- **Balanced homodyne (`homodyne`):** $\operatorname{Re}\{u_{\text{out}} e^{-i\theta}\}$ — physically realized by interfering $u_{\text{out}}$ with a phase-locked reference beam $r e^{i\theta}$ and subtracting two balanced photodiodes: $(|u+r|^2 - |u-r|^2)/(4r)$. Yields signed, field-linear outputs.
- **Transfer-matrix synthesis (`transfer_matrix`, `matrix_fidelity`, `fit_operator`):** Computes $T_{o,i} = \langle \text{out}_o \mid \text{net} \mid \text{in}_i \rangle$ between orthogonal spatial modes (`detector_regions` or `block_modes`) and optimizes phase masks to maximize $|\langle T, W \rangle|^2 / (\|T\|^2 \|W\|^2)$ plus an optional logarithmic power-efficiency term (`eff_weight`). Used by `d4_wta.py` and `d3_hopfield.py`.
- **Optical phase-conjugate adjoint (`demos/d1_bcm.py`):** Exploits complex symmetry $\mathcal{P}^\top = \mathcal{P}$ (since $H(-f) = H(f)$) and mask reciprocity so a backward phase-conjugate beam $q_{\text{det}} = g_{\text{out}}^*$ computes exact local gradients $e_{l,j} = -2\operatorname{Im}(t_{l,j} a_{l,j} q_{l,j})$ without autograd.

---

## 2. Module Overview

| Module | Responsibility |
|---|---|
| `odnn/core.py` | Core scalar diffraction, `Optics`, `DiffractiveNet`, `lens_phase`, mode builders, detectors, homodyne, and `fit_operator`. |
| `odnn/signs.py` | Deterministic analytic 10-class traffic-sign renderer (`templates`, `make_signs`), with English and Traditional Chinese labels. |
| `odnn/physicsnemo_bridge.py` | `PhysicsNeMoDiffractiveOperator` (subclasses `physicsnemo.Module` when available, otherwise `nn.Module` shim) with oversized-mask padding/cropping, plus `FNO2d` (`SpectralConv2d` + $1\times 1$ bypass + GELU). |
| `demos/common.py` | Path constants, `seed_all`, matplotlib styling, `save_metrics`, `save_export`, and little-endian base64 packing (`arr`). |
| `demos/d0..d5b_*.py` | Self-contained, deterministically seeded experiment scripts writing `results/*.json`, `results/*.png`, and `results/export/*.json`. |
| `demos/build_demo_data.py` | Quantizes exported masks to 8-bit SLM levels (`0..255`), bundles them into `demo/data.js`, and computes PyTorch reference numbers in `demo/parity.json`. |
| `demo/odnn_sim.js` | Dependency-free JavaScript mirror of `odnn/core.py` (in-place radix-2 2D FFT, band-limited angular spectrum, phase quantization, wavelength/spacing/shift hardware-error modeling, screened-Poisson spectral solver). |
| `demo/index.html` | Single-page interactive optical bench (HTML fragment compatible with both standalone local HTTP serving and private artifact embedding). |
| `demo/parity_test.js` | Node test harness comparing `odnn_sim.js` outputs against `demo/parity.json` across all five exported optical models. |

---

## 3. Dual-Runtime Export & Parity Pipeline

```mermaid
flowchart LR
    A["demos/d0, d2, d3, d4, d5\n(PyTorch float32 training)"] --> B["results/export/*.json\n(float32 masks + samples)"]
    B --> C["demos/build_demo_data.py\n(8-bit quantisation + PyTorch eval)"]
    C --> D["demo/data.js\n(window.ODNN_DATA, 408 KB)"]
    C --> E["demo/parity.json\n(PyTorch 8-bit reference outputs)"]
    D --> F["demo/index.html + demo/odnn_sim.js\n(live browser simulation)"]
    D --> G["node demo/parity_test.js"]
    E --> G
    G --> H["Pass: worst rel. dev. 4.91e-6 < 2e-3"]
```

### Parity Coverage (`demo/parity_test.js`)
Every time `build_demo_data.py` runs, `node demo/parity_test.js` checks:
1. **Classifier:** Detector region energies across 30 test signs (`30/30` correct, dev. `1.50e-6`).
2. **PCA Autoencoder:** Full 1,024-pixel reconstruction of image 0 and MSE across 20 test images (dev. `1.50e-6`).
3. **PDE Operator:** Relative L2 error across 4 models × 14 inputs = 56 cases (dev. `4.91e-6`).
4. **Winner-Takes-All:** Homodyne channel projections across 4 competition margin presets (dev. `4.91e-6`).
5. **Hopfield Memory:** Homodyne `8×8` macro-pixel fields across all 6 stored patterns (dev. `4.91e-6`).

---

## 4. Experimental & Engineering Conventions

- **Metrics as source of truth:** All numbers cited in docs and UI originate from `results/*.json`.
- **Train / validation / test separation:** Hyperparameter exploration uses separate validation seeds (`seed=3` or `seed=13`), never the reported test seeds (`seed=2` or `seed=12`).
- **8-bit SLM checks:** Every optical prototype evaluates 8-bit phase quantization ($256$ levels in $[0, 2\pi)$) to verify deployability on physical spatial light modulators.
- **No silent external downloads:** Datasets are procedurally generated (`odnn/signs.py`, GRFs) unless the user explicitly approves downloading external corpora (e.g., GTSRB).
