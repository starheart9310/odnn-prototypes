# ODNN prototypes: handoff

Snapshot date: 2026-11-28. Everything below was produced in one working session and is in this folder.
Paste the "Start-off prompt" section to the next agent; the rest of this file is the reference it points to.

---

## Start-off prompt

You are taking over a research-prototype project on **optical diffractive neural networks (ODNN)**. The
project folder is the unpacked zip you have been given; read `HANDOFF.md` in its root first, then
`odnn/core.py`. Do not redo finished work, and do not re-derive the results listed in the handoff:
they have been reproduced twice.

**What the user asked for (original words, Traditional Chinese):**

> 我想看看如何使用ODNN實現下列的演算法：BCM theory (learning)、PCA/ICA image analysis
> (encoding/decoding)、Hopfield Neural Network (associative memory)、Winner-Takes-All network
> (decision making)、Deep neural operators (PINN)、NVIDIA PhysicsNeMo (PIML)。
> 請評估可行性，希望有一個能demo的prototype。

Their framing: diffraction itself is the computation. Free-space propagation (angular spectrum) is a
fixed fully connected layer, phase masks are the trainable weights, detector intensity is the only
nonlinearity, each pixel is a neuron. Base task is image classification, with traffic signs in place of
MNIST.

**Where it stands:**

- Done and verified: baseline traffic-sign classifier, PCA optical autoencoder (rank 1), linear-PDE
  neural operator including a broadband retrain (rank 2), and an interactive browser demo of all three.
- Not started: ICA (rank 3), Winner-Takes-All (rank 4), Hopfield (rank 5), BCM (rank 6), PhysicsNeMo
  integration. Designs for each are sketched in the handoff but none has been built or tested.
- The user declined to continue with ICA in the previous session and handed the project to you instead.
  **Ask them what they want next before building anything.** Do not assume ICA.

**How to work with this user:**

- They write in Traditional Chinese and sometimes English. Reply in the language of their latest message.
- They redirect often and prefer evaluation before building: when they asked for all six, they stopped
  the build and asked for a feasibility ranking first.
- Report honestly. State what failed and what was not checked. Every number in the handoff is measured;
  keep it that way and label anything untested as untested.
- Downloading datasets (for example GTSRB) needs their explicit permission. The current dataset is
  synthetic for that reason.

**First steps:** recreate the Python environment (see "Environment"), run `node demo/parity_test.js` to
confirm the checkout is intact (it needs no Python), then ask the user for direction.

---

## Environment

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Versions used: Python 3.12.13, torch 2.15.0, numpy 2.5.5, matplotlib 3.11.2. CPU only (Apple Silicon Mac),
no GPU needed. Node is used only for `demo/parity_test.js`.

Run every demo from inside `demos/`:

```bash
cd demos
../.venv/bin/python d0_classify.py        # ~80 s
../.venv/bin/python d2_pca.py             # ~4 min   (--explore uses a validation split, writes nothing)
../.venv/bin/python d5_operator.py        # ~9 min   (15 training runs)
../.venv/bin/python build_demo_data.py    # packs masks into demo/data.js and demo/parity.json
cd .. && node demo/parity_test.js         # JS simulator vs PyTorch, must exit 0
```

All scripts are seeded and deterministic on this machine: reruns reproduced every metric exactly.

## File map

| Path | What it is |
|---|---|
| `odnn/core.py` | Optics library. `Optics` dataclass, band-limited angular-spectrum kernel, `propagate`, `DiffractiveNet`, `lens_phase`, detectors, `homodyne`, transfer-matrix fitting (`transfer_matrix`, `matrix_fidelity`, `fit_operator`) |
| `odnn/signs.py` | Procedural 10-class traffic-sign dataset, `make_signs(n_per_class, size=32, seed, jitter, noise)` |
| `demos/common.py` | Paths, `arr()` base64 packing, `save_export`, `save_metrics`, `savefig`, `seed_all` |
| `demos/d0_classify.py` | Baseline classifier |
| `demos/d2_pca.py` | PCA optical autoencoder (written by an Opus subagent, reviewed and rerun) |
| `demos/d5_operator.py` | PDE neural operator (subagent original, then extended with broadband training and the Ritz loss) |
| `demos/build_demo_data.py` | Builds the browser demo's data and the parity reference |
| `demo/index.html` | Interactive demo page (HTML fragment, see "Demo page") |
| `demo/odnn_sim.js` | JavaScript port of the optics, used by the page and by Node |
| `demo/parity_test.js`, `demo/parity.json` | Checks JS against PyTorch |
| `results/*.json` | Metrics for each demo. Source of truth for every number here |
| `results/*.png` | Figures |
| `results/export/*.json` | Trained masks and test samples (float32, base64) |
| `results/classify.pt` | Classifier state dict |
| `scratch/explore_broad.py` | Exploration script that preceded the broadband retrain. Validation split only, kept for the record |
| `.claude/launch.json` | Local preview server config for the demo page (port 8765) |

## Optics defaults

Wavelength 532 nm, pixel pitch 16 µm, 64 × 64 masks, zero padding 32 per side (128 grid), layer spacing
30 mm. Aperture is 1.02 mm. One pixel's diffraction cone fills the whole aperture after 30 mm, so each
layer is fully connected. A lens of f = 30 mm puts the Fourier plane exactly across the aperture, which
is what the `'4f'` initialisation uses (lens, free mask, lens).

Readouts: intensity `|u|²`, or balanced homodyne `Re{u e^{-iθ}}` for signed linear output.

## Results

### Baseline classifier (`d0_classify.py`)

3 masks, 12,288 phase neurons, 10 detector regions, cross-entropy on normalised region energy.
Test accuracy 100% on 1,000 synthetic signs; 8-bit phase also 100%. Only 1.0% of the light lands on the
detectors. The dataset is easy and synthetic, so this validates the pipeline and nothing more.

### PCA optical autoencoder (`d2_pca.py`)

2 encoder masks, a screen with a 4 × 4 open window (k = 16 pixels), 2 decoder masks, homodyne readout,
2 × 2 binning to 32 × 32.

- Test MSE 0.01908. Uncentred PCA-16 is 0.02022, PCA-32 is 0.01214. The 16 complex pixels carry 32 real
  numbers, so the fair reference lies between the two.
- Explained variance 0.740 (PCA-16 0.725, PCA-32 0.835). Effective matrix rank is exactly 32.
- The best linear decoder from the optical code reaches MSE 0.01438, so the encoder is good and the
  **optical decoder is the bottleneck**.
- Optical efficiency 1.59% (bottleneck transmission 3.46%).
- 8-bit phase: 0.01909. Intensity-only readout: 0.02967.
- Sweep: k = 4 gives 0.03465, k = 9 gives 0.02698, k = 36 gives 0.01546 (likely undertrained at 400 steps).
- A bias variant got 0.02103 against centred PCA-16 at 0.01980, but with half the training steps, so that
  comparison is confounded.

### Linear-PDE neural operator (`d5_operator.py`)

Problem: `u − κ∇²u = f` on 64 × 64, κ = 4 px², exact solution `û = f̂ / (1 + κk²)`. Input f is a signed
real amplitude; output is homodyne with learnable θ and gain, camera image flipped.

Three losses: `data` (MSE against the spectral solution), `physics` (label-free strong-form PDE
residual), `ritz` (label-free Deep-Ritz energy `½⟨y,(1−κ∇²)y⟩ − ⟨f,y⟩`).
Two training sets: `narrow` (GRF with k_c = 0.6) and `broad` (k_c log-uniform in [0.3, 6]).

Selected models are all 3 masks with 4f initialisation. Relative L2 error, full plane:

| Test input | narrow, data | broad, data | broad, Ritz | broad, residual |
|---|---|---|---|---|
| smooth GRF k_c = 0.6 | 6.3% | 8.4% | 6.8% | 23.9% |
| broadband test set | 80.9% | 16.0% | 15.0% | 26.4% |
| broadband, central 32 × 32 | 78.7% | 6.6% | 6.9% | 20.8% |
| point source | 298% | 11.1% | 10.2% | 17.9% |
| near-white GRF k_c = 6 | 207% | 26.7% | 25.9% | 31.7% |
| traffic sign | 5.7% | 3.4% | 7.6% | 32.6% |

Findings:

- The original out-of-band failure was a training-data problem. Broadband training fixed it
  (high-k transfer-function RMS deviation 0.225 → 0.004).
- The Ritz loss needs no solution data and matches supervised training. The strong-form residual loss
  over-weights the highest frequencies and gets the low-k gain wrong.
- Changing the loss alone does not help: narrow + Ritz still gives 286% on the point source.
- 4f initialisation is essential. Random init reaches 29% (3 masks) and fails outright with 5 masks.
- 5 masks are worse than 3 here (broadband 21.5%), and the 5-mask residual run collapsed (99.6%).
- Remaining error is aperture vignetting: 26% of broadband light leaves the aperture regardless of
  training, and 2.5× more steps changed nothing. **Untested fix:** make the masks larger than the input
  field.
- Narrow-band label-free residual training: 11.1% on smooth input, 101% on the point source.
- The periodic spectral reference and a Dirichlet finite-difference solve differ by 1.8%, so full-plane
  errors below that are not meaningful.
- 8-bit phase costs under 0.2 percentage points everywhere.

## Demo page

Published as a private artifact: https://claude.ai/artifact/699LuFdfewP3bg91hcopqM
(owned by the user's account; a new session must pass that URL when republishing, or it creates a
separate artifact).

`demo/index.html` is an HTML fragment with no doctype, by the artifact's publishing contract. It loads
`odnn_sim.js` and `data.js` from the same folder, so it also runs from a local static server:

```bash
python3 -m http.server 8765 --directory demo
```

Four tabs: sign classifier, PCA encode/decode, PDE operator, feasibility ranking. A shared "hardware
error" panel varies phase bit depth, wavelength, layer spacing and lateral shift of the second mask.
The page uses 8-bit masks, so its numbers differ slightly from the float results above (point source
shows 11.9%, not 11.1%).

The JS simulator matches PyTorch to a worst relative deviation of 5 × 10⁻⁶ over 30 classifier samples,
20 PCA images and 56 operator cases.

**Not checked:** phone width, light theme, and the published copy itself. It was viewed only locally,
in dark mode, at desktop width.

## Feasibility ranking and unbuilt designs

Ranking delivered to the user: PCA > linear-PDE operator > ICA > WTA > Hopfield > BCM. PhysicsNeMo is a
framework, so it is an integration task and sits outside the ranking. Ranks 3 to 6 are analysis only.

- **ICA.** Same optical path as PCA. Blind demixing is a linear transform, so it is optically feasible.
  Objective would be a kurtosis (non-Gaussianity) measure on homodyne outputs, computed in software.
- **Winner-Takes-All.** Square-law detection plus a normalising feedback loop `x ← x² / Σx²`, with the
  optics providing lateral inhibition (`I − (β/K)·11ᵀ`, or a DC block). Needs an optoelectronic loop for
  gain and iteration.
- **Hopfield.** Synthesize the pseudo-inverse weight matrix optically on 16 × 16 macro-pixels
  (`block_modes`, `fit_operator` in `core.py` exist for this), then a homodyne sign loop back to the
  input. Capacity and weight fidelity are the open risks.
- **BCM.** Local eligibility `e_j = −2 Im(t_j a_j b_j)`: forward field times the phase-conjugate field
  back-propagated from the detector (in-situ adjoint), with a sliding threshold `θ = E[y²] / y₀`.
  Needs in-situ field measurement and rewritable masks. Hardest.
- **PhysicsNeMo.** Wrap `DiffractiveNet` as a custom Module and use an FNO as a digital baseline. An ODNN
  layer is roughly an FNO layer without the intermediate nonlinearity. Installation on this machine was
  never attempted.

## Open items

1. The user's choice of what to build next (see start-off prompt).
2. Masks larger than the input field, to test the vignetting explanation for the operator.
3. A consolidated written feasibility report, if the user wants one beyond the demo page's ranking tab.
4. An earlier question to the user, "do you have a specific application in mind?", was never answered.
5. Real traffic-sign photos (GTSRB) in place of the synthetic set. Needs download permission.
6. Cosmetic: a harmless PyTorch `float()` on a grad tensor warning in `d0_classify.py` and `d2_pca.py`.
