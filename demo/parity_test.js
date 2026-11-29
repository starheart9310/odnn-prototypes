/* Checks the JavaScript optical simulator against PyTorch reference outputs (demo/parity.json)
 * across all 9 optical models (5 Neurophysics primitives + 4 restored application benchmarks):
 *   1. Neural Cable Equation (4f optical operator)
 *   2. Lateral Inhibition & Winner-Takes-All
 *   3. Optical Hopfield Associative Memory — geometric attractors (L=3 and L=1)
 *   4. V1 Orientation Selectivity via Optical BCM (converged, collapsed, opticalAdjoint)
 *   5. Continuous Ring Attractor
 *   6. 10-Class Traffic-Sign Classifier (d0)
 *   7. Optical PCA Autoencoder (d2)
 *   8. Multi-Template PDE Neural Operator — 14 inputs × 4 models (d5)
 *   9. Optical Hopfield Associative Memory — 6 traffic signs (d3)
 *
 * Run: node demo/parity_test.js
 */
const fs = require("fs"), path = require("path");
const S = require("./odnn_sim.js");
const window = {};
eval(fs.readFileSync(path.join(__dirname, "data.js"), "utf8"));
const D = window.ODNN_DATA, P = JSON.parse(fs.readFileSync(path.join(__dirname, "parity.json"), "utf8"));
const n = D.optics.n, K = S.makeKernel(D.optics);

let worst = 0;
const track = (a, b) => { worst = Math.max(worst, Math.abs(a - b) / (Math.abs(b) + 1e-6)); };
const levels = (b64, layers) => {
  const raw = S.b64bytes(b64);
  return Array.from({ length: layers }, (_, l) => S.maskPhases(raw.subarray(l * n * n, (l + 1) * n * n), n, {}));
};

// 1. Neural Cable Equation
{
  const C = D.cable;
  const raw = S.b64bytes(C.inputs), i16 = new Int16Array(raw.buffer, raw.byteOffset, raw.length / 2);
  for (const key of C.order) {
    const m = C.models[key], ph = levels(m.phase, m.layers), errs = [];
    for (let i = 0; i < C.presets.length; i++) {
      const u = S.field(n);
      for (let j = 0; j < n * n; j++) {
        u.re[j] = Math.fround(Math.fround(i16[i * n * n + j] / 32767) * Math.fround(C.scales[i]));
      }
      const y = S.homodyne(S.runStack(u, ph, K), m.theta, m.gain, true);
      const e = S.relL2(y, S.solveScreenedPoisson(u.re, n, C.kappa));
      track(e, P.cable_rel_l2[key][i]);
      errs.push((e * 100).toFixed(1) + "%");
    }
    console.log(`cable [${key}]: ${errs.join(", ")}`);
  }
}

// 2. Winner-Takes-All lateral inhibition
{
  const W = D.wta, ph = levels(W.phase, W.layers);
  for (let i = 0; i < W.presets.length; i++) {
    const x = W.presets[i], u = S.field(n);
    W.boxes.forEach(([x0, y0, s], k) => {
      for (let yy = y0; yy < y0 + s; yy++) for (let xx = x0; xx < x0 + s; xx++) u.re[yy * n + xx] = x[k];
    });
    const out = S.runStack(u, ph, K), h = S.homodyne(out, W.theta, 1, false);
    W.boxes.forEach(([x0, y0, s], k) => {
      let sum = 0;
      for (let yy = y0; yy < y0 + s; yy++) for (let xx = x0; xx < x0 + s; xx++) sum += h[yy * n + xx];
      track(sum / (s * s), P.wta_step1_homodyne[i][k]);
    });
  }
  console.log(`wta: ${W.presets.length} presets checked, worst rel. dev ${worst.toExponential(2)}`);
}

// 3. Hopfield Associative Memory (L=3 and L=1)
{
  const H = D.hopfield, raw = S.b64bytes(H.patterns);
  const pats = new Int8Array(raw.buffer, raw.byteOffset, raw.length);
  const m = H.m, blk = n / m;
  for (const mk of ["L3", "L1"]) {
    const mod = H.models[mk], ph = levels(mod.phase, mod.layers);
    for (let i = 0; i < H.p; i++) {
      const pat = Float64Array.from(pats.subarray(i * m * m, (i + 1) * m * m));
      const u = S.amplitudeField(pat, m, n);
      const h = S.homodyne(S.runStack(u, ph, K), mod.theta, 1, false);
      for (let by = 0; by < m; by++) for (let bx = 0; bx < m; bx++) {
        let sum = 0;
        for (let dy = 0; dy < blk; dy++) for (let dx = 0; dx < blk; dx++) sum += h[(by * blk + dy) * n + bx * blk + dx];
        track(sum / (blk * blk), P.hopfield_step1_field[mk][i][by * m + bx]);
      }
    }
  }
  console.log(`hopfield: L3 & L1 across ${H.p} canonical patterns checked, worst rel. dev ${worst.toExponential(2)}`);
}

// 4. V1 Optical BCM (oriented Gabor gratings)
{
  const B = D.bcm;
  function makeGabor(angleDeg, phaseRad) {
    const img = new Float64Array(n * n);
    const th = angleDeg * Math.PI / 180;
    const c = Math.cos(th), s = Math.sin(th);
    let mean = 0;
    for (let y = 0; y < n; y++) {
      const yy = -1 + 2 * y / (n - 1);
      for (let x = 0; x < n; x++) {
        const xx = -1 + 2 * x / (n - 1);
        const env = Math.exp(-(xx * xx + yy * yy) / (2 * B.sigma * B.sigma));
        const u = xx * c + yy * s;
        const v = env * Math.cos(2 * Math.PI * B.freq * u + phaseRad);
        img[y * n + x] = v;
        mean += v;
      }
    }
    mean /= (n * n);
    let rms = 0;
    for (let i = 0; i < n * n; i++) { img[i] -= mean; rms += img[i] * img[i]; }
    rms = Math.sqrt(rms / (n * n)) + 1e-12;
    for (let i = 0; i < n * n; i++) img[i] /= rms;
    return img;
  }
  function checkBcm(b64Phase, refMatrix, label) {
    const ph = levels(b64Phase, B.layers);
    for (let i = 0; i < B.orientations_deg.length; i++) {
      const img = makeGabor(B.orientations_deg[i], B.parity_phase_rad);
      const u = S.field(n);
      u.re.set(img);
      const I = S.intensity(S.runStack(u, ph, K));
      B.boxes.forEach(([x0, y0, s], d) => {
        let sum = 0;
        for (let yy = y0; yy < y0 + s; yy++) for (let xx = x0; xx < x0 + s; xx++) sum += I[yy * n + xx];
        track(sum, refMatrix[i][d]);
      });
    }
    console.log(`bcm [${label}]: ${B.orientations_deg.length} orientations checked, worst rel. dev ${worst.toExponential(2)}`);
  }
  checkBcm(B.checkpoints["500"], P.bcm_final_energy, "final");
  checkBcm(B.collapsed_phase, P.bcm_collapsed_energy, "collapsed");

  // Verify JS opticalAdjoint matches PyTorch insitu_optical_eligibility
  const phFinal = levels(B.checkpoints["500"], B.layers);
  const g0 = makeGabor(B.orientations_deg[0], B.parity_phase_rad);
  const u0 = S.field(n); u0.re.set(g0);
  const uOut0 = S.runStack(u0, phFinal, K);
  const gOut0 = S.field(n);
  const [bx0, by0, bs0] = B.boxes[2];
  for (let yy = by0; yy < by0 + bs0; yy++) for (let xx = bx0; xx < bx0 + bs0; xx++) {
    const idx = yy * n + xx;
    gOut0.re[idx] = uOut0.re[idx];
    gOut0.im[idx] = uOut0.im[idx];
  }
  const adj = S.opticalAdjoint(u0, gOut0, phFinal, K);
  P.bcm_adjoint_sample.forEach((ref, k) => track(adj.grads[1][k * 257], ref));
  console.log(`bcm [opticalAdjoint]: ${P.bcm_adjoint_sample.length} gradient probes checked, worst rel. dev ${worst.toExponential(2)}`);
}

// 5. Continuous Ring Attractor
if (D.ring && P.ring_step1_field) {
  const R = D.ring, ph = levels(R.phase, R.layers);
  const u = S.field(n);
  R.boxes.forEach(([x0, y0, s], k) => {
    for (let yy = y0; yy < y0 + s; yy++) for (let xx = x0; xx < x0 + s; xx++) u.re[yy * n + xx] = P.ring_probe_init[k];
  });
  const out = S.runStack(u, ph, K), h = S.homodyne(out, R.theta, 1 / R.scale, false);
  R.boxes.forEach(([x0, y0, s], k) => {
    let sum = 0;
    for (let yy = y0; yy < y0 + s; yy++) for (let xx = x0; xx < x0 + s; xx++) sum += h[yy * n + xx];
    track(sum / (s * s), P.ring_step1_field[k]);
  });
  console.log(`ring: ${R.k} head-direction neurons checked, worst rel. dev ${worst.toExponential(2)}`);
}

// 6. Traffic-Sign Classifier (d0)
if (D.classify && P.classify_energy) {
  const C = D.classify, ph = levels(C.phase, C.layers), samp = S.b64bytes(C.samples);
  let ok = 0;
  for (let i = 0; i < C.n_samples; i++) {
    const img = Float64Array.from(samp.subarray(i * 1024, (i + 1) * 1024), v => v / 255);
    const I = S.intensity(S.runStack(S.amplitudeField(img, 32, n), ph, K));
    const e = C.boxes.map(([x0, y0, s]) => {
      let t = 0;
      for (let y = y0; y < y0 + s; y++) for (let x = x0; x < x0 + s; x++) t += I[y * n + x];
      return t;
    });
    e.forEach((v, c) => track(v, P.classify_energy[i][c]));
    if (e.indexOf(Math.max(...e)) === C.labels[i]) ok++;
  }
  console.log(`classifier: ${ok}/${C.n_samples} correct, worst rel. dev ${worst.toExponential(2)}`);
}

// 7. Optical PCA Autoencoder (d2)
if (D.pca && P.pca_mse) {
  const A = D.pca, enc = levels(A.enc, 2), dec = levels(A.dec, 2), imgs = S.b64bytes(A.images);
  const [wx, wy, ws] = A.window;
  for (let i = 0; i < A.n_images; i++) {
    const img = Float64Array.from(imgs.subarray(i * 1024, (i + 1) * 1024), v => v / 255);
    const b = S.runStack(S.amplitudeField(img, 32, n), enc, K);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      if (x < wx || x >= wx + ws || y < wy || y >= wy + ws) { b.re[y * n + x] = 0; b.im[y * n + x] = 0; }
    }
    const y64 = S.homodyne(S.runStack(b, dec, K), A.theta, A.gain, false);
    let mse = 0;
    for (let y = 0; y < 32; y++) for (let x = 0; x < 32; x++) {
      const v = (y64[2 * y * n + 2 * x] + y64[2 * y * n + 2 * x + 1] + y64[(2 * y + 1) * n + 2 * x] + y64[(2 * y + 1) * n + 2 * x + 1]) / 4;
      if (i === 0) track(v, P.pca_recon0[y * 32 + x]);
      mse += (v - img[y * 32 + x]) ** 2 / 1024;
    }
    track(mse, P.pca_mse[i]);
  }
  console.log(`pca: ${A.n_images} images checked, worst rel. dev ${worst.toExponential(2)}`);
}

// 8. Multi-Template PDE Neural Operator (d5)
if (D.operator && P.operator_rel_l2) {
  const O = D.operator, raw = S.b64bytes(O.inputs), i16 = new Int16Array(raw.buffer, raw.byteOffset, raw.length / 2);
  for (const key of O.order) {
    const m = O.models[key], ph = levels(m.phase, m.layers);
    for (let i = 0; i < O.n_inputs; i++) {
      const u = S.field(n);
      for (let j = 0; j < n * n; j++) u.re[j] = Math.fround(Math.fround(i16[i * n * n + j] / 32767) * Math.fround(O.scales[i]));
      const y = S.homodyne(S.runStack(u, ph, K), m.theta, m.gain, true);
      track(S.relL2(y, S.solveScreenedPoisson(u.re, n, O.kappa)), P.operator_rel_l2[key][i]);
    }
  }
  console.log(`operator: ${O.order.length} models × ${O.n_inputs} inputs checked, worst rel. dev ${worst.toExponential(2)}`);
}

// 9. Hopfield Traffic Signs (d3)
if (D.hopfield_signs && P.hopfield_signs_step1_field) {
  const HS = D.hopfield_signs, ph = levels(HS.phase, HS.layers);
  const raw = S.b64bytes(HS.patterns), pats = new Int8Array(raw.buffer, raw.byteOffset, raw.length);
  const m = HS.m, blk = n / m;
  for (let i = 0; i < HS.p; i++) {
    const pat = Float64Array.from(pats.subarray(i * m * m, (i + 1) * m * m));
    const h = S.homodyne(S.runStack(S.amplitudeField(pat, m, n), ph, K), HS.theta, 1, false);
    for (let by = 0; by < m; by++) for (let bx = 0; bx < m; bx++) {
      let sum = 0;
      for (let dy = 0; dy < blk; dy++) for (let dx = 0; dx < blk; dx++) sum += h[(by * blk + dy) * n + bx * blk + dx];
      track(sum / (blk * blk), P.hopfield_signs_step1_field[i][by * m + bx]);
    }
  }
  console.log(`hopfield_signs: ${HS.p} traffic-sign patterns checked, worst rel. dev ${worst.toExponential(2)}`);
}

console.log(`worst relative deviation JS vs PyTorch: ${worst.toExponential(2)}`);
process.exit(worst < 2e-3 ? 0 : 1);
