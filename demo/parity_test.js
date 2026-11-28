/* Checks the JavaScript simulator against PyTorch reference numbers (demo/parity.json).
 * Run:  node demo/parity_test.js     (after demos/build_demo_data.py)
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

// classifier: detector energies of all exported samples
{
  const ph = levels(D.classify.phase, 3), smp = S.b64bytes(D.classify.samples);
  let correct = 0;
  for (let i = 0; i < D.classify.n_samples; i++) {
    const img = Float64Array.from(smp.subarray(i * 1024, (i + 1) * 1024), v => v / 255);
    const I = S.intensity(S.runStack(S.amplitudeField(img, 32, n), ph, K));
    const e = D.classify.boxes.map(([x0, y0, s]) => {
      let t = 0;
      for (let y = y0; y < y0 + s; y++) for (let x = x0; x < x0 + s; x++) t += I[y * n + x];
      return t;
    });
    e.forEach((v, c) => track(v, P.classify_energy[i][c]));
    if (e.indexOf(Math.max(...e)) === D.classify.labels[i]) correct++;
  }
  console.log(`classifier: ${correct}/${D.classify.n_samples} correct, worst rel. deviation so far ${worst.toExponential(2)}`);
}

// PCA autoencoder: per-image reconstruction MSE
{
  const enc = levels(D.pca.enc, 2), dec = levels(D.pca.dec, 2), imgs = S.b64bytes(D.pca.images);
  const [wx, wy, ws] = D.pca.window;
  for (let i = 0; i < D.pca.n_images; i++) {
    const img = Float64Array.from(imgs.subarray(i * 1024, (i + 1) * 1024), v => v / 255);
    const b = S.runStack(S.amplitudeField(img, 32, n), enc, K);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      if (x < wx || x >= wx + ws || y < wy || y >= wy + ws) { b.re[y * n + x] = 0; b.im[y * n + x] = 0; }
    }
    const y64 = S.homodyne(S.runStack(b, dec, K), D.pca.theta, D.pca.gain, false);
    let mse = 0;
    for (let y = 0; y < 32; y++) for (let x = 0; x < 32; x++) {
      const v = (y64[2 * y * n + 2 * x] + y64[2 * y * n + 2 * x + 1] + y64[(2 * y + 1) * n + 2 * x] + y64[(2 * y + 1) * n + 2 * x + 1]) / 4;
      if (i === 0) track(v + 1, P.pca_recon0[y * 32 + x] + 1);
      mse += (v - img[y * 32 + x]) ** 2 / 1024;
    }
    track(mse, P.pca_mse[i]);
  }
  console.log(`pca: 20 images checked, worst rel. deviation so far ${worst.toExponential(2)}`);
}

// operator: relative L2 error of every model on every exported input
{
  const raw = S.b64bytes(D.operator.inputs), i16 = new Int16Array(raw.buffer, raw.byteOffset, raw.length / 2);
  for (const key of D.operator.order) {
    const m = D.operator.models[key], ph = levels(m.phase, m.layers), errs = [];
    for (let i = 0; i < D.operator.n_inputs; i++) {
      const u = S.field(n);
      for (let j = 0; j < n * n; j++) u.re[j] = Math.fround(Math.fround(i16[i * n * n + j] / 32767) * Math.fround(D.operator.scales[i]));
      const y = S.homodyne(S.runStack(u, ph, K), m.theta, m.gain, true);
      const e = S.relL2(y, S.solveScreenedPoisson(u.re, n, D.operator.kappa));
      track(e, P.operator_rel_l2[key][i]); errs.push(e);
    }
    console.log(`operator ${key}: point source ${(errs[8] * 100).toFixed(1)}%, test GRF 0 ${(errs[0] * 100).toFixed(1)}%`);
  }
}

// WTA: homodyne channel projection after one optical pass
if (D.wta && P.wta_step1_homodyne) {
  const ph = levels(D.wta.phase, D.wta.layers);
  for (let i = 0; i < D.wta.presets.length; i++) {
    const x = D.wta.presets[i], u = S.field(n);
    D.wta.boxes.forEach(([x0, y0, s], k) => {
      for (let yy = y0; yy < y0 + s; yy++) for (let xx = x0; xx < x0 + s; xx++) u.re[yy * n + xx] = x[k];
    });
    const out = S.runStack(u, ph, K), h = S.homodyne(out, D.wta.theta, 1, false);
    D.wta.boxes.forEach(([x0, y0, s], k) => {
      let sum = 0;
      for (let yy = y0; yy < y0 + s; yy++) for (let xx = x0; xx < x0 + s; xx++) sum += h[yy * n + xx];
      track(sum / (s * s), P.wta_step1_homodyne[i][k]);
    });
  }
  console.log(`wta: ${D.wta.presets.length} presets checked, worst rel. deviation so far ${worst.toExponential(2)}`);
}

// Hopfield: homodyne macro-pixel field after one optical pass
if (D.hopfield && P.hopfield_step1_field) {
  const H = D.hopfield, ph = levels(H.phase, H.layers), raw = S.b64bytes(H.patterns);
  const pats = new Int8Array(raw.buffer, raw.byteOffset, raw.length);
  const m = H.m, blk = n / m;
  for (let i = 0; i < H.p; i++) {
    const pat = Float64Array.from(pats.subarray(i * m * m, (i + 1) * m * m));
    const u = S.amplitudeField(pat, m, n);
    const h = S.homodyne(S.runStack(u, ph, K), H.theta, 1, false);
    for (let by = 0; by < m; by++) for (let bx = 0; bx < m; bx++) {
      let sum = 0;
      for (let dy = 0; dy < blk; dy++) for (let dx = 0; dx < blk; dx++) sum += h[(by * blk + dy) * n + bx * blk + dx];
      track(sum / (blk * blk), P.hopfield_step1_field[i][by * m + bx]);
    }
  }
  console.log(`hopfield: ${H.p} stored patterns checked, worst rel. deviation so far ${worst.toExponential(2)}`);
}

console.log(`worst relative deviation JS vs PyTorch: ${worst.toExponential(2)}`);
process.exit(worst < 2e-3 ? 0 : 1);
