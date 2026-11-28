/* ODNN optical simulator in plain JavaScript (mirror of odnn/core.py).
 *
 *   input plane --z--> [phase mask 1] --z--> ... --z--> detector plane
 *
 * Free space: band-limited angular spectrum on a zero-padded grid, cropped back to the
 * aperture at every plane. Fields are {re, im} Float64Array of length n*n, row-major.
 * Works in the browser (global ODNN) and in Node (module.exports).
 */
(function (root) {
  "use strict";

  // in-place radix-2 FFT of one row/column held in (re, im) with stride
  function fft1(re, im, off, stride, n, inverse, cosT, sinT) {
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) {
        const a = off + i * stride, b = off + j * stride;
        let t = re[a]; re[a] = re[b]; re[b] = t;
        t = im[a]; im[a] = im[b]; im[b] = t;
      }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const half = len >> 1, step = n / len;
      for (let i = 0; i < n; i += len) {
        for (let k = 0; k < half; k++) {
          const wr = cosT[k * step], wi = inverse ? sinT[k * step] : -sinT[k * step];
          const a = off + (i + k) * stride, b = off + (i + k + half) * stride;
          const xr = re[b] * wr - im[b] * wi, xi = re[b] * wi + im[b] * wr;
          re[b] = re[a] - xr; im[b] = im[a] - xi;
          re[a] += xr; im[a] += xi;
        }
      }
    }
  }

  const tables = {};
  function table(n) {
    if (!tables[n]) {
      const c = new Float64Array(n / 2), s = new Float64Array(n / 2);
      for (let k = 0; k < n / 2; k++) { c[k] = Math.cos(2 * Math.PI * k / n); s[k] = Math.sin(2 * Math.PI * k / n); }
      tables[n] = [c, s];
    }
    return tables[n];
  }

  /** In-place 2-D FFT (same sign and 1/N^2 convention as torch.fft.fft2 / ifft2). */
  function fft2(re, im, n, inverse) {
    const [c, s] = table(n);
    for (let r = 0; r < n; r++) fft1(re, im, r * n, 1, n, inverse, c, s);
    for (let q = 0; q < n; q++) fft1(re, im, q, n, n, inverse, c, s);
    if (inverse) {
      const k = 1 / (n * n);
      for (let i = 0; i < n * n; i++) { re[i] *= k; im[i] *= k; }
    }
  }

  /** Band-limited angular-spectrum transfer function on the padded grid (carrier removed). */
  function makeKernel(o) {
    const g = o.n + 2 * o.pad, p = o.pitch, lam = o.wavelength, z = o.z;
    const re = new Float64Array(g * g), im = new Float64Array(g * g);
    const df = 1 / (g * p);
    const fmax = 1 / (lam * Math.sqrt((2 * df * z) * (2 * df * z) + 1));
    const f = new Float64Array(g);
    for (let i = 0; i < g; i++) f[i] = (i < g / 2 ? i : i - g) * df;
    for (let y = 0; y < g; y++) {
      for (let x = 0; x < g; x++) {
        const arg = 1 / (lam * lam) - f[x] * f[x] - f[y] * f[y];
        if (arg > 0 && Math.abs(f[x]) < fmax && Math.abs(f[y]) < fmax) {
          const ph = 2 * Math.PI * z * (Math.sqrt(arg) - 1 / lam);
          re[y * g + x] = Math.cos(ph); im[y * g + x] = Math.sin(ph);
        }
      }
    }
    return { re, im, g, n: o.n, pad: o.pad };
  }

  function field(n) { return { re: new Float64Array(n * n), im: new Float64Array(n * n) }; }

  /** Propagate an n x n field one layer spacing; light leaving the aperture is lost. */
  function propagate(u, K) {
    const { g, n, pad } = K;
    const re = new Float64Array(g * g), im = new Float64Array(g * g);
    for (let y = 0; y < n; y++) {
      const a = (y + pad) * g + pad, b = y * n;
      for (let x = 0; x < n; x++) { re[a + x] = u.re[b + x]; im[a + x] = u.im[b + x]; }
    }
    fft2(re, im, g, false);
    for (let i = 0; i < g * g; i++) {
      const r = re[i] * K.re[i] - im[i] * K.im[i];
      im[i] = re[i] * K.im[i] + im[i] * K.re[i];
      re[i] = r;
    }
    fft2(re, im, g, true);
    const out = field(n);
    for (let y = 0; y < n; y++) {
      const a = (y + pad) * g + pad, b = y * n;
      for (let x = 0; x < n; x++) { out.re[b + x] = re[a + x]; out.im[b + x] = im[a + x]; }
    }
    return out;
  }

  /** Multiply by a phase-only mask exp(i phi). */
  function applyPhase(u, phi) {
    const n2 = phi.length;
    for (let i = 0; i < n2; i++) {
      const c = Math.cos(phi[i]), s = Math.sin(phi[i]);
      const r = u.re[i] * c - u.im[i] * s;
      u.im[i] = u.re[i] * s + u.im[i] * c;
      u.re[i] = r;
    }
    return u;
  }

  /** input field -> detector field through a stack of masks. planes[l] = field arriving at mask l. */
  function runStack(u, phases, K, keepPlanes) {
    const planes = [];
    for (let l = 0; l < phases.length; l++) {
      u = propagate(u, K);
      if (keepPlanes) planes.push({ re: u.re.slice(), im: u.im.slice() });
      applyPhase(u, phases[l]);
    }
    u = propagate(u, K);
    return keepPlanes ? { out: u, planes } : u;
  }

  /** Real amplitude image (m x m) -> n x n field by nearest-neighbour upsampling. */
  function amplitudeField(img, m, n) {
    const u = field(n), k = n / m;
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) u.re[y * n + x] = img[((y / k) | 0) * m + ((x / k) | 0)];
    return u;
  }

  function intensity(u) {
    const out = new Float64Array(u.re.length);
    for (let i = 0; i < out.length; i++) out[i] = u.re[i] * u.re[i] + u.im[i] * u.im[i];
    return out;
  }

  function power(u) {
    let s = 0;
    for (let i = 0; i < u.re.length; i++) s += u.re[i] * u.re[i] + u.im[i] * u.im[i];
    return s;
  }

  /** Balanced homodyne readout gain * Re{u e^{-i theta}}; flip = read the camera image upside-down. */
  function homodyne(u, theta, gain, flip) {
    const n2 = u.re.length, out = new Float64Array(n2), c = Math.cos(theta), s = Math.sin(theta);
    for (let i = 0; i < n2; i++) out[flip ? n2 - 1 - i : i] = gain * (u.re[i] * c + u.im[i] * s);
    return out;
  }

  /**
   * 8-bit mask levels -> phases [rad] as the hardware would show them.
   *   bits       : keep only the top `bits` bits of each level
   *   lamRatio   : design wavelength / actual wavelength (a 2 pi-wrapped mask delays less at longer lambda)
   *   shift      : lateral displacement of the mask in pixels (flat glass moves in from the edge)
   */
  function maskPhases(levels, n, opt) {
    const bits = opt && opt.bits != null ? opt.bits : 8, ratio = opt && opt.lamRatio ? opt.lamRatio : 1;
    const sx = opt && opt.shift ? opt.shift : 0, q = 1 << (8 - bits);
    const phi = new Float64Array(n * n);
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) {
        const xs = x - sx;
        if (xs < 0 || xs >= n) continue;
        // round to the nearest coarse level, wrapping 2 pi -> 0
        const lv = (Math.round(levels[y * n + xs] / q) * q) % 256;
        phi[y * n + x] = lv / 256 * 2 * Math.PI * ratio;
      }
    }
    return phi;
  }

  /** Exact (periodic, spectral) solution of u - kappa lap u = f on an n x n grid. */
  function solveScreenedPoisson(f, n, kappa) {
    const re = Float64Array.from(f), im = new Float64Array(n * n);
    fft2(re, im, n, false);
    for (let y = 0; y < n; y++) {
      const ky = 2 * Math.PI * (y < n / 2 ? y : y - n) / n;
      for (let x = 0; x < n; x++) {
        const kx = 2 * Math.PI * (x < n / 2 ? x : x - n) / n;
        const h = 1 / (1 + kappa * (kx * kx + ky * ky));
        re[y * n + x] *= h; im[y * n + x] *= h;
      }
    }
    fft2(re, im, n, true);
    return re;
  }

  /** Radial mean of Re FFT of a point-source response centred at (n/2, n/2): the effective H(k). */
  function transferProfile(y, n, nb) {
    const re = new Float64Array(n * n), im = new Float64Array(n * n);
    for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
      re[((r + n / 2) % n) * n + ((c + n / 2) % n)] = y[r * n + c];   // roll the source to the origin
    }
    fft2(re, im, n, false);
    const sum = new Float64Array(nb), cnt = new Float64Array(nb), ks = new Float64Array(nb);
    for (let r = 0; r < n; r++) {
      const ky = 2 * Math.PI * (r < n / 2 ? r : r - n) / n;
      for (let c = 0; c < n; c++) {
        const kx = 2 * Math.PI * (c < n / 2 ? c : c - n) / n;
        const k = Math.hypot(kx, ky), b = Math.floor(k / Math.PI * nb);
        if (b < nb) { sum[b] += re[r * n + c]; ks[b] += k; cnt[b]++; }
      }
    }
    const out = [];
    for (let b = 0; b < nb; b++) if (cnt[b]) out.push([ks[b] / cnt[b], sum[b] / cnt[b]]);
    return out;
  }

  function relL2(a, b) {
    let num = 0, den = 0;
    for (let i = 0; i < a.length; i++) { num += (a[i] - b[i]) * (a[i] - b[i]); den += b[i] * b[i]; }
    return Math.sqrt(num / den);
  }

  function b64bytes(s) {
    if (typeof atob === "function") {
      const bin = atob(s), out = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
      return out;
    }
    return new Uint8Array(Buffer.from(s, "base64"));
  }

  /**
   * In-situ optical phase-conjugate adjoint (exact physical mirror of insitu_optical_eligibility).
   * Injects gOut^* backward through the exact same passive masks and free-space kernel K.
   * Returns { out, planes, backPlanes, grads } where:
   *   planes[l]     = forward complex field a_l arriving at mask l
   *   backPlanes[l] = backward phase-conjugate complex field q_l arriving at mask l
   *   grads[l]      = local interference eligibility -2 Im(exp(i phi_l) * a_l * q_l)
   */
  function opticalAdjoint(uIn, gOut, phases, K) {
    const L = phases.length, n2 = K.n * K.n;
    const fwd = runStack({ re: uIn.re.slice(), im: uIn.im.slice() }, phases, K, true);
    // Start backward wave at detector plane: q = gOut^*
    let q = { re: gOut.re.slice(), im: new Float64Array(n2) };
    for (let i = 0; i < n2; i++) q.im[i] = -gOut.im[i];
    const backPlanes = new Array(L);
    const grads = new Array(L);
    for (let l = L - 1; l >= 0; l--) {
      q = propagate(q, K);
      backPlanes[l] = { re: q.re.slice(), im: q.im.slice() };
      const a = fwd.planes[l], phi = phases[l], g = new Float64Array(n2);
      for (let i = 0; i < n2; i++) {
        const c = Math.cos(phi[i]), s = Math.sin(phi[i]);
        // t * a
        const tar = c * a.re[i] - s * a.im[i];
        const tai = c * a.im[i] + s * a.re[i];
        // Im((t * a) * q)
        g[i] = -2 * (tar * q.im[i] + tai * q.re[i]);
      }
      grads[l] = g;
      applyPhase(q, phi);
    }
    return { out: fwd.out, planes: fwd.planes, backPlanes, grads };
  }

  const api = { fft2, makeKernel, field, propagate, applyPhase, runStack, opticalAdjoint, amplitudeField, intensity, power,
                homodyne, maskPhases, solveScreenedPoisson, transferProfile, relL2, b64bytes };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.ODNN = api;
})(typeof window !== "undefined" ? window : globalThis);
