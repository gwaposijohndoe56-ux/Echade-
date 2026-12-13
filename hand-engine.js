/* ==========================================================================
   ECHO ARCADE  -  HAND ENGINE  v3.0
   One shared, fully offline hand-tracking engine for every game.

   Pure JavaScript, no libraries, no network, no model download.  One webcam
   is split into 1-4 vertical player zones and every zone tracks its own hand.

   What is inside (in order):
     1  Utilities            math helpers, storage, One-Euro filter, Kalman
     2  SkinModel            per-player adaptive skin colour histogram
     3  Frame pipeline       colour convert, background model, motion, mask
     4  Blob analysis        distance transform, palm centre, finger peaks,
                              gesture, hole count (face rejection)
     5  Zone tracker         acquire / track / lose / re-acquire, pointer
     6  Click engine         dwell, close-hand, magnet targeting
     7  Calibration wizard   skin sampling + reach (corners) calibration
     8  Camera               device list, constraints, recovery
     9  User interface       setup panel, preview, cursors, diagnostics
    10  Public API           window.Hand

   Public API (unchanged, used by all games):
     Hand.init({max,onN,canClick,doClick,repeat})   Hand.button(cls,label)
     Hand.has(k)  Hand.pos(k)  Hand.open()  Hand.stop()  Hand.on  Hand.click
   Extra:
     Hand.gesture(k) -> 'open' | 'fist' | 'point' | 'two' | 'three' | ''
     Hand.fingers(k) -> number of extended fingers (0-5)
     Hand.version, Hand.stats()
   ========================================================================== */
(function () {
'use strict';

/* ------------------------------------------------------------------ 1 --- */
/* UTILITIES                                                                 */
const VERSION = '3.0';
const COLS = ['#ff5fa2', '#3aa7ff', '#ffb21f', '#3ecf6e'];
const NAMES = ['P1', 'P2', 'P3', 'P4'];
const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
const lerp = (a, b, t) => a + (b - a) * t;
const smooth01 = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
const store = {
  get(k) { try { return localStorage.getItem(k); } catch (e) { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch (e) { /* private mode */ } },
  del(k) { try { localStorage.removeItem(k); } catch (e) { /* ignore */ } }
};
function percentile(arr, p) {
  if (!arr.length) return 0;
  const a = arr.slice().sort((x, y) => x - y);
  const i = clamp(p * (a.length - 1), 0, a.length - 1), lo = Math.floor(i), hi = Math.ceil(i);
  return lerp(a[lo], a[hi], i - lo);
}
function median(arr) { return percentile(arr, .5); }

/* One-Euro filter: heavy smoothing when slow (stable dwell), light when fast. */
class OneEuro {
  constructor(minCut, beta, dCut) { this.minCut = minCut; this.beta = beta; this.dCut = dCut || 1; this.reset(); }
  reset() { this.x = undefined; this.dx = 0; this.t = 0; }
  static alpha(cut, dt) { const tau = 1 / (2 * Math.PI * cut); return 1 / (1 + tau / dt); }
  filter(x, t) {
    if (this.x === undefined) { this.x = x; this.dx = 0; this.t = t; return x; }
    const dt = Math.max(1e-3, t - this.t); this.t = t;
    const d = (x - this.x) / dt;
    this.dx += OneEuro.alpha(this.dCut, dt) * (d - this.dx);
    const cut = this.minCut + this.beta * Math.abs(this.dx);
    this.x += OneEuro.alpha(cut, dt) * (x - this.x);
    return this.x;
  }
}

/* 1-D constant-velocity Kalman filter (position + velocity). */
class Kalman1D {
  constructor(qa, rm) { this.qa = qa; this.rm = rm; this.reset(0); }
  reset(p) { this.p = p; this.v = 0; this.P00 = 25; this.P01 = 0; this.P11 = 400; }
  predict(dt, damp) {
    const { P00, P01, P11 } = this;
    this.p += this.v * dt;
    if (damp) this.v *= Math.pow(damp, dt * 30);
    const q = this.qa * this.qa;
    this.P00 = P00 + dt * (2 * P01 + dt * P11) + q * dt * dt * dt * dt / 4;
    this.P01 = P01 + dt * P11 + q * dt * dt * dt / 2;
    this.P11 = P11 + q * dt * dt;
  }
  update(z, rm) {
    const r = (rm || this.rm) ** 2, S = this.P00 + r;
    const K0 = this.P00 / S, K1 = this.P01 / S, y = z - this.p;
    this.p += K0 * y; this.v += K1 * y;
    const { P00, P01, P11 } = this;
    this.P00 = (1 - K0) * P00; this.P01 = (1 - K0) * P01;
    this.P11 = P11 - K1 * P01;
  }
}

/* ------------------------------------------------------------------ 2 --- */
/* SKIN MODEL  -  Cb/Cr histogram (64 x 64) -> probability lookup table      */
const HB = 64, HN = HB * HB;
class SkinModel {
  constructor() { this.skin = new Float32Array(HN); this.non = new Float32Array(HN); this.lut = new Uint8Array(HN); this.sens = 1; this.calibrated = false; this.ylo = 26; this.yhi = 252; this.reset(); }
  reset() {
    this.skin.fill(0); this.non.fill(0); this.calibrated = false; this.learned = false; this.ylo = 26; this.yhi = 252;
    /* generic prior: a broad blob covering most human skin tones */
    const C = [[104, 152, 13, 11, 1], [112, 146, 11, 9, .8], [96, 158, 10, 9, .7], [118, 141, 9, 8, .5]];
    for (let b = 0; b < HB; b++) for (let r = 0; r < HB; r++) {
      const cb = b * 4 + 2, cr = r * 4 + 2; let v = 0;
      for (const [mb, mr, sb, sr, w] of C) v += w * Math.exp(-(((cb - mb) / sb) ** 2 + ((cr - mr) / sr) ** 2) / 2);
      this.skin[b * HB + r] = v;
    }
    /* non-skin prior: pure neutral grey / blue-ish things */
    for (let b = 0; b < HB; b++) for (let r = 0; r < HB; r++) {
      const cb = b * 4 + 2, cr = r * 4 + 2;
      this.non[b * HB + r] = .25 * Math.exp(-(((cb - 128) / 7) ** 2 + ((cr - 128) / 7) ** 2) / 2) + (cb > 130 ? .4 : 0) + (cr < 124 ? .35 : 0);
    }
    this.rebuild();
  }
  static blur(src) {
    const o = new Float32Array(HN);
    for (let b = 0; b < HB; b++) for (let r = 0; r < HB; r++) {
      let s = 0, w = 0;
      for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) {
        const bb = b + i, rr = r + j; if (bb < 0 || rr < 0 || bb >= HB || rr >= HB) continue;
        const k = (i === 0 && j === 0) ? 4 : (i === 0 || j === 0) ? 2 : 1; s += src[bb * HB + rr] * k; w += k;
      }
      o[b * HB + r] = s / w;
    }
    return o;
  }
  rebuild() {
    let sm = this.skin; sm = SkinModel.blur(sm);
    let mx = 1e-9; for (let i = 0; i < HN; i++) if (sm[i] > mx) mx = sm[i];
    let nm = SkinModel.blur(this.non), nx = 1e-9; for (let i = 0; i < HN; i++) if (nm[i] > nx) nx = nm[i];
    const e0 = .07 / this.sens, e1 = .5 / Math.sqrt(this.sens);
    for (let i = 0; i < HN; i++) {
      const S = sm[i] / mx, N = nm[i] / nx;
      let p = smooth01(e0, e1, S);
      p *= 1 - .85 * smooth01(.12, .65, N) * (1 - S);
      this.lut[i] = Math.round(clamp(p, 0, 1) * 255);
    }
  }
  /* add one colour sample with weight */
  addSkin(cb, cr, w) { this.skin[(cb >> 2) * HB + (cr >> 2)] += w; }
  addNon(cb, cr, w) { this.non[(cb >> 2) * HB + (cr >> 2)] += w; }
  decay(f) { for (let i = 0; i < HN; i++) { this.skin[i] *= f; this.non[i] *= f; } }
  /* Replace the prior by a personal model built from sample arrays. */
  fromSamples(cbs, crs, nonCb, nonCr) {
    this.skin.fill(0);
    for (let i = 0; i < cbs.length; i++) this.addSkin(cbs[i], crs[i], 1);
    if (nonCb && nonCb.length) { this.non.fill(0); for (let i = 0; i < nonCb.length; i++) this.addNon(nonCb[i], nonCr[i], 1); }
    this.calibrated = true; this.rebuild();
  }
  /* Build the personal model straight from two histograms (hand pixels, scene pixels). */
  fromHist(skinH, nonH) {
    this.skin.set(skinH); if (nonH) this.non.set(nonH);
    this.calibrated = true; this.rebuild();
  }
  setSens(s) { this.sens = clamp(s, .5, 2); this.rebuild(); }
  /* compact string for localStorage: 2 x 4096 bytes -> base64 */
  serialize() {
    const q = (a) => { let m = 1e-9; for (let i = 0; i < HN; i++) if (a[i] > m) m = a[i]; const u = new Uint8Array(HN); for (let i = 0; i < HN; i++) u[i] = Math.round(a[i] / m * 255); let s = ''; for (let i = 0; i < HN; i += 2048) s += String.fromCharCode.apply(null, u.subarray(i, i + 2048)); return btoa(s); };
    return q(this.skin) + '|' + q(this.non);
  }
  load(str) {
    try {
      const [a, b] = str.split('|'), d = (s, out) => { const t = atob(s); if (t.length !== HN) throw 0; for (let i = 0; i < HN; i++) out[i] = t.charCodeAt(i) / 255; };
      d(a, this.skin); d(b, this.non); this.calibrated = true; this.rebuild(); return true;
    } catch (e) { return false; }
  }
}

/* ------------------------------------------------------------------ 3 --- */
/* FRAME PIPELINE                                                            */
const E = {
  w: 0, h: 0, N: 0, n: 1, xs: null, first: true, frame: 0,
  Y: null, CB: null, CR: null, prevY: null, raw: null, mask: null, prevMask: null, tmp: null, mot: null,
  lab: null, stack: null, order: null, cmArr: null, dtArr: null, seenArr: null, stArr: null,
  mt: 14, hi: 128, lo: 72,
  Z: [], light: 0, comps: [], msAvg: 0, fps: 0, sens: 1, debugMask: false
};
const NB = 120;                       /* angular bins of the finger signature */
const sig = new Float32Array(NB), sigX = new Int16Array(NB), sigY = new Int16Array(NB);

function alloc(w, h) {
  if (E.w === w && E.h === h) return;
  const N = w * h; E.w = w; E.h = h; E.N = N;
  E.Y = new Uint8Array(N); E.CB = new Uint8Array(N); E.CR = new Uint8Array(N); E.prevY = new Uint8Array(N); E.Yr = new Uint8Array(N); E.noise = undefined;
  E.raw = new Uint8Array(N); E.mask = new Uint8Array(N); E.prevMask = new Uint8Array(N);
  E.tmp = new Uint8Array(N); E.mot = new Uint8Array(N); E.lab = new Int32Array(N); E.stack = new Int32Array(N); E.order = new Int32Array(N);
  const M = N + 4 * (w + h) + 64;
  E.cmArr = new Uint8Array(M); E.satArr = new Int32Array(M); E.dtArr = new Uint16Array(M); E.seenArr = new Uint8Array(M); E.stArr = new Int32Array(M);
  E.first = true;
}
function setZones(n) {
  E.n = n; const w = E.w; E.xs = new Uint8Array(w);
  for (let x = 0; x < w; x++) E.xs[x] = Math.min(n - 1, Math.floor(x * n / w));
}

/* colour conversion, skin probability, motion, hysteresis */
/* separable 3x3 box blur, in place (used only when the picture is noisy) */
function boxBlur(a, w, h, tmp) {
  for (let y = 0; y < h; y++) { const o = y * w; tmp[o] = a[o]; tmp[o + w - 1] = a[o + w - 1];
    for (let x = 1; x < w - 1; x++) tmp[o + x] = (a[o + x - 1] + a[o + x] + a[o + x + 1] + 1) / 3 | 0; }
  for (let x = 0; x < w; x++) { a[x] = tmp[x]; a[(h - 1) * w + x] = tmp[(h - 1) * w + x]; }
  for (let y = 1; y < h - 1; y++) { const o = y * w; for (let x = 0; x < w; x++) a[o + x] = (tmp[o - w + x] + tmp[o + x] + tmp[o + w + x] + 1) / 3 | 0; }
}

function pixelPass(d) {
  const { w, h, Y, CB, CR, prevY, raw, prevMask, mot, xs, Z } = E;
  const first = E.first, hi = E.hi, lo = E.lo;
  const luts = Z.map(z => z.skin.lut), ylo = Z.map(z => z.skin.ylo), yhi = Z.map(z => z.skin.yhi);
  let sumY = 0;
  /* pass 1: colour conversion, plus a noise reading taken from pixels that did not really change */
  let nd = 0, nn = 0;
  for (let y = 0, p = 0; y < h; y++) {
    for (let x = 0; x < w; x++, p++) {
      const i = p << 2, r = d[i], g = d[i + 1], b = d[i + 2];
      const yy = (77 * r + 150 * g + 29 * b) >> 8;
      let cb = 128 + ((-43 * r - 85 * g + 128 * b) >> 8), cr = 128 + ((128 * r - 107 * g - 21 * b) >> 8);
      cb = cb < 0 ? 0 : cb > 255 ? 255 : cb; cr = cr < 0 ? 0 : cr > 255 ? 255 : cr;
      if (!first && (p % 5) === 0) { const df = yy > E.Yr[p] ? yy - E.Yr[p] : E.Yr[p] - yy; if (df < 56) { nd += df; nn++; } }
      E.Yr[p] = yy; Y[p] = yy; CB[p] = cb; CR[p] = cr; sumY += yy;
    }
  }
  if (nn > 50) { const m = nd / nn; E.noise = E.noise === undefined ? m : E.noise * .85 + m * .15; }
  const nz = E.noise || 0;
  /* noisy picture (dim room, cheap phone camera): smooth first, and demand bigger changes before calling it motion */
  const passes = nz > 11 ? 3 : nz > 6.5 ? 2 : nz > 3.2 ? 1 : 0; E.dn = passes;
  for (let k = 0; k < passes; k++) { boxBlur(Y, w, h, E.tmp); boxBlur(CB, w, h, E.tmp); boxBlur(CR, w, h, E.tmp); }
  const mt = Math.min(70, Math.max(E.mt, 8 + 2.6 * nz / (1 + .55 * passes)));
  /* pass 2: skin probability, motion, hysteresis */
  for (let p = 0; p < E.N; p++) {
    const yy = Y[p], cb = CB[p], cr = CR[p], zi = xs[p % w];
    let pr = luts[zi][((cb >> 2) << 6) | (cr >> 2)];
    if (yy < ylo[zi] || yy > yhi[zi]) pr = 0;
    const m = !first && (yy > prevY[p] ? yy - prevY[p] : prevY[p] - yy) > mt;
    mot[p] = m ? 1 : 0; prevY[p] = yy;
    raw[p] = (pr >= hi || (pr >= lo && prevMask[p])) ? 1 : 0;
  }
  E.light = sumY / E.N;
}

/* 3x3 majority clean-up (removes speckle but keeps real holes such as eyes) */
function morphology() {
  const { w, h, raw, mask, prevMask } = E;
  mask.fill(0);
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    const p = y * w + x; if (!raw[p]) continue;
    if (raw[p - 1] + raw[p + 1] + raw[p - w] + raw[p + w] + raw[p - w - 1] + raw[p - w + 1] + raw[p + w - 1] + raw[p + w + 1] >= 5) mask[p] = 1;
  }
  prevMask.set(mask);
}

/* connected components (4-connected), never crossing a player-zone border */
function components() {
  const { w, h, mask, lab, stack, order, xs, mot, CB, CR } = E;
  lab.fill(0);
  const out = []; let cnt = 0, id = 0;
  const zoneArea = w * h / E.n;
  const minA = Math.max(24, .0032 * zoneArea);
  for (let p0 = 0; p0 < E.N; p0++) {
    if (!mask[p0] || lab[p0]) continue;
    id++; const s = xs[p0 % w];
    let sp = 0; const start = cnt;
    let area = 0, sx = 0, sy = 0, mnx = 1e9, mxx = -1, mny = 1e9, mxy = -1, mc = 0, scb = 0, scr = 0;
    stack[sp++] = p0; lab[p0] = id;
    while (sp) {
      const q = stack[--sp], qx = q % w, qy = (q / w) | 0;
      order[cnt++] = q; area++; sx += qx; sy += qy;
      if (qx < mnx) mnx = qx; if (qx > mxx) mxx = qx; if (qy < mny) mny = qy; if (qy > mxy) mxy = qy;
      if (mot[q]) mc++; scb += CB[q]; scr += CR[q];
      if (qx > 0 && mask[q - 1] && !lab[q - 1] && xs[qx - 1] === s) { lab[q - 1] = id; stack[sp++] = q - 1; }
      if (qx < w - 1 && mask[q + 1] && !lab[q + 1] && xs[qx + 1] === s) { lab[q + 1] = id; stack[sp++] = q + 1; }
      if (qy > 0 && mask[q - w] && !lab[q - w]) { lab[q - w] = id; stack[sp++] = q - w; }
      if (qy < h - 1 && mask[q + w] && !lab[q + w]) { lab[q + w] = id; stack[sp++] = q + w; }
    }
    if (area >= minA && area < .62 * zoneArea) out.push({ z: s, start, end: cnt, area, cx: sx / area, cy: sy / area, mnx, mxx, mny, mxy, mc, cb: scb / area, cr: scr / area });
    else cnt = start;
  }
  return out;
}

/* ------------------------------------------------------------------ 4 --- */
/* BLOB ANALYSIS: palm centre, fingers, gesture, holes                        */
/* hint = {x, y, r} (previous palm) makes the palm search stick to the hand
   we are already following, even when it touches a face or another blob.   */
function analyze(c, hint) {
  const w = E.w, h = E.h, order = E.order, cm = E.cmArr, dt = E.dtArr;
  const bw = c.mxx - c.mnx + 3, bh = c.mxy - c.mny + 3, size = bw * bh;
  if (size > cm.length) return null;
  cm.fill(0, 0, size); dt.fill(0, 0, size);
  let ctN = 0, ctX = 0, ctY = 0;
  for (let i = c.start; i < c.end; i++) {
    const q = order[i], qx = q % w, qy = (q / w) | 0;
    cm[(qy - c.mny + 1) * bw + (qx - c.mnx + 1)] = 1;
    if (qx <= 1 || qy <= 1 || qx >= w - 2 || qy >= h - 2) { ctN++; ctX += qx; ctY += qy; }
  }
  /* chamfer 3-4 distance transform */
  for (let y = 1; y < bh - 1; y++) for (let x = 1; x < bw - 1; x++) {
    const i = y * bw + x; if (!cm[i]) continue;
    let v = dt[i - 1] + 3, t = dt[i - bw] + 3; if (t < v) v = t; t = dt[i - bw - 1] + 4; if (t < v) v = t; t = dt[i - bw + 1] + 4; if (t < v) v = t;
    dt[i] = v;
  }
  let dtmax = 0;
  for (let y = bh - 2; y >= 1; y--) for (let x = bw - 2; x >= 1; x--) {
    const i = y * bw + x; if (!cm[i]) continue;
    let v = dt[i], t = dt[i + 1] + 3; if (t < v) v = t; t = dt[i + bw] + 3; if (t < v) v = t; t = dt[i + bw + 1] + 4; if (t < v) v = t; t = dt[i + bw - 1] + 4; if (t < v) v = t;
    dt[i] = v; if (v > dtmax) dtmax = v;
  }
  if (dtmax < 6) return null;
  /* --- palm centre --- */
  let px = 0, py = 0, rr = dtmax / 3;
  let fdx = 0, fdy = 0, hasF = false;
  if (hint) {
    /* follow the palm we already know.  The distance-transform value is capped at the known palm size,
       so a bigger blob it merged with (a face, a sleeve) cannot pull the centre away. */
    const hx = hint.x - c.mnx + 1, hy = hint.y - c.mny + 1, s2 = 2 * Math.pow(Math.max(hint.r * 1.25, 8), 2), cap = 3 * hint.r * 1.35;
    /* when we are merged with a much bigger blob, also trust where the pixels are MOVING (the face is not) */
    const useMv = !!hint.merged, sat = E.satArr, M = E.mot; let mw = 0;
    if (useMv) {
      mw = Math.max(3, Math.round(hint.r * .8));
      for (let y = 0; y < bh; y++) { let row = 0; for (let x = 0; x < bw; x++) {
        const gx = x + c.mnx - 1, gy = y + c.mny - 1; if (cm[y * bw + x] && gx >= 0 && gy >= 0 && gx < w && gy < h) row += M[gy * w + gx];
        sat[y * bw + x] = row + (y ? sat[(y - 1) * bw + x] : 0); } }
    }
    let best = -1, bi = -1;
    for (let y = 1; y < bh - 1; y++) for (let x = 1; x < bw - 1; x++) {
      const i = y * bw + x; let v = dt[i]; if (v < 4) continue; if (v > cap) v = cap;
      const d2 = (x - hx) * (x - hx) + (y - hy) * (y - hy); let sc = Math.pow(v / cap, 5) * Math.exp(-d2 / s2);
      if (useMv) {
        const x0 = Math.max(0, x - mw - 1), y0 = Math.max(0, y - mw - 1), x1 = Math.min(bw - 1, x + mw), y1 = Math.min(bh - 1, y + mw);
        const cnt = sat[y1 * bw + x1] - sat[y0 * bw + x1] - sat[y1 * bw + x0] + sat[y0 * bw + x0];
        sc *= .3 + .7 * Math.min(1, cnt / (mw * mw * .9));
      }
      if (sc > best) { best = sc; bi = i; }
    }
    if (bi < 0) return null;
    const bx = bi % bw, by = (bi / bw) | 0, bv = Math.min(dt[bi], cap); rr = bv / 3;
    let sx = 0, sy = 0, k = 0; const R2 = (rr * 1.3) * (rr * 1.3);
    for (let y = 1; y < bh - 1; y++) for (let x = 1; x < bw - 1; x++) {
      const i = y * bw + x; if (dt[i] < bv * .85) continue;
      if ((x - bx) * (x - bx) + (y - by) * (y - by) > R2) continue; sx += x; sy += y; k++;
    }
    px = sx / k; py = sy / k;
  } else {
    const thr = dtmax * .88; let sx = 0, sy = 0, k = 0; const cand = [];
    for (let y = 1; y < bh - 1; y++) for (let x = 1; x < bw - 1; x++) { const i = y * bw + x; if (dt[i] >= thr) { sx += x; sy += y; k++; cand.push(x, y); } }
    px = sx / k; py = sy / k;
    if (ctN >= 3) {
      const cx0 = ctX / ctN - c.mnx + 1, cy0 = ctY / ctN - c.mny + 1; const dx = cx0 - px, dy = cy0 - py; const m = Math.hypot(dx, dy) || 1;
      fdx = dx / m; fdy = dy / m; hasF = true;
      const pr = []; for (let j = 0; j < cand.length; j += 2) pr.push((cand[j] - px) * fdx + (cand[j + 1] - py) * fdy);
      const med = median(pr); let sx2 = 0, sy2 = 0, k2 = 0;
      for (let j = 0, q = 0; j < cand.length; j += 2, q++) if (pr[q] <= med) { sx2 += cand[j]; sy2 += cand[j + 1]; k2++; }
      if (k2) { px = sx2 / k2; py = sy2 / k2; }
    }
  }
  if (hint && ctN >= 3) { const dx = ctX / ctN - c.mnx + 1 - px, dy = ctY / ctN - c.mny + 1 - py, m = Math.hypot(dx, dy) || 1; fdx = dx / m; fdy = dy / m; hasF = true; }
  /* --- angular signature of the outline around a palm centre candidate --- */
  const describe = (px, py, rr) => {
  sig.fill(0); const maxD = (hint ? 3.6 : 3.9) * rr;
  for (let y = 1; y < bh - 1; y++) for (let x = 1; x < bw - 1; x++) {
    const i = y * bw + x; if (!cm[i]) continue;
    if (cm[i - 1] && cm[i + 1] && cm[i - bw] && cm[i + bw]) continue;
    const dx = x - px, dy = y - py, d = Math.hypot(dx, dy); if (d > maxD) continue;
    const b = Math.min(NB - 1, ((Math.atan2(dy, dx) + Math.PI) / (2 * Math.PI) * NB) | 0);
    if (d > sig[b]) { sig[b] = d; sigX[b] = x; sigY[b] = y; }
  }
  let nz = 0; for (let b = 0; b < NB; b++) if (sig[b] > 0) nz++;
  if (nz < 8) return null;
  for (let b = 0; b < NB; b++) if (sig[b] === 0) {
    let l = 1, r2 = 1; while (sig[(b - l + NB) % NB] === 0 && l < NB) l++; while (sig[(b + r2) % NB] === 0 && r2 < NB) r2++;
    const a = sig[(b - l + NB) % NB], z = sig[(b + r2) % NB];
    sig[b] = lerp(a, z, l / (l + r2)); sigX[b] = sigX[(b - l + NB) % NB]; sigY[b] = sigY[(b - l + NB) % NB];
  }
  const sm = new Float32Array(NB); for (let b = 0; b < NB; b++) sm[b] = .25 * sig[(b + NB - 1) % NB] + .5 * sig[b] + .25 * sig[(b + 1) % NB];
  /* --- finger peaks --- */
  const W = 9, tips = []; let maxH = 0; const fa = hasF ? Math.atan2(fdy, fdx) : 0;
  for (let i = 0; i < NB; i++) {
    const v = sm[i]; let ok = true;
    for (let j = -2; j <= 2; j++) if (sm[(i + j + NB) % NB] > v) { ok = false; break; }
    if (!ok || !(v > sm[(i + NB - 1) % NB])) continue;
    let lmin = v, rmin = v;
    for (let j = 1; j <= W; j++) { const s = sm[(i - j + NB) % NB]; if (s > v) break; if (s < lmin) lmin = s; }
    for (let j = 1; j <= W; j++) { const s = sm[(i + j) % NB]; if (s > v) break; if (s < rmin) rmin = s; }
    const prom = v - Math.max(lmin, rmin), lvl = v - .5 * prom;
    let l = 0, r2 = 0; while (l < W && sm[(i - l - 1 + NB) % NB] > lvl) l++; while (r2 < W && sm[(i + r2 + 1) % NB] > lvl) r2++;
    const wd = (l + r2 + 1) * 360 / NB, H = v / rr;
    const ang = (i + .5) / NB * 2 * Math.PI - Math.PI;
    let arm = false;
    if (hasF) { let da = Math.abs(ang - fa); da = Math.min(da, 2 * Math.PI - da); if (da < .7 && (wd > 22 || H > 2.7)) arm = true; }
    if (H > 3.5 || wd > 36) arm = true;
    if (!arm && H > maxH) maxH = H;
    if (!arm && H >= 1.5 && prom / rr >= .2) tips.push({ x: sigX[i] + c.mnx - 1, y: sigY[i] + c.mny - 1, h: H, wd, ang, prom: prom / rr });
  }
  tips.sort((a, b) => a.ang - b.ang);
  const nf = Math.min(5, tips.length);
  let longest = 0; for (const t of tips) if (t.h > longest) longest = t.h;
  let g = '';
  if (nf >= 4) g = 'open';
  else if (longest < 2.0) g = (nf === 0 && maxH > 1.9) ? '' : 'fist';
  else g = nf === 3 ? 'three' : nf === 2 ? 'two' : 'point';
    return { tips, nf, g, maxH, sm };
  };
  let D = describe(px, py, rr);
  /* The forearm is often about as wide as the palm, so the distance transform alone cannot tell them apart.
     Test several positions along the wide plateau and keep the one that shows the most fingers. */
  const fingerScore = (q) => { let sc = 0; for (const t of q.tips) sc += t.prom * Math.min(1.4, t.h / 2); return sc; };
  const refine = (frac, near, margin) => {
    const thr2 = dtmax * frac, pts = [];
    for (let y = 1; y < bh - 1; y++) for (let x = 1; x < bw - 1; x++) {
      if (dt[y * bw + x] < thr2) continue;
      if (near && (x - near.x) * (x - near.x) + (y - near.y) * (y - near.y) > near.r2) continue;
      pts.push(x, y);
    }
    if (pts.length <= 24) return;
    let mx = 0, my = 0; const n2 = pts.length / 2; for (let j = 0; j < pts.length; j += 2) { mx += pts[j]; my += pts[j + 1]; }
    mx /= n2; my /= n2; let sxx = 0, sxy = 0, syy = 0;
    for (let j = 0; j < pts.length; j += 2) { const ax = pts[j] - mx, ay = pts[j + 1] - my; sxx += ax * ax; sxy += ax * ay; syy += ay * ay; }
    const th = .5 * Math.atan2(2 * sxy, sxx - syy), ux = Math.cos(th), uy = Math.sin(th);
    const pr = []; for (let j = 0; j < pts.length; j += 2) pr.push([(pts[j] - mx) * ux + (pts[j + 1] - my) * uy, pts[j], pts[j + 1]]);
    pr.sort((u, v) => u[0] - v[0]);
    if (pr[pr.length - 1][0] - pr[0][0] <= 1.1 * rr) return;
    let bestS = -1, bx = px, by = py, bD = D;
    for (let k = 0; k < 7; k++) {
      const e = pr[Math.round(k / 6 * (pr.length - 1))], cx2 = e[1], cy2 = e[2];
      const q = describe(cx2, cy2, dt[cy2 * bw + cx2] / 3); if (!q) continue;
      const sc = fingerScore(q); if (sc > bestS + 1e-6) { bestS = sc; bx = cx2; by = cy2; bD = q; }
    }
    if (bestS > fingerScore(D) + margin) { px = bx; py = by; rr = dt[by * bw + bx] / 3; D = bD; }
  };
  if (D) {
    if (!hint) refine(.8, null, .15);
    else if (D.nf <= 2 && (hint.nf >= 3 || hint.tick % 6 === 0)) {
      const nx = hint.x - c.mnx + 1, ny = hint.y - c.mny + 1, R = hint.r * 3.6;
      refine(.7, { x: nx, y: ny, r2: R * R }, hint.nf >= 3 ? .25 : .6);
    }
  }
  if (!D) return null;
  const { tips, nf, g, maxH } = D;
  if (E.dbgSig) E.dbgSigOut = Array.from(D.sm).map(v => +(v / rr).toFixed(2));
  /* --- holes (face has eyes / nostrils / mouth, a hand does not) --- */
  const seen = E.seenArr, st = E.stArr; seen.fill(0, 0, size);
  let sp = 0; st[sp++] = 0; seen[0] = 1;
  while (sp) {
    const q = st[--sp], qx = q % bw, qy = (q / bw) | 0;
    if (qx > 0 && !cm[q - 1] && !seen[q - 1]) { seen[q - 1] = 1; st[sp++] = q - 1; }
    if (qx < bw - 1 && !cm[q + 1] && !seen[q + 1]) { seen[q + 1] = 1; st[sp++] = q + 1; }
    if (qy > 0 && !cm[q - bw] && !seen[q - bw]) { seen[q - bw] = 1; st[sp++] = q - bw; }
    if (qy < bh - 1 && !cm[q + bw] && !seen[q + bw]) { seen[q + bw] = 1; st[sp++] = q + bw; }
  }
  let holes = 0, holeA = 0; const minHole = Math.max(4, c.area * .0025);
  for (let s0 = 0; s0 < size; s0++) {
    if (cm[s0] || seen[s0]) continue;
    let a = 0; sp = 0; st[sp++] = s0; seen[s0] = 1;
    while (sp) {
      const q = st[--sp], qx = q % bw, qy = (q / bw) | 0; a++;
      if (qx > 0 && !cm[q - 1] && !seen[q - 1]) { seen[q - 1] = 1; st[sp++] = q - 1; }
      if (qx < bw - 1 && !cm[q + 1] && !seen[q + 1]) { seen[q + 1] = 1; st[sp++] = q + 1; }
      if (qy > 0 && !cm[q - bw] && !seen[q - bw]) { seen[q - bw] = 1; st[sp++] = q - bw; }
      if (qy < bh - 1 && !cm[q + bw] && !seen[q + bw]) { seen[q + bw] = 1; st[sp++] = q + bw; }
    }
    if (a >= minHole) { holes++; holeA += a; }
  }
  const ar = (c.mxx - c.mnx + 1) / (c.mxy - c.mny + 1);
  let fs = 0; if (holes >= 2) fs += .5; if (holes >= 3) fs += .15; if (nf <= 1) fs += .15; if (ar > .62 && ar < 1.25) fs += .1; if (holeA > .012 * c.area) fs += .1;
  return {
    cx: px + c.mnx - 1, cy: py + c.mny - 1, r: rr, tips, nf, g, maxH, holes, holeA, face: fs >= .7, faceScore: fs,
    area: c.area, ar, hasArm: hasF, fdx, fdy, bbox: [c.mnx, c.mny, c.mxx, c.mxy], touches: ctN >= 3
  };
}

/* ------------------------------------------------------------------ 5 --- */
/* ZONE TRACKER                                                              */
const DEFAULT_REACH = { u0: .1, u1: .9, v0: .08, v1: .82 };
function makeZone(i) {
  return {
    i, skin: new SkinModel(), lock: false, vis: false, gate: null,
    acq: 0, cand: null, motionSum: 0, openN: 0, lost: 0, age: 0,
    kx: new Kalman1D(1800, 1.0), ky: new Kalman1D(1800, 1.0), r: 10, areaS: 0, areaF: 0,
    a: null, nf: 0, g: '', gh: [], stable: '', stableT: 0, lastOpenT: -9, lastClickT: -9,
    tw: 0, tipX: 0, tipY: 0, fu: new OneEuro(1.15, 14), fv: new OneEuro(1.15, 14),
    x: .5, y: .5, sx: -99, sy: -99, reach: Object.assign({}, DEFAULT_REACH), hist: [], conf: 0, pt: null, bx: null,
    dw: { ax: 0, ay: 0, t: 0, key: null, blocked: false, cool: 0, el: null }, adaptN: 0, trail: []
  };
}
for (let i = 0; i < 4; i++) E.Z.push(makeZone(i));

function resetZone(z, keepModel) {
  const m = z.skin, rc = z.reach, dw = z.dw;
  Object.assign(z, makeZone(z.i));
  if (keepModel) { z.skin = m; z.reach = rc; }
  z.dw = dw; z.dw.t = 0; z.dw.key = null; z.dw.el = null;
}
function unlockZone(z) {
  z.lock = false; z.vis = false; z.gate = null; z.acq = 0; z.cand = null; z.motionSum = 0; z.openN = 0; z.lost = 0; z.a = null;
  z.gh = []; z.stable = ''; z.g = ''; z.nf = 0; z.fu.reset(); z.fv.reset(); z.bx = null; z.pt = null;
}

/* collect core-of-hand colour samples (valid right after analyze() on the same blob) */
function coreSamples(c, a, max) {
  const w = E.w, bw = c.mxx - c.mnx + 3, cm = E.cmArr, dt = E.dtArr, order = E.order, CB = E.CB, CR = E.CR;
  const thr = Math.max(4, a.r * 3 * .45), cbs = [], crs = [], ys = [], Yb = E.Y;
  const step = Math.max(1, Math.floor((c.end - c.start) / (max * 2)));
  for (let i = c.start; i < c.end; i += step) {
    const q = order[i], qx = q % w, qy = (q / w) | 0;
    if (dt[(qy - c.mny + 1) * bw + (qx - c.mnx + 1)] < thr) continue;
    cbs.push(CB[q]); crs.push(CR[q]); ys.push(Yb[q]); if (cbs.length >= max) break;
  }
  return [cbs, crs, ys];
}
function learnSkin(z, c, a, first) {
  const [cbs, crs, ys] = coreSamples(c, a, first ? 220 : 70);
  if (cbs.length < 12) return;
  const s = z.skin;
  const lo = percentile(ys, .04) - 34, hi = percentile(ys, .96) + 34;
  if (first && !s.calibrated) { s.ylo = clamp(lo, 20, 200); s.yhi = clamp(hi, 90, 253); } else { s.ylo = clamp(lerp(s.ylo, lo, .06), 20, 200); s.yhi = clamp(lerp(s.yhi, hi, .06), 90, 253); }
  if (first && !s.calibrated && !s.learned) {
    let tot = 0; for (let i = 0; i < HN; i++) tot += s.skin[i];
    const k = tot > 0 ? .15 * cbs.length / tot : 0; for (let i = 0; i < HN; i++) s.skin[i] *= k;
    for (let i = 0; i < cbs.length; i++) s.addSkin(cbs[i], crs[i], 1);
    s.learned = true;
  } else {
    s.decay(s.calibrated ? .995 : .985);
    for (let i = 0; i < cbs.length; i++) s.addSkin(cbs[i], crs[i], s.calibrated ? .3 : 1);
  }
  s.rebuild();
}

function acquire(z, cs, now) {
  const w = E.w, h = E.h, sw = w / E.n;
  const list = cs.filter(c => c.area < .5 * sw * h).sort((a, b) => b.area - a.area).slice(0, 3);
  let best = null, bs = -1, bc = null;
  for (const c of list) {
    const a = analyze(c, null); if (!a) continue;
    if (a.face || a.r < 3.2) continue;
    const open = (a.nf >= 4 && a.holes <= 1) ? 1 : 0;
    const sc = c.mc + 35 * open;
    if (sc > bs) { bs = sc; best = a; bc = c; bc.open = open; }
  }
  if (best && bs >= 6) {
    const near = z.cand && Math.hypot(z.cand.x - best.cx, z.cand.y - best.cy) < sw * .32 + 10;
    if (near) { z.acq++; z.motionSum += bc.mc; z.openN += bc.open; } else { z.acq = 1; z.motionSum = bc.mc; z.openN = bc.open; }
    z.cand = { x: best.cx, y: best.cy };
    if ((z.acq >= 6 && z.motionSum >= 45) || z.openN >= 9) {
      z.lock = true; z.vis = true; z.lost = 0; z.age = 0; z.r = best.r; z.areaS = z.areaF = bc.area; z.a = best;
      z.kx.reset(best.cx); z.ky.reset(best.cy); z.fu.reset(); z.fv.reset(); z.gh = []; z.stable = ''; z.trail = []; z.hist = [];
      z.lastOpenT = best.g === 'open' ? now : -9; z.tw = 0; z.adaptN = 0;
      z.gate = { x: best.cx, y: best.cy, r2: Math.pow(3.2 * best.r, 2) };
      learnSkin(z, bc, best, true);
    }
  } else {
    z.acq = Math.max(0, z.acq - 1); z.openN = Math.max(0, z.openN - 1);
    if (!z.acq) { z.cand = null; z.motionSum = 0; }
  }
}

function majority(gh) {
  const cnt = {}; let bk = '', bn = 0;
  for (const g of gh) { cnt[g] = (cnt[g] || 0) + 1; if (cnt[g] > bn) { bn = cnt[g]; bk = g; } }
  return [bk, bn];
}

function trackZone(z, cs, now, dt, clicks) {
  const w = E.w, h = E.h, sw = w / E.n, x0 = z.i * sw;
  if (!z.lock) { acquire(z, cs, now); return; }
  z.kx.predict(dt, z.lost > 0 ? .9 : .985); z.ky.predict(dt, z.lost > 0 ? .9 : .985);
  const px = z.kx.p, py = z.ky.p;
  const R = Math.max(.16 * sw, 2.8 * z.r) * Math.min(3.5, 1 + z.lost * .25);
  const ranked = [];
  for (const c of cs) {
    const dx = Math.max(c.mnx - px, 0, px - c.mxx), dy = Math.max(c.mny - py, 0, py - c.mxy), bd = Math.hypot(dx, dy);
    if (bd > R) continue;
    const cd = Math.hypot(c.cx - px, c.cy - py), ar = Math.abs(Math.log(c.area / Math.max(30, z.areaS)));
    ranked.push({ c, sc: bd / R + .2 * cd / R + .3 * ar });
  }
  /* a big, motionless blob next to a moving one is a face or sleeve, not our hand */
  if (ranked.some(q => q.c.mc >= 25)) for (const q of ranked) if (q.c.mc < .03 * q.c.area && q.c.area > 1.2 * z.areaS) q.sc += 1.2;
  ranked.sort((a, b) => a.sc - b.sc);
  let got = null, gc = null;
  for (let k = 0; k < Math.min(2, ranked.length); k++) {
    const c = ranked[k].c, a = analyze(c, { x: px, y: py, r: z.r, nf: z.nf, tick: z.age, merged: c.area > 1.8 * z.areaS });
    if (a && Math.hypot(a.cx - px, a.cy - py) <= Math.max(3.2 * z.r, R * .9)) { got = a; gc = c; break; }
  }
  if (!got) {
    z.lost++;
    if (z.lost > 30) { unlockZone(z); return; }
    z.vis = z.lost <= 10; z.conf = clamp(1 - z.lost / 14, 0, .8);
    z.gate = { x: z.kx.p, y: z.ky.p, r2: Math.pow(3.2 * z.r + z.lost * 2, 2) };
    if (z.vis) pointerFrom(z, null, now, x0, sw, h, clicks);
    return;
  }
  const merged = gc.area > 2 * z.areaS;
  z.kx.update(clamp(got.cx, x0, x0 + sw - 1), merged ? 2.5 : 1.0); z.ky.update(clamp(got.cy, 0, h - 1), merged ? 2.5 : 1.0);
  z.lost = 0; z.age++; z.vis = true; z.a = got;
  /* a face (or any static look-alike) we snagged on: let go when it looks like a face for a while,
     or when it has not moved for 1.5 s while something else in this zone is waving. */
  z.faceN = got.face && gc.area < 1.5 * z.areaS ? (z.faceN || 0) + 1 : 0;
  z.still = gc.mc < .02 * gc.area ? (z.still || 0) + 1 : 0;
  if (z.faceN > 8 || (z.still > 45 && cs.some(q => q !== gc && q.mc >= 25 && q.area >= .35 * z.areaS && q.cx >= x0 && q.cx < x0 + sw))) { unlockZone(z); return; }
  if (!merged) z.r = z.r * .88 + got.r * .12;
  z.areaF = z.areaF * .5 + gc.area * .5;
  if ((z.areaF > .7 * z.areaS || z.age < 12) && !merged) z.areaS = z.areaS * .94 + z.areaF * .06;
  z.gate = { x: z.kx.p, y: z.ky.p, r2: Math.pow(3.2 * z.r, 2) };
  z.bx = got.bbox; z.conf = clamp(.6 + .08 * got.nf + (merged ? -.2 : .2), .3, 1);
  if (!merged && (z.age % 4 === 0) && !CAL.active) learnSkin(z, gc, got, false);
  /* gesture, vote over the last frames (frozen while merged with a big blob such as a face) */
  if (!merged) { z.gh.push(got.g); if (z.gh.length > 7) z.gh.shift(); }
  const [mg, mn] = majority(z.gh); const prev = z.stable;
  if (mn >= 4 && mg !== prev) { z.stable = mg; z.stableT = now; }
  z.g = got.g; z.nf = got.nf;
  if (z.stable === 'open' || z.stable === 'three' || z.stable === 'two' || z.stable === 'point') z.lastOpenT = now;
  pointerFrom(z, got, now, x0, sw, h, clicks);
  /* close-hand click: open -> fist */
  if (!merged && prev !== 'fist' && z.stable === 'fist' && z.age > 8 && now - z.lastOpenT < 1.1 && z.lastOpenT > z.lastClickT && now - z.lastClickT > .6) {
    z.lastClickT = now;
    const hp = histAt(z, now - .32);
    clicks.push({ k: z.i, x: hp.sx, y: hp.sy, fist: true });
  }
}
function histAt(z, t) {
  const H = z.hist; if (!H.length) return { sx: z.sx, sy: z.sy };
  for (let i = H.length - 1; i >= 0; i--) if (H[i].t <= t) return H[i];
  return H[0];
}

/* pointer = palm centre, blending to the index fingertip when pointing */
function pointerFrom(z, a, now, x0, sw, h) {
  let X = z.kx.p, Y = z.ky.p;
  if (a) {
    let want = 0;
    if ((z.stable === 'point' || z.stable === 'two') && E.pointerMode !== 'palm' && a.tips.length) {
      let t = a.tips[0]; for (const q of a.tips) if (q.h > t.h) t = q;
      z.tipX = z.tipX ? lerp(z.tipX, t.x, .5) : t.x; z.tipY = z.tipY ? lerp(z.tipY, t.y, .5) : t.y; want = 1;
    } else { z.tipX = 0; z.tipY = 0; }
    z.tw += (want - z.tw) * Math.min(1, 6 * (1 / 30));
    if (z.tw > .01 && z.tipX) { X = lerp(X, z.tipX, z.tw); Y = lerp(Y, z.tipY, z.tw); }
  }
  z.pt = { x: X, y: Y };
  const u = z.fu.filter((X - x0) / sw, now), v = z.fv.filter(Y / h, now);
  z.x = u; z.y = v;
  const R = z.reach, su = clamp((u - R.u0) / (R.u1 - R.u0), 0, 1), sv = clamp((v - R.v0) / (R.v1 - R.v0), 0, 1);
  z.sx = su * innerWidth; z.sy = sv * innerHeight;
  z.hist.push({ t: now, sx: z.sx, sy: z.sy }); while (z.hist.length > 2 && now - z.hist[0].t > 1.6) z.hist.shift();
}

/* one complete frame: RGBA pixels in, zone states and click events out */
function processFrame(d, now, dt) {
  const t0 = performance.now();
  pixelPass(d); morphology();
  const comps = components(); E.comps = comps;
  const clicks = [];
  for (let k = 0; k < E.n; k++) trackZone(E.Z[k], comps.filter(c => c.z === k), now, dt, clicks);
  if (CAL.active) CAL.step(d, now, dt);
  E.first = false; E.frame++;
  const ms = performance.now() - t0; E.msAvg = E.msAvg ? E.msAvg * .92 + ms * .08 : ms;
  return clicks;
}

/* ------------------------------------------------------------------ 7 --- */
/* CALIBRATION WIZARD                                                        */
/* Phase 1 "palm": every player holds an open palm inside the guide circle;
   we learn their real skin colour (and what is NOT skin around them).
   Phase 2 "reach": every player sweeps the hand to the corners of the view;
   the cursor range is then stretched so the whole screen is comfortably
   reachable without straining.                                              */
const CAL = {
  active: false, phase: '', n: 1, zs: [], t: 0, msg: '', done: false,
  guide(k) { const sw = E.w / E.n, r = Math.min(sw * .24, E.h * .2); return { x: (k + .5) * sw, y: E.h * .5, r }; },
  start(n) {
    this.active = true; this.phase = 'palm'; this.n = n; this.t = 0; this.done = false;
    this.zs = []; for (let k = 0; k < n; k++) this.zs.push({ prog: 0, cb: [], cr: [], ok: false, us: [], vs: [], fail: 0 });
    this.msg = n > 1 ? 'Everyone: hold your open palm inside your circle' : 'Hold your open palm inside the circle';
  },
  skip() { if (this.phase === 'palm') this.toReach(); else this.finish(); },
  cancel() { this.active = false; this.phase = ''; this.msg = ''; },
  finish() { this.active = false; this.phase = 'done'; this.done = true; this.msg = 'Calibration saved'; saveZones(); if (CAL.onDone) CAL.onDone(); },
  toReach() {
    this.phase = 'reach'; this.t = 0;
    for (const q of this.zs) { q.us = []; q.vs = []; }
    this.msg = 'Now sweep your hand slowly to all four corners';
  },
  step(d, now, dt) {
    this.t += dt;
    if (this.phase === 'palm') this.stepPalm(d, dt); else if (this.phase === 'reach') this.stepReach(dt);
  },
  stepPalm(d, dt) {
    const w = E.w, h = E.h; let all = true;
    for (let k = 0; k < this.n; k++) {
      const q = this.zs[k]; if (q.ok) continue; all = false;
      const z = E.Z[k], g = this.guide(k);
      const cb = [], cr = []; let frac = 0;
      if (z.lock && z.vis && z.lost === 0 && z.a && z.a.nf >= 3 && !z.a.face && Math.hypot(z.a.cx - g.x, z.a.cy - g.y) < g.r * 1.6) {
        /* source A: the open palm we are already tracking (core of the hand only) */
        const R = z.a.r * .7, R2 = R * R;
        for (let y = Math.max(0, (z.a.cy - R) | 0); y < Math.min(h, z.a.cy + R); y++) for (let x = Math.max(0, (z.a.cx - R) | 0); x < Math.min(w, z.a.cx + R); x++) {
          const dx = x - z.a.cx, dy = y - z.a.cy; if (dx * dx + dy * dy > R2) continue;
          const p = y * w + x; if (E.mask[p] && (p & 1) === 0) { cb.push(E.CB[p]); cr.push(E.CR[p]); (q.ys || (q.ys = [])).push(E.Y[p]); }
        }
        frac = cb.length > 20 ? 1 : 0; q.src = 'A';
      } else {
        /* source B: "what is inside the circle but NOT around it".  The scene colours
           (wall, wood, clothes) appear on both sides and cancel out; what remains is the hand. */
        if (!q.inH) { q.inH = new Float32Array(HN); q.outH = new Float32Array(HN); q.yIn = new Float32Array(64); q.yOut = new Float32Array(64); q.nIn = 0; q.nOut = 0; }
        const rin = g.r * .6, rout0 = g.r * 1.35, rout1 = g.r * 2.3, M = Math.ceil(rout1);
        const fin = new Float32Array(HN), fout = new Float32Array(HN), yi = new Float32Array(64), yo = new Float32Array(64); let nI = 0, nO = 0;
        for (let y = Math.max(0, (g.y - M) | 0); y < Math.min(h, g.y + M); y++) for (let x = Math.max(0, (g.x - M) | 0); x < Math.min(w, g.x + M); x++) {
          const dx = x - g.x, dy = y - g.y, d2 = dx * dx + dy * dy; let into = d2 <= rin * rin, out = d2 >= rout0 * rout0 && d2 <= rout1 * rout1;
          if (!into && !out) continue;
          const p = y * w + x; if (E.Y[p] < 38 || E.Y[p] > 246) continue;
          const bin = (E.CB[p] >> 2) * HB + (E.CR[p] >> 2);
          if (into) { fin[bin]++; yi[E.Y[p] >> 2]++; nI++; } else { fout[bin]++; yo[E.Y[p] >> 2]++; nO++; }
        }
        let mass = 0;
        if (nI > 20 && nO > 20) {
          for (let i = 0; i < HN; i++) { const dv = fin[i] / nI - 1.15 * fout[i] / nO; if (dv > 0) mass += dv; }
          if (mass >= .3) { for (let i = 0; i < HN; i++) { q.inH[i] += fin[i] / nI; q.outH[i] += fout[i] / nO; } for (let i = 0; i < 64; i++) { q.yIn[i] += yi[i] / nI; q.yOut[i] += yo[i] / nO; } q.nIn++; q.nOut++; }
        }
        q.src = 'B'; frac = mass >= .3 ? 1 : 0;
      }
      q.frac = frac;
      if (frac >= .6) { q.prog += dt / 1.5; q.cb = q.cb.concat(cb).slice(-6000); q.cr = q.cr.concat(cr).slice(-6000); q.fail = 0; }
      else { q.prog = Math.max(0, q.prog - dt * 1.4); q.fail += dt; if (q.prog === 0) { q.cb = []; q.cr = []; q.inH = null; } }
      if (q.prog >= 1) this.finishPalm(k);
    }
    if (all) this.toReach();
    else if (this.t > 24) { this.msg = 'I could not see a hand. Try more light or a plainer background.'; this.cancel(); if (CAL.onDone) CAL.onDone(); }
  },
  finishPalm(k) {
    const q = this.zs[k], z = E.Z[k], w = E.w, h = E.h;
    z.skin.setSens(E.sens);
    if (q.src === 'B' && q.inH && q.nIn >= 8) {
      const skinH = new Float32Array(HN), nonH = new Float32Array(HN); let mx = 0;
      for (let i = 0; i < HN; i++) { const dv = q.inH[i] / q.nIn - 1.15 * q.outH[i] / q.nOut; if (dv > 0) { skinH[i] = dv; if (dv > mx) mx = dv; } }
      for (let i = 0; i < HN; i++) { if (skinH[i] < .18 * mx) skinH[i] = 0; nonH[i] = q.outH[i] / q.nOut; if (skinH[i] > 0) nonH[i] = 0; }
      z.skin.fromHist(skinH, nonH);
      /* luma window: brightness bins that belong to the hand and not to the scene */
      let ym = 0; const yd = new Float32Array(64);
      for (let i = 0; i < 64; i++) { yd[i] = q.yIn[i] / q.nIn - 1.15 * q.yOut[i] / q.nOut; if (yd[i] > ym) ym = yd[i]; }
      let a0 = -1, a1 = -1; for (let i = 0; i < 64; i++) if (yd[i] > .2 * ym) { if (a0 < 0) a0 = i; a1 = i; }
      if (a0 >= 0) { z.skin.ylo = clamp(a0 * 4 - 30, 20, 200); z.skin.yhi = clamp(a1 * 4 + 34, 90, 253); }
    } else {
      const mb = median(q.cb), mr = median(q.cr);
      const mad = a => 1.4826 * median(a.map(v => Math.abs(v - median(a)))) + 1.5;
      const sb = mad(q.cb), sr = mad(q.cr), cbs = [], crs = [];
      for (let i = 0; i < q.cb.length; i++) if (Math.abs(q.cb[i] - mb) <= 3 * sb && Math.abs(q.cr[i] - mr) <= 3 * sr) { cbs.push(q.cb[i]); crs.push(q.cr[i]); }
      /* what is not skin: scene pixels of this zone whose chroma is clearly different from the hand */
      const g = this.guide(k), nb = [], nr = [], x0 = (k * w / E.n) | 0, x1 = ((k + 1) * w / E.n) | 0;
      for (let y = 0; y < h; y += 2) for (let x = x0; x < x1; x += 2) {
        const dx = x - g.x, dy = y - g.y; if (dx * dx + dy * dy < (g.r * 1.3) ** 2) continue;
        const p = y * w + x, B = E.CB[p], R = E.CR[p];
        if (Math.abs(B - mb) > 3.2 * sb + 5 || Math.abs(R - mr) > 3.2 * sr + 5) { nb.push(B); nr.push(R); }
      }
      if (cbs.length >= 30) z.skin.fromSamples(cbs, crs, nb, nr);
      if (q.ys && q.ys.length > 30) { z.skin.ylo = clamp(percentile(q.ys, .03) - 32, 20, 200); z.skin.yhi = clamp(percentile(q.ys, .97) + 32, 90, 253); }
    }
    z.skin.learned = true; z.calibratedAt = Date.now();
    unlockZone(z); q.ok = true; q.prog = 1;
  },
  stepReach(dt) {
    for (let k = 0; k < this.n; k++) { const z = E.Z[k], q = this.zs[k]; if (z.lock && z.vis && z.lost === 0) { q.us.push(z.x); q.vs.push(z.y); } }
    if (this.t >= 6) this.finishReach();
  },
  finishReach() {
    for (let k = 0; k < this.n; k++) {
      const q = this.zs[k], z = E.Z[k];
      if (q.us.length < 25) continue;
      const u0 = percentile(q.us, .03), u1 = percentile(q.us, .97), v0 = percentile(q.vs, .03), v1 = percentile(q.vs, .97);
      if (u1 - u0 < .2 || v1 - v0 < .16) continue;
      const mu = .025, mv = .025;
      z.reach = { u0: clamp(u0 - mu, 0, .6), u1: clamp(u1 + mu, .4, 1), v0: clamp(v0 - mv, 0, .6), v1: clamp(v1 + mv, .4, 1) };
      q.reachDone = true;
    }
    this.finish();
  }
};

/* persistence of the learned skin models, reach, and user settings */
function saveZones() {
  for (let k = 0; k < 4; k++) {
    const z = E.Z[k];
    if (z.skin.calibrated) store.set('handSkin2_' + k, z.skin.serialize());
    store.set('handReach2_' + k, JSON.stringify(z.reach));
  }
}
function loadZones() {
  for (let k = 0; k < 4; k++) {
    const z = E.Z[k], s = store.get('handSkin2_' + k);
    if (s && z.skin.load(s)) z.skin.learned = true;
    try { const r = JSON.parse(store.get('handReach2_' + k) || 'null'); if (r && r.u1 > r.u0 && r.v1 > r.v0) z.reach = r; } catch (e) { /* ignore */ }
  }
}
function clearCalibration() {
  for (let k = 0; k < 4; k++) { E.Z[k].skin.reset(); E.Z[k].skin.learned = false; E.Z[k].reach = Object.assign({}, DEFAULT_REACH); store.del('handSkin2_' + k); store.del('handReach2_' + k); }
}

/* ------------------------------------------------------------------ 6 --- */
/* CLICK ENGINE: dwell, close-hand, magnet targeting, cursors                */
const H = window.Hand = {
  version: VERSION, n: 1, max: 1, on: false, click: 'dwell', cfg: {}, S: E.Z, dwellT: .75,
  sens: 1, pointer: 'auto', debug: false, camId: '', magnet: true, calibrating: false
};
E.pointerMode = 'auto';
let video, pcv, pc, stream = null, raf = 0, lastT = 0, ready = false, panel, pip, box, prevCv, pctx, statusEl, chipsEl, calEl, camSel;
let curs = [], btns = [], hovered = new Set(), frameN = 0, lastChips = 0, devsLoaded = false;
const GNAME = { open: 'Open hand', fist: 'Fist', point: 'Pointing', two: 'Two fingers', three: 'Three fingers', '': 'Hand' };
const GICON = { open: '\u{1F590}', fist: '✊', point: '\u{1F446}', two: '\u{1F446}', three: '\u{1F590}', '': '\u{1F590}' };

function keyOf(el) { if (el.id) return '#' + el.id; if (el.dataset && el.dataset.i !== undefined) return 'cell' + el.dataset.i; return el; }
const CLICKABLE = 'button,a[href],.cell,label,summary,[role=button],.hc-click';
function hit(x, y, k) {
  let el = document.elementFromPoint(x, y); if (!el) return null;
  el = el.closest(CLICKABLE); if (!el || el.disabled || el.tagName === 'SELECT') return null;
  if (el.tagName === 'LABEL' && el.querySelector('input[type=file]')) return null;
  if (H.cfg.canClick && H.cfg.canClick(el, k) === false) return null;
  const r = el.getBoundingClientRect(); if (r.width < 2 || r.height < 2) return null;
  return el;
}
/* magnet: a fingertip is never pixel-perfect, so a button within a small ring "pulls" the cursor */
function target(x, y, k) {
  if (x < 0 || y < 0 || x > innerWidth || y > innerHeight) return null;
  let el = hit(x, y, k); if (el || !H.magnet) return el;
  const R = Math.max(16, Math.min(innerWidth, innerHeight) * .028);
  for (const rad of [R * .55, R]) for (let a = 0; a < 8; a++) {
    const px = x + Math.cos(a * Math.PI / 4) * rad, py = y + Math.sin(a * Math.PI / 4) * rad;
    if (px < 0 || py < 0 || px > innerWidth || py > innerHeight) continue;
    el = hit(px, py, k); if (el) return el;
  }
  return null;
}
function clearHover() { hovered.forEach(e => e.classList.remove('hc-t')); hovered.clear(); }
function doClick(el, k, x, y) {
  const c = curs[k]; c.classList.remove('click'); void c.offsetWidth; c.classList.add('click');
  if (H.cfg.doClick && H.cfg.doClick(el, k, x, y) === true) return;
  if (el.classList.contains('cell')) {
    el.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, cancelable: true, clientX: x, clientY: y, pointerId: 50 + k, pointerType: 'mouse', isPrimary: true }));
    return;
  }
  el.click();
}
function stepUI(dt, clicks) {
  const hov = new Set();
  for (let k = 0; k < H.n; k++) {
    const z = E.Z[k], c = curs[k], dw = z.dw;
    if (!(z.lock && z.vis)) { c.classList.remove('show'); dw.t = 0; dw.el = null; dw.key = null; continue; }
    c.classList.add('show'); c.classList.toggle('lost', z.lost > 2);
    c.style.transform = `translate(${z.sx}px,${z.sy}px)`;
    const gi = GICON[z.stable] || GICON['']; if (c._g !== gi) { c._g = gi; c.querySelector('b').textContent = gi; }
    const el = target(z.sx, z.sy, k); dw.cool = Math.max(0, dw.cool - dt);
    const key = el ? keyOf(el) : null;
    if (key !== dw.key) { dw.key = key; dw.el = el; dw.t = 0; dw.ax = z.sx; dw.ay = z.sy; dw.blocked = false; }
    else if (el) {
      dw.el = el; const tol = Math.max(30, innerWidth * .03);
      if (Math.hypot(z.sx - dw.ax, z.sy - dw.ay) > tol) { dw.ax = z.sx; dw.ay = z.sy; dw.t = 0; }
      else if (!dw.blocked && dw.cool <= 0 && z.stable !== 'fist' && (H.click !== 'fist' || el.closest('.hc-ov,.hc-pip'))) dw.t += dt;
    }
    if (el && dw.blocked && H.cfg.repeat && H.cfg.repeat(el)) dw.blocked = false;
    if (el) { hov.add(el); el.style.setProperty('--hc', COLS[k]); }
    let p = el && !dw.blocked ? dw.t / H.dwellT : 0;
    if (p >= 1) { doClick(el, k, z.sx, z.sy); dw.t = 0; dw.cool = .45; dw.blocked = true; p = 0; dw.ax = z.sx; dw.ay = z.sy; }
    c.style.setProperty('--p', p.toFixed(3));
  }
  for (const f of clicks) {
    if (!(H.click === 'fist' || H.click === 'both')) continue;
    const el = target(f.x, f.y, f.k);
    if (el) { doClick(el, f.k, f.x, f.y); const dw = E.Z[f.k].dw; dw.t = 0; dw.cool = .45; dw.blocked = true; }
  }
  hovered.forEach(e => { if (!hov.has(e)) e.classList.remove('hc-t'); });
  hov.forEach(e => e.classList.add('hc-t')); hovered = hov;
}

/* ------------------------------------------------------------------ 8 --- */
/* CAMERA                                                                    */
function procWidth() { return H.n <= 1 ? 320 : H.n === 2 ? 384 : 448; }
function reallocFor(vw, vh) {
  const pw = procWidth(), ph = Math.round(pw * vh / vw);
  pcv.width = pw; pcv.height = ph; alloc(pw, ph); setZones(H.n);
}
function camError(e) {
  const n = e && e.name;
  if (!window.isSecureContext && location.protocol !== 'file:') return 'Camera needs a secure page (https or localhost).';
  if (n === 'NotAllowedError' || n === 'SecurityError') return 'Camera is blocked. Allow it in the address bar, then press Start again.';
  if (n === 'NotFoundError' || n === 'OverconstrainedError') return 'No camera was found. Plug one in and press Start again.';
  if (n === 'NotReadableError' || n === 'AbortError') return 'The camera is busy in another app. Close it there and press Start again.';
  return 'Could not open the camera. Press Start to try again.';
}
async function openStream(deviceId) {
  const base = { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30, max: 60 } };
  const tries = deviceId ? [{ video: Object.assign({ deviceId: { exact: deviceId } }, base) }] : [];
  tries.push({ video: Object.assign({ facingMode: 'user' }, base) }, { video: true });
  let err;
  for (const c of tries) { try { return await navigator.mediaDevices.getUserMedia(Object.assign({ audio: false }, c)); } catch (e) { err = e; if (e.name === 'NotAllowedError' || e.name === 'SecurityError') break; } }
  throw err;
}
async function listCameras() {
  if (!camSel || !navigator.mediaDevices.enumerateDevices) return;
  try {
    const ds = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === 'videoinput');
    camSel.innerHTML = ds.map((d, i) => `<option value="${d.deviceId}">${d.label || 'Camera ' + (i + 1)}</option>`).join('');
    const cur = stream && stream.getVideoTracks()[0] && stream.getVideoTracks()[0].getSettings().deviceId;
    if (cur) camSel.value = cur; camSel.parentElement.hidden = ds.length < 2; devsLoaded = true;
  } catch (e) { /* ignore */ }
}
async function start() {
  if (H.on) { closePanel(); return; }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) { statusEl.textContent = 'Camera is not available in this browser. Open the game in Chrome, Edge or Safari.'; return; }
  statusEl.textContent = 'Waiting for camera permission…';
  try { stream = await openStream(H.camId); video.srcObject = stream; await video.play(); }
  catch (e) { statusEl.textContent = camError(e); stream = null; return; }
  const tr = stream.getVideoTracks()[0];
  /* ask the camera to keep exposure and white balance automatic (ignored where unsupported) */
  try { await tr.applyConstraints({ advanced: [{ exposureMode: 'continuous' }, { whiteBalanceMode: 'continuous' }] }); } catch (e) { /* optional */ }
  tr.addEventListener('ended', () => { if (H.on) { stop(); if (panel.classList.contains('show')) statusEl.textContent = 'The camera was disconnected.'; } });
  const vw = video.videoWidth || 640, vh = video.videoHeight || 480;
  for (const z of E.Z) unlockZone(z);
  reallocFor(vw, vh); E.first = true; setOn(true); ready = true; lastT = 0; frameN = 0;
  statusEl.textContent = 'Raise one open hand, or wave, to join';
  cancelAnimationFrame(raf); raf = requestAnimationFrame(loop);
  listCameras();
}
function stop() {
  cancelAnimationFrame(raf); CAL.cancel(); H.calibrating = false;
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  if (video) video.srcObject = null;
  ready = false; setOn(false); pip.classList.remove('show');
  for (const z of E.Z) unlockZone(z);
  if (!panel.classList.contains('show')) return;
  statusEl.textContent = 'Camera stopped'; pctx.clearRect(0, 0, prevCv.width, prevCv.height); renderChips(true);
}
document.addEventListener('visibilitychange', () => { if (!document.hidden && H.on) { cancelAnimationFrame(raf); lastT = 0; E.first = true; raf = requestAnimationFrame(loop); } });
let slow = 0;
function loop(t) {
  raf = requestAnimationFrame(loop);
  if (document.hidden || !ready || video.readyState < 2) return;
  if (t - lastT < 27) return;
  const dt = lastT ? Math.min(.12, (t - lastT) / 1000) : .033;
  if (lastT) E.fps = E.fps ? E.fps * .9 + .1 * (1000 / (t - lastT)) : 1000 / (t - lastT);
  lastT = t;
  if (video.videoWidth && Math.abs(video.videoWidth / video.videoHeight - E.w / E.h) > .02) { reallocFor(video.videoWidth, video.videoHeight); }
  try {
    pc.save(); pc.translate(pcv.width, 0); pc.scale(-1, 1); pc.drawImage(video, 0, 0, pcv.width, pcv.height); pc.restore();
    const d = pc.getImageData(0, 0, pcv.width, pcv.height).data;
    const clicks = processFrame(d, t / 1000, dt);
    stepUI(dt, clicks); frameN++;
    drawPreview(); if (frameN - lastChips >= 5) { lastChips = frameN; renderChips(); }
  } catch (err) { console.error(err); }
}

/* ------------------------------------------------------------------ 9 --- */
/* USER INTERFACE                                                            */
const CSS = `.hc-cur{position:fixed;left:0;top:0;z-index:99999;pointer-events:none;width:0;height:0;display:none;will-change:transform}
.hc-cur.show{display:block}
.hc-cur .r{position:absolute;left:-26px;top:-26px;width:52px;height:52px;border-radius:50%;background:conic-gradient(var(--c) calc(var(--p,0)*1turn),#ffffff55 0);-webkit-mask:radial-gradient(circle,transparent 19px,#000 20px);mask:radial-gradient(circle,transparent 19px,#000 20px)}
.hc-cur .d{position:absolute;left:-17px;top:-17px;width:34px;height:34px;border-radius:50%;background:var(--c);opacity:.28;border:3px solid #fff;box-sizing:border-box;box-shadow:0 2px 8px #0006}
.hc-cur b{position:absolute;left:-12px;top:-14px;font-size:24px;line-height:1;filter:drop-shadow(0 2px 2px #0007)}
.hc-cur i{position:absolute;left:14px;top:14px;font:900 11px ui-rounded,system-ui,sans-serif;font-style:normal;background:var(--c);color:#fff;border-radius:8px;padding:1px 6px;box-shadow:0 1px 3px #0006}
.hc-cur.lost{opacity:.5}
.hc-cur.click .d{animation:hcPop .4s}
@keyframes hcPop{40%{transform:scale(1.8);opacity:.7}}
.hc-t{outline:4px solid var(--hc,#ffb21f)!important;outline-offset:2px;filter:brightness(1.08)}
.hc-ov{position:fixed;inset:0;z-index:99990;display:none;align-items:flex-start;justify-content:center;padding:max(10px,env(safe-area-inset-top)) 10px max(10px,env(safe-area-inset-bottom));background:#1b0f2acc;-webkit-backdrop-filter:blur(6px);backdrop-filter:blur(6px);overflow:auto;overscroll-behavior:contain;font-family:ui-rounded,"Trebuchet MS",system-ui,sans-serif;color:#3b1d4a}
.hc-ov.show{display:flex}
.hc-box{margin:auto;width:min(640px,100%);background:linear-gradient(#fff,#fff4fa);border-radius:26px;padding:16px 18px 0;box-shadow:0 0 0 5px #fff,0 0 0 9px #ffc2dd,0 30px 80px #0007;text-align:center;box-sizing:border-box}
.hc-box h2{margin:0;font-size:clamp(20px,5vw,26px);font-weight:900;display:flex;gap:8px;align-items:center;justify-content:center}
.hc-sub{margin:4px 0 8px;font-size:13px;font-weight:700;opacity:.75;line-height:1.35}
.hc-prev{position:relative;width:min(100%,calc(min(38dvh,330px)*4/3));aspect-ratio:4/3;margin:0 auto;border-radius:16px;overflow:hidden;background:#150c20;box-shadow:0 0 0 3px #19e3ff55,0 0 22px #19e3ff55}
.hc-prev canvas{position:absolute;inset:0;width:100%;height:100%;display:block;object-fit:contain}
.hc-msg{position:absolute;left:0;right:0;bottom:5px;font:800 12px ui-monospace,monospace;color:#9ff;text-shadow:0 0 6px #000,0 0 3px #000;padding:0 8px}
.hc-chips{display:flex;flex-wrap:wrap;gap:6px;justify-content:center;margin:8px 0 0}
.hc-chip{display:flex;align-items:center;gap:6px;padding:4px 10px 4px 5px;border-radius:999px;background:#fff;border:2px solid var(--c);font-size:12px;font-weight:800;min-width:0;max-width:100%}
.hc-chip i{font-style:normal;color:#fff;background:var(--c);border-radius:999px;padding:1px 7px;font-weight:900}
.hc-chip span{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.hc-chip s{display:block;width:34px;height:6px;border-radius:3px;background:#0001;overflow:hidden;flex:none}
.hc-chip s u{display:block;height:100%;background:var(--c);width:var(--q,0%);transition:width .2s}
.hc-cal{margin:8px 0 0;padding:8px 10px;border-radius:14px;background:#fff0c9;border:2px dashed #ffb21f;font-size:13px;font-weight:800;line-height:1.35}
.hc-cal[hidden]{display:none}
.hc-cal .bars{display:flex;gap:6px;margin-top:6px}
.hc-cal .bars b{flex:1;height:8px;border-radius:4px;background:#0002;overflow:hidden}
.hc-cal .bars b u{display:block;height:100%;width:var(--p,0%);background:var(--c)}
.hc-row{display:flex;flex-wrap:wrap;align-items:center;justify-content:center;gap:6px 10px;margin:8px 0 0;font-size:13px;font-weight:800}
.hc-seg{display:inline-flex;background:#f6e3ee;border-radius:999px;padding:3px}
.hc-seg button,.hc-b{border:0;font:inherit;font-weight:800;font-size:13px;color:#3b1d4a;background:transparent;padding:7px 12px;border-radius:999px;cursor:pointer}
.hc-seg button.on{background:linear-gradient(#ff82b9,#ff4f98);color:#fff;box-shadow:0 2px 0 #d63a7d}
.hc-adv{margin:8px 0 0;text-align:left;font-size:13px;font-weight:700;background:#fbeef6;border-radius:14px;padding:2px 12px}
.hc-adv summary{cursor:pointer;font-weight:900;padding:8px 0;list-style:none;text-align:center}
.hc-adv summary::-webkit-details-marker{display:none}
.hc-adv .hc-row{justify-content:space-between;margin:4px 0 10px}
.hc-adv select{font:inherit;font-weight:700;max-width:100%;padding:5px 8px;border-radius:10px;border:2px solid #ecc3dc;background:#fff;color:inherit}
.hc-tips{margin:8px 0 0;padding:0 0 0 20px;text-align:left;font-size:12.5px;line-height:1.4;font-weight:600}
.hc-btns{position:sticky;bottom:0;display:flex;gap:8px;justify-content:center;margin:10px -18px 0;padding:10px 12px calc(10px + env(safe-area-inset-bottom));flex-wrap:wrap;background:linear-gradient(#fff4fa00,#fff4fa 28%);border-radius:0 0 26px 26px}
.hc-b{background:#fff;box-shadow:0 3px 0 #ecc3dc;padding:10px 16px;font-size:14px;display:inline-flex;align-items:center;gap:6px}
.hc-b.pri{background:linear-gradient(#ff82b9,#ff4f98);color:#fff;box-shadow:0 3px 0 #d63a7d}
.hc-b:active{transform:translateY(2px)}
.hc-b[hidden]{display:none}
.hc-pip{position:fixed;left:max(10px,env(safe-area-inset-left));bottom:max(10px,env(safe-area-inset-bottom));z-index:99980;width:min(210px,32vw);display:none;border-radius:14px;overflow:hidden;box-shadow:0 0 0 3px #fff,0 6px 22px #0007;cursor:pointer}
.hc-pip.show{display:block}
.hc-pip .hc-prev{width:100%;border-radius:0;box-shadow:none;aspect-ratio:4/3}
.hc-pip .hc-msg{display:none}
.hc-btn.on{background:#9dffb8!important;color:#0a3a1a!important}
.hc-btn.hcw{display:block;margin:10px auto 0;border:2px solid currentColor;background:#ffffffa8;border-radius:999px;padding:8px 18px;font:inherit;font-weight:800;font-size:14px;color:inherit;cursor:pointer}
.hc-btn.hcw.on{border-color:#1fa458}
.hc-btn.on::after{content:"";display:inline-block;width:8px;height:8px;border-radius:50%;background:#1fa458;margin-left:4px;vertical-align:middle}
@media (max-height:560px){.hc-sub,.hc-tips{display:none}.hc-prev{width:min(100%,calc(44dvh*4/3))}.hc-box{padding-top:10px}}
@media (max-width:420px){.hc-b{padding:9px 12px;font-size:13px}.hc-seg button{padding:6px 9px}}
@media (prefers-reduced-motion:reduce){.hc-cur .d{animation:none}}`;

function build() {
  const st = document.createElement('style'); st.textContent = CSS; document.head.appendChild(st);
  video = document.createElement('video'); video.setAttribute('playsinline', ''); video.muted = true;
  pcv = document.createElement('canvas'); pcv.width = 320; pcv.height = 240; pc = pcv.getContext('2d', { willReadFrequently: true });
  panel = document.createElement('div'); panel.className = 'hc-ov'; panel.setAttribute('role', 'dialog'); panel.setAttribute('aria-label', 'Hand control');
  panel.innerHTML = `<div class="hc-box"><h2>\u{1F590} Hand Control</h2><p class="hc-sub">Play with your hand. No mouse, no keyboard. The camera picture never leaves this device.</p>
<div id="hcHost"><div class="hc-prev" id="hcPrev"><canvas id="hcCv" width="320" height="240"></canvas><div class="hc-msg" id="hcMsg">Press Start camera</div></div></div>
<div class="hc-chips" id="hcChips"></div>
<div class="hc-cal" id="hcCal" hidden></div>
<div class="hc-row"><span>Players on camera</span><div class="hc-seg" id="hcN"></div></div>
<div class="hc-row"><span>Click by</span><div class="hc-seg" id="hcC"><button data-v="dwell">⏱ Hold still</button><button data-v="fist">✊ Close hand</button><button data-v="both">Both</button></div></div>
<details class="hc-adv" id="hcAdv"><summary>\u{1F527} Fine tuning</summary>
<div class="hc-row"><span>Detection</span><div class="hc-seg" id="hcS"><button data-v="0.7">Strict</button><button data-v="1">Normal</button><button data-v="1.5">Sensitive</button></div></div>
<div class="hc-row"><span>Pointer</span><div class="hc-seg" id="hcP"><button data-v="auto">Auto (fingertip)</button><button data-v="palm">Palm centre</button></div></div>
<div class="hc-row"><span>Hold time</span><div class="hc-seg" id="hcD"><button data-v="0.5">Fast</button><button data-v="0.75">Normal</button><button data-v="1.1">Slow</button></div></div>
<div class="hc-row" hidden><span>Camera</span><select id="hcCam" class="hc-nodwell"></select></div>
<div class="hc-row"><span>Show what the computer sees</span><div class="hc-seg" id="hcV"><button data-v="0">Off</button><button data-v="1">On</button></div></div>
<div class="hc-row"><span>Saved calibration</span><button class="hc-b hc-click" id="hcReset">Reset</button></div></details>
<ol class="hc-tips"><li>Stand 1 to 2 meters back with light on your hands. A plain wall behind you helps.</li><li>Each player stays in their own part of the picture, <b>P1 on the left</b>. Raise an open hand or <b>wave</b> to join.</li><li>Point with a finger for precise aiming. To click, hold still on a button, or close your hand into a fist.</li><li>Cursor jumpy or missing? Press <b>Calibrate</b> once. It teaches the camera your skin colour and how far you can reach.</li></ol>
<div class="hc-btns"><button class="hc-b pri hc-click" id="hcStart">\u{1F4F7} Start camera</button><button class="hc-b hc-click" id="hcCalib" hidden>\u{1F3AF} Calibrate</button><button class="hc-b hc-click" id="hcSkip" hidden>Skip</button><button class="hc-b hc-click" id="hcStop">⏹ Stop</button><button class="hc-b hc-click" id="hcDone">✔ Done</button></div></div>`;
  document.body.appendChild(panel);
  pip = document.createElement('div'); pip.className = 'hc-pip hc-click'; pip.setAttribute('aria-label', 'Hand control camera, tap to open settings'); document.body.appendChild(pip);
  const q = s => panel.querySelector(s);
  prevCv = q('#hcCv'); pctx = prevCv.getContext('2d'); statusEl = q('#hcMsg'); box = q('#hcPrev'); chipsEl = q('#hcChips'); calEl = q('#hcCal'); camSel = q('#hcCam');
  const hn = q('#hcN'); hn.innerHTML = Array.from({ length: H.max }, (_, i) => `<button data-v="${i + 1}" class="hc-click">${i + 1}</button>`).join('');
  const sync = () => {
    [...hn.children].forEach(b => b.classList.toggle('on', +b.dataset.v === H.n));
    const on = (id, v) => [...q(id).children].forEach(b => b.classList.toggle('on', String(b.dataset.v) === String(v)));
    on('#hcC', H.click); on('#hcS', H.sens); on('#hcP', H.pointer); on('#hcD', H.dwellT); on('#hcV', H.debug ? 1 : 0);
    q('#hcCalib').hidden = !H.on || H.calibrating; q('#hcSkip').hidden = !H.calibrating; q('#hcStart').hidden = H.on; q('#hcStop').hidden = !H.on;
  };
  hn.onclick = e => { const b = e.target.closest('button'); if (!b) return; setN(+b.dataset.v, true); sync(); };
  q('#hcC').onclick = e => { const b = e.target.closest('button'); if (!b) return; H.click = b.dataset.v; saveCfg(); sync(); };
  q('#hcS').onclick = e => { const b = e.target.closest('button'); if (!b) return; H.sens = +b.dataset.v; E.sens = H.sens; E.Z.forEach(z => z.skin.setSens(H.sens)); saveCfg(); sync(); };
  q('#hcP').onclick = e => { const b = e.target.closest('button'); if (!b) return; H.pointer = E.pointerMode = b.dataset.v; saveCfg(); sync(); };
  q('#hcD').onclick = e => { const b = e.target.closest('button'); if (!b) return; H.dwellT = +b.dataset.v; saveCfg(); sync(); };
  q('#hcV').onclick = e => { const b = e.target.closest('button'); if (!b) return; H.debug = b.dataset.v === '1'; saveCfg(); sync(); };
  camSel.onchange = () => { H.camId = camSel.value; saveCfg(); if (H.on) { stop(); start(); } };
  q('#hcReset').onclick = () => { clearCalibration(); statusEl.textContent = 'Calibration reset'; renderChips(true); };
  q('#hcStart').onclick = start; q('#hcStop').onclick = stop; q('#hcDone').onclick = closePanel;
  q('#hcCalib').onclick = startCalibration; q('#hcSkip').onclick = () => CAL.skip();
  pip.onclick = openPanel;
  panel.addEventListener('keydown', e => { if (e.key === 'Escape') closePanel(); });
  panel.addEventListener('click', e => { if (e.target === panel) closePanel(); });
  for (let i = 0; i < 4; i++) {
    const c = document.createElement('div'); c.className = 'hc-cur'; c.style.setProperty('--c', COLS[i]);
    c.innerHTML = '<div class="r"></div><div class="d"></div><b>\u{1F590}</b><i>' + NAMES[i] + '</i>'; document.body.appendChild(c); curs.push(c);
  }
  H._sync = sync; sync();
}
function saveCfg() { store.set('handCfg2', JSON.stringify({ n: H.n, click: H.click, sens: H.sens, pointer: H.pointer, dwell: H.dwellT, debug: H.debug, cam: H.camId })); }
function loadCfg() {
  try {
    const o = JSON.parse(store.get('handCfg2') || 'null'); if (!o) return;
    if (o.n >= 1 && o.n <= H.max) H.n = o.n;
    if (['dwell', 'fist', 'both'].includes(o.click)) H.click = o.click;
    if (o.sens >= .5 && o.sens <= 2) H.sens = o.sens;
    if (o.pointer === 'palm' || o.pointer === 'auto') H.pointer = o.pointer;
    if (o.dwell >= .3 && o.dwell <= 2) H.dwellT = o.dwell;
    H.debug = !!o.debug; if (typeof o.cam === 'string') H.camId = o.cam;
  } catch (e) { /* ignore */ }
}
function setN(n, user) {
  H.n = clamp(n, 1, H.max);
  for (let i = 0; i < 4; i++) { unlockZone(E.Z[i]); if (i >= H.n) curs[i].classList.remove('show'); }
  if (video && video.videoWidth && ready) { reallocFor(video.videoWidth, video.videoHeight); E.first = true; } else if (E.w) setZones(H.n);
  saveCfg(); if (user && H.cfg.onN) H.cfg.onN(H.n);
}
function openPanel() { panel.classList.add('show'); pip.classList.remove('show'); const host = panel.querySelector('#hcHost'); host.appendChild(box); H._sync(); renderChips(true); if (btns.length) btns.forEach(b => b.blur()); }
function closePanel() { if (H.calibrating) CAL.cancel(), endCalibration(); panel.classList.remove('show'); if (H.on) { pip.appendChild(box); pip.classList.add('show'); } }
function mkBtn(cls, label) {
  const b = document.createElement('button'); b.className = 'hc-btn hc-click ' + (cls || ''); b.type = 'button'; b.textContent = label || '\u{1F590}';
  b.setAttribute('aria-label', 'Hand control: play with your camera'); b.title = 'Hand control'; b.onclick = openPanel; btns.push(b); b.classList.toggle('on', H.on); return b;
}
function setOn(v) { H.on = v; btns.forEach(b => b.classList.toggle('on', v)); if (!v) { curs.forEach(c => c.classList.remove('show')); clearHover(); } if (H._sync) H._sync(); }

/* calibration glue */
function startCalibration() {
  if (!H.on) return;
  H.calibrating = true; CAL.onDone = endCalibration; CAL.start(H.n);
  for (let k = 0; k < H.n; k++) unlockZone(E.Z[k]);
  calEl.hidden = false; H._sync(); renderCal();
}
function endCalibration() {
  H.calibrating = false; renderCal(); H._sync();
  if (CAL.done) { statusEl.textContent = 'Calibration saved. Raise your hand to continue.'; setTimeout(() => { if (!H.calibrating) calEl.hidden = true; }, 3500); } else calEl.hidden = !CAL.msg;
}
function renderCal() {
  if (calEl.hidden) return;
  const bars = CAL.zs.map((q, k) => `<b style="--c:${COLS[k]};--p:${Math.round((CAL.phase === 'palm' ? q.prog : CAL.phase === 'reach' ? Math.min(1, CAL.t / 6) : 1) * 100)}%"><u></u></b>`).join('');
  const step = CAL.phase === 'palm' ? 'Step 1 of 2' : CAL.phase === 'reach' ? 'Step 2 of 2' : '';
  calEl.innerHTML = `${step ? step + ': ' : ''}${CAL.msg}${CAL.active ? `<div class="bars">${bars}</div>` : ''}`;
}
function renderChips(force) {
  if (!chipsEl || (!force && !panel.classList.contains('show'))) return;
  const items = [];
  for (let k = 0; k < H.n; k++) {
    const z = E.Z[k]; let txt, q = 0;
    if (!H.on) txt = 'Camera off';
    else if (z.lock && z.vis) { txt = z.lost ? 'Finding your hand…' : (GNAME[z.stable] || 'Hand') + (z.nf ? ' · ' + z.nf + ' finger' + (z.nf > 1 ? 's' : '') : ''); q = Math.round(z.conf * 100); }
    else if (z.lock) { txt = 'Lost, show your hand'; }
    else txt = z.skin.calibrated ? 'Raise your hand' : 'Raise your hand or wave';
    items.push(`<div class="hc-chip" style="--c:${COLS[k]};--q:${q}%"><i>${NAMES[k]}</i><span>${txt}</span><s><u></u></s></div>`);
  }
  chipsEl.innerHTML = items.join('');
  if (CAL.active || H.calibrating) renderCal();
}
/* friendly warnings about the room, shown on the preview */
function roomHint() {
  if (!E.N) return '';
  if (E.light < 42) return 'Too dark. Turn on a light.';
  if (E.light > 218) return 'Too bright. Avoid a window behind the screen.';
  for (let k = 0; k < H.n; k++) {
    const z = E.Z[k];
    if (z.lock && z.vis && z.r < 5.5) return NAMES[k] + ': move a little closer.';
  }
  let cov = 0; const m = E.mask, N = E.N; for (let i = 0; i < N; i += 7) cov += m[i];
  if (cov * 7 / N > .42) return 'The background looks skin-coloured. Press Calibrate.';
  return '';
}

/* preview: camera picture + what the engine understands */
let dbgImg = null, dbgCv = null;
function drawPreview() {
  if (!panel.classList.contains('show') && !pip.classList.contains('show')) return;
  const big = panel.classList.contains('show');
  const W = prevCv.width = big ? 480 : 240, Hh = prevCv.height = Math.round(W * E.h / E.w), n = H.n, sc = W / E.w;
  pctx.drawImage(pcv, 0, 0, W, Hh);
  if (H.debug && big) {
    if (!dbgCv || dbgCv.width !== E.w || dbgCv.height !== E.h) { dbgCv = document.createElement('canvas'); dbgCv.width = E.w; dbgCv.height = E.h; dbgImg = dbgCv.getContext('2d').createImageData(E.w, E.h); }
    const px = dbgImg.data; for (let i = 0, N = E.N; i < N; i++) { const o = i << 2; if (E.mask[i]) { px[o] = 40; px[o + 1] = 255; px[o + 2] = 120; px[o + 3] = 120; } else if (E.mot[i]) { px[o] = 255; px[o + 1] = 200; px[o + 2] = 0; px[o + 3] = 60; } else px[o + 3] = 0; }
    dbgCv.getContext('2d').putImageData(dbgImg, 0, 0); pctx.drawImage(dbgCv, 0, 0, W, Hh);
  }
  pctx.lineWidth = 2;
  for (let s = 0; s < n; s++) {
    const z = E.Z[s], x0 = s * W / n, sw = W / n;
    pctx.fillStyle = z.lock ? COLS[s] + '22' : '#0000'; pctx.fillRect(x0, 0, sw, Hh);
    if (s > 0) { pctx.strokeStyle = '#ffffffaa'; pctx.setLineDash([6, 6]); pctx.beginPath(); pctx.moveTo(x0, 0); pctx.lineTo(x0, Hh); pctx.stroke(); pctx.setLineDash([]); }
    pctx.fillStyle = COLS[s]; pctx.font = '900 14px ui-rounded,system-ui,sans-serif'; pctx.textAlign = 'left'; pctx.fillText(NAMES[s], x0 + 8, 20);
    if (CAL.active && CAL.phase === 'palm') {
      const g = CAL.guide(s), q = CAL.zs[s]; if (q) {
        pctx.strokeStyle = q.ok ? '#3ecf6e' : COLS[s]; pctx.setLineDash([8, 6]); pctx.beginPath(); pctx.arc(g.x * sc, g.y * sc, g.r * sc, 0, 7); pctx.stroke(); pctx.setLineDash([]);
        pctx.strokeStyle = COLS[s]; pctx.lineWidth = 6; pctx.beginPath(); pctx.arc(g.x * sc, g.y * sc, g.r * sc + 7, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * Math.min(1, q.prog)); pctx.stroke(); pctx.lineWidth = 2;
        pctx.fillStyle = '#fff'; pctx.textAlign = 'center'; pctx.font = '800 12px ui-rounded,system-ui,sans-serif'; pctx.fillText(q.ok ? 'Done' : 'Open palm here', g.x * sc, (g.y + g.r) * sc + 24);
      }
    }
    if (z.lock && z.a) {
      const a = z.a; pctx.strokeStyle = COLS[s];
      if (z.bx) pctx.strokeRect(z.bx[0] * sc, z.bx[1] * sc, (z.bx[2] - z.bx[0]) * sc, (z.bx[3] - z.bx[1]) * sc);
      pctx.beginPath(); pctx.arc(z.kx.p * sc, z.ky.p * sc, a.r * sc, 0, 7); pctx.stroke();
      for (const t of a.tips) { pctx.beginPath(); pctx.moveTo(z.kx.p * sc, z.ky.p * sc); pctx.lineTo(t.x * sc, t.y * sc); pctx.globalAlpha = .6; pctx.stroke(); pctx.globalAlpha = 1; pctx.fillStyle = '#fff'; pctx.beginPath(); pctx.arc(t.x * sc, t.y * sc, 4, 0, 7); pctx.fill(); pctx.strokeStyle = COLS[s]; pctx.stroke(); }
      if (z.pt) { pctx.beginPath(); pctx.arc(z.pt.x * sc, z.pt.y * sc, 7, 0, 7); pctx.fillStyle = COLS[s]; pctx.fill(); pctx.strokeStyle = '#fff'; pctx.stroke(); }
    } else if (!CAL.active) { pctx.fillStyle = '#fffc'; pctx.font = '800 12px ui-rounded,system-ui,sans-serif'; pctx.textAlign = 'center'; pctx.fillText('wave or raise a hand', x0 + sw / 2, Hh / 2); }
  }
  if (frameN % 6 === 0) {
    const hint = H.calibrating ? CAL.msg : roomHint();
    statusEl.textContent = hint || (E.fps ? Math.round(E.fps) + ' fps · ' + E.msAvg.toFixed(1) + ' ms' : '');
  }
}

/* ----------------------------------------------------------------- 10 --- */
/* PUBLIC API                                                                */
H.init = function (o) {
  H.cfg = o || {}; H.max = clamp((o && o.max) || 1, 1, 4); loadCfg(); loadZones();
  H.n = clamp(H.n, 1, H.max); E.sens = H.sens; E.pointerMode = H.pointer; E.Z.forEach(z => z.skin.setSens(H.sens));
  if (!panel) build(); if (E.w) setZones(H.n);
};
H.button = (cls, label) => (panel ? mkBtn(cls, label) : null);
H.has = k => H.on && k < H.n && E.Z[k].lock && E.Z[k].vis;
H.pos = k => ({ x: E.Z[k].sx, y: E.Z[k].sy });
H.gesture = k => (E.Z[k] && E.Z[k].lock ? E.Z[k].stable : '');
H.fingers = k => (E.Z[k] && E.Z[k].lock ? E.Z[k].nf : 0);
H.open = openPanel; H.stop = stop; H.calibrate = () => { openPanel(); if (H.on) startCalibration(); };
H.stats = () => ({ fps: E.fps, ms: E.msAvg, light: E.light, w: E.w, h: E.h, zones: E.Z.slice(0, H.n).map(z => ({ lock: z.lock, vis: z.vis, g: z.stable, nf: z.nf, r: z.r, conf: z.conf, calibrated: z.skin.calibrated })) });
H._lab = { E, alloc, setZones, processFrame, analyze, CAL, makeZone, unlockZone, SkinModel };
})();
