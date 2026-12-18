export const N_MIN = 2;
export const N_MAX = 1000;
export const FULL_HASSE_N = 7;
export const SVG_W = 720;
export const SLIDER_STEPS = 1000;
export const N_JUMPS = [
  2, 4, 6, 7, 8, 10, 12, 16, 20, 50, 80, 100, 200, 500, 800, 1000,
];

export type ColorBy = "trait" | "fitness";
export type TraitScale = "mean" | "sqrt";

/**
 * Layer trait z_n(k):
 *  - "mean": k / n ∈ [0, 1]  (mean allelic dose, Var_0 = 1/(4n))
 *  - "sqrt": (k - n/2) / √n  (variance-normalized, E_0 = 0, Var_0 = 1/4 for all n)
 */
export function layerTrait(k: number, n: number, traitScale: TraitScale = "mean"): number {
  return traitScale === "sqrt" ? (k - 0.5 * n) / Math.sqrt(n) : k / n;
}

/** Fixed display/slider window for z and z* in each trait encoding. */
export function traitWindow(traitScale: TraitScale = "mean"): { zMin: number; zMax: number } {
  return traitScale === "sqrt" ? { zMin: -1.5, zMax: 1.5 } : { zMin: 0, zMax: 1 };
}

export function clampZStar(value: number, traitScale: TraitScale = "mean"): number {
  const x = Number(value);
  const { zMin, zMax } = traitWindow(traitScale);
  const def = traitScale === "sqrt" ? 0 : 0.5;
  if (!Number.isFinite(x)) return def;
  return Math.min(zMax, Math.max(zMin, x));
}

export type NodePos = { x: number; y: number; k: number };
export type Edge = { x1: number; y1: number; x2: number; y2: number };
export type LayerBar = { k: number; x: number; y: number; w: number; h: number; count: number };

export type HasseLayout =
  | {
      mode: "nodes";
      pos: Map<number, NodePos>;
      edges: Edge[];
      r: number;
      colGap: number;
      left: number;
      top: number;
      plotH: number;
      height: number;
      counts: number[];
      bars?: undefined;
    }
  | {
      mode: "layers";
      pos: Map<number, NodePos>;
      edges: Edge[];
      r: number;
      colGap: number;
      left: number;
      top: number;
      plotH: number;
      height: number;
      counts: number[];
      bars: LayerBar[];
    };

export function formatCount(x: number): string {
  if (!Number.isFinite(x)) return "∞";
  if (x >= 1e9) {
    const [mant, exp] = x.toExponential(2).split("e");
    return `${mant}×10^${Number(exp)}`;
  }
  if (x >= 10_000) return Math.round(x).toLocaleString("en-US");
  return String(Math.round(x));
}

export function formatPow2(n: number): string {
  if (n <= 20) return (2 ** n).toLocaleString("en-US");
  return `2^${n}`;
}

export function formatEdges(n: number): string {
  if (n <= 20) return formatCount(n * 2 ** (n - 1));
  return `${n}×2^${n - 1}`;
}

export function nToSlider(n: number): number {
  const t = Math.log(n / N_MIN) / Math.log(N_MAX / N_MIN);
  return Math.round(SLIDER_STEPS * Math.min(1, Math.max(0, t)));
}

export function sliderToN(t: number): number {
  return clampN(N_MIN * (N_MAX / N_MIN) ** (Number(t) / SLIDER_STEPS));
}

export function kLabelStep(n: number): number {
  if (n <= 12) return 1;
  if (n <= 20) return 2;
  if (n <= 50) return 5;
  if (n <= 100) return 10;
  if (n <= 200) return 25;
  if (n <= 500) return 50;
  return 100;
}

export function clampN(value: number): number {
  const n = Math.round(Number(value));
  if (!Number.isFinite(n)) return 4;
  return Math.min(N_MAX, Math.max(N_MIN, n));
}

export function popcount(g: number): number {
  let w = 0;
  let x = g >>> 0;
  while (x) {
    w += x & 1;
    x >>>= 1;
  }
  return w;
}

export function bitstring(g: number, n: number): string {
  return g.toString(2).padStart(n, "0");
}

export function binomial(n: number, k: number): number {
  if (k < 0 || k > n) return 0;
  k = Math.min(k, n - k);
  let v = 1;
  for (let i = 1; i <= k; i++) v *= (n - k + i) / i;
  return v;
}

export function binomialLayerCounts(n: number): number[] {
  const c = new Array<number>(n + 1);
  c[0] = 1;
  for (let k = 1; k <= n; k++) c[k] = (c[k - 1] * (n - k + 1)) / k;
  return c;
}

export function traitFill(z: number): string {
  const v = Math.round(255 * (1 - z));
  return `rgb(${v}, ${v}, ${v})`;
}

export function clamp01(value: number): number {
  const x = Number(value);
  if (!Number.isFinite(x)) return 0.5;
  return Math.min(1, Math.max(0, x));
}

export const VS_MIN = 0.001;
export const VS_MAX = 1;
export const VS_DEFAULT = 0.0625; // s = 1/(2 Vs) = 8
export const VS_SLIDER_STEPS = 1000;

export function clampVs(value: number): number {
  const x = Number(value);
  if (!Number.isFinite(x)) return VS_DEFAULT;
  return Math.min(VS_MAX, Math.max(VS_MIN, x));
}

export function vsToSlider(vs: number): number {
  const t = Math.log(vs / VS_MIN) / Math.log(VS_MAX / VS_MIN);
  return Math.round(VS_SLIDER_STEPS * Math.min(1, Math.max(0, t)));
}

export function sliderToVs(t: number): number {
  return clampVs(VS_MIN * (VS_MAX / VS_MIN) ** (Number(t) / VS_SLIDER_STEPS));
}

export function sFromVs(vs: number): number {
  return 1 / (2 * vs);
}

export const BOLTZMANN_N_JUMPS = [
  2, 3, 4, 5, 6, 7, 8, 10, 16, 20, 50, 100, 200, 500, 1000,
];
export const NPOP_MIN = 5;
export const NPOP_MAX = 200;
export const NPOP_DEFAULT = 50;
export const ALPHA_MIN = 0.2;
export const ALPHA_MAX = 10;
export const ALPHA_DEFAULT = 2;
export const ALPHA_SLIDER_STEPS = 400;
export const ALPHA0_MIN = 1;
export const ALPHA0_MAX = 65536;
export const ALPHA0_DEFAULT = 32;
export const ALPHA0_SLIDER_STEPS = 400;
export const ALPHA0_JUMPS = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192];

export function clampNpop(value: number): number {
  const x = Number(value);
  if (!Number.isFinite(x)) return NPOP_DEFAULT;
  return Math.min(NPOP_MAX, Math.max(NPOP_MIN, Math.round(x)));
}

export function clampAlpha(value: number): number {
  const x = Number(value);
  if (!Number.isFinite(x)) return ALPHA_DEFAULT;
  return Math.min(ALPHA_MAX, Math.max(ALPHA_MIN, x));
}

export function alphaToSlider(a: number): number {
  const t = Math.log(a / ALPHA_MIN) / Math.log(ALPHA_MAX / ALPHA_MIN);
  return Math.round(ALPHA_SLIDER_STEPS * Math.min(1, Math.max(0, t)));
}

export function sliderToAlpha(t: number): number {
  return clampAlpha(
    ALPHA_MIN * (ALPHA_MAX / ALPHA_MIN) ** (Number(t) / ALPHA_SLIDER_STEPS),
  );
}

export function clampAlpha0(value: number): number {
  const x = Number(value);
  if (!Number.isFinite(x)) return ALPHA0_DEFAULT;
  return Math.min(ALPHA0_MAX, Math.max(ALPHA0_MIN, x));
}

export function alpha0ToSlider(a: number): number {
  const t = Math.log(a / ALPHA0_MIN) / Math.log(ALPHA0_MAX / ALPHA0_MIN);
  return Math.round(ALPHA0_SLIDER_STEPS * Math.min(1, Math.max(0, t)));
}

export function sliderToAlpha0(t: number): number {
  return clampAlpha0(
    ALPHA0_MIN * (ALPHA0_MAX / ALPHA0_MIN) ** (Number(t) / ALPHA0_SLIDER_STEPS),
  );
}

export function logAlphaFromAlpha0(alpha0: number, n: number): number {
  return Math.log(alpha0) - n * Math.LN2;
}

export function formatSci(x: number, digits = 2): string {
  if (!Number.isFinite(x)) return "—";
  if (x === 0) return "0";
  const ax = Math.abs(x);
  if (ax >= 1 && ax < 10000) return x.toFixed(ax >= 100 ? 0 : 2);
  if (ax >= 0.01 && ax < 1) return x.toFixed(3);
  return x.toExponential(digits);
}

export function impliedAlpha0(alpha: number, n: number): number {
  const l = Math.log(alpha) + n * Math.LN2;
  return l > 700 ? Infinity : Math.exp(l);
}

export function impliedAlpha(alpha0: number, n: number): number {
  return Math.exp(logAlphaFromAlpha0(alpha0, n));
}

export const SIMPSON_MIN = 0.05;
export const SIMPSON_MAX = 0.9;
export const SIMPSON_DEFAULT = 0.3;
export const SIMPSON_SLIDER_STEPS = 400;
export const SIMPSON_JUMPS = [0.26, 0.3, 0.4, 0.5, 0.6, 0.75];
export const DEMO_N_JUMPS = [4, 8, 16, 32, 64, 128, 256];

export type DemoScaling = "c" | "alpha0";
export type DemoRegime = {
  id: string;
  label: string;
  hint: string;
  scaling: DemoScaling;
  n: number;
  npop: number;
  vs: number;
  zStar: number;
  c?: number;
  alpha0?: number;
  sweep: { n: number; eta: number }[];
};

/** Offline Hamming-layer Boltzmann; even n. For the talk, pick one and step n. */
export const DEMO_REGIMES: DemoRegime[] = [
  {
    id: "default-c",
    label: "default c=0.3",
    hint: "E[S]=c held. η ≈ 7 → 19 → 36 from n=4 to 16 to 256, then slows.",
    scaling: "c",
    n: 4,
    npop: 50,
    vs: 0.0625,
    zStar: 0.5,
    c: 0.3,
    sweep: [
      { n: 4, eta: 7.25 },
      { n: 8, eta: 14.6 },
      { n: 16, eta: 18.8 },
      { n: 32, eta: 22.8 },
      { n: 64, eta: 27.5 },
      { n: 128, eta: 32.9 },
      { n: 256, eta: 36.1 },
      { n: 1000, eta: 38.2 },
    ],
  },
  {
    id: "poster",
    label: "steep: c=0.75, N=100",
    hint: "Best live demo. η ≈ 27 → 103 → 375 from n=4 to 16 to 256.",
    scaling: "c",
    n: 4,
    npop: 100,
    vs: 0.0625,
    zStar: 0.5,
    c: 0.75,
    sweep: [
      { n: 4, eta: 26.7 },
      { n: 8, eta: 57.5 },
      { n: 16, eta: 103 },
      { n: 32, eta: 164 },
      { n: 64, eta: 206 },
      { n: 128, eta: 274 },
      { n: 256, eta: 375 },
      { n: 1000, eta: 597 },
    ],
  },
  {
    id: "strong",
    label: "narrower peak Vs=0.02",
    hint: "Same c=0.3, N=50 as default, but Vs=0.02 instead of 0.0625 — a tighter fitness hill (stronger stabilizing selection). Rise continues through n=1000.",
    scaling: "c",
    n: 4,
    npop: 50,
    vs: 0.02,
    zStar: 0.5,
    c: 0.3,
    sweep: [
      { n: 4, eta: 4.04 },
      { n: 8, eta: 8.68 },
      { n: 16, eta: 12.2 },
      { n: 32, eta: 17.9 },
      { n: 64, eta: 21.9 },
      { n: 128, eta: 24.7 },
      { n: 256, eta: 31.2 },
      { n: 1000, eta: 38.4 },
    ],
  },
  {
    id: "alpha0-4",
    label: "α₀=4 fixed",
    hint: "Other same-neutral: hold Kα. Even n. η ≈ 9.6 → 22.9 from n=4 to 256.",
    scaling: "alpha0",
    n: 4,
    npop: 50,
    vs: 0.0625,
    zStar: 0.5,
    alpha0: 4,
    sweep: [
      { n: 4, eta: 9.63 },
      { n: 8, eta: 14.4 },
      { n: 16, eta: 11.4 },
      { n: 32, eta: 15.7 },
      { n: 64, eta: 18.5 },
      { n: 128, eta: 18.9 },
      { n: 256, eta: 22.9 },
    ],
  },
];

export function demoMatches(
  r: DemoRegime,
  npop: number,
  vs: number,
  zStar: number,
  simpsonC: number,
  alpha0: number,
): boolean {
  if (r.npop !== npop) return false;
  if (Math.abs(r.vs - vs) > 1e-6) return false;
  if (Math.abs(r.zStar - zStar) > 1e-6) return false;
  if (r.scaling === "c") return Math.abs((r.c ?? 0) - simpsonC) < 0.005;
  return Math.abs((r.alpha0 ?? 0) - alpha0) < 1e-9;
}

export function clampSimpson(value: number): number {
  const x = Number(value);
  if (!Number.isFinite(x)) return SIMPSON_DEFAULT;
  return Math.min(SIMPSON_MAX, Math.max(SIMPSON_MIN, x));
}

export function simpsonToSlider(c: number): number {
  return Math.round(
    SIMPSON_SLIDER_STEPS * ((c - SIMPSON_MIN) / (SIMPSON_MAX - SIMPSON_MIN)),
  );
}

export function sliderToSimpson(t: number): number {
  return clampSimpson(
    SIMPSON_MIN + (Number(t) / SIMPSON_SLIDER_STEPS) * (SIMPSON_MAX - SIMPSON_MIN),
  );
}

export function simpsonFloor(n: number): number {
  if (n >= 50) return 0;
  return 2 ** -n;
}

export function expectedSimpson(alpha: number, n: number, logAlpha?: number): number {
  const la =
    logAlpha !== undefined && Number.isFinite(logAlpha)
      ? logAlpha
      : Math.log(alpha);
  if (!Number.isFinite(la)) return NaN;
  const alpha0 = Math.exp(la + n * Math.LN2);
  const a = Math.exp(la);
  if (!Number.isFinite(alpha0)) return 0;
  if (!(a > 0) || !Number.isFinite(a)) return 1 / (alpha0 + 1);
  return (a + 1) / (alpha0 + 1);
}

export function alphaFromSimpson(
  c: number,
  n: number,
): { ok: true; logAlpha: number; alpha: number; alpha0: number } | { ok: false } {
  const floor = simpsonFloor(n);
  if (!(c > floor && c < 1)) return { ok: false };
  if (n >= 50) {
    const logAlpha = Math.log(1 - c) - Math.log(c) - n * Math.LN2;
    return { ok: true, logAlpha, alpha: Math.exp(logAlpha), alpha0: (1 - c) / c };
  }
  const K = 2 ** n;
  const den = c * K - 1;
  if (den <= 0) return { ok: false };
  const a = (1 - c) / den;
  if (!(a > 0) || !Number.isFinite(a)) return { ok: false };
  return { ok: true, logAlpha: Math.log(a), alpha: a, alpha0: K * a };
}

function mulberry32(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s += 0x6d2b79f5;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randn(rng: () => number): number {
  const u = Math.max(rng(), 1e-12);
  const v = Math.max(rng(), 1e-12);
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function randGamma(a: number, rng: () => number): number {
  if (a < 1) {
    const u = Math.max(rng(), 1e-12);
    return randGamma(a + 1, rng) * u ** (1 / a);
  }
  const d = a - 1 / 3;
  const c = 1 / Math.sqrt(9 * d);
  for (;;) {
    let x = 0;
    let v = 0;
    do {
      x = randn(rng);
      v = 1 + c * x;
    } while (v <= 0);
    v = v * v * v;
    const u = rng();
    if (u < 1 - 0.0331 * x * x * x * x) return d * v;
    if (Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
  }
}

function logBinoms(n: number): number[] {
  const L = new Array<number>(n + 1);
  L[0] = 0;
  for (let k = 1; k <= n; k++) {
    L[k] = L[k - 1] + Math.log(n - k + 1) - Math.log(k);
  }
  return L;
}

function omegaLayers(
  n: number,
  vs: number,
  zStar: number,
  traitScale: TraitScale = "mean",
): number[] {
  const w = new Array<number>(n + 1);
  for (let k = 0; k <= n; k++) {
    const d = layerTrait(k, n, traitScale) - zStar;
    w[k] = Math.exp(-(d * d) / (2 * vs));
  }
  return w;
}

/**
 * Draw log G with G ~ Gamma(exp(logA), 1), exact across all scales:
 *  - logA > 11.5 (a ≳ 1e5): log-Gaussian via log1p
 *  - 0 ≤ logA ≤ 11.5     : Marsaglia-Tsang Gamma(a, 1)
 *  - -700 ≤ logA < 0     : Stuart's theorem log G = log Gamma(a+1,1) + log(U)/a
 *  - logA < -700         : underflow to -Infinity (0 mass)
 */
function sampleLogGamma1(logA: number, rng: () => number): number {
  if (logA > 11.5) {
    const scale = Math.exp(-0.5 * logA);
    const arg = Math.max(-0.999999, randn(rng) * scale);
    return logA + Math.log1p(arg);
  }
  if (logA >= 0) {
    return Math.log(Math.max(randGamma(Math.exp(logA), rng), 1e-300));
  }
  if (logA < -700) {
    return -Infinity;
  }
  const a = Math.exp(logA);
  const g1 = randGamma(a + 1, rng);
  const u = Math.max(rng(), 1e-300);
  return Math.log(Math.max(g1, 1e-300)) + Math.log(u) / a;
}

function sampleLayerDirichletWithLogG(
  n: number,
  logAlpha: number,
  logB: number[],
  rng: () => number,
): { x: Float64Array; logG: Float64Array } {
  const m = n + 1;
  const logG = new Float64Array(m);
  let maxL = -Infinity;
  for (let k = 0; k < m; k++) {
    const lg = sampleLogGamma1(logAlpha + logB[k], rng);
    logG[k] = lg;
    if (lg > maxL) maxL = lg;
  }
  const x = new Float64Array(m);
  let s = 0;
  for (let k = 0; k < m; k++) {
    const v = Number.isFinite(logG[k]) ? Math.exp(logG[k] - maxL) : 0;
    x[k] = v;
    s += v;
  }
  const inv = s > 0 ? 1 / s : 1;
  for (let k = 0; k < m; k++) x[k] *= inv;
  return { x, logG };
}

function sampleLayerDirichlet(
  n: number,
  logAlpha: number,
  logB: number[],
  rng: () => number,
): number[] {
  return Array.from(sampleLayerDirichletWithLogG(n, logAlpha, logB, rng).x);
}

/** p log₂(p/q). Zero if p is numerically 0. Every KL and C(x) uses this base. */
function klTerm2(p: number, q: number): number {
  if (p <= 1e-18) return 0;
  return p * Math.log2(p / Math.max(q, 1e-300));
}

// ───────────────────── SMC + thermodynamic integration ─────────────────────
// Ported from eta_maint_boltzmann.py: a resample-move sequential Monte Carlo
// sampler along the tempered path ρ_t ∝ W^t φ (t: 0 → 2N), plus thermodynamic
// integration of log Z. Used automatically when plain importance sampling
// degrades (ESS fraction below AUTO_ESS_FRAC).
const AUTO_ESS_FRAC = 0.05;
/** All n up to N_MAX use SMC/TI when IS degrades. */
export const SMC_MAX_N = N_MAX;
const SMC_SWEEPS = 2;

function logaddexp(a: number, b: number): number {
  if (a === -Infinity) return b;
  if (b === -Infinity) return a;
  const m = a > b ? a : b;
  return m + Math.log1p(Math.exp(-Math.abs(a - b)));
}

function logsumexp(a: ArrayLike<number>): number {
  let m = -Infinity;
  for (let i = 0; i < a.length; i++) if (a[i] > m) m = a[i];
  if (!Number.isFinite(m)) return m;
  let s = 0;
  for (let i = 0; i < a.length; i++) s += Math.exp(a[i] - m);
  return m + Math.log(s);
}

/** ESS fraction of (possibly unnormalised) log-weights. */
function essFrac(logw: ArrayLike<number>): number {
  const ls = logsumexp(logw);
  let s2 = 0;
  for (let i = 0; i < logw.length; i++) s2 += Math.exp(2 * (logw[i] - ls));
  return 1 / (s2 * logw.length);
}

/** Weighted mean / variance from normalised-ish log-weights (any offset ok). */
function wStats(vals: ArrayLike<number>, logw: ArrayLike<number>): { mean: number; var: number } {
  let mw = -Infinity;
  for (let i = 0; i < logw.length; i++) if (logw[i] > mw) mw = logw[i];
  let sw = 0;
  const w = new Float64Array(logw.length);
  for (let i = 0; i < logw.length; i++) {
    w[i] = Math.exp(logw[i] - mw);
    sw += w[i];
  }
  let mean = 0;
  for (let i = 0; i < w.length; i++) mean += (w[i] / sw) * vals[i];
  let v = 0;
  for (let i = 0; i < w.length; i++) v += (w[i] / sw) * (vals[i] - mean) ** 2;
  return { mean, var: v };
}

/** ∫ g dt via piecewise cubic Hermite using g and g'=gp at the nodes. */
function hermiteIntegral(g: number[], gp: number[], t: number[]): number {
  let s = 0;
  for (let i = 0; i + 1 < t.length; i++) {
    const h = t[i + 1] - t[i];
    s += 0.5 * h * (g[i] + g[i + 1]) + ((h * h) / 12) * (gp[i] - gp[i + 1]);
  }
  return s;
}

/** Largest Δt ≤ rem whose reweight from equal weights keeps ESS ≥ target. */
function chooseDt(lnW: Float64Array, rem: number, target: number): number {
  const frac = (dt: number): number => {
    const lw = new Float64Array(lnW.length);
    for (let i = 0; i < lnW.length; i++) lw[i] = dt * lnW[i];
    return essFrac(lw);
  };
  if (frac(rem) >= target) return rem;
  let lo = 0;
  let hi = rem;
  for (let it = 0; it < 60; it++) {
    const mid = 0.5 * (lo + hi);
    if (frac(mid) >= target) lo = mid;
    else hi = mid;
  }
  return Math.max(lo, rem * 1e-9);
}

/** Systematic resampling; returns parent indices for each of P particles. */
function systematicResample(logw: Float64Array, rng: () => number): Int32Array {
  const P = logw.length;
  const ls = logsumexp(logw);
  const cum = new Float64Array(P);
  let acc = 0;
  for (let i = 0; i < P; i++) {
    acc += Math.exp(logw[i] - ls);
    cum[i] = acc;
  }
  const idx = new Int32Array(P);
  const u0 = rng();
  let j = 0;
  for (let i = 0; i < P; i++) {
    const pos = (u0 + i) / P;
    while (j < P - 1 && cum[j] < pos) j++;
    idx[i] = j;
  }
  return idx;
}

/**
 * Exact Lukacs pair-Beta MH update on layers (i, j) in logG-space.
 * Proposes u' from w_i Beta(a_i+1, a_j) + w_j Beta(a_i, a_j+1) with
 * w_i / w_j = (a_i W_i^t) / (a_j W_j^t). Restricting to s = X_i + X_j > 1e-12
 * is strictly reversible because s is invariant under the move.
 */
function pairTiltedUpdate(
  logG: Float64Array[],
  X: Float64Array[],
  W: Float64Array,
  colMax: Float64Array,
  i: number,
  j: number,
  oi: number,
  oj: number,
  lsI: number,
  lsJ: number,
  t: number,
  rng: () => number,
): void {
  if (i === j) return;
  const P = X.length;
  const lsMin = Math.min(lsI, lsJ);
  const usePlainBeta = lsMin >= -1.0;
  const lsIPlus = logaddexp(lsI, 0);
  const lsJPlus = logaddexp(lsJ, 0);
  let mxI = 0;
  let mxJ = 0;
  for (let p = 0; p < P; p++) {
    const xp = X[p];
    let xi = xp[i];
    let xj = xp[j];
    const s = xi + xj;
    if (s > 1e-12) {
      const Wcur = Math.max(W[p], 1e-300);
      const c0 = Math.max(Wcur - xi * oi - xj * oj, 0);
      const lgp = logG[p];
      const lgi = lgp[i];
      const lgj = lgp[j];
      const logS = logaddexp(lgi, lgj);

      let dp: number;
      let logUp: number;
      let log1mUp: number;
      let Wp: number;
      let logAcc: number;
      let xi2: number;
      let xj2: number;

      if (usePlainBeta) {
        const lg0 = sampleLogGamma1(lsI, rng);
        const lg1 = sampleLogGamma1(lsJ, rng);
        dp = lg1 - lg0;
        logUp = -logaddexp(0, dp);
        log1mUp = -logaddexp(0, -dp);
        xi2 = s * Math.exp(Math.max(-700, logUp));
        xj2 = s * Math.exp(Math.max(-700, log1mUp));
        Wp = Math.max(c0 + xi2 * oi + xj2 * oj, 1e-300);
        logAcc = t * (Math.log(Wp) - Math.log(Wcur));
      } else {
        const Wi = Math.max(c0 + s * oi, 1e-300);
        const Wj = Math.max(c0 + s * oj, 1e-300);
        const logWiT = t * Math.log(Wi);
        const logWjT = t * Math.log(Wj);

        const logit = Math.min(700, Math.max(-700, lsJ + logWjT - (lsI + logWiT)));
        const wi = 1 / (1 + Math.exp(logit));
        const chooseI = rng() < wi;
        const lg0 = sampleLogGamma1(chooseI ? lsIPlus : lsI, rng);
        const lg1 = sampleLogGamma1(chooseI ? lsJ : lsJPlus, rng);
        dp = lg1 - lg0;

        const d = lgj - lgi;
        const logU = -logaddexp(0, d);
        const log1mU = -logaddexp(0, -d);
        logUp = -logaddexp(0, dp);
        log1mUp = -logaddexp(0, -dp);

        xi2 = s * Math.exp(Math.max(-700, logUp));
        xj2 = s * Math.exp(Math.max(-700, log1mUp));
        Wp = Math.max(c0 + xi2 * oi + xj2 * oj, 1e-300);

        const luCur = logaddexp(logU + logWiT, log1mU + logWjT);
        const luPrp = logaddexp(logUp + logWiT, log1mUp + logWjT);
        logAcc = t * (Math.log(Wp) - Math.log(Wcur)) + (luCur - luPrp);
      }

      if (Math.log(Math.max(rng(), 1e-300)) < logAcc) {
        xi = xi2;
        xj = xj2;
        xp[i] = xi2;
        xp[j] = xj2;
        W[p] = Wp;
        lgp[i] = logS + logUp;
        lgp[j] = logS + log1mUp;
      }
    }
    if (xi > mxI) mxI = xi;
    if (xj > mxJ) mxJ = xj;
  }
  colMax[i] = mxI;
  colMax[j] = mxJ;
}

/** Rejuvenate (logG, X, W) under ρ_t ∝ W^t φ using tilted-Beta pair moves. */
function mcmcMoves(
  logG: Float64Array[],
  X: Float64Array[],
  W: Float64Array,
  omega: number[],
  logShape: number[],
  t: number,
  core: number[],
  rng: () => number,
  sweeps: number,
): void {
  const P = X.length;
  const m = omega.length;
  const L = core.length;
  if (L < 2) return;

  let keq = core[0];
  let bestScore = -Infinity;
  for (let idx = 0; idx < L; idx++) {
    const k = core[idx];
    const sc = logShape[k] + t * Math.log(Math.max(omega[k], 1e-300));
    if (sc > bestScore) {
      bestScore = sc;
      keq = k;
    }
  }
  const half = Math.max(6, Math.ceil(0.8 * Math.sqrt(m)));
  const winLo = Math.max(core[0], keq - half);
  const winHi = Math.min(core[L - 1], keq + half);
  const winLen = winHi - winLo + 1;

  const colMax = new Float64Array(m);
  for (let p = 0; p < P; p++) {
    const xp = X[p];
    for (let k = core[0]; k <= core[L - 1]; k++) {
      if (xp[k] > colMax[k]) colMax[k] = xp[k];
    }
  }

  for (let sweep = 0; sweep < sweeps; sweep++) {
    for (let a = 0; a < L; a++) {
      const i = core[a];
      const j = winLo + Math.floor(rng() * winLen);
      if (i === j || colMax[i] + colMax[j] <= 1e-12) continue;
      pairTiltedUpdate(logG, X, W, colMax, i, j, omega[i], omega[j], logShape[i], logShape[j], t, rng);
    }
    const forward = sweep % 2 === 0;
    for (let a = 0; a < winLen - 1; a++) {
      const i = forward ? winLo + a : winHi - 1 - a;
      const j = i + 1;
      if (colMax[i] + colMax[j] <= 1e-12) continue;
      pairTiltedUpdate(logG, X, W, colMax, i, j, omega[i], omega[j], logShape[i], logShape[j], t, rng);
    }
  }
}

type SmcResult = {
  logZti: number;
  Dbits: number;
  meanC: number;
  meanLogW: number;
  meanW: number;
  meanZ: number;
  psiZ: number[];
  minEssFrac: number;
  steps: number;
};

/** Resample-move SMC along ρ_t ∝ W^t φ with thermodynamic-integration log Z. */
function smcEstimate(
  n: number,
  omega: number[],
  logB: number[],
  logAlpha: number,
  Npop: number,
  P: number,
  rng: () => number,
  traitScale: TraitScale = "mean",
): SmcResult {
  const m = n + 1;
  const tN = 2 * Npop;
  const logOmega = omega.map((w) => Math.log(Math.max(w, 1e-300)));
  const logShape = logB.map((b) => logAlpha + b);

  const logG: Float64Array[] = new Array(P);
  const X: Float64Array[] = new Array(P);
  const W = new Float64Array(P);
  const lnW = new Float64Array(P);
  for (let p = 0; p < P; p++) {
    const draw = sampleLayerDirichletWithLogG(n, logAlpha, logB, rng);
    logG[p] = draw.logG;
    X[p] = draw.x;
    let w = 0;
    for (let k = 0; k < m; k++) w += draw.x[k] * omega[k];
    w = Math.max(w, 1e-300);
    W[p] = w;
    lnW[p] = Math.log(w);
  }

  // Core layers: those carrying mass, extended to the fitness optimum k*.
  let top = -Infinity;
  for (let k = 0; k < m; k++) if (logShape[k] > top) top = logShape[k];
  let loC = m;
  let hiC = -1;
  for (let k = 0; k < m; k++) {
    if (logShape[k] >= top - 40) {
      if (k < loC) loC = k;
      if (k > hiC) hiC = k;
    }
  }
  let kstar = 0;
  for (let k = 1; k < m; k++) if (omega[k] > omega[kstar]) kstar = k;
  loC = Math.min(loC, kstar);
  hiC = Math.max(hiC, kstar);
  const core: number[] = [];
  for (let k = loC; k <= hiC; k++) core.push(k);

  const meanOf = (arr: Float64Array): number => {
    let s = 0;
    for (let i = 0; i < arr.length; i++) s += arr[i];
    return s / arr.length;
  };
  const varOf = (arr: Float64Array): number => {
    const mu = meanOf(arr);
    let s = 0;
    for (let i = 0; i < arr.length; i++) s += (arr[i] - mu) ** 2;
    return s / arr.length;
  };

  let t = 0;
  const tNodes = [0];
  const gNodes = [meanOf(lnW)];
  const vNodes = [varOf(lnW)];
  let minEss = 1;
  let steps = 0;
  const maxSteps = 400;
  const inc = new Float64Array(P);
  const sweeps = n <= 8 ? 5 : SMC_SWEEPS;
  while (t < tN - 1e-12 && steps < maxSteps) {
    steps++;
    const dt = chooseDt(lnW, tN - t, 0.5);
    for (let p = 0; p < P; p++) inc[p] = dt * lnW[p];
    const ls = logsumexp(inc);
    const normLogw = new Float64Array(P);
    for (let p = 0; p < P; p++) normLogw[p] = inc[p] - ls;
    t += dt;
    const ef = essFrac(normLogw);
    if (ef < minEss) minEss = ef;
    const st = wStats(lnW, normLogw);
    tNodes.push(t);
    gNodes.push(st.mean);
    vNodes.push(st.var);
    // Resample + rejuvenate so particles track ρ_t.
    const idx = systematicResample(normLogw, rng);
    const nLogG: Float64Array[] = new Array(P);
    const nX: Float64Array[] = new Array(P);
    const nW = new Float64Array(P);
    for (let p = 0; p < P; p++) {
      nLogG[p] = logG[idx[p]].slice();
      nX[p] = X[idx[p]].slice();
      nW[p] = W[idx[p]];
    }
    mcmcMoves(nLogG, nX, nW, omega, logShape, t, core, rng, sweeps);
    for (let p = 0; p < P; p++) {
      logG[p] = nLogG[p];
      X[p] = nX[p];
      W[p] = nW[p];
      lnW[p] = Math.log(Math.max(nW[p], 1e-300));
    }
  }

  // ρ*-expectations from the final equal-weight, rejuvenated particles.
  const psiZ = new Array<number>(m).fill(0);
  let meanC = 0;
  let meanZ = 0;
  for (let p = 0; p < P; p++) {
    const x = X[p];
    let A = 0;
    for (let k = 0; k < m; k++) {
      A += x[k] * omega[k] * logOmega[k];
      psiZ[k] += x[k];
    }
    const Wp = Math.max(W[p], 1e-300);
    const cNats = A / Wp - Math.log(Wp);
    meanC += Math.max(cNats, 0) / Math.LN2;
    let z = 0;
    for (let k = 0; k < m; k++) z += x[k] * layerTrait(k, n, traitScale);
    meanZ += z;
  }
  meanC /= P;
  meanZ /= P;
  for (let k = 0; k < m; k++) psiZ[k] /= P;

  const meanLogW = meanOf(lnW);
  const meanW = meanOf(W);
  gNodes[gNodes.length - 1] = meanLogW;
  vNodes[vNodes.length - 1] = varOf(lnW);
  const logZti = hermiteIntegral(gNodes, vNodes, tNodes);
  const DtiNats = Math.max(tN * meanLogW - logZti, 0);
  return {
    logZti,
    Dbits: DtiNats / Math.LN2,
    meanC,
    meanLogW,
    meanW,
    meanZ,
    psiZ,
    minEssFrac: minEss,
    steps,
  };
}

export type BoltzResult = {
  /** D_KL(ψ* ‖ φ*) in bits (log₂). */
  D: number;
  /** ⟨C⟩_* in bits; C(x) = D_KL(x′ ‖ x) with log₂. */
  C: number;
  eta: number;
  ess: number;
  samples: number;
  meanLogW: number;
  meanW: number;
  F: number;
  /** Neutral individual-trait masses P_φ(Z=k/n) = C(n,k)/2^n. */
  phiZ: number[];
  /** Selected individual-trait masses P_ψ(Z=k/n) = E_ψ[X_k]. */
  psiZ: number[];
  meanZPhi: number;
  meanZPsi: number;
  /** D_KL(ψ^Z ‖ φ^Z) in bits. */
  klZ: number;
  /** Estimator actually used: "is" = importance sampling, "ti" = SMC + thermodynamic integration. */
  method: "is" | "ti";
  /** Importance-sampling ESS fraction (ess / samples); flags when IS degrades. */
  essFracIs: number;
  /** Number of SMC tempering steps (0 when IS was used). */
  smcSteps: number;
};

/** Hamming-layer Dirichlet Boltzmann. Exact for W, C, D, F, η when ω=ω(k). */
export function boltzmannMaint(
  n: number,
  vs: number,
  zStar: number,
  Npop: number,
  logAlpha: number,
  seedTag: number,
  traitScale: TraitScale = "mean",
): BoltzResult | null {
  if (n < 1 || n > N_MAX) return null;
  const layers = n + 1;
  const omega = omegaLayers(n, vs, zStar, traitScale);
  const logB = logBinoms(n);
  const samples = n <= 20 ? 4000 : 2500;
  const rng = mulberry32(
    (n * 10007 +
      Math.round(vs * 1e6) +
      Math.round(zStar * 1e4) +
      Npop * 13 +
      Math.round(logAlpha * 1e6) +
      (traitScale === "sqrt" ? 7919 : 0) +
      seedTag * 99991) >>>
      0,
  );
  const logTilt = new Array<number>(samples);
  const meanFit = new Array<number>(samples);
  const C = new Array<number>(samples);
  const layerMass = new Array<number[]>(samples);
  let maxLt = -Infinity;
  for (let s = 0; s < samples; s++) {
    const x = sampleLayerDirichlet(n, logAlpha, logB, rng);
    layerMass[s] = x;
    let W = 0;
    for (let k = 0; k < layers; k++) W += x[k] * omega[k];
    W = Math.max(W, 1e-300);
    meanFit[s] = W;
    const lt = 2 * Npop * Math.log(W); // nats for W^{2N}; KL is reported in bits
    logTilt[s] = lt;
    if (lt > maxLt) maxLt = lt;
    let cost = 0;
    for (let k = 0; k < layers; k++) {
      const r = Math.max(omega[k] / W, 1e-300);
      const xp = x[k] * r;
      cost += klTerm2(xp, Math.max(x[k], 1e-300));
    }
    C[s] = cost;
  }
  let sumExp = 0;
  for (let s = 0; s < samples; s++) {
    sumExp += Math.exp(logTilt[s] - maxLt);
  }
  let essInv = 0;
  let eLogTilt = 0;
  let eC = 0;
  let eW = 0;
  const psiZ = new Array<number>(layers).fill(0);
  const phiZ = new Array<number>(layers);
  const logK = n * Math.LN2;
  for (let k = 0; k < layers; k++) phiZ[k] = Math.exp(logB[k] - logK);
  for (let s = 0; s < samples; s++) {
    const ps = Math.exp(logTilt[s] - maxLt) / sumExp;
    essInv += ps * ps;
    eLogTilt += ps * logTilt[s];
    eC += ps * C[s];
    eW += ps * meanFit[s];
    const x = layerMass[s];
    for (let k = 0; k < layers; k++) psiZ[k] += ps * x[k];
  }
  let meanZPhi = 0;
  let meanZPsi = 0;
  let klZ = 0;
  for (let k = 0; k < layers; k++) {
    const z = layerTrait(k, n, traitScale);
    meanZPhi += phiZ[k] * z;
    meanZPsi += psiZ[k] * z;
    const p = Math.max(psiZ[k], 0);
    const q = Math.max(phiZ[k], 1e-300);
    klZ += klTerm2(p, q);
  }
  const logZ = maxLt + Math.log(sumExp / samples);
  const twoN = 2 * Npop;
  const DbitsIs = (eLogTilt - logZ) / Math.LN2; // D_KL(ψ* ‖ φ*) in bits = nats / ln 2
  const essIs = 1 / essInv;
  const essFracIs = essIs / samples;

  // Escalate to SMC + thermodynamic integration when IS degrades (collapsed
  // ESS), as long as n is small enough to stay interactive. TI returns a
  // nonnegative, far more seed-stable D and log Z in those regimes.
  if (essFracIs < AUTO_ESS_FRAC && n <= SMC_MAX_N && eC >= 0) {
    const P = n <= 8 ? 3000 : n <= 32 ? 2000 : n <= 200 ? 1000 : 750;
    const smc = smcEstimate(n, omega, logB, logAlpha, Npop, P, rng, traitScale);
    let meanZPsiS = 0;
    let klZS = 0;
    for (let k = 0; k < layers; k++) {
      const z = layerTrait(k, n, traitScale);
      meanZPsiS += smc.psiZ[k] * z;
      klZS += klTerm2(Math.max(smc.psiZ[k], 0), Math.max(phiZ[k], 1e-300));
    }
    const etaS = smc.meanC > 1e-18 ? smc.Dbits / (twoN * smc.meanC) : NaN;
    return {
      D: smc.Dbits,
      C: smc.meanC,
      eta: etaS,
      ess: smc.minEssFrac * P,
      samples: P,
      meanLogW: smc.meanLogW,
      meanW: smc.meanW,
      F: smc.logZti / twoN,
      phiZ,
      psiZ: smc.psiZ,
      meanZPhi,
      meanZPsi: meanZPsiS,
      klZ: klZS,
      method: "ti",
      essFracIs,
      smcSteps: smc.steps,
    };
  }

  const meanLogW = eLogTilt / twoN;
  const F = logZ / twoN;
  const eta = eC > 1e-18 ? DbitsIs / (twoN * eC) : NaN;
  return {
    D: DbitsIs,
    C: eC,
    eta,
    ess: essIs,
    samples,
    meanLogW,
    meanW: eW,
    F,
    phiZ,
    psiZ,
    meanZPhi,
    meanZPsi,
    klZ,
    method: "is",
    essFracIs,
    smcSteps: 0,
  };
}

export function fitnessW(z: number, vs: number, zStar: number): number {
  const d = z - zStar;
  return Math.exp(-(d * d) / (2 * vs));
}

export function fitnessFill(w: number): string {
  const t = Math.max(0, Math.min(1, w));
  const r = Math.round(196 * (1 - t) + 42 * t);
  const g = Math.round(48 * (1 - t) + 150 * t);
  const b = Math.round(48 * (1 - t) + 74 * t);
  return `rgb(${r}, ${g}, ${b})`;
}

export function luminance(fill: string): number {
  const m = fill.match(/rgb\((\d+),\s*(\d+),\s*(\d+)\)/);
  if (!m) return 128;
  return 0.299 * Number(m[1]) + 0.587 * Number(m[2]) + 0.114 * Number(m[3]);
}

export function layoutHasse(n: number): HasseLayout {
  const left = 28;
  const right = 28;
  const top = 18;
  const bottom = n <= 12 ? 56 : 40;
  const plotW = SVG_W - left - right;
  const colGap = plotW / n;

  if (n <= FULL_HASSE_N) {
    const layers: number[][] = Array.from({ length: n + 1 }, () => []);
    const nGen = 1 << n;
    for (let g = 0; g < nGen; g++) layers[popcount(g)].push(g);

    const maxLayer = Math.max(...layers.map((L) => L.length));
    const r =
      n <= 2 ? 16 : n <= 3 ? 13 : n <= 4 ? 9 : n <= 5 ? 6.2 : n <= 6 ? 4.6 : 3.5;
    const spacing =
      n <= 2 ? 52 : n <= 3 ? 42 : n <= 4 ? 28 : n <= 5 ? 18 : n <= 6 ? 13 : 10.2;
    const plotH = Math.max(spacing * maxLayer, 96);
    const height = top + plotH + bottom;

    const pos = new Map<number, NodePos>();
    for (let k = 0; k <= n; k++) {
      const L = layers[k];
      const x = left + k * colGap;
      const m = L.length;
      for (let i = 0; i < m; i++) {
        const y = top + plotH / 2 + (i - (m - 1) / 2) * spacing;
        pos.set(L[i], { x, y, k });
      }
    }

    const edges: Edge[] = [];
    for (let g = 0; g < nGen; g++) {
      const a = pos.get(g);
      if (!a) continue;
      for (let b = 0; b < n; b++) {
        if ((g & (1 << b)) === 0) {
          const h = g | (1 << b);
          const c = pos.get(h);
          if (!c) continue;
          edges.push({ x1: a.x, y1: a.y, x2: c.x, y2: c.y });
        }
      }
    }

    return {
      mode: "nodes",
      pos,
      edges,
      r,
      colGap,
      left,
      top,
      plotH,
      height,
      counts: layers.map((L) => L.length),
    };
  }

  const counts = binomialLayerCounts(n);
  const maxC = counts.reduce((m, x) => (Number.isFinite(x) && x > m ? x : m), 1);
  const maxBar = 210;
  const minBar = n >= 80 ? 4 : 12;
  const plotH = maxBar + 20;
  const height = top + plotH + bottom;
  const gapless = n > 40;
  const barW = gapless ? Math.max(colGap, 0.75) : Math.min(24, colGap * 0.7);
  const bars = counts.map((count, k) => {
    const ratio = Number.isFinite(count) ? Math.min(1, count / maxC) : 1;
    const h = minBar + (maxBar - minBar) * Math.sqrt(ratio);
    const x = left + k * colGap;
    const y = top + plotH / 2 - h / 2;
    return { k, x, y, w: barW, h, count };
  });

  return {
    mode: "layers",
    pos: new Map(),
    edges: [],
    r: 0,
    colGap,
    left,
    top,
    plotH,
    height,
    counts,
    bars,
  };
}

// ───── Neutral phenotype-interval Beta marginals under z_n(g)=(|g|-n/2)/√n ─────

const LANCZOS_C = [
  0.99999999999980993,
  676.5203681218851,
  -1259.1392167224028,
  771.32342877765313,
  -176.61502916214059,
  12.507343278686905,
  -0.13857109526572012,
  9.9843695780195716e-6,
  1.5056327351493116e-7,
];

export function lgamma(z: number): number {
  if (z < 0.5) {
    return Math.log(Math.PI / Math.sin(Math.PI * z)) - lgamma(1 - z);
  }
  const zm1 = z - 1;
  let x = LANCZOS_C[0];
  for (let i = 1; i < LANCZOS_C.length; i++) x += LANCZOS_C[i] / (zm1 + i);
  const t = zm1 + 7.5;
  return 0.5 * Math.log(2 * Math.PI) + (zm1 + 0.5) * Math.log(t) - t + Math.log(x);
}

export function digamma(x: number): number {
  let z = x;
  let acc = 0;
  while (z < 8) {
    acc -= 1 / z;
    z += 1;
  }
  const inv = 1 / z;
  const inv2 = inv * inv;
  return (
    acc +
    Math.log(z) -
    0.5 * inv -
    inv2 * (1 / 12 - inv2 * (1 / 120 - inv2 * (1 / 252)))
  );
}

export function normCdf(x: number): number {
  // Abramowitz & Stegun 7.1.26 error-function approximation (~1.5e-7 max error)
  const z = x / Math.SQRT2;
  const sign = z < 0 ? -1 : 1;
  const az = Math.abs(z);
  const t = 1 / (1 + 0.3275911 * az);
  const poly =
    t *
    (0.254829592 +
      t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  const erf = sign * (1 - poly * Math.exp(-az * az));
  return 0.5 * (1 + erf);
}

export function betaPdf(x: number, a: number, b: number): number {
  if (!(x > 0 && x < 1) || !(a > 0 && b > 0)) return 0;
  const logB = lgamma(a) + lgamma(b) - lgamma(a + b);
  const lv = (a - 1) * Math.log(x) + (b - 1) * Math.log(1 - x) - logB;
  return lv < -700 ? 0 : Math.exp(Math.min(700, lv));
}

/** Exact D_KL(Beta(a1, b1) ‖ Beta(a2, b2)) in bits (log₂). */
export function betaKlBits(a1: number, b1: number, a2: number, b2: number): number {
  if (!(a1 > 0 && b1 > 0 && a2 > 0 && b2 > 0)) return NaN;
  const logB1 = lgamma(a1) + lgamma(b1) - lgamma(a1 + b1);
  const logB2 = lgamma(a2) + lgamma(b2) - lgamma(a2 + b2);
  const klNats =
    logB2 -
    logB1 +
    (a1 - a2) * digamma(a1) +
    (b1 - b2) * digamma(b1) -
    (a1 - a2 + b1 - b2) * digamma(a1 + b1);
  return klNats / Math.LN2;
}

export type NeutralBetaRow = {
  n: number | "∞";
  alpha0: number;
  pA: number;
  aBeta: number;
  bBeta: number;
  mean: number;
  sd: number;
  klToInfBits: number;
  layersInA: number;
};

export function neutralBetaMarginalLimit(c: number, aLo: number, bHi: number): NeutralBetaRow {
  const alpha0 = (1 - c) / c;
  const pA = Math.max(1e-12, Math.min(1 - 1e-12, normCdf(2 * bHi) - normCdf(2 * aLo)));
  const aBeta = alpha0 * pA;
  const bBeta = alpha0 * (1 - pA);
  const sd = Math.sqrt((pA * (1 - pA)) / (alpha0 + 1));
  return {
    n: "∞",
    alpha0,
    pA,
    aBeta,
    bBeta,
    mean: pA,
    sd,
    klToInfBits: 0,
    layersInA: Infinity,
  };
}

export function neutralBetaMarginalRow(
  n: number,
  c: number,
  aLo: number,
  bHi: number,
  useCellContinuity: boolean,
): NeutralBetaRow | null {
  const spec = alphaFromSimpson(c, n);
  if (!spec.ok) return null;
  const alpha0 = spec.alpha0;
  const logB = logBinoms(n);
  const logK = n * Math.LN2;
  const dz = 1 / Math.sqrt(n);
  let pA = 0;
  let layersInA = 0;
  for (let k = 0; k <= n; k++) {
    const p0k = Math.exp(logB[k] - logK);
    const zk = (k - 0.5 * n) * dz;
    if (useCellContinuity) {
      const cLo = zk - 0.5 * dz;
      const cHi = zk + 0.5 * dz;
      const ov = Math.max(0, Math.min(cHi, bHi) - Math.max(cLo, aLo)) / dz;
      if (ov > 0) {
        pA += p0k * ov;
        layersInA += 1;
      }
    } else {
      if (zk >= aLo - 1e-12 && zk <= bHi + 1e-12) {
        pA += p0k;
        layersInA += 1;
      }
    }
  }
  pA = Math.max(1e-12, Math.min(1 - 1e-12, pA));
  const aBeta = alpha0 * pA;
  const bBeta = alpha0 * (1 - pA);
  const sd = Math.sqrt((pA * (1 - pA)) / (alpha0 + 1));
  const inf = neutralBetaMarginalLimit(c, aLo, bHi);
  const klToInfBits = betaKlBits(aBeta, bBeta, inf.aBeta, inf.bBeta);
  return {
    n,
    alpha0,
    pA,
    aBeta,
    bBeta,
    mean: pA,
    sd,
    klToInfBits,
    layersInA,
  };
}
