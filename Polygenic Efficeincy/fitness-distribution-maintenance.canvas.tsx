import {
  Button,
  Callout,
  Card,
  CardBody,
  CardHeader,
  CollapsibleSection,
  Divider,
  Grid,
  H1,
  H2,
  H3,
  Pill,
  Row,
  Select,
  Stack,
  Stat,
  Table,
  Text,
  TextArea,
  TextInput,
  Toggle,
  BarChart,
  useCanvasState,
  useEffect,
  useHostTheme,
  useMemo,
  useRef,
  useState,
} from "cursor/canvas";

// ==== SOLVER BEGIN ====
// Exact Dirichlet-moment equilibrium for arbitrary positive fitness and Dirichlet weights.
//   α_j = θ p_j,  φ* = Dir(α),  W = Σ y_j ω_j,  Z = E_φ*[W^{2N}],  ψ* ∝ W^{2N} φ*
//   D* = (2N E_ψ*[log W] − log Z)/log 2,   ⟨C⟩* = E_ψ*[Σ y_j ω_j log ω_j / W − log W]/log 2
//   η = D*/(N ⟨C⟩*)
// Fitness enters as log ω and is shifted so max log ω = 0; D*, ⟨C⟩*, η, E_ψ*[Y] do not change.
// v_i = E_φ*[Ŵ^i] from κ_r = Σ α_j ŵ_j^r and the positive recurrence
//   v_i = Σ_{r≤i} κ_r v_{i−r} c_{i−r}/(i c_i),  c_j = (θ)_j/j!.

type Equilibrium = {
  ok: boolean;
  error: string | null;
  P: number;
  m: number;
  N: number;
  theta: number;
  constant: boolean;
  D: number;
  C: number;
  eta: number | null;
  logZ: number;
  eLogW: number;
  eAoverW: number;
  meanW: number;
  fitTermBits: number;
  rarityBits: number;
  sel: number[];
  selSumErr: number;
  fdOrder: number;
  fdAltOrder: number;
  fdTrunc: number;
  lnWMethod: "difference" | "frullani" | "exact";
  lnWErr: number;
  frullaniNodes: number;
  bracketLo: number;
  bracketHi: number;
  inBracket: boolean;
  cancelD: number;
  cancelC: number;
  dErr: number;
  cErr: number;
  etaErr: number | null;
  warnings: string[];
};

const SOLVER_LN2 = Math.LN2;

function emptyEquilibrium(P: number, m: number, N: number, theta: number, error: string): Equilibrium {
  return {
    ok: false,
    error,
    P,
    m,
    N,
    theta,
    constant: false,
    D: NaN,
    C: NaN,
    eta: null,
    logZ: NaN,
    eLogW: NaN,
    eAoverW: NaN,
    meanW: NaN,
    fitTermBits: NaN,
    rarityBits: NaN,
    sel: [],
    selSumErr: NaN,
    fdOrder: 0,
    fdAltOrder: 0,
    fdTrunc: NaN,
    lnWMethod: "difference",
    lnWErr: NaN,
    frullaniNodes: 0,
    bracketLo: NaN,
    bracketHi: NaN,
    inBracket: false,
    cancelD: NaN,
    cancelC: NaN,
    dErr: NaN,
    cErr: NaN,
    etaErr: null,
    warnings: [],
  };
}

function digamma(x0: number): number {
  let x = x0;
  let r = 0;
  while (x < 14) {
    r -= 1 / x;
    x += 1;
  }
  const f = 1 / (x * x);
  return (
    r +
    Math.log(x) -
    0.5 / x -
    f * (1 / 12 - f * (1 / 120 - f * (1 / 252 - f * (1 / 240 - f * (1 / 132)))))
  );
}

function fdWeights(p: number): number[] {
  const fact = (k: number) => {
    let f = 1;
    for (let i = 2; i <= k; i++) f *= i;
    return f;
  };
  const w: number[] = [];
  for (let j = 1; j <= p; j++) {
    w.push(((j % 2 === 1 ? 1 : -1) * fact(p) ** 2) / (j * fact(p - j) * fact(p + j)));
  }
  return w;
}

function scaledMoments(w: ArrayLike<number>, alpha: ArrayLike<number>, theta: number, top: number): Float64Array {
  const kappa = new Float64Array(top + 1);
  for (let j = 0; j < w.length; j++) {
    const a = alpha[j];
    const wj = w[j];
    if (!(a > 0) || !(wj > 0)) continue;
    let pw = 1;
    for (let r = 1; r <= top; r++) {
      pw *= wj;
      const t = a * pw;
      if (t < 1e-300) break;
      kappa[r] += t;
    }
  }
  const v = new Float64Array(top + 1);
  v[0] = 1;
  for (let i = 1; i <= top; i++) {
    let s = 0;
    let f = 1 / i;
    for (let r = 1; r <= i; r++) {
      f *= (i - r + 1) / (theta + i - r);
      s += kappa[r] * v[i - r] * f;
    }
    v[i] = s;
  }
  return v;
}

function normalizeInputs(
  p: number[],
  logOmega: number[],
  N: number,
  theta: number,
): { error: string } | { m: number; alpha: number[]; pn: number[]; lw: number[]; w: number[]; lmax: number } {
  const P = p.length;
  if (P < 1) return { error: "need at least one phenotype" };
  if (logOmega.length !== P) return { error: `p has ${P} entries and log ω has ${logOmega.length}` };
  if (!(theta > 0) || !Number.isFinite(theta)) return { error: "θ must be a positive finite number" };
  const m = Math.round(2 * N);
  if (Math.abs(2 * N - m) > 1e-9 || m < 1) return { error: "2N must be a positive integer" };
  let s = 0;
  for (let j = 0; j < P; j++) {
    if (!(p[j] > 0) || !Number.isFinite(p[j])) return { error: `p_${j + 1} = ${p[j]} is not strictly positive` };
    if (!Number.isFinite(logOmega[j])) return { error: `ω_${j + 1} is not strictly positive and finite` };
    s += p[j];
  }
  const pn = p.map((x) => x / s);
  let lmax = -Infinity;
  for (const l of logOmega) lmax = Math.max(lmax, l);
  const lw = logOmega.map((l) => l - lmax);
  return { m, alpha: pn.map((x) => theta * x), pn, lw, w: lw.map((l) => Math.exp(l)), lmax };
}

function solveEquilibrium(p: number[], logOmega: number[], N: number, theta: number): Equilibrium {
  const P = p.length;
  const prep = normalizeInputs(p, logOmega, N, theta);
  if ("error" in prep) return emptyEquilibrium(P, Math.round(2 * N), N, theta, prep.error);
  const { m, alpha, pn, lw, w, lmax } = prep;

  const res = emptyEquilibrium(P, m, N, theta, "");
  res.ok = true;
  res.error = null;

  let lmin = Infinity;
  for (const l of lw) lmin = Math.min(lmin, l);
  if (lmin === 0) {
    res.constant = true;
    res.D = 0;
    res.C = 0;
    res.eta = null;
    res.logZ = m * lmax;
    res.eLogW = lmax;
    res.eAoverW = lmax;
    res.meanW = Math.exp(lmax);
    res.fitTermBits = (m * lmax) / SOLVER_LN2;
    res.rarityBits = (-m * lmax) / SOLVER_LN2;
    res.sel = pn.slice();
    res.selSumErr = Math.abs(pn.reduce((a, b) => a + b, 0) - 1);
    res.fdTrunc = 0;
    res.lnWMethod = "exact";
    res.lnWErr = 0;
    res.inBracket = true;
    res.dErr = 0;
    res.cErr = 0;
    res.warnings.push("all fitness values are identical: D* = ⟨C⟩* = 0 and η is undefined");
    return res;
  }

  const pHi = Math.min(8, m);
  const pAlt = m >= 12 ? 12 : Math.max(pHi - 2, 0);
  const top = m + Math.max(pHi, pAlt, 1);
  const v = scaledMoments(w, alpha, theta, top);
  for (let i = 0; i <= top; i++) {
    if (!(v[i] > 0) || !Number.isFinite(v[i])) {
      return emptyEquilibrium(
        P,
        m,
        N,
        theta,
        `E[W^${i}] underflowed (below 1e-308). D* would exceed about ${Math.round(708 / SOLVER_LN2)} bits; float64 cannot represent this equilibrium.`,
      );
    }
  }
  const lv = (s: number) => Math.log(v[s]);
  const fd = (order: number) => {
    const wts = fdWeights(order);
    let e = 0;
    for (let j = 1; j <= order; j++) e += wts[j - 1] * (lv(m + j) - lv(m - j));
    return e;
  };
  const eFd = fd(pHi);
  const eAlt = pAlt > 0 ? fd(pAlt) : NaN;
  const bracketLo = lv(m) - lv(m - 1);
  const bracketHi = lv(m + 1) - lv(m);
  const fdTrunc = pAlt > 0 ? Math.abs(eFd - eAlt) : bracketHi - bracketLo;
  const brTol = 1e-12 * (1 + Math.abs(lv(m)));
  const fdCertified =
    m >= 12 && fdTrunc <= 1e-11 * (1 + Math.abs(eFd)) && eFd >= bracketLo - brTol && eFd <= bracketHi + brTol;
  let eHat = eFd;
  let eHatErr = fdTrunc + 1e-14 * (1 + Math.abs(lv(m)));
  if (!fdCertified) {
    const ey = ((theta + m) * v[m + 1]) / v[m];
    const coarse = frullaniCore(w, alpha, theta, m, lv(m), ey, 0.2);
    const fine = frullaniCore(w, alpha, theta, m, lv(m), ey, 0.1);
    eHat = fine.value;
    eHatErr = Math.abs(fine.value - coarse.value) + 1e-13 * (1 + Math.abs(lv(m)));
    res.lnWMethod = "frullani";
    res.frullaniNodes = fine.nodes;
  }

  const sel: number[] = new Array(P);
  let eA = 0;
  let selSum = 0;
  for (let j = 0; j < P; j++) {
    let acc = v[0];
    let prev = v[0];
    for (let i = 1; i <= m; i++) {
      if (i === m) prev = acc;
      acc = acc * w[j] * (i / (theta + i - 1)) + v[i];
    }
    sel[j] = (alpha[j] * acc) / ((theta + m) * v[m]);
    selSum += sel[j];
    if (w[j] > 0) eA += alpha[j] * w[j] * lw[j] * prev;
  }
  eA /= (theta + m - 1) * v[m];

  const Dn = m * eHat - lv(m);
  const Cn = eA - eHat;
  const D = Dn / SOLVER_LN2;
  const C = Cn / SOLVER_LN2;
  const inBracket = eHat >= bracketLo - brTol - eHatErr && eHat <= bracketHi + brTol + eHatErr;
  const dE = eHatErr;
  const dErr = (m * dE + 1e-15 * Math.abs(lv(m))) / SOLVER_LN2;
  const cErr = (dE + 1e-14 * (Math.abs(eA) + Math.abs(eHat))) / SOLVER_LN2;
  const eta = C > 0 ? D / (N * C) : null;
  const etaErr = eta !== null && D !== 0 ? Math.abs(eta) * (dErr / Math.abs(D) + cErr / C) : null;

  res.D = D;
  res.C = C;
  res.eta = eta;
  res.etaErr = etaErr;
  res.logZ = lv(m) + m * lmax;
  res.eLogW = eHat + lmax;
  res.eAoverW = eA + lmax;
  res.meanW = Math.exp(lmax) * (v[m + 1] / v[m]);
  res.fitTermBits = (m * (eHat + lmax)) / SOLVER_LN2;
  res.rarityBits = -(lv(m) + m * lmax) / SOLVER_LN2;
  res.sel = sel;
  res.selSumErr = Math.abs(selSum - 1);
  res.fdOrder = pHi;
  res.fdAltOrder = pAlt;
  res.fdTrunc = fdTrunc;
  res.lnWErr = eHatErr;
  res.bracketLo = bracketLo + lmax;
  res.bracketHi = bracketHi + lmax;
  res.inBracket = inBracket;
  res.cancelD = Math.abs(Dn) / Math.max(Math.abs(m * eHat), Math.abs(lv(m)), 1e-300);
  res.cancelC = Math.abs(Cn) / Math.max(Math.abs(eA), Math.abs(eHat), 1e-300);
  res.dErr = dErr;
  res.cErr = cErr;
  if (!inBracket) res.warnings.push("E_ψ*[log W] lies outside the exact convexity bracket");
  if (D < -dErr) res.warnings.push(`D* = ${D.toExponential(3)} is negative beyond its error estimate`);
  if (C <= 0) res.warnings.push(`⟨C⟩* = ${C.toExponential(3)} is not positive; η is not reported`);
  else if (C < 10 * cErr) res.warnings.push("⟨C⟩* is within 10× its numerical error; η is not resolved");
  if (res.cancelC < 1e-8) res.warnings.push("severe cancellation in ⟨C⟩* (relative size below 1e-8)");
  if (res.selSumErr > 1e-10) res.warnings.push(`Σ E_ψ*[Y_j] − 1 = ${res.selSumErr.toExponential(2)}`);
  return res;
}

// Independent check: W = Y/G with G ~ Gamma(θ) independent of the Dirichlet vector, so
//   E_ψ*[log W] = ∫_0^∞ (e^{−t} − R(t))/t dt − ψ(θ+m),
//   R(t) = Π_j (1+ŵ_j t)^{−α_j} · E_φ[W_t^m]/E_φ[Ŵ^m],  W_t uses ŵ_j/(1+ŵ_j t).
// Trapezoid rule in x = log t; returns E_ψ*[log W] in the original fitness units.
function frullaniELogW(
  p: number[],
  logOmega: number[],
  N: number,
  theta: number,
  step: number,
): { ok: boolean; value: number; nodes: number; error: string | null } {
  const prep = normalizeInputs(p, logOmega, N, theta);
  if ("error" in prep) return { ok: false, value: NaN, nodes: 0, error: prep.error };
  const { m, alpha, w, lmax } = prep;
  const v0 = scaledMoments(w, alpha, theta, m + 1);
  if (!(v0[m] > 0)) return { ok: false, value: NaN, nodes: 0, error: "E[W^m] underflowed" };
  const ey = ((theta + m) * v0[m + 1]) / v0[m];
  const r = frullaniCore(w, alpha, theta, m, Math.log(v0[m]), ey, step);
  return { ok: true, value: r.value + lmax, nodes: r.nodes, error: null };
}

// Fitness scaled to max 1; lvm = log E_φ[Ŵ^m], ey = (θ+m)·E_φ[Ŵ^{m+1}]/E_φ[Ŵ^m].
function frullaniCore(
  w: ArrayLike<number>,
  alpha: ArrayLike<number>,
  theta: number,
  m: number,
  lvm: number,
  ey: number,
  step: number,
): { value: number; nodes: number } {
  const lo = -32;
  let sum = 0;
  let nodes = 0;
  const wt = new Float64Array(w.length);
  let lastR = 0;
  for (let x = lo; x <= 80; x += step) {
    const t = Math.exp(x);
    let logPref = 0;
    let mt = 0;
    for (let j = 0; j < w.length; j++) {
      logPref -= alpha[j] * Math.log1p(w[j] * t);
      wt[j] = w[j] / (1 + w[j] * t);
      if (wt[j] > mt) mt = wt[j];
    }
    for (let j = 0; j < w.length; j++) wt[j] /= mt;
    const vt = scaledMoments(wt, alpha, theta, m)[m];
    const R = vt > 0 ? Math.exp(logPref + m * Math.log(mt) + Math.log(vt) - lvm) : 0;
    const g = Math.exp(-t) - R;
    sum += (x === lo ? 0.5 : 1) * g * step;
    nodes++;
    lastR = R;
    if (x > 0 && Math.exp(-t) < 1e-20 && R < 1e-20) break;
  }
  sum -= lastR / (theta + m);
  sum += (ey - 1) * Math.exp(lo);
  return { value: sum - digamma(theta + m), nodes };
}
// ==== SOLVER END ====

// ==== BUILDERS BEGIN ====
type Built = { ok: true; values: number[]; note: string | null } | { ok: false; error: string };

function lgammaFn(x: number): number {
  if (x < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * x))) - lgammaFn(1 - x);
  const c = [
    0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059,
    12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
  ];
  const y = x - 1;
  let a = c[0];
  const t = y + 7.5;
  for (let i = 1; i < 9; i++) a += c[i] / (y + i);
  return 0.5 * Math.log(2 * Math.PI) + (y + 0.5) * Math.log(t) - t + Math.log(a);
}

function hammingZ(P: number): number[] {
  if (P === 1) return [0];
  const n = P - 1;
  return Array.from({ length: P }, (_, j) => (j - n / 2) / Math.sqrt(n));
}

function fromLogWeights(lw: number[]): number[] {
  let mx = -Infinity;
  for (const l of lw) mx = Math.max(mx, l);
  const w = lw.map((l) => Math.exp(l - mx));
  const s = w.reduce((a, b) => a + b, 0);
  return w.map((x) => x / s);
}

type PParams = { center: number; width: number; sep: number; skew: number };

function buildP(kind: string, P: number, prm: PParams, custom: number[]): Built {
  const x = Array.from({ length: P }, (_, j) => (P === 1 ? 0.5 : j / (P - 1)));
  const n = P - 1;
  const gauss = (c: number, s: number) => x.map((xi) => -((xi - c) ** 2) / (2 * s * s));
  switch (kind) {
    case "uniform":
      return { ok: true, values: Array(P).fill(1 / P), note: null };
    case "binomial": {
      const lb = Array.from(
        { length: P },
        (_, j) => lgammaFn(n + 1) - lgammaFn(j + 1) - lgammaFn(n - j + 1) - n * Math.LN2,
      );
      return { ok: true, values: fromLogWeights(lb), note: "p_j = C(P−1, j)/2^(P−1)" };
    }
    case "gaussian":
      return { ok: true, values: fromLogWeights(gauss(prm.center, prm.width)), note: null };
    case "bimodal": {
      const a = gauss(prm.center - prm.sep / 2, prm.width);
      const b = gauss(prm.center + prm.sep / 2, prm.width);
      const l = a.map((ai, j) => Math.max(ai, b[j]) + Math.log1p(Math.exp(-Math.abs(ai - b[j]))));
      return { ok: true, values: fromLogWeights(l), note: null };
    }
    case "skewpos":
    case "skewneg": {
      const aa = 2;
      const bb = 2 + prm.skew;
      const [A, B] = kind === "skewpos" ? [aa, bb] : [bb, aa];
      const l = Array.from(
        { length: P },
        (_, j) =>
          lgammaFn(n + 1) -
          lgammaFn(j + 1) -
          lgammaFn(n - j + 1) +
          lgammaFn(j + A) +
          lgammaFn(n - j + B) -
          lgammaFn(n + A + B),
      );
      return { ok: true, values: fromLogWeights(l), note: `beta-binomial(P−1, ${A}, ${B})` };
    }
    case "custom": {
      if (custom.length !== P) return { ok: false, error: `custom p has ${custom.length} entries, P = ${P}` };
      for (let j = 0; j < P; j++) {
        if (!Number.isFinite(custom[j]) || custom[j] < 0)
          return { ok: false, error: `custom weight ${j + 1} = ${custom[j]} is negative or not a number` };
      }
      const s = custom.reduce((a, b) => a + b, 0);
      if (!(s > 0)) return { ok: false, error: "custom weights sum to zero" };
      return { ok: true, values: custom.map((c) => c / s), note: null };
    }
    default:
      return { ok: false, error: `unknown preset ${kind}` };
  }
}

// --- standard normal ---
function normCdf(x: number): number {
  if (x < -8) return 0;
  if (x > 8) return 1;
  let s = x;
  let t = x;
  const x2 = x * x;
  for (let k = 1; k < 400; k++) {
    t *= x2 / (2 * k + 1);
    s += t;
    if (Math.abs(t) < 1e-17 * Math.abs(s)) break;
  }
  return 0.5 + s * Math.exp(-0.5 * x2 - 0.9189385332046727);
}

function normQuantile(q: number): number {
  const a = [-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.357751867269, -30.66479806614716, 2.506628277459239];
  const b = [-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572];
  const c = [-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
  const d = [0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416];
  let x: number;
  if (q < 0.02425) {
    const r = Math.sqrt(-2 * Math.log(q));
    x = (((((c[0] * r + c[1]) * r + c[2]) * r + c[3]) * r + c[4]) * r + c[5]) / ((((d[0] * r + d[1]) * r + d[2]) * r + d[3]) * r + 1);
  } else if (q > 1 - 0.02425) {
    const r = Math.sqrt(-2 * Math.log(1 - q));
    x = -(((((c[0] * r + c[1]) * r + c[2]) * r + c[3]) * r + c[4]) * r + c[5]) / ((((d[0] * r + d[1]) * r + d[2]) * r + d[3]) * r + 1);
  } else {
    const r = q - 0.5;
    const r2 = r * r;
    x = ((((((a[0] * r2 + a[1]) * r2 + a[2]) * r2 + a[3]) * r2 + a[4]) * r2 + a[5]) * r) / (((((b[0] * r2 + b[1]) * r2 + b[2]) * r2 + b[3]) * r2 + b[4]) * r2 + 1);
  }
  for (let it = 0; it < 2; it++) {
    const e = normCdf(x) - q;
    const u = e * Math.sqrt(2 * Math.PI) * Math.exp(0.5 * x * x);
    x = x - u / (1 + 0.5 * x * u);
  }
  return x;
}

function bisect(cdf: (x: number) => number, q: number, lo: number, hi: number): number {
  let a = lo;
  let b = hi;
  for (let i = 0; i < 200; i++) {
    const mid = 0.5 * (a + b);
    if (cdf(mid) < q) a = mid;
    else b = mid;
    if (b - a < 1e-14 * (1 + Math.abs(mid))) break;
  }
  return 0.5 * (a + b);
}

// Standardized families: mean 0, variance 1.
function standardQuantile(family: string, q: number, prm: { d: number; f: number }): number {
  switch (family) {
    case "uniform":
      return Math.sqrt(3) * (2 * q - 1);
    case "gaussian":
      return normQuantile(q);
    case "skewpos": {
      const g = bisect((x) => 1 - Math.exp(-x) * (1 + x), q, 0, 80);
      return (g - 2) / Math.SQRT2;
    }
    case "skewneg": {
      const g = bisect((x) => 1 - Math.exp(-x) * (1 + x), 1 - q, 0, 80);
      return -(g - 2) / Math.SQRT2;
    }
    case "bimodal": {
      const d = prm.d;
      const s = Math.sqrt(1 - d * d);
      return bisect((x) => 0.5 * normCdf((x + d) / s) + 0.5 * normCdf((x - d) / s), q, -12, 12);
    }
    case "heavy": {
      const cdf = (t: number) => 0.5 + (1 / Math.PI) * ((t / Math.sqrt(3)) / (1 + (t * t) / 3) + Math.atan(t / Math.sqrt(3)));
      const t = bisect(cdf, q, -1e6, 1e6);
      return t / Math.sqrt(3);
    }
    case "twopoint": {
      const f = prm.f;
      return q > 1 - f ? Math.sqrt((1 - f) / f) : -Math.sqrt(f / (1 - f));
    }
    default:
      return NaN;
  }
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

type DistParams = {
  family: string;
  scale: "log" | "fitness";
  mu: number;
  sigma: number;
  d: number;
  f: number;
  sampling: "quantiles" | "random";
  seed: number;
};

// Returns log ω.
function buildFitnessFromDistribution(P: number, prm: DistParams): Built {
  if (!(prm.sigma >= 0)) return { ok: false, error: "the spread σ must be non-negative" };
  if (prm.family === "bimodal" && !(prm.d > 0 && prm.d < 1)) return { ok: false, error: "bimodal separation d must lie in (0, 1)" };
  if (prm.family === "twopoint" && !(prm.f > 0 && prm.f < 1)) return { ok: false, error: "two-point fraction must lie in (0, 1)" };
  const rng = mulberry32(prm.seed);
  const qs =
    prm.sampling === "quantiles"
      ? Array.from({ length: P }, (_, j) => (j + 0.5) / P)
      : Array.from({ length: P }, () => Math.min(Math.max(rng(), 1e-15), 1 - 1e-15));
  const x = qs.map((q) => prm.mu + prm.sigma * standardQuantile(prm.family, q, { d: prm.d, f: prm.f }));
  if (prm.scale === "log") return { ok: true, values: x, note: null };
  const bad = x.map((v, j) => (v > 0 ? -1 : j)).filter((j) => j >= 0);
  if (bad.length)
    return {
      ok: false,
      error: `${bad.length} of ${P} fitness values are ≤ 0 on the fitness scale (smallest ${Math.min(...x).toPrecision(4)}). Raise μ or lower σ; values are never clipped.`,
    };
  return { ok: true, values: x.map((v) => Math.log(v)), note: null };
}

type MapParams = {
  zStar: number;
  vs: number;
  slope: number;
  z1: number;
  z2: number;
  h2: number;
  valleyZ0: number;
  valleyW: number;
  valleyDepth: number;
  needleIdx: number;
  needleBg: number;
  formula: string;
  formulaScale: "fitness" | "log";
};

// --- safe formula parser (no eval) ---
type Expr = (env: { z: number; j: number; P: number }) => number;

function parseFormula(src: string): { ok: true; f: Expr } | { ok: false; error: string } {
  const toks: string[] = [];
  const re = /\s*([0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?|[A-Za-z_][A-Za-z_0-9]*|\*\*|[-+*/^(),])/y;
  let pos = 0;
  while (pos < src.length) {
    if (/^\s*$/.test(src.slice(pos))) break;
    re.lastIndex = pos;
    const m = re.exec(src);
    if (!m) return { ok: false, error: `cannot read "${src.slice(pos, pos + 8)}"` };
    toks.push(m[1] === "**" ? "^" : m[1]);
    pos = re.lastIndex;
  }
  let i = 0;
  const fns: Record<string, (...a: number[]) => number> = {
    exp: Math.exp,
    log: Math.log,
    sqrt: Math.sqrt,
    abs: Math.abs,
    sin: Math.sin,
    cos: Math.cos,
    tanh: Math.tanh,
    min: Math.min,
    max: Math.max,
    pow: Math.pow,
  };
  const consts: Record<string, number> = { pi: Math.PI, e: Math.E };
  const fail = (msg: string): never => {
    throw new Error(msg);
  };
  const expr = (): Expr => {
    let left = term();
    while (toks[i] === "+" || toks[i] === "-") {
      const op = toks[i++];
      const right = term();
      const l = left;
      left = op === "+" ? (e) => l(e) + right(e) : (e) => l(e) - right(e);
    }
    return left;
  };
  const term = (): Expr => {
    let left = unary();
    while (toks[i] === "*" || toks[i] === "/") {
      const op = toks[i++];
      const right = unary();
      const l = left;
      left = op === "*" ? (e) => l(e) * right(e) : (e) => l(e) / right(e);
    }
    return left;
  };
  const unary = (): Expr => {
    if (toks[i] === "-") {
      i++;
      const u = unary();
      return (e) => -u(e);
    }
    if (toks[i] === "+") {
      i++;
      return unary();
    }
    return power();
  };
  const power = (): Expr => {
    const base = primary();
    if (toks[i] === "^") {
      i++;
      const ex = unary();
      return (e) => Math.pow(base(e), ex(e));
    }
    return base;
  };
  const primary = (): Expr => {
    const t = toks[i];
    if (t === undefined) return fail("unexpected end of formula");
    if (t === "(") {
      i++;
      const inner = expr();
      if (toks[i] !== ")") fail("missing )");
      i++;
      return inner;
    }
    if (/^[0-9.]/.test(t)) {
      i++;
      const v = Number(t);
      return () => v;
    }
    if (/^[A-Za-z_]/.test(t)) {
      i++;
      if (toks[i] === "(") {
        const fn = fns[t];
        if (!fn) fail(`unknown function ${t}`);
        i++;
        const args: Expr[] = [];
        if (toks[i] !== ")") {
          args.push(expr());
          while (toks[i] === ",") {
            i++;
            args.push(expr());
          }
        }
        if (toks[i] !== ")") fail(`missing ) after ${t}(`);
        i++;
        return (e) => fn(...args.map((a) => a(e)));
      }
      if (t === "z") return (e) => e.z;
      if (t === "j") return (e) => e.j;
      if (t === "P") return (e) => e.P;
      if (t in consts) {
        const v = consts[t];
        return () => v;
      }
      return fail(`unknown name ${t} (use z, j, P, pi, e)`);
    }
    return fail(`unexpected ${t}`);
  };
  try {
    const f = expr();
    if (i < toks.length) return { ok: false, error: `unexpected ${toks[i]}` };
    return { ok: true, f };
  } catch (err) {
    return { ok: false, error: (err as Error).message };
  }
}

function logSumExp2(a: number, b: number): number {
  const mx = Math.max(a, b);
  return mx + Math.log1p(Math.exp(-Math.abs(a - b)));
}

// Returns log ω.
function buildFitnessFromMap(kind: string, z: number[], prm: MapParams): Built {
  const P = z.length;
  switch (kind) {
    case "gaussian":
      if (!(prm.vs > 0)) return { ok: false, error: "V_s must be positive" };
      return { ok: true, values: z.map((zz) => -((zz - prm.zStar) ** 2) / (2 * prm.vs)), note: null };
    case "directional":
      return { ok: true, values: z.map((zz) => prm.slope * zz), note: null };
    case "bimodal": {
      if (!(prm.vs > 0) || !(prm.h2 > 0)) return { ok: false, error: "V_s and the second peak height must be positive" };
      return {
        ok: true,
        values: z.map((zz) =>
          logSumExp2(-((zz - prm.z1) ** 2) / (2 * prm.vs), Math.log(prm.h2) - ((zz - prm.z2) ** 2) / (2 * prm.vs)),
        ),
        note: "ω = e^{−(z−z₁)²/2V_s} + h₂ e^{−(z−z₂)²/2V_s}",
      };
    }
    case "valley":
      if (!(prm.valleyW > 0)) return { ok: false, error: "valley width must be positive" };
      return {
        ok: true,
        values: z.map((zz) => -prm.valleyDepth * Math.exp(-((zz - prm.valleyZ0) ** 2) / (2 * prm.valleyW ** 2))),
        note: "log ω = −h e^{−(z−z₀)²/2w²}",
      };
    case "needle": {
      if (!(prm.needleBg > 0)) return { ok: false, error: "background fitness must be positive" };
      const k = Math.min(Math.max(Math.round(prm.needleIdx), 0), P - 1);
      return { ok: true, values: z.map((_, j) => (j === k ? 0 : Math.log(prm.needleBg))), note: `needle at class ${k + 1}` };
    }
    case "formula": {
      const parsed = parseFormula(prm.formula);
      if (!parsed.ok) return { ok: false, error: `formula: ${parsed.error}` };
      const vals = z.map((zz, j) => parsed.f({ z: zz, j, P }));
      if (prm.formulaScale === "log") {
        const bad = vals.findIndex((v) => !Number.isFinite(v));
        if (bad >= 0) return { ok: false, error: `log ω is not finite at class ${bad + 1}` };
        return { ok: true, values: vals, note: null };
      }
      const bad = vals.findIndex((v) => !(v > 0) || !Number.isFinite(v));
      if (bad >= 0) return { ok: false, error: `ω = ${vals[bad]} at class ${bad + 1}; fitness must be strictly positive` };
      return { ok: true, values: vals.map((v) => Math.log(v)), note: null };
    }
    default:
      return { ok: false, error: `unknown map ${kind}` };
  }
}

function arrange(lw: number[], mode: string, seed: number): number[] {
  const P = lw.length;
  switch (mode) {
    case "reverse":
      return lw.slice().reverse();
    case "sortAsc":
      return lw.slice().sort((a, b) => a - b);
    case "sortDesc":
      return lw.slice().sort((a, b) => b - a);
    case "peakCentre":
    case "valleyCentre": {
      const sorted = lw.slice().sort((a, b) => (mode === "peakCentre" ? b - a : a - b));
      const c = (P - 1) / 2;
      const order = Array.from({ length: P }, (_, j) => j).sort((a, b) => Math.abs(a - c) - Math.abs(b - c) || a - b);
      const out = new Array(P);
      order.forEach((pos, k) => (out[pos] = sorted[k]));
      return out;
    }
    case "random": {
      const rng = mulberry32(seed);
      const out = lw.slice();
      for (let i = P - 1; i > 0; i--) {
        const k = Math.floor(rng() * (i + 1));
        [out[i], out[k]] = [out[k], out[i]];
      }
      return out;
    }
    default:
      return lw.slice();
  }
}

type Moments = { mean: number; variance: number; skewness: number; exKurtosis: number };

function weightedMoments(x: number[], wts: number[] | null): Moments {
  const n = x.length;
  const w = wts ?? Array(n).fill(1 / n);
  const sw = w.reduce((a, b) => a + b, 0);
  let mean = 0;
  for (let i = 0; i < n; i++) mean += (w[i] / sw) * x[i];
  let m2 = 0;
  let m3 = 0;
  let m4 = 0;
  for (let i = 0; i < n; i++) {
    const d = x[i] - mean;
    const wi = w[i] / sw;
    m2 += wi * d * d;
    m3 += wi * d * d * d;
    m4 += wi * d * d * d * d;
  }
  return {
    mean,
    variance: m2,
    skewness: m2 > 0 ? m3 / m2 ** 1.5 : NaN,
    exKurtosis: m2 > 0 ? m4 / (m2 * m2) - 3 : NaN,
  };
}

function normalizeLogFitness(
  lw: number[],
  p: number[] | null,
  opts: { logVarOn: boolean; logVarTarget: number; logVarWeighted: boolean; beta: number; maxNorm: boolean },
): Built {
  let out = lw.slice();
  if (opts.logVarOn) {
    if (!(opts.logVarTarget >= 0)) return { ok: false, error: "target log-fitness variance must be non-negative" };
    const mom = weightedMoments(out, opts.logVarWeighted ? p : null);
    if (!(mom.variance > 0)) return { ok: false, error: "log-fitness is constant, so its variance cannot be rescaled" };
    const k = Math.sqrt(opts.logVarTarget / mom.variance);
    out = out.map((l) => mom.mean + (l - mom.mean) * k);
  }
  out = out.map((l) => opts.beta * l);
  if (opts.maxNorm) {
    const mx = Math.max(...out);
    out = out.map((l) => l - mx);
  }
  if (out.some((l) => !Number.isFinite(l))) return { ok: false, error: "a log-fitness value is not finite" };
  return { ok: true, values: out, note: null };
}

// --- regularized lower incomplete gamma P(a, x) and its inverse ---
function gammaP(a: number, x: number): number {
  if (x <= 0) return 0;
  const lgam = lgammaFn(a);
  if (x < a + 1) {
    let ap = a;
    let del = 1 / a;
    let sum = del;
    for (let n = 0; n < 400; n++) {
      ap += 1;
      del *= x / ap;
      sum += del;
      if (Math.abs(del) < Math.abs(sum) * 1e-16) break;
    }
    return sum * Math.exp(-x + a * Math.log(x) - lgam);
  }
  const tiny = 1e-300;
  let b = x + 1 - a;
  let c = 1 / tiny;
  let d = 1 / b;
  let h = d;
  for (let i = 1; i < 400; i++) {
    const an = -i * (i - a);
    b += 2;
    d = an * d + b;
    if (Math.abs(d) < tiny) d = tiny;
    c = b + an / c;
    if (Math.abs(c) < tiny) c = tiny;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < 1e-16) break;
  }
  const q = Math.exp(-x + a * Math.log(x) - lgam) * h;
  return 1 - q;
}

function gammaQuantile(a: number, q: number): number {
  if (q <= 0) return 0;
  if (q >= 1) return Infinity;
  let hi = a + 10 * Math.sqrt(a) + 10;
  while (gammaP(a, hi) < q && hi < 1e8) hi *= 2;
  return bisect((x) => gammaP(a, x), q, 0, hi);
}

// --- Owen's T (Simpson) and skew-normal ---
function owenT(h: number, a: number): number {
  if (a === 0) return 0;
  const sa = a < 0 ? -1 : 1;
  const A = Math.abs(a);
  const n = 256;
  const dx = A / n;
  const f = (x: number) => Math.exp(-0.5 * h * h * (1 + x * x)) / (1 + x * x);
  let s = f(0) + f(A);
  for (let i = 1; i < n; i++) s += (i % 2 ? 4 : 2) * f(i * dx);
  return (sa * ((dx / 3) * s)) / (2 * Math.PI);
}

function snCdf(x: number, alpha: number): number {
  return normCdf(x) - 2 * owenT(x, alpha);
}

function snPdf(x: number, alpha: number): number {
  return 2 * Math.exp(-0.5 * x * x - 0.9189385332046727) * normCdf(alpha * x);
}

function snQuantile(q: number, alpha: number): number {
  if (q <= 0) return -Infinity;
  if (q >= 1) return Infinity;
  let x = normQuantile(q);
  let lo = -40;
  let hi = 40;
  for (let it = 0; it < 100; it++) {
    const f = snCdf(x, alpha) - q;
    if (f > 0) hi = x;
    else lo = x;
    const d = snPdf(x, alpha);
    let xn = d > 1e-300 ? x - f / d : 0.5 * (lo + hi);
    if (!(xn > lo && xn < hi)) xn = 0.5 * (lo + hi);
    if (Math.abs(xn - x) < 1e-13 * (1 + Math.abs(xn))) {
      x = xn;
      break;
    }
    x = xn;
  }
  return x;
}

const SN_MAXSKEW = 0.5 * (4 - Math.PI) * Math.pow(Math.sqrt(2 / Math.PI), 3) / Math.pow(1 - 2 / Math.PI, 1.5);

function snAlphaFromSkew(g1: number): number {
  let s = Math.abs(g1);
  const cap = SN_MAXSKEW * 0.999;
  if (s > cap) s = cap;
  if (s < 1e-12) return 0;
  const k = (2 * s) / (4 - Math.PI);
  const r = Math.pow(k, 2 / 3);
  const u2 = r / (1 + r);
  const b = Math.sqrt(2 / Math.PI);
  let delta = Math.sqrt(u2) / b;
  if (delta > 0.999999) delta = 0.999999;
  const alpha = delta / Math.sqrt(1 - delta * delta);
  return g1 < 0 ? -alpha : alpha;
}

// Standardized continuously-skewed families (mean 0, variance 1), signed target skewness g1.
function standardSkewQuantile(family: string, q: number, g1: number): number {
  if (Math.abs(g1) < 1e-9) return normQuantile(q);
  if (family === "gamma") {
    const a = 4 / (g1 * g1);
    if (g1 > 0) return (gammaQuantile(a, q) - a) / Math.sqrt(a);
    return -((gammaQuantile(a, 1 - q) - a) / Math.sqrt(a));
  }
  if (family === "skewnormal") {
    const alpha = snAlphaFromSkew(g1);
    const delta = alpha / Math.sqrt(1 + alpha * alpha);
    const b = Math.sqrt(2 / Math.PI);
    const mu = b * delta;
    const sd = Math.sqrt(1 - b * b * delta * delta);
    return (snQuantile(q, alpha) - mu) / sd;
  }
  return NaN;
}

// Largest reachable target skewness for a family (symmetric range ±value).
function skewFamilyRange(family: string): number {
  if (family === "skewnormal") return 0.95;
  return 2;
}

// Build P log-fitness values with target skewness, then center and rescale so that the
// realized (weighted or unweighted) mean is exactly 0 and the realized variance is exactly sigmaS^2.
function buildSkewLogFitness(
  P: number,
  family: string,
  g1: number,
  sigmaS: number,
  weights: number[] | null,
  weighted: boolean,
): Built {
  if (!(sigmaS >= 0)) return { ok: false, error: "the log-fitness standard deviation must be non-negative" };
  const raw = Array.from({ length: P }, (_, j) => standardSkewQuantile(family, (j + 0.5) / P, g1));
  if (raw.some((v) => !Number.isFinite(v))) return { ok: false, error: "a quantile is not finite for this skewness" };
  const w = weighted && weights ? weights : null;
  const mom = weightedMoments(raw, w);
  if (!(mom.variance > 0)) return { ok: false, error: "the discretized values have zero variance" };
  const k = sigmaS / Math.sqrt(mom.variance);
  const s = raw.map((v) => (v - mom.mean) * k);
  return { ok: true, values: s, note: null };
}
// ==== BUILDERS END ====

function onesFromZ(zv: number, P: number): number {
  const n = Math.max(P - 1, 1);
  return zv * Math.sqrt(n) + n / 2;
}
function zFromOnes(k: number, P: number): number {
  const n = Math.max(P - 1, 1);
  return (k - n / 2) / Math.sqrt(n);
}

// ---------------------------------------------------------------------------------------------
// UI
// ---------------------------------------------------------------------------------------------

function fmt(x: number | null | undefined, d = 4): string {
  if (x === null || x === undefined || !Number.isFinite(x)) return "—";
  if (x === 0) return "0";
  if (Math.abs(x) < 1e-3 || Math.abs(x) >= 1e5) return x.toExponential(Math.max(d - 1, 1));
  return x.toFixed(d);
}

function parseArray(s: string): number[] | null {
  const parts = s
    .replace(/[\[\]]/g, " ")
    .split(/[\s,;]+/)
    .filter((t) => t.length > 0);
  if (!parts.length) return null;
  const xs = parts.map(Number);
  return xs.every((x) => Number.isFinite(x)) ? xs : null;
}

function parseWeights(s: string): number[] | null {
  const lines = s
    .split(/\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0);
  if (!lines.length) return null;
  if (lines.length === 1) return parseArray(lines[0]);
  const out: number[] = [];
  for (const line of lines) {
    const nums = parseArray(line);
    if (!nums) return null;
    if (nums.length === 1) out.push(nums[0]);
    else if (nums.length === 2) out.push(nums[1]);
    else return null;
  }
  return out;
}

function Slider({
  label,
  value,
  min,
  max,
  step,
  onChange,
  display,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
  display: string;
}) {
  const theme = useHostTheme();
  return (
    <Stack gap={4}>
      <Row justify="space-between">
        <Text size="small" tone="secondary">
          {label}
        </Text>
        <Text size="small" weight="semibold">
          {display}
        </Text>
      </Row>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e: { currentTarget: { value: string } }) => onChange(Number(e.currentTarget.value))}
        style={{ width: "100%", accentColor: theme.accent.primary }}
      />
    </Stack>
  );
}

function NumField({
  label,
  value,
  onCommit,
  width = 90,
}: {
  label: string;
  value: number;
  onCommit: (v: number) => void;
  width?: number;
}) {
  const [draft, setDraft] = useState(String(value));
  useEffect(() => setDraft(String(value)), [value]);
  const n = Number(draft);
  const valid = draft.trim() !== "" && Number.isFinite(n);
  return (
    <Stack gap={2} style={{ width }}>
      <Text size="small" tone="secondary">
        {label}
      </Text>
      <TextInput
        value={draft}
        onChange={(s) => {
          setDraft(s);
          const x = Number(s);
          if (s.trim() !== "" && Number.isFinite(x)) onCommit(x);
        }}
        style={valid ? {} : { opacity: 0.6 }}
      />
    </Stack>
  );
}

function PillGroup({
  options,
  value,
  onChange,
}: {
  options: { value: string; label: string }[];
  value: string;
  onChange: (v: string) => void;
}) {
  return (
    <Row gap={6} wrap>
      {options.map((o) => (
        <Pill key={o.value} active={value === o.value} onClick={() => onChange(o.value)}>
          {o.label}
        </Pill>
      ))}
    </Row>
  );
}

type Overlay = { values: number[]; log: boolean; label: string; color: string };

function PhenotypePanel({
  title,
  z,
  bars,
  barColor,
  barOpacity = 0.8,
  stems,
  stemColor,
  yLog = false,
  yLabel,
  right,
  selected,
  onSelect,
  onDrag,
  height = 230,
}: {
  title: string;
  z: number[];
  bars: number[];
  barColor: string;
  barOpacity?: number;
  stems?: number[] | null;
  stemColor?: string;
  yLog?: boolean;
  yLabel: string;
  right?: Overlay | null;
  selected?: number | null;
  onSelect?: (j: number) => void;
  onDrag?: (j: number, value: number) => void;
  height?: number;
}) {
  const theme = useHostTheme();
  const ref = useRef<SVGSVGElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const W = 720;
  const H = height;
  const L = 62;
  const R = right ? 58 : 16;
  const T = 12;
  const B = 36;
  const pw = W - L - R;
  const ph = H - T - B;
  const P = z.length;
  const xLo = -0.5;
  const xHi = Math.max(P - 0.5, 0.5);
  const xs = (x: number) => L + ((x - xLo) / (xHi - xLo)) * pw;
  const all = stems ? bars.concat(stems) : bars;
  const pos = all.filter((v) => v > 0);
  const yMaxRaw = all.length ? Math.max(...all) : 1;
  const yMax = yLog ? yMaxRaw * 1.6 : yMaxRaw * 1.08 || 1;
  const yMin = yLog ? Math.max(Math.min(...(pos.length ? pos : [yMax * 1e-6])) / 1.6, yMax * 1e-14) : 0;
  const ys = (y: number) => {
    if (yLog) {
      const v = Math.max(y, yMin);
      return T + ph - ((Math.log10(v) - Math.log10(yMin)) / (Math.log10(yMax) - Math.log10(yMin))) * ph;
    }
    return T + ph - (y / yMax) * ph;
  };
  const invY = (py: number) => {
    const f = Math.min(Math.max((T + ph - py) / ph, 0), 1);
    return yLog ? 10 ** (Math.log10(yMin) + f * (Math.log10(yMax) - Math.log10(yMin))) : f * yMax;
  };
  let rY: (y: number) => number = () => 0;
  let rTicks: number[] = [];
  if (right) {
    const rv = right.values;
    const rpos = rv.filter((v) => v > 0);
    const rMax = Math.max(...rv) * (right.log ? 1.6 : 1.05);
    const rMin = right.log ? Math.max(Math.min(...rpos) / 1.6, rMax * 1e-14) : 0;
    rY = (y: number) =>
      right.log
        ? T + ph - ((Math.log10(Math.max(y, rMin)) - Math.log10(rMin)) / (Math.log10(rMax) - Math.log10(rMin))) * ph
        : T + ph - (y / rMax) * ph;
    rTicks = right.log
      ? Array.from({ length: Math.floor(Math.log10(rMax)) - Math.ceil(Math.log10(rMin)) + 1 }, (_, k) => 10 ** (Math.ceil(Math.log10(rMin)) + k)).filter(
          (_, k, arr) => arr.length <= 6 || k % Math.ceil(arr.length / 6) === 0,
        )
      : [0, rMax / 2.1, rMax / 1.05];
  }
  const yTicks: number[] = [];
  if (yLog) {
    const e0 = Math.ceil(Math.log10(yMin));
    const e1 = Math.floor(Math.log10(yMax));
    const stride = Math.max(1, Math.ceil((e1 - e0 + 1) / 6));
    for (let e = e0; e <= e1; e += stride) yTicks.push(10 ** e);
  } else {
    const raw = yMax / 4;
    const mag = 10 ** Math.floor(Math.log10(raw));
    const stepY = [1, 2, 2.5, 5, 10].map((s) => s * mag).find((s) => s >= raw) ?? raw;
    for (let y = 0; y <= yMax + 1e-15; y += stepY) yTicks.push(y);
  }
  const rawStep = Math.max(P / 6, 1);
  const mag = 10 ** Math.floor(Math.log10(rawStep));
  const xStep = [1, 2, 5, 10].map((s) => s * mag).find((s) => s >= rawStep - 1e-9) ?? rawStep;
  const xTicks: number[] = [];
  for (let x = 0; x <= P - 1 + 1e-9; x += xStep) xTicks.push(Math.round(x));
  if (xTicks[xTicks.length - 1] !== P - 1) xTicks.push(P - 1);
  const barW = Math.max(Math.min((pw / P) * 0.72, 30), 1);
  const toLocal = (clientX: number, clientY: number) => {
    const el = ref.current;
    if (!el) return null;
    const r = el.getBoundingClientRect();
    return { x: ((clientX - r.left) / r.width) * W, y: ((clientY - r.top) / r.height) * H };
  };
  const indexAt = (x: number) => {
    const k = xLo + ((x - L) / pw) * (xHi - xLo);
    return Math.min(P - 1, Math.max(0, Math.round(k)));
  };
  const handle = (e: { clientX: number; clientY: number }, start: boolean) => {
    const pt = toLocal(e.clientX, e.clientY);
    if (!pt || pt.x < L || pt.x > L + pw) return;
    const j = indexAt(pt.x);
    if (start) onSelect?.(j);
    if (onDrag) onDrag(j, invY(pt.y));
  };
  const fmtTick = (y: number) => (yLog ? `1e${Math.round(Math.log10(y))}` : fmt(y, y < 0.1 ? 3 : 2));
  return (
    <Stack gap={4}>
      <Text size="small" weight="semibold">
        {title}
      </Text>
      <svg
        ref={ref}
        viewBox={`0 0 ${W} ${H}`}
        width="100%"
        style={{ display: "block", cursor: onDrag ? "ns-resize" : onSelect ? "pointer" : "default", touchAction: "none" }}
        onPointerDown={(e: { clientX: number; clientY: number; pointerId: number }) => {
          if (!onDrag && !onSelect) return;
          ref.current?.setPointerCapture(e.pointerId);
          setDragging(true);
          handle(e, true);
        }}
        onPointerMove={(e: { clientX: number; clientY: number }) => {
          if (dragging && onDrag) handle(e, false);
        }}
        onPointerUp={() => setDragging(false)}
        onPointerLeave={() => setDragging(false)}
      >
        {yTicks.map((y) => (
          <g key={`y${y}`}>
            <line x1={L} x2={L + pw} y1={ys(y)} y2={ys(y)} stroke={theme.stroke.tertiary} />
            <text x={L - 6} y={ys(y) + 4} textAnchor="end" fontSize={11} fill={theme.text.tertiary}>
              {fmtTick(y)}
            </text>
          </g>
        ))}
        {xTicks.map((x) => (
          <g key={`x${x}`}>
            <line x1={xs(x)} x2={xs(x)} y1={T + ph} y2={T + ph + 4} stroke={theme.stroke.secondary} />
            <text x={xs(x)} y={T + ph + 16} textAnchor="middle" fontSize={11} fill={theme.text.tertiary}>
              {x}
            </text>
          </g>
        ))}
        <line x1={L} x2={L + pw} y1={T + ph} y2={T + ph} stroke={theme.stroke.secondary} />
        {bars.map((v, j) => (
          <rect
            key={`b${j}`}
            x={xs(j) - barW / 2}
            y={ys(v)}
            width={barW}
            height={Math.max(T + ph - ys(v), 0)}
            fill={barColor}
            opacity={selected === j ? 1 : barOpacity}
            stroke={selected === j ? theme.text.primary : "none"}
            strokeWidth={selected === j ? 1 : 0}
          />
        ))}
        {stems &&
          stems.map((v, j) => (
            <g key={`s${j}`}>
              <line x1={xs(j)} x2={xs(j)} y1={T + ph} y2={ys(v)} stroke={stemColor} strokeWidth={1.6} />
              {P <= 120 && <circle cx={xs(j)} cy={ys(v)} r={2.6} fill={stemColor} />}
            </g>
          ))}
        {right && (
          <>
            <path
              d={right.values.map((v, j) => `${j === 0 ? "M" : "L"}${xs(j).toFixed(1)},${rY(v).toFixed(1)}`).join(" ")}
              fill="none"
              stroke={right.color}
              strokeWidth={1.6}
              strokeDasharray="6 4"
            />
            {rTicks.map((t) => (
              <text key={`r${t}`} x={L + pw + 6} y={rY(t) + 4} fontSize={11} fill={right.color}>
                {right.log ? `1e${Math.round(Math.log10(t))}` : fmt(t, 2)}
              </text>
            ))}
            <text
              x={W - 6}
              y={T + ph / 2}
              textAnchor="middle"
              fontSize={11}
              fill={right.color}
              transform={`rotate(90 ${W - 6} ${T + ph / 2})`}
            >
              {right.label}
            </text>
          </>
        )}
        <text x={L + pw / 2} y={H - 4} textAnchor="middle" fontSize={11} fill={theme.text.secondary}>
          phenotype (#1's)
        </text>
        <text
          x={12}
          y={T + ph / 2}
          textAnchor="middle"
          fontSize={11}
          fill={theme.text.secondary}
          transform={`rotate(-90 12 ${T + ph / 2})`}
        >
          {yLabel}
        </text>
      </svg>
    </Stack>
  );
}

function HistogramPanel({
  title,
  subtitle,
  values,
  weights,
  atoms,
  xLabel,
  yLabel,
}: {
  title: string;
  subtitle?: string;
  values: number[];
  weights: number[];
  atoms: boolean;
  xLabel: string;
  yLabel: string;
}) {
  const theme = useHostTheme();
  const W = 360;
  const H = 210;
  const L = 50;
  const R = 10;
  const T = 10;
  const B = 34;
  const pw = W - L - R;
  const ph = H - T - B;
  const lo0 = Math.min(...values);
  const hi0 = Math.max(...values);
  const pad = hi0 > lo0 ? (hi0 - lo0) * 0.04 : Math.max(Math.abs(lo0) * 0.1, 0.5);
  const lo = lo0 - pad;
  const hi = hi0 + pad;
  const nb = Math.min(Math.max(Math.ceil(2 * Math.sqrt(values.length)), 5), 40);
  const counts = new Array(nb).fill(0);
  values.forEach((v, i) => {
    const b = Math.min(Math.floor(((v - lo) / (hi - lo)) * nb), nb - 1);
    counts[b] += weights[i];
  });
  const merged = new Map<number, number>();
  if (atoms) values.forEach((v, i) => merged.set(v, (merged.get(v) ?? 0) + weights[i]));
  const atomMax = atoms ? Math.max(...merged.values()) : 0;
  const yMax = Math.max(...counts, atomMax) * 1.08 || 1;
  const xs = (x: number) => L + ((x - lo) / (hi - lo)) * pw;
  const ys = (y: number) => T + ph - (y / yMax) * ph;
  const bw = pw / nb;
  const xt = [lo0, (lo0 + hi0) / 2, hi0];
  return (
    <Stack gap={4}>
      <Text size="small" weight="semibold">
        {title}
      </Text>
      {subtitle && (
        <Text size="small" tone="secondary" italic>
          {subtitle}
        </Text>
      )}
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: "block" }}>
        {[0, 0.5, 1].map((f) => (
          <g key={f}>
            <line x1={L} x2={L + pw} y1={ys(f * yMax / 1.08)} y2={ys(f * yMax / 1.08)} stroke={theme.stroke.tertiary} />
            <text x={L - 5} y={ys(f * yMax / 1.08) + 4} textAnchor="end" fontSize={10} fill={theme.text.tertiary}>
              {fmt(f * yMax / 1.08, 2)}
            </text>
          </g>
        ))}
        {counts.map((c, b) => (
          <rect
            key={b}
            x={L + b * bw + 0.5}
            y={ys(c)}
            width={Math.max(bw - 1, 0.5)}
            height={T + ph - ys(c)}
            fill={theme.text.tertiary}
            opacity={0.35}
          />
        ))}
        {atoms &&
          Array.from(merged.entries()).map(([v, wgt]) => (
            <g key={`a${v}`}>
              <line x1={xs(v)} x2={xs(v)} y1={T + ph} y2={ys(wgt)} stroke={theme.accent.primary} strokeWidth={1.4} />
              <circle cx={xs(v)} cy={ys(wgt)} r={2.2} fill={theme.accent.primary} />
            </g>
          ))}
        <line x1={L} x2={L + pw} y1={T + ph} y2={T + ph} stroke={theme.stroke.secondary} />
        {xt.map((x, k) => (
          <text key={k} x={xs(x)} y={T + ph + 14} textAnchor="middle" fontSize={10} fill={theme.text.tertiary}>
            {fmt(x, 3)}
          </text>
        ))}
        <text x={L + pw / 2} y={H - 3} textAnchor="middle" fontSize={11} fill={theme.text.secondary}>
          {xLabel}
        </text>
        <text x={10} y={T + ph / 2} textAnchor="middle" fontSize={11} fill={theme.text.secondary} transform={`rotate(-90 10 ${T + ph / 2})`}>
          {yLabel}
        </text>
      </svg>
      {atoms && (
        <Text size="small" tone="tertiary">
          Grey bars: weight summed within bins. Dots: exact weight at each distinct value (classes with identical fitness are added together).
        </Text>
      )}
    </Stack>
  );
}

type SavedConfig = {
  id: string;
  name: string;
  savedAt: string;
  P: number;
  N: number;
  theta: number;
  p: number[];
  omega: number[];
  logOmega: number[];
  settings: Record<string, unknown>;
  results: {
    D_bits: number;
    cost_bits: number;
    eta: number | null;
    eta_err: number | null;
    mean_W: number;
    logZ: number;
    E_logW: number;
    p_opt_combined: number;
    sel_opt_combined: number;
    opt_classes: number[];
    selected_frequencies: number[];
    fd_truncation: number;
    lnW_method: string;
    lnW_error: number;
    warnings: string[];
  };
};

// ---- small SVG data charts for the skewness section ----
function niceDomain(lo: number, hi: number): [number, number] {
  if (!(hi > lo)) {
    const d = Math.abs(lo) || 1;
    return [lo - 0.1 * d, lo + 0.1 * d];
  }
  const pad = 0.08 * (hi - lo);
  return [lo - pad, hi + pad];
}

function hex6(c: string): string {
  return c.length >= 7 ? c.slice(0, 7) : c;
}
function lerpHex(a: string, b: string, t: number): string {
  const pa = [1, 3, 5].map((i) => parseInt(hex6(a).slice(i, i + 2), 16));
  const pb = [1, 3, 5].map((i) => parseInt(hex6(b).slice(i, i + 2), 16));
  const q = pa.map((v, k) => Math.round(v + (pb[k] - v) * t));
  return "#" + q.map((v) => Math.max(0, Math.min(255, v)).toString(16).padStart(2, "0")).join("");
}

type XYPoint = { x: number; y: number };
type LineSeries = { name: string; color: string; points: XYPoint[] };
type ChartMarker = { x: number; y: number; color: string; label: string };

function MiniLines({
  title,
  caption,
  xLabel,
  yLabel,
  series,
  xRef,
  yRef,
  marker,
  height = 220,
}: {
  title: string;
  caption?: string;
  xLabel: string;
  yLabel: string;
  series: LineSeries[];
  xRef?: number;
  yRef?: number;
  marker?: ChartMarker | null;
  height?: number;
}) {
  const theme = useHostTheme();
  const W = 820;
  const H = height;
  const L = 58;
  const R = 16;
  const T = 14;
  const B = 42;
  const pw = W - L - R;
  const ph = H - T - B;
  const all = series.flatMap((s) => s.points);
  if (!all.length) return null;
  let xmin = Math.min(...all.map((p) => p.x));
  let xmax = Math.max(...all.map((p) => p.x));
  let ymin = Math.min(...all.map((p) => p.y));
  let ymax = Math.max(...all.map((p) => p.y));
  if (yRef !== undefined) {
    ymin = Math.min(ymin, yRef);
    ymax = Math.max(ymax, yRef);
  }
  if (marker) {
    ymin = Math.min(ymin, marker.y);
    ymax = Math.max(ymax, marker.y);
    xmin = Math.min(xmin, marker.x);
    xmax = Math.max(xmax, marker.x);
  }
  [ymin, ymax] = niceDomain(ymin, ymax);
  const xs = (x: number) => L + (xmax === xmin ? pw / 2 : ((x - xmin) / (xmax - xmin)) * pw);
  const ys = (y: number) => T + (ymax === ymin ? ph / 2 : ((ymax - y) / (ymax - ymin)) * ph);
  const yticks = [ymin, (ymin + ymax) / 2, ymax];
  const xticks = [xmin, (xmin + xmax) / 2, xmax];
  return (
    <Stack gap={4}>
      <Text size="small" weight="semibold">
        {title}
      </Text>
      <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "auto" }}>
        {yticks.map((y, i) => (
          <g key={`y${i}`}>
            <line x1={L} x2={L + pw} y1={ys(y)} y2={ys(y)} stroke={theme.stroke.tertiary} />
            <text x={L - 6} y={ys(y) + 4} textAnchor="end" fontSize={11} fill={theme.text.tertiary}>
              {fmt(y, 3)}
            </text>
          </g>
        ))}
        {xticks.map((x, i) => (
          <text key={`x${i}`} x={xs(x)} y={T + ph + 16} textAnchor="middle" fontSize={11} fill={theme.text.tertiary}>
            {fmt(x, 2)}
          </text>
        ))}
        {yRef !== undefined && (
          <line x1={L} x2={L + pw} y1={ys(yRef)} y2={ys(yRef)} stroke={theme.stroke.secondary} strokeDasharray="4 4" />
        )}
        {xRef !== undefined && xRef >= xmin && xRef <= xmax && (
          <line x1={xs(xRef)} x2={xs(xRef)} y1={T} y2={T + ph} stroke={theme.stroke.secondary} strokeDasharray="4 4" />
        )}
        {series.map((s, si) => {
          const d = s.points.map((p, i) => `${i ? "L" : "M"}${xs(p.x).toFixed(1)},${ys(p.y).toFixed(1)}`).join(" ");
          return <path key={si} d={d} fill="none" stroke={s.color} strokeWidth={1.8} />;
        })}
        {marker && (
          <circle cx={xs(marker.x)} cy={ys(marker.y)} r={4.5} fill={marker.color} stroke={theme.bg.editor} strokeWidth={1.2} />
        )}
        <text x={L + pw / 2} y={H - 6} textAnchor="middle" fontSize={11} fill={theme.text.secondary}>
          {xLabel}
        </text>
        <text
          x={12}
          y={T + ph / 2}
          textAnchor="middle"
          fontSize={11}
          fill={theme.text.secondary}
          transform={`rotate(-90 12 ${T + ph / 2})`}
        >
          {yLabel}
        </text>
      </svg>
      <Row gap={14} wrap>
        {series.map((s, si) => (
          <Row key={si} gap={4}>
            <span style={{ display: "inline-block", width: 14, height: 3, background: s.color }} />
            <Text size="small" tone="tertiary">
              {s.name}
            </Text>
          </Row>
        ))}
        {marker && (
          <Row gap={4}>
            <span style={{ display: "inline-block", width: 8, height: 8, borderRadius: 8, background: marker.color }} />
            <Text size="small" tone="tertiary">
              {marker.label}
            </Text>
          </Row>
        )}
      </Row>
      {caption && (
        <Text size="small" tone="tertiary">
          {caption}
        </Text>
      )}
    </Stack>
  );
}

type ScatterPoint = { x: number; y: number; c: number; label?: string };

function MiniScatter({
  title,
  caption,
  xLabel,
  yLabel,
  points,
  isoEta,
  N,
  colorLo,
  colorHi,
  marker,
  height = 320,
}: {
  title: string;
  caption?: string;
  xLabel: string;
  yLabel: string;
  points: ScatterPoint[];
  isoEta: number[];
  N: number;
  colorLo: string;
  colorHi: string;
  marker?: ChartMarker | null;
  height?: number;
}) {
  const theme = useHostTheme();
  const W = 820;
  const H = height;
  const L = 64;
  const R = 16;
  const T = 14;
  const B = 46;
  const pw = W - L - R;
  const ph = H - T - B;
  if (!points.length) return null;
  const xsAll = points.map((p) => p.x).concat(marker ? [marker.x] : []);
  const ysAll = points.map((p) => p.y).concat(marker ? [marker.y] : []);
  let [xmin, xmax] = niceDomain(Math.min(0, ...xsAll), Math.max(...xsAll));
  let [ymin, ymax] = niceDomain(Math.min(0, ...ysAll), Math.max(...ysAll));
  xmin = Math.max(0, xmin);
  ymin = Math.max(0, ymin);
  const xs = (x: number) => L + (xmax === xmin ? pw / 2 : ((x - xmin) / (xmax - xmin)) * pw);
  const ys = (y: number) => T + (ymax === ymin ? ph / 2 : ((ymax - y) / (ymax - ymin)) * ph);
  const cmin = Math.min(...points.map((p) => p.c));
  const cmax = Math.max(...points.map((p) => p.c));
  const mid = "#cfcabf";
  const col = (c: number) => {
    const t = cmax === cmin ? 0.5 : (c - cmin) / (cmax - cmin);
    return t < 0.5 ? lerpHex(colorLo, mid, t * 2) : lerpHex(mid, colorHi, (t - 0.5) * 2);
  };
  const yticks = [ymin, (ymin + ymax) / 2, ymax];
  const xticks = [xmin, (xmin + xmax) / 2, xmax];
  return (
    <Stack gap={4}>
      <Text size="small" weight="semibold">
        {title}
      </Text>
      <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "auto" }}>
        {yticks.map((y, i) => (
          <g key={`y${i}`}>
            <line x1={L} x2={L + pw} y1={ys(y)} y2={ys(y)} stroke={theme.stroke.tertiary} />
            <text x={L - 6} y={ys(y) + 4} textAnchor="end" fontSize={11} fill={theme.text.tertiary}>
              {fmt(y, 2)}
            </text>
          </g>
        ))}
        {xticks.map((x, i) => (
          <text key={`x${i}`} x={xs(x)} y={T + ph + 16} textAnchor="middle" fontSize={11} fill={theme.text.tertiary}>
            {fmt(x, 4)}
          </text>
        ))}
        {isoEta.map((e, i) => {
          const x1 = xmin;
          const x2 = xmax;
          const yA = N * e * x1;
          const yB = N * e * x2;
          const cy = Math.min(yB, ymax);
          const cx = N * e > 0 ? cy / (N * e) : x2;
          return (
            <g key={`iso${i}`}>
              <line x1={xs(x1)} y1={ys(Math.min(yA, ymax))} x2={xs(cx)} y2={ys(cy)} stroke={theme.stroke.secondary} strokeDasharray="3 3" />
              <text x={xs(cx) - 4} y={ys(cy) + 12} textAnchor="end" fontSize={10} fill={theme.text.tertiary}>
                η = {fmt(e, 1)}
              </text>
            </g>
          );
        })}
        {points.map((p, i) => (
          <circle key={i} cx={xs(p.x)} cy={ys(p.y)} r={3.6} fill={col(p.c)} stroke={theme.stroke.tertiary} strokeWidth={0.5} />
        ))}
        {marker && (
          <circle cx={xs(marker.x)} cy={ys(marker.y)} r={5} fill="none" stroke={marker.color} strokeWidth={2} />
        )}
        <text x={L + pw / 2} y={H - 6} textAnchor="middle" fontSize={11} fill={theme.text.secondary}>
          {xLabel}
        </text>
        <text
          x={12}
          y={T + ph / 2}
          textAnchor="middle"
          fontSize={11}
          fill={theme.text.secondary}
          transform={`rotate(-90 12 ${T + ph / 2})`}
        >
          {yLabel}
        </text>
      </svg>
      <Row gap={10} wrap>
        <Row gap={4}>
          <span style={{ display: "inline-block", width: 12, height: 12, borderRadius: 12, background: colorLo }} />
          <Text size="small" tone="tertiary">
            skew {fmt(cmin, 2)}
          </Text>
        </Row>
        <Row gap={4}>
          <span style={{ display: "inline-block", width: 12, height: 12, borderRadius: 12, background: colorHi }} />
          <Text size="small" tone="tertiary">
            skew {fmt(cmax, 2)}
          </Text>
        </Row>
        {marker && (
          <Row gap={4}>
            <span style={{ display: "inline-block", width: 12, height: 12, borderRadius: 12, border: `2px solid ${marker.color}` }} />
            <Text size="small" tone="tertiary">
              {marker.label}
            </Text>
          </Row>
        )}
        <Text size="small" tone="tertiary">
          dashed lines: constant efficiency D* = N η ⟨C⟩*
        </Text>
      </Row>
      {caption && (
        <Text size="small" tone="tertiary">
          {caption}
        </Text>
      )}
    </Stack>
  );
}

type SkRow = { g1: number; skew: number; exk: number; eta: number | null; D: number; C: number; ok: boolean };

const SK_SIGMA_CHOICES = [0.15, 0.3, 0.6, 1, 2, 4];

function skewSweep(
  family: string,
  sigma: number,
  P: number,
  N: number,
  theta: number,
  weights: number[],
  weighted: boolean,
  points: number,
): SkRow[] {
  const range = skewFamilyRange(family);
  const rows: SkRow[] = [];
  for (let i = 0; i < points; i++) {
    const g1 = -range + (2 * range * i) / (points - 1);
    const built = buildSkewLogFitness(P, family, g1, sigma, weights, weighted);
    if (!built.ok) continue;
    const mom = weightedMoments(built.values, weighted ? weights : null);
    const res = solveEquilibrium(weights, built.values, N, theta);
    rows.push({ g1, skew: mom.skewness, exk: mom.exKurtosis, eta: res.eta, D: res.D, C: res.C, ok: res.ok });
  }
  return rows;
}

function SkewnessSection() {
  const theme = useHostTheme();
  const [P, setP] = useCanvasState("skP", 33);
  const [N, setN] = useCanvasState("skN", 50);
  const [theta, setTheta] = useCanvasState("skTheta", 4);
  const [family, setFamily] = useCanvasState("skFamily", "gamma");
  const [family2, setFamily2] = useCanvasState("skFamily2", "none");
  const [pKind, setPKind] = useCanvasState("skPKind", "uniform");
  const [weighted, setWeighted] = useCanvasState("skWeighted", false);
  const [sigmas, setSigmas] = useCanvasState<number[]>("skSigmas", [0.3, 0.6, 1, 2]);
  const [focusSigma, setFocusSigma] = useCanvasState("skFocusSigma", 1);
  const [g1, setG1] = useCanvasState("skG1", 0.8);
  const [histScale, setHistScale] = useCanvasState("skHistScale", "log");
  const [histWeighted, setHistWeighted] = useCanvasState("skHistWeighted", false);
  const [empText, setEmpText] = useCanvasState("skEmpText", "");

  const weights = useMemo(() => {
    if (pKind === "binomial") {
      const b = buildP("binomial", P, { center: 0.5, width: 0.1, sep: 0.5, skew: 1 }, []);
      return b.ok ? b.values : Array(P).fill(1 / P);
    }
    return Array(P).fill(1 / P);
  }, [pKind, P]);

  const range = skewFamilyRange(family);
  const points = 25;
  const palette = theme.chart.palette;
  const sigmaColors = [palette.blue, palette.deepOrange, palette.green, palette.purple, palette.vibrantTeal, palette.goldenYellow];

  // sweeps for each selected sigma (family 1)
  const sweeps = useMemo(
    () => sigmas.map((s) => ({ sigma: s, rows: skewSweep(family, s, P, N, theta, weights, weighted, points) })),
    [sigmas, family, P, N, theta, weights, weighted],
  );
  // focus sweep (family 1) and optional comparison family at the focus sigma
  const focus = useMemo(
    () => skewSweep(family, focusSigma, P, N, theta, weights, weighted, points),
    [family, focusSigma, P, N, theta, weights, weighted],
  );
  const focus2 = useMemo(
    () => (family2 === "none" ? null : skewSweep(family2, focusSigma, P, N, theta, weights, weighted, points)),
    [family2, focusSigma, P, N, theta, weights, weighted],
  );

  // panel A: current fitness distribution and its realized moments
  const histBuilt = useMemo(
    () => buildSkewLogFitness(P, family, g1, focusSigma, weights, weighted),
    [P, family, g1, focusSigma, weights, weighted],
  );
  const momU = histBuilt.ok ? weightedMoments(histBuilt.values, null) : null;
  const momW = histBuilt.ok ? weightedMoments(histBuilt.values, weights) : null;
  const histData = useMemo(() => {
    if (!histBuilt.ok) return null;
    const vals = histScale === "log" ? histBuilt.values : histBuilt.values.map((v) => Math.exp(v));
    const lo = Math.min(...vals);
    const hi = Math.max(...vals);
    const bins = 22;
    const w = histWeighted ? weights : vals.map(() => 1 / P);
    const h = Array(bins).fill(0);
    const span = hi - lo || 1;
    vals.forEach((v, j) => {
      let b = Math.floor(((v - lo) / span) * bins);
      if (b >= bins) b = bins - 1;
      if (b < 0) b = 0;
      h[b] += w[j];
    });
    const cats = Array.from({ length: bins }, (_, b) => (b % 4 === 0 ? fmt(lo + ((b + 0.5) / bins) * span, 2) : ""));
    return { h, cats };
  }, [histBuilt, histScale, histWeighted, weights, P]);

  // empirical point
  const emp = useMemo(() => {
    const arr = parseArray(empText);
    if (!arr || arr.length < 3 || arr.some((x) => !(x > 0))) return null;
    const Pe = arr.length;
    const s = arr.map((x) => Math.log(x));
    const we = Array(Pe).fill(1 / Pe);
    const mom = weightedMoments(s, null);
    const centered = s.map((v) => v - mom.mean);
    const reflected = centered.map((v) => -v);
    const resO = solveEquilibrium(we, centered, N, theta);
    const resR = solveEquilibrium(we, reflected, N, theta);
    const momR = weightedMoments(reflected, null);
    return { Pe, mom, momR, resO, resR, centered, reflected, we };
  }, [empText, N, theta]);

  const toggleSigma = (s: number) => {
    setSigmas((prev) => (prev.includes(s) ? prev.filter((x) => x !== s) : [...prev, s].sort((a, b) => a - b)));
  };

  // decomposition relative to the symmetric point of the focus sweep
  const decomp = useMemo(() => {
    if (!focus.length) return null;
    const ref = focus.reduce((a, b) => (Math.abs(b.skew) < Math.abs(a.skew) ? b : a));
    if (!ref.eta || !(ref.D > 0) || !(ref.C > 0)) return null;
    const e0 = ref.eta;
    const d0 = ref.D;
    const c0 = ref.C;
    const dSeries: XYPoint[] = [];
    const cSeries: XYPoint[] = [];
    const eSeries: XYPoint[] = [];
    focus.forEach((r) => {
      if (!r.eta || !(r.D > 0) || !(r.C > 0)) return;
      dSeries.push({ x: r.skew, y: Math.log(r.D / d0) });
      cSeries.push({ x: r.skew, y: -Math.log(r.C / c0) });
      eSeries.push({ x: r.skew, y: Math.log(r.eta / e0) });
    });
    return { ref, dSeries, cSeries, eSeries };
  }, [focus]);

  const exportObj = useMemo(() => {
    return {
      settings: { P, N, theta, family, pKind, weighted, focusSigma, family2 },
      limit_4N_over_theta: (4 * N) / theta,
      focus_sweep: focus.map((r) => ({
        g1_target: r.g1,
        skew_realized: r.skew,
        exkurtosis_realized: r.exk,
        eta: r.eta,
        D_bits: r.D,
        cost_bits: r.C,
        eta_over_limit: r.eta === null ? null : r.eta / ((4 * N) / theta),
      })),
      current_distribution: histBuilt.ok
        ? {
            g1_target: g1,
            log_fitness: histBuilt.values,
            fitness: histBuilt.values.map((v) => Math.exp(v)),
            weights,
            realized_unweighted: momU,
            realized_weighted: momW,
          }
        : { error: histBuilt.error },
      empirical: emp
        ? {
            P: emp.Pe,
            realized: emp.mom,
            realized_reflected: emp.momR,
            original: { eta: emp.resO.eta, D_bits: emp.resO.D, cost_bits: emp.resO.C, lnW_method: emp.resO.lnWMethod, lnW_error: emp.resO.lnWErr },
            reflected: { eta: emp.resR.eta, D_bits: emp.resR.D, cost_bits: emp.resR.C, lnW_method: emp.resR.lnWMethod, lnW_error: emp.resR.lnWErr },
          }
        : null,
    };
  }, [P, N, theta, family, pKind, weighted, focusSigma, family2, focus, histBuilt, g1, weights, momU, momW, emp]);

  const limit = (4 * N) / theta;
  const varPreserved = momW && Math.abs(momW.variance - focusSigma * focusSigma) < 1e-9;

  // iso-efficiency values spanning the focus data
  const etasForIso = focus.filter((r) => r.eta !== null).map((r) => r.eta as number);
  const isoEta = etasForIso.length
    ? [Math.min(...etasForIso), (Math.min(...etasForIso) + Math.max(...etasForIso)) / 2, Math.max(...etasForIso)]
    : [];

  const skewSeries = (key: "eta" | "D" | "C") =>
    [
      { name: `${family}`, color: palette.blue, points: focus.filter((r) => r[key] !== null).map((r) => ({ x: r.skew, y: r[key] as number })) },
      ...(focus2
        ? [{ name: `${family2}`, color: palette.deepOrange, points: focus2.filter((r) => r[key] !== null).map((r) => ({ x: r.skew, y: r[key] as number })) }]
        : []),
    ] as LineSeries[];

  return (
    <Stack gap={14}>
      <Stack gap={4}>
        <H2>Skewness and maintenance efficiency</H2>
        <Text tone="secondary">
          Does more positive skewness of the log-fitness landscape raise the cost of maintaining information and lower
          efficiency? Each log-fitness vector is built from deterministic quantiles of a standardized family, then centered
          and rescaled so the realized mean is 0 and the realized variance is exactly σ_s². The skewness slider sets the
          target skewness; the horizontal axis of every sweep is the realized skewness of the finite vector. γ₁ and γ₂ are
          the realized (weighted or unweighted) skewness and excess kurtosis.
        </Text>
      </Stack>

      <Card>
        <CardHeader>Controls</CardHeader>
        <CardBody>
          <Stack gap={12}>
            <Grid columns={3} gap={16}>
              <Slider label="phenotypes P" value={P} min={5} max={129} step={1} onChange={(v) => setP(Math.round(v))} display={`P = ${P}`} />
              <Slider label="population size N" value={N} min={5} max={150} step={1} onChange={(v) => setN(Math.round(v))} display={`N = ${N}`} />
              <Slider label="Dirichlet concentration θ" value={theta} min={0.5} max={16} step={0.5} onChange={setTheta} display={`θ = ${fmt(theta, 1)}`} />
            </Grid>
            <Grid columns={3} gap={16}>
              <Stack gap={4}>
                <Text size="small" tone="secondary">
                  distribution family
                </Text>
                <Select
                  value={family}
                  onChange={setFamily}
                  options={[
                    { value: "gamma", label: "standardized Gamma" },
                    { value: "skewnormal", label: "skew-normal" },
                  ]}
                />
              </Stack>
              <Stack gap={4}>
                <Text size="small" tone="secondary">
                  compare with a second family
                </Text>
                <Select
                  value={family2}
                  onChange={setFamily2}
                  options={[
                    { value: "none", label: "none" },
                    { value: "gamma", label: "standardized Gamma" },
                    { value: "skewnormal", label: "skew-normal" },
                  ]}
                />
              </Stack>
              <Stack gap={4}>
                <Text size="small" tone="secondary">
                  neutral weights p_j
                </Text>
                <Select
                  value={pKind}
                  onChange={setPKind}
                  options={[
                    { value: "uniform", label: "uniform 1/P (default)" },
                    { value: "binomial", label: "binomial C(P−1, j)/2^(P−1)" },
                  ]}
                />
              </Stack>
            </Grid>
            <Row gap={16} wrap>
              <Row gap={8}>
                <Toggle checked={weighted} onChange={setWeighted} />
                <Text size="small" tone="secondary">
                  {weighted ? "match neutral-weighted moments (Σ p_j s_j = 0, Var_p = σ_s²)" : "match unweighted moments (mean 0, variance σ_s²)"}
                </Text>
              </Row>
              <Slider
                label="focus σ_s (panels A, C, D and the slider below)"
                value={focusSigma}
                min={0.1}
                max={4}
                step={0.05}
                onChange={setFocusSigma}
                display={`σ_s = ${fmt(focusSigma, 2)}`}
              />
            </Row>
            <Stack gap={4}>
              <Text size="small" tone="secondary">
                σ_s curves drawn in panel B
              </Text>
              <Row gap={8} wrap>
                {SK_SIGMA_CHOICES.map((s) => (
                  <Pill key={s} tone={sigmas.includes(s) ? "info" : "neutral"} onClick={() => toggleSigma(s)}>
                    {fmt(s, 2)}
                  </Pill>
                ))}
              </Row>
            </Stack>
          </Stack>
        </CardBody>
      </Card>

      {/* Panel A: the fitness distribution */}
      <Card>
        <CardHeader trailing={
          <Row gap={8} wrap>
            <Pill tone={histScale === "log" ? "info" : "neutral"} onClick={() => setHistScale("log")}>
              log ω
            </Pill>
            <Pill tone={histScale === "fitness" ? "info" : "neutral"} onClick={() => setHistScale("fitness")}>
              ω
            </Pill>
            <Pill tone={histWeighted ? "info" : "neutral"} onClick={() => setHistWeighted(!histWeighted)}>
              {histWeighted ? "weighted by p_j" : "unweighted"}
            </Pill>
          </Row>
        }>
          A. The fitness distribution at the chosen skewness
        </CardHeader>
        <CardBody>
          <Stack gap={10}>
            <Slider
              label="target skewness γ₁ (distribution parameter set internally)"
              value={g1}
              min={-range}
              max={range}
              step={0.02}
              onChange={setG1}
              display={`target γ₁ = ${fmt(g1, 2)}`}
            />
            {histBuilt.ok && histData ? (
              <>
                <BarChart
                  categories={histData.cats}
                  series={[{ name: histScale === "log" ? "log-fitness" : "fitness", data: histData.h }]}
                  height={220}
                  beginAtZero
                />
                <Text size="small" tone="tertiary">
                  Histogram of {histScale === "log" ? "log-fitness log ω" : "fitness ω"} across phenotypes,
                  {histWeighted ? " weighted by the neutral weight p_j." : " each phenotype counted equally."} The family
                  parameter is set from the target skewness; the bars show the realized finite distribution.
                </Text>
                {momU && momW && (
                  <Grid columns={4} gap={12}>
                    <Stat value={fmt(weighted ? momW.mean : momU.mean, 3)} label={weighted ? "realized mean (p-weighted)" : "realized mean (unweighted)"} />
                    <Stat value={fmt(weighted ? momW.variance : momU.variance, 4)} label="realized variance σ_s²" />
                    <Stat value={fmt(weighted ? momW.skewness : momU.skewness, 3)} label="realized skewness γ₁" tone="info" />
                    <Stat value={fmt(weighted ? momW.exKurtosis : momU.exKurtosis, 3)} label="realized excess kurtosis γ₂" />
                  </Grid>
                )}
                {momU && momW && (
                  <Text size="small" tone="tertiary">
                    Unweighted: mean {fmt(momU.mean, 3)}, variance {fmt(momU.variance, 4)}, skew {fmt(momU.skewness, 3)}, exkurt{" "}
                    {fmt(momU.exKurtosis, 3)}. p-weighted: mean {fmt(momW.mean, 3)}, variance {fmt(momW.variance, 4)}, skew{" "}
                    {fmt(momW.skewness, 3)}, exkurt {fmt(momW.exKurtosis, 3)}. Variance target σ_s² = {fmt(focusSigma * focusSigma, 4)}{" "}
                    {varPreserved ? "(preserved under the matched weighting)" : ""}.
                  </Text>
                )}
              </>
            ) : (
              <Callout tone="danger" title="No distribution">
                {histBuilt.ok ? "nothing to show" : histBuilt.error}
              </Callout>
            )}
          </Stack>
        </CardBody>
      </Card>

      {/* Panel B: observables vs skewness */}
      <Card>
        <CardHeader>B. Equilibrium observables versus realized skewness</CardHeader>
        <CardBody>
          <Stack gap={16}>
            <MiniLines
              title="Maintenance efficiency η"
              xLabel="realized skewness γ₁"
              yLabel="η"
              xRef={0}
              series={sweeps.map((s, i) => ({
                name: `σ_s = ${fmt(s.sigma, 2)}`,
                color: sigmaColors[i % sigmaColors.length],
                points: s.rows.filter((r) => r.eta !== null).map((r) => ({ x: r.skew, y: r.eta as number })),
              }))}
              marker={emp && emp.resO.eta !== null ? { x: emp.mom.skewness, y: emp.resO.eta, color: theme.text.primary, label: "empirical" } : null}
              caption="Vertical dashed line: zero skewness. One curve per selected σ_s."
            />
            <MiniLines
              title="Equilibrium information D*"
              xLabel="realized skewness γ₁"
              yLabel="D* (bits)"
              xRef={0}
              series={sweeps.map((s, i) => ({
                name: `σ_s = ${fmt(s.sigma, 2)}`,
                color: sigmaColors[i % sigmaColors.length],
                points: s.rows.map((r) => ({ x: r.skew, y: r.D })),
              }))}
            />
            <MiniLines
              title="Expected selection cost ⟨C⟩*"
              xLabel="realized skewness γ₁"
              yLabel="⟨C⟩* (bits)"
              xRef={0}
              series={sweeps.map((s, i) => ({
                name: `σ_s = ${fmt(s.sigma, 2)}`,
                color: sigmaColors[i % sigmaColors.length],
                points: s.rows.map((r) => ({ x: r.skew, y: r.C })),
              }))}
            />
            {family2 !== "none" && (
              <Stack gap={8}>
                <Text size="small" tone="secondary">
                  Family comparison at σ_s = {fmt(focusSigma, 2)}: {family} versus {family2} on the same axes (matched realized variance).
                </Text>
                <Grid columns={3} gap={12}>
                  <MiniLines title="η" xLabel="realized skewness" yLabel="η" xRef={0} height={180} series={skewSeries("eta")} />
                  <MiniLines title="D*" xLabel="realized skewness" yLabel="D* (bits)" xRef={0} height={180} series={skewSeries("D")} />
                  <MiniLines title="⟨C⟩*" xLabel="realized skewness" yLabel="⟨C⟩* (bits)" xRef={0} height={180} series={skewSeries("C")} />
                </Grid>
              </Stack>
            )}
          </Stack>
        </CardBody>
      </Card>

      {/* Panel C: information vs cost */}
      <Card>
        <CardHeader>C. Information versus cost, colored by skewness (σ_s = {fmt(focusSigma, 2)})</CardHeader>
        <CardBody>
          <MiniScatter
            title="D* against ⟨C⟩*"
            xLabel="expected selection cost ⟨C⟩* (bits)"
            yLabel="equilibrium information D* (bits)"
            points={focus.filter((r) => r.eta !== null).map((r) => ({ x: r.C, y: r.D, c: r.skew }))}
            isoEta={isoEta}
            N={N}
            colorLo={palette.blue}
            colorHi={palette.deepOrange}
            marker={emp ? { x: emp.resO.C, y: emp.resO.D, color: theme.text.primary, label: "empirical" } : null}
            caption="A point above a dashed line maintains more information than another at the same cost. Blue is the most negative skewness on the sweep, orange the most positive."
          />
        </CardBody>
      </Card>

      {/* Panel D: decomposition */}
      <Card>
        <CardHeader>D. Why efficiency changes: information term versus cost term (σ_s = {fmt(focusSigma, 2)})</CardHeader>
        <CardBody>
          {decomp ? (
            <Stack gap={8}>
              <MiniLines
                title="log η(γ₁)/η(0) split into log D*(γ₁)/D*(0) and −log ⟨C⟩*(γ₁)/⟨C⟩*(0)"
                xLabel="realized skewness γ₁"
                yLabel="log ratio relative to symmetry"
                xRef={0}
                yRef={0}
                series={[
                  { name: "information term  log D*/D*₀", color: palette.blue, points: decomp.dSeries },
                  { name: "cost term  −log ⟨C⟩*/⟨C⟩*₀", color: palette.deepOrange, points: decomp.cSeries },
                  { name: "sum = log η/η₀", color: palette.green, points: decomp.eSeries },
                ]}
                caption="The reference is the symmetric vector (realized skewness nearest 0). If the orange cost term dominates the sum, efficiency changes are cost-driven."
              />
            </Stack>
          ) : (
            <Text tone="secondary">No valid symmetric reference for this setting.</Text>
          )}
        </CardBody>
      </Card>

      {/* Empirical */}
      <Card>
        <CardHeader>Empirical fitness vector (a distribution of fitness values across measured variants, not a DFE)</CardHeader>
        <CardBody>
          <Stack gap={10}>
            <Text size="small" tone="secondary">
              Paste measured fitness values ω (any separators). The model treats them as the fitnesses of P phenotypes under
              uniform neutral weights. The log values are centered; the reflected version negates the centered log-fitness.
              This is a distribution of fitness values across variants, not a distribution of mutational effects.
            </Text>
            <TextArea
              value={empText}
              onChange={setEmpText}
              placeholder="e.g. 1.00, 0.92, 1.14, 0.78, 1.33, ..."
              rows={3}
            />
            {emp ? (
              <Stack gap={8}>
                <Grid columns={4} gap={12}>
                  <Stat value={String(emp.Pe)} label="values P" />
                  <Stat value={fmt(emp.mom.variance, 4)} label="log-fitness variance" />
                  <Stat value={fmt(emp.mom.skewness, 3)} label="realized skewness" tone="info" />
                  <Stat value={fmt(emp.mom.exKurtosis, 3)} label="excess kurtosis" />
                </Grid>
                <Table
                  headers={["vector", "skewness", "η", "D* (bits)", "⟨C⟩* (bits)", "lnW method"]}
                  columnAlign={["left", "right", "right", "right", "right", "left"]}
                  rows={[
                    ["measured (centered)", fmt(emp.mom.skewness, 3), fmt(emp.resO.eta, 3), fmt(emp.resO.D, 4), fmt(emp.resO.C, 5), emp.resO.lnWMethod],
                    ["reflected", fmt(emp.momR.skewness, 3), fmt(emp.resR.eta, 3), fmt(emp.resR.D, 4), fmt(emp.resR.C, 5), emp.resR.lnWMethod],
                  ]}
                  striped
                />
                <Text size="small" tone="tertiary">
                  The empirical point is drawn in black on panels B (η) and C. Its reflection has the same variance and
                  kurtosis but opposite skewness.
                </Text>
              </Stack>
            ) : (
              empText.trim().length > 0 && (
                <Callout tone="warning" title="Could not read the vector">
                  Provide at least 3 strictly positive fitness values.
                </Callout>
              )
            )}
          </Stack>
        </CardBody>
      </Card>

      <CollapsibleSection title="Export the current sweep and distribution (JSON)" defaultOpen={false}>
        <TextArea value={JSON.stringify(exportObj, null, 2)} onChange={() => {}} rows={12} />
      </CollapsibleSection>

      <Stack gap={6}>
        <H3>What the sweeps show</H3>
        <Text size="small" tone="secondary">
          From the systematic runs (gamma family unless stated; uniform p; P = 33, N = 50, θ = 4 unless varied), using realized
          moments throughout:
        </Text>
        <Text size="small" tone="secondary">
          • Expected cost ⟨C⟩* increases monotonically with skewness in every regime tested — every σ_s ∈ {`{0.15…4}`}, every
          N ∈ {`{10…150}`}, every θ ∈ {`{0.5…16}`}, every P ∈ {`{17…129}`}. Equilibrium information D* also increases monotonically
          with skewness everywhere. So more positive skewness both stores more information and costs more.
        </Text>
        <Text size="small" tone="secondary">
          • Efficiency η decreases monotonically with skewness only under strong enough selection. At N = 50, θ = 4 this holds for
          σ_s ≳ 0.6 (e.g. σ_s = 1: η = 15.08 at γ₁ = −1.47, 10.35 at 0, 8.63 at +1.47). It fails — η becomes non-monotone with a
          maximum near symmetry — at weak spread (σ_s = 0.15: η = 31.0 at −1.47, 32.7 at 0, 25.4 at +1.47), and likewise at small
          N (10, 25), large θ (16), or large P (129). These are genuine counterexamples to a universal monotone decrease.
        </Text>
        <Text size="small" tone="secondary">
          • Mirror test (identical variance and excess kurtosis, opposite skewness): the negative-skew vector is always more
          efficient. At σ_s = 1, |γ₁| ≈ 1.40, η = 14.90 (negative) versus 8.68 (positive); cost 0.0216 versus 0.0470; D* 16.11
          versus 20.39. Decomposing, log η₊/η₋ = log(D*₊/D*₋) − log(C₊/C₋) ≈ 0.24 − 0.78: the cost term is about three times the
          information term, so the efficiency gap is predominantly cost-driven. Because variance and kurtosis are held exactly
          equal, the effect is genuinely odd-moment (skewness) driven, not a kurtosis artifact.
        </Text>
        <Text size="small" tone="secondary">
          • Family independence: at matched realized variance and skewness, gamma and skew-normal give η within ≈ 1% (skew 0.5:
          9.58 versus 9.59) despite different excess kurtosis. Kurtosis is a small secondary effect (skew 0.7: gamma γ₂ = +0.21,
          η = 9.29; skew-normal γ₂ = +0.03, η = 9.42). Feasibility bound γ₂ ≥ γ₁² − 2 limits any fixed-kurtosis skewness sweep;
          the mirror comparison is the exact fixed-variance-and-kurtosis control.
        </Text>
        <Text size="small" tone="secondary">
          Conclusion: the relationship between landscape shape and the cost of maintaining information is robust and genuinely
          skewness-driven — more positive skewness raises cost and, under moderate-to-strong selection, lowers efficiency,
          predominantly through cost. It is not a universal monotone law: under weak selection efficiency peaks near symmetry.
        </Text>
      </Stack>

      <Callout tone="info" title="Weak-selection limit">
        <Text size="small">
          4N/θ = {fmt(limit, 2)} for these settings. η is reported in the same units everywhere on this page.
        </Text>
      </Callout>
    </Stack>
  );
}

// ---- free fitness and the competition between neutral architectures ----
// Paper's discrete density-of-states Boltzmann (Barton & Tkačik, PNAS 2026, Figs 2–3),
// a closed-form model kept separate from the Dirichlet solver above. A regulatory
// parameter q is the neutral fraction of sequence space that binds a TF. A fraction f
// of loci are selected to bind, 1−f to avoid; each error costs log-fitness s. Per locus,
//   bind target:  states (bind w=0, avoid w=−s), neutral (q, 1−q)
//   avoid target: states (bind w=−s, avoid w=0), neutral (q, 1−q)
// ψ_z = q_z e^{2N w_z}/Z, D = Σ ψ_z log₂(ψ_z/q_z) (bits), F = ln Z /(2N).
function xlog2x(x: number): number {
  return x > 0 ? x * Math.log2(x) : 0;
}

type FFPoint = { q: number; F: number; W: number; D: number };

function binaryFreeFit(q: number, N: number, s: number, f: number): FFPoint {
  const e = Math.exp(-2 * N * s);
  // bind target
  const Zb = q + (1 - q) * e;
  const pb0 = q / Zb;
  const pb1 = ((1 - q) * e) / Zb;
  const Wb = -s * pb1;
  const Db = xlog2x(pb0) - pb0 * Math.log2(q) + xlog2x(pb1) - pb1 * Math.log2(1 - q);
  const Fb = Math.log(Zb) / (2 * N);
  // avoid target
  const Za = q * e + (1 - q);
  const pa0 = (q * e) / Za;
  const pa1 = (1 - q) / Za;
  const Wa = -s * pa0;
  const Da = xlog2x(pa0) - pa0 * Math.log2(q) + xlog2x(pa1) - pa1 * Math.log2(1 - q);
  const Fa = Math.log(Za) / (2 * N);
  return { q, F: f * Fb + (1 - f) * Fa, W: f * Wb + (1 - f) * Wa, D: f * Db + (1 - f) * Da };
}

function argmaxQ(N: number, s: number, f: number, qs: number[]): FFPoint {
  let best = binaryFreeFit(qs[0], N, s, f);
  for (let i = 1; i < qs.length; i++) {
    const r = binaryFreeFit(qs[i], N, s, f);
    if (r.F > best.F) best = r;
  }
  return best;
}

function FreeFitnessSection() {
  const theme = useHostTheme();
  const palette = theme.chart.palette;
  const [N, setN] = useCanvasState("ffN", 50);
  const [s, setS] = useCanvasState("ffS", 0.1);
  const [f, setF] = useCanvasState("ffF", 0.2);
  const [nLoci, setNLoci] = useCanvasState("ffNLoci", 1);

  const qs = useMemo(() => Array.from({ length: 199 }, (_, i) => 0.005 + (0.99 * i) / 198), []);

  const rows = useMemo(() => qs.map((q) => binaryFreeFit(q, N, s, f)), [qs, N, s, f]);
  const qStar = useMemo(() => rows.reduce((a, b) => (b.F > a.F ? b : a)), [rows]);
  const entropy = -xlog2x(f) - xlog2x(1 - f);

  // meta-Boltzmann over architectures: ψ(q) ∝ φ(q) e^{2N n F(q)}, φ uniform on the grid.
  const psi = useMemo(() => {
    const lp = rows.map((r) => 2 * N * nLoci * r.F);
    const mx = Math.max(...lp);
    const ex = lp.map((v) => Math.exp(v - mx));
    const z = ex.reduce((a, b) => a + b, 0);
    return ex.map((v) => v / z);
  }, [rows, N, nLoci]);
  const psiMean = useMemo(() => qs.reduce((a, q, i) => a + q * psi[i], 0), [qs, psi]);
  const psiSd = useMemo(
    () => Math.sqrt(qs.reduce((a, q, i) => a + (q - psiMean) * (q - psiMean) * psi[i], 0)),
    [qs, psi, psiMean],
  );

  // q*(N): frequency-matching curve over a log-spaced range of N.
  const qStarCurve = useMemo(() => {
    const fineQ = Array.from({ length: 399 }, (_, i) => 0.0025 + (0.995 * i) / 398);
    const Ns = Array.from({ length: 41 }, (_, i) => Math.pow(10, (4 * i) / 40));
    return Ns.map((n) => ({ x: Math.log10(n), y: argmaxQ(n, s, f, fineQ).q }));
  }, [s, f]);

  // trade-off plot: parametric (D, ⟨w⟩) over q, with iso-free-fitness lines.
  const slope = Math.LN2 / (2 * N); // ⟨w⟩ = F + (ln2/2N)·D_bits
  const dRange: [number, number] = [Math.min(...rows.map((r) => r.D)), Math.max(...rows.map((r) => r.D))];
  const fLevels = useMemo(() => {
    const fmin = Math.min(...rows.map((r) => r.F));
    const fmax = qStar.F;
    return [fmax, fmax - (fmax - fmin) * 0.5, fmin].map((lv, i) => ({
      name: `F = ${fmt(lv, 4)}`,
      color: i === 0 ? palette.green : theme.stroke.secondary,
      points: [
        { x: dRange[0], y: lv + slope * dRange[0] },
        { x: dRange[1], y: lv + slope * dRange[1] },
      ],
    }));
  }, [rows, qStar, slope, dRange, palette, theme]);

  const tradeoffSeries: LineSeries[] = [
    { name: "landscape family (varying q)", color: palette.blue, points: rows.map((r) => ({ x: r.D, y: r.W })) },
    ...fLevels,
  ];

  return (
    <Stack gap={14}>
      <Stack gap={4}>
        <H2>Free fitness and the competition between neutral architectures</H2>
        <Text tone="secondary">
          A complementary score to efficiency. Free fitness F = ⟨w⟩ − D/2N = ln Z / 2N is the quantity evolution maximizes:
          the balance between mean log-fitness ⟨w⟩ and the genetic information D that selection must impose. When a regulatory
          parameter reshapes the neutral distribution, architectures themselves follow a Boltzmann law with free fitness in the
          exponent, ψ(λ) ∝ φ(λ) e^(2N F(λ)) — so neutral architectures compete by free fitness, not by raw fitness.
        </Text>
        <Text size="small" tone="tertiary">
          This panel reproduces the binary TF-binding model of Barton &amp; Tkačik (PNAS 2026): the regulatory parameter q is
          the neutral fraction of sequence space that binds a TF; a fraction f of loci are selected to bind and 1−f to avoid,
          with log-fitness penalty s per error. It uses the paper&apos;s discrete density-of-states Boltzmann in closed form,
          kept separate from the Dirichlet solver used elsewhere on this page.
        </Text>
      </Stack>

      <Card>
        <CardHeader>Controls</CardHeader>
        <CardBody>
          <Grid columns={2} gap={16}>
            <Slider label="population size N" value={N} min={1} max={2000} step={1} onChange={(v) => setN(Math.round(v))} display={`N = ${N}`} />
            <Slider label="error penalty s (log-fitness per error)" value={s} min={0.001} max={0.5} step={0.001} onChange={setS} display={`s = ${fmt(s, 3)}`} />
            <Slider label="fraction f of loci selected to bind" value={f} min={0.02} max={0.98} step={0.01} onChange={setF} display={`f = ${fmt(f, 2)}`} />
            <Slider label="number of replicated target loci n" value={nLoci} min={1} max={2000} step={1} onChange={(v) => setNLoci(Math.round(v))} display={`n = ${nLoci}`} />
          </Grid>
        </CardBody>
      </Card>

      <Grid columns={3} gap={12}>
        <Stat value={fmt(qStar.q, 4)} label="free-fitness optimum q* = argmax F(q)" tone="success" />
        <Stat value={fmt(f, 2)} label="selection target f (frequency-matching value)" tone="info" />
        <Stat value={`${fmt(qStar.D, 4)} bits`} label="information at the optimum D(q*)" />
        <Stat value={fmt(qStar.F, 5)} label="free fitness at the optimum F(q*)" />
        <Stat value={`${fmt(entropy, 4)} bits`} label="required-phenotype entropy H(f) = strong-selection D bound" />
        <Stat value={`${fmt(psiMean, 3)} ± ${fmt(psiSd, 3)}`} label="⟨q⟩ ± sd under ψ(q) at the chosen N, n" />
      </Grid>

      <Card>
        <CardHeader>A. Fitness–information trade-off (their Fig. 2F)</CardHeader>
        <CardBody>
          <MiniLines
            title="Mean log-fitness versus genetic information as q varies"
            xLabel="genetic information D per locus (bits)"
            yLabel="mean log-fitness ⟨w⟩"
            series={tradeoffSeries}
            marker={{ x: qStar.D, y: qStar.W, color: palette.purple, label: `q* = ${fmt(qStar.q, 3)}` }}
            caption="The blue curve sweeps q. Straight lines are constant free fitness F = ⟨w⟩ − D/2N (slope ln2/2N); the accessible frontier touches the highest reachable F. The marked point is the free-fitness optimum q*."
          />
        </CardBody>
      </Card>

      <Card>
        <CardHeader>B. The architecture competition ψ(q) ∝ φ(q) e^(2N n F(q))</CardHeader>
        <CardBody>
          <MiniLines
            title="Equilibrium distribution over the regulatory parameter q"
            xLabel="regulatory parameter q (neutral binding fraction)"
            yLabel="ψ(q)"
            series={[{ name: `N = ${N}, n = ${nLoci}`, color: palette.deepOrange, points: qs.map((q, i) => ({ x: q, y: psi[i] })) }]}
            xRef={f}
            marker={{ x: qStar.q, y: psi[rows.indexOf(qStar)] ?? 0, color: palette.purple, label: `q* = ${fmt(qStar.q, 3)}` }}
            caption="φ(q) is uniform here. As N or the number of replicated loci n grows, e^(2N n F) overwhelms the neutral prior and ψ(q) concentrates on q*. The dashed vertical line marks the selection target f."
          />
        </CardBody>
      </Card>

      <Card>
        <CardHeader>C. Frequency matching: the optimum q*(N) (their Fig. 3A)</CardHeader>
        <CardBody>
          <MiniLines
            title="Free-fitness optimum against population size"
            xLabel="log₁₀ N"
            yLabel="q*(N)"
            series={[{ name: "q*(N)", color: palette.blue, points: qStarCurve }]}
            yRef={f}
            caption="At small N, selection within loci is ineffective (D ≈ 0) and q* is driven small, so even random sequences avoid binding (f < 0.5). As N grows, q* rises to the dashed line q* = f: the neutral architecture evolves to match the required phenotype frequency, with information D(q*) → H(f)."
          />
        </CardBody>
      </Card>

      <Callout tone="info" title="Free fitness is a different score from efficiency η">
        <Text size="small">
          η = D*/(N⟨C⟩*) measures how much information is maintained per unit of ongoing selective cost — a ratio. Free fitness
          F = ⟨w⟩ − D/2N is the net adaptive value that selection actually maximizes, and it is the exponent that decides which
          neutral architecture wins. They need not agree: the architecture with the highest free fitness is not in general the
          one with the highest efficiency. A further caveat: ⟨w⟩ and F shift with the overall log-fitness scale, so only
          comparisons at a fixed landscape scale (as here) are meaningful, whereas D* and η are scale-free.
        </Text>
      </Callout>

      <Callout tone="warning" title="This frequency matching is a property of the discrete model">
        <Text size="small">
          Running the same q competition through the Dirichlet polygenic solver used elsewhere on this page does not reproduce
          frequency matching: there the free-fitness optimum stays near q ≈ 0 rather than rising to f. The clean q* → f result
          and the D(q*) → H(f) coding bound are specific to the paper&apos;s discrete per-genotype Boltzmann, which is why this
          panel uses that closed form.
        </Text>
      </Callout>
    </Stack>
  );
}

export default function FitnessDistributionMaintenance() {
  const theme = useHostTheme();

  const [P, setP] = useCanvasState("P", 33);
  const [N, setN] = useCanvasState("N", 50);
  const [theta, setTheta] = useCanvasState("theta", 4);

  const [pKind, setPKind] = useCanvasState("pKind", "uniform");
  const [pPrm, setPPrm] = useCanvasState<PParams>("pPrm", { center: 0.5, width: 0.15, sep: 0.5, skew: 4 });
  const [pCustom, setPCustom] = useCanvasState<number[]>("pCustom", Array(33).fill(1));
  const [zeroMode, setZeroMode] = useCanvasState("zeroMode", "reject");

  const [fitMode, setFitMode] = useCanvasState("fitMode", "map");
  const [mapKind, setMapKind] = useCanvasState("mapKind", "gaussian");
  const [mapPrm, setMapPrm] = useCanvasState<MapParams>("mapPrm", {
    zStar: 0,
    vs: 0.25,
    slope: 1,
    z1: -1,
    z2: 1,
    h2: 0.6,
    valleyZ0: 0,
    valleyW: 0.5,
    valleyDepth: 2,
    needleIdx: 16,
    needleBg: 0.5,
    formula: "exp(-(z-0.5)^2/(2*0.25)) + 0.05",
    formulaScale: "fitness",
  });
  const [distPrm, setDistPrm] = useCanvasState<DistParams>("distPrm", {
    family: "gaussian",
    scale: "log",
    mu: 0,
    sigma: 1,
    d: 0.9,
    f: 0.25,
    sampling: "quantiles",
    seed: 1,
  });
  const [wCustom, setWCustom] = useCanvasState<number[]>("wCustom", Array(33).fill(0));
  const [arrMode, setArrMode] = useCanvasState("arrMode", "none");
  const [arrSeed, setArrSeed] = useCanvasState("arrSeed", 1);
  const [logVarOn, setLogVarOn] = useCanvasState("logVarOn", false);
  const [logVarTarget, setLogVarTarget] = useCanvasState("logVarTarget", 1);
  const [logVarWeighted, setLogVarWeighted] = useCanvasState("logVarWeighted", false);
  const [beta, setBeta] = useCanvasState("beta", 1);
  const [maxNorm, setMaxNorm] = useCanvasState("maxNorm", false);

  const [statsScale, setStatsScale] = useCanvasState("statsScale", "log");
  const [pLogY, setPLogY] = useCanvasState("pLogY", false);
  const [wLogY, setWLogY] = useCanvasState("wLogY", true);
  const [overlayLogY, setOverlayLogY] = useCanvasState("overlayLogY", false);
  const [selected, setSelected] = useCanvasState<number | null>("selectedClass", null);

  const [saved, setSaved] = useCanvasState<SavedConfig[]>("saved", []);
  const [refId, setRefId] = useCanvasState<string | null>("refId", null);
  const [saveName, setSaveName] = useState("");
  const [exportKind, setExportKind] = useState("json");
  const [pPaste, setPPaste] = useState("");
  const [pEdit, setPEdit] = useState<string | null>(null);
  const [pEditMsg, setPEditMsg] = useState("");
  const [wPaste, setWPaste] = useState("");
  const [wPasteScale, setWPasteScale] = useState("fitness");
  const [wEdit, setWEdit] = useState<string | null>(null);
  const [wEditMsg, setWEditMsg] = useState("");
  const [pasteMsg, setPasteMsg] = useState<string | null>(null);
  const [frullani, setFrullani] = useState<{ key: string; coarse: number; fine: number; nodes: number; error: string | null } | null>(null);

  const z = useMemo(() => hammingZ(P), [P]);

  // ---- neutral weights ----
  const pBuilt = useMemo(() => buildP(pKind, P, pPrm, pCustom), [pKind, P, pPrm, pCustom]);
  const pInfo = useMemo(() => {
    if (!pBuilt.ok) return { ok: false as const, error: pBuilt.error, p: [] as number[], zeros: [] as number[], note: null as string | null };
    const zeros = pBuilt.values.map((v, j) => (v > 0 ? -1 : j)).filter((j) => j >= 0);
    if (zeros.length && zeroMode === "reject") {
      return {
        ok: false as const,
        p: pBuilt.values,
        zeros,
        note: pBuilt.note,
        error: `${zeros.length} class(es) have p_j = 0 exactly (classes ${zeros
          .slice(0, 8)
          .map((j) => j + 1)
          .join(", ")}${zeros.length > 8 ? ", …" : ""}). The equilibrium is not computed: a zero weight is not replaced by a small number, and the class is not removed. Widen the preset, lower P, or choose “remove those classes”.`,
      };
    }
    return { ok: true as const, p: pBuilt.values, zeros, note: pBuilt.note, error: null as string | null };
  }, [pBuilt, zeroMode]);

  // ---- fitness ----
  const baseFit = useMemo((): Built => {
    if (fitMode === "map") return buildFitnessFromMap(mapKind, z, mapPrm);
    if (fitMode === "dist") return buildFitnessFromDistribution(P, distPrm);
    if (wCustom.length !== P) return { ok: false, error: `custom fitness has ${wCustom.length} entries, P = ${P}` };
    return { ok: true, values: wCustom.slice(), note: null };
  }, [fitMode, mapKind, z, mapPrm, P, distPrm, wCustom]);

  const fitBuilt = useMemo((): Built => {
    if (!baseFit.ok) return baseFit;
    const arranged = arrange(baseFit.values, arrMode, arrSeed);
    return normalizeLogFitness(arranged, pInfo.ok ? pInfo.p : null, {
      logVarOn,
      logVarTarget,
      logVarWeighted,
      beta,
      maxNorm,
    });
  }, [baseFit, arrMode, arrSeed, pInfo, logVarOn, logVarTarget, logVarWeighted, beta, maxNorm]);

  const logOmega = fitBuilt.ok ? fitBuilt.values : null;
  const omega = useMemo(() => (logOmega ? logOmega.map((l) => Math.exp(l)) : null), [logOmega]);

  // ---- equilibrium ----
  const eq = useMemo(() => {
    if (!pInfo.ok || !logOmega) return null;
    const keep = pInfo.p.map((v, j) => (v > 0 ? j : -1)).filter((j) => j >= 0);
    const res = solveEquilibrium(
      keep.map((j) => pInfo.p[j]),
      keep.map((j) => logOmega[j]),
      N,
      theta,
    );
    const selFull = new Array(P).fill(0);
    if (res.ok) keep.forEach((j, k) => (selFull[j] = res.sel[k]));
    return { res, keep, selFull };
  }, [pInfo, logOmega, N, theta, P]);

  const configKey = JSON.stringify([P, N, theta, pInfo.ok ? pInfo.p : null, logOmega]);

  const optInfo = useMemo(() => {
    if (!logOmega || !pInfo.ok || !eq || !eq.res.ok) return null;
    const keepSet = new Set(eq.keep);
    let mx = -Infinity;
    eq.keep.forEach((j) => (mx = Math.max(mx, logOmega[j])));
    const idx = eq.keep.filter((j) => Math.abs(logOmega[j] - mx) <= 1e-12 * (1 + Math.abs(mx)));
    return {
      idx,
      pOpt: idx.reduce((a, j) => a + pInfo.p[j], 0),
      selOpt: idx.reduce((a, j) => a + eq.selFull[j], 0),
      pEach: idx.map((j) => pInfo.p[j]),
      selEach: idx.map((j) => eq.selFull[j]),
      keepSet,
    };
  }, [logOmega, pInfo, eq]);

  const statValues = useMemo(() => {
    if (!logOmega) return null;
    return statsScale === "log" ? logOmega : logOmega.map((l) => Math.exp(l));
  }, [logOmega, statsScale]);
  const momentsU = statValues ? weightedMoments(statValues, null) : null;
  const momentsW = statValues && pInfo.ok ? weightedMoments(statValues, pInfo.p) : null;
  const scaleWord = statsScale === "log" ? "log-fitness log ω" : "fitness ω";

  // ---- actions ----
  const toCustomP = () => {
    if (pInfo.ok) setPCustom(pInfo.p.slice());
    setPKind("custom");
  };
  const toCustomW = () => {
    if (logOmega) setWCustom(logOmega.slice());
    setFitMode("custom");
    setArrMode("none");
    setLogVarOn(false);
    setBeta(1);
    setMaxNorm(false);
  };
  const setPAt = (j: number, val: number) => {
    const next = (pKind === "custom" ? pCustom : pInfo.p).slice();
    if (j < 0 || j >= next.length) return;
    next[j] = Math.max(val, 0);
    setPEdit(null);
    setPEditMsg("");
    setPCustom(next);
    setPKind("custom");
  };
  const applyEditedWeights = () => {
    const s = pEdit ?? pInfo.p.map((x, j) => `${j}\t${x.toPrecision(16)}`).join("\n");
    const arr = parseWeights(s);
    if (!arr) return setPEditMsg("could not read the weights");
    if (arr.some((x) => x < 0)) return setPEditMsg("weights must be non-negative");
    if (!(arr.reduce((a, b) => a + b, 0) > 0)) return setPEditMsg("weights sum to zero");
    setPCustom(arr);
    setPKind("custom");
    if (arr.length !== P) changeP(arr.length);
    setPEdit(null);
    setPEditMsg(arr.length === P ? "applied" : `applied ${arr.length} weights and set P = ${arr.length}`);
  };
  const setWAt = (j: number, val: number) => {
    if (!(val > 0) || !logOmega) return;
    const next = (fitMode === "custom" ? wCustom : logOmega).slice();
    if (j < 0 || j >= next.length) return;
    next[j] = Math.log(val);
    setWEdit(null);
    setWEditMsg("");
    setWCustom(next);
    setFitMode("custom");
    setArrMode("none");
    setLogVarOn(false);
    setBeta(1);
    setMaxNorm(false);
  };
  const applyEditedFitness = () => {
    if (!omega) return;
    const s = wEdit ?? omega.map((x, j) => `${j}\t${x.toPrecision(16)}`).join("\n");
    const arr = parseWeights(s);
    if (!arr) return setWEditMsg("could not read the fitness values");
    if (arr.some((x) => !(x > 0))) return setWEditMsg("fitness values must be strictly positive");
    setWCustom(arr.map((x) => Math.log(x)));
    setFitMode("custom");
    setArrMode("none");
    setLogVarOn(false);
    setBeta(1);
    setMaxNorm(false);
    if (arr.length !== P) changeP(arr.length);
    setWEdit(null);
    setWEditMsg(arr.length === P ? "applied" : `applied ${arr.length} fitness values and set P = ${arr.length}`);
  };

  const changeP = (newP: number) => {
    const Pn = Math.max(2, Math.min(400, Math.round(newP)));
    setP(Pn);
    setSelected(null);
    if (mapPrm.needleIdx > Pn - 1) setMapPrm({ ...mapPrm, needleIdx: Math.floor((Pn - 1) / 2) });
  };

  const interpolate = (arr: number[], Pn: number) =>
    Array.from({ length: Pn }, (_, j) => {
      if (arr.length === 1) return arr[0];
      const x = (j / Math.max(Pn - 1, 1)) * (arr.length - 1);
      const k = Math.min(Math.floor(x), arr.length - 2);
      const f = x - k;
      return arr[k] * (1 - f) + arr[k + 1] * f;
    });

  const saveCurrent = () => {
    if (!eq || !eq.res.ok || !pInfo.ok || !logOmega || !omega || !optInfo) return;
    const r = eq.res;
    const id = `${Date.now().toString(36)}${Math.floor(Math.random() * 1e6).toString(36)}`;
    const cfg: SavedConfig = {
      id,
      name: saveName.trim() || `config ${saved.length + 1}`,
      savedAt: new Date().toISOString(),
      P,
      N,
      theta,
      p: pInfo.p.slice(),
      omega: omega.slice(),
      logOmega: logOmega.slice(),
      settings: {
        pPreset: pKind,
        pParams: pPrm,
        zeroMode,
        droppedClasses: pInfo.zeros.map((j) => j + 1),
        fitnessMode: fitMode,
        map: fitMode === "map" ? { kind: mapKind, ...mapPrm } : null,
        distribution: fitMode === "dist" ? distPrm : null,
        arrangement: arrMode,
        arrangementSeed: arrSeed,
        logVarianceNormalization: logVarOn ? { target: logVarTarget, weighted: logVarWeighted } : null,
        beta,
        maxNormalized: maxNorm,
      },
      results: {
        D_bits: r.D,
        cost_bits: r.C,
        eta: r.eta,
        eta_err: r.etaErr,
        mean_W: r.meanW,
        logZ: r.logZ,
        E_logW: r.eLogW,
        p_opt_combined: optInfo.pOpt,
        sel_opt_combined: optInfo.selOpt,
        opt_classes: optInfo.idx.map((j) => j + 1),
        selected_frequencies: eq.selFull.slice(),
        fd_truncation: r.fdTrunc,
        lnW_method: r.lnWMethod,
        lnW_error: r.lnWErr,
        warnings: r.warnings.slice(),
      },
    };
    setSaved([...saved, cfg]);
    if (!refId) setRefId(id);
    setSaveName("");
  };

  const loadSaved = (c: SavedConfig) => {
    setP(c.P);
    setN(c.N);
    setTheta(c.theta);
    setPCustom(c.p.slice());
    setPKind("custom");
    setWCustom(c.logOmega.slice());
    setFitMode("custom");
    setArrMode("none");
    setLogVarOn(false);
    setBeta(1);
    setMaxNorm(false);
    setSelected(null);
  };

  const runFrullani = () => {
    if (!eq || !eq.res.ok || !pInfo.ok || !logOmega) return;
    const pp = eq.keep.map((j) => pInfo.p[j]);
    const ll = eq.keep.map((j) => logOmega[j]);
    const a = frullaniELogW(pp, ll, N, theta, 0.1);
    const b = frullaniELogW(pp, ll, N, theta, 0.05);
    setFrullani({ key: configKey, coarse: a.value, fine: b.value, nodes: b.nodes, error: a.error ?? b.error });
  };

  const currentRecord = () =>
    eq && eq.res.ok && pInfo.ok && logOmega && omega
      ? {
          P,
          N,
          theta,
          p: pInfo.p,
          omega,
          logOmega,
          settings: { pPreset: pKind, fitnessMode: fitMode, mapKind, distPrm, arrMode, beta, logVarOn, logVarTarget, logVarWeighted, maxNorm },
          results: {
            D_bits: eq.res.D,
            cost_bits: eq.res.C,
            eta: eq.res.eta,
            eta_err: eq.res.etaErr,
            mean_W: eq.res.meanW,
            logZ: eq.res.logZ,
            E_logW: eq.res.eLogW,
            selected_frequencies: eq.selFull,
            p_opt_combined: optInfo?.pOpt,
            sel_opt_combined: optInfo?.selOpt,
            fd_truncation: eq.res.fdTrunc,
            lnW_method: eq.res.lnWMethod,
            lnW_error: eq.res.lnWErr,
            warnings: eq.res.warnings,
          },
        }
      : null;

  const exportText = useMemo(() => {
    if (exportKind === "json") {
      return JSON.stringify(
        {
          model: "Dirichlet equilibrium on the phenotype simplex",
          conventions: {
            alpha: "theta * p_j",
            weight: "W^(2N)",
            D_bits: "(2N E_psi[ln W] - ln Z)/ln 2",
            cost_bits: "E_psi[sum_j y_j w_j ln w_j / W - ln W]/ln 2",
            eta: "D/(N <C>)",
            method: "exact Dirichlet moments, order-8 central difference of ln Z_s for E_psi[ln W]",
          },
          current: currentRecord(),
          saved,
        },
        null,
        1,
      );
    }
    const head = "name,P,N,theta,D_bits,cost_bits,eta,eta_err,mean_W,p_opt,sel_opt,p,omega";
    const rowOf = (name: string, r: { P: number; N: number; theta: number; p: number[]; omega: number[] }, res: SavedConfig["results"] | ReturnType<typeof currentRecord>) => {
      const rr = (res as { D_bits?: number } | null) as Record<string, unknown> | null;
      const g = (k: string) => (rr && typeof rr[k] === "number" ? String(rr[k]) : "");
      return [name, r.P, r.N, r.theta, g("D_bits"), g("cost_bits"), g("eta"), g("eta_err"), g("mean_W"), g("p_opt_combined"), g("sel_opt_combined"), `"${r.p.join(" ")}"`, `"${r.omega.join(" ")}"`].join(",");
    };
    const lines = [head];
    const cur = currentRecord();
    if (cur) lines.push(rowOf("current", cur, cur.results as unknown as SavedConfig["results"]));
    saved.forEach((c) => lines.push(rowOf(c.name.replace(/,/g, ";"), c, c.results)));
    return lines.join("\n");
  }, [exportKind, saved, configKey, eq]);

  // ---- rendering helpers ----
  const neutralColor = theme.text.tertiary;
  const selectedColor = theme.accent.primary;
  const fitnessColor = theme.chart.palette.deepOrange;
  const res = eq?.res ?? null;
  const ref = saved.find((c) => c.id === refId) ?? null;

  const pOptions = [
    { value: "uniform", label: "uniform" },
    { value: "binomial", label: "binomial" },
    { value: "gaussian", label: "Gaussian" },
    { value: "bimodal", label: "bimodal" },
    { value: "skewpos", label: "skewed +" },
    { value: "skewneg", label: "skewed −" },
    { value: "custom", label: "custom" },
  ];
  const mapOptions = [
    { value: "gaussian", label: "Gaussian stabilizing" },
    { value: "directional", label: "directional" },
    { value: "bimodal", label: "bimodal" },
    { value: "valley", label: "fitness valley" },
    { value: "needle", label: "needle" },
    { value: "formula", label: "formula" },
  ];
  const famOptions = [
    { value: "uniform", label: "uniform" },
    { value: "gaussian", label: "Gaussian" },
    { value: "skewpos", label: "skewed +" },
    { value: "skewneg", label: "skewed −" },
    { value: "bimodal", label: "bimodal" },
    { value: "heavy", label: "heavy-tailed (t₃)" },
    { value: "twopoint", label: "two-point" },
  ];
  const arrOptions = [
    { value: "none", label: "as constructed" },
    { value: "reverse", label: "reverse" },
    { value: "sortAsc", label: "sort ↑" },
    { value: "sortDesc", label: "sort ↓" },
    { value: "peakCentre", label: "peak at centre" },
    { value: "valleyCentre", label: "valley at centre" },
    { value: "random", label: "random permutation" },
  ];

  const refDelta = (key: "D_bits" | "cost_bits" | "eta", c: SavedConfig) => {
    if (!ref || c.id === ref.id) return "";
    const a = c.results[key];
    const b = ref.results[key];
    if (a === null || b === null || a === undefined || b === undefined) return "—";
    const d = (a as number) - (b as number);
    return `${d >= 0 ? "+" : ""}${fmt(d, 3)}`;
  };

  return (
    <Stack gap={20} style={{ padding: 4 }}>
      <Stack gap={6}>
        <H1>How the spread of fitness across phenotypes sets maintenance efficiency</H1>
        <Text tone="secondary">
          P phenotypes on the frequency simplex. Neutral law φ* = Dir(θ p₁, …, θ p_P); selected law ψ* ∝ W^(2N) φ* with
          W = Σ y_j ω_j. D* = (2N E_ψ*[ln W] − ln Z)/ln 2, ⟨C⟩* = E_ψ*[Σ y_j ω_j ln ω_j / W − ln W]/ln 2, η = D*/(N⟨C⟩*).
          Everything below is computed exactly in the canvas; p and ω are set independently.
        </Text>
      </Stack>

      {/* ---- headline results ---- */}
      {res && res.ok ? (
        <Stack gap={8}>
          <Grid columns={3} gap={12}>
            <Stat value={`${fmt(res.D, 4)} bits`} label="equilibrium information D*" tone="info" />
            <Stat value={`${fmt(res.C, 5)} bits`} label="expected selection cost ⟨C⟩*" />
            <Stat
              value={res.eta === null ? "undefined" : fmt(res.eta, 4)}
              label={res.constant ? "η undefined: constant fitness (0/0)" : "maintenance efficiency η = D*/(N⟨C⟩*)"}
              tone={res.eta === null ? "warning" : "success"}
            />
          </Grid>
          <Grid columns={4} gap={12}>
            <Stat value={fmt(res.meanW, 5)} label="E_ψ*[W], in the units of ω shown" />
            <Stat
              value={optInfo ? fmt(optInfo.pOpt, 4) : "—"}
              label={optInfo && optInfo.idx.length > 1 ? `neutral weight of the ${optInfo.idx.length} tied optimal classes` : "neutral weight of the optimal class"}
            />
            <Stat
              value={optInfo ? fmt(optInfo.selOpt, 4) : "—"}
              label={optInfo && optInfo.idx.length > 1 ? "selected frequency of the tied optimal classes" : "selected frequency E_ψ*[Y_opt]"}
            />
            <Stat value={fmt((4 * N) / theta, 2)} label="weak-selection limit 4N/θ" />
          </Grid>
          <Grid columns={2} gap={12}>
            <Stat
              value={fmt(res.eLogW, 5)}
              label="mean log-fitness ⟨w⟩ = E_ψ*[ln W], in the units of ln ω shown"
              tone="info"
            />
            <Stat
              value={fmt(res.logZ / (2 * N), 5)}
              label="free fitness F = ln Z / 2N = ⟨w⟩ − D*·ln2 / 2N"
              tone="success"
            />
          </Grid>
          <Row gap={20} wrap>
            <Text size="small" tone="secondary">
              fitness term 2N E_ψ*[log₂ W] = {fmt(res.fitTermBits, 4)} bits
            </Text>
            <Text size="small" tone="secondary">
              rarity term −log₂ Z = {fmt(res.rarityBits, 4)} bits
            </Text>
            {res.etaErr !== null && (
              <Text size="small" tone="secondary">
                numerical uncertainty on η ≈ {fmt(res.etaErr, 2)}
              </Text>
            )}
            {optInfo && optInfo.idx.length > 1 && (
              <Text size="small" tone="secondary">
                tied optimal classes {optInfo.idx.map((j) => j + 1).join(", ")}: neutral {optInfo.pEach.map((v) => fmt(v, 4)).join(", ")}; selected{" "}
                {optInfo.selEach.map((v) => fmt(v, 4)).join(", ")}
              </Text>
            )}
          </Row>
          {res.warnings.length > 0 && (
            <Callout tone="warning" title="Numerical notes">
              {res.warnings.join(". ")}.
            </Callout>
          )}
        </Stack>
      ) : (
        <Callout tone="danger" title="No equilibrium for the current settings">
          {!pInfo.ok ? pInfo.error : !fitBuilt.ok ? fitBuilt.error : res?.error ?? "invalid input"}
        </Callout>
      )}

      {/* ---- population ---- */}
      <Card>
        <CardHeader>Population</CardHeader>
        <CardBody>
          <Grid columns={3} gap={24}>
            <Stack gap={8}>
              <Slider label="phenotypes P" value={P} min={2} max={201} step={1} onChange={changeP} display={`P = ${P}`} />
              <Row gap={6}>
                <Button variant="secondary" onClick={() => changeP(P - 1)}>
                  P − 1
                </Button>
                <Button variant="secondary" onClick={() => changeP(P + 1)}>
                  P + 1
                </Button>
                <NumField label="" value={P} onCommit={(v) => changeP(v)} width={70} />
              </Row>
            </Stack>
            <Stack gap={8}>
              <Slider label="population size N (weight W^(2N))" value={N} min={1} max={300} step={1} onChange={setN} display={`N = ${N}`} />
            </Stack>
            <Stack gap={8}>
              <Slider
                label="Dirichlet concentration θ (log scale)"
                value={Math.log10(theta)}
                min={-1.3}
                max={2}
                step={0.01}
                onChange={(t) => setTheta(Number((10 ** t).toPrecision(3)))}
                display={`θ = ${theta}`}
              />
              <NumField label="θ exactly" value={theta} onCommit={(v) => v > 0 && setTheta(v)} />
            </Stack>
          </Grid>
        </CardBody>
      </Card>

      <Grid columns="320px minmax(0, 1fr)" gap={20} align="start">
        <Stack gap={14}>
          <Card>
            <CardHeader>Neutral weights p_j</CardHeader>
            <CardBody>
              <Stack gap={10}>
                <PillGroup
                  options={pOptions}
                  value={pKind}
                  onChange={(v) => {
                    setPEdit(null);
                    setPEditMsg("");
                    if (v === "custom") toCustomP();
                    else setPKind(v);
                  }}
                />
                {(pKind === "gaussian" || pKind === "bimodal") && (
                  <>
                    <Slider label="centre (fraction of the class range)" value={pPrm.center} min={0} max={1} step={0.01} onChange={(v) => setPPrm({ ...pPrm, center: v })} display={fmt(pPrm.center, 2)} />
                    <Slider label="width" value={pPrm.width} min={0.02} max={0.6} step={0.01} onChange={(v) => setPPrm({ ...pPrm, width: v })} display={fmt(pPrm.width, 2)} />
                  </>
                )}
                {pKind === "bimodal" && (
                  <Slider label="separation of the two modes" value={pPrm.sep} min={0.05} max={1} step={0.01} onChange={(v) => setPPrm({ ...pPrm, sep: v })} display={fmt(pPrm.sep, 2)} />
                )}
                {(pKind === "skewpos" || pKind === "skewneg") && (
                  <Slider label="skew strength (beta-binomial b − a)" value={pPrm.skew} min={0.5} max={20} step={0.5} onChange={(v) => setPPrm({ ...pPrm, skew: v })} display={fmt(pPrm.skew, 1)} />
                )}
                {pInfo.ok && pInfo.note && (
                  <Text size="small" tone="tertiary">
                    {pInfo.note}
                  </Text>
                )}
                <Stack gap={4}>
                  <Text size="small" tone="secondary">
                    if a class has p_j = 0 exactly
                  </Text>
                  <PillGroup
                    options={[
                      { value: "reject", label: "stop, and keep every class" },
                      { value: "reduce", label: "remove those classes" },
                    ]}
                    value={zeroMode}
                    onChange={setZeroMode}
                  />
                  <Text size="small" tone="tertiary">
                    Stop leaves the zeros in the list and does not compute the equilibrium. Remove deletes only the classes whose weight is exactly 0 and computes on the rest. A tiny positive weight is kept either way.
                  </Text>
                  {pInfo.ok && pInfo.zeros.length > 0 && (
                    <Text size="small" tone="tertiary">
                      {pInfo.zeros.length} class(es) removed; the simplex has {P - pInfo.zeros.length} classes.
                    </Text>
                  )}
                </Stack>
                {pKind === "custom" && pCustom.length !== P && (
                  <Callout tone="warning" title={`custom p has ${pCustom.length} entries`}>
                    <Row gap={6} wrap>
                      <Button variant="secondary" onClick={() => setPCustom(interpolate(pCustom, P))}>
                        interpolate onto P = {P}
                      </Button>
                      <Button variant="secondary" onClick={() => changeP(pCustom.length)}>
                        set P = {pCustom.length}
                      </Button>
                    </Row>
                  </Callout>
                )}
                <Text size="small" tone="tertiary">
                  Drag a bar in panel 1 to change that weight. The exact list under the panel changes only when you press apply. Either one switches to the custom weights, which are then renormalized to sum to one.
                </Text>
                <TextArea value={pPaste} onChange={setPPaste} placeholder="paste weights, e.g. 1 2 3 2 1" rows={2} />
                <Button
                  variant="secondary"
                  onClick={() => {
                    const arr = parseArray(pPaste);
                    if (!arr) return setPasteMsg("could not read the p array");
                    if (arr.some((x) => x < 0)) return setPasteMsg("weights must be non-negative");
                    setPCustom(arr);
                    setPKind("custom");
                    changeP(arr.length);
                    setPasteMsg(`p set from ${arr.length} pasted values (P = ${arr.length})`);
                  }}
                >
                  apply pasted p
                </Button>
              </Stack>
            </CardBody>
          </Card>

        </Stack>
        <Stack gap={14}>
          {pInfo.p.length === P && (
            <Stack gap={4}>
              <Row justify="space-between" align="center">
                <Text size="small" tone="tertiary">
                  drag a bar to edit its weight
                </Text>
                <Row gap={6} align="center">
                  <Text size="small">log axis</Text>
                  <Toggle checked={pLogY} onChange={setPLogY} />
                </Row>
              </Row>
              <PhenotypePanel
                title="1 · Expected neutral phenotype frequencies p_j"
                z={z}
                bars={pInfo.p}
                barColor={neutralColor}
                barOpacity={0.55}
                yLog={pLogY}
                yLabel="p_j"
                selected={selected}
                onSelect={setSelected}
                onDrag={(j, v) => setPAt(j, v)}
                height={200}
              />
              <CollapsibleSection title="Exact weights p_j" count={pInfo.p.length}>
                <Stack gap={6}>
                  <Text size="small" tone="secondary">
                    One phenotype per line, numbered from 0: phenotype index, then its weight. Edit the list, then press apply. Nothing changes until then.
                  </Text>
                  <TextArea
                    value={pEdit ?? pInfo.p.map((x, j) => `${j}\t${x.toPrecision(16)}`).join("\n")}
                    onChange={(s) => {
                      setPEdit(s);
                      setPEditMsg("");
                    }}
                    rows={8}
                  />
                  <Row gap={8} align="center">
                    <Button variant="primary" onClick={applyEditedWeights}>
                      apply
                    </Button>
                    {pEditMsg && (
                      <Text size="small" tone="secondary">
                        {pEditMsg}
                      </Text>
                    )}
                  </Row>
                </Stack>
              </CollapsibleSection>
            </Stack>
          )}

        </Stack>
      </Grid>

      <Grid columns="320px minmax(0, 1fr)" gap={20} align="start">
        <Stack gap={14}>
          <Card>
            <CardHeader>Fitness values ω_j</CardHeader>
            <CardBody>
              <Stack gap={10}>
                <PillGroup
                  options={[
                    { value: "map", label: "A · phenotype–fitness map" },
                    { value: "dist", label: "B · distribution of values" },
                    { value: "custom", label: "custom vector" },
                  ]}
                  value={fitMode}
                  onChange={(v) => {
                    setWEdit(null);
                    setWEditMsg("");
                    if (v === "custom") toCustomW();
                    else setFitMode(v);
                  }}
                />
                {fitMode === "map" && (
                  <Stack gap={8}>
                    <Select value={mapKind} onChange={setMapKind} options={mapOptions} />
                    {mapKind === "gaussian" && (
                      <>
                        <Slider label="optimum, phenotype (#1's)" value={onesFromZ(mapPrm.zStar, P)} min={0} max={P - 1} step={0.01} onChange={(v) => setMapPrm({ ...mapPrm, zStar: zFromOnes(v, P) })} display={fmt(onesFromZ(mapPrm.zStar, P), 2)} />
                        <Slider label="width V_s (log scale)" value={Math.log10(mapPrm.vs)} min={-2.5} max={1} step={0.01} onChange={(t) => setMapPrm({ ...mapPrm, vs: Number((10 ** t).toPrecision(3)) })} display={`V_s = ${mapPrm.vs}`} />
                        <Row gap={6} wrap>
                          <Pill active={false} onClick={() => setMapPrm({ ...mapPrm, zStar: 0 })}>
                            middle, {(P - 1) / 2} ones
                          </Pill>
                          <Pill
                            active={false}
                            onClick={() => setMapPrm({ ...mapPrm, zStar: zFromOnes((P - 1) / 2 + (P % 2 === 1 ? 0.5 : 1), P) })}
                          >
                            {P % 2 === 1 ? "between classes" : "between the next classes"}
                          </Pill>
                        </Row>
                      </>
                    )}
                    {mapKind === "directional" && (
                      <Slider label="slope s in log ω = s z" value={mapPrm.slope} min={-5} max={5} step={0.05} onChange={(v) => setMapPrm({ ...mapPrm, slope: v })} display={fmt(mapPrm.slope, 2)} />
                    )}
                    {mapKind === "bimodal" && (
                      <>
                        <Slider label="peak 1, phenotype (#1's)" value={onesFromZ(mapPrm.z1, P)} min={0} max={P - 1} step={0.01} onChange={(v) => setMapPrm({ ...mapPrm, z1: zFromOnes(v, P) })} display={fmt(onesFromZ(mapPrm.z1, P), 2)} />
                        <Slider label="peak 2, phenotype (#1's)" value={onesFromZ(mapPrm.z2, P)} min={0} max={P - 1} step={0.01} onChange={(v) => setMapPrm({ ...mapPrm, z2: zFromOnes(v, P) })} display={fmt(onesFromZ(mapPrm.z2, P), 2)} />
                        <Slider label="height of peak 2, h₂" value={mapPrm.h2} min={0.05} max={1.5} step={0.01} onChange={(v) => setMapPrm({ ...mapPrm, h2: v })} display={fmt(mapPrm.h2, 2)} />
                        <Slider label="peak width V_s (log scale)" value={Math.log10(mapPrm.vs)} min={-2.5} max={1} step={0.01} onChange={(t) => setMapPrm({ ...mapPrm, vs: Number((10 ** t).toPrecision(3)) })} display={`V_s = ${mapPrm.vs}`} />
                      </>
                    )}
                    {mapKind === "valley" && (
                      <>
                        <Slider label="valley centre, phenotype (#1's)" value={onesFromZ(mapPrm.valleyZ0, P)} min={0} max={P - 1} step={0.01} onChange={(v) => setMapPrm({ ...mapPrm, valleyZ0: zFromOnes(v, P) })} display={fmt(onesFromZ(mapPrm.valleyZ0, P), 2)} />
                        <Slider label="valley width w" value={mapPrm.valleyW} min={0.05} max={3} step={0.01} onChange={(v) => setMapPrm({ ...mapPrm, valleyW: v })} display={fmt(mapPrm.valleyW, 2)} />
                        <Slider label="depth h (log units)" value={mapPrm.valleyDepth} min={0.05} max={10} step={0.05} onChange={(v) => setMapPrm({ ...mapPrm, valleyDepth: v })} display={fmt(mapPrm.valleyDepth, 2)} />
                      </>
                    )}
                    {mapKind === "needle" && (
                      <>
                        <Slider label="needle, phenotype (#1's)" value={mapPrm.needleIdx} min={0} max={P - 1} step={1} onChange={(v) => setMapPrm({ ...mapPrm, needleIdx: v })} display={`${Math.min(mapPrm.needleIdx, P - 1)} ones`} />
                        <Slider label="background fitness (log scale)" value={Math.log10(mapPrm.needleBg)} min={-12} max={0} step={0.05} onChange={(t) => setMapPrm({ ...mapPrm, needleBg: Number((10 ** t).toPrecision(3)) })} display={`${mapPrm.needleBg}`} />
                      </>
                    )}
                    {mapKind === "formula" && (
                      <>
                        <TextInput value={mapPrm.formula} onChange={(s) => setMapPrm({ ...mapPrm, formula: s })} />
                        <PillGroup
                          options={[
                            { value: "fitness", label: "formula gives ω" },
                            { value: "log", label: "formula gives log ω" },
                          ]}
                          value={mapPrm.formulaScale}
                          onChange={(v) => setMapPrm({ ...mapPrm, formulaScale: v as "fitness" | "log" })}
                        />
                        <Text size="small" tone="tertiary">
                          Variables z, j (0-based), P; constants pi, e; functions exp, log, sqrt, abs, sin, cos, tanh, min, max, pow; operators + − * / ^.
                        </Text>
                      </>
                    )}
                    {baseFit.ok && baseFit.note && (
                      <Text size="small" tone="tertiary">
                        {baseFit.note}
                      </Text>
                    )}
                  </Stack>
                )}
                {fitMode === "dist" && (
                  <Stack gap={8}>
                    <Select value={distPrm.family} onChange={(v) => setDistPrm({ ...distPrm, family: v })} options={famOptions} />
                    <PillGroup
                      options={[
                        { value: "log", label: "on log-fitness log ω" },
                        { value: "fitness", label: "on fitness ω" },
                      ]}
                      value={distPrm.scale}
                      onChange={(v) =>
                        setDistPrm(v === "log" ? { ...distPrm, scale: "log", mu: 0, sigma: 1 } : { ...distPrm, scale: "fitness", mu: 1, sigma: 0.2 })
                      }
                    />
                    <Row gap={8}>
                      <NumField label={distPrm.scale === "log" ? "mean of log ω" : "mean of ω"} value={distPrm.mu} onCommit={(v) => setDistPrm({ ...distPrm, mu: v })} />
                      <NumField label={distPrm.scale === "log" ? "sd of log ω" : "sd of ω"} value={distPrm.sigma} onCommit={(v) => v >= 0 && setDistPrm({ ...distPrm, sigma: v })} />
                    </Row>
                    {distPrm.family === "bimodal" && (
                      <Slider label="mode separation d (component sd √(1−d²))" value={distPrm.d} min={0.05} max={0.99} step={0.01} onChange={(v) => setDistPrm({ ...distPrm, d: v })} display={fmt(distPrm.d, 2)} />
                    )}
                    {distPrm.family === "twopoint" && (
                      <Slider label="fraction of classes at the upper value" value={distPrm.f} min={0.02} max={0.98} step={0.01} onChange={(v) => setDistPrm({ ...distPrm, f: v })} display={fmt(distPrm.f, 2)} />
                    )}
                    <PillGroup
                      options={[
                        { value: "quantiles", label: "quantiles (j+½)/P" },
                        { value: "random", label: "random draws" },
                      ]}
                      value={distPrm.sampling}
                      onChange={(v) => setDistPrm({ ...distPrm, sampling: v as "quantiles" | "random" })}
                    />
                    {distPrm.sampling === "random" && <NumField label="seed" value={distPrm.seed} onCommit={(v) => setDistPrm({ ...distPrm, seed: Math.round(v) })} />}
                    <Text size="small" tone="tertiary">
                      Every family is standardized to the stated mean and sd. Quantiles are assigned in increasing order of j before the arrangement step. On the log scale the mean is a common factor of ω and leaves D*, ⟨C⟩*, η unchanged.
                    </Text>
                  </Stack>
                )}
                {fitMode === "custom" && (
                  <Text size="small" tone="tertiary">
                    Drag the bars of panel 2 (log axis), or select a class and type its value.
                  </Text>
                )}
                {fitMode === "custom" && wCustom.length !== P && (
                  <Callout tone="warning" title={`custom fitness has ${wCustom.length} entries`}>
                    <Row gap={6} wrap>
                      <Button variant="secondary" onClick={() => setWCustom(interpolate(wCustom, P))}>
                        interpolate log ω onto P = {P}
                      </Button>
                      <Button variant="secondary" onClick={() => changeP(wCustom.length)}>
                        set P = {wCustom.length}
                      </Button>
                    </Row>
                  </Callout>
                )}
                <TextArea value={wPaste} onChange={setWPaste} placeholder="paste fitness values, e.g. 1 0.8 0.5 …" rows={2} />
                <Row gap={6} align="center">
                  <Select
                    value={wPasteScale}
                    onChange={setWPasteScale}
                    options={[
                      { value: "fitness", label: "values are ω" },
                      { value: "log", label: "values are log ω" },
                    ]}
                  />
                  <Button
                    variant="secondary"
                    onClick={() => {
                      const arr = parseArray(wPaste);
                      if (!arr) return setPasteMsg("could not read the fitness array");
                      if (wPasteScale === "fitness" && arr.some((x) => !(x > 0)))
                        return setPasteMsg("fitness values must be strictly positive; nothing was changed");
                      setWCustom(wPasteScale === "fitness" ? arr.map((x) => Math.log(x)) : arr);
                      setFitMode("custom");
                      setArrMode("none");
                      setLogVarOn(false);
                      setBeta(1);
                      setMaxNorm(false);
                      changeP(arr.length);
                      setPasteMsg(`fitness set from ${arr.length} pasted values (P = ${arr.length})`);
                    }}
                  >
                    apply
                  </Button>
                </Row>
                {pasteMsg && (
                  <Text size="small" tone="secondary">
                    {pasteMsg}
                  </Text>
                )}
              </Stack>
            </CardBody>
          </Card>
        </Stack>
        <Stack gap={14}>
          {omega && (
            <Stack gap={4}>
              <Row justify="space-between" align="center">
                <Text size="small" tone="tertiary">
                  drag a bar to edit its fitness
                </Text>
                <Row gap={6} align="center">
                  <Text size="small">log axis</Text>
                  <Toggle checked={wLogY} onChange={setWLogY} />
                </Row>
              </Row>
              <PhenotypePanel
                title={
                  fitMode === "dist"
                    ? "2 · Fitness values lined up by phenotype"
                    : fitMode === "custom"
                      ? "2 · Custom fitness of each phenotype"
                      : "2 · Phenotype–fitness map ω_j = ω(z_j)"
                }
                z={z}
                bars={omega}
                barColor={fitnessColor}
                barOpacity={0.7}
                yLog={wLogY}
                yLabel="fitness ω_j"
                selected={selected}
                onSelect={setSelected}
                onDrag={setWAt}
                height={200}
              />
              <CollapsibleSection title="Exact fitness values ω_j" count={omega.length}>
                <Stack gap={6}>
                  <Text size="small" tone="secondary">
                    One phenotype per line, numbered from 0: phenotype index, then its fitness ω. Edit the list, then press apply. Nothing changes until then. Values must be strictly positive.
                  </Text>
                  <TextArea
                    value={wEdit ?? omega.map((x, j) => `${j}\t${x.toPrecision(16)}`).join("\n")}
                    onChange={(s) => {
                      setWEdit(s);
                      setWEditMsg("");
                    }}
                    rows={8}
                  />
                  <Row gap={8} align="center">
                    <Button variant="primary" onClick={applyEditedFitness}>
                      apply
                    </Button>
                    {wEditMsg && (
                      <Text size="small" tone="secondary">
                        {wEditMsg}
                      </Text>
                    )}
                  </Row>
                </Stack>
              </CollapsibleSection>
            </Stack>
          )}

        </Stack>
      </Grid>

      <Grid columns="320px minmax(0, 1fr)" gap={20} align="start">
        <Stack gap={14}>
          <Card>
            <CardHeader>Arrangement and normalization of fitness</CardHeader>
            <CardBody>
              <Stack gap={10}>
                <Text size="small" tone="secondary">
                  arrangement among phenotypes (keeps the set of values)
                </Text>
                <Select value={arrMode} onChange={setArrMode} options={arrOptions} />
                {arrMode === "random" && <NumField label="permutation seed" value={arrSeed} onCommit={(v) => setArrSeed(Math.round(v))} />}
                <Divider />
                <Text size="small" tone="secondary">
                  normalization, applied in this order
                </Text>
                <Row justify="space-between" align="center">
                  <Text size="small">1. rescale log-fitness variance</Text>
                  <Toggle checked={logVarOn} onChange={setLogVarOn} />
                </Row>
                {logVarOn && (
                  <Row gap={8} align="end">
                    <NumField label="target Var(log ω)" value={logVarTarget} onCommit={(v) => v >= 0 && setLogVarTarget(v)} />
                    <Stack gap={2}>
                      <Text size="small" tone="secondary">
                        weights
                      </Text>
                      <PillGroup
                        options={[
                          { value: "u", label: "unweighted" },
                          { value: "p", label: "p-weighted" },
                        ]}
                        value={logVarWeighted ? "p" : "u"}
                        onChange={(v) => setLogVarWeighted(v === "p")}
                      />
                    </Stack>
                  </Row>
                )}
                <Slider label="2. selection strength β (ω ↦ ω^β)" value={beta} min={0} max={5} step={0.01} onChange={setBeta} display={`β = ${fmt(beta, 3)}`} />
                <NumField label="β exactly" value={beta} onCommit={(v) => v >= 0 && setBeta(v)} />
                <Row justify="space-between" align="center">
                  <Text size="small">3. maximum fitness = 1</Text>
                  <Toggle checked={maxNorm} onChange={setMaxNorm} />
                </Row>
                <Text size="small" tone="tertiary">
                  Step 3 only rescales ω; D*, ⟨C⟩*, η and E_ψ*[Y] are invariant to it. It changes E_ψ*[W] and log Z.
                </Text>
              </Stack>
            </CardBody>
          </Card>
        </Stack>
        <Stack gap={14}>
          {statValues && pInfo.ok && (
            <Stack gap={8}>
              <Row justify="space-between" align="center">
                <H3>Distribution of {scaleWord} across phenotypes</H3>
                <PillGroup
                  options={[
                    { value: "log", label: "log-fitness" },
                    { value: "fitness", label: "fitness" },
                  ]}
                  value={statsScale}
                  onChange={setStatsScale}
                />
              </Row>
              <Grid columns={2} gap={16}>
                <HistogramPanel
                  title={`3 · How many phenotypes have each level of ${scaleWord}?`}
                  subtitle="Each phenotype class counts equally (1/P) and is placed at its own fitness ω_j. This ignores p: it is the fitness landscape read as a list of values, with the phenotype axis forgotten. Rearranging classes or changing p leaves it unchanged."
                  values={statValues}
                  weights={Array(P).fill(1 / P)}
                  atoms={false}
                  xLabel={scaleWord}
                  yLabel="fraction of classes"
                />
                <HistogramPanel
                  title={`4 · Under neutrality, how much of the population sits at each ${scaleWord} level?`}
                  subtitle="Each class contributes its neutral weight p_j, placed at its fitness ω_j. The weights p_j themselves never change when fitness changes; moving the optimum moves which fitness level each weight lands on. The equilibrium depends on (p, ω) only through this picture."
                  values={statValues}
                  weights={pInfo.p}
                  atoms
                  xLabel={scaleWord}
                  yLabel="neutral weight"
                />
              </Grid>
              <Table
                headers={[`statistic of ${scaleWord}`, "unweighted (1/P)", "neutral-weighted (p_j)"]}
                rows={[
                  ["mean", fmt(momentsU?.mean, 4), fmt(momentsW?.mean, 4)],
                  ["variance", fmt(momentsU?.variance, 4), fmt(momentsW?.variance, 4)],
                  ["skewness", fmt(momentsU?.skewness, 4), fmt(momentsW?.skewness, 4)],
                  ["excess kurtosis", fmt(momentsU?.exKurtosis, 4), fmt(momentsW?.exKurtosis, 4)],
                ]}
                columnAlign={["left", "right", "right"]}
              />
              <Text size="small" tone="tertiary">
                Panel 4 stems are the exact atoms of μ = θ Σ_j p_j δ_ω_j, with classes of identical fitness merged. The equilibrium observables depend on (p, ω) only through μ; with uniform p this is the unweighted distribution of panel 3.
              </Text>
            </Stack>
          )}

        </Stack>
      </Grid>

      <Grid columns="320px minmax(0, 1fr)" gap={20} align="start">
        <Stack gap={14}>
          {selected !== null && selected < P && pInfo.ok && logOmega && (
            <Card>
              <CardHeader>Phenotype {selected}</CardHeader>
              <CardBody>
                <Stack gap={8}>
                  <Text size="small" tone="secondary">
                    phenotype (#1's) = {selected}, p = {fmt(pInfo.p[selected], 5)}, ω = {fmt(Math.exp(logOmega[selected]), 5)}, log ω = {fmt(logOmega[selected], 4)}
                    {eq && eq.res.ok ? `, E_ψ*[Y] = ${fmt(eq.selFull[selected], 5)}` : ""}
                  </Text>
                  {pKind === "custom" ? (
                    <NumField label="raw weight (before renormalizing)" value={pCustom[selected] ?? 0} onCommit={(v) => setPAt(selected, v)} width={160} />
                  ) : (
                    <Button variant="ghost" onClick={toCustomP}>
                      edit p: copy to custom
                    </Button>
                  )}
                  {fitMode === "custom" ? (
                    <NumField label="ω (strictly positive)" value={Number(Math.exp(wCustom[selected] ?? 0).toPrecision(8))} onCommit={(v) => setWAt(selected, v)} width={160} />
                  ) : (
                    <Button variant="ghost" onClick={toCustomW}>
                      edit ω: copy current vector to custom
                    </Button>
                  )}
                </Stack>
              </CardBody>
            </Card>
          )}
        </Stack>
        <Stack gap={14}>
          {eq && eq.res.ok && pInfo.ok && omega && (
            <>
              <PhenotypePanel
                title="5 · Selected expected phenotype frequencies E_ψ*[Y_j]"
                z={z}
                bars={eq.selFull}
                barColor={selectedColor}
                barOpacity={0.75}
                yLabel="E_ψ*[Y_j]"
                selected={selected}
                onSelect={setSelected}
                height={200}
              />
              <Stack gap={4}>
                <Row justify="space-between" align="start">
                  <Stack gap={4}>
                    <Row gap={8} align="center">
                      <svg width={18} height={12} style={{ display: "block" }}>
                        <rect width={18} height={12} fill={neutralColor} opacity={0.7} />
                      </svg>
                      <Text size="small">Grey bars: expected phenotype distribution under neutrality, p_j.</Text>
                    </Row>
                    <Row gap={8} align="center">
                      <svg width={18} height={12} style={{ display: "block" }}>
                        <line x1={9} x2={9} y1={12} y2={1} stroke={selectedColor} strokeWidth={2} />
                        <circle cx={9} cy={2} r={2.2} fill={selectedColor} />
                      </svg>
                      <Text size="small">Blue stems: expected phenotype distribution under selection, E_ψ*[Y_j].</Text>
                    </Row>
                    <Row gap={8} align="center">
                      <svg width={18} height={12} style={{ display: "block" }}>
                        <line x1={0} x2={18} y1={6} y2={6} stroke={fitnessColor} strokeWidth={2} strokeDasharray="4 3" />
                      </svg>
                      <Text size="small">Dashed line: fitness ω_j of each phenotype, on the right axis.</Text>
                    </Row>
                  </Stack>
                  <Row gap={6} align="center">
                    <Text size="small">log axis</Text>
                    <Toggle checked={overlayLogY} onChange={setOverlayLogY} />
                  </Row>
                </Row>
                <PhenotypePanel
                  title="6 · Expected phenotype distribution under neutrality and under selection"
                  z={z}
                  bars={pInfo.p}
                  barColor={neutralColor}
                  barOpacity={0.4}
                  stems={eq.selFull}
                  stemColor={selectedColor}
                  yLog={overlayLogY}
                  yLabel="frequency"
                  right={{ values: omega, log: wLogY, label: "fitness ω", color: fitnessColor }}
                  selected={selected}
                  onSelect={setSelected}
                  height={260}
                />
              </Stack>
            </>
          )}
        </Stack>
      </Grid>


      {/* ---- diagnostics ---- */}
      {res && res.ok && (
        <Card>
          <CardHeader trailing={<Button variant="secondary" onClick={runFrullani}>run independent check</Button>}>Numerical method and diagnostics</CardHeader>
          <CardBody>
            <Stack gap={10}>
              <Text size="small" tone="secondary">
                Exact neutral moments E[Ŵ^s] (ω scaled to max 1) from a recurrence with only positive terms; E_ψ*[Y_j] and the cost numerator from positive Horner sums. E_ψ*[ln W] = ∂_s ln Z_s at s = 2N by an order-{res.fdOrder} central difference, accepted only when 2N ≥ 12, it agrees with order {res.fdAltOrder || "—"} to 1e-11 and it lies in the exact convexity bracket. Otherwise E_ψ*[ln W] comes from the Frullani integral of the Gamma representation (trapezoid in ln t, step 0.1, error from comparison with step 0.2).
              </Text>
              <Text size="small" weight="semibold">
                {res.lnWMethod === "frullani"
                  ? `This configuration uses the Frullani integral (${res.frullaniNodes} nodes): the central difference was not certified.`
                  : res.lnWMethod === "exact"
                    ? "Constant fitness: every quantity is exact."
                    : "This configuration uses the central difference."}
              </Text>
              <Table
                headers={["diagnostic", "value"]}
                rows={[
                  ["2N", String(res.m)],
                  ["classes in the simplex", `${res.P}${pInfo.ok && pInfo.zeros.length ? ` (${pInfo.zeros.length} dropped)` : ""}`],
                  ["E_ψ*[ln W]", `${fmt(res.eLogW, 10)} ± ${fmt(res.lnWErr, 2)}`],
                  [`central difference: |order ${res.fdOrder} − order ${res.fdAltOrder}|`, fmt(res.fdTrunc, 2)],
                  ["convexity bracket ln(Z_m/Z_{m−1}) … ln(Z_{m+1}/Z_m)", `${fmt(res.bracketLo, 8)} … ${fmt(res.bracketHi, 8)} ${res.inBracket ? "(inside)" : "(OUTSIDE)"}`],
                  ["|Σ_j E_ψ*[Y_j] − 1|", fmt(res.selSumErr, 2)],
                  ["D* relative to its two terms (cancellation)", fmt(res.cancelD, 3)],
                  ["⟨C⟩* relative to its two terms (cancellation)", fmt(res.cancelC, 3)],
                  ["error estimate on D* (bits)", fmt(res.dErr, 2)],
                  ["error estimate on ⟨C⟩* (bits)", fmt(res.cErr, 2)],
                  ["error estimate on η", res.etaErr === null ? "—" : fmt(res.etaErr, 2)],
                  [
                    "independent check: Frullani E_ψ*[ln W]",
                    frullani && frullani.key === configKey
                      ? frullani.error
                        ? frullani.error
                        : `${fmt(frullani.fine, 10)}  (|step 0.05 − solver| = ${fmt(Math.abs(frullani.fine - res.eLogW), 2)}, step 0.1 vs 0.05: ${fmt(Math.abs(frullani.fine - frullani.coarse), 2)}, ${frullani.nodes} nodes)`
                      : "not run for this configuration",
                  ],
                ]}
                columnAlign={["left", "right"]}
              />
              <Text size="small" tone="tertiary">
                Limits: float64 throughout. Refuses when E[W^(2N)] underflows (D* beyond about 1000 bits). At very weak selection ⟨C⟩* is a small difference of two terms; the cancellation ratio above shows how many digits remain. The Python harness fitness_distribution_validate.py checks this solver against the project solver and quadrature.
              </Text>
            </Stack>
          </CardBody>
        </Card>
      )}

      {/* ---- skewness study ---- */}
      <Divider />
      <SkewnessSection />

      {/* ---- free fitness and architecture competition ---- */}
      <Divider />
      <FreeFitnessSection />

      {/* ---- experiments ---- */}
      <Divider />
      <Stack gap={10}>
        <H2>Compare experiments</H2>
        <Row gap={8} align="end" wrap>
          <Stack gap={2} style={{ width: 240 }}>
            <Text size="small" tone="secondary">
              name for the current configuration
            </Text>
            <TextInput value={saveName} onChange={setSaveName} placeholder={`config ${saved.length + 1}`} />
          </Stack>
          <Button onClick={saveCurrent} disabled={!res || !res.ok}>
            save current
          </Button>
          {saved.length > 0 && (
            <Button variant="ghost" onClick={() => (setSaved([]), setRefId(null))}>
              clear all
            </Button>
          )}
        </Row>
        {saved.length > 0 && (
          <>
            <Table
              headers={["", "name", "P", "N", "θ", "D* (bits)", "Δ vs ref", "⟨C⟩* (bits)", "Δ vs ref", "η", "Δ vs ref", "E_ψ*[W]", "p_opt", "E[Y_opt]", ""]}
              rows={saved.map((c) => [
                <Pill key="r" active={c.id === refId} onClick={() => setRefId(c.id)}>
                  {c.id === refId ? "reference" : "set ref"}
                </Pill>,
                c.name,
                String(c.P),
                String(c.N),
                String(c.theta),
                fmt(c.results.D_bits, 4),
                refDelta("D_bits", c),
                fmt(c.results.cost_bits, 5),
                refDelta("cost_bits", c),
                c.results.eta === null ? "undefined" : fmt(c.results.eta, 4),
                refDelta("eta", c),
                fmt(c.results.mean_W, 4),
                fmt(c.results.p_opt_combined, 4),
                fmt(c.results.sel_opt_combined, 4),
                <Row key="a" gap={4}>
                  <Button variant="ghost" onClick={() => loadSaved(c)}>
                    load
                  </Button>
                  <Button variant="ghost" onClick={() => (setSaved(saved.filter((s) => s.id !== c.id)), refId === c.id && setRefId(null))}>
                    remove
                  </Button>
                </Row>,
              ])}
              columnAlign={["left", "left", "right", "right", "right", "right", "right", "right", "right", "right", "right", "right", "right", "right", "left"]}
              striped
            />
            <Grid columns={3} gap={16}>
              <Stack gap={4}>
                <Text size="small" weight="semibold">
                  Maintenance efficiency η
                </Text>
                <BarChart categories={saved.map((c) => c.name)} series={[{ name: "η", data: saved.map((c) => c.results.eta ?? 0), tone: "success" }]} height={200} />
              </Stack>
              <Stack gap={4}>
                <Text size="small" weight="semibold">
                  Information D* (bits)
                </Text>
                <BarChart categories={saved.map((c) => c.name)} series={[{ name: "D* (bits)", data: saved.map((c) => c.results.D_bits), tone: "info" }]} height={200} />
              </Stack>
              <Stack gap={4}>
                <Text size="small" weight="semibold">
                  Selection cost ⟨C⟩* (bits per generation)
                </Text>
                <BarChart categories={saved.map((c) => c.name)} series={[{ name: "⟨C⟩* (bits)", data: saved.map((c) => c.results.cost_bits), tone: "neutral" }]} height={200} />
              </Stack>
            </Grid>
            <Text size="small" tone="tertiary">
              Each saved entry stores the full p and ω vectors, P, N, θ, the construction settings and every computed observable. “load” restores it as custom vectors. Undefined η is drawn as 0 in the bar chart and listed as undefined in the table.
            </Text>
          </>
        )}
        <Card>
          <CardHeader
            trailing={
              <PillGroup
                options={[
                  { value: "json", label: "JSON (complete)" },
                  { value: "csv", label: "CSV (summary)" },
                ]}
                value={exportKind}
                onChange={setExportKind}
              />
            }
          >
            Export current and saved configurations
          </CardHeader>
          <CardBody>
            <TextArea value={exportText} onChange={() => undefined} rows={8} />
            <Text size="small" tone="tertiary">
              Select all in the box and copy.
            </Text>
          </CardBody>
        </Card>
      </Stack>
    </Stack>
  );
}
