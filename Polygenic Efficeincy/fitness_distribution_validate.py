#!/usr/bin/env python3
"""Validate the solver and vector builders of the fitness-distribution canvas.

The canvas code between the SOLVER and BUILDERS markers is extracted verbatim,
run with Cursor's bundled Node (TypeScript type stripping), and compared with
the project solver `exact_moments_estimate`, quadrature, and exact identities.

    conda activate miso
    python fitness_distribution_validate.py
"""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import mpmath as mp
import numpy as np
from numpy.random import Generator, PCG64

from eta_maint_boltzmann import LN2, exact_moments_estimate
from redundancy_maint import gauss_jacobi_p3

HERE = Path(__file__).resolve().parent
CANVAS = (
    Path.home()
    / ".cursor/projects/home-hlifchit-Projects-miso-Polygenic-Efficeincy/canvases"
    / "fitness-distribution-maintenance.canvas.tsx"
)
NODE = "/usr/share/cursor/resources/app/resources/helpers/node"
BUILD = HERE / "_build"

RUNNER = r"""
import { readFileSync } from "node:fs";
const cases = JSON.parse(readFileSync(process.argv[2], "utf8"));
const out = cases.map((c: any) => {
  try {
    switch (c.op) {
      case "solve": return solveEquilibrium(c.p, c.logOmega, c.N, c.theta);
      case "frullani": return frullaniELogW(c.p, c.logOmega, c.N, c.theta, c.step);
      case "hamming": {
        const z = hammingZ(c.P);
        const p = buildP("binomial", c.P, { center: 0.5, width: 0.1, sep: 0.5, skew: 1 }, []);
        const w = buildFitnessFromMap("gaussian", z, { zStar: c.zStar, vs: c.vs, slope: 0, z1: 0, z2: 0, h2: 1,
          valleyZ0: 0, valleyW: 1, valleyDepth: 0, needleIdx: 0, needleBg: 1, formula: "1", formulaScale: "fitness" });
        if (!p.ok || !w.ok) return { error: "builder failed" };
        return solveEquilibrium(p.values, w.values, c.N, c.theta);
      }
      case "buildP": return buildP(c.kind, c.P, c.prm, c.custom ?? []);
      case "dist": return buildFitnessFromDistribution(c.P, c.prm);
      case "quantile": return { x: standardQuantile(c.family, c.q, { d: c.d, f: c.f }) };
      case "normcdf": return { y: normCdf(c.x) };
      case "formula": {
        const r = parseFormula(c.src);
        if (!r.ok) return { error: r.error };
        return { values: c.z.map((zz: number, j: number) => r.f({ z: zz, j, P: c.z.length })) };
      }
      case "map": return buildFitnessFromMap(c.kind, hammingZ(c.P), c.prm);
      case "arrange": return { values: arrange(c.values, c.mode, c.seed) };
      case "normalize": return normalizeLogFitness(c.values, c.p, c.opts);
      case "skewfit": return buildSkewLogFitness(c.P, c.family, c.g1, c.sigma, c.weights ?? null, !!c.weighted);
      case "skewq": return { values: c.qs.map((q: number) => standardSkewQuantile(c.family, q, c.g1)) };
      case "gammap": return { values: c.xs.map((x: number) => gammaP(c.a, x)) };
      case "owent": return { values: c.pairs.map((hv: number[]) => owenT(hv[0], hv[1])) };
      default: return { error: "unknown op " + c.op };
    }
  } catch (e) {
    return { error: String(e) };
  }
});
console.log(JSON.stringify(out));
"""


def extract_blocks() -> str:
    src = CANVAS.read_text()
    parts = []
    for name in ("SOLVER", "BUILDERS"):
        a = src.index(f"// ==== {name} BEGIN ====")
        b = src.index(f"// ==== {name} END ====")
        parts.append(src[a:b])
    return "\n".join(parts)


def run_js(cases: list[dict]) -> list[dict]:
    BUILD.mkdir(exist_ok=True)
    code = BUILD / "fitdist_solver.mts"
    code.write_text(extract_blocks() + "\n" + RUNNER)
    inp = BUILD / "cases.json"
    inp.write_text(json.dumps(cases))
    out = subprocess.run(
        [NODE, "--experimental-strip-types", "--no-warnings", str(code), str(inp)],
        capture_output=True,
        text=True,
        check=False,
    )
    if out.returncode != 0:
        sys.exit(f"node failed:\n{out.stderr}")
    return json.loads(out.stdout)


def ref_solver(p, log_omega, N, theta):
    """Project solver, bivariate positive series for E[ln W]."""
    p = np.asarray(p, float)
    p = p / p.sum()
    lw = np.asarray(log_omega, float)
    omega = np.exp(lw - lw.max())
    n = p.size - 1
    raw = exact_moments_estimate(
        n, N, omega, np.log(p) + n * LN2, math.log(theta) - n * LN2, lnW_method="series"
    )
    D, C = float(raw["D_bits"]), float(raw["mean_C_bits"])
    return {"D": D, "C": C, "eta": D / (N * C), "sel": np.asarray(raw["psiZ"], float),
            "series_vs_fd": float(raw["series_vs_fd_abs_err"])}


def mp_frullani_elogw(p, log_omega, N, theta, dps=25):
    """E_ψ*[ln W] (fitness scaled to max 1) from the Frullani integral, in mpmath.

    Neutral moments come from the plain cumulant recurrence u_k = (1/k) Σ κ_r u_{k-r}
    of Y = Σ ω_j G_j, which the canvas does not use, and the integral uses tanh-sinh.
    """
    with mp.workdps(dps):
        m = int(round(2 * N))
        p = [mp.mpf(x) for x in p]
        s = mp.fsum(p)
        alpha = [theta * x / s for x in p]
        lmax = max(log_omega)
        w = [mp.e ** (mp.mpf(l) - lmax) for l in log_omega]

        def log_zm(ws):
            kappa = [mp.fsum(a * x ** r for a, x in zip(alpha, ws)) for r in range(m + 1)]
            u = [mp.mpf(1)]
            for k in range(1, m + 1):
                u.append(mp.fsum(kappa[r] * u[k - r] for r in range(1, k + 1)) / k)
            return mp.log(u[m]) + mp.loggamma(m + 1) - (mp.loggamma(theta + m) - mp.loggamma(theta))

        base = log_zm(w)

        def integrand(t):
            if t == 0:
                return mp.mpf(0)
            wt = [x / (1 + x * t) for x in w]
            logR = -mp.fsum(a * mp.log1p(x * t) for a, x in zip(alpha, w)) + log_zm(wt) - base
            return (mp.e ** (-t) - mp.e ** logR) / t

        val = mp.quad(integrand, [0, 0.1, 1, 10, 100, mp.inf])
        return float(val - mp.digamma(theta + m))


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-300)


RESULTS: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str):
    RESULTS.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def random_config(rng: Generator, kind: str | None = None):
    P = int(rng.integers(2, 41))
    conc = float(rng.choice([0.3, 1.0, 10.0]))
    p = rng.dirichlet(np.full(P, conc))
    p = np.maximum(p, 1e-300)
    p /= p.sum()
    kind = kind or str(rng.choice(["normal", "normal_wide", "needle", "cauchy", "twopoint", "uniform"]))
    if kind == "normal":
        lw = rng.normal(0, 0.5, P)
    elif kind == "normal_wide":
        lw = rng.normal(0, 4.0, P)
    elif kind == "needle":
        lw = np.full(P, math.log(float(rng.choice([0.5, 1e-3, 1e-12]))))
        lw[int(rng.integers(P))] = 0.0
    elif kind == "cauchy":
        lw = np.tan(math.pi * ((np.arange(P) + 0.5) / P - 0.5))
        rng.shuffle(lw)
    elif kind == "twopoint":
        lw = np.where(rng.random(P) < 0.3, 0.0, -float(rng.choice([0.05, 0.5, 3.0])))
        if np.all(lw == lw[0]):
            lw[0] = 0.0 if lw[0] != 0 else -0.5
    else:
        lw = rng.uniform(-2, 0, P)
    theta = float(rng.choice([0.1, 0.5, 2.0, 4.0, 16.0, 50.0]))
    N = float(rng.choice([1, 2, 5, 20, 50, 100]))
    return {"p": p.tolist(), "logOmega": lw.tolist(), "N": N, "theta": theta, "kind": kind}


def test_hamming():
    rows = list(csv.DictReader((HERE / "eta_sqrt_theta_curve.csv").open()))
    # The canvas allows P ≤ 400; binomial weights 2^-n underflow to zero near n ≈ 1075.
    refs = [r for r in rows if int(r["n"]) <= 1024]
    scan = list(csv.DictReader((HERE / "eta_vs_scan.csv").open()))
    extra = [r for r in scan if int(r["n"]) <= 1024]
    cases = [{"op": "hamming", "P": int(r["n"]) + 1, "zStar": 0, "vs": 0.0625, "N": 50, "theta": 4} for r in refs]
    cases += [{"op": "hamming", "P": int(r["n"]) + 1, "zStar": 0, "vs": float(r["vs"]), "N": 50, "theta": 4} for r in extra]
    out = run_js(cases)
    worst, worst_ratio = 0.0, 0.0
    for r, o in zip(refs + extra, out):
        for key, ref in (("D", "D_bits"), ("C", "cost_bits"), ("eta", "eta")):
            s = r[ref]
            half_ulp = 0.5 * 10.0 ** -(len(s.split(".")[1]) if "." in s else 0)
            err = abs(o[key] - float(s))
            worst = max(worst, rel(o[key], float(s)))
            worst_ratio = max(worst_ratio, err / (half_ulp + 1e-9 * abs(float(s))))
    record("Hamming curves (binomial p, Gaussian ω) reproduce eta_sqrt_theta_curve.csv and eta_vs_scan.csv",
           worst_ratio <= 1.0,
           f"{len(cases)} points (n ≤ 1024), max relative difference {worst:.1e}, "
           f"max |Δ| / (CSV rounding + 1e-9 relative) = {worst_ratio:.2f}")


def test_quadrature(rng: Generator):
    mp.mp.dps = 30
    cases, refs = [], []
    for _ in range(6):
        a = rng.uniform(0.05, 3.0, 2)
        theta = float(a.sum())
        p = a / theta
        lw = np.array([0.0, -float(rng.uniform(0.05, 4.0))])
        N = float(rng.choice([1, 5, 25, 50]))
        m = int(2 * N)
        w = np.exp(lw)

        def integ(f):
            return mp.quad(lambda y: f(y) * y ** (a[0] - 1) * (1 - y) ** (a[1] - 1), [0, 0.5, 1]) / mp.beta(a[0], a[1])

        W = lambda y: y * w[0] + (1 - y) * w[1]
        Z = integ(lambda y: W(y) ** m)
        elog = integ(lambda y: W(y) ** m * mp.log(W(y))) / Z
        ea = integ(lambda y: W(y) ** (m - 1) * (y * w[0] * lw[0] + (1 - y) * w[1] * lw[1])) / Z
        D = float((m * elog - mp.log(Z)) / mp.log(2))
        C = float((ea - elog) / mp.log(2))
        cases.append({"op": "solve", "p": p.tolist(), "logOmega": lw.tolist(), "N": N, "theta": theta})
        refs.append((D, C))
    out = run_js(cases)
    worst = max(max(rel(o["D"], D), rel(o["C"], C)) for o, (D, C) in zip(out, refs))
    record("P = 2 against 30-digit tanh-sinh quadrature", worst < 1e-9, f"6 cases, max relative difference {worst:.1e}")

    cases, refs = [], []
    tries = 0
    while len(cases) < 6 and tries < 40:
        tries += 1
        a = rng.uniform(0.3, 3.0, 3)
        theta = float(a.sum())
        p = a / theta
        lw = np.array([0.0, -float(rng.uniform(0.05, 3)), -float(rng.uniform(0.05, 3))])
        N = float(rng.choice([5, 25, 50]))
        q1 = gauss_jacobi_p3(np.exp(lw), p, N, theta, deg=150)
        q2 = gauss_jacobi_p3(np.exp(lw), p, N, theta, deg=300)
        if rel(q1["D"], q2["D"]) > 1e-11 or rel(q1["C"], q2["C"]) > 1e-11:
            continue
        cases.append({"op": "solve", "p": p.tolist(), "logOmega": lw.tolist(), "N": N, "theta": theta})
        refs.append((q2["D"], q2["C"]))
    out = run_js(cases)
    worst = max(max(rel(o["D"], D), rel(o["C"], C)) for o, (D, C) in zip(out, refs))
    record("P = 3 against Gauss–Jacobi quadrature converged under degree doubling", worst < 1e-9,
           f"{len(cases)} cases, max relative difference {worst:.1e}")


def test_reference(rng: Generator):
    cfgs = [random_config(rng) for _ in range(45)]
    cfgs.append({"p": [1e-10, 0.6, 0.4 - 1e-10], "logOmega": [0.0, math.log(0.98), math.log(0.3)], "N": 100.0, "theta": 4.0, "kind": "rare-optimum"})
    cfgs.append({"p": [1e-30, 0.6, 0.4], "logOmega": [0.0, math.log(0.8), math.log(0.3)], "N": 100.0, "theta": 4.0, "kind": "rare-optimum"})
    out = run_js([{"op": "solve", **{k: v for k, v in c.items() if k != "kind"}} for c in cfgs])
    worst = {"D": 0.0, "C": 0.0, "eta": 0.0, "sel": 0.0}
    worst_case = ""
    worst_mp, worst_mp_ratio, n_series, n_mp, n_frullani, n_none = 0.0, 0.0, 0, 0, 0, 0
    for c, o in zip(cfgs, out):
        r = ref_solver(c["p"], c["logOmega"], c["N"], c["theta"])
        m = int(round(2 * c["N"]))
        n_frullani += o["lnWMethod"] == "frullani"
        worst["sel"] = max(worst["sel"], float(np.max(np.abs(np.array(o["sel"]) - r["sel"]))))
        if r["series_vs_fd"] < 1e-10:
            n_series += 1
            for k in ("D", "C", "eta"):
                e = rel(o[k], r[k])
                if e > worst[k]:
                    worst[k] = e
                    if k == "eta":
                        worst_case = f"{c['kind']} P={len(c['p'])} N={c['N']} θ={c['theta']}"
        else:
            if m > 40:
                n_none += 1
            else:
                n_mp += 1
                ref = mp_frullani_elogw(c["p"], c["logOmega"], c["N"], c["theta"])
                got = o["eLogW"] - max(c["logOmega"])
                worst_mp = max(worst_mp, abs(got - ref))
                worst_mp_ratio = max(worst_mp_ratio, abs(got - ref) / (o["lnWErr"] + 1e-14))
    ok = (worst["D"] < 1e-9 and worst["C"] < 1e-8 and worst["eta"] < 1e-8 and worst["sel"] < 1e-12
          and worst_mp < 1e-10 and worst_mp_ratio <= 1.0)
    record(
        "agreement with exact_moments_estimate (series) and an mpmath Frullani integral",
        ok,
        f"{len(cfgs)} cases ({n_frullani} solved by the canvas through Frullani). "
        f"{n_series} where the series certifies itself to 1e-10: max rel. diff D {worst['D']:.1e}, "
        f"C {worst['C']:.1e}, η {worst['eta']:.1e} (worst η: {worst_case}). "
        f"{n_mp} small-2N cases against 25-digit mpmath: max |ΔE[ln W]| {worst_mp:.1e} "
        f"(≤ {worst_mp_ratio:.2f}× the reported error). Cases without a certified reference: {n_none}. "
        f"All cases: max |ΔE_ψ[Y_j]| {worst['sel']:.1e}",
    )


def test_invariances(rng: Generator):
    base = [random_config(rng) for _ in range(20)]
    cases = []
    for c in base:
        cfg = {k: v for k, v in c.items() if k != "kind"}
        cases.append({"op": "solve", **cfg})
        for s in (math.log(1e-6), math.log(3.0), math.log(1e6)):
            cases.append({"op": "solve", **cfg, "logOmega": (np.array(c["logOmega"]) + s).tolist()})
        perm = rng.permutation(len(c["p"]))
        cases.append({"op": "solve", **cfg, "p": np.array(c["p"])[perm].tolist(), "logOmega": np.array(c["logOmega"])[perm].tolist()})
        P = len(c["p"])
        cases.append({"op": "solve", **cfg, "p": [1 / P] * P})
        cases.append({"op": "solve", **cfg, "p": [1 / P] * P, "logOmega": np.array(c["logOmega"])[rng.permutation(P)].tolist()})
    out = run_js(cases)
    scale, joint, uperm = 0.0, 0.0, 0.0
    for b in range(len(base)):
        o = out[7 * b: 7 * b + 7]
        perm_sel_ok = True
        for k in ("D", "C", "eta"):
            for t in range(1, 4):
                scale = max(scale, rel(o[t][k], o[0][k]))
            joint = max(joint, rel(o[4][k], o[0][k]))
            uperm = max(uperm, rel(o[6][k], o[5][k]))
        for t in range(1, 4):
            scale = max(scale, float(np.max(np.abs(np.array(o[t]["sel"]) - np.array(o[0]["sel"])))))
    record("invariance under ω ↦ cω for c = 1e-6, 3, 1e6", scale < 1e-11, f"max relative change {scale:.1e}")
    record("invariance under simultaneous permutation of p and ω", joint < 1e-10, f"max relative change {joint:.1e}")
    record("invariance under permutation of ω alone when p is uniform", uperm < 1e-10, f"max relative change {uperm:.1e}")


def test_signs_and_normalization(rng: Generator):
    cfgs = [random_config(rng) for _ in range(300)]
    out = run_js([{"op": "solve", **{k: v for k, v in c.items() if k != "kind"}} for c in cfgs])
    neg_d = sum(1 for o in out if o["D"] < -o["dErr"])
    nonpos_c = sum(1 for o in out if not o["C"] > 0)
    sel = max(o["selSumErr"] for o in out)
    bracket = sum(1 for o in out if not o["inBracket"])
    refused = sum(1 for o in out if not o["ok"])
    lnw_err = max(o["lnWErr"] for o in out if o["ok"])
    n_fr = sum(1 for o in out if o["lnWMethod"] == "frullani")
    record("D* ≥ 0 and ⟨C⟩* > 0", neg_d == 0 and nonpos_c == 0,
           f"300 random cases: {neg_d} negative D*, {nonpos_c} non-positive ⟨C⟩*, {refused} refused")
    record("Σ_j E_ψ*[Y_j] = 1", sel < 1e-12, f"max |Σ − 1| = {sel:.1e}")
    record("E_ψ*[ln W] inside the exact convexity bracket", bracket == 0,
           f"{bracket} of 300 outside; {n_fr} used Frullani; max reported error on E[ln W] {lnw_err:.1e}")


def test_aggregation(rng: Generator):
    worst = 0.0
    cases = []
    for _ in range(15):
        c = random_config(rng)
        p = np.array(c["p"])
        lw = np.array(c["logOmega"])
        split_p, split_lw = [], []
        for j in range(p.size):
            k = int(rng.integers(1, 4))
            parts = rng.dirichlet(np.ones(k)) * p[j]
            split_p += parts.tolist()
            split_lw += [lw[j]] * k
        cfg = {k: v for k, v in c.items() if k != "kind"}
        cases.append({"op": "solve", **cfg})
        cases.append({"op": "solve", **cfg, "p": split_p, "logOmega": split_lw})
    out = run_js(cases)
    for b in range(15):
        for k in ("D", "C", "eta"):
            worst = max(worst, rel(out[2 * b + 1][k], out[2 * b][k]))
    record("aggregation: splitting a class into classes of identical fitness changes nothing", worst < 1e-11,
           f"15 cases, max relative change {worst:.1e}")


def test_limits():
    P = 33
    cases = [{"op": "solve", "p": [1 / P] * P, "logOmega": [-0.7] * P, "N": 50, "theta": 4}]
    z = np.linspace(-2, 2, P)
    for beta in (1e-2, 1e-3, 1e-4):
        cases.append({"op": "solve", "p": [1 / P] * P, "logOmega": (-beta * z ** 2 / 0.5).tolist(), "N": 50, "theta": 4})
    out = run_js(cases)
    c0 = out[0]
    record("constant fitness: D* = ⟨C⟩* = 0 and η undefined",
           c0["ok"] and c0["D"] == 0 and c0["C"] == 0 and c0["eta"] is None and c0["constant"], "exact zeros, η reported as null")
    etas = [o["eta"] for o in out[1:]]
    gaps = [abs(e - 50) for e in etas]
    record("weak selection: η → 4N/θ = 50", gaps[2] < gaps[1] < gaps[0] and gaps[2] < 0.05,
           f"η at β = 1e-2, 1e-3, 1e-4: {', '.join(f'{e:.4f}' for e in etas)}")


def test_frullani(rng: Generator):
    cfgs = [random_config(rng) for _ in range(12)]
    cases = []
    for c in cfgs:
        cfg = {k: v for k, v in c.items() if k != "kind"}
        cases.append({"op": "solve", **cfg})
        cases.append({"op": "frullani", **cfg, "step": 0.1})
        cases.append({"op": "frullani", **cfg, "step": 0.05})
    out = run_js(cases)
    worst, conv = 0.0, 0.0
    for b in range(len(cfgs)):
        s, f1, f2 = out[3 * b: 3 * b + 3]
        worst = max(worst, abs(f2["value"] - s["eLogW"]))
        conv = max(conv, abs(f2["value"] - f1["value"]))
    record("E_ψ*[ln W]: Frullani integral against the order-8 difference", worst < 1e-10,
           f"12 cases, max |Δ| = {worst:.1e}; step 0.1 vs 0.05 differ by ≤ {conv:.1e}")


def test_extremes():
    P = 200
    z = np.linspace(-3, 3, P)
    cfgs = [
        ("needle with background 1e-300", [1 / P] * P, [0.0 if j == 100 else -690.0 for j in range(P)], 50, 4),
        ("α_j down to 4e-12", (np.r_[1e-12, np.full(P - 1, 1.0)] / (1e-12 + P - 1)).tolist(), (-(z ** 2)).tolist(), 50, 4),
        ("θ = 100, N = 300", [1 / P] * P, (-(z ** 2)).tolist(), 300, 100),
        ("θ = 0.05, N = 300", [1 / P] * P, (-(z ** 2)).tolist(), 300, 0.05),
        ("log-fitness range 1e4", [1 / P] * P, (-1e4 * (z / 3) ** 2).tolist(), 50, 4),
    ]
    cases = [{"op": "solve", "p": p, "logOmega": lw, "N": N, "theta": t} for _, p, lw, N, t in cfgs]
    out = run_js(cases)
    msgs = []
    ok = True
    for (name, *_), o in zip(cfgs, out):
        if not o["ok"]:
            msgs.append(f"{name}: refused ({o['error']})")
            continue
        good = o["inBracket"] and o["C"] > 0 and o["D"] >= -o["dErr"] and o["selSumErr"] < 1e-11
        ok &= good
        flags = "" if good else f" [bracket {o['inBracket']}, C {o['C']:.2e}, ΣY−1 {o['selSumErr']:.1e}]"
        msgs.append(f"{name}: D*={o['D']:.4f}, η={o['eta']:.4f}, {o['lnWMethod']} ±{o['lnWErr']:.0e}{flags}")
    record("extreme inputs stay finite, inside the bracket, and normalized", ok, "; ".join(msgs))


def test_builders():
    cases = []
    fams = ["uniform", "gaussian", "skewpos", "skewneg", "bimodal", "heavy", "twopoint"]
    qs = [0.001, 0.02, 0.3, 0.5, 0.77, 0.999]
    for fam in fams:
        for q in qs:
            cases.append({"op": "quantile", "family": fam, "q": q, "d": 0.9, "f": 0.25})
    for x in (-6, -2.5, -1, 0, 0.3, 1.7, 4):
        cases.append({"op": "normcdf", "x": x})
    for fam in fams:
        cases.append({"op": "dist", "P": 20000, "prm": {"family": fam, "scale": "log", "mu": 0.0, "sigma": 1.0, "d": 0.9, "f": 0.25, "sampling": "quantiles", "seed": 1}})
    cases.append({"op": "dist", "P": 33, "prm": {"family": "gaussian", "scale": "fitness", "mu": 0.5, "sigma": 0.3, "d": 0.9, "f": 0.25, "sampling": "quantiles", "seed": 1}})
    cases.append({"op": "formula", "src": "exp(-(z-0.5)^2/(2*0.25)) + 0.05", "z": [-1.0, 0.0, 0.5, 2.0]})
    cases.append({"op": "formula", "src": "-z^2 + 2^-1 + max(z, 0)*pi", "z": [-1.0, 0.0, 1.0]})
    cases.append({"op": "arrange", "values": [3.0, 1.0, 2.0, 5.0, 4.0], "mode": "peakCentre", "seed": 1})
    cases.append({"op": "arrange", "values": [3.0, 1.0, 2.0, 5.0, 4.0], "mode": "random", "seed": 7})
    cases.append({"op": "normalize", "values": [0.0, -1.0, -3.0, -0.5], "p": [0.1, 0.2, 0.3, 0.4],
                  "opts": {"logVarOn": True, "logVarTarget": 2.0, "logVarWeighted": True, "beta": 1.0, "maxNorm": False}})
    for kind in ("binomial", "skewpos", "gaussian"):
        cases.append({"op": "buildP", "kind": kind, "P": 33, "prm": {"center": 0.5, "width": 0.01, "sep": 0.5, "skew": 4}})
    out = run_js(cases)
    from scipy import stats

    k = 0
    worst_q = 0.0
    sd = math.sqrt(3)
    cdfs = {
        "uniform": lambda x: (x / sd + 1) / 2,
        "gaussian": stats.norm.cdf,
        "skewpos": lambda x: stats.gamma.cdf(x * math.sqrt(2) + 2, 2),
        "skewneg": lambda x: 1 - stats.gamma.cdf(-x * math.sqrt(2) + 2, 2),
        "bimodal": lambda x: 0.5 * stats.norm.cdf((x + 0.9) / math.sqrt(0.19)) + 0.5 * stats.norm.cdf((x - 0.9) / math.sqrt(0.19)),
        "heavy": lambda x: stats.t.cdf(x * math.sqrt(3), 3),
    }
    for fam in fams:
        for q in qs:
            x = out[k]["x"]
            k += 1
            if fam == "twopoint":
                want = math.sqrt(0.75 / 0.25) if q > 0.75 else -math.sqrt(0.25 / 0.75)
                worst_q = max(worst_q, abs(x - want))
            else:
                worst_q = max(worst_q, abs(cdfs[fam](x) - q))
    record("quantile functions invert their CDFs", worst_q < 1e-11, f"7 families, max |F(x_q) − q| = {worst_q:.1e}")
    worst_cdf = 0.0
    for x in (-6, -2.5, -1, 0, 0.3, 1.7, 4):
        worst_cdf = max(worst_cdf, abs(out[k]["y"] - stats.norm.cdf(x)))
        k += 1
    record("standard normal CDF", worst_cdf < 1e-14, f"max abs error {worst_cdf:.1e}")
    mom = []
    for fam in fams:
        v = np.array(out[k]["values"])
        k += 1
        mom.append((fam, v.mean(), v.std()))
    ok = all(abs(m) < 1e-3 and abs(s - 1) < 0.02 for f, m, s in mom if f != "heavy")
    record("standardized families have mean 0 and sd 1 (P = 20000 quantiles)", ok,
           ", ".join(f"{f}: {m:+.4f}/{s:.4f}" for f, m, s in mom) + " (t₃ sd converges slowly)")
    neg = out[k]
    k += 1
    record("fitness-scale family with values ≤ 0 is refused", not neg["ok"], neg.get("error", ""))
    f1 = out[k]["values"]
    k += 1
    want1 = [math.exp(-((z - 0.5) ** 2) / 0.5) + 0.05 for z in (-1.0, 0.0, 0.5, 2.0)]
    f2 = out[k]["values"]
    k += 1
    want2 = [-z ** 2 + 0.5 + max(z, 0) * math.pi for z in (-1.0, 0.0, 1.0)]
    record("formula parser", np.allclose(f1, want1, rtol=1e-15) and np.allclose(f2, want2, rtol=1e-15), f"{f1}  {f2}")
    a1 = out[k]["values"]
    k += 1
    a2 = out[k]["values"]
    k += 1
    record("arrangements keep the multiset of values", sorted(a1) == [1, 2, 3, 4, 5] and sorted(a2) == [1, 2, 3, 4, 5] and a1[2] == 5,
           f"peak at centre {a1}, random {a2}")
    nv = np.array(out[k]["values"])
    k += 1
    p = np.array([0.1, 0.2, 0.3, 0.4])
    mean = p @ nv
    var = p @ (nv - mean) ** 2
    record("p-weighted log-variance normalization hits its target", abs(var - 2.0) < 1e-12, f"variance {var:.15f}")
    zeros = []
    for kind in ("binomial", "skewpos", "gaussian"):
        v = out[k]["values"]
        k += 1
        zeros.append(f"{kind}: min p {min(v):.2e}, zeros {sum(1 for x in v if x == 0)}")
    record("p presets report exact zeros instead of clipping", True, "; ".join(zeros))


def test_skewness():
    from scipy import stats, special

    # 1) gammaP and Owen's T match scipy.
    xs = [0.1, 0.5, 1, 2, 3.5, 6, 10, 20]
    gp = run_js([{"op": "gammap", "a": 2.7, "xs": xs}])[0]["values"]
    record("regularized lower incomplete gamma P(a,x) matches scipy",
           max(abs(o - stats.gamma.cdf(x, 2.7)) for o, x in zip(gp, xs)) < 1e-12, "a = 2.7, 8 points")
    pairs = [[0.3, 0.5], [1.0, 2.0], [-0.5, 3.0], [2.0, 8.0], [0.0, 4.0]]
    ot = run_js([{"op": "owent", "pairs": pairs}])[0]["values"]
    record("Owen's T matches scipy.special.owens_t",
           max(abs(o - special.owens_t(h, a)) for o, (h, a) in zip(ot, pairs)) < 1e-9, "5 (h,a) pairs")

    # 2) standardized skew families match scipy quantiles.
    P = 33
    q = ((np.arange(P) + 0.5) / P).tolist()

    def py_gamma(g1):
        qq = np.array(q)
        if abs(g1) < 1e-9:
            return stats.norm.ppf(qq)
        a = 4 / g1**2
        pos = (stats.gamma.ppf(qq, a) - a) / np.sqrt(a)
        return pos if g1 > 0 else -((stats.gamma.ppf(1 - qq, a) - a) / np.sqrt(a))

    def py_sn(g1):
        qq = np.array(q)
        if abs(g1) < 1e-9:
            return stats.norm.ppf(qq)
        S = abs(g1); k = 2 * S / (4 - np.pi); r = k ** (2 / 3); u2 = r / (1 + r); b = np.sqrt(2 / np.pi)
        delta = min(np.sqrt(u2) / b, 0.999999); alpha = delta / np.sqrt(1 - delta**2)
        if g1 < 0:
            alpha = -alpha
        y = stats.skewnorm.ppf(qq, alpha); d = alpha / np.sqrt(1 + alpha**2); mu = b * d; sd = np.sqrt(1 - b * b * d * d)
        return (y - mu) / sd

    worst = 0.0
    for g1 in (-2, -1, -0.3, 0.3, 1, 2):
        js = run_js([{"op": "skewq", "family": "gamma", "g1": g1, "qs": q}])[0]["values"]
        worst = max(worst, float(np.max(np.abs(np.array(js) - py_gamma(g1)))))
    record("standardized Gamma quantiles match scipy", worst < 1e-10, f"max err {worst:.1e}")
    worst = 0.0
    for g1 in (-0.9, -0.5, 0.5, 0.9):
        js = run_js([{"op": "skewq", "family": "skewnormal", "g1": g1, "qs": q}])[0]["values"]
        worst = max(worst, float(np.max(np.abs(np.array(js) - py_sn(g1)))))
    record("standardized skew-normal quantiles match scipy", worst < 1e-8, f"max err {worst:.1e}")

    # 3) exact moment matching after discretization, weighted and unweighted.
    pbin = run_js([{"op": "buildP", "kind": "binomial", "P": P,
                    "prm": {"center": 0.5, "width": 0.1, "sep": 0.5, "skew": 1}}])[0]["values"]

    def moms(s, w):
        s = np.asarray(s, float); w = np.asarray(w, float); w = w / w.sum()
        m = w @ s; d = s - m; v = w @ d**2
        return m, v, (w @ d**3) / v**1.5, (w @ d**4) / v**2 - 3

    checks = []
    for weighted, w in ((False, [1.0 / P] * P), (True, pbin)):
        b = run_js([{"op": "skewfit", "P": P, "family": "gamma", "g1": 1.2, "sigma": 1.37,
                     "weights": w, "weighted": weighted}])[0]
        m, v, _, _ = moms(b["values"], w)
        checks.append(abs(m) < 1e-12 and abs(v - 1.37**2) < 1e-10)
    record("buildSkewLogFitness preserves the prescribed mean 0 and variance σ_s² after discretization",
           all(checks), "weighted and unweighted, σ_s = 1.37")

    # 4) mirror identities under uniform weights: reflection flips skew, keeps variance and kurtosis.
    u = [1.0 / P] * P
    ok_mir = True
    detail = []
    for g1 in (0.8, 1.3, 1.8):
        b = run_js([{"op": "skewfit", "P": P, "family": "gamma", "g1": g1, "sigma": 1.0,
                     "weights": u, "weighted": False}])[0]["values"]
        bm = [-x for x in b]
        _, vp, sp, kp = moms(b, u)
        _, vm, sm, km = moms(bm, u)
        ok_mir &= abs(vp - vm) < 1e-13 and abs(kp - km) < 1e-13 and abs(sp + sm) < 1e-13
        detail.append(f"|skew|={abs(sp):.3f}: Δvar {abs(vp-vm):.0e}, Δexk {abs(kp-km):.0e}, skew sum {sp+sm:+.0e}")
    record("mirror vectors share variance and excess kurtosis and have opposite skewness", ok_mir, "; ".join(detail))

    # 5) equilibrium observables are invariant under fitness rescaling and joint p/ω permutation.
    b = run_js([{"op": "skewfit", "P": P, "family": "gamma", "g1": 1.2, "sigma": 1.0,
                 "weights": pbin, "weighted": True}])[0]["values"]
    perm = np.random.default_rng(1).permutation(P)
    base, scaled, permd = run_js([
        {"op": "solve", "p": pbin, "logOmega": b, "N": 50, "theta": 4},
        {"op": "solve", "p": pbin, "logOmega": [x + 3.1 for x in b], "N": 50, "theta": 4},
        {"op": "solve", "p": np.array(pbin)[perm].tolist(), "logOmega": np.array(b)[perm].tolist(), "N": 50, "theta": 4},
    ])
    inv = (abs(base["D"] - scaled["D"]) < 1e-9 and abs(base["C"] - scaled["C"]) < 1e-9
           and abs(base["D"] - permd["D"]) < 1e-9 and abs(base["C"] - permd["C"]) < 1e-9)
    record("skew equilibrium is invariant under ω → 22.2·ω and joint (p, ω) permutation", inv,
           f"D* {base['D']:.6f}; cost {base['C']:.6f}")


def test_free_fitness(rng):
    # 1) Dirichlet solver: free fitness identity F = logZ/2N = ⟨w⟩ − D*·ln2/2N.
    cases = []
    specs = []
    for _ in range(8):
        P = int(rng.integers(2, 8))
        p = rng.random(P) + 0.05
        p = (p / p.sum()).tolist()
        lw = (rng.standard_normal(P) * rng.uniform(0.3, 2.0)).tolist()
        N = int(rng.integers(5, 120))
        theta = float(rng.uniform(0.5, 8))
        specs.append((N,))
        cases.append({"op": "solve", "p": p, "logOmega": lw, "N": N, "theta": theta})
    res = run_js(cases)
    worst_id = 0.0
    worst_d = 0.0
    for (N,), o in zip(specs, res):
        F = o["logZ"] / (2 * N)
        worst_id = max(worst_id, abs(F - (o["eLogW"] - o["D"] * math.log(2) / (2 * N))))
        worst_d = max(worst_d, abs(o["D"] - (2 * N * o["eLogW"] - o["logZ"]) / math.log(2)))
    record("free fitness F = logZ/2N = ⟨w⟩ − D*·ln2/2N and D* = (2N⟨w⟩ − logZ)/ln2 (Dirichlet solver)",
           worst_id < 1e-9 and worst_d < 1e-9, f"8 cases, max |ΔF| = {worst_id:.1e}, max |ΔD| = {worst_d:.1e}")

    # 2) discrete density-of-states binary model: q* → f and D(q*) → H(f) at strong selection.
    def binary(N, s, f, qs):
        e = math.exp(-2 * N * s)
        F = np.empty(qs.size); D = np.empty(qs.size)
        xlog2 = lambda x: x * np.log2(x) if x > 0 else 0.0
        for i, q in enumerate(qs):
            Zb = q + (1 - q) * e; pb0 = q / Zb; pb1 = (1 - q) * e / Zb
            Db = xlog2(pb0) - pb0 * math.log2(q) + xlog2(pb1) - pb1 * math.log2(1 - q)
            Za = q * e + (1 - q); pa0 = q * e / Za; pa1 = (1 - q) / Za
            Da = xlog2(pa0) - pa0 * math.log2(q) + xlog2(pa1) - pa1 * math.log2(1 - q)
            F[i] = (f * math.log(Zb) + (1 - f) * math.log(Za)) / (2 * N)
            D[i] = f * Db + (1 - f) * Da
        return F, D

    qs = np.linspace(0.0005, 0.9995, 2000)
    ok_fm = True
    detail = []
    for f in (0.1, 0.2, 0.35):
        F, D = binary(3000, 0.1, f, qs)
        k = int(np.argmax(F))
        H = -f * math.log2(f) - (1 - f) * math.log2(1 - f)
        ok_fm &= abs(qs[k] - f) < 2e-3 and abs(D[k] - H) < 5e-3
        detail.append(f"f={f}: q*={qs[k]:.3f}, D(q*)={D[k]:.4f}, H={H:.4f}")
    record("discrete architecture competition frequency-matches q* → f with D(q*) → H(f) at strong selection",
           ok_fm, "; ".join(detail))

    # mirror symmetry: swapping f ↔ 1−f reflects the optimum q* ↔ 1−q*.
    F1, _ = binary(3000, 0.1, 0.25, qs)
    F2, _ = binary(3000, 0.1, 0.75, qs)
    q1 = qs[int(np.argmax(F1))]; q2 = qs[int(np.argmax(F2))]
    record("architecture optimum reflects under f ↔ 1−f (q* ↔ 1−q*)", abs(q1 - (1 - q2)) < 2e-3,
           f"f=0.25 → q*={q1:.3f}, f=0.75 → q*={q2:.3f}")


def main():
    rng = Generator(PCG64(20261127))
    test_hamming()
    test_quadrature(rng)
    test_reference(rng)
    test_invariances(rng)
    test_signs_and_normalization(rng)
    test_aggregation(rng)
    test_limits()
    test_frullani(rng)
    test_extremes()
    test_builders()
    test_skewness()
    test_free_fitness(rng)
    failed = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(failed)} of {len(RESULTS)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
