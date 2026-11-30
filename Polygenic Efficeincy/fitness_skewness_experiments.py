#!/usr/bin/env python3
"""Systematic study of skewness vs maintenance efficiency.

Every log-fitness vector is built by the canvas builder `buildSkewLogFitness`
(exact realized mean 0 and variance sigma_s^2 after discretization) and every
equilibrium by the canvas solver `solveEquilibrium`, both extracted verbatim by
`fitness_distribution_validate.run_js`. Nothing here reimplements the model.

    conda activate miso
    python fitness_skewness_experiments.py

Writes fitness_skewness_experiments.json (gitignored, like the other tables).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from fitness_distribution_validate import run_js

HERE = Path(__file__).resolve().parent
OUT = HERE / "fitness_skewness_experiments.json"

P0, N0, TH0 = 33, 50, 4.0


def binomial_p(P):
    return run_js([{"op": "buildP", "kind": "binomial", "P": P,
                    "prm": {"center": 0.5, "width": 0.1, "sep": 0.5, "skew": 1}}])[0]["values"]


def realized(s, w):
    s = np.asarray(s, float)
    w = np.asarray(w, float)
    w = w / w.sum()
    m = w @ s
    d = s - m
    v = w @ d**2
    return dict(mean=float(m), var=float(v),
                skew=float((w @ d**3) / v**1.5) if v > 0 else float("nan"),
                exkurt=float((w @ d**4) / v**2 - 3) if v > 0 else float("nan"))


def sweep(family, sigma, g1s, P=P0, N=N0, theta=TH0, pkind="uniform", weighted=False):
    """Build and solve one skewness sweep; return list of row dicts."""
    p = [1.0 / P] * P if pkind == "uniform" else binomial_p(P)
    build = run_js([{"op": "skewfit", "P": P, "family": family, "g1": g1,
                     "sigma": sigma, "weights": p, "weighted": weighted} for g1 in g1s])
    solve_cases = []
    good = []
    for b in build:
        if not b.get("ok"):
            good.append(None)
            continue
        good.append(b["values"])
        solve_cases.append({"op": "solve", "p": p, "logOmega": b["values"], "N": N, "theta": theta})
    solved = run_js(solve_cases)
    rows = []
    si = 0
    for g1, s in zip(g1s, good):
        if s is None:
            continue
        r = solved[si]
        si += 1
        mom_w = realized(s, p)
        mom_u = realized(s, [1.0] * P)
        rows.append(dict(
            family=family, sigma=sigma, P=P, N=N, theta=theta, pkind=pkind, weighted=weighted,
            g1_target=g1,
            skew_realized=mom_w["skew"] if weighted else mom_u["skew"],
            skew_unweighted=mom_u["skew"], skew_weighted=mom_w["skew"],
            exkurt_unweighted=mom_u["exkurt"], exkurt_weighted=mom_w["exkurt"],
            var_unweighted=mom_u["var"], var_weighted=mom_w["var"],
            eta=r.get("eta"), D=r.get("D"), C=r.get("C"),
            eta_over_limit=(r["eta"] / (4 * N / theta)) if r.get("eta") else None,
            lnW_method=r.get("lnWMethod"), lnW_err=r.get("lnWErr"), in_bracket=r.get("inBracket"),
            sel_sum_err=r.get("selSumErr"), log_fitness=s, p=p,
        ))
    return rows


def monotone(xs, ys):
    """Classify monotonicity of y over x (x assumed increasing)."""
    d = np.diff([y for _, y in sorted(zip(xs, ys))])
    if np.all(d > -1e-9):
        return "increasing"
    if np.all(d < 1e-9):
        return "decreasing"
    return "non-monotone"


def main():
    g1_fine = [round(x, 3) for x in np.linspace(-1.9, 1.9, 39)]
    g1_sn = [round(x, 3) for x in np.linspace(-0.94, 0.94, 39)]
    data = {"baseline": {}, "N": {}, "theta": {}, "P": {}, "family": {}, "mirror": [], "matched": []}

    print("== baseline: gamma, uniform p, P=33 N=50 theta=4 ==")
    for sigma in (0.15, 0.3, 0.6, 1.0, 2.0, 4.0):
        rows = sweep("gamma", sigma, g1_fine)
        data["baseline"][sigma] = rows
        xs = [r["skew_realized"] for r in rows]
        print(f" sigma={sigma}: cost {monotone(xs, [r['C'] for r in rows])}; "
              f"D* {monotone(xs, [r['D'] for r in rows])}; eta {monotone(xs, [r['eta'] for r in rows])}")
        mid = min(rows, key=lambda r: abs(r["skew_realized"]))
        lo = min(rows, key=lambda r: r["skew_realized"])
        hi = max(rows, key=lambda r: r["skew_realized"])
        for tag, r in (("neg", lo), ("sym", mid), ("pos", hi)):
            print(f"    {tag} skew={r['skew_realized']:+.3f}: eta={r['eta']:.3f} D*={r['D']:.3f} "
                  f"C={r['C']:.5f} exk={r['exkurt_unweighted']:+.3f}")

    print("== vary N (gamma, sigma=1) ==")
    for N in (10, 25, 50, 100, 150):
        rows = sweep("gamma", 1.0, g1_fine, N=N)
        data["N"][N] = rows
        xs = [r["skew_realized"] for r in rows]
        print(f" N={N}: eta {monotone(xs, [r['eta'] for r in rows])}; "
              f"cost {monotone(xs, [r['C'] for r in rows])}; D* {monotone(xs, [r['D'] for r in rows])}")

    print("== vary theta (gamma, sigma=1) ==")
    for th in (0.5, 2.0, 4.0, 16.0):
        rows = sweep("gamma", 1.0, g1_fine, theta=th)
        data["theta"][th] = rows
        xs = [r["skew_realized"] for r in rows]
        print(f" theta={th}: eta {monotone(xs, [r['eta'] for r in rows])}; "
              f"cost {monotone(xs, [r['C'] for r in rows])}; D* {monotone(xs, [r['D'] for r in rows])}")

    print("== vary P (gamma, sigma=1) ==")
    for P in (17, 33, 65, 129):
        rows = sweep("gamma", 1.0, g1_fine, P=P)
        data["P"][P] = rows
        xs = [r["skew_realized"] for r in rows]
        print(f" P={P}: eta {monotone(xs, [r['eta'] for r in rows])}; "
              f"cost {monotone(xs, [r['C'] for r in rows])}; D* {monotone(xs, [r['D'] for r in rows])}")

    print("== family comparison at matched realized variance (sigma=1) ==")
    for fam, gs in (("gamma", g1_fine), ("skewnormal", g1_sn)):
        rows = sweep(fam, 1.0, gs)
        data["family"][fam] = rows

    # Experiment A: mirror. For each vector s compare with -s (reflection).
    print("== mirror experiment (gamma, uniform p, sigma=1) ==")
    P = P0
    p = [1.0 / P] * P
    for g1 in (0.3, 0.8, 1.3, 1.8):
        b = run_js([{"op": "skewfit", "P": P, "family": "gamma", "g1": g1, "sigma": 1.0,
                     "weights": p, "weighted": False}])[0]["values"]
        bmir = [-x for x in b]
        sp, sm = run_js([
            {"op": "solve", "p": p, "logOmega": b, "N": N0, "theta": TH0},
            {"op": "solve", "p": p, "logOmega": bmir, "N": N0, "theta": TH0},
        ])
        mp, mm = realized(b, [1] * P), realized(bmir, [1] * P)
        rec = dict(g1=g1, skew_pos=mp["skew"], skew_neg=mm["skew"],
                   var_pos=mp["var"], var_neg=mm["var"], exk_pos=mp["exkurt"], exk_neg=mm["exkurt"],
                   eta_pos=sp["eta"], eta_neg=sm["eta"], D_pos=sp["D"], D_neg=sm["D"],
                   C_pos=sp["C"], C_neg=sm["C"])
        data["mirror"].append(rec)
        print(f" |skew|~{mp['skew']:.3f}: var match {abs(mp['var']-mm['var']):.1e}, "
              f"exkurt match {abs(mp['exk']-mm['exk']) if False else abs(mp['exkurt']-mm['exkurt']):.1e}; "
              f"eta {sp['eta']:.3f} (pos) vs {sm['eta']:.3f} (neg); "
              f"C {sp['C']:.5f} vs {sm['C']:.5f}; D* {sp['D']:.4f} vs {sm['D']:.4f}")

    # Experiment B: matched variance and (approx) realized skewness, different families -> different kurtosis.
    print("== matched variance + skewness, gamma vs skew-normal (sigma=1) ==")
    gam = sweep("gamma", 1.0, g1_fine)
    snr = sweep("skewnormal", 1.0, g1_sn)
    for target in (0.3, 0.5, 0.7):
        gr = min(gam, key=lambda r: abs(r["skew_realized"] - target))
        sr = min(snr, key=lambda r: abs(r["skew_realized"] - target))
        rec = dict(target=target,
                   gamma=dict(skew=gr["skew_realized"], exk=gr["exkurt_unweighted"], eta=gr["eta"], D=gr["D"], C=gr["C"]),
                   skewnormal=dict(skew=sr["skew_realized"], exk=sr["exkurt_unweighted"], eta=sr["eta"], D=sr["D"], C=sr["C"]))
        data["matched"].append(rec)
        print(f" target skew {target}: gamma(skew {gr['skew_realized']:.3f}, exk {gr['exkurt_unweighted']:+.3f}) "
              f"eta {gr['eta']:.3f} C {gr['C']:.5f} | SN(skew {sr['skew_realized']:.3f}, exk {sr['exkurt_unweighted']:+.3f}) "
              f"eta {sr['eta']:.3f} C {sr['C']:.5f}")

    OUT.write_text(json.dumps(data))
    print(f"\nwrote {OUT.name}")


if __name__ == "__main__":
    main()
