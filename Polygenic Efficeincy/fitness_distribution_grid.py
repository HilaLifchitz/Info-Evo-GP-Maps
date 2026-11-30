#!/usr/bin/env python3
"""Grid of maintenance efficiency across fitness-value distributions.

Uses the canvas solver (exact Dirichlet moments). Default population is the
canvas default: P = 33, N = 50, θ = 4, so the weak-selection limit is 4N/θ = 50.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from fitness_distribution_validate import run_js

HERE = Path(__file__).resolve().parent
OUT = HERE / "fitness_distribution_grid.json"

P0, N0, TH0 = 33, 50, 4.0
SIGMAS = [0.05, 0.15, 0.3, 0.6, 1.0, 2.0, 4.0]


def dist(family, sigma, d=0.9, f=0.25, scale="log", mu=0.0, sampling="quantiles", seed=1):
    return {
        "family": family,
        "scale": scale,
        "mu": mu,
        "sigma": sigma,
        "d": d,
        "f": f,
        "sampling": sampling,
        "seed": seed,
    }


def main():
    specs = []

    def add(block, label, family, sigma, pkind, arrange, N=N0, theta=TH0, P=P0, d=0.9, f=0.25, **extra):
        specs.append({
            "block": block, "label": label, "family": family, "sigma": sigma,
            "pkind": pkind, "arrange": arrange, "N": N, "theta": theta, "P": P,
            "d": d, "f": f, **extra,
        })

    for fam in ("uniform", "gaussian", "skewpos", "skewneg", "heavy"):
        for s in SIGMAS:
            add("shape", fam, fam, s, "uniform", "none")
    for d in (0.4, 0.7, 0.95):
        for s in SIGMAS:
            add("shape", f"bimodal d={d}", "bimodal", s, "uniform", "none", d=d)
    for f in (0.05, 0.15, 0.5, 0.85):
        for s in SIGMAS:
            add("shape", f"two-point f={f}", "twopoint", s, "uniform", "none", f=f)

    for fam, kw in (
        ("gaussian", {}),
        ("heavy", {}),
        ("skewpos", {}),
        ("twopoint", {"f": 0.1}),
    ):
        for s in (0.3, 1.0, 2.0):
            for pkind in ("uniform", "binomial", "gaussian", "skewpos"):
                for arr in ("none", "peakCentre"):
                    add("pairing", fam, fam, s, pkind, arr, **kw)

    for fam, kw in (("gaussian", {}), ("heavy", {}), ("twopoint", {"f": 0.1}), ("uniform", {})):
        for N in (5, 25, 50, 150):
            for theta in (0.5, 2.0, 4.0, 16.0):
                if N == 50 and theta == 4.0:
                    continue
                add("population", fam, fam, 1.0, "uniform", "none", N=N, theta=theta, **kw)

    for P in (9, 33, 129):
        for fam, kw in (("gaussian", {}), ("heavy", {}), ("twopoint", {"f": 0.1})):
            add("P", fam, fam, 1.0, "uniform", "none", P=P, **kw)

    # Build every distinct p and every distinct fitness vector through the canvas.
    p_keys = []
    w_keys = []
    p_index = {}
    w_index = {}
    for sp in specs:
        pk = (sp["pkind"], sp["P"])
        if pk not in p_index:
            p_index[pk] = len(p_keys)
            p_keys.append(pk)
        wk = (sp["family"], sp["sigma"], sp["d"], sp["f"], sp["P"], sp["arrange"])
        if wk not in w_index:
            w_index[wk] = len(w_keys)
            w_keys.append(wk)

    prm = {"center": 0.5, "width": 0.15, "sep": 0.5, "skew": 4}
    p_built = run_js([{"op": "buildP", "kind": kind, "P": P, "prm": prm} for kind, P in p_keys])
    # Fitness is built once per distribution; arrangement is applied afterwards.
    w_base_keys = []
    seen_base = set()
    for fam, sigma, d, f, P, _arr in w_keys:
        base = (fam, sigma, d, f, P)
        if base not in seen_base:
            seen_base.add(base)
            w_base_keys.append(base)
    w_built = run_js([
        {"op": "dist", "P": P, "prm": dist(fam, sigma, d, f)}
        for fam, sigma, d, f, P in w_base_keys
    ])
    p_of = {}
    for pk, b in zip(p_keys, p_built):
        if not b.get("ok") or min(b["values"]) <= 0:
            raise SystemExit(f"p build failed {pk}: {b if not b.get('ok') else min(b['values'])}")
        p_of[pk] = b["values"]
    w_base = {}
    for wk, b in zip(w_base_keys, w_built):
        if not b.get("ok"):
            raise SystemExit(f"fitness build failed {wk}: {b}")
        w_base[wk] = b["values"]
        if fam == "gaussian" and P == P0:
            lw = b["values"]
            mean = sum(lw) / len(lw)
            var = sum((x - mean) ** 2 for x in lw) / len(lw)
            if abs(var - sigma ** 2) / sigma ** 2 > 0.05:
                raise SystemExit(f"gaussian σ={sigma}: Var(log ω)={var}, expected {sigma ** 2}")

    arr_cases = []
    arr_for = []
    w_of = {}
    for fam, sigma, d, f, P, arr in w_keys:
        base = w_base[(fam, sigma, d, f, P)]
        if arr == "none":
            w_of[(fam, sigma, d, f, P, arr)] = base
        else:
            arr_cases.append({"op": "arrange", "values": base, "mode": arr, "seed": 1})
            arr_for.append((fam, sigma, d, f, P, arr))
    arranged = run_js(arr_cases) if arr_cases else []
    for wk, b in zip(arr_for, arranged):
        w_of[wk] = b["values"]

    solves = []
    for sp in specs:
        pk = (sp["pkind"], sp["P"])
        wk = (sp["family"], sp["sigma"], sp["d"], sp["f"], sp["P"], sp["arrange"])
        solves.append({"op": "solve", "p": p_of[pk], "logOmega": w_of[wk], "N": sp["N"], "theta": sp["theta"]})
    solved = run_js(solves)

    rows = []
    for sp, o in zip(specs, solved):
        wk = (sp["family"], sp["sigma"], sp["d"], sp["f"], sp["P"], sp["arrange"])
        lw = w_of[wk]
        p = p_of[(sp["pkind"], sp["P"])]
        mean = sum(lw) / len(lw)
        var = sum((x - mean) ** 2 for x in lw) / len(lw)
        limit = 4 * sp["N"] / sp["theta"]
        row = {
            **sp,
            "ok": bool(o.get("ok")),
            "error": o.get("error"),
            "eta": o.get("eta"),
            "D": o.get("D"),
            "C": o.get("C"),
            "limit": limit,
            "eta_over_limit": (o["eta"] / limit) if o.get("eta") else None,
            "var_log": var,
            "method": o.get("lnWMethod"),
            "lnWErr": o.get("lnWErr"),
            "warnings": o.get("warnings"),
            "min_p": min(p),
        }
        rows.append(row)
        if not row["ok"]:
            print("FAIL", sp["label"], sp["sigma"], o.get("error"))

    OUT.write_text(json.dumps(rows, indent=1))
    print(f"wrote {len(rows)} rows to {OUT.name}")

    def show(title, pred):
        print("\n" + title)
        got = [r for r in rows if pred(r) and r["ok"]]
        got.sort(key=lambda r: (r["sigma"], r["label"], r["pkind"], r["arrange"], r["N"], r["theta"], r["P"]))
        for r in got:
            print(
                f"  {r['label']:22} σ={r['sigma']:<4} p={r['pkind']:9} arr={r['arrange']:11} "
                f"P={r['P']:<3} N={r['N']:<4} θ={r['theta']:<5} "
                f"η={r['eta']:8.3f}  η/(4N/θ)={r['eta_over_limit']:7.3f}  D={r['D']:7.3f} C={r['C']:.5f} var={r['var_log']:.3f}"
            )

    show("SHAPE, uniform p, P=33, N=50, θ=4", lambda r: r["block"] == "shape" and r["sigma"] in (0.05, 0.3, 1.0, 2.0, 4.0))
    show("PAIRING at σ=1", lambda r: r["block"] == "pairing" and r["sigma"] == 1.0)
    show("POPULATION at σ=1", lambda r: r["block"] == "population" and r["family"] in ("gaussian", "twopoint", "heavy"))
    show("P at σ=1", lambda r: r["block"] == "P")


if __name__ == "__main__":
    main()
