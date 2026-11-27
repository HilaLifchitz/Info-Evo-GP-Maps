"""Equilibrium curves at several stabilizing-selection widths."""

from __future__ import annotations

import csv
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import mpmath as mp

import verify_eta_sqrt_theta as v

HERE = Path(__file__).resolve().parent
CURVE = HERE / "eta_sqrt_theta_curve.csv"
OUT_CSV = HERE / "eta_vs_scan.csv"
OUT_DIR = HERE / "figures"
DEGREE = 142
DPS = 60
NEW_VS = ("0.02", "0.25", "1")
EVEN = (4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
ODD = (7, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 8191)
COLORS = {
    "0.02": "#9f1239",
    "0.0625": "#1d4ed8",
    "0.25": "#047857",
    "1": "#c2410c",
}


def compute_kept(n: int, vs: str) -> dict:
    mp.mp.dps = DPS
    v.THETA = mp.mpf(4)
    v.VS = mp.mpf(vs)
    v.Z_STAR = mp.mpf(0)
    v.BETA = mp.mpf(1)
    alpha, _z, s, omega = v.class_parameters(n, v.THETA, v.VS, v.Z_STAR, v.BETA)
    cutoff = mp.power(10, -(mp.mp.dps + 5))
    kept_a, kept_s, kept_w, dropped = [], [], [], mp.mpf(0)
    for ak, sk, wk in zip(alpha, s, omega):
        if ak >= cutoff:
            kept_a.append(ak)
            kept_s.append(sk)
            kept_w.append(wk)
        else:
            dropped += ak
    p, d = v.moment_polynomials(kept_a, kept_s, kept_w, DEGREE)
    mu, nu = v.moments_from_polynomial(p, d, v.THETA)
    tol = mp.mpf(10) ** (-(mp.mp.dps - 8))
    e_wlog, _terms, tail, _cancel = v.log_moment(mu, v.SELECTION_POWER, tol)
    z_norm = mu[v.SELECTION_POWER]
    e_log = e_wlog / z_norm
    d_bits = (v.SELECTION_POWER * e_log - mp.log(z_norm)) / mp.log(2)
    cost = (nu[v.SELECTION_POWER] / z_norm - e_log) / mp.log(2)
    eta = d_bits / (v.N_POP * cost)
    return {
        "vs": vs,
        "n": n,
        "D_bits": float(d_bits),
        "cost_bits": float(cost),
        "eta": float(eta),
        "E_log2": float(e_log / mp.log(2)),
        "tail": float(tail),
        "dropped": float(dropped),
    }


def load_baseline() -> list[dict]:
    rows = []
    with CURVE.open() as f:
        for rec in csv.DictReader(f):
            rows.append(
                {
                    "vs": "0.0625",
                    "n": int(rec["n"]),
                    "D_bits": float(rec["D_bits"]),
                    "cost_bits": float(rec["cost_bits"]),
                    "eta": float(rec["eta"]),
                }
            )
    return rows


def draw(rows: list[dict]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 140,
        }
    )
    fields = {
        "D_bits": (r"$D^*$ (bits)", "equilibrium_information"),
        "cost_bits": (r"$\langle C\rangle_*$ (bits)", "equilibrium_cost"),
        "eta": (r"$\eta_{\mathrm{maint}}$", "maintenance_efficiency"),
    }
    rows = [r for r in rows if r["n"] <= 8192]
    ps = [r["n"] + 1 for r in rows]
    ticks = [5, 17, 65, 257, 1025, 4097, 8193]
    for field, (ylabel, stem) in fields.items():
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        for vs in ("0.02", "0.0625", "0.25", "1"):
            color = COLORS[vs]
            even = sorted((r for r in rows if r["vs"] == vs and r["n"] % 2 == 0), key=lambda r: r["n"])
            odd = sorted((r for r in rows if r["vs"] == vs and r["n"] % 2 == 1), key=lambda r: r["n"])
            if even:
                ax.plot(
                    [r["n"] + 1 for r in even],
                    [r[field] for r in even],
                    "o-",
                    color=color,
                    lw=2.0,
                    ms=4.0,
                )
                last = even[-1]
                ax.annotate(
                    rf"$V_s={vs}$",
                    xy=(last["n"] + 1, last[field]),
                    xytext=(5, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=8,
                    color=color,
                )
            if odd:
                ax.plot(
                    [r["n"] + 1 for r in odd],
                    [r[field] for r in odd],
                    "s--",
                    color=color,
                    lw=1.3,
                    ms=3.5,
                )
        ax.set_xscale("log")
        ax.set_xlabel(r"$P$, # phenotypes")
        ax.set_ylabel(ylabel)
        shown = [t for t in ticks if min(ps) <= t <= max(ps)]
        ax.set_xticks(shown)
        ax.set_xticklabels([str(t) for t in shown])
        ax.set_xlim(min(ps) * 0.85, max(ps) * 2.4)
        legend_at = {
            "eta": (0.33, 0.78),
            "D_bits": (0.58, 0.22),
            "cost_bits": (0.38, 0.42),
        }
        ax.legend(
            handles=[
                Line2D([0], [0], color="0.25", lw=2, marker="o", label=r"class at $z^*=0$"),
                Line2D([0], [0], color="0.25", lw=1.3, ls="--", marker="s", label=r"optimum between classes"),
            ],
            frameon=False,
            fontsize=8,
            loc="center",
            bbox_to_anchor=legend_at[field],
        )
        fig.tight_layout()
        fig.savefig(OUT_DIR / f"{stem}_vs_n.pdf")
        fig.savefig(OUT_DIR / f"{stem}_vs_n.png")
        plt.close(fig)


def main() -> None:
    rows = load_baseline()
    jobs = [(n, vs) for vs in NEW_VS for n in EVEN + ODD]
    workers = min(4, os.cpu_count() or 1)
    print(f"{len(jobs)} new points on {workers} cores", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(compute_kept, n, vs): (n, vs) for n, vs in jobs}
        for fut in as_completed(futures):
            n, vs = futures[fut]
            try:
                rec = fut.result()
            except Exception as err:
                print(f"Vs={vs} n={n} FAIL {err}", flush=True)
                continue
            rows.append(rec)
            print(
                f"Vs={vs} n={n:5d} P={n+1:5d} D={rec['D_bits']:.3f} "
                f"C={rec['cost_bits']:.5f} eta={rec['eta']:.3f} "
                f"Elog2={rec['E_log2']:.4f}",
                flush=True,
            )
    with OUT_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["vs", "n", "P", "D_bits", "cost_bits", "eta", "E_log2"])
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["vs"], r["n"])):
            w.writerow(
                {
                    "vs": r["vs"],
                    "n": r["n"],
                    "P": r["n"] + 1,
                    "D_bits": f"{r['D_bits']:.6f}",
                    "cost_bits": f"{r['cost_bits']:.6f}",
                    "eta": f"{r['eta']:.6f}",
                    "E_log2": "" if "E_log2" not in r else f"{r['E_log2']:.6f}",
                }
            )
    draw(rows)
    print(f"wrote {OUT_CSV} and figures, {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
