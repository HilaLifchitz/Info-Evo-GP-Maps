#!/usr/bin/env python3
"""Optimal-phenotype redundancy and maintenance efficiency at finite selection.

The detailed-balance equilibrium is unchanged:

    ψ*(y) ∝ W(y)^{2N} φ*(y),   φ* = Dir(θ p),   W = Σ y_j ω_j
    D* = (2N E_ψ[log W] − log Z) / log 2
    ⟨C⟩* = E_ψ[ Σ (y_j ω_j / W) log2(ω_j / W) ]
    η_maint = D* / (N ⟨C⟩*)          # haploid k = 1

The existing solver reports D/(2N ⟨C⟩). This module keeps that solver intact
and converts its output to the haploid efficiency above. Arbitrary phenotype
weights enter only by rewriting (log α, log B) so that the Dirichlet
parameters are θ p_j; the Hamming-layer path is not modified.

    conda activate miso
    python redundancy_maint.py
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.random import Generator, PCG64
from scipy.special import roots_jacobi

from eta_maint_boltzmann import LN2, exact_moments_estimate

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
OUT = HERE / "redundancy_results.csv"


def equilibrium(omega, p, N: float, theta: float, lnW_method: str = "series") -> dict:
    """Exact Dirichlet-moment equilibrium for arbitrary fitness and weights.

    Fitness is scaled by its maximum. That does not change D* or ⟨C⟩*, and it
    keeps every relative fitness ≤ 1, which is the form the cost recurrence uses.
    """
    omega = np.asarray(omega, dtype=float)
    p = np.asarray(p, dtype=float)
    if omega.ndim != 1 or p.shape != omega.shape:
        raise ValueError("omega and p must be 1-d and the same length")
    if np.any(p <= 0.0) or abs(float(p.sum()) - 1.0) > 1e-10:
        p = np.clip(p, 1e-300, None)
        p = p / p.sum()
    omega = np.maximum(omega, 1e-300)
    omega = omega / float(omega.max())
    n = int(p.size - 1)
    logB = np.log(p) + n * LN2
    log_alpha = math.log(theta) - n * LN2
    raw = exact_moments_estimate(
        n, N, omega, logB, log_alpha, trait_scale="mean", lnW_method=lnW_method
    )
    D = float(raw["D_bits"])
    C = float(raw["mean_C_bits"])
    # Solver divides by 2N. Haploid maintenance efficiency divides by N.
    eta = D / (N * C) if C != 0.0 else float("nan")
    err_log = float(raw["series_vs_fd_abs_err"])
    # Both D and C move by about m*|Δ log W| / ln 2 when the two log-W estimators differ.
    m = 2.0 * N
    bits = m * err_log / LN2
    eta_err = abs(eta) * (bits / max(abs(D), 1e-300) + bits / max(abs(C) * N, 1e-300))
    return {
        "D": D,
        "C": C,
        "eta": eta,
        "eta_solver_over_2N": float(raw["eta_maint"]),
        "logZ": float(raw["logZ"]),
        "mean_logW": float(raw["mean_logW"]),
        "mean_W": float(raw["mean_W"]),
        "series_vs_fd": err_log,
        "eta_err": eta_err,
        "warnings": list(raw["warnings"]),
        "in_bracket": bool(raw["in_convexity_bracket"]),
    }


def stabilizing_omega(z, beta: float, vs: float, z_star: float) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    return np.exp(-beta * (z - z_star) ** 2 / (2.0 * vs))


def directional_omega(z, beta: float) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    return np.exp(beta * z)


def rest_weights(z: np.ndarray, opt_idx: list[int], mode: str, kind: str):
    z_opt = float(np.mean(np.asarray(z)[opt_idx]))
    free = [j for j in range(len(z)) if j not in opt_idx]
    if mode == "uniform":
        w = np.ones(len(free))
    elif kind == "stabilizing":
        dist = np.array([abs(z[j] - z_opt) for j in free])
        score = -dist if mode == "high" else dist
        w = np.exp(score - score.max())
    elif kind == "directional":
        score = np.array([z[j] for j in free])
        if mode == "low":
            score = -score
        w = np.exp(score - score.max())
    else:
        raise ValueError(kind)
    return w / w.sum(), free


def probability(z, opt_idx, r: float, mode: str, kind: str) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    p = np.zeros(z.size)
    p[list(opt_idx)] = r / len(opt_idx)
    w, free = rest_weights(z, list(opt_idx), mode, kind)
    p[free] = (1.0 - r) * w
    return p


def gauss_jacobi_p3(omega, p, N: float, theta: float, deg: int = 48) -> dict:
    """Independent stick-breaking quadrature on the 3-simplex."""
    omega = np.asarray(omega, dtype=float)
    omega = omega / omega.max()
    a = theta * np.asarray(p, dtype=float)
    # Y1 ~ Beta(a1, a2+a3), Y2 | rest ~ Beta(a2, a3)
    sticks = []
    rights = [a[1] + a[2], a[2]]
    lefts = [a[0], a[1]]
    for b, c in zip(lefts, rights):
        t, w = roots_jacobi(deg, c - 1.0, b - 1.0)
        x = 0.5 * (t + 1.0)
        sticks.append((np.clip(x, 1e-15, 1 - 1e-15), w / w.sum()))
    (x1, w1), (x2, w2) = sticks
    X1, X2 = np.meshgrid(x1, x2, indexing="ij")
    Wgt = np.multiply.outer(w1, w2)
    y1 = X1
    y2 = (1.0 - X1) * X2
    y3 = 1.0 - y1 - y2
    Y = np.stack([y1, y2, y3], axis=-1).reshape(-1, 3)
    wt = Wgt.ravel()
    mean_w = np.maximum(Y @ omega, 1e-300)
    log_w = np.log(mean_w)
    log_tilt = (2.0 * N) * log_w
    mx = float(log_tilt.max())
    tilted = wt * np.exp(log_tilt - mx)
    Zc = float(tilted.sum())
    logZ = mx + math.log(Zc)
    post = tilted / Zc
    D = ((2.0 * N) * float(post @ log_w) - logZ) / LN2
    log_omega = np.log(omega)
    y_prime = Y * omega / mean_w[:, None]
    cost = (np.sum(y_prime * log_omega, axis=1) - log_w) / LN2
    C = float(post @ cost)
    return {"D": D, "C": C, "eta": D / (N * C), "logZ": logZ}


def trend(rs: np.ndarray, values: np.ndarray, errs: np.ndarray) -> str:
    d = np.diff(values)
    band = np.maximum(errs[:-1] + errs[1:], 0.0)
    sig_up = int(np.sum(d > band))
    sig_down = int(np.sum(d < -band))
    if sig_up and sig_down:
        return "non-monotonic"
    if sig_up and not sig_down:
        return "increasing"
    if sig_down and not sig_up:
        return "decreasing"
    return "inconclusive"


def curve(omega_of_beta, p_of_r, rs, betas, N, theta) -> list[dict]:
    rows = []
    for beta in betas:
        omega = omega_of_beta(beta)
        for r in rs:
            p = p_of_r(r)
            rec = equilibrium(omega, p, N, theta)
            rows.append({"beta": beta, "r": float(r), "p": p, **rec})
    return rows


def save_plots(rows: list[dict], betas, stem: str, title: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    colors = {b: c for b, c in zip(betas, ("#64748b", "#1d4ed8", "#9f1239"))}
    fields = (("D", r"$D^*$ (bits)"), ("C", r"$\langle C\rangle_*$ (bits)"), ("eta", r"$\eta_{\mathrm{maint}}$"))
    for field, ylabel in fields:
        fig, ax = plt.subplots(figsize=(6.4, 4.1))
        for beta in betas:
            sub = [r for r in rows if r["beta"] == beta]
            ax.plot(
                [r["r"] for r in sub],
                [r[field] for r in sub],
                "o-",
                ms=4.0,
                lw=1.8,
                color=colors[beta],
                label=rf"$\beta={beta:g}$",
            )
        ax.set_xlabel(r"optimal-phenotype weight $r$")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        fig.savefig(FIG / f"{stem}_{field}.pdf")
        fig.savefig(FIG / f"{stem}_{field}.png")
        plt.close(fig)


def validate_wrapper() -> None:
    """Match a binomial Hamming call, neutrality, permutation, and the weak limit."""
    from eta_maint_boltzmann import log_binoms, omega_layers

    n, N, theta, vs = 4, 50.0, 4.0, 0.25
    logB = log_binoms(n)
    p = np.exp(logB - n * LN2)
    z = (np.arange(n + 1) - n / 2.0) / math.sqrt(n)
    omega = np.exp(-(z ** 2) / (2.0 * vs))
    mine = equilibrium(omega, p, N, theta)
    ref = exact_moments_estimate(
        n, N, omega_layers(n, vs, 0.0, "sqrt"), logB, math.log(theta) - n * LN2
    )
    # omega_layers uses trait sqrt with z*=0, same z. alpha encoding matches.
    gap = abs(mine["D"] - ref["D_bits"])
    if gap > 1e-8:
        raise RuntimeError(f"wrapper disagrees with the Hamming solver by {gap}")

    flat = equilibrium(np.ones(3), np.array([0.2, 0.5, 0.3]), N, theta)
    if abs(flat["D"]) > 1e-8 or abs(flat["C"]) > 1e-8:
        raise RuntimeError(f"neutral equilibrium is not zero: {flat['D']}, {flat['C']}")

    z3 = np.array([-1.0, 0.0, 1.0])
    omega = stabilizing_omega(z3, 1.0, 0.25, 0.0)
    p = np.array([0.2, 0.5, 0.3])
    base = equilibrium(omega, p, N, theta)
    perm = [2, 0, 1]
    swapped = equilibrium(omega[perm], p[perm], N, theta)
    if abs(base["eta"] - swapped["eta"]) > 1e-8:
        raise RuntimeError("permutation invariance failed")

    # Weak selection: η → 4N/θ, independent of p.
    limit = 4.0 * N / theta
    for beta in (0.02, 0.005):
        om = stabilizing_omega(z3, beta, 0.25, 0.0)
        etas = []
        for r in (0.2, 0.5, 0.8):
            pp = np.array([(1 - r) / 2, r, (1 - r) / 2])
            etas.append(equilibrium(om, pp, N, theta)["eta"])
        spread = max(etas) - min(etas)
        print(
            f"  weak β={beta}: η={np.mean(etas):.4f} spread={spread:.4f} "
            f"limit 4N/θ={limit:.4f}"
        )


def pilot() -> tuple[list[dict], list[dict]]:
    N, theta, vs = 50.0, 4.0, 0.25
    z = np.array([-1.0, 0.0, 1.0])
    rs = np.linspace(0.05, 0.95, 19)
    betas = (0.05, 0.5, 2.0)
    print("stabilizing pilot  P=3  z=(-1,0,1)  optimum at the middle class")

    def p_stab(r):
        return probability(z, [1], r, "uniform", "stabilizing")

    stab_rows = []
    for beta in betas:
        omega = stabilizing_omega(z, beta, vs, 0.0)
        for r in rs:
            rec = equilibrium(omega, p_stab(r), N, theta)
            # Independent quadrature at a few r.
            quad = None
            if min(abs(r - target) for target in (0.05, 0.5, 0.95)) < 1e-9:
                quad = gauss_jacobi_p3(omega, p_stab(r), N, theta, deg=40)
            stab_rows.append({"beta": beta, "r": float(r), **rec, "quad": quad})
            if quad is not None:
                print(
                    f"  β={beta:g} r={r:.2f}  D={rec['D']:.6f} (quad {quad['D']:.6f})  "
                    f"C={rec['C']:.6e}  η={rec['eta']:.6f}  |ΔD|={abs(rec['D']-quad['D']):.2e}"
                )
        vals = np.array([row["eta"] for row in stab_rows if row["beta"] == beta])
        errs = np.array([row["eta_err"] for row in stab_rows if row["beta"] == beta])
        print(f"  β={beta:g}  η(r) is {trend(rs, vals, errs)}  "
              f"from {vals[0]:.4f} to {vals[-1]:.4f}")

    print("directional pilot  optimum = phenotype 3")
    dir_rows = []
    modes = ("uniform", "high", "low")
    for mode in modes:
        def p_dir(r, mode=mode):
            return probability(z, [2], r, mode, "directional")

        for beta in betas:
            omega = directional_omega(z, beta)
            etas, errs = [], []
            for r in rs:
                rec = equilibrium(omega, p_dir(r), N, theta)
                dir_rows.append({"mode": mode, "beta": beta, "r": float(r), **rec})
                etas.append(rec["eta"])
                errs.append(rec["eta_err"])
            etas = np.array(etas)
            print(
                f"  {mode:8s} β={beta:g}  η is {trend(rs, etas, np.array(errs))}  "
                f"from {etas[0]:.4f} to {etas[-1]:.4f}"
            )
    save_plots(
        [{"beta": r["beta"], "r": r["r"], "D": r["D"], "C": r["C"], "eta": r["eta"]} for r in stab_rows],
        betas,
        "robustness_stabilizing",
        r"Stabilizing, $V_s=0.25$, optimum at $z=0$",
    )
    # Directional figure: uniform allocation, same three β.
    save_plots(
        [r for r in dir_rows if r["mode"] == "uniform"],
        betas,
        "robustness_directional",
        r"Directional, $\omega=e^{\beta z}$, symmetric flanks",
    )
    save_allocation_plot(dir_rows, betas)
    return stab_rows, dir_rows


def save_allocation_plot(dir_rows: list[dict], betas) -> None:
    """η against optimal weight for the three non-optimal allocations."""
    FIG.mkdir(parents=True, exist_ok=True)
    styles = {"uniform": ("#1d4ed8", "-"), "high": ("#047857", "--"), "low": ("#9f1239", ":")}
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.5), sharey=False)
    for ax, beta in zip(axes, betas):
        for mode, (color, ls) in styles.items():
            sub = [r for r in dir_rows if r["mode"] == mode and r["beta"] == beta]
            ax.plot(
                [r["r"] for r in sub],
                [r["eta"] for r in sub],
                ls,
                color=color,
                lw=1.8,
                label=mode,
            )
        ax.set_title(rf"$\beta={beta:g}$")
        ax.set_xlabel(r"optimal-phenotype weight $r$")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel(r"$\eta_{\mathrm{maint}}$")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(r"Directional, three allocations of $1-r$", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "robustness_directional_allocations_eta.pdf", bbox_inches="tight")
    fig.savefig(FIG / "robustness_directional_allocations_eta.png", bbox_inches="tight")
    plt.close(fig)


def grid(stab_rows, dir_rows) -> list[dict]:
    """Broader (P, N, θ, β, landscape, allocation) classification."""
    summary = []
    rs = np.linspace(0.1, 0.9, 9)
    Ns = (10.0, 20.0, 50.0, 100.0)
    thetas = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
    betas = (0.05, 0.5, 2.0)
    for P in (3, 4, 5):
        z = np.linspace(-(P - 1) / 2.0, (P - 1) / 2.0, P)
        # Class optimum: a grid point. Between: midway of the two central classes.
        if P % 2 == 1:
            class_opt = [P // 2]
            between = [P // 2 - 1, P // 2]  # two classes; combined weight r, equal split
            z_between = 0.5 * (z[between[0]] + z[between[1]])
        else:
            class_opt = [P // 2]  # one of the two central classes
            between = [P // 2 - 1, P // 2]
            z_between = 0.5 * (z[between[0]] + z[between[1]])
        landscapes = [
            ("stabilizing-class", "stabilizing", class_opt, lambda b, zz=z, io=class_opt[0]: stabilizing_omega(zz, b, 0.25, float(zz[io]))),
            ("stabilizing-between", "stabilizing", between, lambda b, zz=z, zb=z_between: stabilizing_omega(zz, b, 0.25, zb)),
            ("directional", "directional", [P - 1], lambda b, zz=z: directional_omega(zz, b)),
        ]
        for name, kind, opt, omega_fn in landscapes:
            for mode in ("uniform", "high", "low"):
                for N in Ns:
                    for theta in thetas:
                        for beta in betas:
                            omega = omega_fn(beta)
                            etas, errs, Ds, Cs = [], [], [], []
                            ok = True
                            for r in rs:
                                # Combined optimal weight r. Individual class gets r/|opt|.
                                p = probability(z, opt, float(r), mode, kind if kind != "stabilizing" else "stabilizing")
                                try:
                                    rec = equilibrium(omega, p, N, theta)
                                except Exception:
                                    ok = False
                                    break
                                if not rec["in_bracket"] or rec["C"] <= 0 or rec["D"] < -1e-8:
                                    ok = False
                                    break
                                etas.append(rec["eta"])
                                errs.append(rec["eta_err"])
                                Ds.append(rec["D"])
                                Cs.append(rec["C"])
                            if not ok:
                                label = "inconclusive"
                                eta0 = eta1 = float("nan")
                            else:
                                label = trend(rs, np.array(etas), np.array(errs))
                                eta0, eta1 = etas[0], etas[-1]
                            summary.append({
                                "landscape": name,
                                "P": P,
                                "mode": mode,
                                "N": N,
                                "theta": theta,
                                "beta": beta,
                                "trend": label,
                                "eta_lo": eta0,
                                "eta_hi": eta1,
                            })
    # Same p_opt, different non-optimal allocation: does η agree?
    print("same optimal weight, different non-optimal allocation")
    z = np.array([-1.5, -0.5, 0.5, 1.5])
    omega = directional_omega(z, 1.0)
    for r in (0.2, 0.5, 0.8):
        etas = {}
        for mode in ("uniform", "high", "low"):
            p = probability(z, [3], r, mode, "directional")
            etas[mode] = equilibrium(omega, p, 50.0, 4.0)["eta"]
        print(f"  P=4 directional β=1 r={r:.1f}  " + "  ".join(f"{k}={v:.4f}" for k, v in etas.items()))
    rng = Generator(PCG64(7))
    cloud = []
    for _ in range(40):
        p = rng.dirichlet((1.0, 1.0, 1.0, 1.0))
        rec = equilibrium(omega, p, 50.0, 4.0)
        cloud.append((float(p[3]), rec["eta"]))
    return summary, cloud


def write_summary(summary: list[dict]) -> None:
    path = HERE / "redundancy_grid.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    from collections import Counter
    counts = Counter(row["trend"] for row in summary)
    print("grid trends", dict(counts), "of", len(summary))
    print(f"wrote {path}")


def main() -> None:
    print("validation")
    validate_wrapper()
    stab, direc = pilot()
    print("parameter grid")
    summary, cloud = grid(stab, direc)
    write_summary(summary)
    # How much does η vary among random p with similar optimal weight?
    cloud.sort()
    print("random Dirichlet cloud, directional P=4, β=1, N=50, θ=4")
    bins = [(0.05, 0.2), (0.4, 0.6), (0.75, 0.95)]
    for lo, hi in bins:
        vals = [e for r, e in cloud if lo <= r <= hi]
        if vals:
            print(f"  p_opt in [{lo},{hi}]: n={len(vals)} η {min(vals):.3f}–{max(vals):.3f}")
    print(f"figures in {FIG}")


if __name__ == "__main__":
    main()
