#!/usr/bin/env python3
"""Derivative identity and the first p-dependent correction to η_maint.

Fitness stays fixed along p(r). For an observable f that does not depend on r,

    d/dr E_ψ[f] = θ Cov_ψ(f, s),   s = Σ_j p'_j(r) log Y_j.

Also d log Z / dr = θ (E_ψ[s] − E_φ[s]), with E_φ[log Y_j] = ψ(θ p_j) − ψ(θ).

The weak-selection expansion at fixed N, θ is

    η = (4N/θ) [ 1 + β (δ_D − δ_C) + O(β²) ],

where the O(β) coefficient is the first piece that can depend on p.
ω_j = exp(β a_j), μ = Σ Y_j a_j, v = Var_Y(a), κ3 = third cumulant of a under Y.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import digamma, roots_jacobi

from redundancy_maint import (
    LN2,
    directional_omega,
    equilibrium,
    probability,
    stabilizing_omega,
)

N = 50.0
THETA = 4.0
VS = 0.25
Z = np.array([-1.0, 0.0, 1.0])


def dirichlet_sample_moments(omega, p, theta, deg=64):
    """Gauss–Jacobi nodes for Dir(θ p) on the 3-simplex, plus the selected tilt."""
    omega = np.asarray(omega, dtype=float)
    omega = omega / omega.max()
    a = theta * np.asarray(p, dtype=float)
    sticks = []
    rights = [a[1] + a[2], a[2]]
    lefts = [a[0], a[1]]
    for b, c in zip(lefts, rights):
        t, w = roots_jacobi(deg, c - 1.0, b - 1.0)
        x = np.clip(0.5 * (t + 1.0), 1e-15, 1 - 1e-15)
        sticks.append((x, w / w.sum()))
    (x1, w1), (x2, w2) = sticks
    X1, X2 = np.meshgrid(x1, x2, indexing="ij")
    wt = np.multiply.outer(w1, w2).ravel()
    y1 = X1.ravel()
    y2 = ((1.0 - X1) * X2).ravel()
    y3 = 1.0 - y1 - y2
    Y = np.stack([y1, y2, y3], axis=1)
    return omega, Y, wt


def posterior(omega, Y, wt, N):
    mean_w = np.maximum(Y @ omega, 1e-300)
    log_w = np.log(mean_w)
    log_tilt = (2.0 * N) * log_w
    mx = float(log_tilt.max())
    tilted = wt * np.exp(log_tilt - mx)
    post = tilted / tilted.sum()
    log_omega = np.log(omega)
    y_prime = Y * omega / mean_w[:, None]
    cost = (np.sum(y_prime * log_omega, axis=1) - log_w) / LN2
    return post, log_w, cost, mean_w


def e_phi_s(p, p_prime, theta):
    return float(np.sum(p_prime * (digamma(theta * p) - digamma(theta))))


def path_derivatives(omega, p, p_prime, N, theta, deg=64):
    omega, Y, wt = dirichlet_sample_moments(omega, p, theta, deg=deg)
    post, log_w, cost, _ = posterior(omega, Y, wt, N)
    s = Y @ p_prime  # Σ p'_j log Y_j is not this
    s = np.sum(p_prime * np.log(Y), axis=1)
    def cov(f):
        return float(post @ (f * s)) - float(post @ f) * float(post @ s)
    d_logW = theta * cov(log_w)
    d_cost = theta * cov(cost)
    d_logZ = theta * (float(post @ s) - e_phi_s(p, p_prime, theta))
    dD = (2.0 * N * d_logW - d_logZ) / LN2
    return dD, d_cost


def finite_difference(omega, p_of_r, r, N, theta, dr=1e-4):
    hi = equilibrium(omega, p_of_r(r + dr), N, theta)
    lo = equilibrium(omega, p_of_r(r - dr), N, theta)
    return (hi["D"] - lo["D"]) / (2 * dr), (hi["C"] - lo["C"]) / (2 * dr), hi, lo


def check_identity():
    print("covariance identity versus central differences")
    cases = []
    for beta in (0.05, 0.5, 2.0):
        for r in (0.2, 0.5, 0.8):
            cases.append(("stabilizing", beta, r, stabilizing_omega(Z, beta, VS, 0.0),
                          lambda rr: probability(Z, [1], rr, "uniform", "stabilizing"),
                          np.array([-0.5, 1.0, -0.5])))
            cases.append(("directional", beta, r, directional_omega(Z, beta),
                          lambda rr: probability(Z, [2], rr, "uniform", "directional"),
                          np.array([-0.5, -0.5, 1.0])))
    worst = 0.0
    for name, beta, r, omega, p_of_r, p_prime in cases:
        p = p_of_r(r)
        dD, dC = path_derivatives(omega, p, p_prime, N, THETA)
        fdD, fdC, _, _ = finite_difference(omega, p_of_r, r, N, THETA)
        relD = abs(dD - fdD) / max(abs(fdD), 1e-8)
        relC = abs(dC - fdC) / max(abs(fdC), 1e-8)
        worst = max(worst, relD, relC)
        print(
            f"  {name:12s} β={beta:g} r={r:.1f}  "
            f"dD/dr cov={dD: .4f} fd={fdD: .4f}  "
            f"dC/dr cov={dC: .6f} fd={fdC: .6f}"
        )
    print(f"  worst relative gap {worst:.2e}")


def neutral_moments(a, p, theta, deg=80):
    """Expectations of μ, v, κ3 under φ* = Dir(θ p), from the same quadrature."""
    omega = np.exp(a - np.max(a))  # unused for the neutral measure
    _, Y, wt = dirichlet_sample_moments(np.ones(3), p, theta, deg=deg)
    # discrete cumulants of the fitness coefficient under the empirical Y
    m1 = Y @ a
    m2 = Y @ (a ** 2)
    m3 = Y @ (a ** 3)
    mu = m1
    v = m2 - mu ** 2
    kappa3 = m3 - 3.0 * mu * m2 + 2.0 * mu ** 3
    def ex(f):
        return float(wt @ f)
    return {
        "var_mu": ex(mu ** 2) - ex(mu) ** 2,
        "cov_mu_v": ex(mu * v) - ex(mu) * ex(v),
        "skew": ex((mu - ex(mu)) ** 3),
        "E_v": ex(v),
        "E_k3": ex(kappa3),
    }


def correction(a, p, theta, N):
    mom = neutral_moments(a, p, theta)
    var = mom["var_mu"]
    cov = mom["cov_mu_v"]
    skew = mom["skew"]
    ek3 = mom["E_k3"]
    # δ_D − δ_C, see the expansion notes in the docstring of this file.
    delta = (
        (cov / var) * (1.0 - (2.0 * N) / theta)
        + ((4.0 * N) / 3.0) * (skew / var)
        - (2.0 / (3.0 * theta)) * (ek3 / var)
    )
    return delta, mom


def check_expansion():
    print("weak-selection correction  η ≈ (4N/θ)[1 + β δ + O(β²)]")
    limit = 4.0 * N / THETA
    # Stabilizing: log ω = −β z²/(2 Vs) = −β * 2 z², so a = (0, 2, 0) up to a constant
    # (the two flanks share a fitness 2 log-units below the optimum at Vs=0.25).
    a_stab = np.array([-2.0, 0.0, -2.0])
    a_dir = np.array([-1.0, 0.0, 1.0])
    for name, a, opt, kind in (
        ("stabilizing", a_stab, [1], "stabilizing"),
        ("directional", a_dir, [2], "directional"),
    ):
        print(f"  {name}")
        for r in (0.2, 0.5, 0.8):
            p = probability(Z, opt, r, "uniform", kind)
            delta, mom = correction(a, p, THETA, N)
            # Compare at two small β. For stabilizing, a already includes the Vs factor,
            # and ω = exp(β_user * a). For directional, a = z, same.
            bits = []
            for beta in (0.002, 0.005):
                if name == "stabilizing":
                    omega = stabilizing_omega(Z, beta, VS, 0.0)
                else:
                    omega = directional_omega(Z, beta)
                eta = equilibrium(omega, p, N, THETA)["eta"]
                slope = (eta - limit) / beta
                bits.append((beta, eta, slope))
            b1, e1, s1 = bits[0]
            b2, e2, s2 = bits[1]
            print(
                f"    r={r:.1f}  predicted β-slope {limit * delta: .3f}  "
                f"measured at β={b1}: {s1: .3f}   at β={b2}: {s2: .3f}  "
                f"(Ev={mom['E_v']:.4f}, Varμ={mom['var_mu']:.4f})"
            )


if __name__ == "__main__":
    check_identity()
    check_expansion()
