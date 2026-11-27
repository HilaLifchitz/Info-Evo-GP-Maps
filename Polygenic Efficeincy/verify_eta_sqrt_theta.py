#!/usr/bin/env python3
"""Independent verification of equilibrium information, cost, and η_maint(n).

Haploid Wright–Fisher diffusion, symmetric parent-independent mutation,
Gaussian stabilizing selection, variance-normalized additive phenotype.
The diffusion potential is V = −2N log W, so the equilibrium weight is W^{2N}.
Haploid efficiency still divides by N⟨C⟩ (k = 1), not by 2N.

Phenotype classes are Hamming weights k = 0, …, n:

    z_k = (k − n/2) / sqrt(n)
    s_k = log ω_k = −(z_k − z*)² / (2 V_s)
    W(y) = Σ_k y_k ω_k
    S(y) = Σ_k y_k s_k          # mean log-fitness, not log W

Neutral law on class frequencies:

    Y ~ Dirichlet(α_0, …, α_n),   α_k = θ * binom(n, k) / 2^n
    Σ α_k = θ

Selected law:

    ψ(y) = W(y)^{2N} φ(y) / Z,   Z = E_φ[W(Y)^{2N}]

Information (bits) and selection cost (bits):

    D* = (2N E_ψ[log W] − log Z) / log 2
    y'_k = y_k ω_k / W
    C(y) = (S(y') − log W) / log 2 = KL(y' ‖ y)     # bits
    η = D* / (N ⟨C⟩_*)          # haploid k = 1

Numerical method
----------------
Because N is an integer, W^m has a finite Dirichlet moment. With

    f_k(t) = Σ_{r=0}^{d} (α_k)_r (ω_k t)^r / r!

the product F = Π_k f_k satisfies

    E[W^m] = m! [t^m] F / (θ)_m ,   m ≤ d.

All moments up to the truncation degree are therefore one truncated
polynomial product (dynamic programming / convolution), not an enumeration
of compositions.

log W, for 0 < W ≤ 1 (every ω_k ≤ 1), is the Mercator series

    log W = − Σ_{m≥1} (1 − W)^m / m

so

    E[W^N log W] = − Σ_{m≥1} m^{−1} E[W^N (1−W)^m]

and each E[W^N (1−W)^m] is a finite alternating combination of the moments
already computed. The remainder after M terms satisfies

    |R_M| ≤ E[W^{N−1} (1−W)^{M+1}] / (M+1)

which is reported explicitly.

The post-selection mean log-fitness uses a first-order mark on each
factor, ω_k ↦ ω_k e^{ε s_k}. If P + ε D is the product,

    ∂_ε E[W_ε^N] |_{ε=0} = N E[A W^{N−1}],   A = Σ y_k ω_k s_k = W S(y')

so ⟨A/W⟩_ψ = E[A W^{N−1}] / Z is computed independently of ⟨log W⟩_ψ.

Nothing here reads eta_maint_boltzmann.py. A Gauss–Jacobi stick-breaking
quadrature (n=4) and a seeded Dirichlet importance sample (n=4 and n=16)
are separate checks.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np
from numpy.random import Generator, PCG64

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "figures"
CSV_PATH = HERE / "eta_sqrt_theta_verification.csv"

NS = (4, 8, 16, 32, 64, 100)
N_POP = 50
# Boltzmann weight W^{2N}. The efficiency denominator stays N for haploids.
SELECTION_POWER = 2 * N_POP
THETA = mp.mpf(4)
VS = mp.mpf("0.0625")
Z_STAR = mp.mpf(0)
BETA = mp.mpf(1)  # full selection; ω_β = ω^β

# Previously reported values. Unverified references, not targets.
REPORTED = {
    4: (7.64606, 0.051056, 2.99518),
    8: (8.71260, 0.049334, 3.53206),
    16: (9.37511, 0.048605, 3.85768),
    32: (9.75505, 0.048164, 4.05075),
    64: (9.83959, 0.047839, 4.11363),
    100: (9.70170, 0.047643, 4.07264),
}

SEED = 20261110


def rising_factorial_series(alpha: mp.mpf, omega: mp.mpf, degree: int) -> list[mp.mpf]:
    """Coefficients of Σ_r (α)_r (ω t)^r / r! through degree `degree`."""
    coeffs = [mp.mpf(0)] * (degree + 1)
    coeffs[0] = mp.mpf(1)
    term = mp.mpf(1)
    for r in range(1, degree + 1):
        term *= (alpha + (r - 1)) * omega / r
        coeffs[r] = term
    return coeffs


def convolve(a: list[mp.mpf], b: list[mp.mpf], degree: int) -> list[mp.mpf]:
    out = [mp.mpf(0)] * (degree + 1)
    for i, ai in enumerate(a):
        if ai == 0:
            continue
        jmax = min(degree - i, len(b) - 1)
        for j in range(jmax + 1):
            bj = b[j]
            if bj != 0:
                out[i + j] += ai * bj
    return out


def class_parameters(n: int, theta: mp.mpf, vs: mp.mpf, z_star: mp.mpf, beta: mp.mpf):
    """α_k, z_k, s_k, ω_k^β. ω here is already the selected fitness ω^β."""
    half = mp.mpf(n) / 2
    sqrt_n = mp.sqrt(n)
    alpha = []
    z = []
    s = []
    omega = []
    binom = mp.mpf(1)
    for k in range(n + 1):
        if k > 0:
            binom *= mp.mpf(n - k + 1) / k
        ak = theta * binom / mp.power(2, n)
        zk = (k - half) / sqrt_n
        sk = -((zk - z_star) ** 2) / (2 * vs)
        wk = mp.e ** (beta * sk)
        alpha.append(ak)
        z.append(zk)
        s.append(sk)
        omega.append(wk)
    return alpha, z, s, omega


def moment_polynomials(alpha, s, omega, degree: int):
    """Return (P, D) so [t^m] P and [t^m] D build E[W^m] and ∂_ε E[W_ε^m]."""
    degree = int(degree)
    p = [mp.mpf(1)] + [mp.mpf(0)] * degree
    d = [mp.mpf(0)] * (degree + 1)
    for ak, sk, wk in zip(alpha, s, omega):
        a = rising_factorial_series(ak, wk, degree)
        # (ω e^{ε s})^r = ω^r (1 + ε r s + O(ε²)), so the ε-coefficient is r s a_r.
        b = [sk * r * a[r] for r in range(degree + 1)]
        p_a = convolve(p, a, degree)
        d_a = convolve(d, a, degree)
        p_b = convolve(p, b, degree)
        d = [d_a[i] + p_b[i] for i in range(degree + 1)]
        p = p_a
    return p, d


def rising(theta: mp.mpf, m: int) -> mp.mpf:
    out = mp.mpf(1)
    for i in range(m):
        out *= theta + i
    return out


def moments_from_polynomial(p: list[mp.mpf], d: list[mp.mpf], theta: mp.mpf):
    """mu[m] = E[W^m], nu[m] = E[A W^{m-1}] for m≥1 (nu[0] unused)."""
    degree = len(p) - 1
    mu = [mp.mpf(0)] * (degree + 1)
    nu = [mp.mpf(0)] * (degree + 1)
    fact = mp.mpf(1)
    poch = mp.mpf(1)
    mu[0] = mp.mpf(1)
    for m in range(1, degree + 1):
        fact *= m
        poch *= theta + (m - 1)
        mu[m] = fact * p[m] / poch
        # ∂_ε E[W_ε^m] = m E[A W^{m-1}] = m! [t^m] D / (θ)_m
        nu[m] = fact * d[m] / poch / m
    return mu, nu


def _pow_deviation_moment(mu: list[mp.mpf], power: int, center: mp.mpf, expand: int):
    """E[W^power (W − center)^expand], and the largest absolute addend.

    The binomial sum alternates. Callers keep `expand` small (a few dozen)
    so the lost digits stay far below the working precision.
    """
    acc = mp.mpf(0)
    max_abs = mp.mpf(0)
    binom = mp.mpf(1)
    for j in range(expand + 1):
        add = binom * mu[power + j] * ((-center) ** (expand - j))
        acc += add
        max_abs = max(max_abs, abs(add))
        binom *= mp.mpf(expand - j) / (j + 1)
    return acc, max_abs


def log_moment(mu: list[mp.mpf], n_pop: int, tol: mp.mpf):
    """E[W^N log W] by a Taylor expansion of log about E_ψ[W].

    μ = E_ψ[W] = E[W^{N+1}]/E[W^N] lies near 1 for these parameters, and
    W ≤ 1 < 2μ, so u = W/μ − 1 ∈ (−1, 1) and

        log W = log μ + Σ_{m≥1} (−1)^{m+1} u^m / m.

    The linear term vanishes. The tail is bounded by splitting at W = μ/2:

    * on W ≥ μ/2 one has |u| ≤ 1/2, so the Taylor remainder is at most
      2^{−M}/(M+1) and contributes at most Z · 2^{−M}/(M+1);
    * on W < μ/2, |remainder| ≤ 2 log(μ/W), and W^N log(μ/W) is maximized
      at the right endpoint, contributing at most 2 (μ/2)^N log 2.

    Returns (value, terms_used, tail_bound, cancellation_digits).
    """
    n_pop = int(n_pop)
    degree = len(mu) - 1
    if degree < n_pop + 2:
        raise RuntimeError(f"degree {degree} is too small for N={n_pop}")
    center = mu[n_pop + 1] / mu[n_pop]
    if not (center > mp.mpf("0.5")):
        raise RuntimeError(f"E_ψ[W] = {center} is not above 1/2; the tail split assumes it.")
    # |u| ≤ 1/2 on W ≥ center/2 only if the upper end 1/center − 1 ≤ 1/2,
    # i.e. center ≥ 2/3. Selection puts the mean well above that.
    if center < mp.mpf("2") / 3:
        raise RuntimeError(f"E_ψ[W] = {center} is below 2/3; tighten the tail split.")

    total = mp.log(center) * mu[n_pop]
    worst_cancel = mp.mpf(0)
    used = 0
    prev = mp.mpf("inf")
    max_m = min(degree - n_pop, 40)
    for m in range(1, max_m + 1):
        raw, max_add = _pow_deviation_moment(mu, n_pop, center, m)
        term = ((-1) ** (m + 1)) * raw / (m * (center**m))
        if raw != 0:
            lost = mp.log10(max_add / abs(raw))
            worst_cancel = max(worst_cancel, lost)
            if lost > mp.mp.dps - 12:
                break
        # Past the convergent regime the binomial sum is rounding noise and
        # the absolute term starts to grow. Drop that term.
        if m >= 12 and abs(term) > prev * 10:
            break
        total += term
        used = m
        prev = abs(term)
        # Keep going through m=36 when the digits allow it: that is what
        # makes the |u|≤1/2 remainder bound smaller than 10^{-15} Z.
        if m >= 36 and abs(term) <= tol:
            break
    if used < 12:
        raise RuntimeError(f"centered log series stopped at m={used}")

    z_norm = mu[n_pop]
    # |R_M(u)| ≤ |u|^{M+1}/((M+1)(1−|u|)) ≤ 2^{−M}/(M+1) for |u|≤1/2.
    main = z_norm * mp.power(2, -used) / (used + 1)
    # On W<μ/2, |R|≤2 log(μ/W) and W^N log(μ/W) ≤ (μ/2)^N log 2.
    rare = 2 * mp.power(center / 2, n_pop) * mp.log(2)
    tail = main + rare
    return total, used, tail, worst_cancel


def neutral_moments(alpha, z, theta: mp.mpf):
    """Exact Dirichlet moments of m = Σ Y_k z_k and v = Σ Y_k (z_k − m)²."""
    p = [a / theta for a in alpha]
    mean_z = sum(pk * zk for pk, zk in zip(p, z))
    second = sum(pk * zk * zk for pk, zk in zip(p, z))
    # Var(Σ Y z) = 1/(θ+1) * (E_p[z²] − E_p[z]²)
    var_m = (second - mean_z**2) / (theta + 1)
    # v = Σ Y z² − m², so E[v] = E_p[z²] − E[m²]
    mean_v = second - (var_m + mean_z**2)
    return mean_z, var_m, mean_v


def compute_one(n: int, degree: int, beta: mp.mpf = BETA) -> dict:
    alpha, z, s, omega = class_parameters(n, THETA, VS, Z_STAR, beta)
    alpha_sum = sum(alpha)
    mean_z, var_m, mean_v = neutral_moments(alpha, z, THETA)
    # log ω_k = β s_k. The cost uses that logarithm, not the β=1 coefficient.
    log_omega = [beta * sk for sk in s]
    p, d = moment_polynomials(alpha, log_omega, omega, degree)
    mu, nu = moments_from_polynomial(p, d, THETA)
    if degree < SELECTION_POWER + 2:
        raise RuntimeError(f"degree {degree} is too small for power {SELECTION_POWER}")
    if any(not (0 < mu[m] <= 1) for m in range(1, SELECTION_POWER + 1)):
        # W ≤ 1 so moments lie in (0, 1]. Allow a tiny overshoot from rounding.
        for m in range(1, SELECTION_POWER + 1):
            if mu[m] > 1 and mu[m] - 1 > mp.mpf(10) ** (-(mp.mp.dps // 2)):
                raise RuntimeError(f"moment E[W^{m}] = {mu[m]} is outside (0, 1]")
            if mu[m] <= 0:
                raise RuntimeError(f"moment E[W^{m}] = {mu[m]} is not positive")

    tol = mp.mpf(10) ** (-(mp.mp.dps - 8))
    e_wlog, n_terms, tail, cancel = log_moment(mu, SELECTION_POWER, tol)
    z_norm = mu[SELECTION_POWER]
    # E_ψ[log W] = E[W^{2N} log W] / Z
    e_log = e_wlog / z_norm
    log_z = mp.log(z_norm)
    d_nats = SELECTION_POWER * e_log - log_z
    d_bits = d_nats / mp.log(2)

    # ⟨A/W⟩_ψ = E[A W^{2N-1}] / Z, and A/W = S(y')
    e_s_prime = nu[SELECTION_POWER] / z_norm
    e_cost_nats = e_s_prime - e_log
    e_cost_bits = e_cost_nats / mp.log(2)
    # Haploid: divide by N⟨C⟩, not by 2N⟨C⟩.
    eta = d_bits / (N_POP * e_cost_bits)

    return {
        "n": n,
        "beta": beta,
        "alpha_sum": alpha_sum,
        "mean_z": mean_z,
        "var_m": var_m,
        "mean_v": mean_v,
        "Z": z_norm,
        "logZ": log_z,
        "E_logW": e_log,
        "E_S_prime": e_s_prime,
        "D_nats": d_nats,
        "D_bits": d_bits,
        "cost_bits": e_cost_bits,
        "eta": eta,
        "series_terms": n_terms,
        "series_tail": tail,
        "series_cancel_digits": cancel,
        "degree": degree,
        "dps": mp.mp.dps,
        "s": s,
        "omega": omega,
        "alpha": alpha,
        "z": z,
    }


def gauss_jacobi_expectation_n4(n_quad: int, beta: mp.mpf = BETA) -> dict:
    """Tensor-product Gauss–Jacobi stick-breaking quadrature for n=4.

    Independent of the polynomial product. The integrand W^N and W^N log W
    is smooth; the Beta weights sit in the Jacobi quadrature.
    """
    from scipy.special import roots_jacobi

    n = 4
    alpha, z, s, omega = class_parameters(n, THETA, VS, Z_STAR, beta)
    # Four stick-breaking Betas. The last frequency is the remainder.
    # B_i ~ Beta(α_i, sum_{j>i} α_j)
    tails = []
    running = mp.mpf(0)
    for ak in alpha:
        running += ak
    # right mass after each break
    right = []
    acc = THETA
    for ak in alpha[:-1]:
        acc -= ak
        right.append(acc)

    nodes = []
    weights = []
    log_bnorm = []
    for ak, bk in zip(alpha[:-1], right):
        # ∫_{-1}^1 (1−x)^{β−1} (1+x)^{α−1} f dx, then map x=(1+t)/2
        xs, ws = roots_jacobi(n_quad, float(bk) - 1.0, float(ak) - 1.0)
        nodes.append(xs)
        weights.append(ws)
        log_bnorm.append(float(mp.log(mp.beta(ak, bk))))

    # Precompute float fitness
    w = np.array([float(wk) for wk in omega], dtype=np.float64)
    sk = np.array([float(x) for x in s], dtype=np.float64)
    ln2 = math.log(2.0)

    # Recursive accumulation over the 4 dimensions to avoid a  n^4 Python loop
    # of mpmath. Float64 is the independent check; agreement is to ~1e-8 or so.
    z_acc = 0.0
    wlog_acc = 0.0
    aw_acc = 0.0  # E[A W^{N-1}]

    def rec(dim, log_wt, prefix_prod, y_so_far):
        nonlocal z_acc, wlog_acc, aw_acc
        if dim == 4:
            y = y_so_far + [prefix_prod]
            yy = np.asarray(y, dtype=np.float64)
            mean_w = float(yy @ w)
            if mean_w <= 0.0:
                return
            # quadrature weight already includes the jacobi integral; divide by B(α,β)
            weight = math.exp(log_wt)
            wn = mean_w**SELECTION_POWER
            z_acc += weight * wn
            wlog_acc += weight * wn * math.log(mean_w)
            a = float(yy @ (w * sk))
            aw_acc += weight * (mean_w ** (SELECTION_POWER - 1)) * a
            return
        xs = nodes[dim]
        ws = weights[dim]
        # I = 2^{1-α-β} Σ w_i g((1+x)/2) / B(α,β)
        # 2^{1-α-β} / B = exp( (1-α-β) log 2 - log B )
        ak = float(alpha[dim])
        bk = float(right[dim])
        scale = (1.0 - ak - bk) * math.log(2.0) - log_bnorm[dim]
        for x, wj in zip(xs, ws):
            b = 0.5 * (1.0 + x)
            # guard the endpoints; jacobi nodes are interior
            if b <= 0.0 or b >= 1.0:
                continue
            rec(dim + 1, log_wt + math.log(wj) + scale, prefix_prod * (1.0 - b), y_so_far + [prefix_prod * b])

    rec(0, 0.0, 1.0, [])
    e_log = wlog_acc / z_acc
    e_s = aw_acc / z_acc
    d_bits = (SELECTION_POWER * e_log - math.log(z_acc)) / ln2
    cost = (e_s - e_log) / ln2
    eta = d_bits / (N_POP * cost)
    return {
        "Z": z_acc,
        "D_bits": d_bits,
        "cost_bits": cost,
        "eta": eta,
        "E_logW": e_log,
        "n_quad": n_quad,
    }


def importance_sample(n: int, n_samples: int, seed: int, beta: mp.mpf = BETA) -> dict:
    """Dirichlet importance sampling from φ, weights W^N. Fixed seed.

    Reports ESS. Estimates are not used as the primary values.
    Also checks C_KL(y'‖y) against (S(y') − log W)/log 2 on each draw.
    """
    alpha, z, s, omega = class_parameters(n, THETA, VS, Z_STAR, beta)
    a = np.array([float(ak) for ak in alpha], dtype=np.float64)
    w = np.array([float(wk) for wk in omega], dtype=np.float64)
    sk = np.array([float(x) for x in s], dtype=np.float64)
    rng = Generator(PCG64(seed))
    # Gamma(α, 1). numpy uses shape/scale.
    g = rng.gamma(shape=a, scale=1.0, size=(n_samples, n + 1))
    y = g / g.sum(axis=1, keepdims=True)
    mean_w = y @ w
    log_w = np.log(mean_w)
    log_wt = SELECTION_POWER * log_w
    m = np.max(log_wt)
    wt = np.exp(log_wt - m)
    ess = float(wt.sum() ** 2 / np.sum(wt**2))
    z_hat = float(wt.sum() * math.exp(m) / n_samples)

    # y' and both cost formulas
    y_prime = y * w / mean_w[:, None]
    # KL bits. y is positive a.s. for α>0, but tiny α can underflow to 0 in float64.
    kl = np.full(n_samples, np.nan)
    usable = np.flatnonzero(np.all((y > 0.0) & (y_prime > 0.0), axis=1))
    if usable.size:
        step = max(1, usable.size // 2000)
        for i in usable[::step]:
            kl[i] = float(np.sum(y_prime[i] * np.log2(y_prime[i] / y[i])))
    # log ω, not the β=1 coefficient. At β=1 they coincide.
    s_prime = np.sum(y_prime * np.log(w), axis=1)
    cost_s = (s_prime - log_w) / math.log(2.0)
    finite = np.isfinite(kl) & np.isfinite(cost_s)
    cost_gap = float(np.max(np.abs(kl[finite] - cost_s[finite]))) if finite.any() else float("nan")

    e_log = float(np.sum(wt * log_w) / wt.sum())
    e_cost = float(np.sum(wt * cost_s) / wt.sum())
    d_bits = (SELECTION_POWER * e_log - math.log(z_hat)) / math.log(2.0)
    eta = d_bits / (N_POP * e_cost)
    return {
        "Z": z_hat,
        "D_bits": d_bits,
        "cost_bits": e_cost,
        "eta": eta,
        "ess": ess,
        "ess_frac": ess / n_samples,
        "n_samples": n_samples,
        "cost_formula_max_abs_gap": cost_gap,
        "seed": seed,
    }


def annealed_smc(n: int, particles: int, steps: int, sweeps: int, seed: int) -> dict:
    """Annealed importance sample from φ to ψ, with a Dirichlet-pair rejuvenation.

    Incremental weights are W^{Δβ}. After each reweighting the particles are
    resampled and moved by a Metropolis kernel that leaves ψ_β invariant:
    the neutral full conditional on a random pair of classes, accepted with
    (W'/W)^β. Fixed seed. The minimum incremental ESS is the degeneracy check.
    """
    alpha, _z, s, omega = class_parameters(n, THETA, VS, Z_STAR, BETA)
    a = np.array([float(ak) for ak in alpha], dtype=np.float64)
    wfit = np.array([float(wk) for wk in omega], dtype=np.float64)
    log_omega = np.log(wfit)
    layers = n + 1
    rng = Generator(PCG64(seed))
    g = rng.gamma(shape=a, scale=1.0, size=(particles, layers))
    y = g / g.sum(axis=1, keepdims=True)
    betas = np.linspace(0.0, float(SELECTION_POWER), steps + 1)
    log_z = 0.0
    ess_min = float(particles)
    idx_rows = np.arange(particles)
    for _b0, b1 in zip(betas[:-1], betas[1:]):
        db = betas[1] - betas[0]
        mean_w = np.maximum(y @ wfit, 1e-300)
        lw = db * np.log(mean_w)
        shift = float(lw.max())
        wt = np.exp(lw - shift)
        ess = float(wt.sum() ** 2 / np.sum(wt * wt))
        ess_min = min(ess_min, ess)
        log_z += math.log(float(wt.mean())) + shift
        u0 = rng.random() / particles
        cdf = np.cumsum(wt)
        cdf /= cdf[-1]
        chosen = np.clip(np.searchsorted(cdf, u0 + idx_rows / particles), 0, particles - 1)
        y = y[chosen].copy()
        if b1 <= 0.0 or sweeps <= 0:
            continue
        mean_w = np.maximum(y @ wfit, 1e-300)
        for _ in range(sweeps):
            ii = rng.integers(0, layers, size=particles)
            jj = rng.integers(0, layers, size=particles)
            jj = np.where(ii == jj, (jj + 1) % layers, jj)
            mass = y[idx_rows, ii] + y[idx_rows, jj]
            bi = rng.beta(np.maximum(a[ii], 1e-12), np.maximum(a[jj], 1e-12))
            yi = mass * bi
            yj = mass - yi
            new_w = mean_w + (yi - y[idx_rows, ii]) * wfit[ii] + (yj - y[idx_rows, jj]) * wfit[jj]
            log_acc = b1 * (np.log(np.maximum(new_w, 1e-300)) - np.log(mean_w))
            take = np.log(rng.random(particles)) < log_acc
            rows = idx_rows[take]
            y[rows, ii[take]] = yi[take]
            y[rows, jj[take]] = yj[take]
            mean_w = np.where(take, new_w, mean_w)
    mean_w = np.maximum(y @ wfit, 1e-300)
    log_w = np.log(mean_w)
    y_prime = y * wfit / mean_w[:, None]
    cost = (np.sum(y_prime * log_omega, axis=1) - log_w) / math.log(2.0)
    # KL on draws whose class masses all stayed inside the float range.
    gaps = []
    for i in range(0, particles, max(1, particles // 400)):
        if not np.all((y[i] > 0.0) & (y_prime[i] > 0.0)):
            continue
        kl = float(np.sum(y_prime[i] * np.log2(y_prime[i] / y[i])))
        gaps.append(abs(kl - float(cost[i])))
    e_log = float(log_w.mean())
    e_cost = float(cost.mean())
    d_bits = (SELECTION_POWER * e_log - log_z) / math.log(2.0)
    return {
        "D_bits": d_bits,
        "cost_bits": e_cost,
        "eta": d_bits / (N_POP * e_cost),
        "ess_min": ess_min,
        "ess_frac": ess_min / particles,
        "particles": particles,
        "cost_formula_max_abs_gap": float(max(gaps) if gaps else float("nan")),
        "seed": seed,
    }


def fnum(x, sig=12) -> float:
    return float(mp.nstr(x, sig, strip_zeros=False)) if isinstance(x, mp.mpf) else float(x)


def run_precision_ladder(ns, degrees_by_dps: dict[int, int]) -> list[dict]:
    rows = []
    for dps, degree in degrees_by_dps.items():
        mp.mp.dps = dps
        global THETA, VS, Z_STAR, BETA
        THETA = mp.mpf(4)
        VS = mp.mpf("0.0625")
        Z_STAR = mp.mpf(0)
        BETA = mp.mpf(1)
        for n in ns:
            print(f"  dps={dps} degree={degree} n={n}", flush=True)
            rec = compute_one(n, degree=degree)
            rows.append(rec)
    return rows


def agree(rows: list[dict], key: str) -> dict[int, mp.mpf]:
    """Max absolute spread of `key` across precisions, per n."""
    by_n: dict[int, list] = {}
    for r in rows:
        by_n.setdefault(r["n"], []).append(r[key])
    return {n: max(vals) - min(vals) for n, vals in by_n.items()}


def write_csv(primary: list[dict], spreads: dict[str, dict[int, mp.mpf]], path: Path):
    fields = [
        "n",
        "D_bits",
        "cost_bits",
        "eta",
        "Z",
        "logZ",
        "E_logW",
        "E_S_prime",
        "D_nats",
        "alpha_sum",
        "neutral_mean_m",
        "neutral_var_m",
        "neutral_mean_v",
        "series_terms",
        "series_tail",
        "series_cancel_digits",
        "degree",
        "dps",
        "spread_D",
        "spread_cost",
        "spread_eta",
        "reported_D",
        "reported_cost",
        "reported_eta",
        "abs_diff_D",
        "abs_diff_cost",
        "abs_diff_eta",
        "rel_diff_D",
        "rel_diff_cost",
        "rel_diff_eta",
    ]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in primary:
            n = r["n"]
            rd, rc, reta = REPORTED[n]
            d = fnum(r["D_bits"], 16)
            c = fnum(r["cost_bits"], 16)
            e = fnum(r["eta"], 16)
            w.writerow(
                {
                    "n": n,
                    "D_bits": f"{d:.12g}",
                    "cost_bits": f"{c:.12g}",
                    "eta": f"{e:.12g}",
                    "Z": fnum(r["Z"], 16),
                    "logZ": fnum(r["logZ"], 16),
                    "E_logW": fnum(r["E_logW"], 16),
                    "E_S_prime": fnum(r["E_S_prime"], 16),
                    "D_nats": fnum(r["D_nats"], 16),
                    "alpha_sum": fnum(r["alpha_sum"], 16),
                    "neutral_mean_m": fnum(r["mean_z"], 8),
                    "neutral_var_m": fnum(r["var_m"], 12),
                    "neutral_mean_v": fnum(r["mean_v"], 12),
                    "series_terms": r["series_terms"],
                    "series_tail": fnum(r["series_tail"], 6),
                    "series_cancel_digits": fnum(r["series_cancel_digits"], 6),
                    "degree": r["degree"],
                    "dps": r["dps"],
                    "spread_D": fnum(spreads["D_bits"][n], 6),
                    "spread_cost": fnum(spreads["cost_bits"][n], 6),
                    "spread_eta": fnum(spreads["eta"][n], 6),
                    "reported_D": rd,
                    "reported_cost": rc,
                    "reported_eta": reta,
                    "abs_diff_D": d - rd,
                    "abs_diff_cost": c - rc,
                    "abs_diff_eta": e - reta,
                    "rel_diff_D": (d - rd) / rd,
                    "rel_diff_cost": (c - rc) / rc,
                    "rel_diff_eta": (e - reta) / reta,
                }
            )


def plots(primary: list[dict]):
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
    rows = sorted(primary, key=lambda r: r["n"])
    # P = n+1 phenotype classes, k = 0, ..., n.
    # Even n puts a class at z*=0. Odd n puts the optimum halfway between two classes.
    even = [r for r in rows if r["n"] % 2 == 0]
    odd = [r for r in rows if r["n"] % 2 == 1]
    ps = [r["n"] + 1 for r in rows]
    series = {
        "D": ("D_bits", r"$D_n^*$ (bits)", "equilibrium_information"),
        "C": ("cost_bits", r"$\langle C_n\rangle_*$ (bits)", "equilibrium_cost"),
        "eta": ("eta", r"$\eta_{\mathrm{maint}}^{(n)}$", "maintenance_efficiency"),
    }
    wide = max(ps) / min(ps) > 30
    ticks = [5, 17, 65, 257, 1025, 4097, 16385, 65537]
    for _key, (field, ylabel, stem) in series.items():
        fig, ax = plt.subplots(figsize=(6.6, 4.1))
        if odd:
            ax.plot(
                [r["n"] + 1 for r in even],
                [fnum(r[field]) for r in even],
                "o-",
                color="#1d4ed8",
                lw=2.0,
                ms=4.5,
                label=r"class at $z^*=0$",
            )
            ax.plot(
                [r["n"] + 1 for r in odd],
                [fnum(r[field]) for r in odd],
                "s-",
                color="#c2410c",
                lw=1.5,
                ms=4.0,
                label=r"optimum between classes",
            )
            ax.legend(frameon=False, fontsize=9)
        else:
            ax.plot(
                [r["n"] + 1 for r in even],
                [fnum(r[field]) for r in even],
                "o-",
                color="#1d4ed8",
                lw=2.0,
                ms=5.5,
            )
        ax.set_xlabel(r"$P$, # phenotypes")
        ax.set_ylabel(ylabel)
        if wide:
            ax.set_xscale("log")
        shown = [t for t in ticks if min(ps) <= t <= max(ps)]
        ax.set_xticks(shown)
        if wide:
            ax.set_xticklabels([str(t) for t in shown])
        fig.tight_layout()
        fig.savefig(OUT_DIR / f"{stem}_vs_n.pdf")
        fig.savefig(OUT_DIR / f"{stem}_vs_n.png")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Only n=4 at 40 decimals, plus the quadrature check.",
    )
    args = parser.parse_args()

    if args.quick:
        mp.mp.dps = 40
        global THETA, VS, Z_STAR, BETA
        THETA = mp.mpf(4)
        VS = mp.mpf("0.0625")
        Z_STAR = mp.mpf(0)
        BETA = mp.mpf(1)
        rec = compute_one(4, degree=150)
        print("n=4 quick")
        for k in ("alpha_sum", "mean_z", "var_m", "mean_v", "Z", "D_bits", "cost_bits", "eta", "series_terms", "series_tail", "series_cancel_digits"):
            print(f"  {k}: {rec[k]}")
        q = gauss_jacobi_expectation_n4(28)
        print("quadrature", q)
        return

    # Moments through 2N+40. The centered log series needs that headroom,
    # and about 45 digits cancel, so the working precision stays at 80 or more.
    ladder = {80: 150, 120: 150}
    print("computing moment ladders", flush=True)
    rows = run_precision_ladder(NS, ladder)
    primary = [r for r in rows if r["dps"] == 120]
    spreads = {
        "D_bits": agree(rows, "D_bits"),
        "cost_bits": agree(rows, "cost_bits"),
        "eta": agree(rows, "eta"),
    }
    write_csv(primary, spreads, CSV_PATH)
    plots(primary)

    print("\nneutral checks (exact Dirichlet, dps=120)")
    for r in primary:
        print(
            f"  n={r['n']}: sum α={mp.nstr(r['alpha_sum'], 8)}  "
            f"E[m]={mp.nstr(r['mean_z'], 6)}  Var(m)={mp.nstr(r['var_m'], 8)}  "
            f"E[v]={mp.nstr(r['mean_v'], 8)}"
        )
    print("\nprimary results (dps=120)")
    for r in primary:
        print(
            f"  n={r['n']}: D={mp.nstr(r['D_bits'], 10)}  "
            f"C={mp.nstr(r['cost_bits'], 10)}  η={mp.nstr(r['eta'], 10)}  "
            f"terms={r['series_terms']} tail={mp.nstr(r['series_tail'], 4)}  "
            f"cancel_digits={mp.nstr(r['series_cancel_digits'], 4)}  "
            f"spread_η={mp.nstr(spreads['eta'][r['n']], 4)}"
        )

    print("\nindependent checks", flush=True)
    q = gauss_jacobi_expectation_n4(24)
    ref4 = next(r for r in primary if r["n"] == 4)
    print(
        "  n=4 quadrature "
        f"D={q['D_bits']:.8f} C={q['cost_bits']:.8f} η={q['eta']:.8f} "
        f"(moment D={mp.nstr(ref4['D_bits'], 8)})"
    )
    for n, samples in ((4, 100_000), (16, 100_000)):
        iss = importance_sample(n, samples, SEED + n)
        print(
            f"  n={n} plain IS ess={iss['ess']:.1f} ({iss['ess_frac']:.4f} of {samples}) "
            f"cost-formula gap={iss['cost_formula_max_abs_gap']:.3e} "
            "(ESS too small to certify digits)"
        )
    for n in (4, 16):
        reps = [annealed_smc(n, 8000, 60, 6, SEED + 1000 * n + s) for s in range(4)]
        d = np.array([r["D_bits"] for r in reps])
        c = np.array([r["cost_bits"] for r in reps])
        e = np.array([r["eta"] for r in reps])
        ess = min(r["ess_min"] for r in reps)
        gap_vals = [r["cost_formula_max_abs_gap"] for r in reps if math.isfinite(r["cost_formula_max_abs_gap"])]
        gap = max(gap_vals) if gap_vals else float("nan")
        ref = next(r for r in primary if r["n"] == n)
        gap_txt = f"{gap:.3e}" if math.isfinite(gap) else "n/a (class underflow)"
        print(
            f"  n={n} annealed SMC 4×8000  "
            f"D={d.mean():.4f}±{d.std(ddof=1):.4f}  "
            f"C={c.mean():.5f}±{c.std(ddof=1):.5f}  "
            f"η={e.mean():.4f}±{e.std(ddof=1):.4f}  "
            f"min ESS={ess:.0f}  cost-formula gap={gap_txt}  "
            f"(moment η={mp.nstr(ref['eta'], 8)})"
        )
    print("\nweak selection, same moment method, weight W^{2N}, denominator N")
    saved = mp.mp.dps
    mp.mp.dps = 40
    for n in (4, 100):
        for beta in (mp.mpf("0.02"), mp.mpf(1)):
            r = compute_one(n, degree=150, beta=beta)
            print(
                f"  n={n} β={beta}  η={mp.nstr(r['eta'], 6)}  "
                f"D={mp.nstr(r['D_bits'], 6)}  C={mp.nstr(r['cost_bits'], 6)}"
            )
    mp.mp.dps = saved
    print(f"\nwrote {CSV_PATH}")
    print(f"wrote {OUT_DIR}/equilibrium_*_vs_n.{{png,pdf}}")


if __name__ == "__main__":
    main()
