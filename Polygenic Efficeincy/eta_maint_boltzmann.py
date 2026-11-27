#!/usr/bin/env python3
"""Boltzmann on the genotype-frequency simplex (not the allele cube).

This matches the potential on your slide (n-type Wright–Dirichlet):

    V(x) = −2N log W(x) + Σ_g (1 − α_g) log x_g
    α_g  = 4N μ_{→g}
    ρ(x) ∝ exp(−V(x)) = W(x)^{2N} Π_g x_g^{α_g − 1}

Hledík information is a KL on this simplex. Cost C(x) is already a function
of a genotype-frequency vector x, so no linkage-equilibrium conversion.

    conda activate miso
    python "Polygenic Efficeincy/eta_maint_boltzmann.py"
    python "Polygenic Efficeincy/eta_maint_boltzmann.py" --n 2 --N 50 --alpha 2 --Vs 0.0625
    python "Polygenic Efficeincy/eta_maint_boltzmann.py" --validate

Alpha (diffusion, first version)
--------------------------------
We set α **directly** and use it on every genotype (symmetric Dirichlet):

    α_g ≡ α ,     μ_{→g} = α / (4N)   implied, not an independent input

    --alpha-mode direct   (default)  parent-independent α of the slide
    --alpha-mode cond     later: state-dependent cond-α from per-locus M

Neutral ρ_φ is Dirichlet(α,…,α). Because ω depends only on Hamming weight,
the observables (W, C, D, F, η) are exact on the (n+1)-layer Dirichlet

    X ~ Dirichlet(α C(n,0), …, α C(n,n)),   W = Σ_k X_k ω_k.

That is a reduction, not an approximation: we do not sample 2ⁿ genotypes.

Numerical strategy (see module docstring sections below)
-------------------------------------------------------
η_maint = D_KL(ρ*‖φ) / (2N·E_ρ*[C(X)]).  Three regimes are hard for plain
importance sampling from φ: large n, strong selection (large N / small Vs),
and fixed expected Simpson concentration (tiny α).  We provide:

  * `cost_bits_rows`  — exact C(X) = (A/W − ln W)/ln 2 with A = Σ_k X_k ω_k ln ω_k.
  * `sample_layer_dirichlet` — log-space Gamma sampling (Stuart's theorem for
    α<1, log-Gaussian for huge α) with no silent zero/deterministic draws.
  * `smc_estimate` — adaptive sequential Monte Carlo along ρ_t ∝ W^t φ with a
    pair-reallocation Metropolis rejuvenation kernel.
  * thermodynamic integration of log Z from d logZ/dt = E_ρ_t[ln W], which also
    makes the KL estimate manifestly nonnegative.
  * `reference_quadrature` — Gauss–Legendre stick-breaking reference for n ≤ 4.
  * diagnostics: ESS, cross-estimator spread, seed stability, the F* identity.

The default `method="auto"` keeps plain importance sampling when its ESS is
healthy (so existing callers are unchanged and fast) and only escalates to SMC
when the IS effective sample size collapses.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import roots_jacobi

LN2 = math.log(2.0)


# ───────────────────────────── model primitives ──────────────────────────────
def log_binoms(n: int) -> np.ndarray:
    """log C(n, k) for k = 0..n (stable additive recurrence)."""
    L = np.zeros(n + 1)
    for k in range(1, n + 1):
        L[k] = L[k - 1] + math.log(n - k + 1) - math.log(k)
    return L


def layer_traits(n: int, trait_scale: str = "mean") -> np.ndarray:
    """Layer trait values z_k for k = 0..n.

    trait_scale:
      * "mean": z_n(g) = (1/n) Σ_i g_i = k/n ∈ [0, 1]
      * "sqrt": z_n(g) = (1/√n) Σ_i (g_i − 1/2) = (k − n/2)/√n
    """
    k = np.arange(n + 1, dtype=float)
    if trait_scale == "sqrt":
        return (k - 0.5 * float(n)) / math.sqrt(float(n))
    if trait_scale == "mean":
        return k / float(n)
    raise ValueError(f"Unknown trait_scale {trait_scale!r}; expected 'mean' or 'sqrt'")


def omega_layers(n: int, vs: float, z_star: float, trait_scale: str = "mean") -> np.ndarray:
    """ω_k = exp[−(z_k − z*)² / (2 Vs)] on the n+1 Hamming layers."""
    z = layer_traits(n, trait_scale)
    return np.exp(-((z - z_star) ** 2) / (2.0 * vs))


# ───────────────────── robust log-space Dirichlet sampling ────────────────────
# Thresholds (natural log of the Gamma shape a_k):
_LS_HUGE = 11.5     # a ≳ 1e5: Gaussian in log space, fluctuation negligible.
_LS_UNDERFLOW = -700.0  # a below ~1e-304: double underflow, treat as 0 mass.


def _sample_log_gamma(log_shape: np.ndarray, rng: np.random.Generator, n_samples: int) -> np.ndarray:
    """log G_k with G_k ~ Gamma(exp(log_shape_k), 1), shape (n_samples, m).

    No silent approximations:
      * a ≥ 1          : direct Gamma draw.
      * a < 1          : Stuart's theorem  G = Gamma(a+1)·U^{1/a}, in log space
                         log G = log Γ(a+1) + (1/a) log U  (exact for any a>0).
      * a ≳ 1e5        : Gaussian in log space via log1p (relative σ = a^{-1/2}).
      * log a < −700   : genuine double underflow → log G = −∞ (0 mass), flagged.
    """
    m = log_shape.size
    logg = np.full((n_samples, m), -np.inf)

    big = log_shape > _LS_HUGE
    small = (~big) & (log_shape < 0.0)
    mid = (~big) & (~small)

    if np.any(big):
        ls = log_shape[big]
        z = rng.standard_normal((n_samples, int(ls.size)))
        scale = np.exp(-0.5 * ls)  # tiny; may underflow to 0 → deterministic
        arg = np.clip(z * scale, -0.999999, None)
        logg[:, big] = ls[None, :] + np.log1p(arg)

    if np.any(mid):
        a = np.exp(log_shape[mid])
        g = rng.gamma(a, size=(n_samples, int(a.size)))
        logg[:, mid] = np.log(np.maximum(g, 1e-300))

    if np.any(small):
        cols = np.where(small)[0]
        ls = log_shape[small]
        ultra = ls < _LS_UNDERFLOW
        ok = ~ultra
        if np.any(ok):
            lso = ls[ok]
            a = np.exp(lso)
            inv_a = 1.0 / a
            # Gamma(a+1) with shape ≥ 1 is reliable; U^{1/a} done in log space.
            E = rng.gamma(a + 1.0, size=(n_samples, int(lso.size)))
            U = np.clip(rng.random((n_samples, int(lso.size))), 1e-300, 1.0)
            with np.errstate(over="ignore"):
                term = np.log(U) * inv_a[None, :]
            logg[:, cols[ok]] = np.log(np.maximum(E, 1e-300)) + term
        # ultra-small columns stay at −inf (0 mass with probability ~1).

    return logg


def _dirichlet_from_log_gamma(logg: np.ndarray) -> np.ndarray:
    """Normalise log-Gamma draws into Dirichlet rows (stable softmax)."""
    logg = logg - np.max(logg, axis=1, keepdims=True)
    g = np.exp(logg)
    return g / np.sum(g, axis=1, keepdims=True)


def sample_layer_dirichlet(
    log_alpha: float, logB: np.ndarray, rng: np.random.Generator, n_samples: int
) -> np.ndarray:
    """X ~ Dirichlet(α C(n,0), …, α C(n,n)), numerically stable for all α, n.

    log_alpha is log of the per-genotype Dirichlet exponent (log α; equals
    log α₀ − n log 2 when α₀ = Kα is held fixed, or from the Simpson target).
    """
    log_shape = log_alpha + logB
    return _dirichlet_from_log_gamma(_sample_log_gamma(log_shape, rng, n_samples))


# ───────────────────────────── observables ───────────────────────────────────
def cost_bits_rows(x: np.ndarray, omega: np.ndarray, eps: float = 1e-300) -> np.ndarray:
    """C(X) = D_KL(x′ ‖ x) in bits (log base 2); x shape (B, K).

    Uses the scalar identity:
        W = Σ_k X_k ω_k ,   A = Σ_k X_k ω_k ln ω_k ,
        C(X) = (A/W − ln W) / ln 2.
    Returns raw unclamped values so numerical roundoff is never hidden.
    """
    log_omega = np.log(np.maximum(omega, eps))
    W = np.maximum(x @ omega, eps)
    A = x @ (omega * log_omega)
    C_nats = A / W - np.log(W)
    return C_nats / LN2


def trait_kl_bits(psiZ: np.ndarray, logB: np.ndarray, n: int) -> float:
    """D_KL(ψ^Z ‖ φ^Z) in bits between ensemble-averaged individual trait laws.

    Distinct from the simplex-level D_KL(ρ* ‖ φ): by the data-processing
    inequality for the pushforward X ↦ Z, D_KL(ψ^Z ‖ φ^Z) ≤ D_KL(ρ* ‖ φ).
    """
    log_phiZ = logB - n * LN2
    pos = psiZ > 0.0
    if not np.any(pos):
        return 0.0
    return float(np.sum(psiZ[pos] * (np.log(psiZ[pos]) - log_phiZ[pos]))) / LN2


def _logsumexp(a: np.ndarray) -> float:
    m = float(np.max(a))
    if not math.isfinite(m):
        return m
    return m + math.log(float(np.sum(np.exp(a - m))))


def logmeanexp(a: np.ndarray) -> float:
    return _logsumexp(a) - math.log(a.size)


# ───────────────────────── α parameterisations ───────────────────────────────
def expected_simpson(alpha: float, n: int, log_alpha: float | None = None) -> float:
    """E[Σ x_g²] = (α+1)/(Kα+1) for Dirichlet(α,…,α) on K=2ⁿ types."""
    la = math.log(alpha) if log_alpha is None else log_alpha
    if not math.isfinite(la):
        return float("nan")
    alpha0 = math.exp(la + n * math.log(2.0))
    a = math.exp(la)
    if not math.isfinite(alpha0):
        return 0.0
    if not (a > 0.0) or not math.isfinite(a):
        return 1.0 / (alpha0 + 1.0)
    return (a + 1.0) / (alpha0 + 1.0)


def log_alpha_from_simpson(c: float, n: int) -> float:
    """log α = log(1−c) − log(c 2ⁿ − 1). Requires 1/K < c < 1."""
    if n < 1:
        raise ValueError(f"n must be ≥ 1; got {n}")
    if not (0.0 < c < 1.0):
        raise ValueError(f"need 0 < c < 1; got c={c}")
    log_invK = -n * math.log(2.0)
    if c <= math.exp(log_invK):
        raise ValueError(f"need c > 1/K with K=2^{n}; got c={c}")
    log_cK = math.log(c) + n * math.log(2.0)
    if log_cK > 40.0:
        return math.log(1.0 - c) - log_cK
    den = c * math.exp(n * math.log(2.0)) - 1.0
    if den <= 0.0:
        raise ValueError(f"cK−1 must be > 0; got {den}")
    return math.log(1.0 - c) - math.log(den)


def alpha_from_simpson(c: float, n: int) -> float:
    """α(K) = (1−c)/(cK − 1) so E[S]=c. Requires 1/K < c < 1."""
    return math.exp(log_alpha_from_simpson(c, n))


def _resolve_alpha(
    n: int, alpha: float, alpha0: float | None, simpson_c: float | None
) -> tuple[float, float, float, str]:
    """Return (log_alpha, alpha_used, alpha0, scaling)."""
    if simpson_c is not None:
        log_alpha = log_alpha_from_simpson(simpson_c, n)
        return log_alpha, math.exp(log_alpha), math.exp(log_alpha + n * math.log(2.0)), "simpson_c_fixed"
    if alpha0 is not None:
        if alpha0 <= 0:
            raise ValueError("α₀ must be > 0")
        log_alpha = math.log(alpha0) - n * math.log(2.0)
        return log_alpha, math.exp(log_alpha), alpha0, "alpha0_fixed"
    if alpha <= 0:
        raise ValueError("α must be > 0")
    log_alpha = math.log(alpha)
    return log_alpha, alpha, math.exp(log_alpha + n * math.log(2.0)), "alpha_fixed"


# ─────────────────────── importance-sampling estimator ───────────────────────
def is_estimate(
    n: int, N: float, omega: np.ndarray, logB: np.ndarray, log_alpha: float,
    n_samples: int, rng: np.random.Generator, trait_scale: str = "mean",
) -> dict:
    """Plain self-normalised importance sampling from φ (the original method)."""
    x = sample_layer_dirichlet(log_alpha, logB, rng, n_samples)
    W = np.maximum(x @ omega, 1e-300)
    logW = np.log(W)
    log_tilt = (2.0 * N) * logW
    logZ = logmeanexp(log_tilt)
    mx = float(np.max(log_tilt))
    w = np.exp(log_tilt - mx)
    p_star = w / float(np.sum(w))

    D_nats = float(np.sum(p_star * log_tilt) - logZ)
    C = cost_bits_rows(x, omega)
    mean_C = float(np.sum(p_star * C))
    psiZ = p_star @ x
    z_layer = layer_traits(n, trait_scale)
    ess = float(1.0 / np.sum(p_star**2))
    return {
        "logZ": logZ,
        "D_bits": D_nats / LN2,
        "D_trait_bits": trait_kl_bits(psiZ, logB, n),
        "mean_C_bits": mean_C,
        "mean_W": float(np.sum(p_star * W)),
        "mean_logW": float(np.sum(p_star * logW)),
        "mean_z": float(np.sum(psiZ * z_layer)),
        "psiZ": psiZ,
        "ess": ess,
        "ess_frac": ess / n_samples,
    }


# ──────────────────────────── SMC + TI estimator ─────────────────────────────
def _systematic_resample(norm_logw: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    P = norm_logw.size
    w = np.exp(norm_logw - np.max(norm_logw))
    w /= w.sum()
    positions = (rng.random() + np.arange(P)) / P
    return np.searchsorted(np.cumsum(w), positions).clip(0, P - 1)


def _ess_frac(norm_logw: np.ndarray) -> float:
    return math.exp(-_logsumexp(2.0 * norm_logw)) / norm_logw.size


def _wmean(vals: np.ndarray, norm_logw: np.ndarray) -> float:
    w = np.exp(norm_logw - np.max(norm_logw))
    w /= w.sum()
    return float(np.sum(w * vals))


def _wvar(vals: np.ndarray, norm_logw: np.ndarray) -> float:
    w = np.exp(norm_logw - np.max(norm_logw))
    w /= w.sum()
    m = float(np.sum(w * vals))
    return float(np.sum(w * (vals - m) ** 2))


def _hermite_integral(g: np.ndarray, gp: np.ndarray, t: np.ndarray) -> float:
    """∫ g dt via piecewise cubic Hermite (matches g and g'=gp at nodes).

    On each interval: h/2·(g0+g1) + h²/12·(g'0 − g'1). Exact for cubics, so it
    removes the trapezoid bias from the concave g(t)=E_ρt[ln W].
    """
    h = np.diff(t)
    tz = 0.5 * h * (g[:-1] + g[1:])
    corr = (h * h / 12.0) * (gp[:-1] - gp[1:])
    return float(np.sum(tz + corr))


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    fn = getattr(np, "trapezoid", None) or np.trapz
    return float(fn(y, x))


def _choose_dt(lnW: np.ndarray, rem: float, target: float) -> float:
    """Largest Δt ≤ rem whose reweight (from equal weights) keeps ESS ≥ target.

    Measured from UNIFORM weights each step: this is the conditional-ESS target
    of a resample-move SMC sampler, so it cannot deadlock (frac(0)=1).
    """
    def frac(dt: float) -> float:
        lw = dt * lnW
        lw = lw - _logsumexp(lw)
        return _ess_frac(lw)

    if frac(rem) >= target:
        return rem
    lo, hi = 0.0, rem
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if frac(mid) >= target:
            lo = mid
        else:
            hi = mid
    return max(lo, rem * 1e-9)


def _pair_tilted_update(
    logG: np.ndarray, X: np.ndarray, W: np.ndarray,
    i: int, j: int, oi: float, oj: float, ls_i: float, ls_j: float,
    t: float, rng: np.random.Generator,
) -> None:
    """Exact Lukacs pair-Beta MH update on layers (i, j) in logG-space.

    Uses the identity
        Beta(a_i, a_j)(u) = [a_i/(a_i+a_j)] Beta(a_i+1, a_j)(u)
                          + [a_j/(a_i+a_j)] Beta(a_i, a_j+1)(u)
    to propose u' from the fitness-tilted mixture
        q(u') = w_i Beta(a_i+1, a_j)(u') + w_j Beta(a_i, a_j+1)(u')
    with w_i / w_j = (a_i W_i^t) / (a_j W_j^t), where W_i = c_0 + s ω_i and
    W_j = c_0 + s ω_j. Because s = X_i + X_j is invariant under the move,
    restricting to particles with s > 1e-12 is strictly reversible.
    """
    if i == j:
        return
    s = X[:, i] + X[:, j]
    idx = np.where(s > 1e-12)[0]
    if idx.size == 0:
        return
    M = idx.size
    xi = X[idx, i]
    xj = X[idx, j]
    sm = s[idx]
    W_cur = np.maximum(W[idx], 1e-300)
    c0 = np.maximum(W_cur - xi * oi - xj * oj, 0.0)
    Wi = np.maximum(c0 + sm * oi, 1e-300)
    Wj = np.maximum(c0 + sm * oj, 1e-300)
    log_Wi_t = t * np.log(Wi)
    log_Wj_t = t * np.log(Wj)

    ls_min = min(ls_i, ls_j)
    lgi = logG[idx, i]
    lgj = logG[idx, j]
    log_S = np.logaddexp(lgi, lgj)

    if ls_min >= -1.0:
        lg_prop = _sample_log_gamma(np.array([ls_i, ls_j]), rng, M)
        dp = lg_prop[:, 1] - lg_prop[:, 0]
        log_up = -np.logaddexp(0.0, dp)
        log_1mup = -np.logaddexp(0.0, -dp)
        xi2 = sm * np.exp(np.clip(log_up, -700.0, 0.0))
        xj2 = sm * np.exp(np.clip(log_1mup, -700.0, 0.0))
        Wp = np.maximum(c0 + xi2 * oi + xj2 * oj, 1e-300)
        log_acc = t * (np.log(Wp) - np.log(W_cur))
    else:
        logit = np.clip((ls_j + log_Wj_t) - (ls_i + log_Wi_t), -700.0, 700.0)
        wi = 1.0 / (1.0 + np.exp(logit))
        choose_i = rng.random(M) < wi

        ls_i_plus = float(np.logaddexp(ls_i, 0.0))
        ls_j_plus = float(np.logaddexp(ls_j, 0.0))
        lg_i = _sample_log_gamma(np.array([ls_i_plus, ls_j]), rng, M)
        lg_j = _sample_log_gamma(np.array([ls_i, ls_j_plus]), rng, M)
        dp = np.where(choose_i, lg_i[:, 1] - lg_i[:, 0], lg_j[:, 1] - lg_j[:, 0])

        d = lgj - lgi
        log_u = -np.logaddexp(0.0, d)
        log_1mu = -np.logaddexp(0.0, -d)
        log_up = -np.logaddexp(0.0, dp)
        log_1mup = -np.logaddexp(0.0, -dp)

        xi2 = sm * np.exp(np.clip(log_up, -700.0, 0.0))
        xj2 = sm * np.exp(np.clip(log_1mup, -700.0, 0.0))
        Wp = np.maximum(c0 + xi2 * oi + xj2 * oj, 1e-300)

        lu_cur = np.logaddexp(log_u + log_Wi_t, log_1mu + log_Wj_t)
        lu_prp = np.logaddexp(log_up + log_Wi_t, log_1mup + log_Wj_t)
        log_acc = t * (np.log(Wp) - np.log(W_cur)) + (lu_cur - lu_prp)
    acc = np.log(np.clip(rng.random(M), 1e-300, 1.0)) < log_acc
    if not np.any(acc):
        return
    aidx = idx[acc]
    X[aidx, i] = xi2[acc]
    X[aidx, j] = xj2[acc]
    W[aidx] = Wp[acc]
    logG[aidx, i] = log_S[acc] + log_up[acc]
    logG[aidx, j] = log_S[acc] + log_1mup[acc]


def _mcmc_moves(
    logG: np.ndarray, X: np.ndarray, W: np.ndarray, omega: np.ndarray,
    log_shape: np.ndarray, t: float, core: np.ndarray,
    rng: np.random.Generator, sweeps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rejuvenate (logG, X, W) under ρ_t ∝ W^t φ using tilted-Beta pair moves.

    Combines long-range pairs (each core layer paired with a random layer in
    the current temperature's equilibrium window) and adjacent pairs in that
    window, so mass jumps directly to the selected region even for large n and
    tiny Dirichlet shapes.
    """
    m = X.shape[1]
    if core.size < 2:
        return logG, X, W
    score = log_shape + t * np.log(np.maximum(omega, 1e-300))
    keq = int(np.argmax(score))
    half = max(6, int(math.ceil(0.8 * math.sqrt(m))))
    win_lo = max(int(core[0]), keq - half)
    win_hi = min(int(core[-1]), keq + half)
    win = np.arange(win_lo, win_hi + 1)

    for sweep in range(sweeps):
        # State-independent random partner j in `win` for every layer i in `core`.
        partners = rng.choice(win, size=core.size)
        col_max = np.max(X, axis=0)
        for idx_c, i_val in enumerate(core):
            i = int(i_val)
            j = int(partners[idx_c])
            if col_max[i] + col_max[j] <= 1e-12:
                continue
            _pair_tilted_update(
                logG, X, W, i, j, omega[i], omega[j],
                float(log_shape[i]), float(log_shape[j]), t, rng,
            )
            col_max[i] = float(np.max(X[:, i]))
            col_max[j] = float(np.max(X[:, j]))

        order = win[:-1] if sweep % 2 == 0 else win[-2::-1]
        for p in order:
            i, j = int(p), int(p + 1)
            if col_max[i] + col_max[j] <= 1e-12:
                continue
            _pair_tilted_update(
                logG, X, W, i, j, omega[i], omega[j],
                float(log_shape[i]), float(log_shape[j]), t, rng,
            )
            col_max[i] = float(np.max(X[:, i]))
            col_max[j] = float(np.max(X[:, j]))
    return logG, X, W


def smc_estimate(
    n: int, N: float, omega: np.ndarray, logB: np.ndarray, log_alpha: float,
    n_particles: int, rng: np.random.Generator,
    target_ess_frac: float = 0.5,
    mcmc_sweeps: int = 3, max_steps: int = 4000,
    trait_scale: str = "mean",
) -> dict:
    """Resample-move SMC along ρ_t ∝ W^t φ, t: 0 → 2N, with MCMC rejuvenation.

    Each step restarts from equal-weight particles that represent ρ_t: pick Δt
    for a conditional-ESS target, reweight by W^{Δt}, accumulate
    log(Z_{t+Δt}/Z_t) = log E_{ρ_t}[W^{Δt}], then resample and rejuvenate with
    the tilted pair-Beta Metropolis kernel so particles track ρ_{t+Δt}.

    Returns both the SMC normalising-constant estimate and the thermodynamic
    integration estimate (log Z = ∫ E_ρ_t[ln W] dt), plus ρ*-expectations.
    """
    tN = 2.0 * N
    log_shape = log_alpha + logB
    logG = _sample_log_gamma(log_shape, rng, n_particles)
    X = _dirichlet_from_log_gamma(logG)
    W = np.maximum(X @ omega, 1e-300)
    lnW = np.log(W)

    # Layers that carry mass, extended to include the fitness optimum k*.
    top = float(np.max(log_shape))
    carriers = np.where(log_shape >= top - 40.0)[0]
    kstar = int(np.argmax(omega))
    lo = min(int(carriers.min()), kstar)
    hi = max(int(carriers.max()), kstar)
    core = np.arange(lo, hi + 1)

    t = 0.0
    t_nodes = [0.0]
    g_nodes = [float(np.mean(lnW))]  # equal-weight particles ~ φ = ρ_0
    v_nodes = [float(np.var(lnW))]   # g'(t) = Var_ρt[ln W]
    ess_hist = [1.0]
    logZ_smc = 0.0
    n_resample = 0
    steps = 0

    while t < tN - 1e-12 and steps < max_steps:
        steps += 1
        dt = _choose_dt(lnW, tN - t, target_ess_frac)
        inc = dt * lnW  # from equal weights
        logZ_smc += logmeanexp(inc)  # log E_{ρ_t}[W^{Δt}] = log(Z_{t+Δt}/Z_t)
        norm_logw = inc - _logsumexp(inc)
        t += dt
        ef = _ess_frac(norm_logw)
        t_nodes.append(t)
        g_nodes.append(_wmean(lnW, norm_logw))
        v_nodes.append(_wvar(lnW, norm_logw))
        ess_hist.append(ef)
        # Resample + move so particles represent ρ_t at the new temperature.
        idx = _systematic_resample(norm_logw, rng)
        logG = np.ascontiguousarray(logG[idx])
        X = np.ascontiguousarray(X[idx])
        W = np.ascontiguousarray(W[idx])
        logG, X, W = _mcmc_moves(logG, X, W, omega, log_shape, t, core, rng, mcmc_sweeps)
        lnW = np.log(np.maximum(W, 1e-300))
        n_resample += 1

    if abs(t - tN) > 1e-9:
        raise RuntimeError(
            f"SMC failed to reach target temperature 2N={tN:.6g}: "
            f"stopped at t={t:.6g} after {steps} steps (max_steps={max_steps})."
        )

    # ρ*-expectations from the final equal-weight, rejuvenated particles (ρ_{2N}).
    C = cost_bits_rows(X, omega)
    psiZ = np.mean(X, axis=0)
    z_layer = layer_traits(n, trait_scale)
    mean_C = float(np.mean(C))
    mean_logW = float(np.mean(lnW))
    mean_W = float(np.mean(W))
    mean_z = float(psiZ @ z_layer)

    t_arr = np.asarray(t_nodes)
    g_arr = np.asarray(g_nodes)
    v_arr = np.asarray(v_nodes)
    g_arr[-1] = mean_logW          # consistent endpoint for the TI identity
    v_arr[-1] = float(np.var(lnW))
    # Cubic-Hermite integration (uses g'=Var) removes the trapezoid bias.
    logZ_ti = _hermite_integral(g_arr, v_arr, t_arr)
    # Raw unclamped KL estimates (do not hide negative integration errors by clamping):
    D_ti_nats = tN * g_arr[-1] - logZ_ti
    D_smc_nats = tN * mean_logW - logZ_smc

    return {
        "logZ_smc": logZ_smc,
        "logZ_ti": logZ_ti,
        "D_bits_smc": D_smc_nats / LN2,
        "D_bits_ti": D_ti_nats / LN2,
        "D_trait_bits": trait_kl_bits(psiZ, logB, n),
        "mean_C_bits": mean_C,
        "mean_logW": mean_logW,
        "mean_W": mean_W,
        "mean_z": mean_z,
        "psiZ": psiZ,
        "n_steps": steps,
        "n_resample": n_resample,
        "min_ess_frac": float(min(ess_hist)),
        "final_ess_frac": float(ess_hist[-1]),
        "t_nodes": t_arr,
        "g_nodes": g_arr,
    }


# ─────────────── deterministic Dirichlet-moment solver (m = 2N ∈ ℤ) ──────────
def _fd_central_weights(p: int) -> np.ndarray:
    """Exact 2p-point central-difference weights c_j for f'(m) at unit step h=1:

        f'(m) ≈ Σ_{j=1}^p w_j · [f(m+j) − f(m−j)] / (2j)
              = Σ_{j=1}^p c_j · [f(m+j) − f(m−j)],

    where the divided-difference weights are
        w_j = 2 (−1)^{j−1} (p!)² / [(p−j)! (p+j)!]   (Σ_{j=1}^p w_j = 1),
    and dividing by 2j cancels the factor of 2 to give the raw-difference weights
        c_j = w_j / (2j) = (−1)^{j−1} (p!)² / [j (p−j)! (p+j)!]   (Σ_{j=1}^p 2j c_j = 1).
    Exact for all polynomials of degree ≤ 2p.
    """
    c = np.zeros(p)
    fact_p2 = float(math.factorial(p)) ** 2
    for j in range(1, p + 1):
        sign = 1.0 if (j % 2 == 1) else -1.0
        c[j - 1] = sign * fact_p2 / (j * math.factorial(p - j) * math.factorial(p + j))
    return c


def _log_pochhammer_seq(log_x: float, length: int) -> np.ndarray:
    """Return [ln (x)_0, ln (x)_1, …, ln (x)_{length}] with x = exp(log_x) > 0.

    Computed as the cumulative sum of ln(x + i) = logaddexp(log_x, ln i) for
    i = 0..length−1, which is a sum of strictly positive increments and avoids
    the catastrophic cancellation of lgamma(x + k) − lgamma(x) when x ≫ 1.
    """
    out = np.zeros(length + 1)
    if length <= 0:
        return out
    i_arr = np.arange(length, dtype=float)
    with np.errstate(divide="ignore"):
        log_i = np.where(i_arr > 0, np.log(i_arr), -np.inf)
    inc = np.logaddexp(log_x, log_i)
    out[1:] = np.cumsum(inc)
    return out


def _e_lnW_bivariate_series(
    log_a: np.ndarray,
    log_alpha0: float,
    omega: np.ndarray,
    log_u0_scaled: np.ndarray,
    m: int,
    lower_bracket: float,
    max_J: int = 80,
    tol: float = 1e-15,
) -> dict:
    """Positive-term bivariate cumulant series for E_{ρ*}[ln W].

    Writes W(X) = w_max (1 − Δ(X)) with w_max = max_k ω_k, w_k = ω_k / w_max ∈ (0, 1],
    and Δ(X) = Σ_k δ_k X_k ∈ [0, δ_max] where δ_k = 1 − w_k ≥ 0 and
    δ_max = max_k δ_k = 1 − ω_min / w_max < 1.

    In the bivariate generating function of Y = Σ_k w_k G_k and D = Σ_k δ_k G_k
    (G_k ~ Gamma(a_k, 1)):
        M(t, s) = Π_k (1 − w_k t − δ_k s)^{-a_k}
                = exp( Σ_{r≥1} (1/r) Σ_k a_k (w_k t + δ_k s)^r ),
    differentiating with respect to s yields the strictly non-negative recurrence
    for u_{p, j} = [t^p s^j] M(t, s) = E[Y^p D^j] / (p! j!):
        j · u_{p, j} = Σ_{q=1}^j Σ_{r=0}^p C_{r, q} · u_{p−r, j−q},
        C_{r, q} = binom(r + q − 1, r) Σ_k a_k w_k^r δ_k^q ≥ 0.
    By Lukacs's theorem, the posterior moments μ_{p, j} = E_{ρ_p}[Δ(X)^j] ∈ [0, 1]
    equal j! u_{p, j} / [(α₀ + p)_j u_{p, 0}]. Then
        E_{ρ*}[ln W] = ln w_max − Σ_{j=1}^J μ_{m, j} / j − R_J.

    Truncation error estimation (never equating the tail to the last term alone):
      * By Hölder's inequality (log-convexity of moments of Δ ≥ 0), the consecutive
        moment ratio r_j = μ_{m, j} / μ_{m, j−1} ∈ [0, δ_max] is non-decreasing.
        We report the geometric tail estimate
            series_tail_ratio_est = (μ_{m, J} / (J + 1)) · r_J / (1 − r_J)
        and only stop early when this estimated tail (not merely term_J) is < tol.
      * Because 0 ≤ Δ(X) ≤ δ_max < 1 everywhere on the simplex and E_{ρ*}[ln W]
        is bounded below by the exact convexity bound ln(Z_m / Z_{m−1}), the
        remaining positive tail R_J satisfies the strict upper bound
            0 ≤ R_J ≤ min( (μ_{m, J}/(J+1)) · δ_max/(1 − δ_max),  S_J − ln(Z_m/Z_{m−1}) ).
    """
    w_hi = float(np.max(omega))
    w = omega / w_hi
    delta = np.maximum(1.0 - w, 0.0)
    delta_max = float(np.max(delta))
    if delta_max <= 0.0:
        return {
            "mean_logW": math.log(w_hi),
            "delta_moments": np.zeros(0),
            "last_term": 0.0,
            "tail_ratio_est": 0.0,
            "tail_upper_bound": 0.0,
            "moment_ratio": 0.0,
            "terms_used": 0,
        }

    with np.errstate(divide="ignore"):
        log_w = np.where(w > 0, np.log(w), -np.inf)
        log_d = np.where(delta > 0, np.log(delta), -np.inf)

    # Avoid 0 * (-inf) = nan at r = 0 by setting column 0 explicitly to log_a:
    r_pos = np.arange(1, m + 1, dtype=float)
    q_idx = np.arange(1, max_J + 1, dtype=float)
    log_V = np.empty((log_a.size, m + 1))
    log_V[:, 0] = log_a
    if m >= 1:
        log_V[:, 1:] = log_a[:, None] + log_w[:, None] * r_pos[None, :]
    log_D = log_d[:, None] * q_idx[None, :]

    mx_V = np.max(log_V, axis=0)
    mx_D = np.max(log_D, axis=0)
    V_s = np.where(np.isfinite(mx_V[None, :]), np.exp(log_V - mx_V[None, :]), 0.0)
    D_s = np.where(np.isfinite(mx_D[None, :]), np.exp(log_D - mx_D[None, :]), 0.0)
    M_mat = V_s.T @ D_s
    with np.errstate(divide="ignore"):
        log_kappa_rq = (
            mx_V[:, None]
            + mx_D[None, :]
            + np.where(M_mat > 0, np.log(M_mat), -np.inf)
        )

    lbinom = np.array(
        [
            [
                math.lgamma(r + q) - math.lgamma(r + 1) - math.lgamma(q)
                for q in range(1, max_J + 1)
            ]
            for r in range(m + 1)
        ]
    )
    log_C = lbinom + log_kappa_rq

    # Subtraction-free log( (α₀ + p)_j / j! ) for p = 0..m, j = 0..max_J:
    log_fact_j = np.array([math.lgamma(j + 1.0) for j in range(max_J + 1)])
    log_poch = np.empty((m + 1, max_J + 1))
    for p in range(m + 1):
        lp_p = (
            log_alpha0
            if p == 0
            else float(np.logaddexp(log_alpha0, math.log(float(p))))
        )
        log_poch[p, :] = _log_pochhammer_seq(lp_p, max_J) - log_fact_j

    hat_u = np.zeros((m + 1, max_J + 1))
    hat_u[:, 0] = 1.0

    total_sum = 0.0
    last_term = 0.0
    tail_ratio_est = 0.0
    r_J = 0.0
    J_used = max_J
    for j in range(1, max_J + 1):
        acc = np.zeros(m + 1)
        for q in range(1, j + 1):
            log_vec_b = log_u0_scaled + log_poch[:, j - q]
            for p in range(m + 1):
                lw = (
                    log_C[: p + 1, q - 1]
                    + log_vec_b[p::-1]
                    - log_u0_scaled[p]
                    - log_poch[p, j]
                )
                acc[p] += float(
                    np.sum(np.exp(np.clip(lw, -750.0, 700.0)) * hat_u[p::-1, j - q])
                )
        hat_u[:, j] = acc / j
        mu_j = float(hat_u[m, j])
        mu_prev = float(hat_u[m, j - 1])
        term_j = mu_j / j
        total_sum += term_j
        last_term = term_j
        r_J = (mu_j / mu_prev) if mu_prev > 0.0 else 0.0
        r_eff = min(max(r_J, 0.0), delta_max)
        tail_ratio_est = (
            (mu_j / (j + 1.0)) * (r_eff / max(1.0 - r_eff, 1e-15))
            if r_eff < 1.0
            else float("inf")
        )
        if j >= 8 and tail_ratio_est < tol and term_j < tol:
            J_used = j
            break

    S_J = math.log(w_hi) - total_sum
    mu_last = float(hat_u[m, J_used])
    geom_bound = (
        (mu_last / (J_used + 1.0)) * (delta_max / max(1.0 - delta_max, 1e-15))
        if delta_max < 1.0
        else float("inf")
    )
    bracket_bound = max(0.0, S_J - lower_bracket)
    tail_upper_bound = min(geom_bound, bracket_bound)

    return {
        "mean_logW": S_J,
        "delta_moments": hat_u[m, 1 : J_used + 1].copy(),
        "last_term": last_term,
        "tail_ratio_est": tail_ratio_est,
        "tail_upper_bound": tail_upper_bound,
        "moment_ratio": r_J,
        "terms_used": J_used,
    }


def exact_moments_estimate(
    n: int,
    N: float,
    omega: np.ndarray,
    logB: np.ndarray,
    log_alpha: float,
    trait_scale: str = "mean",
    max_series_terms: int = 80,
    lnW_method: str = "series",
) -> dict:
    """Deterministic Dirichlet-moment solver for integer m = 2N ≥ 1.

    Uses the exponential generating function of Y = Σ_k ω_k G_k (G_k ~ Gamma(a_k, 1)):
        M(t) = Π_k (1 − ω_k t)^{-a_k} = exp(Σ_{r≥1} κ_r t^r / r),
        κ_r = Σ_{k=0}^n a_k ω_k^r ≥ 0,
    whose coefficients u_m = E[Y^m] / m! satisfy the strictly positive recurrence
        u_0 = 1,   u_m = (1/m) Σ_{r=1}^m κ_r u_{m-r}.
    By Lukacs's theorem (S = Σ_k G_k is independent of X = G / S):
      * Z_m = E_φ[W^m] = m! u_m / (α₀)_m
      * E_{ρ*}[A / W] = E_φ[W^{m-1} A] / Z_m = [1 / (m u_m)] Σ_{r=1}^m λ_r^{(A)} u_{m-r}
        with λ_r^{(-A)} = Σ_k a_k (−ω_k ln ω_k) ω_k^{r-1} ≥ 0
      * ψ^Z_k = E_{ρ*}[X_k] = [a_k / ((α₀ + m) u_m)] Σ_{r=0}^m ω_k^r u_{m-r}
      * ⟨W⟩_* = Z_{m+1} / Z_m
      * E_{ρ*}[ln W] is evaluated by BOTH:
          (i) "series": the positive-term bivariate cumulant series, and
         (ii) "fd": 2p-point central finite differences of ln Z_t at t = m (p = min(8, m)).
        The caller selects which one is used via `lnW_method` ("series" or "fd");
        both are always computed and cross-checked against each other and against
        the exact convexity bracket ln(Z_m / Z_{m-1}) ≤ E_{ρ*}[ln W] ≤ ln(Z_{m+1} / Z_m).
    """
    m = int(round(2.0 * N))
    if abs(2.0 * N - m) > 1e-9 or m < 1:
        raise ValueError(
            f"exact_moments_estimate requires integer m = 2N ≥ 1; got 2N={2.0 * N}"
        )
    if lnW_method not in ("series", "fd"):
        raise ValueError(f"lnW_method must be 'series' or 'fd'; got {lnW_method!r}")

    p_fd = min(8, m)
    M = m + max(p_fd, 1)

    log_alpha0 = log_alpha + n * LN2
    alpha0 = math.exp(min(log_alpha0, 700.0))
    log_a = log_alpha + logB

    w_hi = float(np.max(omega))
    w_scaled = omega / w_hi
    log_w_scaled = np.log(np.maximum(w_scaled, 1e-300))
    log_omega = np.log(np.maximum(omega, 1e-300))

    # 1D recurrence in scaled w = ω / w_hi units:
    r_idx = np.arange(1, M + 1, dtype=float)
    log_terms_k = log_a[:, None] + log_w_scaled[:, None] * r_idx[None, :]
    mx_k = np.max(log_terms_k, axis=0)
    log_kappa_scaled = mx_k + np.log(
        np.sum(np.exp(log_terms_k - mx_k[None, :]), axis=0)
    )

    log_u_scaled = np.full(M + 1, -np.inf)
    log_u_scaled[0] = 0.0
    for k in range(1, M + 1):
        terms = log_kappa_scaled[:k] + log_u_scaled[k - 1 :: -1]
        mx = float(np.max(terms))
        log_u_scaled[k] = mx + math.log(float(np.sum(np.exp(terms - mx)))) - math.log(k)

    # Restore w_hi^k and use subtraction-free Pochhammer log-sums for log Z_k:
    k_arr = np.arange(M + 1, dtype=float)
    log_u = log_u_scaled + k_arr * math.log(w_hi)
    log_poch = _log_pochhammer_seq(log_alpha0, M)
    log_fact = np.array([math.lgamma(k + 1.0) for k in range(M + 1)])
    logZ_seq = log_fact + log_u - log_poch
    logZ = float(logZ_seq[m])

    # Exact E_{ρ*}[A / W] via non-negative convolution with c_k = −ω_k ln ω_k ≥ 0:
    neg_log_omega = np.maximum(-log_omega, 0.0)
    with np.errstate(divide="ignore"):
        log_neg_nlogw = np.where(neg_log_omega > 0, np.log(neg_log_omega), -np.inf)
    r_m = np.arange(1, m + 1, dtype=float)
    log_terms_A = (log_a + log_neg_nlogw)[:, None] + log_omega[:, None] * r_m[None, :]
    mx_A = np.max(log_terms_A, axis=0)
    finite_A = np.isfinite(mx_A)
    log_lam = np.full(m, -np.inf)
    if np.any(finite_A):
        sub = log_terms_A[:, finite_A] - mx_A[None, finite_A]
        log_lam[finite_A] = mx_A[finite_A] + np.log(np.sum(np.exp(sub), axis=0))
    terms_conv = log_lam + log_u[m - 1 :: -1]
    mx_c = float(np.max(terms_conv))
    if not math.isfinite(mx_c):
        mean_A_over_W = 0.0
    else:
        log_num = mx_c + math.log(float(np.sum(np.exp(terms_conv - mx_c))))
        mean_A_over_W = -math.exp(log_num - log_u[m] - math.log(m))

    # Exact posterior layer probabilities ψ^Z_k = E_{ρ*}[X_k]:
    r_0m = np.arange(0, m + 1, dtype=float)
    log_conv_k = log_omega[:, None] * r_0m[None, :] + log_u[m::-1][None, :]
    mx_ck = np.max(log_conv_k, axis=1)
    log_sum_ck = mx_ck + np.log(np.sum(np.exp(log_conv_k - mx_ck[:, None]), axis=1))
    log_alpha0_plus_m = float(np.logaddexp(log_alpha0, math.log(float(m))))
    log_psi = log_a + log_sum_ck - log_alpha0_plus_m - log_u[m]
    psiZ = np.exp(log_psi)

    # Exact ⟨W⟩_* = Z_{m+1} / Z_m:
    mean_W = math.exp(float(logZ_seq[m + 1] - logZ_seq[m]))

    bracket_lo = float(logZ_seq[m] - logZ_seq[m - 1])
    bracket_hi = float(logZ_seq[m + 1] - logZ_seq[m])

    # Method (i): Central finite-difference derivative of ln Z_t at t = m:
    cw_hi = _fd_central_weights(p_fd)
    mean_logW_fd = float(
        sum(cw_hi[j - 1] * (logZ_seq[m + j] - logZ_seq[m - j]) for j in range(1, p_fd + 1))
    )
    if p_fd >= 3:
        p_lo = p_fd - 2
        cw_lo = _fd_central_weights(p_lo)
        mean_logW_fd_lo = float(
            sum(cw_lo[j - 1] * (logZ_seq[m + j] - logZ_seq[m - j]) for j in range(1, p_lo + 1))
        )
        fd_trunc_err = abs(mean_logW_fd - mean_logW_fd_lo)
    else:
        fd_trunc_err = abs(bracket_hi - mean_logW_fd)

    # Method (ii): Positive-term bivariate cumulant series:
    ser = _e_lnW_bivariate_series(
        log_a,
        log_alpha0,
        omega,
        log_u_scaled[: m + 1],
        m,
        lower_bracket=bracket_lo,
        max_J=max_series_terms,
    )
    mean_logW_series = ser["mean_logW"]

    # Explicit method selection (no unvalidated auto-switching):
    if lnW_method == "series":
        mean_logW = mean_logW_series
        mean_logW_method = "bivariate_series"
    else:
        mean_logW = mean_logW_fd
        mean_logW_method = f"central_fd_p{p_fd}"

    in_convexity_bracket = bool(bracket_lo - 1e-13 <= mean_logW <= bracket_hi + 1e-13)
    series_vs_fd_abs_err = abs(mean_logW_series - mean_logW_fd)

    # Unclamped raw KL and selection cost in bits:
    D_nats = m * mean_logW - logZ
    D_bits = D_nats / LN2
    D_trait_bits = trait_kl_bits(psiZ, logB, n)
    C_nats = mean_A_over_W - mean_logW
    mean_C_bits = C_nats / LN2
    eta = D_bits / (m * mean_C_bits) if mean_C_bits != 0.0 else float("nan")

    warnings: list[str] = []
    if not in_convexity_bracket:
        warnings.append(
            f"mean_logW={mean_logW:.6g} outside convexity bracket [{bracket_lo:.6g}, {bracket_hi:.6g}]"
        )
    if series_vs_fd_abs_err > 1e-7:
        warnings.append(
            f"|mean_logW_series - mean_logW_fd| = {series_vs_fd_abs_err:.2e} > 1e-7 "
            f"(series tail ratio est = {ser['tail_ratio_est']:.2e})"
        )
    if D_bits < -1e-12:
        warnings.append(f"raw D_bits = {D_bits:.3e} < 0")
    elif abs(D_nats) <= 1e-8 * max(abs(logZ), abs(m * mean_logW), 1e-300):
        warnings.append(
            f"severe cancellation in D_nats = m·E[lnW] − logZ ({D_nats:.3e} vs {abs(logZ):.3e})"
        )
    if mean_C_bits <= 0.0:
        warnings.append(f"raw mean_C_bits = {mean_C_bits:.3e} <= 0 (η_maint unreliable)")
    elif abs(C_nats) <= 1e-8 * max(abs(mean_A_over_W), abs(mean_logW), 1e-300):
        warnings.append(
            f"severe cancellation in C_nats = E[A/W] − E[lnW] ({C_nats:.3e} vs {abs(mean_logW):.3e})"
        )
    elif abs(mean_C_bits) < 1e-6:
        warnings.append(
            f"mean_C_bits = {mean_C_bits:.3e} < 1e-6: near-zero cost makes η_maint sensitive to small-cost denominator"
        )

    z_layer = layer_traits(n, trait_scale)
    mean_z = float(psiZ @ z_layer)

    return {
        "m": m,
        "logZ": logZ,
        "D_bits": D_bits,
        "D_trait_bits": D_trait_bits,
        "mean_C_bits": mean_C_bits,
        "eta_maint": eta,
        "mean_W": mean_W,
        "mean_logW": mean_logW,
        "mean_A_over_W": mean_A_over_W,
        "mean_z": mean_z,
        "psiZ": psiZ,
        "psiZ_sum_err": abs(float(np.sum(psiZ)) - 1.0),
        "delta_moments": ser["delta_moments"],
        "mean_logW_series": mean_logW_series,
        "mean_logW_fd": mean_logW_fd,
        "mean_logW_method": mean_logW_method,
        "series_vs_fd_abs_err": series_vs_fd_abs_err,
        "series_last_term": ser["last_term"],
        "series_tail_ratio_est": ser["tail_ratio_est"],
        "series_tail_upper_bound": ser["tail_upper_bound"],
        "series_moment_ratio": ser["moment_ratio"],
        "series_terms_used": ser["terms_used"],
        "fd_trunc_err": fd_trunc_err,
        "convexity_bracket": (bracket_lo, bracket_hi),
        "in_convexity_bracket": in_convexity_bracket,
        "warnings": warnings,
    }


# ─────────────────────── reference quadrature (n ≤ 4) ─────────────────────────
def _beta_gauss(b: float, c: float, deg: int) -> tuple[np.ndarray, np.ndarray]:
    """Nodes x∈(0,1) and probability weights W for Beta(b, c) via scipy.special.roots_jacobi.

    On t ∈ [−1, 1] with x = (1 + t)/2, the Beta(b, c) density is proportional to
    (1 − t)^α (1 + t)^β with α = c − 1 > −1 and β = b − 1 > −1. Using
    scipy.special.roots_jacobi(deg, c − 1, b − 1) avoids the removable
    singularity at α + β = 0 (b + c = 2) in hand-coded Jacobi recurrence
    formulas and absorbs the endpoint singularities x^{b−1}(1−x)^{c−1} into the
    orthogonal-polynomial weight for all b, c > 0.
    """
    if b <= 0.0 or c <= 0.0:
        raise ValueError(f"Beta parameters must be > 0; got b={b}, c={c}")
    nodes_t, w_raw = roots_jacobi(deg, c - 1.0, b - 1.0)
    x = np.clip(0.5 * (nodes_t + 1.0), 1e-300, 1.0 - 1e-16)
    W = w_raw / np.sum(w_raw)
    return x, W


def _reference_quadrature_single(
    n: int,
    N: float,
    vs: float,
    z_star: float,
    log_alpha: float,
    deg: int,
    trait_scale: str = "mean",
) -> dict:
    alpha = math.exp(log_alpha)
    a = alpha * np.exp(log_binoms(n))
    omega = omega_layers(n, vs, z_star, trait_scale=trait_scale)

    betas = [_beta_gauss(float(a[j]), float(np.sum(a[j + 1 :])), deg) for j in range(n)]
    grids = [bg[0] for bg in betas]
    wts = [bg[1] for bg in betas]
    Vmesh = np.meshgrid(*grids, indexing="ij")
    weight = np.ones_like(Vmesh[0])
    for j in range(n):
        shape = [1] * n
        shape[j] = -1
        weight = weight * wts[j].reshape(shape)
    weight = weight.ravel()
    V = [vm.ravel() for vm in Vmesh]

    remaining = np.ones_like(V[0])
    X = np.empty((V[0].size, n + 1))
    for j in range(n):
        X[:, j] = V[j] * remaining
        remaining = remaining * (1.0 - V[j])
    X[:, n] = remaining

    W = np.maximum(X @ omega, 1e-300)
    logW = np.log(W)
    log_tilt = (2.0 * N) * logW
    mx = float(np.max(log_tilt))
    Zc = float(np.sum(weight * np.exp(log_tilt - mx)))
    logZ = mx + math.log(Zc)
    p_star = weight * np.exp(log_tilt - mx)
    p_star /= p_star.sum()

    D_nats = float(np.sum(p_star * log_tilt) - logZ)
    log_omega = np.log(np.maximum(omega, 1e-300))
    A = X @ (omega * log_omega)
    C_nats = A / W - logW
    C_bits = C_nats / LN2
    mean_C = float(np.sum(p_star * C_bits))
    mean_A_over_W = float(np.sum(p_star * (A / W)))
    psiZ = p_star @ X
    w_hi = float(np.max(omega))
    Delta = 1.0 - W / w_hi
    delta_moments = np.array([float(np.sum(p_star * (Delta ** j))) for j in range(1, 9)])
    logB = log_binoms(n)
    z_layer = layer_traits(n, trait_scale)
    k_ploidy = 2.0
    eta = float((D_nats / LN2) / (k_ploidy * N * mean_C)) if mean_C != 0.0 else float("nan")
    return {
        "deg": deg,
        "logZ": logZ,
        "D_bits": D_nats / LN2,
        "D_trait_bits": trait_kl_bits(psiZ, logB, n),
        "mean_C_bits": mean_C,
        "mean_logW": float(np.sum(p_star * logW)),
        "mean_A_over_W": mean_A_over_W,
        "mean_W": float(np.sum(p_star * W)),
        "mean_z": float(np.sum(psiZ * z_layer)),
        "psiZ": psiZ,
        "delta_moments": delta_moments,
        "F_star": logZ / (k_ploidy * N),
        "eta_maint": eta,
    }


def reference_quadrature(
    n: int,
    N: float,
    vs: float,
    z_star: float,
    log_alpha: float,
    deg: int = 32,
    trait_scale: str = "mean",
) -> dict:
    """High-accuracy reference for small n via stick-breaking Beta Gauss–Jacobi quadrature.

    Also evaluates at degree max(8, deg//2) to report an explicit quadrature
    convergence certificate (`quad_conv_eta_err`, `quad_conv_logZ_err`).
    """
    if n > 4:
        raise ValueError("reference_quadrature is only intended for n ≤ 4")
    hi = _reference_quadrature_single(n, N, vs, z_star, log_alpha, deg, trait_scale=trait_scale)
    lo_deg = max(8, deg // 2)
    lo = _reference_quadrature_single(n, N, vs, z_star, log_alpha, lo_deg, trait_scale=trait_scale)
    hi["quad_conv_logZ_err"] = abs(hi["logZ"] - lo["logZ"])
    hi["quad_conv_D_err"] = abs(hi["D_bits"] - lo["D_bits"])
    hi["quad_conv_eta_err"] = abs(hi["eta_maint"] - lo["eta_maint"])
    return hi


# ──────────────────────────────── driver ─────────────────────────────────────
def _single_compute(
    n: int, N: float, vs: float, z_star: float, n_samples: int, seed: int,
    log_alpha: float, method: str, smc_particles: int | None,
    smc_sweeps: int, auto_ess_frac: float, trait_scale: str = "mean",
    lnW_method: str = "series",
) -> dict:
    omega = omega_layers(n, vs, z_star, trait_scale=trait_scale)
    logB = log_binoms(n)
    m_int = int(round(2.0 * N))
    is_integer_2N = (abs(2.0 * N - m_int) <= 1e-9 and m_int >= 1)

    # Separate deterministic execution from stochastic execution:
    # When method == "exact", or method == "auto" with integer 2N >= 1, run ONLY
    # the deterministic Dirichlet-moment solver (no unnecessary Monte Carlo).
    use_exact = (method == "exact") or (method == "auto" and is_integer_2N)
    if use_exact:
        exact_res = exact_moments_estimate(
            n, N, omega, logB, log_alpha, trait_scale=trait_scale, lnW_method=lnW_method
        )
        k_ploidy = 2.0
        logZ = exact_res["logZ"]
        D_bits = exact_res["D_bits"]
        D_trait_bits = exact_res["D_trait_bits"]
        mean_C = exact_res["mean_C_bits"]
        mean_W = exact_res["mean_W"]
        mean_logW = exact_res["mean_logW"]
        mean_z = exact_res["mean_z"]
        psiZ = exact_res["psiZ"]
        eta = exact_res["eta_maint"]
        F_star = float(logZ / (k_ploidy * N))
        dpi_ok = bool(D_trait_bits <= D_bits + 1e-12)
        return {
            "method_used": "exact",
            "seed": seed,
            "logZ": logZ,
            "D_bits": D_bits,
            "D_trait_bits": D_trait_bits,
            "dpi_ok": dpi_ok,
            "mean_C_bits": mean_C,
            "eta_maint": eta,
            "mean_W_star": mean_W,
            "mean_logW_star": mean_logW,
            "mean_A_over_W_star": exact_res["mean_A_over_W"],
            "mean_z_star": mean_z,
            "psiZ": psiZ,
            "F_star": F_star,
            "ess": float("inf"),
            "ess_is": None,
            "ess_frac_is": None,
            "logZ_is": None,
            "D_bits_is": None,
            "D_nonneg_ok": bool(D_bits >= -1e-12),
            "C_pos_ok": bool(mean_C > 0.0),
            "exact_mean_logW_method": exact_res["mean_logW_method"],
            "exact_mean_logW_series": exact_res["mean_logW_series"],
            "exact_mean_logW_fd": exact_res["mean_logW_fd"],
            "exact_series_vs_fd_abs_err": exact_res["series_vs_fd_abs_err"],
            "exact_series_last_term": exact_res["series_last_term"],
            "exact_series_tail_ratio_est": exact_res["series_tail_ratio_est"],
            "exact_series_tail_upper_bound": exact_res["series_tail_upper_bound"],
            "exact_series_terms_used": exact_res["series_terms_used"],
            "exact_fd_trunc_err": exact_res["fd_trunc_err"],
            "exact_in_convexity_bracket": exact_res["in_convexity_bracket"],
            "exact_psiZ_sum_err": exact_res["psiZ_sum_err"],
            "warnings": exact_res["warnings"],
        }

    # Stochastic execution path (method in ("is", "smc", "ti"), or "auto" with non-integer 2N):
    rng = np.random.default_rng(seed)
    is_res = is_estimate(n, N, omega, logB, log_alpha, n_samples, rng, trait_scale=trait_scale)

    run_smc = method in ("smc", "ti") or (
        method == "auto" and is_res["ess_frac"] < auto_ess_frac
    )
    smc_res = None
    if run_smc:
        P = smc_particles or n_samples
        smc_res = smc_estimate(
            n, N, omega, logB, log_alpha, P, rng,
            mcmc_sweeps=smc_sweeps, trait_scale=trait_scale,
        )

    if method == "is" or smc_res is None:
        method_used = "is"
        logZ = is_res["logZ"]
        D_bits = is_res["D_bits"]
        D_trait_bits = is_res["D_trait_bits"]
        mean_C = is_res["mean_C_bits"]
        mean_W = is_res["mean_W"]
        mean_logW = is_res["mean_logW"]
        mean_z = is_res["mean_z"]
        psiZ = is_res["psiZ"]
        ess = is_res["ess"]
    else:
        method_used = "smc" if method == "smc" else "ti"
        if method_used == "smc":
            logZ = smc_res["logZ_smc"]
            D_bits = smc_res["D_bits_smc"]
        else:
            method_used = "ti"
            logZ = smc_res["logZ_ti"]
            D_bits = smc_res["D_bits_ti"]
        D_trait_bits = smc_res["D_trait_bits"]
        mean_C = smc_res["mean_C_bits"]
        mean_W = smc_res["mean_W"]
        mean_logW = smc_res["mean_logW"]
        mean_z = smc_res["mean_z"]
        psiZ = smc_res["psiZ"]
        ess = smc_res["min_ess_frac"] * (smc_particles or n_samples)

    k_ploidy = 2.0
    eta = float(D_bits / (k_ploidy * N * mean_C)) if mean_C != 0.0 else float("nan")
    F_star = float(logZ / (k_ploidy * N))
    warnings_stoch: list[str] = []
    if D_bits < -1e-12:
        warnings_stoch.append(f"raw D_bits = {D_bits:.3e} < 0")
    if mean_C <= 0.0:
        warnings_stoch.append(f"raw mean_C_bits = {mean_C:.3e} <= 0")
    if method_used == "is" and is_res["ess_frac"] < auto_ess_frac:
        warnings_stoch.append(
            f"IS ESS fraction = {is_res['ess_frac']:.2e} < {auto_ess_frac}: importance sampling is degenerate"
        )

    out = {
        "method_used": method_used,
        "seed": seed,
        "logZ": logZ,
        "D_bits": D_bits,
        "D_trait_bits": D_trait_bits,
        "dpi_ok": bool(D_trait_bits <= D_bits + 1e-12),
        "mean_C_bits": mean_C,
        "eta_maint": eta,
        "mean_W_star": mean_W,
        "mean_logW_star": mean_logW,
        "mean_z_star": mean_z,
        "psiZ": psiZ,
        "F_star": F_star,
        "ess": ess,
        "ess_is": is_res["ess"],
        "ess_frac_is": is_res["ess_frac"],
        "logZ_is": is_res["logZ"],
        "D_bits_is": is_res["D_bits"],
        "D_nonneg_ok": bool(D_bits >= -1e-9),
        "C_pos_ok": bool(mean_C > 0.0),
        "warnings": warnings_stoch,
    }
    if smc_res is not None:
        out.update({
            "logZ_smc": smc_res["logZ_smc"],
            "logZ_ti": smc_res["logZ_ti"],
            "D_bits_smc": smc_res["D_bits_smc"],
            "D_bits_ti": smc_res["D_bits_ti"],
            "smc_steps": smc_res["n_steps"],
            "smc_min_ess_frac": smc_res["min_ess_frac"],
        })
    return out


def compute(
    n: int,
    N: float,
    vs: float,
    z_star: float,
    n_samples: int,
    seed: int,
    alpha: float,
    alpha_mode: str,
    alpha0: float | None = None,
    simpson_c: float | None = None,
    method: str = "auto",
    smc_particles: int | None = None,
    smc_sweeps: int = 6,
    repeats: int = 1,
    auto_ess_frac: float = 0.05,
    trait_scale: str = "mean",
    lnW_method: str = "series",
) -> dict:
    """Estimate η_maint and diagnostics.

    method:
      * "auto"  : deterministic Dirichlet-moment solver ("exact") when 2N is a
                  positive integer; otherwise IS (escalating to TI if ESS collapses).
      * "exact" : deterministic Dirichlet-moment solver (requires integer 2N ≥ 1).
      * "is"    : plain self-normalised importance sampling from φ.
      * "smc"   : sequential Monte Carlo normalising-constant estimator.
      * "ti"    : SMC + cubic-Hermite thermodynamic integration of log Z.
    """
    if alpha_mode != "direct":
        raise NotImplementedError(
            "cond-α is not wired yet; use --alpha-mode direct and set --alpha."
        )
    log_alpha, alpha_used, alpha0, scaling = _resolve_alpha(n, alpha, alpha0, simpson_c)

    n_layers = n + 1
    mu_in = alpha_used / (4.0 * N)

    # Deterministic solver has zero Monte Carlo variance, so 1 run suffices when exact:
    m_int = int(round(2.0 * N))
    will_use_exact = (method == "exact") or (
        method == "auto" and abs(2.0 * N - m_int) <= 1e-9 and m_int >= 1
    )
    n_runs = 1 if will_use_exact else max(1, repeats)

    runs = [
        _single_compute(
            n, N, vs, z_star, n_samples, seed + r, log_alpha, method,
            smc_particles, smc_sweeps, auto_ess_frac, trait_scale=trait_scale,
            lnW_method=lnW_method,
        )
        for r in range(n_runs)
    ]
    primary = runs[0]

    diagnostics: dict = {
        "repeats": len(runs),
        "method_used": primary["method_used"],
        "D_nonneg_ok": all(r["D_nonneg_ok"] for r in runs),
        "C_pos_ok": all(r["C_pos_ok"] for r in runs),
        "dpi_ok": all(r["dpi_ok"] for r in runs),
        "ess_frac_is": primary["ess_frac_is"],
        "warnings": list(primary.get("warnings", [])),
    }
    if primary["method_used"] == "exact":
        diagnostics["series_vs_fd_abs_err"] = primary["exact_series_vs_fd_abs_err"]
        diagnostics["series_tail_ratio_est"] = primary["exact_series_tail_ratio_est"]
        diagnostics["series_tail_upper_bound"] = primary["exact_series_tail_upper_bound"]
        diagnostics["fd_trunc_err"] = primary["exact_fd_trunc_err"]
        diagnostics["in_convexity_bracket"] = primary["exact_in_convexity_bracket"]
        diagnostics["psiZ_sum_err"] = primary["exact_psiZ_sum_err"]
    if len(runs) > 1:
        for key in ("eta_maint", "D_bits", "mean_C_bits", "logZ"):
            vals = np.array([r[key] for r in runs], dtype=float)
            finite = vals[np.isfinite(vals)]
            diagnostics[f"{key}_mean"] = float(np.mean(finite)) if finite.size else float("nan")
            diagnostics[f"{key}_std"] = float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0
    if primary.get("logZ_is") is not None and primary.get("logZ_smc") is not None:
        diagnostics["logZ_is_vs_smc"] = abs(primary["logZ_is"] - primary["logZ_smc"])
        diagnostics["logZ_ti_vs_smc"] = abs(primary["logZ_ti"] - primary["logZ_smc"])

    omega = omega_layers(n, vs, z_star, trait_scale=trait_scale)
    k_types = 2**n if n <= 40 else None
    near_vertex = (log_alpha + float(np.max(log_binoms(n)))) < -20.0

    return {
        "approx": "hamming_layer_dirichlet",
        "V": "−2N log W(x) + Σ (1−α_g) log x_g",
        "k_ploidy": 2,
        "n": n,
        "n_layers": n_layers,
        "K_genotypes": k_types,
        "N": N,
        "alpha_mode": alpha_mode,
        "scaling": scaling,
        "trait_scale": trait_scale,
        "alpha": alpha_used,
        "log_alpha": log_alpha,
        "alpha0": alpha0,
        "simpson_c": expected_simpson(alpha_used, n, log_alpha=log_alpha),
        "mu_into_implied": mu_in,
        "Vs": vs,
        "z_star": z_star,
        "n_samples": n_samples,
        "method": method,
        "method_used": primary["method_used"],
        "near_vertex": near_vertex,
        "ess": primary["ess"],
        "ess_is": primary["ess_is"],
        "D_bits": primary["D_bits"],
        "D_trait_bits": primary["D_trait_bits"],
        "dpi_ok": primary["dpi_ok"],
        "mean_C_bits": primary["mean_C_bits"],
        "eta_maint": primary["eta_maint"],
        "mean_W_star": primary["mean_W_star"],
        "mean_logW_star": primary["mean_logW_star"],
        "F_star": primary["F_star"],
        "mean_z_star": primary["mean_z_star"],
        "psiZ": primary["psiZ"],
        "omega_min": float(omega.min()),
        "omega_max": float(omega.max()),
        "D_bits_is": primary["D_bits_is"],
        "logZ_is": primary["logZ_is"],
        "logZ": primary["logZ"],
        "D_nonneg_ok": primary["D_nonneg_ok"],
        "C_pos_ok": primary["C_pos_ok"],
        "logZ_smc": primary.get("logZ_smc"),
        "logZ_ti": primary.get("logZ_ti"),
        "D_bits_smc": primary.get("D_bits_smc"),
        "D_bits_ti": primary.get("D_bits_ti"),
        "smc_steps": primary.get("smc_steps"),
        "smc_min_ess_frac": primary.get("smc_min_ess_frac"),
        "exact_mean_logW_method": primary.get("exact_mean_logW_method"),
        "exact_mean_logW_series": primary.get("exact_mean_logW_series"),
        "exact_mean_logW_fd": primary.get("exact_mean_logW_fd"),
        "exact_series_vs_fd_abs_err": primary.get("exact_series_vs_fd_abs_err"),
        "exact_series_last_term": primary.get("exact_series_last_term"),
        "exact_series_tail_ratio_est": primary.get("exact_series_tail_ratio_est"),
        "exact_series_tail_upper_bound": primary.get("exact_series_tail_upper_bound"),
        "exact_series_terms_used": primary.get("exact_series_terms_used"),
        "exact_fd_trunc_err": primary.get("exact_fd_trunc_err"),
        "exact_in_convexity_bracket": primary.get("exact_in_convexity_bracket"),
        "exact_psiZ_sum_err": primary.get("exact_psiZ_sum_err"),
        "warnings": primary.get("warnings", []),
        "diagnostics": diagnostics,
    }


# ───────────────────────────── validation ────────────────────────────────────
def validate(verbose: bool = True) -> dict:
    """Comprehensive validation suite for all deterministic and stochastic components."""
    report: dict = {
        "fd_poly": [],
        "beta_quad": [],
        "moments": [],
        "bivariate_moments": [],
        "cases": [],
        "smc_termination_check": False,
        "exact_grid": [],
    }

    # (1) Central finite-difference coefficients unit test on polynomials up to degree 2p:
    for p in (1, 2, 4, 6, 8):
        cw = _fd_central_weights(p)
        m0 = 10.0
        max_poly_err = 0.0
        for deg in range(1, 2 * p + 1):
            f_fn = lambda x, d=deg: (x / m0) ** d
            df_exact = (deg / m0) * ((m0 / m0) ** (deg - 1))
            df_num = float(sum(cw[j - 1] * (f_fn(m0 + j) - f_fn(m0 - j)) for j in range(1, p + 1)))
            max_poly_err = max(max_poly_err, abs(df_num - df_exact))
        report["fd_poly"].append({"p": p, "max_deg": 2 * p, "max_abs_err": max_poly_err})
        if verbose:
            print(f"[fd-poly] p={p} (deg 1..{2*p:2d}): max |df_fd − df_exact| = {max_poly_err:.2e}")

    # (2) Beta Gauss–Jacobi quadrature (scipy.special.roots_jacobi) vs analytical Beta moments
    #     and convergence across quadrature orders deg = 12, 24, 36, 48:
    for (b_par, c_par) in [(0.01, 0.5), (0.1, 0.2), (0.5, 0.5), (1.0, 1.0), (2.5, 0.3)]:
        x_q, w_q = _beta_gauss(b_par, c_par, 24)
        max_m_err = 0.0
        for k_pow in range(6):
            for l_pow in range(6):
                thy = math.exp(
                    math.lgamma(b_par + k_pow)
                    + math.lgamma(c_par + l_pow)
                    - math.lgamma(b_par + c_par + k_pow + l_pow)
                    - (math.lgamma(b_par) + math.lgamma(c_par) - math.lgamma(b_par + c_par))
                )
                emp = float(np.sum(w_q * (x_q ** k_pow) * ((1.0 - x_q) ** l_pow)))
                max_m_err = max(max_m_err, abs(emp - thy))
        # Order convergence on smooth tilted integrand exp(-4 (x - 0.3)^2):
        vals_deg = {}
        for d_ord in (12, 24, 36, 48):
            xd, wd = _beta_gauss(b_par, c_par, d_ord)
            vals_deg[d_ord] = float(np.sum(wd * np.exp(-4.0 * (xd - 0.3) ** 2)))
        conv_12_24 = abs(vals_deg[24] - vals_deg[12])
        conv_24_48 = abs(vals_deg[48] - vals_deg[24])
        report["beta_quad"].append({
            "b": b_par, "c": c_par, "max_moment_err": max_m_err,
            "conv_12_24": conv_12_24, "conv_24_48": conv_24_48,
        })
        if verbose:
            print(f"[beta-quad] Beta({b_par:4.2f}, {c_par:4.2f}): "
                  f"max moment err (k,l≤5) = {max_m_err:.2e}  "
                  f"|I_24−I_12|={conv_12_24:.2e}  |I_48−I_24|={conv_24_48:.2e}")

    # (3) Sampler moments for the LAYER Dirichlet(a_k), a_k = α C(n,k):
    for n, log_alpha in [(3, math.log(2.0)), (6, math.log(0.05)),
                         (8, log_alpha_from_simpson(0.3, 8))]:
        rng = np.random.default_rng(0)
        logB = log_binoms(n)
        X = sample_layer_dirichlet(log_alpha, logB, rng, 400000)
        a = math.exp(log_alpha) * np.exp(logB)
        a0 = a.sum()
        emp_mean = X.mean(axis=0)
        thy_mean = a / a0
        emp_layer2 = float((X**2).sum(axis=1).mean())
        thy_layer2 = float(np.sum(a * (a + 1.0)) / (a0 * (a0 + 1.0)))
        mean_err = float(np.max(np.abs(emp_mean - thy_mean)))
        layer2_err = abs(emp_layer2 - thy_layer2)
        report["moments"].append(
            {"n": n, "log_alpha": log_alpha, "mean_max_abs_err": mean_err,
             "layer2_abs_err": layer2_err, "thy_layer2": thy_layer2,
             "emp_layer2": emp_layer2}
        )
        if verbose:
            print(f"[moments] n={n} logα={log_alpha:+.3f}  "
                  f"max|ΔE[X_k]|={mean_err:.2e}  "
                  f"ΔE[Σ_k X_k²]={layer2_err:.2e} "
                  f"(thy={thy_layer2:.4f} emp={emp_layer2:.4f})")

    # (4) Complete deterministic moment solver vs converged Gauss–Jacobi quadrature
    #     (including mixed moments E_ρ*[(1−W/w_max)^j], logZ, E[lnW], E[A/W], D, C, η, ψ^Z):
    cases = [
        dict(n=1, N=20.0, vs=0.0625, z_star=0.0, alpha=2.0, trait_scale="mean"),
        dict(n=1, N=80.0, vs=0.02,   z_star=0.0, alpha=2.0, trait_scale="mean"),
        dict(n=2, N=50.0, vs=0.0625, z_star=0.5, alpha=2.0, trait_scale="mean"),
        dict(n=2, N=50.0, vs=0.0625, z_star=0.5, simpson_c=0.4, trait_scale="mean"),
        dict(n=2, N=50.0, vs=0.02,   z_star=0.3, simpson_c=0.5, trait_scale="sqrt"),
        dict(n=3, N=40.0, vs=0.0625, z_star=0.5, alpha=1.0, trait_scale="mean"),
        dict(n=3, N=30.0, vs=0.02,   z_star=0.5, simpson_c=0.3, trait_scale="sqrt"),
    ]
    for cs in cases:
        n = cs["n"]
        ts = cs.get("trait_scale", "mean")
        log_alpha, _, _, scaling = _resolve_alpha(
            n, cs.get("alpha", 2.0), None, cs.get("simpson_c")
        )
        deg = 64 if n == 1 else (48 if n == 2 else 36)
        ref = reference_quadrature(
            n, cs["N"], cs["vs"], cs["z_star"], log_alpha, deg=deg, trait_scale=ts
        )
        omega_cs = omega_layers(n, cs["vs"], cs["z_star"], trait_scale=ts)
        ex = exact_moments_estimate(
            n, cs["N"], omega_cs, log_binoms(n), log_alpha, trait_scale=ts
        )
        k_cmp = min(6, ex["delta_moments"].size, ref["delta_moments"].size)
        max_delta_mom_err = (
            float(np.max(np.abs(ex["delta_moments"][:k_cmp] - ref["delta_moments"][:k_cmp])))
            if k_cmp > 0
            else 0.0
        )
        max_psi_err = float(np.max(np.abs(ex["psiZ"] - ref["psiZ"])))
        row = {
            "case": cs, "scaling": scaling, "trait_scale": ts,
            "ref_eta": ref["eta_maint"], "exact_eta": ex["eta_maint"],
            "exact_eta_rel_err": abs(ex["eta_maint"] - ref["eta_maint"]) / abs(ref["eta_maint"]),
            "exact_logZ_abs_err": abs(ex["logZ"] - ref["logZ"]),
            "exact_lnW_series_abs_err": abs(ex["mean_logW_series"] - ref["mean_logW"]),
            "exact_lnW_fd_abs_err": abs(ex["mean_logW_fd"] - ref["mean_logW"]),
            "exact_AoW_abs_err": abs(ex["mean_A_over_W"] - ref["mean_A_over_W"]),
            "exact_D_abs_err": abs(ex["D_bits"] - ref["D_bits"]),
            "exact_C_abs_err": abs(ex["mean_C_bits"] - ref["mean_C_bits"]),
            "exact_psiZ_max_err": max_psi_err,
            "exact_delta_mom_max_err": max_delta_mom_err,
            "quad_conv_eta_err": ref["quad_conv_eta_err"],
        }
        report["cases"].append(row)
        if verbose:
            print(
                f"[quad-vs-exact] n={n} {ts:4s} {scaling:15s} N={cs['N']:4.0f} Vs={cs['vs']:6.4f} z*={cs['z_star']:+.2f}\n"
                f"    D (bits)   : ref={ref['D_bits']:13.9f}  exact={ex['D_bits']:13.9f}  abs_err={row['exact_D_abs_err']:.2e}\n"
                f"    <C>_* (bits): ref={ref['mean_C_bits']:13.9f}  exact={ex['mean_C_bits']:13.9f}  abs_err={row['exact_C_abs_err']:.2e}\n"
                f"    eta_maint  : ref={ref['eta_maint']:13.9f}  exact={ex['eta_maint']:13.9f}  rel_err={row['exact_eta_rel_err']:.2e} (quad_conv={ref['quad_conv_eta_err']:.1e})\n"
                f"    components : |ΔlogZ|={row['exact_logZ_abs_err']:.2e}  |ΔlnW_ser|={row['exact_lnW_series_abs_err']:.2e}  "
                f"|ΔlnW_fd|={row['exact_lnW_fd_abs_err']:.2e}  |Δ(A/W)|={row['exact_AoW_abs_err']:.2e}  "
                f"max|Δψ|={max_psi_err:.2e}  max|Δμ_Δ|={max_delta_mom_err:.2e}"
            )

    # (5) SMC premature-termination exception check:
    try:
        omega_t = omega_layers(4, 0.01, 0.5)
        smc_estimate(4, 100.0, omega_t, log_binoms(4), math.log(0.1), 200,
                     np.random.default_rng(0), max_steps=1)
        report["smc_termination_check"] = False
    except RuntimeError:
        report["smc_termination_check"] = True
    if verbose:
        print(f"[smc-term] raises RuntimeError when 2N not reached: {report['smc_termination_check']}")

    # (6) Deterministic moment solver across n=2..100, N=10..100, fixed Simpson c:
    report["exact_grid"] = []
    grid_cases = [
        (4, 20.0, 0.0625, 0.5, 0.3, "mean"),
        (4, 20.0, 0.0625, 0.0, 0.3, "sqrt"),
        (16, 50.0, 0.02, 0.65, 0.3, "mean"),
        (16, 50.0, 0.02, 0.5, 0.3, "sqrt"),
        (50, 80.0, 0.02, 0.5, 0.3, "sqrt"),
        (100, 100.0, 0.0625, 0.0, 0.3, "sqrt"),
        (100, 100.0, 0.0625, 0.5, 0.5, "sqrt"),
    ]
    for (gn, gN, gvs, gzs, gc, gts) in grid_cases:
        la_g, _, _, _ = _resolve_alpha(gn, 2.0, None, gc)
        om_g = omega_layers(gn, gvs, gzs, trait_scale=gts)
        ex_g = exact_moments_estimate(gn, gN, om_g, log_binoms(gn), la_g, trait_scale=gts)
        report["exact_grid"].append(ex_g)
        if verbose:
            print(
                f"[exact-grid] n={gn:3d} N={gN:5.1f} c={gc} Vs={gvs:6.4f} z*={gzs:+.2f} [{gts:4s}]  "
                f"η={ex_g['eta_maint']:8.4f} D={ex_g['D_bits']:8.4f} D_Z={ex_g['D_trait_bits']:7.4f} "
                f"C={ex_g['mean_C_bits']:9.6f} E[z]={ex_g['mean_z']:+.4f} | "
                f"|ser−fd|={ex_g['series_vs_fd_abs_err']:.1e} tail_est={ex_g['series_tail_ratio_est']:.1e} "
                f"in_brk={ex_g['in_convexity_bracket']} warn={len(ex_g['warnings'])}"
            )
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=2)
    p.add_argument("--N", type=float, default=50.0)
    p.add_argument(
        "--alpha",
        type=float,
        default=2.0,
        help="Dirichlet exponent α_g ≡ α (slide: α = 4N μ_→g). Direct mode.",
    )
    p.add_argument(
        "--alpha-mode",
        choices=("direct", "cond"),
        default="direct",
        help="direct: set α. cond: later, from per-locus mutation kernel.",
    )
    p.add_argument(
        "--alpha0",
        type=float,
        default=None,
        help="If set, hold α₀ = Kα = 2^n α fixed and use α(n)=α₀/2^n (overrides --alpha).",
    )
    p.add_argument(
        "--simpson-c",
        type=float,
        default=None,
        help="If set, hold E[S]=(α+1)/(Kα+1)=c and use α=(1-c)/(cK-1) (overrides --alpha/--alpha0).",
    )
    p.add_argument("--Vs", type=float, default=0.0625)
    p.add_argument("--z-star", type=float, default=0.5)
    p.add_argument(
        "--trait-scale",
        choices=("mean", "sqrt"),
        default="mean",
        help="mean: z_n(g)=(1/n)Σ g_i = k/n. sqrt: z_n(g)=(1/√n)Σ(g_i-1/2)=(k-n/2)/√n.",
    )
    p.add_argument("--samples", type=int, default=20000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--method", choices=("auto", "is", "smc", "ti", "exact"), default="auto",
        help="auto: exact when 2N is an integer, else IS/TI. is/smc/ti/exact force an estimator.",
    )
    p.add_argument(
        "--lnW-method", choices=("series", "fd"), default="series",
        help="In exact mode, evaluate E_{ρ*}[ln W] via 'series' (bivariate cumulant series) or 'fd' (central finite differences).",
    )
    p.add_argument("--smc-particles", type=int, default=None)
    p.add_argument("--smc-sweeps", type=int, default=6)
    p.add_argument("--repeats", type=int, default=1,
                   help="Independent seeds; reports across-seed mean/std diagnostics.")
    p.add_argument("--validate", action="store_true",
                   help="Run the sampler-moment and quadrature validation suite and exit.")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    if args.validate:
        validate(verbose=True)
        return

    res = compute(
        n=args.n,
        N=args.N,
        vs=args.Vs,
        z_star=args.z_star,
        n_samples=args.samples,
        seed=args.seed,
        alpha=args.alpha,
        alpha_mode=args.alpha_mode,
        alpha0=args.alpha0,
        simpson_c=args.simpson_c,
        method=args.method,
        smc_particles=args.smc_particles,
        smc_sweeps=args.smc_sweeps,
        repeats=args.repeats,
        trait_scale=args.trait_scale,
        lnW_method=args.lnW_method,
    )
    print("Boltzmann on Hamming layers  ρ ∝ W^{2N} Π x_g^{α−1}  (exact reduction)")
    print(f"  n={res['n']}  layers={res['n_layers']}  K={res['K_genotypes']}  N={res['N']}")
    print(f"  scaling={res['scaling']}  α={res['alpha']:.6g}  α₀={res['alpha0']:.6g}  E[S]={res['simpson_c']:.6g}")
    print(f"  α-mode={res['alpha_mode']}  (μ_→g=α/(4N)={res['mu_into_implied']:.6g})")
    print(f"  Vs={res['Vs']}  z*={res['z_star']}  samples={res['n_samples']}  ESS={res['ess']:.4g}")
    print(f"  D      = KL(ρ* ‖ ρ_φ)   = {res['D_bits']:.6g} bits")
    print(f"  ⟨C⟩_*  = E_{{ρ*}}[C(x)]   = {res['mean_C_bits']:.6g} bits")
    print(f"  η_maint = D / (2 N ⟨C⟩_*) = {res['eta_maint']:.6g}   (k=2 from 2N in V)")
    print(f"  ⟨log W⟩_* = {res['mean_logW_star']:.6g} nats   ⟨W⟩_* = {res['mean_W_star']:.6g}")
    print(f"  F* = ⟨ln W⟩_* − D_nats/(2N) = log Z/(2N) = {res['F_star']:.6g} nats")
    print(f"  E[z]_* = {res['mean_z_star']:.6g}")
    # Diagnostics (new; do not disturb the lines above).
    print(f"  [diag] method={res['method_used']}  D_trait=KL(ψ^Z‖φ^Z)={res['D_trait_bits']:.6g} bits  "
          f"DPI(D_trait≤D):{res['dpi_ok']}  D≥0:{res['D_nonneg_ok']}  C>0:{res['C_pos_ok']}")
    if res.get("ess_is") is not None:
        print(f"  [diag] IS ESS={res['ess_is']:.4g} (frac={res['diagnostics']['ess_frac_is']:.2e})")
    if res.get("logZ_smc") is not None:
        print(f"  [diag] logZ  IS={res['logZ_is']:.6g}  SMC={res['logZ_smc']:.6g}  "
              f"TI={res['logZ_ti']:.6g}  (SMC steps={res['smc_steps']}, "
              f"min ESS frac={res['smc_min_ess_frac']:.2f})")
    if res.get("exact_mean_logW_method") is not None:
        print(f"  [diag] exact lnW={res['exact_mean_logW_method']} "
              f"(terms={res['exact_series_terms_used']})  "
              f"|series−fd|={res['exact_series_vs_fd_abs_err']:.2e}  "
              f"tail_est={res['exact_series_tail_ratio_est']:.2e}  "
              f"tail_bound={res['exact_series_tail_upper_bound']:.2e}  "
              f"fd_res={res['exact_fd_trunc_err']:.2e}  "
              f"in_bracket={res['exact_in_convexity_bracket']}  "
              f"|Σψ−1|={res['exact_psiZ_sum_err']:.2e}")
    for w_msg in res.get("warnings", []):
        print(f"  [warn] {w_msg}")
    if res["diagnostics"]["repeats"] > 1:
        d = res["diagnostics"]
        print(f"  [diag] over {d['repeats']} seeds: "
              f"η={d.get('eta_maint_mean', float('nan')):.6g}±{d.get('eta_maint_std', 0.0):.3g}  "
              f"D={d.get('D_bits_mean', float('nan')):.6g}±{d.get('D_bits_std', 0.0):.3g}")
    if res["near_vertex"]:
        print("  [diag] near-vertex regime (α→0): ⟨C⟩→0 so η is ill-conditioned.")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        serialisable = {k: v for k, v in res.items()}
        args.out.write_text(json.dumps(serialisable, indent=2, default=str) + "\n")
        print(f"  wrote {args.out}")


if __name__ == "__main__":
    main()
