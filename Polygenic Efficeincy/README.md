# Polygenic efficiency

Same additive trait, more phenotype classes: how much equilibrium information does selection maintain, what does that cost, and does giving the optimal phenotype more genotypes make the maintenance more efficient?

**[Explore the public site](https://hilalifchitz.github.io/Info-Evo-GP-Maps/index.html)**

## Canvases

Each title opens a page on the same site as the public link above.

**[Maintenance efficiency across fitness distributions](https://hilalifchitz.github.io/Info-Evo-GP-Maps/fitness-distribution.html)**

The comparisons already computed. One part varies the spread of the fitness values. One part ties more and more phenotypes at fitness 1. One part keeps a binomial neutral distribution and one list of 33 fitness numbers, and moves which phenotype receives the highest fitness. Each result is reported as $\eta$, $D^{\ast}$, and $\eta/(4N/\theta)$.

**[How the spread of fitness across phenotypes sets maintenance efficiency](https://hilalifchitz.github.io/Info-Evo-GP-Maps/fitness-maintenance.html)**

The neutral weights $p_j$ and the fitness of each phenotype are chosen separately. Phenotype $j$ is the number of 1s. You can set the weights, the fitness values, and the population size, and read off $D^{\ast}$, the cost, and $\eta$. The defaults are $P = 33$, $N = 50$, $\theta = 4$.

Canvas source (opens the file in git): **[`fitness-distribution-maintenance.canvas.tsx`](fitness-distribution-maintenance.canvas.tsx)**. The free-fitness competition has its own interactive page (linked below); the skewness study ("Skewness and maintenance efficiency") lives only in this source for now.

**[Free fitness and the competition between neutral architectures](https://hilalifchitz.github.io/Info-Evo-GP-Maps/free-fitness.html)**

Free fitness $F = \langle w\rangle - D/2N = \ln Z / 2N$ is the score selection maximizes. This page reproduces the binary TF-binding model of Barton & Tkačik (PNAS 2026): the regulatory parameter $q$ is the neutral fraction of sequence space that binds a TF, a fraction $f$ of loci are selected to bind, and each error costs $s$. Move $N$, $s$, $f$, and the number of replicated loci $n$ to watch the fitness–information trade-off, the Boltzmann competition $\psi(q)$, and frequency matching $q^{\ast}\to f$.

**[Phenotype distribution as the number of loci grows](https://hilalifchitz.github.io/Info-Evo-GP-Maps/phenotype-vs-n.html)**

The Hamming model. Neutral weights are binomial, fitness is stabilizing selection on the scaled number of 1s, and the plots follow both distributions as the number of loci grows.

```bash
conda activate miso          # ~/miniconda3/envs/miso
cd "Polygenic Efficeincy"
```

---

## Model

Haploid Wright–Fisher diffusion on phenotype-class frequencies. A genotype is a binary string of length $n$. Phenotypes are Hamming weights $k=0,\ldots,n$, so there are $P=n+1$ classes,

$$
z_k=\frac{k-n/2}{\sqrt{n}}.
$$

Symmetric parent-independent mutation gives a neutral Dirichlet law with total concentration held fixed,

$$
Y\sim\mathrm{Dir}(\alpha_0,\ldots,\alpha_n),
\qquad
\alpha_k=\theta\,\binom{n}{k}/2^{n},
\qquad
\theta=4.
$$

Gaussian stabilizing selection, optimum $z^{\ast}=0$,

$$
\omega_k=\exp\Bigl[-\beta\frac{(z_k-z^{\ast})^{2}}{2V_s}\Bigr],
\qquad
W(y)=\sum_k y_k\omega_k.
$$

The diffusion potential is $V=-2N\log W$, so the selected equilibrium is

$$
\psi^{\ast}(y)=\frac{W(y)^{2N}}{Z}\,\varphi^{\ast}(y),
\qquad
Z=\mathbb E_{\varphi^{\ast}}[W^{2N}].
$$

With $N=50$ the weight is $W^{100}$. Information and cost, in bits,

$$
D^{\ast}=\frac{2N\,\mathbb E_{\psi^{\ast}}[\log W]-\log Z}{\log 2},
\qquad
\langle C\rangle_{\ast}=\mathbb E_{\psi^{\ast}}\Bigl[\sum_k\frac{Y_k\omega_k}{W}\log_2\frac{\omega_k}{W}\Bigr].
$$

Haploid maintenance efficiency divides by $N$, the $k=1$ of the slides,

$$
\eta_{\mathrm{maint}}=\frac{D^{\ast}}{N\langle C\rangle_{\ast}}.
$$

`eta_maint_boltzmann.py` is the genotype-simplex solver. Its printed `eta_maint` divides by $2N$ instead. The curve and redundancy scripts below convert to the haploid ratio. `search_eta_vs_n.py` reports the solver’s $D/(2N\langle C\rangle_{\ast})$.

Under weak selection, for a non-constant fitness landscape,

$$
\lim_{\beta\to 0}\eta_{\mathrm{maint}}=\frac{4N}{\theta}=50
$$

at these parameters, for every mutation weight. The limit is $0/0$ at exactly $\beta=0$.

---

## Information and efficiency against the number of phenotypes

Script: `verify_eta_sqrt_theta.py`. Moments of $W^{2N}$ are a truncated Dirichlet polynomial product (mpmath). $\mathbb E[\log W]$ is a Taylor expansion about $\mathbb E_{\psi^{\ast}}[W]$, cross-checked by finite differences. Run `python verify_eta_sqrt_theta.py --quick` for the $n=4$ check. The full ladder rewrites `figures/{maintenance_efficiency,equilibrium_information,equilibrium_cost}_vs_n.*`.

At $V_s=0.0625$, $\beta=1$, even $n$ (a class sits on $z^{\ast}=0$):

| $n$ | $P$ | $D^{\ast}$ (bits) | $\langle C\rangle_{\ast}$ (bits) | $\eta$ |
|---:|---:|---:|---:|---:|
| 4 | 5 | 9.988 | 0.02625 | 7.609 |
| 16 | 17 | 12.439 | 0.02515 | 9.891 |
| 64 | 65 | 13.536 | 0.02488 | 10.880 |
| 124 | 125 | 13.718 | — | 11.056 |
| 128 | 129 | 13.717 | — | **11.057** |
| 65536 | 65537 | 13.366 | 0.02470 | 10.822 |

$\eta$ peaks at $P=129$. $D^{\ast}$ peaks one step earlier, at $P=125$, because the cost is still falling slightly there. From about $P=1000$ through $P=65537$ both have reached a continuous-phenotype plateau: $D^{\ast}\approx 13.37$ bits, $\langle C\rangle_{\ast}\approx 0.0247$ bits, $\eta\approx 10.82$. The post-peak drop is about 0.35 bits of information and 0.23 in efficiency.

The plateau is a balance of two terms inside $D^{\ast}$. $-\log_2 Z$ is the rarity of a population this fit. It rises with $P$ and then saturates near 19.5 bits. $2N\,\mathbb E[\log_2 W]$ is the deduction for the equilibrium not being perfectly fit. It keeps getting worse (about $-5$ bits near the peak, about $-6.1$ on the plateau) because neighboring classes become usable substitutes for the single perfect class. A one-class counterfactual, in which every other class has fitness 0, keeps rising with $n$.

Odd $n$ puts the optimum halfway between two classes. Those populations store less information and are less efficient. At $n=36$ versus $n=37$, $V_s=0.0625$: the even case has a class with $\omega=1$, $D^{\ast}=13.19$, $\eta=10.57$; the odd case has best fitness $\approx 0.947$, $D^{\ast}=11.21$, $\eta=9.30$. The odd population is rarer, but the fitness deduction is larger, and the second effect wins. The gap closes once the phenotype grid is fine relative to the fitness peak.

Neutral checks, the same for every $n$: $\mathbb E[m]=0$, $\mathrm{Var}(m)=1/(4(\theta+1))=0.05$, $\mathbb E[v]=0.2$. An independent Gauss–Jacobi quadrature at $n=4$ matches the moment result ($D^{\ast}=9.987765$, $\eta=7.608754$).

### Width of the fitness peak

`python _vs_scan.py` recomputes the same weight at several $V_s$. Only the ratio $\beta/V_s$ sets relative fitness. The four curves are what `figures/maintenance_efficiency_vs_n.*`, `equilibrium_information_vs_n.*`, and `equilibrium_cost_vs_n.*` currently show. Solid circles: a class at $z^{\ast}=0$. Dashed squares: the optimum between two classes. $V_s$ is written at the right-hand end of each solid curve. The horizontal axis is $P$, on a log scale, out to $P=8193$.

Narrower peaks store more information, cost more, and are less efficient. Large-$P$ plateaus, class at the optimum:

| $V_s$ | $\sqrt{V_s}$ vs phenotypic sd $1/2$ | $D^{\ast}$ | $\langle C\rangle_{\ast}$ | $\eta$ |
|---:|---:|---:|---:|---:|
| 0.02 | 0.14 | 16.82 | 0.0366 | 9.19 |
| 0.0625 | 0.25 | 13.37 | 0.0247 | 10.82 |
| 0.25 | 0.50 | 8.03 | 0.0101 | 15.90 |
| 1 | 1 | 3.21 | 0.00253 | 25.35 |

At $V_s=1$, $\eta\approx 25.35$ is still above the weak-selection value 50 and is still drifting down as $P$ grows. The even/odd gap is large at $V_s=0.02$ and has essentially closed at $V_s=1$.

Two odd-$n$ points are omitted because the centered log series refuses them, not because the model stops: $V_s=0.02$ at $n=7$ and $n=15$, and $V_s=0.25$ at $n=31$. The dashed $V_s=0.02$ curve therefore starts later than $P=8$.

---

## Genetic redundancy of the optimal phenotype

Question: at finite selection, does increasing the neutral weight of the optimal phenotype make maintenance more efficient?

Parent-independent mutation with total concentration $\theta$ fixed. The neutral weight of phenotype $j$ is $p_j$, and the rate of leaving it is $\lambda_j=\mu_0(1-p_j)$. Raising $p_j$ lowers that escape rate. It also raises mutation into $j$, and it moves the neutral Dirichlet distribution. The calculations below are that combined effect. They are global parent-independent weights, not local one-mutation robustness on a genotype network. A real preimage has to be an integer count $B_j$ with $p_j=B_j/2^{n}$. The curves are smooth in the continuous weight, so a nearby integer fraction has the same direction.

Script: `redundancy_maint.py`. It calls `exact_moments_estimate` in `eta_maint_boltzmann.py` and does not change that solver’s equilibrium or its $D/(2N\langle C\rangle_{\ast})$ definition. Fitness is divided by its maximum before the call. That leaves $D^{\ast}$ and $\langle C\rangle_{\ast}$ unchanged and keeps the cost recurrence, which assumes $\omega\le 1$, valid for directional fitness $e^{\beta z}$.

`redundancy_analysis.py` checks the path derivative and the weak-selection expansion.

### Three phenotypes

$z=(-1,0,1)$, $N=50$, $\theta=4$. Stabilizing selection uses $V_s=0.25$ and the optimum at $z=0$, with

$$
p(r)=\Bigl(\frac{1-r}{2},\, r,\, \frac{1-r}{2}\Bigr),
\qquad r\in[0.05,0.95].
$$

| $\beta$ | $\eta(0.05)$ | $\eta(0.95)$ | $D^{\ast}(0.05)\to D^{\ast}(0.95)$ |
|---:|---:|---:|---|
| 0.05 | 65.51 | 32.40 | 4.33 → 0.16 bits |
| 0.5 | 15.50 | 10.22 | 16.98 → 0.58 bits |
| 2 | 7.80 | 5.43 | 19.45 → 0.70 bits |

$D^{\ast}$, $\langle C\rangle_{\ast}$, and $\eta$ all fall as the optimum gets more genotypes. A rare optimum sits above the weak-selection value 50. A very common optimum sits below it. Information falls by a larger fraction than the cost, so the ratio falls.

Directional selection, $\omega_j=e^{\beta z_j}$, optimum at $z=1$, symmetric flanks, has the same shape at a slightly higher level: $\eta$ goes from 55.55 to 34.26 at $\beta=0.05$, from 18.72 to 11.97 at $\beta=0.5$, and from 8.82 to 6.09 at $\beta=2$. At $\beta=0.05$, $D^{\ast}$ rises slightly and then falls, while $\eta$ decreases throughout.

Figures:

- `figures/robustness_stabilizing_{D,C,eta}.png`
- `figures/robustness_directional_{D,C,eta}.png` (symmetric flanks)
- `figures/robustness_directional_allocations_eta.png`

The allocation figure shares the leftover weight $1-r$ in three ways: equally, on the fitter non-optimal phenotype, or on the least-fit one. At $\beta=0.5$ and $\beta=2$, weight on the fitter neighbor is the highest curve and weight on the worst phenotype is the lowest. At $\beta=0.05$ those curves cross. The level depends on where the non-optimal genotypes sit, not only on $r$.

On four phenotypes, directional selection, $\beta=1$, $N=50$, $\theta=4$:

| $r$ | uniform | fitter neighbors | less-fit neighbors |
|---:|---:|---:|---:|
| 0.2 | 9.24 | 11.07 | 8.08 |
| 0.5 | 8.12 | 9.67 | 7.13 |
| 0.8 | 7.45 | 8.85 | 6.56 |

The gap between allocations at fixed $r$ is larger than the drop from $r=0.2$ to $r=0.8$ inside one allocation. Forty Dirichlet$(1,1,1,1)$ draws overlap in the same way: $p_{\mathrm{opt}}\in[0.05,0.2]$ gives $\eta$ from 8.08 to 12.12, and $p_{\mathrm{opt}}\in[0.4,0.6]$ gives 7.57 to 9.84.

Phenotypes that share a fitness combine. $W$ and the cost depend on them only through their total frequency, and a sum of Dirichlet coordinates is Beta with the summed parameter. Splitting a shared optimum between two equally fit classes leaves $\eta$ unchanged. Phenotypes with different fitnesses do not combine, which is why the allocation curves sit apart.

### The grid

`redundancy_maint.py` then sweeps $P\in\{3,4,5\}$, $N\in\{10,20,50,100\}$, $\theta\in\{0.5,1,2,4,8,16\}$, $\beta\in\{0.05,0.5,2\}$, stabilizing selection with the optimum on a class and between classes, directional selection, and the three allocations. A step counts only when it exceeds the solver’s series-versus-finite-difference uncertainty. Classification is written to `redundancy_grid.csv` (gitignored, like the other csv files; rerun the script).

Of 1944 curves, 1920 decrease. The other 24 are non-monotonic. All 24 are at $\beta=0.05$, with the non-optimal weight on the fittest alternatives. Each rises from $r=0.1$ to $r=0.2$ (the smallest rise is 0.006, against an uncertainty near $10^{-10}$) and then falls, ending below where it started. None increases from the first grid point to the last.

### First correction past weak selection

On the symmetric stabilizing path the two flanks have the same fitness, a log-fitness gap $\alpha=(z_{\mathrm{flank}}-z^{\ast})^{2}/(2V_s)$ below the optimum ($\alpha=2$ at $V_s=0.25$). The order-$\beta^{2}$ pieces of $D^{\ast}$ and $\langle C\rangle_{\ast}$ are both proportional to the neutral variance of mean fitness, so $p$ cancels and the ratio is $4N/\theta$. The next term is the first one that depends on $r$:

$$
\eta_{\mathrm{maint}}
=
\frac{4N}{\theta}
\left[
1+\beta\alpha(1-2r)\frac{2N+\theta}{3(\theta+2)}+O(\beta^{2})
\right].
$$

Its derivative in $r$ is negative for every $N>0$, $\theta>0$, $\beta>0$, and $\alpha>0$. At $N=50$, $\theta=4$, $r=0.2$, the predicted slope of $\eta$ against $\beta$ is 346.7. The computed slope at $\beta=0.002$ is 340.7. At $r=0.5$ the order-$\beta$ piece vanishes by symmetry and the order-$\beta^{2}$ piece is negative.

Along a path that keeps the fitness landscape fixed, an observable $f$ that does not depend on $r$ satisfies

$$
\frac{d}{dr}\mathbb E_{\psi^{\ast}}[f]
=
\theta\,\mathrm{Cov}_{\psi^{\ast}}\Bigl(f,\sum_j p_j'(r)\log Y_j\Bigr).
$$

Central differences of the exact solver reproduce this for $D^{\ast}$ and $\langle C\rangle_{\ast}$ to about 0.1% at $r=0.2$ and $r=0.5$. At $r=0.8$ the flank Dirichlet parameters are 0.4, and a Gauss–Jacobi rule integrates $\log Y$ slowly. Raising the degree from 64 to 256 moves the covariance estimate toward the finite difference. Both derivatives are negative on the three-phenotype paths.

In the strong-selection limit the flanks are lethal and the selected frequency of the optimum is $\mathrm{Beta}(\theta r+2N,\theta(1-r))$. At $N=50$, $\theta=4$ this limit is $\eta=6.838$ at $r=0.1$ and $\eta=5.108$ at $r=0.9$. The $\beta=8$ computation agrees to the printed digits, and the closed form decreases in $r$ for every $(N,\theta)$ pair in the grid.

Small $\theta$ enlarges the fractional correction. Large $\theta$ sends the baseline $4N/\theta$ to zero, while the fractional correction tends to $\beta\alpha(1-2r)/3$.

### Checks

- The redundancy wrapper matches a binomial Hamming call of `exact_moments_estimate`.
- Flat fitness gives $D^{\ast}=\langle C\rangle_{\ast}=0$.
- Permuting phenotype labels, fitnesses, and weights together leaves $\eta$ unchanged.
- Independent Gauss–Jacobi quadrature on the 3-simplex agrees to $|\Delta D|\le 1.5\times 10^{-11}$.
- Series and finite-difference estimates of $\mathbb E[\log W]$ differ by about $10^{-14}$. The uncertainty on $\eta$ is near $10^{-10}$ or smaller. The steps that set the trends are much larger.
- At $\beta=0.001$, $\eta$ on the symmetric stabilizing path runs from 50.52 to 49.48 as $r$ goes from 0.05 to 0.95, around the limit 50.

---

## Where the fitness values sit

The sections above tie fitness to the Hamming phenotype. The next question separates the two. Phenotype $j$ is still the number of 1s, $j=0,\ldots,P-1$. The neutral weights $p_j$ and the fitnesses $\omega_j$ are chosen independently. The equilibrium is the same Dirichlet-moment calculation: weight $W^{2N}$, $D^{\ast}=(2N\,\mathbb E_{\psi^{\ast}}[\ln W]-\ln Z)/\ln 2$, and haploid $\eta=D^{\ast}/(N\langle C\rangle_{\ast})$. Constant fitness gives $D^{\ast}=\langle C\rangle_{\ast}=0$.

The interactive canvas linked above is where those choices are made. Defaults are $P=33$, $N=50$, $\theta=4$, so the weak-selection limit is $4N/\theta=50$. Neutral weights can be uniform, binomial, a discretized Gaussian, bimodal, skewed, or a typed list. Fitness values can be a phenotype map, a distribution of values lined up by phenotype, or a typed list. Exact zeros in $p_j$ are refused or dropped. They are never clipped to a tiny weight.

The results canvas records the grid. Unless a row says otherwise the neutral weights are uniform and the fitness numbers are quantiles of a distribution of $\log\omega$. $\sigma$ is the standard deviation of $\log\omega$.

Efficiency falls as that spread grows. For a Gaussian on $\log\omega$, uniform weights: $\eta=52.50$ at $\sigma=0.05$, $10.44$ at $\sigma=1$ ($D^{\ast}=19.64$ bits, $\eta/50=0.209$), and $7.70$ at $\sigma=4$. At fixed $\sigma=1$, a long tail of low fitness keeps more efficiency than a rare high value. Skewed toward low fitness gives $\eta=14.03$. A Gaussian gives $10.44$. Skewed toward a few very fit phenotypes gives $9.01$. A two-point distribution with 85% of phenotypes at the top gives $6.18$.

Tying phenotypes at fitness exactly 1, with the rest sharing one lower fitness, lowers $\eta$ as more phenotypes join the top class. With the others at 0.1, one phenotype at fitness 1 gives $\eta=9.89$ and 32 phenotypes at fitness 1 give $\eta=6.52$. $D^{\ast}$ falls from about 20 bits to about 0.4 bits.

Once $p$ is not uniform, the pairing matters. The comparison uses one binomial neutral distribution, $p_j=C(32,j)/2^{32}$, and one list of 33 Gaussian quantiles of $\log\omega$ at $\sigma=1$. Reordering that list:

| assignment | $\eta$ | $D^{\ast}$ (bits) | $\eta/(4N/\theta)$ |
|---|---|---|---|
| uniform $p$, either order | 10.44 | 19.64 | 0.209 |
| binomial, highest fitness on phenotype 16 | 13.34 | 13.70 | 0.267 |
| binomial, highest fitness on phenotype 32 | 23.58 | 47.65 | 0.472 |

Moving the highest fitness from phenotype 0 to phenotype 32, with the remaining values filled in by distance from that phenotype, minimizes $D^{\ast}$ at phenotype 16. $\eta$ is smallest nearby, at phenotype 10 ($\eta=11.84$) and phenotype 22 ($\eta=12.18$), and largest at the two edges.

The third canvas is the Hamming picture against the number of loci: binomial neutral weights, stabilizing selection, and the selected phenotype distribution as $n$ grows.

`fitness_distribution_validate.py` checks the canvas solver against the project moments, a Frullani integral, scale invariance, aggregation of equal fitnesses, and the weak-selection limit. `fitness_distribution_grid.py` writes the 249-row grid to `fitness_distribution_grid.json`, which is gitignored with the other json tables.

---

## Scripts

| Script | What it does |
|---|---|
| `eta_maint_boltzmann.py` | Genotype-simplex Boltzmann solver. `--validate` runs its own checks. Printed $\eta$ divides by $2N$. |
| `verify_eta_sqrt_theta.py` | High-precision $D^{\ast}$, cost, and haploid $\eta$ against $n$. `--quick` is the $n=4$ check. |
| `_vs_scan.py` | The four-$V_s$ figures. Reads `eta_sqrt_theta_curve.csv` for $V_s=0.0625$ and computes the other widths. |
| `redundancy_maint.py` | Optimal-phenotype weight. Pilot, then the 1944-curve grid. |
| `redundancy_analysis.py` | Path-derivative identity and the order-$\beta$ correction. |
| `search_eta_vs_n.py` | Older sweep through the solver. Its $\eta$ is $D/(2N\langle C\rangle_{\ast})$. |
| `fitness_distribution_validate.py` | Checks the fitness-distribution canvas solver. |
| `fitness_distribution_grid.py` | Grid of $\eta$ across fitness-value distributions and pairings with $p$. |
