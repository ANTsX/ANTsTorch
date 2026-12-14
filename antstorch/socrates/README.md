# Socrates domain-agnostic partial-volume EM-MRF implementation layout

This package implements domain-agnostic 2D/3D single- and multi-modal `Socrates`
partial-volume Expectation–Maximization Markov Random Field (EM-MRF) segmentation
(`Avants et al., 2011, Neuroinformatics`). It refines spatial or quantile prior
probability maps against co-registered image intensities across arbitrary
anatomies (neuroimaging, cardiac myocardium, vascular lumen/wall, thoracic/abdominal
organs) with explicit two-tissue partial-volume pairs before downstream geometric
solvers such as `antstorch.direct.kelly_kapowski`.

The implementation is divided along three boundaries:

- `quadrature.py`: Golub–Welsch `float64` Gauss–Legendre (`gauss_legendre_unit_interval`)
  and general `Beta(a, b)` Gauss–Jacobi (`gauss_jacobi_beta_unit_interval`) nodes
  and weights on `[0, 1]`, plus chunked log-domain evaluation of diagonal or
  Cholesky full-covariance partial-volume marginal likelihoods and Bayes
  minimum-mean-square-error (MMSE) mixing proportions
  (`partial_volume_log_likelihood_and_alpha`);
- `core.py`: pure-tensor EM-MRF iteration (`socrates_partial_volume_em`) with
  topology-derived joint priors, stationary global means or physical-space
  normalized Nadaraya–Watson local mean fields `mu_k(x)` (`local_mean_sigma_mm`),
  diagonal `(K, C)` or full SPD `(K, C, C)` global pure-tissue covariances
  (`covariance_type`), corrected partial-volume MRF interaction matrix
  (`build_partial_volume_mrf_matrix`), physical direction-aware inverse-distance
  MRF stencil (`build_physical_mrf_kernel`), and optional 3D physical-space Sato
  dark-valley crease opening (`detect_sulcal_valley_creases_3d`);
- `bridge.py`: the `ANTsImage` entry point `atropos_socrates` (also exported as
  `antstorch.atropos_socrates`), enforcing physical-space consistency, foreground
  bounding-box cropping with MRF/Hessian halo padding, unit-invariant per-channel
  scaling, and native-unit parameter reporting (`means`, `variances`, `covariances`).

## Mathematical generalizations

1. **Domain-agnostic joint priors with zero implicit tail surgery**: By default
   (`interior_clamp_labels=None`), `_build_joint_priors` performs no hidden
   `0.94 / 0.06` prior surgery and has no hardcoded organ or topology assumptions,
   yielding exact label-permutation equivariance even on single-pair `((1, 2),)`
   subvoxel interfaces or multi-interface bulk tissues. Callers with warped
   atlas/network priors (such as `antsxstructural.cortical_thickness`) can pass
   explicit 1-indexed bulk labels (`interior_clamp_labels=(1, 3, 4, 5, 6)`) to
   suppress `< 0.06` interpolation bleed strictly inside `> 0.94` interiors of
   those specified classes.
2. **Optional full `C x C` Cholesky covariance (`covariance_type="full"`)**: Pure
   tissue covariances `Sigma_k` `(K, C, C)` remain global SPD matrices even when
   pure tissue means `mu_k(x)` vary spatially (`local_mean_sigma_mm > 0`). For
   partial-volume pair `(a, b)`, the `Q` quadrature node covariances
   $$\Sigma_q = (1 - \alpha_q)^2 \Sigma_a + \alpha_q^2 \Sigma_b \in \mathbb{R}^{C \times C}$$
   are independent of voxel position `x`, allowing Cholesky factorization
   $\Sigma_q = L_q L_q^\top$ and triangular inversion $L_q^{-1}$ to be computed
   once per pair outside the voxel chunk loop ($O(Q C^3)$) while evaluating exact
   Mahalanobis norms $\|L_q^{-1}(y(x) - (1 - \alpha_q)\mu_a(x) - \alpha_q \mu_b(x))\|_2^2$
   for both global and local mean fields. Native-unit covariances are reported as
   $D_{\mathrm{span}} \Sigma_k D_{\mathrm{span}}$. When `covariance_type="diagonal"`
   (default) or `C == 1`, the scalar/diagonal fast path executes with zero overhead.
3. **`Beta(a, b)` Gauss–Jacobi mixing-fraction quadrature (`pv_beta`)**: Generalizes
   the mixing prior on $\alpha \in (0, 1)$ globally or per pair `(a, b)`:
   $$p_{ab}(y(x)) = \int_0^1 \mathcal{N}\!\left(y(x) \;\middle|\; (1 - \alpha)\mu_a(x) + \alpha \mu_b(x),\; (1 - \alpha)^2 \Sigma_a + \alpha^2 \Sigma_b\right) \frac{\alpha^{a - 1}(1 - \alpha)^{b - 1}}{\mathrm{B}(a, b)}\, d\alpha,$$
   evaluated via `n_quad`-node Golub–Welsch Gauss–Jacobi quadrature on $t = 2\alpha - 1$
   with Jacobi exponents $(p, q) = (b - 1, a - 1)$ (analytic cancellation at $n = 1$
   handles singular arcsine priors such as `Beta(0.5, 0.5)` cleanly, and `(1.0, 1.0)`
   delegates directly to `gauss_legendre_unit_interval`).

## Differences and bug fixes relative to ANTs C++ Atropos

The C++ reference inspected for this comparison consists of
`antsPartialVolumeGaussianListSampleFunction.hxx`,
`antsAtroposSegmentationImageFilter.hxx`, and `Atropos.cxx`. Unlike a
bug-compatible port, `antstorch.socrates` resolves eight mathematical and
numerical defects identified in the C++ partial-volume code path:

| Component | ANTs C++ `Atropos` (`PartialVolume` + `Socrates`) | `antstorch.socrates` |
|---|---|---|
| Partial-volume mixing integral (`antsPartialVolumeGaussianListSampleFunction.hxx:135–145`) | Approximated by a single Gaussian `N(0.5*(mu_a + mu_b), diag((mu_b - mu_a)^2 / 12))` that dropped pure-class variances `Sigma_a, Sigma_b`, zeroed off-diagonal multivariate mixing covariances, and threw a singular-matrix exception (caught as `return 0.0` at line `160`) whenever `mu_a == mu_b`. | Evaluates the true `Beta(a, b)` marginal integral via `n_quad=16` Gauss–Legendre/Jacobi quadrature in log-space (`torch.logsumexp`) for diagonal or full Cholesky `Sigma_a, Sigma_b`, preserving multi-channel covariance and remaining non-singular when `mu_a == mu_b`. |
| M-step PV parameter updates (`antsAtroposSegmentationImageFilter.hxx:1416–1426`) | Inside `else` (`n >= K`), gated updates on `if (n == labelSet[d] - 1)` where `labelSet[d] - 1 < K`; the branch never executed, leaving PV parameters frozen at iteration 0. | Re-evaluates all PV quadrature likelihoods and MMSE proportions from freshly updated pure-class `(means[t], variances[t] / covariances[t])` at every EM iteration. |
| Initial PV priors & proportions (`antsAtroposSegmentationImageFilter.hxx:252–255, 772, 1822`) | Returned `nullptr` spatial priors and set `m_MixtureModelProportions[n] = 0.0` for PV classes at initialization, clamping `priorProbability` to `1e-10` and suppressing PV posteriors by `(1e-10)^priorWeight`. | Constructs positive boundary spatial priors `pi_{ab} = 2 * sqrt(pi_a * pi_b)` jointly normalized across all `K + P` classes with positive initial mixing proportions. |
| Partial-volume MRF `Delta` matrix (`antsAtroposSegmentationImageFilter.hxx:578–598`) | Searched `pvClass` (containing `{a, b}`) for the PV class index `K + p`, never matched, and inverted the topology: `Delta[PV(a,b), a] = +1` (repulsive) while `Delta[a, b] = -1` (directly attracting pure `a` to pure `b`). | Computes constituent-set intersection `S_c & S_{c'}`: `Delta[c, c] = -1.0`, `Delta[PV(a,b), a] = Delta[PV(a,b), b] = -0.5` (transitional attraction), and `Delta[a, b] = 0.0` for distinct pure classes. |
| Defuzzification into pure posteriors (`Atropos.cxx:909–953`) | Emitted `K + P` unmerged classes when `UsePartialVolumeLikelihoods=true`, requiring callers to merge PV labels externally; linear intensity ratio `(y - mu_a)/(mu_b - mu_a)` failed when `mu_a ~ mu_b` or `sigma_a != sigma_b`. | Computes Bayes MMSE `alpha_hat = E[alpha | y, (a,b)]` directly from the quadrature posterior weights and redistributes `(1 - alpha_hat) * q_{ab}` to tissue `a` and `alpha_hat * q_{ab}` to tissue `b`, returning both merged `K` pure posteriors and raw `P` PV maps. |
| Physical MRF stencil & scale invariance (`antsAtroposSegmentationImageFilter.hxx:532–538, 1971`) | Ignored oblique `direction` matrices and summed unnormalized `1 / dist`, causing effective `mrf_beta` to double when halving voxel spacing (`1.0 -> 0.5 mm`) and attenuating MRF strength along mask boundaries. | Uses `dx_mm = D @ diag(spacing) @ di` and normalizes at every voxel by the local in-mask inverse-distance sum so `mrf_beta` is invariant to uniform spacing scale, oblique rotations, and mask borders. |
| Numerical domain (`antsAtroposSegmentationImageFilter.hxx:1854–1858`) | Computed `pow(likelihood * mrfPrior, 1 - w)` in raw `float32` density space with `1e-10` floors. | Operates strictly in log-probability space (`w * log_pi + (1 - w) * (log_L + log_MRF)`) normalized via `logsumexp` / `softmax` with damped mean-field updates. |
| Soft-only PV classes (`antsAtroposSegmentationImageFilter.hxx:1446–1450`) | Threw an exception whenever `max(argmax_labels) != K + P` (e.g., soft PV classes with `0 < q_{ab} < 0.5`). | Anchors M-step denominators softly (`q^2 + 1e-4 * pi`) and never requires every class to win hard `argmax`. |

## Validation

Unit tests in `tests/socrates/test_socrates.py` cover:

1. Degree-31 polynomial and moment exactness (`< 1e-12` in `float64`) of 16-node
   Golub–Welsch Gauss–Legendre (`Beta(1, 1)`) and Gauss–Jacobi (`Beta(0.5, 0.5)`,
   `Beta(2.5, 2.5)`, `Beta(3.0, 1.2)`) rules on `[0, 1]`;
2. Agreement with adaptive `scipy.integrate.quad` (`< 2e-4` at `n_quad=16`,
   spectral convergence `< 1e-9` to `< 1e-10` at `n_quad=32`) across scalar,
   bivariate (`C=2`), trivariate (`C=3`) full-covariance Cholesky, spatially varying
   local-mean, and `Beta(a, b)` mixing integrals;
3. Domain-agnostic topology-derived joint priors: bit-identity on `((1, 2), (2, 3))`
   and exact label-permutation equivariance (`< 1e-6`) across 3- and 4-class
   sheet phantoms;
4. Multi-modal (`C=2`, `rho=+0.90`) orthogonal-contrast correlated-noise superiority
   of `covariance_type="full"` over `"diagonal"` and native-unit `(K, C, C)`
   covariance recovery under both stationary and `local_mean_sigma_mm=12.0` fields;
5. Partial-volume MRF `Delta` matrix topology, oblique anisotropic physical
   header preservation, foreground-crop parity, resolution-scale MRF invariance,
   directional `pv_beta` MMSE shifts, and optional 3D sulcal crease opening.
