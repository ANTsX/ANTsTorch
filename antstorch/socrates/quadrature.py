"""Exact Gauss-Legendre / Gauss-Jacobi quadrature on [0, 1] for partial-volume Gaussian likelihoods.

Replaces the single-Gaussian moment approximation in legacy C++
``antsPartialVolumeGaussianListSampleFunction.hxx`` (which omitted pure-class variances
``Sigma_a, Sigma_b``, zeroed off-diagonal multivariate mixing covariances, and threw a
singular-covariance exception whenever ``mu_a == mu_b``) with machine-precision
Golub-Welsch Gauss-Legendre / Gauss-Jacobi quadrature of the true ``Beta(a, b)``-mixing
marginal integral:

    p_{ab}(y(x)) = \\int_0^1 N(y(x) | (1 - \\alpha) \\mu_a(x) + \\alpha \\mu_b(x),
                                      (1 - \\alpha)^2 \\Sigma_a + \\alpha^2 \\Sigma_b)
                            \\frac{\\alpha^{a - 1} (1 - \\alpha)^{b - 1}}{B(a, b)} d\\alpha

supporting both diagonal channel variances ``(C,)`` and full ``(C, C)`` SPD pure-tissue
covariances via Cholesky factorization, stationary global tissue means ``(C,)`` or spatially
varying local tissue mean fields ``(N, C)``, and simultaneous Bayes MMSE posterior
mixing-fraction estimation ``E[\\alpha | y(x), (a, b)]``.
"""

from __future__ import annotations

import math

import torch

from .._aot import get_aot_op

_QUAD_CACHE_F64: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
_BETA_QUAD_CACHE_F64: dict[tuple[int, float, float], tuple[torch.Tensor, torch.Tensor]] = {}


def gauss_legendre_unit_interval(
    n_quad: int = 16,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(nodes, weights)`` for ``n_quad``-point Gauss-Legendre integration on ``[0, 1]``.

    Computed via the Golub-Welsch symmetric tridiagonal Jacobi eigenvalue problem in ``float64``
    so polynomials up to degree ``2 * n_quad - 1`` integrate to machine precision with
    ``sum(weights) == 1.0``.
    """
    q = int(n_quad)
    if q < 2:
        raise ValueError(f"n_quad must be >= 2, got {n_quad!r}")

    if q not in _QUAD_CACHE_F64:
        idx = torch.arange(1, q, dtype=torch.float64)
        beta = idx / torch.sqrt(4.0 * idx * idx - 1.0)
        jacobi = torch.zeros((q, q), dtype=torch.float64)
        jacobi.diagonal(1).copy_(beta)
        jacobi.diagonal(-1).copy_(beta)
        evals, evecs = torch.linalg.eigh(jacobi)
        nodes_f64 = torch.clamp(0.5 * (evals + 1.0), 0.0, 1.0)
        weights_f64 = evecs[0, :] * evecs[0, :]
        weights_f64 = weights_f64 / torch.sum(weights_f64)
        _QUAD_CACHE_F64[q] = (nodes_f64, weights_f64)

    nodes_64, weights_64 = _QUAD_CACHE_F64[q]
    target_dev = torch.device(device) if device is not None else torch.device("cpu")
    return (
        nodes_64.to(device=target_dev, dtype=dtype),
        weights_64.to(device=target_dev, dtype=dtype),
    )


def gauss_jacobi_beta_unit_interval(
    n_quad: int = 16,
    beta_a: float = 1.0,
    beta_b: float = 1.0,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(nodes, weights)`` for ``n_quad``-point ``Beta(beta_a, beta_b)`` quadrature on ``[0, 1]``.

    Integrates against the normalized ``Beta(a, b)`` probability measure
    ``alpha**(a - 1) * (1 - alpha)**(b - 1) / B(a, b)`` via the exact ``float64`` Golub-Welsch
    Jacobi recurrence on ``t = 2 * alpha - 1`` with exponents ``p = b - 1``, ``q = a - 1``.
    Delegates directly to :func:`gauss_legendre_unit_interval` when ``(beta_a, beta_b) == (1.0, 1.0)``.
    """
    q_nodes = int(n_quad)
    if q_nodes < 2:
        raise ValueError(f"n_quad must be >= 2, got {n_quad!r}")
    a = float(beta_a)
    b = float(beta_b)
    if not (math.isfinite(a) and math.isfinite(b) and a > 0.0 and b > 0.0):
        raise ValueError(f"beta_a and beta_b must be finite and > 0, got ({beta_a!r}, {beta_b!r})")

    if a == 1.0 and b == 1.0:
        return gauss_legendre_unit_interval(q_nodes, device=device, dtype=dtype)

    key = (q_nodes, a, b)
    if key not in _BETA_QUAD_CACHE_F64:
        if len(_BETA_QUAD_CACHE_F64) >= 256:
            _BETA_QUAD_CACHE_F64.clear()
        p = b - 1.0
        q_exp = a - 1.0
        pq = p + q_exp  # a + b - 2 > -2

        diag = torch.zeros((q_nodes,), dtype=torch.float64)
        diag[0] = (a - b) / (a + b)
        if q_nodes > 1:
            n_diag = torch.arange(1, q_nodes, dtype=torch.float64)
            s_diag = 2.0 * n_diag + pq
            diag[1:] = (q_exp * q_exp - p * p) / (s_diag * (s_diag + 2.0))

        off = torch.zeros((q_nodes - 1,), dtype=torch.float64)
        # Analytic cancellation of (1 + p + q) at n = 1 avoids 0/0 when a + b == 1 (e.g. Beta(0.5, 0.5))
        off[0] = math.sqrt((4.0 * a * b) / ((a + b) * (a + b) * (a + b + 1.0)))
        if q_nodes > 2:
            n_off = torch.arange(2, q_nodes, dtype=torch.float64)
            s_off = 2.0 * n_off + pq
            num = 4.0 * n_off * (n_off + p) * (n_off + q_exp) * (n_off + pq)
            den = (s_off * s_off) * (s_off * s_off - 1.0)
            off[1:] = torch.sqrt(num / den)

        jacobi = torch.zeros((q_nodes, q_nodes), dtype=torch.float64)
        jacobi.diagonal(0).copy_(diag)
        jacobi.diagonal(1).copy_(off)
        jacobi.diagonal(-1).copy_(off)
        evals, evecs = torch.linalg.eigh(jacobi)
        nodes_f64 = torch.clamp(0.5 * (evals + 1.0), 0.0, 1.0)
        weights_f64 = evecs[0, :] * evecs[0, :]
        weights_f64 = weights_f64 / torch.sum(weights_f64)
        _BETA_QUAD_CACHE_F64[key] = (nodes_f64, weights_f64)

    nodes_64, weights_64 = _BETA_QUAD_CACHE_F64[key]
    target_dev = torch.device(device) if device is not None else torch.device("cpu")
    return (
        nodes_64.to(device=target_dev, dtype=dtype),
        weights_64.to(device=target_dev, dtype=dtype),
    )


def _clamp_spd_covariance(cov: torch.Tensor, var_floor: float) -> torch.Tensor:
    """Symmetrize ``(..., C, C)`` covariance in ``float64`` on CPU and clamp eigenvalues ``>= var_floor`` when needed."""
    orig_dev = cov.device
    orig_dt = cov.dtype
    cov64 = cov.detach().to(device="cpu", dtype=torch.float64)
    sym = 0.5 * (cov64 + cov64.transpose(-1, -2))
    vf = float(var_floor)
    evals, evecs = torch.linalg.eigh(sym)
    rel_floor = (1e-5 if orig_dt == torch.float32 else 1e-13) * torch.clamp(evals[..., -1:], min=0.0)
    eff_floor = torch.clamp(rel_floor, min=vf)
    if bool((evals < eff_floor).any()):
        evals_c = torch.maximum(evals, eff_floor)
        sym = (evecs * evals_c.unsqueeze(-2)) @ evecs.transpose(-1, -2)
        sym = 0.5 * (sym + sym.transpose(-1, -2))
    return sym.to(device=orig_dev, dtype=orig_dt)


def _normalize_param_shape(
    param: torch.Tensor,
    n_vox: int,
    n_chan: int,
    name: str,
    dev: torch.device,
    dt: torch.dtype,
) -> tuple[torch.Tensor, bool]:
    """Normalize a global ``(C,)`` or spatially varying ``(N, C)`` parameter tensor."""
    t = param.to(device=dev, dtype=dt)
    if t.dim() == 0 and n_chan == 1:
        return t.reshape(1, 1), False
    if t.dim() == 1 and t.shape[0] == n_chan:
        return t.reshape(1, n_chan), False
    if t.dim() == 2 and t.shape == (1, n_chan):
        return t, False
    if t.dim() == 1 and n_chan == 1 and t.shape[0] == n_vox:
        return t.reshape(n_vox, 1), True
    if t.dim() == 2 and t.shape == (n_vox, n_chan):
        return t, True
    raise ValueError(
        f"{name} shape {tuple(param.shape)} incompatible with (n_vox={n_vox}, n_chan={n_chan}); "
        f"expected ({n_chan},) or ({n_vox}, {n_chan})"
    )


def _eval_full_cov_pv_quadrature(
    y: torch.Tensor,
    ma: torch.Tensor,
    sp_ma: bool,
    mb: torch.Tensor,
    sp_mb: bool,
    cov_a: torch.Tensor,
    cov_b: torch.Tensor,
    alpha_q: torch.Tensor,
    log_wq: torch.Tensor,
    var_floor: float,
    step: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate Cholesky partial-volume quadrature for global ``(C, C)`` pure-tissue covariances."""
    n_vox, n_chan = y.shape
    dev = y.device
    dt = y.dtype
    q_nodes = int(alpha_q.shape[0])
    vf = float(var_floor)

    ca = cov_a.to(device=dev, dtype=dt)
    cb = cov_b.to(device=dev, dtype=dt)
    if ca.shape != (n_chan, n_chan) or cb.shape != (n_chan, n_chan):
        raise ValueError(
            f"cov_a/cov_b shapes {tuple(cov_a.shape)}/{tuple(cov_b.shape)} must match ({n_chan}, {n_chan})"
        )

    ca_64 = _clamp_spd_covariance(ca.to(device="cpu", dtype=torch.float64), vf)
    cb_64 = _clamp_spd_covariance(cb.to(device="cpu", dtype=torch.float64), vf)
    aq_64 = alpha_q.detach().to(device="cpu", dtype=torch.float64)
    oma_sq = ((1.0 - aq_64) * (1.0 - aq_64)).reshape(q_nodes, 1, 1)
    aq_sq = (aq_64 * aq_64).reshape(q_nodes, 1, 1)
    cov_q_64 = _clamp_spd_covariance(oma_sq * ca_64.unsqueeze(0) + aq_sq * cb_64.unsqueeze(0), vf)

    # Factor tiny (Q, C, C) Cholesky in CPU float64 so MPS/CUDA/CPU share exact, unconditionally SPD factors
    chol_q_64 = torch.linalg.cholesky(cov_q_64)  # (Q, C, C)
    eye_q_64 = torch.eye(n_chan, dtype=torch.float64).unsqueeze(0).expand(q_nodes, n_chan, n_chan)
    inv_chol_q = torch.linalg.solve_triangular(chol_q_64, eye_q_64, upper=False).to(device=dev, dtype=dt)
    diag_chol_q_64 = torch.diagonal(chol_q_64, dim1=-2, dim2=-1)
    log_norm_q = (
        -0.5 * n_chan * math.log(2.0 * math.pi) - torch.sum(torch.log(diag_chol_q_64), dim=-1)
    ).to(device=dev, dtype=dt)

    grad_active = torch.is_grad_enabled() and (
        y.requires_grad or ma.requires_grad or mb.requires_grad
    )
    if not grad_active and (dev.type == "cpu" or (dt == torch.float32 and n_chan <= 16)):
        aot_chol = get_aot_op(dev, "socrates_fused_quadrature_chol")
        if aot_chol is not None:
            return aot_chol(
                y, ma, bool(sp_ma), mb, bool(sp_mb), inv_chol_q, log_norm_q, alpha_q, log_wq
            )

    log_prob_out = torch.empty((n_vox,), device=dev, dtype=dt)
    alpha_out = torch.empty((n_vox,), device=dev, dtype=dt)

    if not (sp_ma or sp_mb):
        mu_q = (1.0 - alpha_q).unsqueeze(-1) * ma + alpha_q.unsqueeze(-1) * mb  # (Q, C)
        for start in range(0, n_vox, step):
            end = min(start + step, n_vox)
            diff = y[start:end].unsqueeze(1) - mu_q.unsqueeze(0)  # (B, Q, C)
            z = torch.einsum("qdc,bqc->bqd", inv_chol_q, diff)
            quad_term = torch.sum(z * z, dim=-1)
            log_joint_q = log_wq.unsqueeze(0) + log_norm_q.unsqueeze(0) - 0.5 * quad_term
            log_prob_out[start:end] = torch.logsumexp(log_joint_q, dim=-1)
            alpha_out[start:end] = torch.clamp(torch.matmul(torch.softmax(log_joint_q, dim=-1), alpha_q), 0.0, 1.0)
        return log_prob_out, alpha_out

    oma = (1.0 - alpha_q).reshape(1, q_nodes, 1)
    aq = alpha_q.reshape(1, q_nodes, 1)
    for start in range(0, n_vox, step):
        end = min(start + step, n_vox)
        ma_b = ma[start:end] if sp_ma else ma
        mb_b = mb[start:end] if sp_mb else mb
        mu_q_b = ma_b.unsqueeze(1) * oma + mb_b.unsqueeze(1) * aq  # (B, Q, C)
        diff = y[start:end].unsqueeze(1) - mu_q_b
        z = torch.einsum("qdc,bqc->bqd", inv_chol_q, diff)
        quad_term = torch.sum(z * z, dim=-1)
        log_joint_q = log_wq.unsqueeze(0) + log_norm_q.unsqueeze(0) - 0.5 * quad_term
        log_prob_out[start:end] = torch.logsumexp(log_joint_q, dim=-1)
        alpha_out[start:end] = torch.clamp(torch.matmul(torch.softmax(log_joint_q, dim=-1), alpha_q), 0.0, 1.0)
    return log_prob_out, alpha_out


def partial_volume_log_likelihood_and_alpha(
    obs: torch.Tensor,
    mu_a: torch.Tensor,
    var_a: torch.Tensor,
    mu_b: torch.Tensor,
    var_b: torch.Tensor,
    *,
    cov_a: torch.Tensor | None = None,
    cov_b: torch.Tensor | None = None,
    n_quad: int = 16,
    beta_params: tuple[float, float] = (1.0, 1.0),
    var_floor: float = 1e-5,
    chunk_voxels: int = 262_144,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate exact log partial-volume density ``log p_{ab}(y)`` and Bayes MMSE ``E[alpha | y]``.

    Parameters
    ----------
    obs : Tensor
        Active voxel intensities of shape ``(N, C)`` (or ``(N,)`` for scalar images).
    mu_a, var_a, mu_b, var_b : Tensor
        Pure-tissue channel means and diagonal variances, either stationary ``(C,)`` (or scalar
        ``()``) or spatially varying per-voxel fields ``(N, C)`` (or ``(N,)`` when ``C == 1``).
    cov_a, cov_b : Tensor or None
        Optional global ``(C, C)`` SPD covariance matrices for tissues ``a`` and ``b``. When
        provided, ``(Q, C, C)`` node covariances are Cholesky-factored once outside the voxel loop.
    n_quad : int
        Number of Gauss-Legendre / Gauss-Jacobi quadrature nodes on ``[0, 1]`` (default ``16``).
    beta_params : tuple[float, float]
        ``Beta(a, b)`` prior parameters ``(a, b)`` on mixing fraction ``alpha`` (default ``(1.0, 1.0)``).
    var_floor : float
        Strict positive variance/eigenvalue floor protecting quadrature nodes from singularity.
    chunk_voxels : int
        Chunk size along ``N`` bounding temporary ``(chunk, Q)`` workspace memory.

    Returns
    -------
    log_prob : Tensor
        Log marginal likelihood ``(N,)`` under ``alpha ~ Beta(beta_params[0], beta_params[1])``.
    alpha_mmse : Tensor
        Posterior expectation ``E[alpha | y, class=(a, b)]`` in ``(0, 1)`` of shape ``(N,)``,
        representing the fractional volume of tissue ``b`` (with ``1 - alpha_mmse`` in tissue ``a``).
    """
    if (cov_a is None) != (cov_b is None):
        raise ValueError("cov_a and cov_b must both be provided or both be None")
    if len(beta_params) != 2:
        raise ValueError(f"beta_params must be a 2-tuple (beta_a, beta_b), got {beta_params!r}")

    if obs.dim() == 1:
        y = obs.unsqueeze(-1)
    elif obs.dim() == 2:
        y = obs
    else:
        raise ValueError(f"obs must have shape (N,) or (N, C), got {tuple(obs.shape)}")

    n_vox, n_chan = y.shape
    dev = y.device
    dt = y.dtype if y.dtype in (torch.float32, torch.float64) else torch.float32
    y = y.to(dtype=dt)

    ba, bb = float(beta_params[0]), float(beta_params[1])
    alpha_q, weights_q = gauss_jacobi_beta_unit_interval(n_quad, ba, bb, device=dev, dtype=dt)  # (Q,)

    if n_vox == 0:
        empty = torch.empty((0,), device=dev, dtype=dt)
        return empty, empty

    ma, sp_ma = _normalize_param_shape(mu_a, n_vox, n_chan, "mu_a", dev, dt)
    mb, sp_mb = _normalize_param_shape(mu_b, n_vox, n_chan, "mu_b", dev, dt)
    w_min = 1e-38 if dt == torch.float32 else 1e-300
    log_wq = torch.log(torch.clamp(weights_q, min=w_min))  # (Q,)
    step = max(int(chunk_voxels), 1024)

    if cov_a is not None and cov_b is not None:
        return _eval_full_cov_pv_quadrature(
            y, ma, sp_ma, mb, sp_mb, cov_a, cov_b, alpha_q, log_wq, float(var_floor), step
        )

    va_raw, sp_va = _normalize_param_shape(var_a, n_vox, n_chan, "var_a", dev, dt)
    vb_raw, sp_vb = _normalize_param_shape(var_b, n_vox, n_chan, "var_b", dev, dt)
    va = torch.clamp(va_raw, min=float(var_floor))
    vb = torch.clamp(vb_raw, min=float(var_floor))

    grad_active = torch.is_grad_enabled() and (
        y.requires_grad
        or ma.requires_grad
        or mb.requires_grad
        or va.requires_grad
        or vb.requires_grad
    )
    if not grad_active and (dev.type == "cpu" or dt == torch.float32):
        aot_diag = get_aot_op(dev, "socrates_fused_quadrature_diag")
        if aot_diag is not None:
            return aot_diag(
                y,
                ma,
                bool(sp_ma),
                mb,
                bool(sp_mb),
                va,
                bool(sp_va),
                vb,
                bool(sp_vb),
                alpha_q,
                log_wq,
                float(var_floor),
            )

    any_spatial = sp_ma or sp_mb or sp_va or sp_vb

    log_prob_out = torch.empty((n_vox,), device=dev, dtype=dt)
    alpha_out = torch.empty((n_vox,), device=dev, dtype=dt)

    if not any_spatial:
        one_minus_a = (1.0 - alpha_q).unsqueeze(-1)  # (Q, 1)
        a_col = alpha_q.unsqueeze(-1)  # (Q, 1)
        mu_q = one_minus_a * ma + a_col * mb  # (Q, C)
        var_q = torch.clamp((one_minus_a * one_minus_a) * va + (a_col * a_col) * vb, min=float(var_floor))
        inv_var_q = 1.0 / var_q  # (Q, C)
        log_norm_q = -0.5 * torch.sum(torch.log(2.0 * math.pi * var_q), dim=-1)  # (Q,)

        for start in range(0, n_vox, step):
            end = min(start + step, n_vox)
            y_blk = y[start:end]
            if n_chan == 1:
                diff = y_blk - mu_q.reshape(1, -1)
                quad_term = (diff * diff) * inv_var_q.reshape(1, -1)
            else:
                diff = y_blk.unsqueeze(1) - mu_q.unsqueeze(0)
                quad_term = torch.sum((diff * diff) * inv_var_q.unsqueeze(0), dim=-1)
            log_joint_q = log_wq.unsqueeze(0) + log_norm_q.unsqueeze(0) - 0.5 * quad_term
            log_prob_out[start:end] = torch.logsumexp(log_joint_q, dim=-1)
            alpha_out[start:end] = torch.clamp(torch.matmul(torch.softmax(log_joint_q, dim=-1), alpha_q), 0.0, 1.0)
        return log_prob_out, alpha_out

    # Spatially varying local-field quadrature path
    for start in range(0, n_vox, step):
        end = min(start + step, n_vox)
        y_blk = y[start:end]  # (B, C)
        ma_b = ma[start:end] if sp_ma else ma  # (B, C) or (1, C)
        mb_b = mb[start:end] if sp_mb else mb
        va_b = va[start:end] if sp_va else va
        vb_b = vb[start:end] if sp_vb else vb

        if n_chan == 1:
            oma = (1.0 - alpha_q).reshape(1, -1)  # (1, Q)
            aq = alpha_q.reshape(1, -1)  # (1, Q)
            mu_q_b = ma_b * oma + mb_b * aq  # (B, Q)
            var_q_b = torch.clamp(va_b * (oma * oma) + vb_b * (aq * aq), min=float(var_floor))  # (B or 1, Q)
            log_norm_b = -0.5 * torch.log(2.0 * math.pi * var_q_b)
            diff = y_blk - mu_q_b  # (B, Q)
            quad_term = (diff * diff) / var_q_b
        else:
            oma = (1.0 - alpha_q).reshape(1, -1, 1)  # (1, Q, 1)
            aq = alpha_q.reshape(1, -1, 1)  # (1, Q, 1)
            mu_q_b = ma_b.unsqueeze(1) * oma + mb_b.unsqueeze(1) * aq  # (B, Q, C)
            var_q_b = torch.clamp(va_b.unsqueeze(1) * (oma * oma) + vb_b.unsqueeze(1) * (aq * aq), min=float(var_floor))
            log_norm_b = -0.5 * torch.sum(torch.log(2.0 * math.pi * var_q_b), dim=-1)  # (B or 1, Q)
            diff = y_blk.unsqueeze(1) - mu_q_b  # (B, Q, C)
            quad_term = torch.sum((diff * diff) / var_q_b, dim=-1)

        log_joint_q = log_wq.unsqueeze(0) + log_norm_b - 0.5 * quad_term
        log_prob_out[start:end] = torch.logsumexp(log_joint_q, dim=-1)
        alpha_out[start:end] = torch.clamp(torch.matmul(torch.softmax(log_joint_q, dim=-1), alpha_q), 0.0, 1.0)

    return log_prob_out, alpha_out
