"""Tensor engine for domain-agnostic Socrates partial-volume EM-MRF segmentation on CPU/CUDA/MPS."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt, gaussian_filter

from .._aot import get_aot_ext, get_aot_op
from .quadrature import _clamp_spd_covariance, partial_volume_log_likelihood_and_alpha

_VALID_FORMULATIONS = ("socrates", "plato", "aristotle")
_VALID_COVARIANCE_TYPES = ("diagonal", "full")

PvBetaSpec = tuple[float, float] | Mapping[tuple[int, int], tuple[float, float]]


@dataclass
class SocratesEMResult:
    """Outputs of ``socrates_partial_volume_em`` on a spatial domain ``(*spatial)``."""

    segmentation: torch.Tensor
    pure_posteriors: torch.Tensor
    raw_posteriors: torch.Tensor
    pv_fractions: torch.Tensor
    means: torch.Tensor
    variances: torch.Tensor
    proportions: torch.Tensor
    iterations_run: int
    max_posterior_delta: float
    log_posterior_history: list[float]
    n_crease_voxels: int = 0
    local_means: torch.Tensor | None = None
    covariances: torch.Tensor | None = None


def _validate_pv_pairs(num_pure: int, pv_pairs: Sequence[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    """Validate 1-indexed partial-volume tissue pairs ``(a, b)`` with ``1 <= a != b <= K``."""
    cleaned: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for pair in pv_pairs:
        if len(pair) != 2:
            raise ValueError(f"Each partial-volume pair must have length 2, got {pair!r}")
        a, b = int(pair[0]), int(pair[1])
        if a < 1 or a > num_pure or b < 1 or b > num_pure or a == b:
            raise ValueError(f"Invalid 1-indexed PV pair {pair!r} for num_pure={num_pure}")
        canon = (a, b)
        if (a, b) in seen or (b, a) in seen:
            raise ValueError(f"Duplicate partial-volume pair {pair!r}")
        seen.add(canon)
        cleaned.append(canon)
    return tuple(cleaned)


def _validate_interior_clamp_labels(
    num_pure: int,
    interior_clamp_labels: Sequence[int] | None,
) -> tuple[int, ...]:
    """Validate optional 1-indexed bulk pure-class labels eligible for interior ``< 0.06`` tail clamping."""
    if interior_clamp_labels is None:
        return ()
    if isinstance(interior_clamp_labels, (str, bytes)):
        raise ValueError(f"interior_clamp_labels must be a sequence of 1-indexed integers, got {interior_clamp_labels!r}")
    out: list[int] = []
    seen: set[int] = set()
    for raw in interior_clamp_labels:
        lbl = int(raw)
        if lbl < 1 or lbl > num_pure:
            raise ValueError(f"Invalid 1-indexed interior_clamp_labels entry {raw!r} for num_pure={num_pure}")
        if lbl not in seen:
            seen.add(lbl)
            out.append(lbl)
    return tuple(out)
def _validate_covariance_type(covariance_type: str) -> str:
    """Normalize and validate ``covariance_type`` in ``{'diagonal', 'full'}``."""
    mode = str(covariance_type).strip().lower()
    if mode not in _VALID_COVARIANCE_TYPES:
        raise ValueError(f"covariance_type must be one of {_VALID_COVARIANCE_TYPES}, got {covariance_type!r}")
    return mode


def _validate_beta_pair(pair_val: Sequence[float], label: str) -> tuple[float, float]:
    """Validate a single ``(beta_a, beta_b)`` pair with finite strictly positive components."""
    if isinstance(pair_val, (str, bytes)) or len(pair_val) != 2:
        raise ValueError(f"{label} must be a 2-tuple (beta_a, beta_b), got {pair_val!r}")
    ba = float(pair_val[0])
    bb = float(pair_val[1])
    if not (math.isfinite(ba) and math.isfinite(bb) and ba > 0.0 and bb > 0.0):
        raise ValueError(f"{label} parameters must be finite and > 0, got ({pair_val[0]!r}, {pair_val[1]!r})")
    return (ba, bb)


def _resolve_pv_beta(
    pairs: tuple[tuple[int, int], ...],
    pv_beta: PvBetaSpec,
) -> tuple[tuple[tuple[float, float], ...], tuple[float, float] | dict[tuple[int, int], tuple[float, float]]]:
    """Resolve global or per-pair ``Beta(a, b)`` mixing priors across ``pairs``."""
    if isinstance(pv_beta, Mapping):
        pair_index: dict[tuple[int, int], tuple[int, bool]] = {}
        for idx_p, (a, b) in enumerate(pairs):
            pair_index[(a, b)] = (idx_p, False)
            pair_index[(b, a)] = (idx_p, True)
        resolved: list[tuple[float, float]] = [(1.0, 1.0) for _ in pairs]
        for raw_key, raw_ab in pv_beta.items():
            if isinstance(raw_key, (str, bytes)) or len(raw_key) != 2:
                raise ValueError(f"pv_beta key must be a 2-tuple (a, b), got {raw_key!r}")
            key = (int(raw_key[0]), int(raw_key[1]))
            ba, bb = _validate_beta_pair(raw_ab, f"pv_beta[{key}]")
            if key not in pair_index:
                raise ValueError(f"pv_beta key {key!r} is not in partial_volume_pairs {pairs!r}")
            p_idx, flipped = pair_index[key]
            resolved[p_idx] = (bb, ba) if flipped else (ba, bb)
        summary_map = {pair: resolved[idx_p] for idx_p, pair in enumerate(pairs)}
        return tuple(resolved), summary_map

    global_ab = _validate_beta_pair(pv_beta, "pv_beta")
    return tuple(global_ab for _ in pairs), global_ab


def _build_separable_physical_kernels(
    ndim: int,
    spacing: Sequence[float],
    sigma_mm: float,
    num_channels: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> list[tuple[torch.Tensor, int] | None]:
    """Precompute 1-D zero-padded physical-space Gaussian kernels ``(1, 1, 2*rad+1)`` for batched ``F.conv1d``."""
    _ = num_channels
    kernels: list[tuple[torch.Tensor, int] | None] = []
    for axis in range(ndim):
        sig_vox = float(sigma_mm) / max(float(spacing[axis]), 1e-4)
        if sig_vox < 0.15:
            kernels.append(None)
            continue
        rad = max(1, int(math.ceil(3.0 * sig_vox)))
        offs = torch.arange(-rad, rad + 1, device=device, dtype=dtype)
        k1d = torch.exp(-0.5 * ((offs / sig_vox) ** 2))
        k1d = k1d / torch.sum(k1d)
        ker = k1d.reshape(1, 1, 2 * rad + 1).contiguous()
        kernels.append((ker, rad))
    return kernels


def _apply_separable_kernels(
    field: torch.Tensor,
    kernels: list[tuple[torch.Tensor, int] | None],
    *,
    out_buf: torch.Tensor | None = None,
    scratch_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Smooth ``(C, *spatial)`` with precomputed 1-D physical Gaussian kernels via zero-transpose AOT or ``F.conv1d``."""
    ndim = field.dim() - 1
    if ndim == 3 and field.dtype == torch.float32 and not (torch.is_grad_enabled() and field.requires_grad):
        aot_conv0 = get_aot_op(field.device, "conv1d_zero_3d_cf")
        if aot_conv0 is not None:
            active_axes = [(ax, item[0], int(item[1])) for ax, item in enumerate(kernels) if item is not None]
            if not active_axes:
                return field.contiguous()
            src_c = field if field.is_contiguous() else field.contiguous()
            c_tot, nz, ny, nx = (int(s) for s in src_c.shape)
            dst_final = (
                out_buf
                if (out_buf is not None and out_buf.is_contiguous() and out_buf.shape == src_c.shape)
                else torch.empty_like(src_c)
            )
            n_passes = len(active_axes)
            if n_passes >= 2:
                tmp = (
                    scratch_buf
                    if (
                        scratch_buf is not None
                        and scratch_buf.is_contiguous()
                        and scratch_buf.shape == src_c.shape
                        and scratch_buf.data_ptr() != dst_final.data_ptr()
                    )
                    else torch.empty_like(src_c)
                )
            else:
                tmp = dst_final
            cur_in = src_c.clone() if (n_passes == 3 and src_c.data_ptr() == dst_final.data_ptr()) else src_c
            for pass_idx, (ax, ker, rad) in enumerate(active_axes):
                rem = n_passes - 1 - pass_idx
                cur_out = dst_final if (rem % 2 == 0) else tmp
                aot_conv0(
                    cur_in.unsqueeze(0),
                    ker.reshape(-1).contiguous(),
                    cur_out.unsqueeze(0),
                    c_tot,
                    nz,
                    ny,
                    nx,
                    rad,
                    int(ax),
                )
                cur_in = cur_out
            return dst_final

    perm = (0, *range(2, ndim + 1), 1)
    u = field
    for item in kernels:
        u = u.permute(*perm)
        if item is None:
            continue
        ker, rad = item
        u_shape = u.shape
        d_ax = int(u_shape[-1])
        u = F.conv1d(u.reshape(-1, 1, d_ax), ker, padding=rad).reshape(u_shape)
    return u.contiguous()


def build_partial_volume_mrf_matrix(
    num_pure: int,
    pv_pairs: Sequence[tuple[int, int]],
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build the corrected Avants et al. (2011) Eq. (7) MRF energy matrix ``Delta`` ``(K+P, K+P)``.

    Fixes the inverted partial-volume membership lookup in legacy C++
    ``AtroposSegmentationImageFilter::ComputeMRFDeltaMatrix`` (which searched ``pvClass`` for
    label ``K + p`` and therefore penalized ``PV(a, b)`` adjacent to ``a`` or ``b`` while
    attracting pure ``a`` directly to pure ``b``):
      - ``Delta[c, c] = -1.0`` (self-cohesion).
      - ``Delta[c, c'] = -0.5`` when ``c != c'``, at least one of ``(c, c')`` is a partial-volume
        class, and their constituent tissue sets ``S_c, S_{c'}`` overlap (encouraging smooth
        ``a -> PV(a, b) -> b`` transition layers).
      - ``Delta[c, c'] = 0.0`` when ``S_c`` and ``S_{c'}`` are disjoint (including direct jumps
        between distinct pure tissues).
    """
    k = int(num_pure)
    if k < 2:
        raise ValueError(f"num_pure must be >= 2, got {num_pure!r}")
    pairs = _validate_pv_pairs(k, pv_pairs)
    sets: list[frozenset[int]] = [frozenset({i + 1}) for i in range(k)]
    for a, b in pairs:
        sets.append(frozenset({a, b}))

    total = len(sets)
    mat = torch.zeros((total, total), dtype=dtype, device=device)
    for r in range(total):
        for c in range(total):
            if r == c:
                mat[r, c] = -1.0
            elif (len(sets[r]) > 1 or len(sets[c]) > 1) and bool(sets[r] & sets[c]):
                mat[r, c] = -0.5
    return mat


def build_physical_mrf_kernel(
    ndim: int,
    spacing: Sequence[float],
    direction: np.ndarray | None = None,
    radius: int | Sequence[int] = 1,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, tuple[int, ...]]:
    """Build a ``(1, 1, *kernel_shape)`` physical inverse-Euclidean-distance MRF kernel.

    Accounts for anisotropic voxel ``spacing`` and arbitrary ``direction`` cosine/shear matrices
    ``dx_mm = D @ diag(spacing) @ di``.
    """
    if ndim not in (2, 3):
        raise ValueError(f"ndim must be 2 or 3, got {ndim!r}")
    sp = np.asarray(tuple(float(s) for s in spacing[:ndim]), dtype=np.float64)
    if np.any(sp <= 0.0):
        raise ValueError(f"spacing must be strictly positive, got {spacing!r}")

    if isinstance(radius, int):
        rad = tuple(int(radius) for _ in range(ndim))
    else:
        rad = tuple(int(r) for r in radius)
        if len(rad) != ndim:
            raise ValueError(f"radius length {len(rad)} must match ndim={ndim}")
    if any(r < 0 for r in rad):
        raise ValueError(f"radius must be >= 0, got {radius!r}")

    dir_mat = np.eye(ndim, dtype=np.float64) if direction is None else np.asarray(direction, dtype=np.float64)
    dir_mat = dir_mat.reshape(ndim, ndim)
    phys_xform = dir_mat @ np.diag(sp)

    kshape = tuple(2 * r + 1 for r in rad)
    ker_np = np.zeros(kshape, dtype=np.float64)
    ranges = [range(-r, r + 1) for r in rad]
    for idx_tup in np.ndindex(*kshape):
        offset = np.array([ranges[d][idx_tup[d]] for d in range(ndim)], dtype=np.float64)
        if np.all(offset == 0.0):
            continue
        dx_mm = phys_xform @ offset
        dist = float(np.linalg.norm(dx_mm))
        ker_np[idx_tup] = 1.0 / max(dist, 1e-6)

    ker_t = torch.from_numpy(ker_np).to(device=device, dtype=dtype).unsqueeze(0).unsqueeze(0)
    return ker_t, rad


def _compute_distance_log_priors(
    priors_pure: torch.Tensor,
    mask_bool: torch.Tensor,
    spacing: Sequence[float],
    pv_pairs: tuple[tuple[int, int], ...],
) -> torch.Tensor:
    """Compute log distance priors across ``K + P`` classes for the ``Aristotle`` formulation."""
    k = priors_pure.shape[0]
    ndim = mask_bool.dim()
    sp = tuple(float(s) for s in spacing[:ndim])
    m_np = mask_bool.detach().cpu().numpy()
    pr_np = priors_pure.detach().cpu().numpy()
    hard_np = np.argmax(pr_np, axis=0) + 1
    hard_np = np.where(m_np, hard_np, 0)

    dist_priors: list[np.ndarray] = []
    for c_idx in range(1, k + 1):
        inside = hard_np == c_idx
        if not np.any(inside):
            dist_priors.append(np.full(m_np.shape, 1e-4, dtype=np.float32))
            continue
        d_out = distance_transform_edt(~inside, sampling=sp)
        dp = np.where(inside, 1.0, np.exp(-d_out / max(min(sp) * 2.0, 1e-3))).astype(np.float32)
        dist_priors.append(dp * m_np)

    for a, b in pv_pairs:
        dp_pv = np.sqrt(np.maximum(dist_priors[a - 1] * dist_priors[b - 1], 0.0)).astype(np.float32)
        dist_priors.append(dp_pv * m_np)

    stack = torch.from_numpy(np.stack(dist_priors, axis=0)).to(device=priors_pure.device, dtype=priors_pure.dtype)
    stack = stack / torch.clamp(torch.sum(stack, dim=0, keepdim=True), min=1e-6)
    return torch.log(torch.clamp(stack, min=1e-6))


def detect_sulcal_valley_creases_3d(
    intensity_1ch: torch.Tensor,
    mask_bool: torch.Tensor,
    pure_posteriors: torch.Tensor,
    spacing: Sequence[float],
    direction: np.ndarray | None = None,
    *,
    csf_label: int = 1,
    gm_label: int = 2,
    wm_labels: Sequence[int] = (3, 4),
    smooth_sigma_mm: float = 0.65,
    sheet_quantile: float = 0.72,
    ridge_grad_cos_max: float = 0.35,
    gm_intensity_ratio_max: float = 0.96,
) -> torch.Tensor:
    """Detect 3D physical-space Sato dark-valley sulcal CSF sheets inside bridged GM."""
    if intensity_1ch.dim() != 3:
        raise ValueError(f"detect_sulcal_valley_creases_3d requires a 3D volume, got {tuple(intensity_1ch.shape)}")

    dev = intensity_1ch.device
    dt = intensity_1ch.dtype
    sp = tuple(float(s) for s in spacing[:3])
    k_classes = pure_posteriors.shape[0]
    c_idx = int(csf_label) - 1
    g_idx = int(gm_label) - 1
    if not (0 <= c_idx < k_classes and 0 <= g_idx < k_classes):
        return torch.zeros_like(mask_bool)

    seg = torch.argmax(pure_posteriors, dim=0) + 1
    seg = torch.where(mask_bool, seg, torch.zeros_like(seg))
    gm_vox = seg == int(gm_label)
    if not bool(gm_vox.any()):
        return torch.zeros_like(mask_bool)

    wm_prob = torch.zeros_like(intensity_1ch)
    for wl in wm_labels:
        if 1 <= int(wl) <= k_classes:
            wm_prob = wm_prob + pure_posteriors[int(wl) - 1]
    other_non_cereb = torch.zeros_like(intensity_1ch)
    keep_set = {int(csf_label), int(gm_label), *(int(w) for w in wm_labels)}
    for idx_o in range(1, k_classes + 1):
        if idx_o not in keep_set:
            other_non_cereb = other_non_cereb + pure_posteriors[idx_o - 1]

    gm_med = float(torch.median(intensity_1ch[gm_vox]).item())
    cand = gm_vox & (wm_prob < 0.22) & (other_non_cereb < 0.20)
    n_cand = int(cand.sum().item())
    if n_cand <= 64:
        return torch.zeros_like(mask_bool)

    sig_vox = tuple(max(float(smooth_sigma_mm) / s, 0.25) for s in sp)
    aot_sato = (
        get_aot_op(dev, "sato_valley_crease_3d")
        if not (torch.is_grad_enabled() and intensity_1ch.requires_grad)
        else None
    )
    if aot_sato is not None:
        cand_c = cand.contiguous()
        cand_idx = torch.nonzero(cand_c.view(-1), as_tuple=False).squeeze(1)

        def _sym_gauss_1d(sig: float) -> torch.Tensor:
            rad = max(int(4.0 * float(sig) + 0.5), 1)
            offs = torch.arange(-rad, rad + 1, dtype=torch.float32, device=dev)
            phi = torch.exp(-0.5 * ((offs / float(sig)) ** 2))
            return (phi / torch.sum(phi)).contiguous()

        k0_d = _sym_gauss_1d(sig_vox[0])
        k0_h = _sym_gauss_1d(sig_vox[1])
        k0_w = _sym_gauss_1d(sig_vox[2])
        if direction is not None:
            d_mat = np.asarray(direction, dtype=np.float64).reshape(3, 3)
            inv_dt_np = np.linalg.inv(d_mat).T.astype(np.float32)
        else:
            inv_dt_np = np.eye(3, dtype=np.float32)
        inv_dt_t = torch.from_numpy(np.ascontiguousarray(inv_dt_np)).to(device=dev, dtype=torch.float32)
        lam3_f, sheet_f, gproj_f = aot_sato(
            intensity_1ch.contiguous(), cand_idx, k0_d, k0_h, k0_w, sp[0], sp[1], sp[2], inv_dt_t
        )
        lam3 = lam3_f.to(dtype=dt)
        sheet = sheet_f.to(dtype=dt)
        g_proj = gproj_f.to(dtype=dt)
        cand_vals = intensity_1ch.contiguous().view(-1).index_select(0, cand_idx)
    else:
        sm_np = gaussian_filter(intensity_1ch.detach().cpu().numpy().astype(np.float32), sigma=sig_vox)
        smt = torch.from_numpy(sm_np).to(device=dev, dtype=dt)

        gx_i, gy_i, gz_i = torch.gradient(smt, spacing=sp)
        gxx_i, gxy_i, gxz_i = torch.gradient(gx_i, spacing=sp)
        _, gyy_i, gyz_i = torch.gradient(gy_i, spacing=sp)
        _, _, gzz_i = torch.gradient(gz_i, spacing=sp)

        c_cpu = cand.detach().cpu()
        g_idx_vec = torch.stack([gx_i.detach().cpu()[c_cpu], gy_i.detach().cpu()[c_cpu], gz_i.detach().cpu()[c_cpu]], dim=1)
        h_mat = torch.zeros((n_cand, 3, 3), dtype=torch.float32)
        h_mat[:, 0, 0] = gxx_i.detach().cpu()[c_cpu]
        h_mat[:, 1, 1] = gyy_i.detach().cpu()[c_cpu]
        h_mat[:, 2, 2] = gzz_i.detach().cpu()[c_cpu]
        h_mat[:, 0, 1] = h_mat[:, 1, 0] = gxy_i.detach().cpu()[c_cpu]
        h_mat[:, 0, 2] = h_mat[:, 2, 0] = gxz_i.detach().cpu()[c_cpu]
        h_mat[:, 1, 2] = h_mat[:, 2, 1] = gyz_i.detach().cpu()[c_cpu]

        if direction is not None:
            d_mat = np.asarray(direction, dtype=np.float64).reshape(3, 3)
            if not np.allclose(d_mat, np.eye(3), atol=1e-5):
                inv_d = torch.from_numpy(np.linalg.inv(d_mat)).to(dtype=torch.float32)
                inv_dt = inv_d.T
                g_idx_vec = g_idx_vec @ inv_dt.T
                h_mat = torch.einsum("ab,nbc,dc->nad", inv_dt, h_mat, inv_dt)
                h_mat = 0.5 * (h_mat + h_mat.transpose(1, 2))

        evals, evecs = torch.linalg.eigh(h_mat)
        lam3 = evals[:, 2].to(device=dev, dtype=dt)
        lam2 = evals[:, 1].to(device=dev, dtype=dt)
        e3 = evecs[:, :, 2].to(device=dev, dtype=dt)

        g_vec = g_idx_vec.to(device=dev, dtype=dt)
        g_mag = torch.clamp(torch.linalg.norm(g_vec, dim=1), min=1e-6)
        g_proj = torch.abs(torch.sum(g_vec * e3, dim=1)) / g_mag
        sheet = lam3 * torch.exp(-0.5 * ((lam2 / torch.clamp(0.55 * lam3, min=1e-5)) ** 2))
        cand_idx = None
        cand_vals = intensity_1ch[cand]

    pos_s = sheet[lam3 > 0]
    thr_s = float(torch.quantile(pos_s, float(sheet_quantile)).item()) if pos_s.numel() > 32 else 1e9
    is_crease = (
        (lam3 > 0)
        & (sheet > thr_s)
        & (g_proj < float(ridge_grad_cos_max))
        & (cand_vals < float(gm_intensity_ratio_max) * gm_med)
    )

    crease_mask = torch.zeros(mask_bool.shape, dtype=torch.bool, device=dev)
    if bool(is_crease.any()):
        if cand_idx is not None:
            crease_mask.view(-1)[cand_idx[is_crease]] = True
        else:
            c_pts = torch.nonzero(cand, as_tuple=False)[is_crease]
            crease_mask[c_pts[:, 0], c_pts[:, 1], c_pts[:, 2]] = True
    return crease_mask


def _build_joint_priors(
    priors_pure: torch.Tensor,
    mask_bool: torch.Tensor,
    pv_pairs: tuple[tuple[int, int], ...],
    pv_prior_scale: float = 1.0,
    *,
    interior_clamp_labels: Sequence[int] | None = None,
) -> torch.Tensor:
    """Construct domain-agnostic ``(K + P, *spatial)`` spatial priors with zero implicit tail surgery.

    By default (``interior_clamp_labels=None``), all pure-class spatial prior probabilities in
    ``[0, 1]`` are preserved without hidden thresholding. When ``interior_clamp_labels`` explicitly
    lists 1-indexed bulk interior classes (e.g. ``(1, 3, 4, 5, 6)`` in 6-class brain cortical
    thickness), ``< 0.06`` warping-interpolation bleed is suppressed strictly inside high-confidence
    (``> 0.94``) interiors of those explicitly specified bulk classes.
    """
    pr_clean = torch.clamp(priors_pure, min=0.0, max=1.0) * mask_bool.unsqueeze(0)
    k_pure = int(pr_clean.shape[0])
    clamp_lbls = _validate_interior_clamp_labels(k_pure, interior_clamp_labels)

    if clamp_lbls:
        clamp_mask_k = torch.zeros((k_pure,), device=pr_clean.device, dtype=torch.bool)
        for lbl in clamp_lbls:
            clamp_mask_k[lbl - 1] = True
        dom_val, dom_idx = torch.max(pr_clean, dim=0)
        bulk_interior = mask_bool & (dom_val > 0.94) & clamp_mask_k[dom_idx]
        if bool(bulk_interior.any()):
            pr_clean = torch.where(
                bulk_interior.unsqueeze(0) & (pr_clean < 0.06),
                torch.zeros_like(pr_clean),
                pr_clean,
            )
            pr_clean = (
                pr_clean / torch.clamp(torch.sum(pr_clean, dim=0, keepdim=True), min=1e-6)
            ) * mask_bool.unsqueeze(0)

    pieces = [pr_clean]
    for a, b in pv_pairs:
        pa = pr_clean[a - 1]
        pb = pr_clean[b - 1]
        min_ab = torch.minimum(pa, pb)
        gate_ab = torch.clamp((min_ab - 1e-4) / 5e-3, 0.0, 1.0)
        p_ab = float(pv_prior_scale) * 2.0 * torch.sqrt(torch.clamp(pa * pb, min=0.0)) * gate_ab
        pieces.append(torch.clamp(p_ab, 0.0, 1.0).unsqueeze(0))
    joint = torch.cat(pieces, dim=0) * mask_bool.unsqueeze(0)
    denom = torch.clamp(torch.sum(joint, dim=0, keepdim=True), min=1e-6)
    return (joint / denom) * mask_bool.unsqueeze(0)


def _eval_pure_log_likelihoods(
    y_act: torch.Tensor,
    means: torch.Tensor,
    local_means_act: torch.Tensor | None,
    variances: torch.Tensor,
    covariances: torch.Tensor | None,
    log_ll_pure: torch.Tensor,
) -> None:
    """Populate pure-class log-likelihoods ``(K, N_act)`` via diagonal or Cholesky evaluation."""
    k_pure, n_chan = means.shape
    if covariances is None:
        for k_i in range(k_pure):
            vk = variances[k_i].unsqueeze(0)  # (1, C)
            mk = local_means_act[k_i] if local_means_act is not None else means[k_i].unsqueeze(0)
            dk = y_act - mk
            log_ll_pure[k_i] = -0.5 * torch.sum(torch.log(2.0 * math.pi * vk) + (dk * dk) / vk, dim=-1)
        return

    # Factor tiny (K, C, C) Cholesky in CPU float64 (MPS-safe & exact) and evaluate Mahalanobis via GEMM
    cov_64 = _clamp_spd_covariance(covariances.detach().to(device="cpu", dtype=torch.float64), 1e-12)
    chol_64 = torch.linalg.cholesky(cov_64)  # (K, C, C)
    eye_k_64 = torch.eye(n_chan, dtype=torch.float64).unsqueeze(0).expand(k_pure, n_chan, n_chan)
    inv_chol = torch.linalg.solve_triangular(chol_64, eye_k_64, upper=False).to(
        device=y_act.device, dtype=y_act.dtype
    )  # (K, C, C)
    log_dets = (
        2.0 * torch.sum(torch.log(torch.diagonal(chol_64, dim1=-2, dim2=-1)), dim=-1)
    ).to(device=y_act.device, dtype=y_act.dtype)
    const_c = n_chan * math.log(2.0 * math.pi)
    for k_i in range(k_pure):
        mk = local_means_act[k_i] if local_means_act is not None else means[k_i].unsqueeze(0)
        dk = y_act - mk  # (N_act, C)
        zk = torch.matmul(dk, inv_chol[k_i].T)  # (N_act, C)
        mahal = torch.sum(zk * zk, dim=-1)
        log_ll_pure[k_i] = -0.5 * (const_c + log_dets[k_i] + mahal)


def socrates_partial_volume_em(
    intensities: torch.Tensor,
    mask: torch.Tensor,
    priors: torch.Tensor,
    *,
    spacing: Sequence[float],
    direction: np.ndarray | None = None,
    pv_pairs: Sequence[tuple[int, int]] = ((1, 2),),
    n_quad: int = 16,
    covariance_type: str = "diagonal",
    pv_beta: PvBetaSpec = (1.0, 1.0),
    prior_weight: float = 0.25,
    mrf_beta: float = 0.16,
    mrf_radius: int | Sequence[int] = 1,
    iterations: int = 8,
    convergence_threshold: float = 1e-4,
    formulation: str = "Socrates",
    use_mixture_proportions: bool = True,
    local_mean_sigma_mm: float | None = None,
    local_mean_shrinkage: float = 0.02,
    initial_temperature: float = 1.0,
    annealing_rate: float = 1.0,
    minimum_temperature: float = 0.1,
    damping: float = 0.85,
    var_floor: float = 6.25e-4,
    interior_clamp_labels: Sequence[int] | None = None,
    open_sulcal_valleys: bool = False,
    csf_label: int = 1,
    gm_label: int = 2,
    wm_labels: Sequence[int] = (3, 4),
) -> SocratesEMResult:
    """Run domain-agnostic log-domain partial-volume EM-MRF with Gauss-Legendre/Jacobi quadrature.

    Supports diagonal ``(K, C)`` or full Cholesky ``(K, C, C)`` global pure-tissue covariances,
    uniform ``Beta(1, 1)`` or general ``Beta(a, b)`` mixing-fraction priors per partial-volume
    pair, and optional spatially varying pure-tissue local mean fields ``mu_k(x)`` via physical
    normalized Nadaraya-Watson separable Gaussian convolution (``local_mean_sigma_mm > 0``).
    """
    form = str(formulation).strip().lower()
    if form not in _VALID_FORMULATIONS:
        raise ValueError(f"formulation must be one of {_VALID_FORMULATIONS}, got {formulation!r}")
    cov_mode = _validate_covariance_type(covariance_type)

    ndim = mask.dim()
    if ndim not in (2, 3):
        raise ValueError(f"mask must be 2D or 3D, got shape {tuple(mask.shape)}")
    x_c = intensities.unsqueeze(0) if intensities.dim() == ndim else intensities
    if x_c.dim() != ndim + 1 or tuple(x_c.shape[1:]) != tuple(mask.shape):
        raise ValueError(f"intensities shape {tuple(intensities.shape)} incompatible with mask {tuple(mask.shape)}")
    if priors.dim() != ndim + 1 or tuple(priors.shape[1:]) != tuple(mask.shape):
        raise ValueError(f"priors shape {tuple(priors.shape)} incompatible with mask {tuple(mask.shape)}")

    k_pure = int(priors.shape[0])
    n_chan = int(x_c.shape[0])
    pairs = _validate_pv_pairs(k_pure, pv_pairs)
    clamp_lbls = _validate_interior_clamp_labels(k_pure, interior_clamp_labels)
    pair_betas, _ = _resolve_pv_beta(pairs, pv_beta)
    n_pv = len(pairs)
    n_tot = k_pure + n_pv
    dev = x_c.device
    dt = x_c.dtype if x_c.dtype in (torch.float32, torch.float64) else torch.float32
    sp_shape = tuple(mask.shape)

    use_full_cov = cov_mode == "full" and n_chan >= 2
    use_local = local_mean_sigma_mm is not None and float(local_mean_sigma_mm) > 0.0
    lam_local = max(float(local_mean_shrinkage), 1e-6)

    with torch.no_grad():
        mask_bool = mask > 0.5
        n_active = int(mask_bool.sum().item())
        if n_active == 0:
            raise ValueError("socrates_partial_volume_em received an empty foreground mask (0 active voxels)")

        x_c = x_c.to(dtype=dt)
        pr_pure = priors.to(device=dev, dtype=dt)
        pr_pure = pr_pure / torch.clamp(torch.sum(pr_pure, dim=0, keepdim=True), min=1e-6) * mask_bool.unsqueeze(0)

        pi_joint = _build_joint_priors(
            pr_pure,
            mask_bool,
            pairs,
            interior_clamp_labels=clamp_lbls,
        )

        aot_ext = get_aot_ext()
        aot_mrf_fn = get_aot_op(dev, "socrates_active_mrf_estep")
        use_aot_mrf = (
            ndim == 3
            and dt == torch.float32
            and n_tot <= 32
            and k_pure <= 30
            and aot_ext is not None
            and aot_mrf_fn is not None
        )

        act_idx = (
            torch.nonzero(mask_bool.reshape(-1).detach().cpu(), as_tuple=False)
            .squeeze(1)
            .to(device=dev, dtype=torch.long)
        )
        y_act = x_c.reshape(n_chan, -1).index_select(1, act_idx).T.contiguous()  # (N_act, C)
        pi_act = pi_joint.reshape(n_tot, -1).index_select(1, act_idx).contiguous()  # (T, N_act)
        if use_aot_mrf:
            del pi_joint
            q_all = None
            pi_vox = pi_act.T.contiguous()
            q_vox = pi_vox.clone()
            q_next_vox = torch.empty_like(q_vox)
            q_act = q_vox.T
        else:
            q_all = pi_joint.clone()
            del pi_joint
            pi_vox = None
            q_vox = None
            q_next_vox = None
            q_act = q_all.reshape(n_tot, -1).index_select(1, act_idx)  # (T, N_act)

        plato_anchor = (
            pr_pure.reshape(k_pure, -1).index_select(1, act_idx) >= (1.0 - 1e-5)
            if form == "plato"
            else None
        )
        log_dist_act = (
            _compute_distance_log_priors(pr_pure, mask_bool, spacing, pairs)
            .reshape(n_tot, -1)
            .index_select(1, act_idx)
            if form == "aristotle"
            else None
        )

        local_kernels = (
            _build_separable_physical_kernels(
                ndim,
                spacing,
                float(local_mean_sigma_mm),  # type: ignore[arg-type]
                k_pure * (1 + n_chan),
                device=dev,
                dtype=dt,
            )
            if use_local
            else None
        )
        local_buf = torch.zeros((k_pure * (1 + n_chan), *sp_shape), device=dev, dtype=dt) if use_local else None
        local_out_buf = (
            torch.empty_like(local_buf)
            if (use_local and local_buf is not None and ndim == 3 and dt == torch.float32)
            else None
        )
        local_scratch_buf = (
            torch.empty_like(local_buf)
            if (use_local and local_buf is not None and ndim == 3 and dt == torch.float32)
            else None
        )

        def _m_step_means_and_variances(
            q_pure_weights: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
            w_sum_k = torch.clamp(torch.sum(q_pure_weights, dim=1, keepdim=True), min=1e-6)  # (K, 1)
            glob_m = torch.matmul(q_pure_weights, y_act) / w_sum_k  # (K, C)
            loc_m: torch.Tensor | None = None
            if not use_local or local_kernels is None or local_buf is None:
                d_res = y_act.unsqueeze(0) - glob_m.unsqueeze(1)  # (K, N_act, C)
            else:
                local_buf.zero_()
                lb_flat = local_buf.reshape(k_pure * (1 + n_chan), -1)
                wy = (q_pure_weights.unsqueeze(1) * y_act.T.unsqueeze(0)).reshape(k_pure * n_chan, n_active)
                lb_flat.index_copy_(1, act_idx, torch.cat([q_pure_weights, wy], dim=0))

                sm_all = _apply_separable_kernels(
                    local_buf,
                    local_kernels,
                    out_buf=local_out_buf,
                    scratch_buf=local_scratch_buf,
                )
                sm_act = sm_all.reshape(k_pure * (1 + n_chan), -1).index_select(1, act_idx)
                den_act = sm_act[:k_pure]  # (K, N_act)
                num_act = sm_act[k_pure:].reshape(k_pure, n_chan, n_active)  # (K, C, N_act)
                loc_m_kcn = (num_act + lam_local * glob_m.unsqueeze(-1)) / (den_act.unsqueeze(1) + lam_local)
                loc_m = loc_m_kcn.permute(0, 2, 1).contiguous()  # (K, N_act, C)
                d_res = y_act.unsqueeze(0) - loc_m

            if not use_full_cov:
                var_k = torch.clamp(
                    torch.sum(q_pure_weights.unsqueeze(-1) * (d_res * d_res), dim=1) / w_sum_k,
                    min=v_floor,
                )
                return glob_m, loc_m, var_k, None

            wd = q_pure_weights.unsqueeze(-1) * d_res  # (K, N_act, C)
            raw_cov = torch.bmm(wd.transpose(1, 2), d_res) / w_sum_k.unsqueeze(-1)  # (K, C, C)
            cov_k = _clamp_spd_covariance(raw_cov, v_floor)
            var_k = torch.diagonal(cov_k, dim1=-2, dim2=-1).contiguous()
            return glob_m, loc_m, var_k, cov_k

        # Physical MRF kernel & corrected Avants et al. (2011) interaction matrix
        conv_fn = F.conv2d if ndim == 2 else F.conv3d
        use_mrf = float(mrf_beta) > 0.0
        if use_aot_mrf:
            if use_mrf:
                ker_cpu, rad_tup = build_physical_mrf_kernel(
                    3, spacing, direction=direction, radius=mrf_radius, device="cpu", dtype=torch.float32
                )
                act_map_c, act_pos_c, nb_steps_c, w_nb_c, inv_nb_denom_c = aot_ext.socrates_build_mrf_graph_cpu(
                    mask_bool.to(torch.uint8),
                    ker_cpu[0, 0],
                    int(rad_tup[0]),
                    int(rad_tup[1]),
                    int(rad_tup[2]),
                )
                mrf_act_map = act_map_c.to(device=dev).contiguous()
                mrf_act_pos = act_pos_c.to(device=dev).contiguous()
                mrf_nb_steps = nb_steps_c.to(device=dev).contiguous()
                mrf_w_nb = w_nb_c.to(device=dev).contiguous()
                mrf_inv_denom = inv_nb_denom_c.to(device=dev).contiguous()
                delta_mat = build_partial_volume_mrf_matrix(k_pure, pairs, device=dev, dtype=torch.float32).contiguous()
            else:
                mrf_act_map = torch.empty(0, device=dev, dtype=torch.int32)
                mrf_act_pos = torch.empty(0, device=dev, dtype=torch.int32)
                mrf_nb_steps = torch.empty(0, device=dev, dtype=torch.int32)
                mrf_w_nb = torch.empty(0, device=dev, dtype=torch.float32)
                mrf_inv_denom = torch.empty(0, device=dev, dtype=torch.float32)
                delta_mat = torch.empty(0, device=dev, dtype=torch.float32)

            log_dist_vox_opt = (
                log_dist_act.T.contiguous()
                if log_dist_act is not None
                else torch.empty(0, device=dev, dtype=torch.float32)
            )
            if plato_anchor is not None and bool(plato_anchor.any()):
                plato_mask_u32 = torch.zeros((n_active,), device=dev, dtype=torch.int32)
                for k_i in range(k_pure):
                    plato_mask_u32.bitwise_or_(plato_anchor[k_i].to(torch.int32) << k_i)
            else:
                plato_mask_u32 = torch.empty(0, device=dev, dtype=torch.int32)
            log_ll_vox_buf = torch.empty((n_active, n_tot), device=dev, dtype=torch.float32)
        elif use_mrf:
            ker_1, rad_tup = build_physical_mrf_kernel(
                ndim, spacing, direction=direction, radius=mrf_radius, device=dev, dtype=dt
            )
            ker_t = ker_1.expand(n_tot, 1, *ker_1.shape[2:]).contiguous()
            nb_denom = torch.clamp(
                conv_fn(mask_bool.to(dtype=dt).unsqueeze(0).unsqueeze(0), ker_1, padding=rad_tup)[0, 0],
                min=1e-6,
            )
            delta_mat = build_partial_volume_mrf_matrix(k_pure, pairs, device=dev, dtype=dt)

        w_pr = float(np.clip(prior_weight, 0.0, 1.0))
        damp = float(np.clip(damping, 0.1, 1.0))
        v_floor = max(float(var_floor), 1e-7)
        alpha_act = torch.full((n_pv, n_active), 0.5, device=dev, dtype=dt)

        means = torch.zeros((k_pure, n_chan), device=dev, dtype=dt)
        local_means_act: torch.Tensor | None = None
        variances = torch.full((k_pure, n_chan), v_floor, device=dev, dtype=dt)
        covariances_k: torch.Tensor | None = None
        tau = torch.clamp(torch.mean(q_act, dim=1), min=1e-4)
        tau = tau / torch.sum(tau)

        log_hist: list[float] = []
        max_delta = 0.0
        iters_done = 0

        for it in range(max(1, int(iterations))):
            iters_done = it + 1
            q_pure_w = q_act[:k_pure] * q_act[:k_pure] + 1e-4 * pi_act[:k_pure]  # (K, N_act)
            means, local_means_act, variances, covariances_k = _m_step_means_and_variances(q_pure_w)

            if use_mixture_proportions:
                tau = torch.clamp(torch.mean(q_act, dim=1), min=1e-4)
                tau = tau / torch.sum(tau)
            else:
                tau = torch.full((n_tot,), 1.0 / float(n_tot), device=dev, dtype=dt)

            log_ll = torch.empty((n_tot, n_active), device=dev, dtype=dt)
            _eval_pure_log_likelihoods(y_act, means, local_means_act, variances, covariances_k, log_ll[:k_pure])

            for p_i, (a, b) in enumerate(pairs):
                ma_p = local_means_act[a - 1] if local_means_act is not None else means[a - 1]
                mb_p = local_means_act[b - 1] if local_means_act is not None else means[b - 1]
                ca_p = covariances_k[a - 1] if covariances_k is not None else None
                cb_p = covariances_k[b - 1] if covariances_k is not None else None
                lp_pv, al_pv = partial_volume_log_likelihood_and_alpha(
                    y_act,
                    ma_p,
                    variances[a - 1],
                    mb_p,
                    variances[b - 1],
                    cov_a=ca_p,
                    cov_b=cb_p,
                    n_quad=n_quad,
                    beta_params=pair_betas[p_i],
                    var_floor=v_floor,
                )
                log_ll[k_pure + p_i] = lp_pv
                alpha_act[p_i] = al_pv

            temp = max(float(initial_temperature) * (float(annealing_rate) ** it), float(minimum_temperature), 1e-3)

            if use_aot_mrf and q_vox is not None and q_next_vox is not None and pi_vox is not None:
                log_ll_vox_buf.copy_(log_ll.T)
                log_tau_c = torch.log(tau).contiguous()
                mrf_res = aot_mrf_fn(
                    q_vox,
                    q_next_vox,
                    pi_vox,
                    log_ll_vox_buf,
                    log_tau_c,
                    log_dist_vox_opt,
                    plato_mask_u32,
                    mrf_act_map,
                    mrf_act_pos,
                    mrf_nb_steps,
                    mrf_w_nb,
                    mrf_inv_denom,
                    delta_mat,
                    int(k_pure),
                    bool(use_mrf),
                    float(mrf_beta),
                    float(w_pr),
                    float(temp),
                    float(damp),
                    int(it),
                )
                if dev.type == "cpu":
                    max_delta = float(mrf_res[0])
                    log_hist.append(float(mrf_res[1]))
                else:
                    blk_max, blk_lnorm = mrf_res
                    max_delta = float(blk_max.amax().item())
                    log_hist.append(float(blk_lnorm.sum().item()) / float(n_active))
                q_vox, q_next_vox = q_next_vox, q_vox
                q_act = q_vox.T
                if it >= 1 and max_delta < float(convergence_threshold):
                    break
                continue

            if use_mrf and q_all is not None:
                q_all_flat = q_all.reshape(n_tot, -1)
                q_all_flat.zero_()
                q_all_flat.index_copy_(1, act_idx, q_act)
                h_nb = conv_fn(q_all.unsqueeze(0), ker_t, padding=rad_tup, groups=n_tot)[0]
                h_norm = h_nb / nb_denom.unsqueeze(0)
                if ndim == 2:
                    mrf_e = -torch.einsum("lk,kxy->lxy", delta_mat, h_norm)
                else:
                    mrf_e = -torch.einsum("lk,kxyz->lxyz", delta_mat, h_norm)
                mrf_scaled = float(mrf_beta) * mrf_e
                log_mrf_full = mrf_scaled - torch.logsumexp(mrf_scaled, dim=0, keepdim=True)
                log_mrf_act = log_mrf_full.reshape(n_tot, -1).index_select(1, act_idx)
            else:
                log_mrf_act = torch.zeros_like(log_ll)

            log_pi_mod = (
                torch.where(
                    pi_act > 1e-4,
                    torch.log(torch.clamp(pi_act, min=1e-6)),
                    torch.full_like(pi_act, -60.0),
                )
                + torch.log(tau).unsqueeze(1)
            )
            log_pi_eff = log_pi_mod - torch.logsumexp(log_pi_mod, dim=0, keepdim=True)
            log_prior_term = log_pi_eff + log_dist_act if log_dist_act is not None else log_pi_eff

            log_unnorm = (w_pr * log_prior_term + (1.0 - w_pr) * (log_ll + log_mrf_act)) / temp

            if plato_anchor is not None and bool(plato_anchor.any()):
                anc_any = plato_anchor.any(dim=0)
                if bool(anc_any.any()):
                    anchor_scores = torch.full((n_tot, int(anc_any.sum().item())), -50.0, device=dev, dtype=dt)
                    anchor_scores[:k_pure] = torch.where(
                        plato_anchor[:, anc_any],
                        torch.zeros_like(anchor_scores[:k_pure]),
                        anchor_scores[:k_pure],
                    )
                    log_unnorm[:, anc_any] = anchor_scores

            log_norm = torch.logsumexp(log_unnorm, dim=0, keepdim=True)
            log_hist.append(float(torch.mean(log_norm).item()))
            q_new = torch.softmax(log_unnorm, dim=0)
            q_upd = (1.0 - damp) * q_act + damp * q_new if it > 0 else q_new
            q_upd = q_upd / torch.clamp(torch.sum(q_upd, dim=0, keepdim=True), min=1e-6)

            max_delta = float(torch.max(torch.abs(q_upd - q_act)).item())
            q_act = q_upd
            if it >= 1 and max_delta < float(convergence_threshold):
                break

        # Finalize M-step parameters & Bayes MMSE fractional PV redistribution into pure tissue posteriors
        q_pure_w = q_act[:k_pure] * q_act[:k_pure] + 1e-4 * pi_act[:k_pure]
        means, local_means_act, variances, covariances_k = _m_step_means_and_variances(q_pure_w)
        for p_i, (a, b) in enumerate(pairs):
            ma_p = local_means_act[a - 1] if local_means_act is not None else means[a - 1]
            mb_p = local_means_act[b - 1] if local_means_act is not None else means[b - 1]
            ca_p = covariances_k[a - 1] if covariances_k is not None else None
            cb_p = covariances_k[b - 1] if covariances_k is not None else None
            _, al_pv = partial_volume_log_likelihood_and_alpha(
                y_act,
                ma_p,
                variances[a - 1],
                mb_p,
                variances[b - 1],
                cov_a=ca_p,
                cov_b=cb_p,
                n_quad=n_quad,
                beta_params=pair_betas[p_i],
                var_floor=v_floor,
            )
            alpha_act[p_i] = al_pv

        pure_act = q_act[:k_pure].clone()
        for p_i, (a, b) in enumerate(pairs):
            qp = q_act[k_pure + p_i]
            ap = alpha_act[p_i]
            pure_act[a - 1] = pure_act[a - 1] + (1.0 - ap) * qp
            pure_act[b - 1] = pure_act[b - 1] + ap * qp
        pure_act = pure_act / torch.clamp(torch.sum(pure_act, dim=0, keepdim=True), min=1e-6)

        raw_full = torch.zeros((n_tot, *sp_shape), device=dev, dtype=dt)
        raw_full.reshape(n_tot, -1).index_copy_(1, act_idx, q_act)

        pure_full = torch.zeros((k_pure, *sp_shape), device=dev, dtype=dt)
        pure_full.reshape(k_pure, -1).index_copy_(1, act_idx, pure_act)

        pv_frac_full = torch.zeros((n_pv, *sp_shape), device=dev, dtype=dt)
        if n_pv > 0:
            pv_frac_full.reshape(n_pv, -1).index_copy_(1, act_idx, alpha_act)

        local_means_full: torch.Tensor | None = None
        if local_means_act is not None:
            local_means_full = torch.zeros((k_pure, n_chan, *sp_shape), device=dev, dtype=dt)
            local_means_full.reshape(k_pure * n_chan, -1).index_copy_(
                1,
                act_idx,
                local_means_act.permute(0, 2, 1).reshape(k_pure * n_chan, n_active),
            )

        out_covariances: torch.Tensor | None
        if cov_mode == "diagonal":
            out_covariances = None
        elif n_chan == 1:
            out_covariances = variances.reshape(k_pure, 1, 1)
        else:
            out_covariances = covariances_k

        n_creased = 0
        if open_sulcal_valleys and ndim == 3:
            crease_m = detect_sulcal_valley_creases_3d(
                x_c[0],
                mask_bool,
                pure_full,
                spacing=spacing,
                direction=direction,
                csf_label=csf_label,
                gm_label=gm_label,
                wm_labels=wm_labels,
            )
            n_creased = int(crease_m.sum().item())
            if n_creased > 0:
                ci = int(csf_label) - 1
                gi = int(gm_label) - 1
                c_pts = torch.nonzero(crease_m, as_tuple=False)
                cx, cy, cz = c_pts[:, 0], c_pts[:, 1], c_pts[:, 2]
                old_sum = pure_full[ci, cx, cy, cz] + pure_full[gi, cx, cy, cz]
                new_csf = torch.maximum(pure_full[ci, cx, cy, cz], torch.clamp(0.68 * old_sum, min=0.55))
                new_gm = torch.clamp(old_sum - new_csf, min=0.0)
                pure_full[ci, cx, cy, cz] = new_csf
                pure_full[gi, cx, cy, cz] = new_gm
                pure_full[:, cx, cy, cz] = pure_full[:, cx, cy, cz] / torch.clamp(
                    torch.sum(pure_full[:, cx, cy, cz], dim=0, keepdim=True), min=1e-6
                )

        seg_full = torch.where(
            mask_bool,
            torch.argmax(pure_full, dim=0) + 1,
            torch.zeros(sp_shape, device=dev, dtype=torch.long),
        )

    return SocratesEMResult(
        segmentation=seg_full,
        pure_posteriors=pure_full,
        raw_posteriors=raw_full,
        pv_fractions=pv_frac_full,
        means=means,
        variances=variances,
        proportions=torch.mean(q_act, dim=1),
        iterations_run=iters_done,
        max_posterior_delta=max_delta,
        log_posterior_history=log_hist,
        n_crease_voxels=n_creased,
        local_means=local_means_full,
        covariances=out_covariances,
    )
