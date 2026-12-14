"""ANTsImage public interface for domain-agnostic Socrates partial-volume EM-MRF segmentation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import ants
import numpy as np
import torch

from ..syn.core.pipeline import auto_detect_device
from .core import (
    PvBetaSpec,
    _resolve_pv_beta,
    _validate_covariance_type,
    _validate_interior_clamp_labels,
    _validate_pv_pairs,
    socrates_partial_volume_em,
)


def _img_array(img: ants.ANTsImage) -> np.ndarray:
    view = img.view() if hasattr(img, "view") else img.numpy()
    return np.asarray(view)


def _validate_domain(ref: ants.ANTsImage, other: ants.ANTsImage, name: str) -> None:
    if other.dimension != ref.dimension or other.shape != ref.shape:
        raise ValueError(f"{name} shape {other.shape} does not match reference image shape {ref.shape}")
    if not ants.image_physical_space_consistency(ref, other):
        raise ValueError(f"{name} physical space (origin/spacing/direction) does not match reference image")


def _foreground_bbox_slices(mask_arr: np.ndarray, pad: int) -> tuple[slice, ...] | None:
    ndim = mask_arr.ndim
    slices: list[slice] = []
    cropped_vox = 1
    for d in range(ndim):
        axes_other = tuple(i for i in range(ndim) if i != d)
        nz = np.flatnonzero(np.any(mask_arr, axis=axes_other))
        if nz.size == 0:
            return None
        lo = max(0, int(nz[0]) - pad)
        hi = min(int(mask_arr.shape[d]), int(nz[-1]) + pad + 1)
        slices.append(slice(lo, hi))
        cropped_vox *= hi - lo
    if cropped_vox >= int(0.88 * mask_arr.size):
        return ()
    return tuple(slices)


def _build_quantile_soft_priors(
    norm_chan0: np.ndarray,
    mask_bool: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """Deterministic intensity-quantile soft Gaussian priors when spatial priors are omitted."""
    vals = norm_chan0[mask_bool]
    quantiles = np.linspace(100.0 / (2.0 * num_classes), 100.0 - 100.0 / (2.0 * num_classes), num_classes)
    centers = np.percentile(vals, quantiles)
    bw = max(float(np.std(vals)) / max(num_classes * 0.75, 1.0), 0.05)
    priors = np.stack(
        [np.exp(-0.5 * (((norm_chan0 - float(c)) / bw) ** 2)).astype(np.float32) * mask_bool for c in centers],
        axis=0,
    )
    denom = np.maximum(np.sum(priors, axis=0, keepdims=True), 1e-6)
    return (priors / denom) * mask_bool[None]


def atropos_socrates(
    image: ants.ANTsImage | Sequence[ants.ANTsImage],
    mask: ants.ANTsImage | None = None,
    priors: Sequence[ants.ANTsImage] | None = None,
    *,
    number_of_tissue_classes: int | None = None,
    partial_volume_pairs: Sequence[tuple[int, int]] = ((1, 2),),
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
    interior_clamp_labels: Sequence[int] | None = None,
    open_sulcal_valleys: bool = False,
    csf_label: int = 1,
    gm_label: int = 2,
    wm_labels: Sequence[int] = (3, 4),
    crop_foreground: bool = True,
    device: torch.device | str | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """GPU/CPU domain-agnostic partial-volume EM-MRF segmentation with Gauss-Legendre/Jacobi quadrature.

    Parameters
    ----------
    image : ANTsImage or Sequence[ANTsImage]
        2D or 3D scalar intensity image, or sequence of co-registered multi-modality images.
    mask : ANTsImage or None
        Foreground mask (voxels ``> 0.5`` are segmented; ``0`` outside). Defaults to ``image != 0``.
    priors : Sequence[ANTsImage] or None
        Spatial prior probability images for pure tissue classes ``1..K``. When ``None``,
        ``number_of_tissue_classes`` must be set and deterministic quantile priors are used
        with ``prior_weight=0.0``.
    partial_volume_pairs : Sequence[tuple[int, int]]
        1-indexed pure-tissue pairs ``(a, b)`` modeled with exact ``n_quad``-point quadrature
        mixing integrals and redistributed into pure tissue posteriors via Bayes MMSE fractional
        expectations ``E[alpha | y, (a, b)]``. Pass ``()`` to disable PV classes.
    covariance_type : {'diagonal', 'full'}
        Pure-tissue covariance parameterization. ``'diagonal'`` (default) uses independent per-channel
        variances ``(K, C)``; ``'full'`` estimates global ``(K, C, C)`` SPD covariances and evaluates
        Cholesky pure and partial-volume quadrature likelihoods.
    pv_beta : tuple[float, float] or Mapping[tuple[int, int], tuple[float, float]]
        ``Beta(a, b)`` mixing-fraction prior ``(a, b)`` applied globally to all partial-volume pairs
        (default ``(1.0, 1.0)`` uniform Gauss-Legendre) or per pair ``{(a, b): (alpha_p, beta_p)}``
        (with ``(1.0, 1.0)`` default for unspecified pairs).
    local_mean_sigma_mm : float or None
        Physical-space Gaussian kernel sigma (mm, e.g. ``18.0``) for spatially varying local
        tissue mean fields ``mu_k(x)``. When ``None`` (default), uses stationary global means.

    interior_clamp_labels : Sequence[int] or None
        Optional 1-indexed pure-class labels whose high-confidence (``> 0.94``) interiors suppress
        ``< 0.06`` atlas/network warping-interpolation bleed (e.g. ``(1, 3, 4, 5, 6)`` in 6-class
        brain cortical thickness). Defaults to ``None`` (zero implicit prior tail surgery).

    Returns
    -------
    dict
        ``segmentation_image`` (labels ``1..K``), ``probability_images`` (list of ``K`` pure
        tissue ``ANTsImage`` posteriors summing to ``1`` inside ``mask``),
        ``partial_volume_probability_images`` (dict mapping ``(a, b)`` to raw PV posterior
        ``ANTsImage``), ``partial_volume_fraction_images`` (dict mapping ``(a, b)`` to Bayes MMSE
        mixing-fraction ``ANTsImage``), optional ``local_mean_images`` (list of ``K`` native-unit
        channel-0 local mean ``ANTsImage``s when ``local_mean_sigma_mm`` is active), and
        ``parameters``.
    """
    cov_mode = _validate_covariance_type(covariance_type)
    imgs = [image] if isinstance(image, ants.ANTsImage) else list(image)
    if not imgs:
        raise ValueError("image sequence must not be empty")
    ref = imgs[0]
    ndim = int(ref.dimension)
    if ndim not in (2, 3):
        raise ValueError(f"atropos_socrates supports 2D and 3D images, got dimension={ndim}")
    for idx_i, im in enumerate(imgs[1:], start=1):
        _validate_domain(ref, im, f"image[{idx_i}]")

    if mask is not None:
        _validate_domain(ref, mask, "mask")
        mask_arr = _img_array(mask) > 0.5
    else:
        mask_arr = _img_array(ref) != 0

    if priors is not None:
        prior_list = list(priors)
        if len(prior_list) < 2:
            raise ValueError(f"priors must contain at least 2 tissue classes, got {len(prior_list)}")
        if number_of_tissue_classes is not None and int(number_of_tissue_classes) != len(prior_list):
            raise ValueError(
                f"number_of_tissue_classes={number_of_tissue_classes} does not match len(priors)={len(prior_list)}"
            )
        for idx_p, pr in enumerate(prior_list):
            _validate_domain(ref, pr, f"priors[{idx_p}]")
        k_pure = len(prior_list)
        eff_prior_weight = float(prior_weight)
    else:
        if number_of_tissue_classes is None or int(number_of_tissue_classes) < 2:
            raise ValueError("number_of_tissue_classes >= 2 is required when priors is None")
        prior_list = []
        k_pure = int(number_of_tissue_classes)
        eff_prior_weight = 0.0

    pairs = _validate_pv_pairs(k_pure, partial_volume_pairs)
    clamp_lbls = _validate_interior_clamp_labels(k_pure, interior_clamp_labels)
    _, pv_beta_summary = _resolve_pv_beta(pairs, pv_beta)

    if device is None:
        from ..utilities.device_manager import get_user_default_device

        device = get_user_default_device()
    resolved_dev = torch.device(device) if device is not None else auto_detect_device()

    full_shape = tuple(int(v) for v in ref.shape)
    if not np.any(mask_arr):
        raise ValueError("atropos_socrates received an empty mask (0 foreground voxels)")

    rad_max = int(mrf_radius) if isinstance(mrf_radius, int) else max(int(r) for r in mrf_radius)
    pad = max(rad_max + 2, 6 if open_sulcal_valleys else 3)
    bbox = _foreground_bbox_slices(mask_arr, pad=pad) if crop_foreground else ()
    assert bbox is not None
    sub_sl = bbox if len(bbox) > 0 else tuple(slice(0, s) for s in full_shape)

    mask_sub = mask_arr[sub_sl]

    # Affine robust per-channel scaling onto [0, 1] so variance floors are unit-invariant
    chan_sub_list: list[np.ndarray] = []
    offsets: list[float] = []
    spans: list[float] = []
    for im in imgs:
        arr_sub = _img_array(im)[sub_sl].astype(np.float32, copy=False)
        vals = arr_sub[mask_sub]
        p01, p995 = np.percentile(vals, [1.0, 99.5])
        lo = float(p01)
        span = max(float(p995 - p01), float(np.std(vals)), 1e-5)
        offsets.append(lo)
        spans.append(span)
        chan_sub_list.append(((arr_sub - lo) / span).astype(np.float32))

    if prior_list:
        pr_sub = np.stack(
            [np.clip(_img_array(pr)[sub_sl].astype(np.float32), 0.0, 1.0) for pr in prior_list],
            axis=0,
        )
        pr_sub = (pr_sub / np.maximum(np.sum(pr_sub, axis=0, keepdims=True), 1e-6)) * mask_sub[None]
    else:
        pr_sub = _build_quantile_soft_priors(chan_sub_list[0], mask_sub, k_pure)

    x_t = torch.from_numpy(np.stack(chan_sub_list, axis=0)).to(device=resolved_dev, dtype=torch.float32)
    m_t = torch.from_numpy(mask_sub).to(device=resolved_dev)
    p_t = torch.from_numpy(pr_sub).to(device=resolved_dev, dtype=torch.float32)

    res = socrates_partial_volume_em(
        x_t,
        m_t,
        p_t,
        spacing=tuple(float(s) for s in ref.spacing[:ndim]),
        direction=np.asarray(ref.direction, dtype=np.float64),
        pv_pairs=pairs,
        n_quad=n_quad,
        covariance_type=cov_mode,
        pv_beta=pv_beta,
        prior_weight=eff_prior_weight,
        mrf_beta=mrf_beta,
        mrf_radius=mrf_radius,
        iterations=iterations,
        convergence_threshold=convergence_threshold,
        formulation=formulation,
        use_mixture_proportions=use_mixture_proportions,
        local_mean_sigma_mm=local_mean_sigma_mm,
        local_mean_shrinkage=local_mean_shrinkage,
        initial_temperature=initial_temperature,
        annealing_rate=annealing_rate,
        minimum_temperature=minimum_temperature,
        damping=damping,
        interior_clamp_labels=clamp_lbls,
        open_sulcal_valleys=open_sulcal_valleys,
        csf_label=csf_label,
        gm_label=gm_label,
        wm_labels=wm_labels,
    )

    if verbose:
        print(
            f"atropos_socrates: iters={res.iterations_run}, max_delta={res.max_posterior_delta:.3e}, "
            f"cov={cov_mode}, local_sigma={local_mean_sigma_mm}, creases={res.n_crease_voxels}"
        )

    def _to_full_ants(sub_arr: np.ndarray) -> ants.ANTsImage:
        if len(bbox) == 0:
            full_a = sub_arr.astype(np.float32, copy=False)
        else:
            full_a = np.zeros(full_shape, dtype=np.float32)
            full_a[sub_sl] = sub_arr.astype(np.float32, copy=False)
        return ants.copy_image_info(ref, ants.from_numpy(full_a))

    seg_img = _to_full_ants(res.segmentation.detach().cpu().numpy())
    pure_np = res.pure_posteriors.detach().cpu().numpy()
    raw_np = res.raw_posteriors.detach().cpu().numpy()
    frac_np = res.pv_fractions.detach().cpu().numpy()

    prob_imgs = [_to_full_ants(pure_np[k_i]) for k_i in range(k_pure)]
    pv_prob_imgs = {pair: _to_full_ants(raw_np[k_pure + p_i]) for p_i, pair in enumerate(pairs)}
    pv_frac_imgs = {pair: _to_full_ants(frac_np[p_i]) for p_i, pair in enumerate(pairs)}

    # Rescale Gaussian means, variances, and optional full covariances into native physical image units
    off_a = np.asarray(offsets, dtype=np.float64)[None, :]
    spn_a = np.asarray(spans, dtype=np.float64)[None, :]
    native_means = res.means.detach().cpu().numpy().astype(np.float64) * spn_a + off_a
    native_vars = res.variances.detach().cpu().numpy().astype(np.float64) * (spn_a * spn_a)
    native_covs: np.ndarray | None = None
    if res.covariances is not None:
        cov_scale = spn_a[:, :, None] * spn_a[:, None, :]  # D_span @ Sigma_k @ D_span
        native_covs = res.covariances.detach().cpu().numpy().astype(np.float64) * cov_scale

    local_mean_imgs: list[ants.ANTsImage] | None = None
    if res.local_means is not None:
        lm_np = res.local_means[:, 0].detach().cpu().numpy()  # channel 0: (K, *sub_spatial)
        local_mean_imgs = [
            _to_full_ants(np.where(mask_sub, lm_np[k_i] * float(spans[0]) + float(offsets[0]), 0.0).astype(np.float32))
            for k_i in range(k_pure)
        ]

    if resolved_dev.type == "mps":
        torch.mps.empty_cache()

    out_dict: dict[str, Any] = {
        "segmentation_image": seg_img,
        "probability_images": prob_imgs,
        "partial_volume_probability_images": pv_prob_imgs,
        "partial_volume_fraction_images": pv_frac_imgs,
        "parameters": {
            "means": native_means,
            "variances": native_vars,
            "covariances": native_covs,
            "covariance_type": cov_mode,
            "proportions": res.proportions.detach().cpu().numpy().astype(np.float64),
            "partial_volume_pairs": pairs,
            "pv_beta": pv_beta_summary,
            "interior_clamp_labels": clamp_lbls,
            "n_quad": int(n_quad),
            "local_mean_sigma_mm": None if local_mean_sigma_mm is None else float(local_mean_sigma_mm),
            "iterations_run": int(res.iterations_run),
            "max_posterior_delta": float(res.max_posterior_delta),
            "log_posterior_history": list(res.log_posterior_history),
            "n_crease_voxels": int(res.n_crease_voxels),
            "device": str(resolved_dev),
        },
    }
    if local_mean_imgs is not None:
        out_dict["local_mean_images"] = local_mean_imgs
    return out_dict
