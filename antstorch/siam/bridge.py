"""Thin SIAM -> Socrates brain-mask and 6-tissue prior bridge (`siam_brain_and_priors`).

Maps SIAM v0.3 18-class whole-head posteriors onto a dura/vessel/skull-stripped
intracranial ``brain_mask`` and 6 normalized Atropos/Socrates tissue priors
``[CSF, GM, WM, DeepGM, BrainStem, CerebellarGM]``, routing WMH/T1-hypointensity
anomalies (label ``17``) into inner-WM support and routing residual boundary
meningeal/background probability into exterior CSF (class ``1``) for unbiased
outer pial ``(CSF, GM)`` partial-volume quadrature in ``antstorch.atropos_socrates``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import ants
import numpy as np
from scipy import ndimage
import torch


_NUM_SIAM_CLASSES = 18


def _validate_3d_scalar_ants_image(img: Any, name: str) -> ants.ANTsImage:
    if not isinstance(img, ants.ANTsImage) or img.dimension != 3 or img.has_components:
        raise ValueError(f"{name} must be a 3-D scalar ANTsImage.")
    return img


def _same_physical_grid(a: ants.ANTsImage, b: ants.ANTsImage) -> bool:
    return tuple(int(s) for s in a.shape) == tuple(int(s) for s in b.shape) and bool(
        ants.image_physical_space_consistency(a, b)
    )


def _largest_connected_brain_mask(
    intracranial_prob: np.ndarray,
    meningeal_ext: np.ndarray,
    dura_threshold: float,
) -> np.ndarray:
    """Largest 3-D connected component with internal holes filled and dura/vessels carved out."""
    not_meningeal = meningeal_ext <= float(dura_threshold)
    raw_mask = (intracranial_prob > 0.50) & not_meningeal
    if not np.any(raw_mask):
        return np.zeros(intracranial_prob.shape, dtype=np.float32)

    struct_6 = ndimage.generate_binary_structure(rank=3, connectivity=1)
    labeled, num_features = ndimage.label(raw_mask, structure=struct_6)
    if num_features <= 0:
        return np.zeros(intracranial_prob.shape, dtype=np.float32)
    if num_features == 1:
        lcc = labeled == 1
    else:
        counts = np.bincount(labeled.ravel())
        counts[0] = 0
        lcc = labeled == int(np.argmax(counts))

    # Fill internal ventricular / WMH cavities while keeping dura, vessels, sinuses,
    # tentorium, skull, and head (meningeal_ext > dura_threshold) strictly carved out.
    filled = ndimage.binary_fill_holes(lcc)
    carved = filled & not_meningeal
    if not np.array_equal(carved, filled):
        labeled_c, num_c = ndimage.label(carved, structure=struct_6)
        if num_c > 1:
            counts_c = np.bincount(labeled_c.ravel())
            counts_c[0] = 0
            carved = labeled_c == int(np.argmax(counts_c))
    return carved.astype(np.float32)


def siam_brain_and_priors(
    image,
    siam_result: dict[str, Any] | None = None,
    *,
    target_image=None,
    brain_stem_prior=None,
    dura_threshold: float = 0.50,
    anomaly_to_wm: bool = True,
    fast: bool = True,
    model: str = "v0.3",
    device: str | torch.device | None = None,
    verbose: bool = False,
    **siam_kwargs,
) -> dict[str, Any]:
    """Derive a dura/vessel-stripped ``brain_mask`` and 6 Socrates tissue priors from SIAM.

    Parameters
    ----------
    image : ANTsImage
        Input 3-D scalar head image passed to ``siam_labeling`` when ``siam_result is None``.
    siam_result : dict or None
        Optional precomputed ``siam_labeling(..., return_probability_images=True)`` output.
    target_image : ANTsImage or None
        Optional target physical grid (e.g. N4/denoised brain volume). If its shape or
        physical space differs from ``image``, probability maps (``linear``) and
        ``segmentation_image`` (``genericLabel``) are resampled onto ``target_image``.
    brain_stem_prior : ANTsImage or None
        Optional class-5 brain-stem spatial prior ``ANTsImage`` (resampled onto the output
        grid if needed). When ``None``, returns an all-zero class-5 prior compatible with
        ``antstorch.atropos_socrates``.
    dura_threshold : float
        Maximum allowed ``p[Dura] + p[vascular] + p[Skull] + p[Head]`` posterior inside
        ``brain_mask`` (default ``0.50``).
    anomaly_to_wm : bool
        When ``True`` (default), adds ``p[Anomalies]`` (label ``17``, WMH / T1 hypointensities)
        into white-matter prior ``priors[2]`` so lesions stay anchored to inner-WM support
        rather than contaminating cortical GM.
    fast : bool
        Passed to ``siam_labeling`` when ``siam_result is None`` (default ``True``).
    model : {"v0.3"}
        SIAM model identifier passed to ``siam_labeling`` when ``siam_result is None``.
    device : str, torch.device or None
        Inference device passed to ``siam_labeling`` when ``siam_result is None``.
    verbose : bool
        Verbosity flag passed to ``siam_labeling``.
    **siam_kwargs
        Additional keyword arguments forwarded to ``siam_labeling`` (e.g. ``model_folder``,
        ``number_of_folds``, ``tile_step_size``, ``voxel_size``).

    Returns
    -------
    dict
        ``brain_mask`` (``{0, 1}`` float32 ``ANTsImage``), ``priors`` (6 normalized
        ``ANTsImage`` priors ``[CSF, GM, WM, DeepGM, BrainStem, CerebellarGM]``),
        ``segmentation_image``, ``dura_vessel_probability`` (``p[13] + p[14]``),
        ``anomaly_probability`` (``p[17]``), and ``siam_result``.
    """
    src_img = _validate_3d_scalar_ants_image(image, "image")
    ref_grid = src_img if target_image is None else _validate_3d_scalar_ants_image(target_image, "target_image")
    if brain_stem_prior is not None:
        _validate_3d_scalar_ants_image(brain_stem_prior, "brain_stem_prior")

    if isinstance(dura_threshold, bool) or not isinstance(dura_threshold, (int, float, np.number)):
        raise ValueError("dura_threshold must be a finite float in [0.0, 1.0].")
    dura_thresh = float(dura_threshold)
    if not np.isfinite(dura_thresh) or dura_thresh < 0.0 or dura_thresh > 1.0:
        raise ValueError(f"dura_threshold must lie in [0.0, 1.0], got {dura_threshold!r}.")
    if not isinstance(anomaly_to_wm, bool):
        raise ValueError("anomaly_to_wm must be a boolean.")
    if not isinstance(fast, bool):
        raise ValueError("fast must be a boolean.")

    if siam_result is None:
        from ..utilities.siam_labeling import siam_labeling

        if siam_kwargs.get("return_probability_images") is False:
            raise ValueError("siam_brain_and_priors requires return_probability_images=True.")
        if siam_kwargs.get("probability_labels") is not None:
            raise ValueError("siam_brain_and_priors requires full 18-class probability_images.")
        fwd_kwargs = dict(siam_kwargs)
        fwd_kwargs.pop("return_probability_images", None)
        fwd_kwargs.pop("probability_labels", None)
        resolved_siam = siam_labeling(
            src_img,
            return_probability_images=True,
            fast=fast,
            model=model,
            device=device,
            verbose=verbose,
            **fwd_kwargs,
        )
    else:
        if not isinstance(siam_result, Mapping):
            raise ValueError("siam_result must be a dictionary returned by siam_labeling.")
        if "probability_images" not in siam_result or siam_result["probability_images"] is None:
            raise ValueError(
                "siam_result is missing 'probability_images'; run siam_labeling(..., return_probability_images=True)."
            )
        if "segmentation_image" not in siam_result or siam_result["segmentation_image"] is None:
            raise ValueError("siam_result is missing 'segmentation_image'.")
        resolved_siam = dict(siam_result)

    seg_img = _validate_3d_scalar_ants_image(resolved_siam["segmentation_image"], "segmentation_image")
    prob_imgs = list(resolved_siam["probability_images"])
    if len(prob_imgs) != _NUM_SIAM_CLASSES:
        raise ValueError(
            f"Expected {_NUM_SIAM_CLASSES} SIAM probability_images, got {len(prob_imgs)}."
        )
    for idx, p_img in enumerate(prob_imgs):
        _validate_3d_scalar_ants_image(p_img, f"probability_images[{idx}]")
        if not _same_physical_grid(seg_img, p_img):
            raise ValueError(
                f"probability_images[{idx}] physical space or shape does not match segmentation_image."
            )

    if not _same_physical_grid(seg_img, ref_grid):
        seg_on_ref = ants.resample_image_to_target(seg_img, ref_grid, interp_type="genericLabel")
        prob_arrays = np.stack(
            [
                np.clip(
                    ants.resample_image_to_target(p_img, ref_grid, interp_type="linear")
                    .numpy()
                    .astype(np.float32, copy=False),
                    0.0,
                    1.0,
                )
                for p_img in prob_imgs
            ],
            axis=0,
        )
        prob_denom = np.maximum(prob_arrays.sum(axis=0, keepdims=True), 1e-6)
        prob_arrays = prob_arrays / prob_denom
    else:
        seg_on_ref = seg_img
        prob_arrays = np.stack(
            [np.clip(p_img.numpy().astype(np.float32, copy=False), 0.0, 1.0) for p_img in prob_imgs],
            axis=0,
        )

    dura_vessel = prob_arrays[13] + prob_arrays[14]
    meningeal_ext = dura_vessel + prob_arrays[15] + prob_arrays[16]
    deep_gm = prob_arrays[6:13].sum(axis=0)
    anomaly = prob_arrays[17]
    intracranial_prob = (
        prob_arrays[1]
        + prob_arrays[2]
        + prob_arrays[3]
        + prob_arrays[4]
        + prob_arrays[5]
        + deep_gm
        + anomaly
    )

    brain_mask_np = _largest_connected_brain_mask(
        intracranial_prob=intracranial_prob,
        meningeal_ext=meningeal_ext,
        dura_threshold=dura_thresh,
    )

    p_csf = prob_arrays[3] + prob_arrays[4] + prob_arrays[0] + meningeal_ext
    p_gm = prob_arrays[1]
    p_wm = prob_arrays[2] + anomaly if anomaly_to_wm else prob_arrays[2].copy()
    p_deep_gm = deep_gm
    if brain_stem_prior is None:
        p_brain_stem = np.zeros(ref_grid.shape, dtype=np.float32)
    else:
        bs_img = (
            brain_stem_prior
            if _same_physical_grid(brain_stem_prior, ref_grid)
            else ants.resample_image_to_target(brain_stem_prior, ref_grid, interp_type="linear")
        )
        p_brain_stem = np.clip(bs_img.numpy().astype(np.float32, copy=False), 0.0, 1.0)
    p_cerebellar_gm = prob_arrays[5]

    raw_priors = np.stack(
        [p_csf, p_gm, p_wm, p_deep_gm, p_brain_stem, p_cerebellar_gm],
        axis=0,
    )
    raw_priors = np.clip(raw_priors, 0.0, None)
    prior_sum = raw_priors.sum(axis=0, keepdims=True)
    zero_voxels = prior_sum[0] <= 1e-6
    if np.any(zero_voxels):
        raw_priors[0, zero_voxels] = 1.0
        prior_sum = raw_priors.sum(axis=0, keepdims=True)
    norm_priors = (raw_priors / np.maximum(prior_sum, 1e-6)).astype(np.float32, copy=False)

    brain_mask_img = ants.from_numpy_like(brain_mask_np, ref_grid)
    prior_imgs = [ants.from_numpy_like(norm_priors[k], ref_grid) for k in range(6)]
    dura_vessel_img = ants.from_numpy_like(np.clip(dura_vessel, 0.0, 1.0).astype(np.float32), ref_grid)
    anomaly_img = ants.from_numpy_like(np.clip(anomaly, 0.0, 1.0).astype(np.float32), ref_grid)

    return {
        "brain_mask": brain_mask_img,
        "priors": prior_imgs,
        "segmentation_image": seg_on_ref,
        "dura_vessel_probability": dura_vessel_img,
        "anomaly_probability": anomaly_img,
        "siam_result": resolved_siam,
    }


__all__ = ["siam_brain_and_priors"]
