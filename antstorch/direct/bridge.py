"""ANTsImage interface for the tensor DiReCT implementation."""

import math
from typing import Sequence

import ants
import numpy as np
import torch

from .._aot import get_aot_op
from ..bspline_flows import ImageDomain
from ..syn.bridge import ants_image_to_tensor, tensor_to_ants_image
from ..syn.core.pipeline import auto_detect_device
from . import _kernels
from .core import direct_cortical_thickness, direct_cortical_thickness_batch


def _foreground_bbox_slices(
    seg_arr: np.ndarray,
    spacing: tuple[float, ...],
    smoothing_sigma: float,
    velocity_smoothing_variance: float,
    thickness_prior: float = 10.0,
    active_labels: tuple[int, ...] = (2, 3),
):
    """Compute a padded tight bounding box around active GM+WM labels ``active_labels``.

    In ``direct_cortical_thickness``, ``active``, velocity, integrated fields, ``hit``,
    ``total``, and ``force`` vanish identically outside ``(gray_label, white_label)``.
    Padding around ``np.isin(seg_arr, active_labels)`` (falling back to ``seg_arr != 0``
    if ``active_labels`` is absent) by both the 4-sigma discrete Gaussian stencil radius
    and the cortical advection horizon ``min(thickness_prior, 12.0) / min_sp`` keeps
    ``warped_white`` and all smoothing stencils interior-identical while excluding
    non-cortical CSF, neck/brainstem, and cerebellar FOV padding.
    """
    if active_labels:
        nz = np.nonzero(np.isin(seg_arr, active_labels))
    else:
        nz = ()
    if len(nz) == 0 or nz[0].size == 0:
        nz = np.nonzero(seg_arr != 0)
        if len(nz) == 0 or nz[0].size == 0:
            return None
    min_sp = max(min(float(s) for s in spacing), 1e-6)
    vel_sigma_vox = math.sqrt(max(float(velocity_smoothing_variance), 0.0))
    grad_sigma_vox = float(smoothing_sigma) / min_sp
    gauss_margin = int(math.ceil(4.0 * max(vel_sigma_vox, grad_sigma_vox, 1.0))) + 4
    advect_vox = min(max(float(thickness_prior), 0.0), 12.0) / min_sp
    advect_margin = int(math.ceil(advect_vox)) + 4
    margin = max(14, gauss_margin, advect_margin)
    slices = []
    cropped_vox = 1
    for d, coords in enumerate(nz):
        lo = max(0, int(coords.min()) - margin)
        hi = min(int(seg_arr.shape[d]), int(coords.max()) + margin + 1)
        slices.append(slice(lo, hi))
        cropped_vox *= (hi - lo)
    if cropped_vox >= int(0.85 * seg_arr.size):
        return ()  # active ROI already fills the volume; run uncropped
    return tuple(slices)


def _subarray_to_tensor(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    """Convert an ITK-order ``(X, Y[, Z])`` numpy subarray into a ``(1, 1, *torch_shape)`` float32 tensor."""
    rev = np.ascontiguousarray(np.transpose(arr, tuple(reversed(range(arr.ndim)))), dtype=np.float32)
    return torch.from_numpy(rev).unsqueeze(0).unsqueeze(0).to(device=device, dtype=torch.float32)


def kelly_kapowski(
    segmentation,
    gray_matter,
    white_matter,
    *,
    iterations: int = 45,
    gradient_step: float = 0.025,
    smoothing_sigma: float = 1.0,
    velocity_smoothing_variance: float = 1.5,
    integration_points: int = 10,
    thickness_prior: float = 10.0,
    optimizer: str = "direct",
    regularizer: str = "gaussian",
    crop_foreground: bool = True,
    convergence_threshold: float | None = None,
    convergence_window: int = 5,
    min_iterations: int = 10,
    device=None,
    verbose: bool = False,
):
    """ANTsImage-compatible DiReCT entry point implemented with PyTorch.

    Agreement with ANTs KellyKapowski is tested, but numerical identity is
    not guaranteed. Gradient construction, reduction order and interpolation
    can differ. See direct/README.md, "Differences from ANTs KellyKapowski",
    for the validation scope, optional variants and MPS CPU fallback behaviour.
    """
    if segmentation.dimension not in (2, 3):
        raise ValueError("kelly_kapowski supports 2-D and 3-D images")
    for name, image in (("gray_matter", gray_matter), ("white_matter", white_matter)):
        if image.dimension != segmentation.dimension or image.shape != segmentation.shape:
            raise ValueError(f"{name} must match the segmentation domain")
    if device is None:
        from ..utilities.device_manager import get_user_default_device
        device = get_user_default_device()
    resolved_device = torch.device(device) if device is not None else auto_detect_device()

    seg_arr = segmentation.view() if hasattr(segmentation, "view") else segmentation.numpy()
    spacing_tup = tuple(float(v) for v in segmentation.spacing)
    origin_tup = tuple(float(v) for v in segmentation.origin)
    identity = tuple(
        tuple(float(i == j) for j in range(segmentation.dimension))
        for i in range(segmentation.dimension)
    )

    bbox_slices = (
        _foreground_bbox_slices(
            seg_arr,
            spacing_tup,
            smoothing_sigma,
            velocity_smoothing_variance,
            thickness_prior=thickness_prior,
        )
        if crop_foreground and regularizer in ("gaussian", "none")
        else ()
    )
    if bbox_slices is None:
        return ants.from_numpy(
            np.zeros(segmentation.shape, dtype=np.float32),
            origin=segmentation.origin,
            spacing=segmentation.spacing,
            direction=segmentation.direction,
        )

    if len(bbox_slices) > 0:
        gray_arr = gray_matter.view() if hasattr(gray_matter, "view") else gray_matter.numpy()
        white_arr = white_matter.view() if hasattr(white_matter, "view") else white_matter.numpy()
        seg = _subarray_to_tensor(seg_arr[bbox_slices], resolved_device)
        gray = _subarray_to_tensor(gray_arr[bbox_slices], resolved_device)
        white = _subarray_to_tensor(white_arr[bbox_slices], resolved_device)
        crop_shape = tuple(int(s.stop - s.start) for s in bbox_slices)
        dir_mat = np.asarray(segmentation.direction, dtype=np.float64)
        start_offset = dir_mat @ (
            np.asarray(spacing_tup, dtype=np.float64)
            * np.asarray([float(s.start) for s in bbox_slices], dtype=np.float64)
        )
        crop_origin = tuple(origin_tup[d] + float(start_offset[d]) for d in range(segmentation.dimension))
        domain = ImageDomain(crop_shape, spacing_tup, crop_origin, identity)
        result = direct_cortical_thickness(
            seg, gray, white, domain,
            iterations=iterations,
            gradient_step=gradient_step,
            smoothing_sigma=smoothing_sigma,
            velocity_smoothing_variance=velocity_smoothing_variance,
            integration_points=integration_points,
            thickness_prior=thickness_prior,
            optimizer=optimizer,
            regularizer=regularizer,
            verbose=verbose,
            full_num_voxels=int(seg_arr.size),
            convergence_threshold=convergence_threshold,
            convergence_window=convergence_window,
            min_iterations=min_iterations,
        )
        crop_thick_xyz = np.transpose(
            result.thickness[0, 0].detach().cpu().numpy(),
            tuple(reversed(range(segmentation.dimension))),
        )
        out_arr = np.zeros(segmentation.shape, dtype=np.float32)
        out_arr[bbox_slices] = crop_thick_xyz
        return ants.from_numpy(
            out_arr,
            origin=segmentation.origin,
            spacing=segmentation.spacing,
            direction=segmentation.direction,
        )

    seg = ants_image_to_tensor(segmentation, resolved_device, normalize=False)
    gray = ants_image_to_tensor(gray_matter, resolved_device, normalize=False)
    white = ants_image_to_tensor(white_matter, resolved_device, normalize=False)
    domain = ImageDomain(
        tuple(int(v) for v in segmentation.shape),
        spacing_tup,
        origin_tup,
        identity,
    )
    result = direct_cortical_thickness(
        seg, gray, white, domain,
        iterations=iterations,
        gradient_step=gradient_step,
        smoothing_sigma=smoothing_sigma,
        velocity_smoothing_variance=velocity_smoothing_variance,
        integration_points=integration_points,
        thickness_prior=thickness_prior,
        optimizer=optimizer,
        regularizer=regularizer,
        verbose=verbose,
        convergence_threshold=convergence_threshold,
        convergence_window=convergence_window,
        min_iterations=min_iterations,
    )
    return tensor_to_ants_image(result.thickness, segmentation)


def kelly_kapowski_batch(
    items: Sequence[tuple[ants.ANTsImage, ants.ANTsImage, ants.ANTsImage]],
    *,
    iterations: int = 45,
    gradient_step: float = 0.025,
    smoothing_sigma: float = 1.0,
    velocity_smoothing_variance: float = 1.5,
    integration_points: int = 10,
    thickness_prior: float = 10.0,
    optimizer: str = "direct",
    regularizer: str = "gaussian",
    crop_foreground: bool = True,
    convergence_threshold: float | None = None,
    convergence_window: int = 5,
    min_iterations: int = 10,
    device=None,
    verbose: bool = False,
) -> list[ants.ANTsImage]:
    """Independent-batch DiReCT cortical/subcortical thickness solver over a sequence of ``(seg, gm, wm)`` triples.

    Each 3-D item is tight-cropped around its active ``(2, 3)`` foreground, zero-padded into a shared
    ``(B, 1, Z_max, Y_max, X_max)`` batch tensor while enforcing each item's exact physical spacing,
    cropped domain bounds ``(nz_b, ny_b, nx_b)``, boundary velocity clamping, fixed-point inversion
    denominator, and GM energy denominator independently (zero cross-structure coupling).
    """
    n_items = len(items)
    if n_items == 0:
        return []

    for idx, triple in enumerate(items):
        if len(triple) != 3:
            raise ValueError(f"items[{idx}] must be a 3-tuple (segmentation, gray_matter, white_matter)")
        segmentation, gray_matter, white_matter = triple
        if segmentation.dimension not in (2, 3):
            raise ValueError("kelly_kapowski_batch supports 2-D and 3-D images")
        for name, image in (("gray_matter", gray_matter), ("white_matter", white_matter)):
            if image.dimension != segmentation.dimension or image.shape != segmentation.shape:
                raise ValueError(f"{name} at items[{idx}] must match the segmentation domain")

    if device is None:
        from ..utilities.device_manager import get_user_default_device

        device = get_user_default_device()
    resolved_device = torch.device(device) if device is not None else auto_detect_device()

    can_batch_3d = (
        _kernels.custom_kernels_enabled()
        and get_aot_op(resolved_device, "direct_advect_batch_3d") is not None
    )

    outputs: list[ants.ANTsImage | None] = [None] * n_items
    active_indices: list[int] = []
    active_bboxes: list[tuple[slice, ...]] = []
    active_segs: list[torch.Tensor] = []
    active_grays: list[torch.Tensor] = []
    active_whites: list[torch.Tensor] = []
    active_domains: list[ImageDomain] = []
    active_full_voxels: list[int | None] = []

    identity_3d = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    do_crop = bool(crop_foreground and regularizer in ("gaussian", "none"))

    for idx, (segmentation, gray_matter, white_matter) in enumerate(items):
        if segmentation.dimension != 3 or not can_batch_3d:
            outputs[idx] = kelly_kapowski(
                segmentation,
                gray_matter,
                white_matter,
                iterations=iterations,
                gradient_step=gradient_step,
                smoothing_sigma=smoothing_sigma,
                velocity_smoothing_variance=velocity_smoothing_variance,
                integration_points=integration_points,
                thickness_prior=thickness_prior,
                optimizer=optimizer,
                regularizer=regularizer,
                crop_foreground=crop_foreground,
                convergence_threshold=convergence_threshold,
                convergence_window=convergence_window,
                min_iterations=min_iterations,
                device=resolved_device,
                verbose=verbose,
            )
            continue

        seg_arr = segmentation.view() if hasattr(segmentation, "view") else segmentation.numpy()
        spacing_tup = tuple(float(v) for v in segmentation.spacing)
        origin_tup = tuple(float(v) for v in segmentation.origin)

        bbox_slices = (
            _foreground_bbox_slices(
                seg_arr,
                spacing_tup,
                smoothing_sigma,
                velocity_smoothing_variance,
                thickness_prior=thickness_prior,
            )
            if do_crop
            else ()
        )
        if bbox_slices is None:
            outputs[idx] = ants.from_numpy(
                np.zeros(segmentation.shape, dtype=np.float32),
                origin=segmentation.origin,
                spacing=segmentation.spacing,
                direction=segmentation.direction,
            )
            continue

        if len(bbox_slices) > 0:
            gray_arr = gray_matter.view() if hasattr(gray_matter, "view") else gray_matter.numpy()
            white_arr = white_matter.view() if hasattr(white_matter, "view") else white_matter.numpy()
            seg_t = _subarray_to_tensor(seg_arr[bbox_slices], resolved_device)
            gray_t = _subarray_to_tensor(gray_arr[bbox_slices], resolved_device)
            white_t = _subarray_to_tensor(white_arr[bbox_slices], resolved_device)
            crop_shape = tuple(int(s.stop - s.start) for s in bbox_slices)
            dir_mat = np.asarray(segmentation.direction, dtype=np.float64)
            start_offset = dir_mat @ (
                np.asarray(spacing_tup, dtype=np.float64)
                * np.asarray([float(s.start) for s in bbox_slices], dtype=np.float64)
            )
            crop_origin = tuple(origin_tup[d] + float(start_offset[d]) for d in range(3))
            dom = ImageDomain(crop_shape, spacing_tup, crop_origin, identity_3d)
            fnv = int(seg_arr.size)
        else:
            seg_t = ants_image_to_tensor(segmentation, resolved_device, normalize=False)
            gray_t = ants_image_to_tensor(gray_matter, resolved_device, normalize=False)
            white_t = ants_image_to_tensor(white_matter, resolved_device, normalize=False)
            dom = ImageDomain(
                tuple(int(v) for v in segmentation.shape),
                spacing_tup,
                origin_tup,
                identity_3d,
            )
            fnv = None

        active_indices.append(idx)
        active_bboxes.append(bbox_slices)
        active_segs.append(seg_t)
        active_grays.append(gray_t)
        active_whites.append(white_t)
        active_domains.append(dom)
        active_full_voxels.append(fnv)

    if active_indices:
        b_act = len(active_indices)
        vox_counts = [int(t.numel()) for t in active_segs]
        order = sorted(range(b_act), key=lambda k: (vox_counts[k], k))
        pad_ceiling = 1.75 if resolved_device.type in ("mps", "cuda") else 1.35
        buckets: list[list[int]] = []
        for k in order:
            if not buckets:
                buckets.append([k])
                continue
            cand = buckets[-1] + [k]
            z_m = max(int(active_segs[j].shape[2]) for j in cand)
            y_m = max(int(active_segs[j].shape[3]) for j in cand)
            x_m = max(int(active_segs[j].shape[4]) for j in cand)
            sum_v = sum(vox_counts[j] for j in cand)
            if len(cand) * z_m * y_m * x_m <= int(pad_ceiling * sum_v):
                buckets[-1].append(k)
            else:
                buckets.append([k])

        for bucket in buckets:
            if len(bucket) == 1:
                b0 = bucket[0]
                single_res = direct_cortical_thickness(
                    active_segs[b0],
                    active_grays[b0],
                    active_whites[b0],
                    active_domains[b0],
                    iterations=iterations,
                    gradient_step=gradient_step,
                    smoothing_sigma=smoothing_sigma,
                    velocity_smoothing_variance=velocity_smoothing_variance,
                    integration_points=integration_points,
                    thickness_prior=thickness_prior,
                    optimizer=optimizer,
                    regularizer=regularizer,
                    verbose=verbose,
                    full_num_voxels=active_full_voxels[b0],
                    convergence_threshold=convergence_threshold,
                    convergence_window=convergence_window,
                    min_iterations=min_iterations,
                )
                bucket_results = [single_res]
            else:
                b_sub = len(bucket)
                z_max = max(int(active_segs[j].shape[2]) for j in bucket)
                y_max = max(int(active_segs[j].shape[3]) for j in bucket)
                x_max = max(int(active_segs[j].shape[4]) for j in bucket)
                seg_batch = torch.zeros((b_sub, 1, z_max, y_max, x_max), dtype=torch.float32, device=resolved_device)
                gray_batch = torch.zeros_like(seg_batch)
                white_batch = torch.zeros_like(seg_batch)
                for s_i, b_idx in enumerate(bucket):
                    _, _, nz_b, ny_b, nx_b = (int(s) for s in active_segs[b_idx].shape)
                    seg_batch[s_i, :, :nz_b, :ny_b, :nx_b].copy_(active_segs[b_idx][0])
                    gray_batch[s_i, :, :nz_b, :ny_b, :nx_b].copy_(active_grays[b_idx][0])
                    white_batch[s_i, :, :nz_b, :ny_b, :nx_b].copy_(active_whites[b_idx][0])
                bucket_results = direct_cortical_thickness_batch(
                    seg_batch,
                    gray_batch,
                    white_batch,
                    [active_domains[j] for j in bucket],
                    iterations=iterations,
                    gradient_step=gradient_step,
                    smoothing_sigma=smoothing_sigma,
                    velocity_smoothing_variance=velocity_smoothing_variance,
                    integration_points=integration_points,
                    thickness_prior=thickness_prior,
                    optimizer=optimizer,
                    regularizer=regularizer,
                    verbose=verbose,
                    full_num_voxels=[active_full_voxels[j] for j in bucket],
                    convergence_threshold=convergence_threshold,
                    convergence_window=convergence_window,
                    min_iterations=min_iterations,
                )

            for s_i, b_idx in enumerate(bucket):
                item_idx = active_indices[b_idx]
                segmentation = items[item_idx][0]
                bbox_slices = active_bboxes[b_idx]
                res_thick = bucket_results[s_i].thickness
                if len(bbox_slices) > 0:
                    crop_thick_xyz = np.transpose(
                        res_thick[0, 0].detach().cpu().numpy(),
                        (2, 1, 0),
                    )
                    out_arr = np.zeros(segmentation.shape, dtype=np.float32)
                    out_arr[bbox_slices] = crop_thick_xyz
                    outputs[item_idx] = ants.from_numpy(
                        out_arr,
                        origin=segmentation.origin,
                        spacing=segmentation.spacing,
                        direction=segmentation.direction,
                    )
                else:
                    outputs[item_idx] = tensor_to_ants_image(res_thick, segmentation)

    return [img for img in outputs if img is not None]
