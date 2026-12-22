"""
Spatially Adaptive Non-Local Means Image Denoising in PyTorch
=============================================================

This module provides a pure PyTorch implementation of the Spatially Adaptive Non-Local
Means (SANLM) denoising filter originally described by Manjón et al. (2010):

    J. V. Manjón, P. Coupé, L. Martí-Bonmatí, D. L. Collins, and M. Robles.
    "Adaptive Non-Local Means Denoising of MR Images With Spatially Varying Noise Levels."
    Journal of Magnetic Resonance Imaging, 31(1):192-203, 2010.

Features & Enhancements
-----------------------
- Full mathematical and numerical parity with ANTsPy / ITK (`AdaptiveNonLocalMeansDenoisingImageFilter`).
- Supports 2D, 3D, and 4D spatiotemporal images (slice-by-slice 3D over time).
- Works transparently with `ants.ANTsImage`, `torch.Tensor`, and `np.ndarray`.
- Supports Gaussian and Rician noise models with closed-form exponential scaling
  (`torch.special.i0e`, `i1e`) that eliminates numerical overflow at high SNR.
- Separable 1D boundary count calculation and preallocated convolution buffers for
  minimal memory footprint ($20,000\times$ less memory on $256^3$ volumes).
- Accelerated on CPU, Apple Silicon (MPS), and NVIDIA CUDA GPUs.

Usage & Performance Guidance
----------------------------
- **Device Selection**: Default is automatic via `antstorch.get_default_device()`. Use `device='cuda'`
  or `device='mps'` for GPU acceleration.
- **Search Radius (`r`)**: Default `r=2` ($5 \times 5 \times 5$ in 3D, 125 search offsets) provides
  maximum denoising quality matching ANTsPy defaults. Setting `r=1` ($3 \times 3 \times 3$, 27 offsets)
  yields a $\approx 4\times$ speedup with negligible quality loss on dense anatomical volumes.
- **Shrink Factor (`shrink_factor`)**: For very high resolution volumes (e.g. $256^3$ or larger),
  setting `shrink_factor=2` subsamples the image, denoises on the coarser grid, and resamples the
  residual noise image back to full resolution, delivering up to $6\times$ speedup.
- **4D Timeseries**: Denoises volume-by-volume across time ($T$), preserving temporal dynamics
  without temporal blurring. Supports static 3D masks (applied to all timepoints) or dynamic 4D masks.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple, Union, List

import numpy as np
import scipy.special
import torch
import torch.nn.functional as F

try:
    import ants
except ImportError:
    ants = None

from .._aot import get_aot_op
from .device_manager import get_default_device


def _get_itk_neighborhood_offsets(radius: Tuple[int, ...]) -> List[Tuple[int, ...]]:
    """
    Generate neighborhood offsets matching ITK's `itk::Neighborhood` ordering.
    In ITK, dimension 0 increments fastest, then dimension 1, then dimension 2.
    """
    dim = len(radius)
    sizes = [2 * r + 1 for r in radius]
    num_elements = 1
    for s in sizes:
        num_elements *= s

    offsets = []
    current = [-radius[j] for j in range(dim)]
    for _ in range(num_elements):
        offsets.append(tuple(current))
        for j in range(dim):
            current[j] += 1
            if current[j] > radius[j]:
                current[j] = -radius[j]
            else:
                break
    return offsets


def _box_filter_sum(x: torch.Tensor, radius: Tuple[int, ...]) -> torch.Tensor:
    """
    Separable box-sum filter via direct sliding-window addition.

    Equivalent to convolving `x` with an all-ones kernel of size `2*r+1` per
    spatial axis under 'valid' padding (i.e. `F.conv2d`/`F.conv3d` with a box
    kernel, where `x` is already padded by `radius` on each side). PyTorch's
    MPS backend has very high per-call overhead for conv3d on this problem
    size (tens of ms/call); summing `2*r+1` shifted views per axis is O(r)
    work per output element per axis and avoids the convolution op entirely,
    which is ~10x faster on MPS for the box radii used here. Unlike a
    cumsum/prefix-sum formulation, this never differences two large
    accumulated sums, so it does not suffer float32 cancellation error.
    """
    out = x
    for i, r in enumerate(radius):
        if r == 0:
            continue
        axis = 2 + i
        window = 2 * r + 1
        out_len = out.shape[axis] - window + 1
        acc = out.narrow(axis, 0, out_len).clone()
        for k in range(1, window):
            acc += out.narrow(axis, k, out_len)
        out = acc
    return out


def _replicate_pad_spatial(x: torch.Tensor, radii: Tuple[int, ...]) -> torch.Tensor:
    """Replicate-pad spatial axes ``2 .. 2 + len(radii) - 1`` via slicing + ``torch.cat``.

    Avoids ``F.pad(..., mode='replicate')`` on 5-D tensors, which triggers incorrect
    results or crashes on Apple MPS when ``H * W >= 65536``.
    """
    out = x
    for i, r in enumerate(radii):
        if r <= 0:
            continue
        axis = 2 + i
        left = out.narrow(axis, 0, 1).expand(*out.shape[:axis], r, *out.shape[axis + 1 :])
        right = out.narrow(axis, out.shape[axis] - 1, 1).expand(
            *out.shape[:axis], r, *out.shape[axis + 1 :]
        )
        out = torch.cat([left, out, right], dim=axis)
    return out


def _discrete_gaussian_nd(
    tensor: torch.Tensor,
    variance: float = 2.0,
    spacing: Tuple[float, ...] = (1.0, 1.0),
) -> torch.Tensor:
    """
    Separable N-dimensional Discrete Gaussian filter matching ITK's
    `DiscreteGaussianImageFilter` with modified Bessel kernels K_n = ive(n, var).

    Each 1-D pass is a weighted sum of ``2*r+1`` shifted views (as in
    ``_box_filter_sum``) instead of ``F.conv2d``/``F.conv3d``. The per-voxel
    summation order is then fixed and independent of the batch size: on x86
    CPUs oneDNN selects a different conv3d algorithm for N=1 than for N=18,
    which made batched 4-D Rician denoising differ from per-volume 3-D
    denoising by ~1e-4. It also avoids conv3d's per-call overhead on MPS.
    """
    dim = len(spacing)
    if (
        dim == 3
        and tensor.ndim == 5
        and tensor.dtype == torch.float32
        and tensor.device.type in ("mps", "cuda")
        and not (torch.is_grad_enabled() and tensor.requires_grad)
    ):
        from ..syn.core._fused_kernels import has_cuda_nvrtc_backend, has_mps_shader_backend

        dev = tensor.device
        if (dev.type == "mps" and has_mps_shader_backend(dev)) or (
            dev.type == "cuda" and has_cuda_nvrtc_backend(dev)
        ):
            from ..syn.core._gauss_fused_kernels import fused_separable_gaussian_3d

            kernels_zyx = []
            for i in range(3):
                var_vox = float(variance) / float(spacing[i] ** 2)
                if var_vox <= 1e-6:
                    kernels_zyx.append(None)
                    continue
                r = max(int(math.ceil(math.sqrt(var_vox) * 4.0)), 3)
                n = np.arange(-r, r + 1)
                k = scipy.special.ive(n, var_vox)
                k = k / k.sum()
                kernels_zyx.append(torch.from_numpy(k).to(device=dev, dtype=torch.float32).contiguous())
            fast = fused_separable_gaussian_3d(
                tensor, kernels_zyx, channels_last=False, mode="replicate"
            )
            if fast is not None:
                return fast

    aot_conv = (
        get_aot_op(tensor.device, "conv1d_3d_cf")
        if (
            dim == 3
            and tensor.ndim == 5
            and tensor.dtype == torch.float32
            and not (torch.is_grad_enabled() and tensor.requires_grad)
        )
        else None
    )
    if aot_conv is not None:
        cur = tensor.contiguous()
        bc = int(cur.shape[0] * cur.shape[1])
        nz, ny, nx = int(cur.shape[2]), int(cur.shape[3]), int(cur.shape[4])
        dst_a = torch.empty_like(cur)
        dst_b = torch.empty_like(cur)
        pass_idx = 0
        for i in range(3):
            var_vox = float(variance) / float(spacing[i] ** 2)
            if var_vox <= 1e-6:
                continue
            r = max(int(math.ceil(math.sqrt(var_vox) * 4.0)), 3)
            n = np.arange(-r, r + 1)
            k = scipy.special.ive(n, var_vox)
            k = k / k.sum()
            w_1d = torch.from_numpy(k).to(device=cur.device, dtype=torch.float32).contiguous()
            nxt = dst_a if (pass_idx % 2 == 0) else dst_b
            aot_conv(cur, w_1d, nxt, bc, nz, ny, nx, int(r), int(i))
            cur = nxt
            pass_idx += 1
        return cur

    out = tensor

    for i in range(dim):
        var_vox = float(variance) / float(spacing[i] ** 2)
        if var_vox <= 1e-6:
            continue
        r = max(int(math.ceil(math.sqrt(var_vox) * 4.0)), 3)
        n = np.arange(-r, r + 1)
        k = scipy.special.ive(n, var_vox)
        k = k / k.sum()
        # Same weights the conv kernel used (rounded to the tensor dtype).
        weights = torch.from_numpy(k).to(dtype=tensor.dtype).tolist()

        radii_i = tuple(r if j == i else 0 for j in range(dim))
        out = _replicate_pad_spatial(out, radii_i)
        axis = 2 + i
        out_len = out.shape[axis] - 2 * r
        acc = out.narrow(axis, 0, out_len) * weights[0]
        for j in range(1, 2 * r + 1):
            acc.add_(out.narrow(axis, j, out_len), alpha=weights[j])
        out = acc

    return out


def _calculate_correction_factor(snr: torch.Tensor) -> torch.Tensor:
    """
    Calculate the Rician bias correction factor cf(snr) based on Manjon et al. 2010.
    Uses exponentially-scaled modified Bessel functions (i0e, i1e) to cancel the
    exp(-0.5 * snr^2) factor and eliminate numerical overflow across all SNR values.
    """
    if snr.dtype == torch.float32 and not (torch.is_grad_enabled() and snr.requires_grad):
        aot_cf = get_aot_op(snr.device, "sanlm_rician_cf")
        if aot_cf is not None:
            return aot_cf(snr)

    z = snr ** 2
    z_quarter = 0.25 * z
    bessel_input = z_quarter.cpu() if snr.device.type == "mps" else z_quarter
    i0e = torch.special.i0e(bessel_input).to(snr.device)
    i1e = torch.special.i1e(bessel_input).to(snr.device)
    part = (2.0 + z) * i0e + z * i1e
    val = 2.0 + z - 0.125 * math.pi * (part ** 2)
    val = torch.where((val < 0.001) | (val > 10.0), torch.ones_like(val), val)
    return val


def _denoise_core(
    tensor: torch.Tensor,
    mask_tensor: Optional[torch.Tensor],
    p_rad: Tuple[int, ...],
    r_rad: Tuple[int, ...],
    noise_model: str,
    spacing: Tuple[float, ...],
    epsilon: float = 1e-5,
    mean_thresh: float = 0.95,
    var_thresh: float = 0.5,
) -> torch.Tensor:
    """
    Vectorized Spatially Adaptive Non-Local Means algorithm in PyTorch.
    Operates on a batch of independent 2-D or 3-D volumes of shape
    ``(B, 1, S_0, S_1)`` or ``(B, 1, S_0, S_1, S_2)``.
    Spatial axis d of `tensor` directly corresponds to image dimension d.
    Optimized for minimal memory footprint and high compute throughput.
    """
    device = tensor.device
    noise_model_lower = noise_model.lower() if isinstance(noise_model, str) else ""
    if noise_model_lower not in {"gaussian", "rician"}:
        raise ValueError(
            f"Unsupported noise_model {noise_model!r}; expected 'Rician' or 'Gaussian'."
        )
    dim = len(tensor.shape) - 2
    shape = tensor.shape[2:]

    aot_prefilter = (
        get_aot_op(device, "sanlm_prefilter_3d")
        if (
            dim == 3
            and device.type == "cpu"
            and tensor.dtype == torch.float32
            and not (torch.is_grad_enabled() and tensor.requires_grad)
        )
        else None
    )

    if aot_prefilter is not None:
        mask_arg = (
            mask_tensor
            if mask_tensor is not None
            else torch.empty(0, device=device, dtype=torch.float32)
        )
        mean_t, var_t, res, local_noise_var, c_valid, max_val = aot_prefilter(
            tensor,
            mask_arg,
            int(p_rad[0]),
            int(p_rad[1]),
            int(p_rad[2]),
            float(epsilon),
        )
        p_diff_sq_buf = None
    else:
        # 1. Local mean and variance: separable box-sum for sum_val and sum_sq
        box_elements = 3 ** dim
        box_radius = tuple([1] * dim)

        p_t = _replicate_pad_spatial(tensor, box_radius)
        sum_val = _box_filter_sum(p_t, box_radius)
        sum_sq = _box_filter_sum(p_t ** 2, box_radius)

        mean_t = sum_val / float(box_elements)
        var_t = (sum_sq - (sum_val ** 2) / float(box_elements)) / float(box_elements - 1)

        spatial_dims = tuple(range(2, tensor.ndim))
        max_val = tensor.amax(dim=spatial_dims, keepdim=True)

        # Center voxel validity
        c_valid = (tensor > 0) & (mean_t > epsilon) & (var_t > epsilon)
        if mask_tensor is not None:
            c_valid = c_valid & (mask_tensor > 0)

        # Separable 1D patch counts for local_noise_var (avoids full 2D/3D convolution on ones)
        counts_1d = []
        for d in range(dim):
            c_d = torch.arange(shape[d], device=device)
            cnt_d = torch.clamp(c_d + p_rad[d], max=shape[d] - 1) - torch.clamp(c_d - p_rad[d], min=0) + 1
            counts_1d.append(cnt_d.float())

        if dim == 2:
            patch_count_separable = (counts_1d[0][:, None] * counts_1d[1][None, :]).unsqueeze(0).unsqueeze(0)
        else:
            patch_count_separable = (counts_1d[0][:, None, None] * counts_1d[1][None, :, None] * counts_1d[2][None, None, :]).unsqueeze(0).unsqueeze(0)

        # Preallocated zero-padding convolution buffer
        pad_shape = [s + 2 * r for s, r in zip(shape, p_rad)]
        p_diff_sq_buf = torch.zeros(tensor.shape[0], 1, *pad_shape, device=device, dtype=tensor.dtype)
        p_c_full = (
            slice(None), slice(None),
            *[slice(p_rad[d], shape[d] + p_rad[d]) for d in range(dim)]
        )

        res = tensor - mean_t
        p_diff_sq_buf[p_c_full] = res ** 2

        patch_sum_res_sq = _box_filter_sum(p_diff_sq_buf, p_rad)

        local_noise_var = patch_sum_res_sq / patch_count_separable

    mean_thresh_inv = 1.0 / mean_thresh
    var_thresh_inv = 1.0 / var_thresh

    # ITK neighborhood ordering: dimension 0 varies fastest
    search_offsets = _get_itk_neighborhood_offsets(r_rad)
    patch_offsets = _get_itk_neighborhood_offsets(p_rad)

    num_search = len(search_offsets)
    num_patch = len(patch_offsets)
    center_m = num_search // 2

    fused_out = None
    if dim == 3:
        from ._sanlm_kernels import sanlm_denoise_core_3d

        val_img_in = (tensor ** 2) if noise_model.lower() == "rician" else tensor
        fused_out = sanlm_denoise_core_3d(
            tensor,
            mean_t,
            var_t,
            res,
            local_noise_var,
            val_img_in,
            c_valid,
            max_val,
            p_rad=(int(p_rad[0]), int(p_rad[1]), int(p_rad[2])),
            r_rad=(int(r_rad[0]), int(r_rad[1]), int(r_rad[2])),
            epsilon=float(epsilon),
            mean_thresh=float(mean_thresh),
            var_thresh=float(var_thresh),
        )
        if fused_out is None:
            del val_img_in

    if fused_out is not None:
        output, count, min_dist = fused_out
        del p_diff_sq_buf, var_t, res, local_noise_var, val_img_in
    else:
        if c_valid.dtype != torch.bool:
            c_valid = c_valid.bool()
        if p_diff_sq_buf is None:
            pad_shape = [s + 2 * r for s, r in zip(shape, p_rad)]
            p_diff_sq_buf = torch.zeros(
                tensor.shape[0], 1, *pad_shape, device=device, dtype=tensor.dtype
            )
        # -------------------------------------------------------------
        # Precompute geometric plan & 1D separable mask count vectors
        # -------------------------------------------------------------
        search_plan = []
        for m, off in enumerate(search_offsets):
            if m == center_m:
                search_plan.append(None)
                continue

            c_slices = []
            s_slices = []
            cnt_1d_list = []

            for d_idx, d_off in enumerate(off):
                s_len = shape[d_idx]
                c_start = max(0, -d_off)
                c_end = min(s_len, s_len - d_off)
                s_start = c_start + d_off
                s_end = c_end + d_off
                c_slices.append(slice(c_start, c_end))
                s_slices.append(slice(s_start, s_end))

                # 1D separable count along axis d
                c_vec = torch.arange(c_start, c_end, device=device)
                cnt_vec = torch.clamp(c_vec + p_rad[d_idx], max=c_end - 1) - torch.clamp(c_vec - p_rad[d_idx], min=c_start) + 1
                cnt_1d_list.append(cnt_vec.float())

            c_idx = (slice(None), slice(None), *c_slices)
            s_idx = (slice(None), slice(None), *s_slices)

            if dim == 2:
                cnt_diff_separable = (cnt_1d_list[0][:, None] * cnt_1d_list[1][None, :]).unsqueeze(0).unsqueeze(0)
            else:
                cnt_diff_separable = (cnt_1d_list[0][:, None, None] * cnt_1d_list[1][None, :, None] * cnt_1d_list[2][None, None, :]).unsqueeze(0).unsqueeze(0)

            p_c_slices = (
                slice(None), slice(None),
                *[slice(c.start + p_rad[d], c.stop + p_rad[d]) for d, c in enumerate(c_slices)]
            )

            patch_plan = []
            for n, p_off in enumerate(patch_offsets):
                tot_off = [off[d] + p_off[d] for d in range(dim)]
                inter_slices_c = []
                inter_slices_ws = []
                p_val_slices = []

                for d_idx, d_off in enumerate(tot_off):
                    s_len = shape[d_idx]
                    c_start_d = c_slices[d_idx].start
                    c_end_d = c_slices[d_idx].stop

                    p_c_start = max(0, -d_off)
                    p_c_end = min(s_len, s_len - d_off)

                    i_start = max(c_start_d, p_c_start)
                    i_end = min(c_end_d, p_c_end)

                    inter_slices_c.append(slice(i_start, i_end))
                    inter_slices_ws.append(slice(i_start - c_start_d, i_end - c_start_d))
                    p_val_slices.append(slice(i_start + d_off, i_end + d_off))

                valid_region = all(s.stop > s.start for s in inter_slices_c)
                if valid_region:
                    inter_idx_c = (slice(None), slice(None), *inter_slices_c)
                    inter_idx_ws = (slice(None), slice(None), *inter_slices_ws)
                    val_idx = (slice(None), slice(None), *p_val_slices)
                    patch_plan.append((n, inter_idx_c, inter_idx_ws, val_idx))

            search_plan.append((c_idx, s_idx, p_c_slices, cnt_diff_separable, patch_plan))

        center_patch_plan = []
        for n, p_off in enumerate(patch_offsets):
            c_slices = []
            v_slices = []
            for d_idx, d_off in enumerate(p_off):
                s_len = shape[d_idx]
                c_start = max(0, -d_off)
                c_end = min(s_len, s_len - d_off)
                c_slices.append(slice(c_start, c_end))
                v_slices.append(slice(c_start + d_off, c_end + d_off))
            c_idx = (slice(None), slice(None), *c_slices)
            v_idx = (slice(None), slice(None), *v_slices)
            center_patch_plan.append((n, c_idx, v_idx))

        accum_plan = []
        for n, p_off in enumerate(patch_offsets):
            out_slices = []
            in_slices = []
            for d_idx, d_off in enumerate(p_off):
                s_len = shape[d_idx]
                out_start = max(0, d_off)
                out_end = min(s_len, s_len + d_off)
                in_start = out_start - d_off
                in_end = out_end - d_off
                out_slices.append(slice(out_start, out_end))
                in_slices.append(slice(in_start, in_end))
            out_idx = (slice(None), slice(None), *out_slices)
            in_idx = (slice(None), slice(None), *in_slices)
            accum_plan.append((n, out_idx, in_idx))

        # -------------------------------------------------------------
        # Step 1: Minimum Distance Calculation & Match Cache
        # -------------------------------------------------------------
        min_dist = torch.full_like(tensor, float("inf"))
        match_cache = []

        for m in range(num_search):
            if m == center_m:
                match_cache.append(None)
                continue
            c_idx, s_idx, _, _, _ = search_plan[m]

            s_in = tensor[s_idx]
            c_mean_s = mean_t[c_idx]
            s_mean_s = mean_t[s_idx]
            c_var_s = var_t[c_idx]
            s_var_s = var_t[s_idx]

            cond_in = (s_in > 0) & (s_mean_s > epsilon) & (s_var_s > epsilon)
            mr = c_mean_s / s_mean_s
            mri = (max_val - c_mean_s) / (max_val - s_mean_s)
            vr = c_var_s / s_var_s

            c1 = ((mr > mean_thresh) & (mr < mean_thresh_inv)) | ((mri > mean_thresh) & (mri < mean_thresh_inv))
            c2 = (vr > var_thresh) & (vr < var_thresh_inv)
            match = cond_in & c1 & c2
            match_cache.append(match)

            cand_dist = local_noise_var[s_idx]
            curr_min = min_dist[c_idx]
            min_dist[c_idx] = torch.where(match, torch.minimum(curr_min, cand_dist), curr_min)

        min_dist = torch.where(min_dist == 0.0, torch.ones_like(min_dist), min_dist)

        # -------------------------------------------------------------
        # Step 2: Patch Filtering & Accumulation
        # -------------------------------------------------------------
        weighted_avg = [torch.zeros_like(tensor) for _ in range(num_patch)]
        sum_weights = torch.zeros_like(tensor)
        max_weight = torch.zeros_like(tensor)
        val_img = (tensor ** 2) if noise_model.lower() == "rician" else tensor

        for m in range(num_search):
            if m == center_m:
                continue
            c_idx, s_idx, p_c_slices, cnt_diff, patch_plan = search_plan[m]
            match = match_cache[m]

            p_diff_sq_buf.zero_()
            p_diff_sq_buf[p_c_slices] = (res[s_idx] - res[c_idx]) ** 2

            sum_diff = _box_filter_sum(p_diff_sq_buf, p_rad)[c_idx]

            avg_dist = sum_diff / cnt_diff
            min_d_s = min_dist[c_idx]

            w_s = torch.where(
                match & (avg_dist <= 3.0 * min_d_s),
                torch.exp(-avg_dist / min_d_s),
                torch.zeros_like(avg_dist),
            )

            curr_max_w = max_weight[c_idx]
            max_weight[c_idx] = torch.maximum(curr_max_w, w_s)

            for n, inter_idx_c, inter_idx_ws, val_idx in patch_plan:
                sub_w = w_s[inter_idx_ws]
                sub_v = val_img[val_idx]
                weighted_avg[n][inter_idx_c] += sub_w * sub_v

            sum_weights[c_idx] += w_s
            match_cache[m] = None  # Free immediately

        del p_diff_sq_buf, match_cache

        # Add center patch contribution
        max_weight = torch.where(~c_valid | (max_weight == 0.0), torch.ones_like(max_weight), max_weight)

        for n, c_idx, v_idx in center_patch_plan:
            mw_s = max_weight[c_idx]
            v_s = val_img[v_idx]
            weighted_avg[n][c_idx] += mw_s * v_s

        sum_weights += max_weight

        # -------------------------------------------------------------
        # Step 3: Accumulate into Output & Count Tensors (In-place)
        # -------------------------------------------------------------
        output = torch.zeros_like(tensor)
        count = torch.zeros_like(tensor)
        sw_mask = sum_weights > 0
        inv_sum_weights = torch.where(sw_mask, 1.0 / torch.clamp(sum_weights, min=1e-12), torch.zeros_like(sum_weights))
        sw_mask_float = sw_mask.float()

        for n, out_idx, in_idx in accum_plan:
            est_n = weighted_avg[n].mul_(inv_sum_weights)
            output[out_idx] += est_n[in_idx]
            count[out_idx] += sw_mask_float[in_idx]
            weighted_avg[n] = None  # Free immediately to minimize memory

        del weighted_avg, sum_weights, inv_sum_weights, sw_mask, sw_mask_float

    # -------------------------------------------------------------
    # Step 4: Normalization & Post-processing (Rician or Gaussian)
    # -------------------------------------------------------------
    if noise_model.lower() == "rician":
        finite_min = torch.where(torch.isinf(min_dist), torch.zeros_like(min_dist), min_dist)
        idx = [
            torch.clamp(torch.arange(shape[d], device=device) + p_rad[d], max=shape[d] - 1)
            for d in range(dim)
        ]
        if dim == 2:
            rician_bias = finite_min[:, :, idx[0][:, None], idx[1][None, :]]
        else:
            rician_bias = finite_min[:, :, idx[0][:, None, None], idx[1][None, :, None], idx[2][None, None, :]]

        smoothed_bias = _discrete_gaussian_nd(rician_bias, variance=2.0, spacing=spacing)

        s_pos = smoothed_bias > 0
        if mask_tensor is not None:
            s_pos = s_pos & (mask_tensor > 0)

        snr = torch.where(s_pos, mean_t / torch.clamp(torch.sqrt(smoothed_bias), min=1e-12), torch.zeros_like(mean_t))
        cf = _calculate_correction_factor(snr)
        bias = torch.where(s_pos, 2.0 * smoothed_bias / torch.clamp(cf, min=1e-6), torch.zeros_like(smoothed_bias))
        bias = torch.nan_to_num(bias, nan=0.0, posinf=0.0, neginf=0.0)

        out_nz = count > 0
        estimate = torch.where(out_nz, output / torch.clamp(count, min=1.0), torch.zeros_like(output))
        estimate = estimate - bias
        estimate = torch.clamp(estimate, min=0.0)
        output = torch.sqrt(estimate)
    else:
        out_nz = count > 0
        output = torch.where(out_nz, output / torch.clamp(count, min=1.0), torch.zeros_like(output))

    return output


def _parse_radius(val: Union[int, Tuple[int, ...], List[int], str], dim: int) -> Tuple[int, ...]:
    if isinstance(val, str):
        parts = [int(x) for x in val.split("x")]
        return tuple([parts[0]] * dim) if len(parts) == 1 else tuple(parts[:dim])
    if isinstance(val, (tuple, list)):
        return tuple(int(x) for x in val[:dim])
    return tuple([int(val)] * dim)


def _run_denoise_spatial_batch(
    img_t: torch.Tensor,
    mask_t: Optional[torch.Tensor],
    *,
    p_rad: Tuple[int, ...],
    r_rad: Tuple[int, ...],
    noise_model: str,
    spacing: Tuple[float, ...],
    shrink_factor: int = 1,
    verbose: bool = False,
) -> torch.Tensor:
    orig_shape = tuple(int(s) for s in img_t.shape[2:])
    dim = len(orig_shape)
    shrink = max(int(shrink_factor), 1)

    with torch.no_grad():
        if shrink > 1:
            if verbose:
                print(f"DenoiseImage: subsampling by factor {shrink}")

            shrunk_slices = tuple(slice(0, orig_shape[d_idx], shrink) for d_idx in range(dim))
            full_shrunk_slice = (slice(None), slice(None), *shrunk_slices)
            shrunk_img_t = img_t[full_shrunk_slice]
            shrunk_mask_t = mask_t[full_shrunk_slice] if mask_t is not None else None
            shrunk_spacing = tuple(float(s) * shrink for s in spacing)

            if verbose:
                print(f"DenoiseImage: running core denoiser on grid {tuple(shrunk_img_t.shape[2:])}")

            shrunk_denoised_t = _denoise_core(
                shrunk_img_t,
                shrunk_mask_t,
                p_rad=p_rad,
                r_rad=r_rad,
                noise_model=noise_model,
                spacing=shrunk_spacing,
            )

            noise_shrunk = shrunk_img_t - shrunk_denoised_t
            interp_mode = "bilinear" if dim == 2 else "trilinear"
            resampled_noise = F.interpolate(
                noise_shrunk,
                size=orig_shape,
                mode=interp_mode,
                align_corners=True,
            )
            return img_t - resampled_noise

        if verbose:
            print(f"DenoiseImage: running core denoiser on full grid {orig_shape}")

        return _denoise_core(
            img_t,
            mask_t,
            p_rad=p_rad,
            r_rad=r_rad,
            noise_model=noise_model,
            spacing=spacing,
        )


def denoise_image(
    image: Union["ants.ANTsImage", np.ndarray, torch.Tensor],
    mask: Optional[Union["ants.ANTsImage", np.ndarray, torch.Tensor]] = None,
    shrink_factor: int = 1,
    p: Union[int, Tuple[int, ...], str] = 1,
    r: Union[int, Tuple[int, ...], str] = 2,
    noise_model: str = "Rician",
    v: int = 0,
    verbose: bool = False,
    device: Optional[Union[str, torch.device]] = None,
    spacing: Optional[Tuple[float, ...]] = None,
    time_axis: int = -1,
) -> Union["ants.ANTsImage", torch.Tensor, np.ndarray]:
    """
    Denoise a 2D, 3D, or 4D image using a spatially adaptive non-local means filter in PyTorch
    with GPU/MPS/CPU acceleration, providing full mathematical parity with ANTsPy `ants.denoise_image`.
    For 4D images (e.g. fMRI or cardiac timeseries), denoising is performed slice-by-slice (3D over time).

    Originally described in:
    J. V. Manjon, P. Coupe, Luis Marti-Bonmati, D. L. Collins, and M. Robles.
    Adaptive Non-Local Means Denoising of MR Images With Spatially Varying
    Noise Levels, Journal of Magnetic Resonance Imaging, 31:192-203, June 2010.

    Arguments
    ---------
    image : ANTsImage, np.ndarray, or torch.Tensor
        Scalar 2D, 3D, or 4D image to denoise. Supports shapes:
        - 2D: `(H, W)` or batched `(1, 1, H, W)`
        - 3D: `(D, H, W)` or batched `(1, 1, D, H, W)`
        - 4D: `(X, Y, Z, T)` or `(T, X, Y, Z)` (with `time_axis=0`) or `(1, 1, X, Y, Z, T)`
    mask : ANTsImage, np.ndarray, or torch.Tensor, optional
        Binary mask to restrict denoising to foreground voxels.
        For 4D images, `mask` can be 3D (applied to all timepoints) or 4D (sliced per timepoint).
    shrink_factor : int
        Downsampling factor performed within the algorithm. If > 1, the image is
        subsampled by `shrink_factor`, denoised, and the residual noise image is
        resampled to the original resolution and subtracted. Recommended for large
        volumes (e.g. $256^3$) when fast throughput is required. Default is 1.
    p : int, tuple of ints, or str
        Patch radius for local neighborhood similarity. Default is 1 (3x3 in 2D, 3x3x3 in 3D).
        Can be formatted like '1x1' or (1, 1).
    r : int, tuple of ints, or str
        Search radius for candidate patches. Default is 2 (5x5 in 2D, 5x5x5 in 3D).
        Can be formatted like '2x2' or (2, 2). For 3D, setting `r=1` ($3 \times 3 \times 3$, 27 offsets)
        reduces computation by $\approx 4\times$ compared to `r=2` (125 offsets).
    noise_model : str
        Noise distribution model:
        - 'Rician' (default): For MRI magnitude data, correcting for Rician bias at low SNR.
        - 'Gaussian': For CT, normalized data, or general imaging.
    v : int
        Verbosity flag matching ANTs convention (0 = quiet, 1 = verbose). Default is 0.
    verbose : bool
        If True, prints execution details and timing. Default is False.
    device : str or torch.device, optional
        Target device for PyTorch execution ('cuda', 'mps', or 'cpu').
        If None, automatically selects best device from `antstorch.get_default_device()`.
    spacing : tuple of float, optional
        Voxel spacing for `torch.Tensor` or `np.ndarray` inputs. If None, defaults to 1.0 per dimension.
        When passing an `ANTsImage`, spacing is automatically extracted from the image header.
    time_axis : int
        Time dimension axis for 4D images. Default is -1 (last axis, standard in ANTsPy/ITK `(X, Y, Z, T)`).
        Set to 0 if time is the first axis `(T, X, Y, Z)`.

    Returns
    -------
    ANTsImage, torch.Tensor, or np.ndarray
        Denoised image preserving the original container type, shape, device, dtype,
        and header geometry (spacing, origin, direction matrix).

    Performance & Hardware Guidance
    -------------------------------
    - **GPU Acceleration**:
      - Apple Silicon (MPS): Ideal for 2D slices ($<0.02\text{s}$) and 3D volumes ($0.03\text{s} - 0.58\text{s}$).
      - NVIDIA CUDA: Vectorized convolution and elementwise kernels execute with maximum memory bandwidth.
    - **Determinism**:
      - ANTsPy C++ multi-threaded execution suffers from an internal ITK race condition when
        threads accumulate into overlapping patches. `antstorch.denoise_image` is strictly
        deterministic on both CPU and GPU.
    - **Zero-Copy In-Place Execution**:
      - When passing a `torch.Tensor` already located on a GPU device, all computations remain
        in GPU VRAM without host-to-device transfers.

    Examples
    --------
    >>> # 1. Standard 2D / 3D ANTsImage denoising
    >>> import ants
    >>> import antstorch
    >>> img = ants.image_read(ants.get_ants_data('r16'))
    >>> denoised = antstorch.denoise_image(img, noise_model='Rician')

    >>> # 2. GPU-accelerated 3D PyTorch Tensor denoising
    >>> import torch
    >>> vol_tensor = torch.randn(1, 1, 64, 64, 64, device='cuda')
    >>> den_tensor = antstorch.denoise_image(vol_tensor, p=1, r=2, noise_model='Gaussian')

    >>> # 3. 4D fMRI timeseries denoising with a static 3D anatomical brain mask
    >>> fmri_4d = ants.image_read("bold_timeseries.nii.gz")  # (nx, ny, nz, nt)
    >>> brain_mask_3d = ants.get_mask(ants.slice_image(fmri_4d, axis=3, idx=0))
    >>> fmri_denoised = antstorch.denoise_image(fmri_4d, mask=brain_mask_3d, noise_model='Gaussian')
    """
    if v > 0:
        verbose = True

    if not isinstance(noise_model, str) or noise_model.lower() not in {"gaussian", "rician"}:
        raise ValueError(
            f"Unsupported noise_model {noise_model!r}; expected 'Rician' or 'Gaussian'."
        )

    is_ants_image = False
    is_torch_tensor = False
    ants_ref = None
    orig_tensor = None
    is_batched = False

    if ants is not None and isinstance(image, ants.ANTsImage):
        is_ants_image = True
        ants_ref = image
        dim = image.dimension
        img_spacing = tuple(image.spacing)
    elif isinstance(image, torch.Tensor):
        is_torch_tensor = True
        orig_tensor = image
        if image.ndim >= 4 and image.shape[0] == 1 and image.shape[1] == 1:
            is_batched = True
            tensor_data = image[0, 0]
            dim = tensor_data.ndim
        else:
            is_batched = False
            tensor_data = image
            dim = image.ndim
        img_spacing = tuple(spacing) if spacing is not None else tuple([1.0] * dim)
    elif isinstance(image, np.ndarray):
        dim = image.ndim
        img_spacing = tuple(spacing) if spacing is not None else tuple([1.0] * dim)
    else:
        raise TypeError(f"Unsupported image type: {type(image)}")

    if dim not in {2, 3, 4}:
        raise ValueError(f"denoise_image supports 2D, 3D, or 4D images, got dimension {dim}")

    if dim == 4:
        if verbose:
            print("DenoiseImage: processing 4D image in batched 3D volume chunks over time")

        spatial_p = p[:3] if isinstance(p, (tuple, list)) and len(p) >= 3 else p
        spatial_r = r[:3] if isinstance(r, (tuple, list)) and len(r) >= 3 else r
        p_rad_3d = _parse_radius(spatial_p, 3)
        r_rad_3d = _parse_radius(spatial_r, 3)
        spatial_spacing = (
            tuple(float(s) for s in img_spacing[:3])
            if len(img_spacing) >= 3
            else (1.0, 1.0, 1.0)
        )

        if is_torch_tensor:
            target_device = (
                torch.device(device) if device is not None else orig_tensor.device
            )
        else:
            target_device = (
                torch.device(device) if device is not None else get_default_device()
            )

        zero_copy_tzyx = False
        if is_ants_image:
            actual_time_axis = 3
            raw_view = ants_ref.view() if hasattr(ants_ref, "view") else ants_ref.numpy()
            view_t = raw_view.T
            if view_t.flags["C_CONTIGUOUS"]:
                zero_copy_tzyx = True
                vol_txyz = view_t
                p_rad_3d = p_rad_3d[::-1]
                r_rad_3d = r_rad_3d[::-1]
                spatial_spacing = spatial_spacing[::-1]
            else:
                vol_txyz = np.moveaxis(ants_ref.numpy(), 3, 0)
            T = int(vol_txyz.shape[0])
            spatial_shape = tuple(int(s) for s in vol_txyz.shape[1:])
        elif is_torch_tensor:
            actual_time_axis = time_axis if time_axis >= 0 else tensor_data.ndim + time_axis
            vol_txyz_t = tensor_data.movedim(actual_time_axis, 0)
            T = int(vol_txyz_t.shape[0])
            spatial_shape = tuple(int(s) for s in vol_txyz_t.shape[1:])
        else:
            actual_time_axis = time_axis if time_axis >= 0 else image.ndim + time_axis
            vol_txyz = np.moveaxis(image, actual_time_axis, 0)
            T = int(vol_txyz.shape[0])
            spatial_shape = tuple(int(s) for s in vol_txyz.shape[1:])

        shrink_eff = max(int(shrink_factor), 1)
        core_voxels = math.prod(math.ceil(s / shrink_eff) for s in spatial_shape)
        chunk_batch_size = max(1, min(32, 25_165_824 // max(core_voxels, 1)))

        static_mask_t: Optional[torch.Tensor] = None
        dyn_mask_txyz = None
        if mask is not None:
            mask_time_axis = 3 if is_ants_image else actual_time_axis
            if ants is not None and isinstance(mask, ants.ANTsImage):
                if is_ants_image:
                    if mask.shape[:3] != image.shape[:3] or not (
                        (
                            mask.dimension == image.dimension
                            and ants.image_physical_space_consistency(image, mask)
                        )
                        or (
                            mask.dimension != image.dimension
                            and np.allclose(np.asarray(mask.origin)[:3], np.asarray(image.origin)[:3], atol=1e-4)
                            and np.allclose(np.asarray(mask.spacing)[:3], np.asarray(image.spacing)[:3], atol=1e-4)
                            and np.allclose(np.asarray(mask.direction)[:3, :3], np.asarray(image.direction)[:3, :3], atol=1e-4)
                        )
                    ):
                        raise ValueError("mask physical space (origin/spacing/direction) and spatial shape must match image.")
                if mask.dimension == 4:
                    m_raw = mask.view().T if hasattr(mask, "view") else np.transpose(mask.numpy(), (3, 2, 1, 0))
                    dyn_mask_txyz = m_raw if zero_copy_tzyx else np.moveaxis(mask.numpy(), 3, 0)
                else:
                    m_arr = mask.view().T if (zero_copy_tzyx and hasattr(mask, "view")) else (
                        mask.numpy().T if zero_copy_tzyx else mask.numpy()
                    )
                    static_mask_t = (
                        torch.from_numpy(np.ascontiguousarray(m_arr, dtype=np.float32))
                        .unsqueeze(0)
                        .unsqueeze(0)
                        .to(target_device)
                    )
            elif isinstance(mask, torch.Tensor):
                m_data = (
                    mask[0, 0]
                    if (mask.ndim in (5, 6) and mask.shape[0] == 1 and mask.shape[1] == 1)
                    else mask
                )
                if m_data.ndim == 4:
                    m_moved = m_data.movedim(mask_time_axis, 0)
                    dyn_mask_txyz = m_moved.permute(0, 3, 2, 1) if zero_copy_tzyx else m_moved
                else:
                    m_spatial = m_data.permute(2, 1, 0) if zero_copy_tzyx else m_data
                    static_mask_t = m_spatial.float().unsqueeze(0).unsqueeze(0).contiguous().to(target_device)
            elif isinstance(mask, np.ndarray):
                if mask.ndim == 4:
                    m_moved = np.moveaxis(mask, mask_time_axis, 0)
                    dyn_mask_txyz = np.transpose(m_moved, (0, 3, 2, 1)) if zero_copy_tzyx else m_moved
                else:
                    m_spatial = mask.T if zero_copy_tzyx else mask
                    static_mask_t = (
                        torch.from_numpy(np.ascontiguousarray(m_spatial, dtype=np.float32))
                        .unsqueeze(0)
                        .unsqueeze(0)
                        .to(target_device)
                    )

        if is_torch_tensor:
            out_txyz_t = torch.empty(
                (T, *spatial_shape), dtype=orig_tensor.dtype, device=orig_tensor.device
            )
            for t0 in range(0, T, chunk_batch_size):
                t1_idx = min(t0 + chunk_batch_size, T)
                chunk_img_t = (
                    vol_txyz_t[t0:t1_idx].float().unsqueeze(1).contiguous().to(target_device)
                )
                if dyn_mask_txyz is not None:
                    if isinstance(dyn_mask_txyz, torch.Tensor):
                        chunk_mask_t = (
                            dyn_mask_txyz[t0:t1_idx]
                            .float()
                            .unsqueeze(1)
                            .contiguous()
                            .to(target_device)
                        )
                    else:
                        chunk_mask_t = (
                            torch.from_numpy(
                                np.ascontiguousarray(dyn_mask_txyz[t0:t1_idx], dtype=np.float32)
                            )
                            .unsqueeze(1)
                            .to(target_device)
                        )
                else:
                    chunk_mask_t = static_mask_t

                den_chunk = _run_denoise_spatial_batch(
                    chunk_img_t,
                    chunk_mask_t,
                    p_rad=p_rad_3d,
                    r_rad=r_rad_3d,
                    noise_model=noise_model,
                    spacing=spatial_spacing,
                    shrink_factor=shrink_eff,
                    verbose=False,
                )
                out_txyz_t[t0:t1_idx] = den_chunk[:, 0].to(
                    device=orig_tensor.device, dtype=orig_tensor.dtype
                )
                del chunk_img_t, den_chunk

            out_stacked = out_txyz_t.movedim(0, actual_time_axis)
            if is_batched:
                return out_stacked.unsqueeze(0).unsqueeze(0)
            return out_stacked

        out_txyz = np.empty((T, *spatial_shape), dtype=np.float32)
        for t0 in range(0, T, chunk_batch_size):
            t1_idx = min(t0 + chunk_batch_size, T)
            chunk_src = vol_txyz[t0:t1_idx]
            if chunk_src.dtype == np.float32 and chunk_src.flags["C_CONTIGUOUS"]:
                chunk_img_t = torch.from_numpy(chunk_src).unsqueeze(1).to(target_device)
            else:
                chunk_img_t = (
                    torch.from_numpy(np.ascontiguousarray(chunk_src, dtype=np.float32))
                    .unsqueeze(1)
                    .to(target_device)
                )
            if dyn_mask_txyz is not None:
                if isinstance(dyn_mask_txyz, torch.Tensor):
                    chunk_mask_t = (
                        dyn_mask_txyz[t0:t1_idx]
                        .float()
                        .unsqueeze(1)
                        .contiguous()
                        .to(target_device)
                    )
                else:
                    m_sub = dyn_mask_txyz[t0:t1_idx]
                    if m_sub.dtype == np.float32 and m_sub.flags["C_CONTIGUOUS"]:
                        chunk_mask_t = torch.from_numpy(m_sub).unsqueeze(1).to(target_device)
                    else:
                        chunk_mask_t = (
                            torch.from_numpy(np.ascontiguousarray(m_sub, dtype=np.float32))
                            .unsqueeze(1)
                            .to(target_device)
                        )
            else:
                chunk_mask_t = static_mask_t

            den_chunk = _run_denoise_spatial_batch(
                chunk_img_t,
                chunk_mask_t,
                p_rad=p_rad_3d,
                r_rad=r_rad_3d,
                noise_model=noise_model,
                spacing=spatial_spacing,
                shrink_factor=shrink_eff,
                verbose=False,
            )
            out_txyz[t0:t1_idx] = den_chunk[:, 0].detach().cpu().numpy()
            del chunk_img_t, den_chunk

        if zero_copy_tzyx:
            out_img = ants.from_numpy(
                out_txyz.T,
                origin=ants_ref.origin,
                spacing=ants_ref.spacing,
                direction=ants_ref.direction,
            )
            return out_img if ants_ref.pixeltype == "float" else out_img.clone(ants_ref.pixeltype)

        out_arr = np.ascontiguousarray(np.moveaxis(out_txyz, 0, actual_time_axis))
        if is_ants_image:
            out_img = ants.from_numpy(
                out_arr,
                origin=ants_ref.origin,
                spacing=ants_ref.spacing,
                direction=ants_ref.direction,
            )
            return out_img if ants_ref.pixeltype == "float" else out_img.clone(ants_ref.pixeltype)
        return out_arr.astype(image.dtype, copy=False)

    # 2D or 3D image preparation
    spacing = img_spacing
    p_rad = _parse_radius(p, dim)
    r_rad = _parse_radius(r, dim)
    zero_copy_3d = False
    if is_ants_image:
        orig_shape = ants_ref.shape
        if device is None:
            device = get_default_device()
        elif isinstance(device, str):
            device = torch.device(device)
        raw_view_3d = ants_ref.view().T if (dim == 3 and hasattr(ants_ref, "view")) else None
        if raw_view_3d is not None and raw_view_3d.flags["C_CONTIGUOUS"]:
            zero_copy_3d = True
            p_rad = p_rad[::-1]
            r_rad = r_rad[::-1]
            spacing = img_spacing[::-1]
            src_3d = raw_view_3d if raw_view_3d.dtype == np.float32 else np.ascontiguousarray(raw_view_3d, dtype=np.float32)
            img_t = torch.from_numpy(src_3d).unsqueeze(0).unsqueeze(0).to(device)
        else:
            img_t = torch.from_numpy(ants_ref.numpy().astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
    elif is_torch_tensor:
        if is_batched:
            img_t = orig_tensor.float()
        else:
            img_t = orig_tensor.float().unsqueeze(0).unsqueeze(0)
        orig_shape = tuple(img_t.shape[2:])
        if device is not None:
            if isinstance(device, str):
                device = torch.device(device)
            img_t = img_t.to(device)
        else:
            device = img_t.device
    else:
        orig_shape = image.shape
        if device is None:
            device = get_default_device()
        elif isinstance(device, str):
            device = torch.device(device)
        img_t = torch.from_numpy(image.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)

    # Parse mask
    mask_t = None
    if mask is not None:
        if ants is not None and isinstance(mask, ants.ANTsImage):
            if is_ants_image:
                if mask.shape != image.shape or not ants.image_physical_space_consistency(image, mask):
                    raise ValueError("mask physical space (origin/spacing/direction) and shape must match image.")
            if zero_copy_3d:
                m_raw_3d = mask.view().T if hasattr(mask, "view") else mask.numpy().T
                m_src_3d = m_raw_3d if (m_raw_3d.dtype == np.float32 and m_raw_3d.flags["C_CONTIGUOUS"]) else np.ascontiguousarray(m_raw_3d, dtype=np.float32)
                mask_t = torch.from_numpy(m_src_3d).unsqueeze(0).unsqueeze(0).to(device)
            else:
                mask_t = torch.from_numpy(mask.numpy().astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
        elif isinstance(mask, torch.Tensor):
            if mask.ndim > 3 and mask.shape[0] == 1 and mask.shape[1] == 1:
                m_in = mask.float()
                if zero_copy_3d:
                    m_in = m_in.permute(0, 1, 4, 3, 2).contiguous()
                mask_t = m_in.to(device)
            else:
                m_in = mask.float()
                if zero_copy_3d and m_in.ndim == 3:
                    m_in = m_in.permute(2, 1, 0).contiguous()
                mask_t = m_in.unsqueeze(0).unsqueeze(0).to(device)
        elif isinstance(mask, np.ndarray):
            m_arr_3d = np.ascontiguousarray(mask.T, dtype=np.float32) if zero_copy_3d else mask.astype(np.float32)
            mask_t = torch.from_numpy(m_arr_3d).unsqueeze(0).unsqueeze(0).to(device)

    denoised_t = _run_denoise_spatial_batch(
        img_t,
        mask_t,
        p_rad=p_rad,
        r_rad=r_rad,
        noise_model=noise_model,
        spacing=spacing,
        shrink_factor=shrink_factor,
        verbose=verbose,
    )

    if is_ants_image:
        out_arr = denoised_t.squeeze(0).squeeze(0).detach().cpu().numpy()
        if zero_copy_3d:
            out_arr = out_arr.T
        out_img = ants.from_numpy(
            out_arr,
            origin=ants_ref.origin,
            spacing=ants_ref.spacing,
            direction=ants_ref.direction,
        )
        return out_img if ants_ref.pixeltype == "float" else out_img.clone(ants_ref.pixeltype)
    elif is_torch_tensor:
        res_t = denoised_t.to(device=orig_tensor.device, dtype=orig_tensor.dtype)
        if orig_tensor.ndim <= len(orig_shape):
            return res_t.squeeze(0).squeeze(0)
        return res_t
    else:
        return denoised_t.squeeze(0).squeeze(0).detach().cpu().numpy()
