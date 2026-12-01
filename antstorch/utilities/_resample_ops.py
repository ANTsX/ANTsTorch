"""Batched physical-space multi-channel resampling and vectorized LUT relabeling."""

from __future__ import annotations

import os
from typing import List, Optional, Sequence, Tuple, Union

import ants
import numpy as np
import torch
from torch.nn import functional as F

from .._torch_compat import grid_sample
from .device_manager import get_default_device

_DISPLACEMENT_EXTENSIONS = (".nii", ".nii.gz", ".mha", ".mhd", ".nrrd")
_LINEAR_EXTENSIONS = (".mat", ".txt")


def _is_displacement_path(path: str) -> bool:
    lower = path.lower()
    return any(lower.endswith(ext) for ext in _DISPLACEMENT_EXTENSIONS)


def _is_linear_path(path: str) -> bool:
    lower = path.lower()
    return any(lower.endswith(ext) for ext in _LINEAR_EXTENSIONS)


def _resolve_whichtoinvert(
    tx_list: List[str],
    whichtoinvert: Optional[Union[bool, Sequence[Optional[bool]]]],
) -> List[bool]:
    """Replicate ``ants.apply_transforms``'s ``whichtoinvert`` resolution rules."""
    if len(tx_list) == 0:
        return []
    if whichtoinvert is None or (
        isinstance(whichtoinvert, (tuple, list))
        and sum(w is not None for w in whichtoinvert) == 0
    ):
        if (
            len(tx_list) == 2
            and (".mat" in tx_list[0])
            and (".mat" not in tx_list[1])
        ):
            return [True, False]
        return [False] * len(tx_list)

    if isinstance(whichtoinvert, bool):
        inv_list = [whichtoinvert]
    else:
        inv_list = [bool(w) for w in whichtoinvert]

    if len(inv_list) != len(tx_list):
        raise ValueError("Transform list and inversion list must be the same length")
    return inv_list


def _extract_linear_matrix_offset(
    tx_path: str,
    dim: int,
    invert: bool,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Extract exact physical LPS ``(A, b)`` for ``y = A @ x + b`` from an ITK transform file.

    Returns ``None`` if ``tx_path`` encodes a non-linear parametric transform
    (e.g. ``BSplineTransform`` stored in ``.mat``) so the caller can fall back
    cleanly to ``ants.apply_transforms``.
    """
    tx_obj = ants.read_transform(tx_path)
    if tx_obj.dimension != dim:
        raise ValueError(
            f"Transform '{tx_path}' has dimension {tx_obj.dimension}, expected {dim}"
        )

    if tx_obj.transform_type == "AffineTransform":
        params = np.asarray(tx_obj.parameters, dtype=np.float64)
        matrix = np.ascontiguousarray(params[: dim * dim].reshape(dim, dim))
        translation = np.ascontiguousarray(params[dim * dim : dim * dim + dim])
        fixed = np.asarray(tx_obj.fixed_parameters, dtype=np.float64).reshape(-1)
        if fixed.size >= dim:
            center = fixed[:dim]
            t_eff = translation + center - matrix @ center
        else:
            t_eff = translation
    else:
        origin_pt = [0.0] * dim
        t_eff = np.asarray(tx_obj.apply_to_point(origin_pt), dtype=np.float64)
        cols = []
        eye = np.eye(dim, dtype=np.float64)
        for j in range(dim):
            mapped_ej = np.asarray(tx_obj.apply_to_point(eye[j].tolist()), dtype=np.float64)
            cols.append(mapped_ej - t_eff)
        matrix = np.column_stack(cols)
        # Verify exact affine linearity on two non-collinear probe points
        for probe in (
            np.linspace(1.25, -2.75, dim, dtype=np.float64),
            np.linspace(-3.1, 4.4, dim, dtype=np.float64) ** 2,
        ):
            expected = matrix @ probe + t_eff
            actual = np.asarray(tx_obj.apply_to_point(probe.tolist()), dtype=np.float64)
            if not np.allclose(actual, expected, atol=1e-4, rtol=1e-4):
                return None

    if invert:
        a_inv = np.linalg.inv(matrix)
        b_inv = -a_inv @ t_eff
        return np.ascontiguousarray(a_inv), np.ascontiguousarray(b_inv)
    return np.ascontiguousarray(matrix), np.ascontiguousarray(t_eff)


def _sample_spatial(
    volume: torch.Tensor,
    grid: torch.Tensor,
    *,
    mode: str = "bilinear",
    padding_mode: str = "zeros",
    align_corners: bool = True,
) -> torch.Tensor:
    """Sample a 2-D ``(N, C, Y, X)`` or 3-D ``(N, C, Z, Y, X)`` tensor with MPS-safe 3-D dispatch."""
    if volume.ndim == 5:
        return grid_sample(
            volume,
            grid,
            mode=mode,
            padding_mode=padding_mode,
            align_corners=align_corners,
        )
    return F.grid_sample(
        volume,
        grid,
        mode=mode,
        padding_mode=padding_mode,
        align_corners=align_corners,
    )


def _parse_transform_stack(
    tx_list: List[str],
    inv_list: List[bool],
    dim: int,
    device: torch.device,
) -> Optional[List[Tuple]]:
    """Parse ``transformlist`` into folded linear steps and in-memory displacement fields.

    Returns ``None`` if an unsupported transform container (such as ``.h5`` or a
    non-linear ``.mat``) is encountered.
    """
    raw_ops = []
    for tx_path, inv in zip(tx_list, inv_list):
        if _is_linear_path(tx_path):
            ab = _extract_linear_matrix_offset(tx_path, dim=dim, invert=inv)
            if ab is None:
                return None
            raw_ops.append(("linear", ab[0], ab[1]))
        elif _is_displacement_path(tx_path):
            if inv:
                raise ValueError(
                    f"Cannot invert transform {tx_path} because it is not a matrix"
                )
            warp_img = ants.image_read(tx_path)
            if (
                warp_img.dimension != dim
                or not warp_img.has_components
                or warp_img.components != dim
            ):
                return None
            warp_arr = warp_img.numpy()
            perm = (dim,) + tuple(range(dim - 1, -1, -1))
            warp_zyx = (
                torch.from_numpy(np.ascontiguousarray(np.transpose(warp_arr, perm), dtype=np.float32))
                .unsqueeze(0)
                .to(device)
            )
            dir_w = np.asarray(warp_img.direction, dtype=np.float64)
            sp_w = np.asarray(warp_img.spacing, dtype=np.float64)
            orig_w = np.asarray(warp_img.origin, dtype=np.float64)
            lps_to_cidx = np.linalg.inv(dir_w) / sp_w[:, None]
            offset_w = -lps_to_cidx @ orig_w
            size_w = np.asarray(warp_img.shape, dtype=np.float32)
            denom_w = np.maximum(size_w - 1.0, 1.0)
            raw_ops.append(
                (
                    "warp",
                    warp_zyx,
                    torch.from_numpy(np.ascontiguousarray(lps_to_cidx.T, dtype=np.float32)).to(device),
                    torch.from_numpy(np.ascontiguousarray(offset_w, dtype=np.float32)).to(device),
                    torch.from_numpy(size_w).to(device),
                    torch.from_numpy(denom_w).to(device),
                )
            )
        else:
            return None

    # Fold consecutive float64 linear transforms before converting to float32 on device
    folded_ops: List[Tuple] = []
    pending_a: Optional[np.ndarray] = None
    pending_b: Optional[np.ndarray] = None

    def _flush_linear() -> None:
        nonlocal pending_a, pending_b
        if pending_a is not None and pending_b is not None:
            folded_ops.append(
                (
                    "linear",
                    torch.from_numpy(np.ascontiguousarray(pending_a.T, dtype=np.float32)).to(device),
                    torch.from_numpy(np.ascontiguousarray(pending_b, dtype=np.float32)).to(device),
                )
            )
            pending_a = None
            pending_b = None

    for op in raw_ops:
        if op[0] == "linear":
            a_step, b_step = op[1], op[2]
            if pending_a is None:
                pending_a, pending_b = a_step, b_step
            else:
                pending_b = a_step @ pending_b + b_step
                pending_a = a_step @ pending_a
        else:
            _flush_linear()
            folded_ops.append(op)
    _flush_linear()
    return folded_ops


def _fallback_ants_apply_transforms(
    fixed: "ants.ANTsImage",
    moving_ref: "ants.ANTsImage",
    channels_np: np.ndarray,
    tx_list: List[str],
    inv_list: List[bool],
    defaultvalue: float,
    return_ants_images: bool,
) -> Union[np.ndarray, List["ants.ANTsImage"]]:
    """Fallback to ``ants.apply_transforms`` for transform formats not parsed in memory (e.g. ``.h5``)."""
    num_channels = channels_np.shape[0]
    if return_ants_images:
        out_imgs: List["ants.ANTsImage"] = []
        for c in range(num_channels):
            mov_c = ants.from_numpy(
                np.ascontiguousarray(channels_np[c], dtype=np.float32),
                origin=moving_ref.origin,
                spacing=moving_ref.spacing,
                direction=moving_ref.direction,
            )
            warped_c = ants.apply_transforms(
                fixed=fixed,
                moving=mov_c,
                transformlist=tx_list,
                whichtoinvert=inv_list,
                interpolator="linear",
                defaultvalue=defaultvalue,
                singleprecision=True,
            )
            out_imgs.append(warped_c)
        return out_imgs

    out_arr = np.empty((num_channels, *fixed.shape), dtype=np.float32)
    for c in range(num_channels):
        mov_c = ants.from_numpy(
            np.ascontiguousarray(channels_np[c], dtype=np.float32),
            origin=moving_ref.origin,
            spacing=moving_ref.spacing,
            direction=moving_ref.direction,
        )
        warped_c = ants.apply_transforms(
            fixed=fixed,
            moving=mov_c,
            transformlist=tx_list,
            whichtoinvert=inv_list,
            interpolator="linear",
            defaultvalue=defaultvalue,
            singleprecision=True,
        )
        out_arr[c] = warped_c.numpy()
    return out_arr


def batch_apply_transforms_channels(
    fixed: "ants.ANTsImage",
    moving_ref: "ants.ANTsImage",
    channels_xyz: Union[np.ndarray, torch.Tensor],
    transformlist,
    whichtoinvert=None,
    device=None,
    chunk_size: int = 16,
    *,
    defaultvalue: float = 0.0,
    zero_padded_boundary: bool = False,
    return_ants_images: bool = False,
) -> Union[np.ndarray, List["ants.ANTsImage"]]:
    """Resample ``C`` moving scalar channels onto ``fixed`` physical space in chunks.

    Reads every transform in ``transformlist`` once from disk, builds the
    composed ``fixed -> moving_ref`` sampling grid once in physical ITK LPS
    coordinates, and warps all ``C`` channels in batches of ``chunk_size``.
    """
    dim = fixed.dimension
    if dim not in (2, 3) or moving_ref.dimension != dim:
        raise ValueError(
            f"fixed and moving_ref must have matching 2-D or 3-D dimension, got {dim} and {moving_ref.dimension}"
        )
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    if isinstance(channels_xyz, torch.Tensor):
        channels_np = channels_xyz.detach().cpu().numpy()
    else:
        channels_np = np.asarray(channels_xyz)

    expected_spatial = tuple(int(s) for s in moving_ref.shape)
    if channels_np.ndim != dim + 1 or tuple(channels_np.shape[1:]) != expected_spatial:
        raise ValueError(
            f"channels_xyz must have shape (C, {', '.join(map(str, expected_spatial))}), got {tuple(channels_np.shape)}"
        )

    num_channels = int(channels_np.shape[0])
    if num_channels == 0:
        if return_ants_images:
            return []
        return np.empty((0, *fixed.shape), dtype=np.float32)

    if transformlist is None:
        tx_list: List[str] = []
    elif isinstance(transformlist, (str, os.PathLike)):
        tx_list = [os.fspath(transformlist)]
    else:
        tx_list = [os.fspath(t) for t in transformlist]

    for tx_path in tx_list:
        if not os.path.exists(tx_path):
            raise FileNotFoundError(f"Transform {tx_path} does not exist")

    inv_list = _resolve_whichtoinvert(tx_list, whichtoinvert)

    if device is None:
        resolved_device = get_default_device()
    elif isinstance(device, str):
        resolved_device = torch.device(device)
    else:
        resolved_device = device

    with torch.no_grad():
        ops = _parse_transform_stack(tx_list, inv_list, dim=dim, device=resolved_device)
        if ops is None:
            # Unsupported transform file format (e.g. .h5 composite or non-linear .mat):
            # delegate cleanly to ITK's ants.apply_transforms reader.
            return _fallback_ants_apply_transforms(
                fixed=fixed,
                moving_ref=moving_ref,
                channels_np=channels_np,
                tx_list=tx_list,
                inv_list=inv_list,
                defaultvalue=defaultvalue,
                return_ants_images=return_ants_images,
            )

        torch_shape_f = tuple(int(s) for s in reversed(fixed.shape))
        axes_f = [
            torch.arange(n, dtype=torch.float32, device=resolved_device)
            for n in torch_shape_f
        ]
        mesh_f = torch.meshgrid(*axes_f, indexing="ij")
        itk_idx_f = torch.stack(tuple(reversed(mesh_f)), dim=-1)  # (*torch_shape_f, dim)

        dir_f = np.asarray(fixed.direction, dtype=np.float64)
        sp_f = np.asarray(fixed.spacing, dtype=np.float64)
        orig_f = np.asarray(fixed.origin, dtype=np.float64)
        f_idx_to_lps_t = torch.from_numpy(
            np.ascontiguousarray((dir_f * sp_f[None, :]).T, dtype=np.float32)
        ).to(resolved_device)
        orig_f_t = torch.from_numpy(np.ascontiguousarray(orig_f, dtype=np.float32)).to(
            resolved_device
        )

        pts = torch.matmul(itk_idx_f, f_idx_to_lps_t) + orig_f_t
        del itk_idx_f, mesh_f, axes_f

        zero_t = torch.zeros((), dtype=torch.float32, device=resolved_device)

        for op in ops:
            if op[0] == "linear":
                _, a_t, b_t = op
                pts = torch.matmul(pts, a_t) + b_t
            else:
                _, warp_zyx, w_lps_to_cidx_t, w_offset_t, size_w_t, denom_w_t = op
                cidx_w = torch.matmul(pts, w_lps_to_cidx_t) + w_offset_t
                outside_w = ((cidx_w < -0.5) | (cidx_w > (size_w_t - 0.5))).any(dim=-1)
                cidx_w_clamped = torch.minimum(
                    torch.maximum(cidx_w, zero_t), size_w_t - 1.0
                )
                norm_w = (2.0 * cidx_w_clamped / denom_w_t - 1.0).unsqueeze(0).contiguous()
                disp = _sample_spatial(
                    warp_zyx,
                    norm_w,
                    mode="bilinear",
                    padding_mode="border",
                    align_corners=True,
                )
                disp_last = disp.squeeze(0).movedim(0, -1)
                disp_last = disp_last.masked_fill(outside_w.unsqueeze(-1), 0.0)
                pts = pts + disp_last
                del cidx_w, outside_w, cidx_w_clamped, norm_w, disp, disp_last

        del ops

        dir_m = np.asarray(moving_ref.direction, dtype=np.float64)
        sp_m = np.asarray(moving_ref.spacing, dtype=np.float64)
        orig_m = np.asarray(moving_ref.origin, dtype=np.float64)
        m_lps_to_cidx = np.linalg.inv(dir_m) / sp_m[:, None]
        m_offset = -m_lps_to_cidx @ orig_m

        m_lps_to_cidx_t = torch.from_numpy(
            np.ascontiguousarray(m_lps_to_cidx.T, dtype=np.float32)
        ).to(resolved_device)
        m_offset_t = torch.from_numpy(
            np.ascontiguousarray(m_offset, dtype=np.float32)
        ).to(resolved_device)
        size_m_t = torch.from_numpy(
            np.asarray(moving_ref.shape, dtype=np.float32)
        ).to(resolved_device)
        denom_m_t = torch.maximum(size_m_t - 1.0, torch.ones_like(size_m_t))

        cidx_m = torch.matmul(pts, m_lps_to_cidx_t) + m_offset_t
        del pts

        if zero_padded_boundary and float(defaultvalue) == 0.0:
            outside_m_cf = None
            grid_m = (2.0 * cidx_m / denom_m_t - 1.0).unsqueeze(0).contiguous()
            pad_mode = "zeros"
        else:
            outside_m = ((cidx_m < -0.5) | (cidx_m > (size_m_t - 0.5))).any(dim=-1)
            outside_m_cf = outside_m.unsqueeze(0).unsqueeze(0)
            cidx_m_clamped = torch.minimum(
                torch.maximum(cidx_m, zero_t), size_m_t - 1.0
            )
            grid_m = (2.0 * cidx_m_clamped / denom_m_t - 1.0).unsqueeze(0).contiguous()
            pad_mode = "border"
            del cidx_m_clamped, outside_m
        del cidx_m

        to_torch_axes = (0,) + tuple(range(dim, 0, -1))
        from_torch_axes = (0,) + tuple(range(dim, 0, -1))
        out_xyz = np.empty((num_channels, *fixed.shape), dtype=np.float32)

        for c0 in range(0, num_channels, chunk_size):
            c1 = min(c0 + chunk_size, num_channels)
            sub_xyz = channels_np[c0:c1]
            sub_zyx = np.ascontiguousarray(np.transpose(sub_xyz, to_torch_axes), dtype=np.float32)
            sub_t = torch.from_numpy(sub_zyx).unsqueeze(0).to(resolved_device)
            warped_t = _sample_spatial(
                sub_t,
                grid_m,
                mode="bilinear",
                padding_mode=pad_mode,
                align_corners=True,
            )
            if outside_m_cf is not None:
                warped_t = warped_t.masked_fill(outside_m_cf, float(defaultvalue))
            warped_zyx = warped_t.squeeze(0).detach().cpu().numpy()
            out_xyz[c0:c1] = np.transpose(warped_zyx, from_torch_axes)
            del sub_t, warped_t

    if return_ants_images:
        return [
            ants.from_numpy(
                np.ascontiguousarray(out_xyz[c]),
                origin=fixed.origin,
                spacing=fixed.spacing,
                direction=fixed.direction,
            )
            for c in range(num_channels)
        ]
    return out_xyz


def relabel_segmentation_lut(
    index_arr: np.ndarray,
    labels: Sequence[Union[int, float]],
    dtype=np.float32,
) -> np.ndarray:
    """Map dense class indices ``0 .. len(labels) - 1`` to ``labels`` in ``O(N)`` via a NumPy LUT."""
    lut = np.asarray(labels, dtype=dtype)
    idx = np.asarray(index_arr)
    if not np.issubdtype(idx.dtype, np.integer):
        idx = idx.astype(np.intp, copy=False)
    if idx.size > 0 and (int(idx.min()) < 0 or int(idx.max()) >= len(lut)):
        raise IndexError(
            f"index_arr values [{int(idx.min())}, {int(idx.max())}] out of bounds for {len(lut)} labels"
        )
    return lut[idx]


def relabel_sparse_lut(
    label_arr: np.ndarray,
    mapping: dict[int, Union[int, float]],
    default: Union[int, float] = 0.0,
    dtype=np.float32,
) -> np.ndarray:
    """Map sparse integer labels (e.g. DKT 1002..2035) to target values in ``O(N)``."""
    arr = np.asarray(label_arr)
    if not mapping or arr.size == 0:
        return np.full(arr.shape, default, dtype=dtype)
    max_key = max(int(k) for k in mapping)
    min_key = min(int(k) for k in mapping)
    if min_key < 0:
        raise ValueError(f"relabel_sparse_lut expects non-negative label keys, got {min_key}")
    lut = np.full(max_key + 1, default, dtype=dtype)
    for k, v in mapping.items():
        lut[int(k)] = v
    idx = arr if np.issubdtype(arr.dtype, np.integer) else np.rint(arr).astype(np.intp)
    in_range = (idx >= 0) & (idx <= max_key)
    safe_idx = np.where(in_range, idx, 0)
    out = lut[safe_idx]
    if not np.all(in_range):
        out = np.where(in_range, out, np.asarray(default, dtype=dtype))
    return out
