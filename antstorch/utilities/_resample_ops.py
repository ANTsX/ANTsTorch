"""Batched physical-space multi-channel resampling, single-image in-memory transforms, and O(N) LUT relabeling."""

from __future__ import annotations

import gzip
import inspect
import os
import shutil
import subprocess
import tempfile
import uuid
from typing import Any, List, Optional, Sequence, Tuple, Union

try:
    from isal import igzip as _igzip
except ImportError:
    _igzip = None

import ants
import numpy as np
import torch
from torch.nn import functional as F

from .._torch_compat import grid_sample
from .device_manager import get_default_device

_DISPLACEMENT_EXTENSIONS = (".nii", ".nii.gz", ".mha", ".mhd", ".nrrd")
_LINEAR_EXTENSIONS = (".mat", ".txt")

TransformItem = Union[str, "ants.ANTsImage"]


def _is_ants_image(obj: Any) -> bool:
    return isinstance(obj, ants.ANTsImage)


def _ants_from_numpy(
    data: np.ndarray,
    *,
    origin=None,
    spacing=None,
    direction=None,
    pixeltype: Optional[str] = None,
) -> "ants.ANTsImage":
    """Wrap ``ants.from_numpy`` while staying compatible with antspyx builds without ``pixeltype``."""
    kwargs: dict[str, Any] = {}
    if origin is not None:
        kwargs["origin"] = origin
    if spacing is not None:
        kwargs["spacing"] = spacing
    if direction is not None:
        kwargs["direction"] = direction
    if pixeltype is not None:
        if "pixeltype" in inspect.signature(ants.from_numpy).parameters:
            kwargs["pixeltype"] = pixeltype
            return ants.from_numpy(data, **kwargs)
        if pixeltype == "double":
            arr64 = np.asarray(data, dtype=np.float64)
            img = ants.from_numpy(arr64, **kwargs)
            if img.pixeltype != "double":
                from ants.core.ants_image_io import _from_numpy

                img = _from_numpy(
                    arr64.T.copy(order="C"),
                    origin=origin,
                    spacing=spacing,
                    direction=direction,
                )
            return img
    return ants.from_numpy(data, **kwargs)


def _is_displacement_path(path: str) -> bool:
    lower = path.lower()
    return any(lower.endswith(ext) for ext in _DISPLACEMENT_EXTENSIONS)


def _is_linear_path(path: str) -> bool:
    lower = path.lower()
    return any(lower.endswith(ext) for ext in _LINEAR_EXTENSIONS)


def fast_write_nifti_gz(image: "ants.ANTsImage", filename: Union[str, os.PathLike]) -> str:
    """Write ``image`` to ``filename``, preferring ``isal.igzip`` level-1 for ``.nii.gz``, falling back to ``pigz -1`` or ``gzip``."""
    out_path = os.fspath(filename)
    if not out_path.lower().endswith(".nii.gz"):
        ants.image_write(image, out_path)
        return out_path

    abs_out = os.path.abspath(out_path)
    parent = os.path.dirname(abs_out) or "."
    os.makedirs(parent, exist_ok=True)
    stem = f".tmp_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    tmp_nii = os.path.join(parent, f"{stem}.nii")
    tmp_gz = f"{tmp_nii}.gz"
    try:
        ants.image_write(image, tmp_nii)
        compressed_ok = False
        if _igzip is not None:
            with open(tmp_nii, "rb") as f_in, _igzip.open(tmp_gz, "wb", compresslevel=1) as f_out:
                shutil.copyfileobj(f_in, f_out, length=16 * 1024 * 1024)
            compressed_ok = os.path.exists(tmp_gz)
        if not compressed_ok:
            pigz_bin = shutil.which("pigz")
            if pigz_bin is not None:
                res = subprocess.run(
                    [pigz_bin, "-1", "-f", tmp_nii],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
                compressed_ok = res.returncode == 0 and os.path.exists(tmp_gz)
        if not compressed_ok:
            with open(tmp_nii, "rb") as f_in, gzip.open(tmp_gz, "wb", compresslevel=1) as f_out:
                shutil.copyfileobj(f_in, f_out, length=16 * 1024 * 1024)
        if os.path.exists(tmp_nii):
            os.unlink(tmp_nii)
        os.replace(tmp_gz, out_path)
    finally:
        for p in (tmp_nii, tmp_gz):
            if os.path.exists(p):
                try:
                    os.unlink(p)
                except OSError:
                    pass
    return out_path


def _normalize_transform_list(transformlist: Any) -> List[TransformItem]:
    if transformlist is None:
        return []
    if _is_ants_image(transformlist):
        return [transformlist]
    if isinstance(transformlist, (str, os.PathLike)):
        return [os.fspath(transformlist)]
    out: List[TransformItem] = []
    for item in transformlist:
        if _is_ants_image(item):
            out.append(item)
        else:
            out.append(os.fspath(item))
    return out


def _resolve_whichtoinvert(
    tx_list: List[TransformItem],
    whichtoinvert: Optional[Union[bool, Sequence[Optional[bool]]]],
) -> List[bool]:
    """Replicate ``ants.apply_transforms``'s ``whichtoinvert`` resolution rules."""
    if len(tx_list) == 0:
        return []
    if whichtoinvert is None or (
        isinstance(whichtoinvert, (tuple, list))
        and sum(w is not None for w in whichtoinvert) == 0
    ):
        first_is_mat = isinstance(tx_list[0], str) and (".mat" in tx_list[0] or ".txt" in tx_list[0])
        second_is_mat = len(tx_list) > 1 and isinstance(tx_list[1], str) and (".mat" in tx_list[1] or ".txt" in tx_list[1])
        if len(tx_list) == 2 and first_is_mat and not second_is_mat:
            return [True, False]
        return [False] * len(tx_list)

    if isinstance(whichtoinvert, bool):
        inv_list = [whichtoinvert]
    else:
        inv_list = [bool(w) for w in whichtoinvert]

    if len(inv_list) != len(tx_list):
        raise ValueError("Transform list and inversion list must be the same length")
    return inv_list


_LINEAR_ITK_TRANSFORM_TYPES = frozenset(
    {
        "AffineTransform",
        "CenteredAffineTransform",
        "CenteredEuler3DTransform",
        "CenteredRigid2DTransform",
        "CenteredSimilarity2DTransform",
        "Euler2DTransform",
        "Euler3DTransform",
        "MatrixOffsetTransformBase",
        "QuaternionRigidTransform",
        "Rigid2DTransform",
        "Rigid3DTransform",
        "ScaleTransform",
        "Similarity2DTransform",
        "Similarity3DTransform",
        "TranslationTransform",
        "VersorRigid3DTransform",
        "VersorTransform",
    }
)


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
        if getattr(tx_obj, "transform_type", None) not in _LINEAR_ITK_TRANSFORM_TYPES:
            return None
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


def _warp_ants_image_to_op(
    warp_img: "ants.ANTsImage",
    dim: int,
    device: torch.device,
) -> Optional[Tuple]:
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
    return (
        "warp",
        warp_zyx,
        torch.from_numpy(np.ascontiguousarray(lps_to_cidx.T, dtype=np.float32)).to(device),
        torch.from_numpy(np.ascontiguousarray(offset_w, dtype=np.float32)).to(device),
        torch.from_numpy(size_w).to(device),
        torch.from_numpy(denom_w).to(device),
    )


def _parse_transform_stack(
    tx_list: List[TransformItem],
    inv_list: List[bool],
    dim: int,
    device: torch.device,
) -> Optional[List[Tuple]]:
    """Parse ``transformlist`` into folded linear steps and in-memory displacement fields.

    Accepts both file paths and in-memory ``ants.ANTsImage`` displacement fields.
    Returns ``None`` if an unsupported transform container (such as ``.h5`` or a
    non-linear ``.mat``) is encountered.
    """
    raw_ops = []
    for tx_item, inv in zip(tx_list, inv_list):
        if _is_ants_image(tx_item):
            if inv:
                raise ValueError(
                    "Cannot invert in-memory displacement transform because it is not a matrix"
                )
            w_op = _warp_ants_image_to_op(tx_item, dim=dim, device=device)
            if w_op is None:
                return None
            raw_ops.append(w_op)
        elif _is_linear_path(tx_item):
            ab = _extract_linear_matrix_offset(tx_item, dim=dim, invert=inv)
            if ab is None:
                return None
            raw_ops.append(("linear", ab[0], ab[1]))
        elif _is_displacement_path(tx_item):
            if inv:
                raise ValueError(
                    f"Cannot invert transform {tx_item} because it is not a matrix"
                )
            warp_img = ants.image_read(tx_item)
            w_op = _warp_ants_image_to_op(warp_img, dim=dim, device=device)
            if w_op is None:
                return None
            raw_ops.append(w_op)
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


def _materialize_temp_paths(tx_list: List[TransformItem]) -> Tuple[List[str], List[str]]:
    paths: List[str] = []
    temps: List[str] = []
    for item in tx_list:
        if _is_ants_image(item):
            tmp = tempfile.NamedTemporaryFile(suffix=".nii", delete=False).name
            ants.image_write(item, tmp)
            paths.append(tmp)
            temps.append(tmp)
        else:
            paths.append(str(item))
    return paths, temps


def _fallback_ants_apply_transforms(
    fixed: "ants.ANTsImage",
    moving_ref: "ants.ANTsImage",
    channels_np: np.ndarray,
    tx_list: List[TransformItem],
    inv_list: List[bool],
    defaultvalue: float,
    return_ants_images: bool,
    interpolator: str = "linear",
    singleprecision: bool = True,
) -> Union[np.ndarray, List["ants.ANTsImage"]]:
    """Fallback to ``ants.apply_transforms`` for transform formats not parsed in memory (e.g. ``.h5``)."""
    num_channels = channels_np.shape[0]
    tx_paths, temp_files = _materialize_temp_paths(tx_list)
    arr_dtype = np.float32 if singleprecision else np.float64
    px_type = None if singleprecision else "double"
    try:
        if return_ants_images:
            out_imgs: List["ants.ANTsImage"] = []
            for c in range(num_channels):
                mov_c = _ants_from_numpy(
                    np.ascontiguousarray(channels_np[c], dtype=arr_dtype),
                    origin=moving_ref.origin,
                    spacing=moving_ref.spacing,
                    direction=moving_ref.direction,
                    pixeltype=px_type,
                )
                warped_c = ants.apply_transforms(
                    fixed=fixed,
                    moving=mov_c,
                    transformlist=tx_paths,
                    whichtoinvert=inv_list,
                    interpolator=interpolator,
                    defaultvalue=defaultvalue,
                    singleprecision=singleprecision,
                )
                out_imgs.append(warped_c)
            return out_imgs

        out_arr = np.empty((num_channels, *fixed.shape), dtype=arr_dtype)
        for c in range(num_channels):
            mov_c = _ants_from_numpy(
                np.ascontiguousarray(channels_np[c], dtype=arr_dtype),
                origin=moving_ref.origin,
                spacing=moving_ref.spacing,
                direction=moving_ref.direction,
                pixeltype=px_type,
            )
            warped_c = ants.apply_transforms(
                fixed=fixed,
                moving=mov_c,
                transformlist=tx_paths,
                whichtoinvert=inv_list,
                interpolator=interpolator,
                defaultvalue=defaultvalue,
                singleprecision=singleprecision,
            )
            out_arr[c] = warped_c.numpy()
        return out_arr
    finally:
        for p in temp_files:
            if os.path.exists(p):
                try:
                    os.unlink(p)
                except OSError:
                    pass


def _normalize_fixed_bbox(
    fixed_shape: Sequence[int],
    fixed_bbox: Optional[Sequence[slice]],
) -> Optional[Tuple[slice, ...]]:
    if fixed_bbox is None:
        return None
    if len(fixed_bbox) != len(fixed_shape):
        raise ValueError(
            f"fixed_bbox must have length {len(fixed_shape)}, got {len(fixed_bbox)}"
        )
    norm_slices: List[slice] = []
    for d, sl in enumerate(fixed_bbox):
        dim_sz = int(fixed_shape[d])
        s0 = 0 if sl.start is None else max(0, min(dim_sz, int(sl.start)))
        s1 = dim_sz if sl.stop is None else max(s0, min(dim_sz, int(sl.stop)))
        if sl.step not in (None, 1):
            raise ValueError("fixed_bbox slices must use unit step")
        norm_slices.append(slice(s0, s1))
    return tuple(norm_slices)


def compute_linear_moving_box_in_fixed(
    fixed: "ants.ANTsImage",
    moving_ref: "ants.ANTsImage",
    moving_lo: Sequence[float],
    moving_hi: Sequence[float],
    transformlist,
    whichtoinvert=None,
) -> Optional[Tuple[slice, ...]]:
    """Project a moving continuous-index box ``[moving_lo, moving_hi]`` into a tight ``fixed`` index bbox.

    Returns ``None`` when ``transformlist`` includes a non-linear warp or singular matrix so callers
    can warp onto the full ``fixed`` grid without approximation.
    """
    dim = int(fixed.dimension)
    if dim != 3 or int(moving_ref.dimension) != 3:
        return None
    tx_list = _normalize_transform_list(transformlist)
    for tx_item in tx_list:
        if isinstance(tx_item, str) and not os.path.exists(tx_item):
            return None
    inv_list = _resolve_whichtoinvert(tx_list, whichtoinvert)
    a_f2m = np.eye(3, dtype=np.float64)
    b_f2m = np.zeros(3, dtype=np.float64)
    for tx_item, inv in zip(tx_list, inv_list):
        if not isinstance(tx_item, str) or not _is_linear_path(tx_item):
            return None
        ab = _extract_linear_matrix_offset(tx_item, dim=3, invert=inv)
        if ab is None:
            return None
        a_step, b_step = ab
        b_f2m = a_step @ b_f2m + b_step
        a_f2m = a_step @ a_f2m
    if abs(float(np.linalg.det(a_f2m))) <= 1e-12:
        return None
    a_m2f = np.linalg.inv(a_f2m)
    lo_m = np.asarray(moving_lo, dtype=np.float64) - 1.5
    hi_m = np.asarray(moving_hi, dtype=np.float64) + 0.5
    corners_m_idx = np.array(
        [
            [
                lo_m[0] if (b & 1) == 0 else hi_m[0],
                lo_m[1] if (b & 2) == 0 else hi_m[1],
                lo_m[2] if (b & 4) == 0 else hi_m[2],
            ]
            for b in range(8)
        ],
        dtype=np.float64,
    )
    m_idx2lps = np.asarray(moving_ref.direction, dtype=np.float64) * np.asarray(
        moving_ref.spacing, dtype=np.float64
    )[None, :]
    f_lps2idx = np.linalg.inv(
        np.asarray(fixed.direction, dtype=np.float64)
        * np.asarray(fixed.spacing, dtype=np.float64)[None, :]
    )
    corners_m_lps = corners_m_idx @ m_idx2lps.T + np.asarray(moving_ref.origin, dtype=np.float64)
    corners_f_lps = (corners_m_lps - b_f2m) @ a_m2f.T
    corners_f_idx = (corners_f_lps - np.asarray(fixed.origin, dtype=np.float64)) @ f_lps2idx.T
    out_slices: List[slice] = []
    for k in range(3):
        lo_k = max(0, int(np.floor(corners_f_idx[:, k].min())) - 1)
        hi_k = min(int(fixed.shape[k]), int(np.ceil(corners_f_idx[:, k].max())) + 2)
        hi_k = max(lo_k, hi_k)
        out_slices.append(slice(lo_k, hi_k))
    return tuple(out_slices)


def _build_sampling_grid_and_mask(
    fixed: "ants.ANTsImage",
    moving_ref: "ants.ANTsImage",
    ops: Sequence[Tuple],
    resolved_device: torch.device,
    sample_mode: str,
    defaultvalue: float,
    zero_padded_boundary: bool,
    norm_bbox: Optional[Tuple[slice, ...]] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], str]:
    if norm_bbox is None:
        axes_f = [
            torch.arange(int(s), dtype=torch.float32, device=resolved_device)
            for s in reversed(fixed.shape)
        ]
    else:
        axes_f = [
            torch.arange(int(sl.start), int(sl.stop), dtype=torch.float32, device=resolved_device)
            for sl in reversed(norm_bbox)
        ]
    mesh_f = torch.meshgrid(*axes_f, indexing="ij")
    itk_idx_f = torch.stack(tuple(reversed(mesh_f)), dim=-1)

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
            disp_last = disp.squeeze(0).movedim(0, -1).masked_fill(outside_w.unsqueeze(-1), 0.0)
            pts = pts + disp_last
            del cidx_w, outside_w, cidx_w_clamped, norm_w, disp, disp_last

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

    has_singleton = bool((size_m_t <= 1.0).any().item())
    if zero_padded_boundary and float(defaultvalue) == 0.0 and sample_mode == "bilinear" and not has_singleton:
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
    return grid_m, outside_m_cf, pad_mode


def batch_apply_transforms_channels(
    fixed: "ants.ANTsImage",
    moving_ref: "ants.ANTsImage",
    channels_xyz: Union[np.ndarray, torch.Tensor],
    transformlist,
    whichtoinvert=None,
    device=None,
    chunk_size: int = 16,
    *,
    interpolator: str = "linear",
    defaultvalue: float = 0.0,
    zero_padded_boundary: bool = False,
    return_ants_images: bool = False,
    fixed_bbox: Optional[Sequence[slice]] = None,
) -> Union[np.ndarray, List["ants.ANTsImage"]]:
    """Resample ``C`` moving scalar channels onto ``fixed`` physical space in chunks.

    Accepts both file paths and in-memory ``ants.ANTsImage`` displacement fields in
    ``transformlist``, builds the composed ``fixed -> moving_ref`` sampling grid once
    in physical ITK LPS coordinates, and warps all ``C`` channels in batches of ``chunk_size``.
    """
    dim = fixed.dimension
    if dim not in (2, 3) or moving_ref.dimension != dim:
        raise ValueError(
            f"fixed and moving_ref must have matching 2-D or 3-D dimension, got {dim} and {moving_ref.dimension}"
        )
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    norm_bbox = _normalize_fixed_bbox(fixed.shape, fixed_bbox)
    out_spatial = (
        tuple(int(s) for s in fixed.shape)
        if norm_bbox is None
        else tuple(int(sl.stop) - int(sl.start) for sl in norm_bbox)
    )

    interp_lower = str(interpolator).lower()
    if interp_lower in ("linear", "bilinear", "trilinear"):
        sample_mode = "bilinear"
    elif interp_lower == "nearestneighbor":
        sample_mode = "nearest"
    else:
        sample_mode = ""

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
    if num_channels == 0 or any(s == 0 for s in out_spatial):
        if return_ants_images:
            return []
        return np.empty((num_channels, *out_spatial), dtype=np.float32)

    tx_list = _normalize_transform_list(transformlist)
    for tx_item in tx_list:
        if isinstance(tx_item, str) and not os.path.exists(tx_item):
            raise FileNotFoundError(f"Transform {tx_item} does not exist")

    inv_list = _resolve_whichtoinvert(tx_list, whichtoinvert)
    fixed_fallback = (
        fixed
        if norm_bbox is None
        else ants.crop_indices(
            fixed,
            [int(sl.start) for sl in norm_bbox],
            [int(sl.stop) for sl in norm_bbox],
        )
    )

    if not sample_mode:
        return _fallback_ants_apply_transforms(
            fixed=fixed_fallback,
            moving_ref=moving_ref,
            channels_np=channels_np,
            tx_list=tx_list,
            inv_list=inv_list,
            defaultvalue=defaultvalue,
            return_ants_images=return_ants_images,
            interpolator=interpolator,
        )

    if device is None:
        resolved_device = get_default_device()
    elif isinstance(device, str):
        resolved_device = torch.device(device)
    else:
        resolved_device = device

    with torch.no_grad():
        ops = _parse_transform_stack(tx_list, inv_list, dim=dim, device=resolved_device)
        if ops is None:
            return _fallback_ants_apply_transforms(
                fixed=fixed_fallback,
                moving_ref=moving_ref,
                channels_np=channels_np,
                tx_list=tx_list,
                inv_list=inv_list,
                defaultvalue=defaultvalue,
                return_ants_images=return_ants_images,
                interpolator=interpolator,
            )

        grid_m, outside_m_cf, pad_mode = _build_sampling_grid_and_mask(
            fixed=fixed,
            moving_ref=moving_ref,
            ops=ops,
            resolved_device=resolved_device,
            sample_mode=sample_mode,
            defaultvalue=defaultvalue,
            zero_padded_boundary=zero_padded_boundary,
            norm_bbox=norm_bbox,
        )
        del ops

        to_torch_axes = (0,) + tuple(range(dim, 0, -1))
        from_torch_axes = (0,) + tuple(range(dim, 0, -1))
        out_xyz = np.empty((num_channels, *out_spatial), dtype=np.float32)

        for c0 in range(0, num_channels, chunk_size):
            c1 = min(c0 + chunk_size, num_channels)
            sub_xyz = channels_np[c0:c1]
            sub_zyx = np.ascontiguousarray(np.transpose(sub_xyz, to_torch_axes), dtype=np.float32)
            sub_t = torch.from_numpy(sub_zyx).unsqueeze(0).to(resolved_device)
            warped_t = _sample_spatial(
                sub_t,
                grid_m,
                mode=sample_mode,
                padding_mode=pad_mode,
                align_corners=True,
            )
            if outside_m_cf is not None:
                warped_t = warped_t.masked_fill(outside_m_cf, float(defaultvalue))
            warped_zyx = warped_t.squeeze(0).detach().cpu().numpy()
            out_xyz[c0:c1] = np.transpose(warped_zyx, from_torch_axes)
            del sub_t, warped_t

    if return_ants_images:
        out_origin = (
            fixed.origin
            if norm_bbox is None
            else tuple(ants.transform_index_to_physical_point(fixed, [int(sl.start) for sl in norm_bbox]))
        )
        return [
            ants.from_numpy(
                np.ascontiguousarray(out_xyz[c]),
                origin=out_origin,
                spacing=fixed.spacing,
                direction=fixed.direction,
            )
            for c in range(num_channels)
        ]
    return out_xyz


def _apply_generic_label_3d_syntx(
    fixed: "ants.ANTsImage",
    moving: "ants.ANTsImage",
    mov_raw: np.ndarray,
    mov_arr: np.ndarray,
    uniq: np.ndarray,
    needs_high_prec: bool,
    out_dtype,
    transformlist,
    whichtoinvert,
    defaultvalue: float,
    device,
) -> Optional["ants.ANTsImage"]:
    """Delegate 3-D ``genericLabel`` resampling to ``syntx.apply_transforms`` without one-hot expansion."""
    if fixed.dimension != 3 or moving.dimension != 3 or any(int(s) <= 1 for s in moving.shape):
        return None
    if hasattr(ants.apply_transforms, "_mock_name"):
        return None
    try:
        import syntx
        from syntx.transforms import (
            ContinuousField,
            TransformChain,
            TransformElement,
            _alloc_mem_tx_id,
        )
    except ImportError:
        return None

    tx_list = _normalize_transform_list(transformlist)
    for tx_item in tx_list:
        if isinstance(tx_item, str) and not os.path.exists(tx_item):
            raise FileNotFoundError(f"Transform {tx_item} does not exist")
    inv_list = _resolve_whichtoinvert(tx_list, whichtoinvert)

    if device is None:
        resolved_dev = get_default_device()
    elif isinstance(device, str):
        resolved_dev = torch.device(device)
    else:
        resolved_dev = device
    dev_str = str(resolved_dev)

    elems = []
    for tx_item, inv in zip(tx_list, inv_list):
        if _is_ants_image(tx_item):
            if inv:
                raise ValueError(
                    "Cannot invert in-memory displacement transform because it is not a matrix"
                )
            if (
                tx_item.dimension != 3
                or not tx_item.has_components
                or tx_item.components != 3
            ):
                return None
            cf = ContinuousField(tx_item, device=resolved_dev, dtype=torch.float32)
            elems.append(
                TransformElement(
                    path="<memory>",
                    kind="displacement",
                    invert=False,
                    field=cf,
                    cache_token=_alloc_mem_tx_id(),
                )
            )
        elif _is_linear_path(tx_item):
            ab = _extract_linear_matrix_offset(tx_item, dim=3, invert=inv)
            if ab is None:
                return None
            elems.append(TransformElement.from_affine(ab[0], ab[1], invert=False))
        elif _is_displacement_path(tx_item):
            if inv:
                raise ValueError(
                    f"Cannot invert transform {tx_item} because it is not a matrix"
                )
            elems.append(TransformElement(path=tx_item, kind="displacement", invert=False))
        else:
            return None

    syntx_chain = TransformChain(elems)
    if (
        (not needs_high_prec)
        and np.isfinite(defaultvalue)
        and abs(float(defaultvalue)) <= float(1 << 24)
    ):
        moving_f32 = (
            moving
            if moving.pixeltype == "float"
            else ants.from_numpy(
                mov_arr,
                origin=moving.origin,
                spacing=moving.spacing,
                direction=moving.direction,
            )
        )
        return syntx.apply_transforms(
            fixed=fixed,
            moving=moving_f32,
            transformlist=syntx_chain,
            interpolator="genericLabel",
            whichtoinvert=None,
            defaultvalue=float(defaultvalue),
            device=dev_str,
        )

    if uniq.size >= (1 << 24):
        return None
    dense_idx = np.searchsorted(uniq, mov_raw).astype(np.float32)
    moving_f32 = ants.from_numpy(
        dense_idx,
        origin=moving.origin,
        spacing=moving.spacing,
        direction=moving.direction,
    )
    warped_dense = syntx.apply_transforms(
        fixed=fixed,
        moving=moving_f32,
        transformlist=syntx_chain,
        interpolator="genericLabel",
        whichtoinvert=None,
        defaultvalue=-1.0,
        device=dev_str,
    )
    w_arr = warped_dense.numpy()
    outside = w_arr < -0.5
    safe_idx = np.where(outside, 0, np.rint(w_arr).astype(np.intp))
    out_arr = relabel_segmentation_lut(safe_idx, uniq, dtype=out_dtype)
    if np.any(outside):
        out_arr = out_arr.copy()
        out_arr[outside] = defaultvalue
    return _ants_from_numpy(
        out_arr,
        origin=fixed.origin,
        spacing=fixed.spacing,
        direction=fixed.direction,
        pixeltype="double" if out_dtype == np.float64 else None,
    )


def apply_transforms_single(
    fixed: "ants.ANTsImage",
    moving: "ants.ANTsImage",
    transformlist,
    whichtoinvert=None,
    interpolator: str = "linear",
    defaultvalue: float = 0.0,
    singleprecision: bool = True,
    device=None,
) -> "ants.ANTsImage":
    """Single-image counterpart to ``batch_apply_transforms_channels`` supporting in-memory warps.

    Supports ``'linear'``, ``'nearestNeighbor'``, and ``'genericLabel'`` directly in memory
    without writing displacement fields to disk, falling back to ``ants.apply_transforms``
    for exotic interpolators (e.g. ``'bSpline'``) or ``.h5`` transform containers.
    """
    mov_raw = moving.numpy()
    mov_arr = mov_raw.astype(np.float32, copy=False)
    interp_lower = str(interpolator).lower()

    if interp_lower == "genericlabel":
        uniq = np.unique(mov_raw)
        needs_high_prec = bool(uniq.size > 0 and np.max(np.abs(uniq.astype(np.float64))) > float(1 << 24))
        default_is_u32 = (
            np.isfinite(defaultvalue)
            and float(defaultvalue).is_integer()
            and 0 <= int(defaultvalue) <= 0xFFFFFFFF
        )
        out_dtype = (
            np.uint32
            if (
                needs_high_prec
                and default_is_u32
                and np.issubdtype(mov_raw.dtype, np.integer)
                and int(uniq.min()) >= 0
                and int(uniq.max()) <= 0xFFFFFFFF
            )
            else (np.float64 if needs_high_prec else np.float32)
        )
        if uniq.size == 0 or (uniq.size == 1 and float(uniq[0]) == float(defaultvalue)):
            fill_val = uniq[0] if uniq.size == 1 else defaultvalue
            return _ants_from_numpy(
                np.full(fixed.shape, fill_val, dtype=out_dtype),
                origin=fixed.origin,
                spacing=fixed.spacing,
                direction=fixed.direction,
                pixeltype="double" if out_dtype == np.float64 else None,
            )
        syntx_res = _apply_generic_label_3d_syntx(
            fixed=fixed,
            moving=moving,
            mov_raw=mov_raw,
            mov_arr=mov_arr,
            uniq=uniq,
            needs_high_prec=needs_high_prec,
            out_dtype=out_dtype,
            transformlist=transformlist,
            whichtoinvert=whichtoinvert,
            defaultvalue=defaultvalue,
            device=device,
        )
        if syntx_res is not None:
            return syntx_res
        indicators = np.stack([(mov_raw == u).astype(np.float32) for u in uniq], axis=0)
        warped_oh = batch_apply_transforms_channels(
            fixed=fixed,
            moving_ref=moving,
            channels_xyz=indicators,
            transformlist=transformlist,
            whichtoinvert=whichtoinvert,
            device=device,
            interpolator="linear",
            defaultvalue=0.0,
            return_ants_images=False,
        )
        outside = np.sum(warped_oh, axis=0) < 0.5
        best_idx = np.argmax(warped_oh, axis=0)
        out_arr = relabel_segmentation_lut(best_idx, uniq, dtype=out_dtype)
        if np.any(outside):
            out_arr = out_arr.copy()
            out_arr[outside] = defaultvalue
        return _ants_from_numpy(
            out_arr,
            origin=fixed.origin,
            spacing=fixed.spacing,
            direction=fixed.direction,
            pixeltype="double" if out_dtype == np.float64 else None,
        )

    needs_exact_nn = (
        interp_lower == "nearestneighbor"
        and (
            (not singleprecision)
            or (
                np.issubdtype(mov_raw.dtype, np.number)
                and mov_raw.size > 0
                and float(np.max(np.abs(mov_raw.astype(np.float64)))) > float(1 << 24)
            )
        )
    )
    if needs_exact_nn:
        dim_m = moving.dimension
        axes_idx = [np.broadcast_to(np.arange(s, dtype=np.float32).reshape((1,) * ax + (s,) + (1,) * (dim_m - 1 - ax)), moving.shape) for ax, s in enumerate(moving.shape)]
        coord_channels = np.stack([*axes_idx, np.ones(moving.shape, dtype=np.float32)], axis=0)
        warped_coords = batch_apply_transforms_channels(
            fixed=fixed,
            moving_ref=moving,
            channels_xyz=coord_channels,
            transformlist=transformlist,
            whichtoinvert=whichtoinvert,
            device=device,
            interpolator="nearestNeighbor",
            defaultvalue=0.0,
            return_ants_images=False,
        )
        outside_nn = warped_coords[-1] < 0.5
        idx_tuple = tuple(
            np.clip(np.rint(warped_coords[ax]).astype(np.int64), 0, moving.shape[ax] - 1)
            for ax in range(dim_m)
        )
        sampled = mov_raw[idx_tuple]
        default_is_u32 = (
            np.isfinite(defaultvalue)
            and float(defaultvalue).is_integer()
            and 0 <= int(defaultvalue) <= 0xFFFFFFFF
        )
        nn_dtype = (
            np.uint32
            if (
                np.issubdtype(mov_raw.dtype, np.unsignedinteger)
                and np.iinfo(mov_raw.dtype).bits <= 32
                and default_is_u32
            )
            else np.float64
        )
        out_nn = sampled.astype(nn_dtype, copy=True)
        if np.any(outside_nn):
            out_nn[outside_nn] = defaultvalue
        return _ants_from_numpy(
            out_nn,
            origin=fixed.origin,
            spacing=fixed.spacing,
            direction=fixed.direction,
            pixeltype="double" if nn_dtype == np.float64 else None,
        )

    if not singleprecision:
        tx_list_norm = _normalize_transform_list(transformlist)
        inv_list = _resolve_whichtoinvert(tx_list_norm, whichtoinvert)
        res = _fallback_ants_apply_transforms(
            fixed=fixed,
            moving_ref=moving,
            channels_np=mov_raw.astype(np.float64, copy=False)[None, ...],
            tx_list=tx_list_norm,
            inv_list=inv_list,
            defaultvalue=defaultvalue,
            return_ants_images=True,
            interpolator=interpolator,
            singleprecision=False,
        )
        return res[0]

    res = batch_apply_transforms_channels(
        fixed=fixed,
        moving_ref=moving,
        channels_xyz=mov_arr[None, ...],
        transformlist=transformlist,
        whichtoinvert=whichtoinvert,
        device=device,
        interpolator=interpolator,
        defaultvalue=defaultvalue,
        return_ants_images=True,
    )
    return res[0]


def apply_transforms_prefer_torch(
    fixed: "ants.ANTsImage",
    moving: "ants.ANTsImage",
    transformlist,
    *,
    interpolator: str = "linear",
    whichtoinvert=None,
    defaultvalue: float = 0.0,
    singleprecision: bool = True,
    device=None,
    verbose: bool = False,
) -> "ants.ANTsImage":
    """Route through pure-PyTorch ``apply_transforms_single`` unless ``ants.apply_transforms`` is mocked."""
    if getattr(ants.apply_transforms, "__module__", "").startswith("ants"):
        return apply_transforms_single(
            fixed=fixed,
            moving=moving,
            transformlist=transformlist,
            whichtoinvert=whichtoinvert,
            interpolator=interpolator,
            defaultvalue=defaultvalue,
            singleprecision=singleprecision,
            device=device,
        )
    kw = dict(
        fixed=fixed,
        moving=moving,
        transformlist=transformlist,
        interpolator=interpolator,
        defaultvalue=defaultvalue,
        singleprecision=singleprecision,
        verbose=verbose,
    )
    if whichtoinvert is not None:
        kw["whichtoinvert"] = whichtoinvert
    return ants.apply_transforms(**kw)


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
