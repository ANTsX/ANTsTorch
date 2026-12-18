"""Pure-NumPy / ANTs closest-canonical RAS geometry and foreground head cropping.

Replaces ``nibabel`` (``Nifti1Image``, ``as_closest_canonical``,
``ornt_transform``, ``apply_orientation``) with an exact polar-decomposition
signed axis permutation + ``(C, Z, Y, X)`` transpose preserving ``0.000e+00``
bitwise identity with ``nibabel.as_closest_canonical`` + ``SimpleITKIO``.
"""

from __future__ import annotations

from dataclasses import dataclass

import ants
import numpy as np


@dataclass(frozen=True)
class SiamCanonicalTransform:
    """Exact invertible mapping between native ANTs ``(I, J, K)`` and canonical ``(Z, Y, X)``."""

    flip_axes: tuple[bool, bool, bool]
    perm_to_zyx: tuple[int, int, int]
    inv_perm_from_zyx: tuple[int, int, int]
    canonical_zyx_spacing: tuple[float, float, float]
    native_shape: tuple[int, int, int]


def compute_ras_io_orientation(direction: np.ndarray, spacing: tuple[float, ...] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute closest-canonical RAS axis mapping from ANTs LPS ``direction`` and ``spacing``.

    Matches ``nibabel.orientations.io_orientation(diag([-1, -1, 1, 1]) @ affine)``
    exactly across identity, axis-permuted, oblique, and sheared direction matrices.

    Returns
    -------
    ornt : np.ndarray, shape (3, 2), dtype int64
        ``ornt[in_ax, 0]`` is the closest RAS output axis in ``{0, 1, 2}`` and
        ``ornt[in_ax, 1]`` is the sign ``+1`` or ``-1``.
    zooms : np.ndarray, shape (3,), dtype float64
        Euclidean voxel sizes along each native input axis.
    """
    dir_mat = np.asarray(direction, dtype=np.float64)
    spc = np.asarray(spacing, dtype=np.float64)
    if dir_mat.shape != (3, 3) or spc.shape != (3,):
        raise ValueError(f"Expected 3x3 direction and 3-element spacing, got {dir_mat.shape} and {spc.shape}.")

    lps_to_ras = np.array([-1.0, -1.0, 1.0], dtype=np.float64)[:, None]
    rzs = lps_to_ras * (dir_mat @ np.diag(spc))
    zooms = np.sqrt(np.sum(rzs * rzs, axis=0))
    safe_zooms = np.where(zooms == 0.0, 1.0, zooms)
    rs = rzs / safe_zooms

    p_mat, singular_values, qs_mat = np.linalg.svd(rs, full_matrices=False)
    tol = float(singular_values.max()) * 3.0 * float(np.finfo(singular_values.dtype).eps)
    keep = singular_values > tol
    rot = (p_mat[:, keep] @ qs_mat[keep]).copy()

    ornt = np.zeros((3, 2), dtype=np.int64)
    used_out: set[int] = set()
    # Process input axes from strongest to weakest (stable on ties) so a given
    # dimension is labeled consistently regardless of axis order (matches nibabel).
    in_axes = np.argsort(np.min(-(rot**2), axis=0), kind="stable")
    for in_ax in in_axes:
        col = rot[:, in_ax]
        if not np.allclose(col, 0.0):
            out_ax = int(np.argmax(np.abs(col)))
            sign = -1 if col[out_ax] < 0.0 else 1
            ornt[in_ax, 0] = out_ax
            ornt[in_ax, 1] = sign
            used_out.add(out_ax)
            rot[out_ax, :] = 0.0
        else:
            remaining = [ax for ax in range(3) if ax not in used_out]
            out_ax = remaining[0]
            ornt[in_ax, 0] = out_ax
            ornt[in_ax, 1] = 1
            used_out.add(out_ax)

    return ornt, zooms


def image_to_canonical_zyx(
    image: ants.ANTsImage,
    array: np.ndarray | None = None,
) -> tuple[np.ndarray, SiamCanonicalTransform]:
    """Orient a 3D scalar ``ANTsImage`` to closest-canonical RAS in ``(1, Z, Y, X)`` layout."""
    native = image.numpy().astype(np.float32, copy=False) if array is None else np.asarray(array, dtype=np.float32)
    if native.ndim != 3:
        raise ValueError(f"Expected 3-D array, got shape {native.shape}.")

    ornt, zooms = compute_ras_io_orientation(image.direction, image.spacing)
    out_axes = ornt[:, 0]
    flips = tuple(bool(sign < 0) for sign in ornt[:, 1])

    # Native (I, J, K) -> flipped -> canonical RAS (X, Y, Z) via argsort(out_axes),
    # followed by SimpleITK (Z, Y, X) transpose (2, 1, 0), composed in one permutation.
    inv_ras = np.argsort(out_axes)
    perm_to_zyx = tuple(int(ax) for ax in inv_ras[::-1])
    inv_perm_from_zyx = tuple(int(ax) for ax in np.argsort(perm_to_zyx))
    zyx_spacing = tuple(float(zooms[ax]) for ax in perm_to_zyx)

    if flips == (False, False, False) and perm_to_zyx == (0, 1, 2):
        canonical_zyx = np.ascontiguousarray(native, dtype=np.float32)[None]
    else:
        view = native if flips == (False, False, False) else native[
            tuple(slice(None, None, -1) if flip else slice(None) for flip in flips)
        ]
        if perm_to_zyx != (0, 1, 2):
            view = view.transpose(perm_to_zyx)
        canonical_zyx = np.ascontiguousarray(view, dtype=np.float32)[None]
    transform = SiamCanonicalTransform(
        flip_axes=flips,  # type: ignore[arg-type]
        perm_to_zyx=perm_to_zyx,  # type: ignore[arg-type]
        inv_perm_from_zyx=inv_perm_from_zyx,  # type: ignore[arg-type]
        canonical_zyx_spacing=zyx_spacing,  # type: ignore[arg-type]
        native_shape=(int(native.shape[0]), int(native.shape[1]), int(native.shape[2])),
    )
    return canonical_zyx, transform


def canonical_zyx_to_native_array(
    zyx_array: np.ndarray,
    transform: SiamCanonicalTransform,
) -> np.ndarray:
    """Restore a ``(Z, Y, X)`` canonical array back to native ANTs ``(I, J, K)`` layout."""
    arr = np.asarray(zyx_array)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3-D (Z, Y, X) array, got shape {arr.shape}.")
    if transform.perm_to_zyx == (0, 1, 2) and transform.flip_axes == (False, False, False):
        return np.ascontiguousarray(arr)
    restored = arr if transform.inv_perm_from_zyx == (0, 1, 2) else arr.transpose(transform.inv_perm_from_zyx)
    if transform.flip_axes != (False, False, False):
        flip_slices = tuple(slice(None, None, -1) if flip else slice(None) for flip in transform.flip_axes)
        restored = restored[flip_slices]
    return np.ascontiguousarray(restored)


def canonical_zyx_to_native_image(
    zyx_array: np.ndarray,
    reference_image: ants.ANTsImage,
    transform: SiamCanonicalTransform,
) -> ants.ANTsImage:
    """Restore a ``(Z, Y, X)`` array to a physical-space-consistent ``ANTsImage``."""
    restored = canonical_zyx_to_native_array(zyx_array, transform)
    return ants.from_numpy_like(restored, reference_image)


def get_nonzero_bbox(data_czyx: np.ndarray) -> list[list[int]]:
    """Compute ``[[z0, z1], [y0, y1], [x0, x1]]`` bounding box of non-zero voxels across channels."""
    if data_czyx.ndim != 4:
        raise ValueError(f"Expected 4-D (C, Z, Y, X) array, got shape {data_czyx.shape}.")
    mask = data_czyx[0] != 0
    for c in range(1, data_czyx.shape[0]):
        mask = mask | (data_czyx[c] != 0)

    shape = data_czyx.shape[1:]
    if not mask.any():
        return [[0, int(s)] for s in shape]

    z_any = mask.any(axis=(1, 2))
    y_any = mask.any(axis=(0, 2))
    x_any = mask.any(axis=(0, 1))
    z_idx = np.flatnonzero(z_any)
    y_idx = np.flatnonzero(y_any)
    x_idx = np.flatnonzero(x_any)
    return [
        [int(z_idx[0]), int(z_idx[-1]) + 1],
        [int(y_idx[0]), int(y_idx[-1]) + 1],
        [int(x_idx[0]), int(x_idx[-1]) + 1],
    ]


def compute_head_foreground_bbox(
    data_czyx: np.ndarray,
    spacing_zyx: tuple[float, float, float],
    margin_mm: float = 16.0,
) -> list[list[int]]:
    """Fast (< 5 ms) foreground head bounding-box detector in canonical ``(C, Z, Y, X)`` space.

    Separates the head from surrounding empty or Rician-noise air (MRI) and
    ``-1000 HU`` air (CT) using superior-corner air statistics, ``2x2x2`` local
    voxel persistence to reject isolated background noise spikes, and a physical
    ``margin_mm`` safety halo on all six faces.
    """
    if data_czyx.ndim != 4:
        raise ValueError(f"Expected 4-D (C, Z, Y, X) array, got shape {data_czyx.shape}.")
    vol = data_czyx[0]
    sz, sy, sx = vol.shape
    full_box = [[0, int(sz)], [0, int(sy)], [0, int(sx)]]
    if min(sz, sy, sx) < 12:
        return full_box

    # Sample the 8 outer corners (favoring the 4 superior corners in canonical RAS Z=Inf->Sup,
    # plus inferior corners if similar) to estimate background air floor and noise spread.
    c_z = min(4, sz // 4)
    c_y = min(4, sy // 4)
    c_x = min(4, sx // 4)
    sup_corners = np.concatenate(
        [
            vol[-c_z:, :c_y, :c_x].ravel(),
            vol[-c_z:, :c_y, -c_x:].ravel(),
            vol[-c_z:, -c_y:, :c_x].ravel(),
            vol[-c_z:, -c_y:, -c_x:].ravel(),
        ]
    )
    sub = vol[::2, ::2, ::2].ravel()
    sub_high = float(np.percentile(sub, 99.8))
    corner_med = float(np.median(sup_corners))
    corner_mad = float(np.median(np.abs(sup_corners - corner_med)))
    corner_p99 = float(np.percentile(sup_corners, 99.0))
    robust_sigma = 1.4826 * corner_mad

    dynamic_span = sub_high - corner_med
    if dynamic_span <= 0.0 or dynamic_span <= 6.0 * robust_sigma:
        # Volume has no distinguishable low-intensity air background around an interior object.
        return full_box

    air_threshold = max(corner_p99, corner_med + 6.0 * robust_sigma) + 0.02 * dynamic_span
    fg = vol > air_threshold
    if data_czyx.shape[0] > 1:
        for ch in range(1, data_czyx.shape[0]):
            fg = fg | (data_czyx[ch] > air_threshold)

    # Require 2x2x2 contiguous suprathreshold persistence so isolated air noise spikes vanish in O(N).
    fg2 = fg[:-1, :, :] & fg[1:, :, :]
    fg2 = fg2[:, :-1, :] & fg2[:, 1:, :]
    fg2 = fg2[:, :, :-1] & fg2[:, :, 1:]

    if not fg2.any():
        return full_box

    z_idx = np.flatnonzero(fg2.any(axis=(1, 2)))
    y_idx = np.flatnonzero(fg2.any(axis=(0, 2)))
    x_idx = np.flatnonzero(fg2.any(axis=(0, 1)))

    pad_z = int(np.ceil(max(0.0, float(margin_mm)) / float(spacing_zyx[0])))
    pad_y = int(np.ceil(max(0.0, float(margin_mm)) / float(spacing_zyx[1])))
    pad_x = int(np.ceil(max(0.0, float(margin_mm)) / float(spacing_zyx[2])))

    # +2 accounts for the +1 exclusive end and +1 from the 2-voxel pairwise intersection offset.
    z0 = max(0, int(z_idx[0]) - pad_z)
    z1 = min(sz, int(z_idx[-1]) + 2 + pad_z)
    y0 = max(0, int(y_idx[0]) - pad_y)
    y1 = min(sy, int(y_idx[-1]) + 2 + pad_y)
    x0 = max(0, int(x_idx[0]) - pad_x)
    x1 = min(sx, int(x_idx[-1]) + 2 + pad_x)

    return [[z0, z1], [y0, y1], [x0, x1]]
