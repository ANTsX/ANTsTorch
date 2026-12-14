from __future__ import annotations

from typing import Optional, Union
import numpy as np
import torch
import torch.nn.functional as F
from .._aot import get_aot_op
from .._torch_compat import grid_sample
import ants

from .device_manager import get_default_device


def _get_gaussian_kernel_1d(
    sigma: float,
    order: int,
    truncate: float = 4.0,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Construct a 1D Gaussian or Gaussian derivative kernel in PyTorch.
    """
    sigma_v = float(sigma)
    radius = max(int(truncate * sigma_v + 0.5), 1)
    x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    phi = torch.exp(-0.5 * (x / sigma_v) ** 2)
    sum_phi = torch.sum(phi)
    if order == 0:
        return phi / sum_phi
    elif order == 1:
        dphi = -x / (sigma_v ** 2) * phi
        return dphi / sum_phi
    else:
        raise ValueError(f"Unsupported order {order}; only 0 and 1 are supported.")


def _pad_symmetric_1d(x: torch.Tensor, radius: int, dim: int) -> torch.Tensor:
    """
    Apply symmetric reflection padding (mirroring at edge voxels) along dimension `dim`.
    Matches numpy / ITK symmetric boundary conditions, including when `radius > size`.
    """
    if radius <= 0:
        return x
    size = x.shape[dim]
    if radius <= size:
        left = x.narrow(dim, 0, radius).flip(dim)
        right = x.narrow(dim, size - radius, radius).flip(dim)
        return torch.cat([left, x, right], dim=dim)
    pad_l = torch.clamp(torch.arange(radius - 1, -1, -1, device=x.device), max=size - 1)
    pad_r = torch.clamp(torch.arange(size - 1, size - 1 - radius, -1, device=x.device), min=0)
    return torch.cat([torch.index_select(x, dim, pad_l), x, torch.index_select(x, dim, pad_r)], dim=dim)


def _compute_cse_gradient_3d(
    vol3: torch.Tensor,
    spacing: np.ndarray,
    sigma_f: float,
    truncate: float = 4.0,
    g_mat_t: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute physical 3D Gaussian gradient `(1, 3, D, H, W)` with separable CSE convolutions."""
    s0, s1, s2 = float(spacing[0]), float(spacing[1]), float(spacing[2])
    dev = vol3.device
    k0_d = _get_gaussian_kernel_1d(sigma_f / s0, 0, truncate, device=dev).flip(0)
    k1_d = _get_gaussian_kernel_1d(sigma_f / s0, 1, truncate, device=dev).flip(0)
    k0_h = _get_gaussian_kernel_1d(sigma_f / s1, 0, truncate, device=dev).flip(0)
    k1_h = _get_gaussian_kernel_1d(sigma_f / s1, 1, truncate, device=dev).flip(0)
    k0_w = _get_gaussian_kernel_1d(sigma_f / s2, 0, truncate, device=dev).flip(0)
    k1_w = _get_gaussian_kernel_1d(sigma_f / s2, 1, truncate, device=dev).flip(0)

    if vol3.dtype == torch.float32 and not (torch.is_grad_enabled() and vol3.requires_grad):
        aot_cse = get_aot_op(dev, "weingarten_cse_grad_3d")
        if aot_cse is not None:
            gm = (
                g_mat_t
                if g_mat_t is not None
                else torch.eye(3, dtype=torch.float32, device=dev).contiguous()
            )
            return aot_cse(vol3, k0_d, k1_d, k0_h, k1_h, k0_w, k1_w, s0, s1, s2, gm)

    rd, rh, rw = k0_d.shape[0] // 2, k0_h.shape[0] // 2, k0_w.shape[0] // 2

    if dev.type == "cpu":
        v5 = vol3.unsqueeze(0).unsqueeze(0)
        vw = _pad_symmetric_1d(v5, rw, 4)
        gw0 = F.conv3d(vw, k0_w.view(1, 1, 1, 1, -1))
        gw1 = F.conv3d(vw, k1_w.view(1, 1, 1, 1, -1))

        vh0 = _pad_symmetric_1d(gw0, rh, 3)
        gh00 = F.conv3d(vh0, k0_h.view(1, 1, 1, -1, 1))
        gh10 = F.conv3d(vh0, k1_h.view(1, 1, 1, -1, 1))
        gh01 = F.conv3d(_pad_symmetric_1d(gw1, rh, 3), k0_h.view(1, 1, 1, -1, 1))

        ix = F.conv3d(_pad_symmetric_1d(gh00, rd, 2), k1_d.view(1, 1, -1, 1, 1)) / s0
        iy = F.conv3d(_pad_symmetric_1d(gh10, rd, 2), k0_d.view(1, 1, -1, 1, 1)) / s1
        iz = F.conv3d(_pad_symmetric_1d(gh01, rd, 2), k0_d.view(1, 1, -1, 1, 1)) / s2
        grad = torch.cat([ix, iy, iz], dim=1)
    else:
        vw = _pad_symmetric_1d(vol3.unsqueeze(1), rw, 3)
        gw0 = F.conv2d(vw, k0_w.view(1, 1, 1, -1))
        gw1 = F.conv2d(vw, k1_w.view(1, 1, 1, -1))

        vh0 = _pad_symmetric_1d(gw0, rh, 2)
        gh00 = F.conv2d(vh0, k0_h.view(1, 1, -1, 1))
        gh10 = F.conv2d(vh0, k1_h.view(1, 1, -1, 1))
        gh01 = F.conv2d(_pad_symmetric_1d(gw1, rh, 2), k0_h.view(1, 1, -1, 1))

        pd0 = _pad_symmetric_1d(gh00.squeeze(1).permute(1, 0, 2).unsqueeze(1), rd, 2)
        ix = F.conv2d(pd0, k1_d.view(1, 1, -1, 1)).squeeze(1).permute(1, 0, 2) / s0
        iy = (
            F.conv2d(
                _pad_symmetric_1d(gh10.squeeze(1).permute(1, 0, 2).unsqueeze(1), rd, 2),
                k0_d.view(1, 1, -1, 1),
            )
            .squeeze(1)
            .permute(1, 0, 2)
            / s1
        )
        iz = (
            F.conv2d(
                _pad_symmetric_1d(gh01.squeeze(1).permute(1, 0, 2).unsqueeze(1), rd, 2),
                k0_d.view(1, 1, -1, 1),
            )
            .squeeze(1)
            .permute(1, 0, 2)
            / s2
        )
        grad = torch.stack([ix, iy, iz], dim=0).unsqueeze(0)

    if g_mat_t is not None and not torch.allclose(
        g_mat_t, torch.eye(3, dtype=g_mat_t.dtype, device=g_mat_t.device), atol=1e-6
    ):
        grad = torch.einsum("ab,nbdhw->nadhw", g_mat_t.to(device=dev, dtype=grad.dtype), grad).contiguous()
    return grad


def _classify_hk_8class(H: torch.Tensor, K: torch.Tensor, th: float = 1e-6) -> torch.Tensor:
    """Classify `(H, K)` into 8 discrete topographic classes matching ITK conventions."""
    th_k = th * th
    th_h = th
    conds = (
        (H > th_h) & (K > th_k),
        (H < -th_h) & (K > th_k),
        (H > th_h) & (K < -th_k),
        (H < -th_h) & (K < -th_k),
        (H > th_h) & (torch.abs(K) <= th_k),
        (H < -th_h) & (torch.abs(K) <= th_k),
        (torch.abs(H) <= th_h) & (torch.abs(K) <= th_k),
        (torch.abs(H) <= th_h) & (K < -th_k),
    )
    classes = torch.zeros_like(H)
    for choice, cond in enumerate(conds, start=1):
        classes = torch.where(cond, torch.full_like(classes, float(choice)), classes)
    return classes


def _gaussian_filter_3d(
    image_tensor: torch.Tensor,
    sigmas: tuple[float, float, float] | list[float],
    orders: tuple[int, int, int],
    truncate: float = 4.0,
) -> torch.Tensor:
    """
    Separable 3D Gaussian convolution along dimensions (D, H, W).
    `image_tensor` shape must be (1, 1, D, H, W).
    """
    out = image_tensor
    dev = out.device

    # Axis 0: Depth (dim 2 of 5D tensor)
    k_d = _get_gaussian_kernel_1d(sigmas[0], orders[0], truncate, device=dev).flip(0).view(1, 1, -1, 1, 1)
    r_d = k_d.shape[2] // 2
    out = _pad_symmetric_1d(out, r_d, 2)
    out = F.conv3d(out, k_d)

    # Axis 1: Height (dim 3 of 5D tensor)
    k_h = _get_gaussian_kernel_1d(sigmas[1], orders[1], truncate, device=dev).flip(0).view(1, 1, 1, -1, 1)
    r_h = k_h.shape[3] // 2
    out = _pad_symmetric_1d(out, r_h, 3)
    out = F.conv3d(out, k_h)

    # Axis 2: Width (dim 4 of 5D tensor)
    k_w = _get_gaussian_kernel_1d(sigmas[2], orders[2], truncate, device=dev).flip(0).view(1, 1, 1, 1, -1)
    r_w = k_w.shape[4] // 2
    out = _pad_symmetric_1d(out, r_w, 4)
    out = F.conv3d(out, k_w)

    return out


def weingarten_image_curvature(
    image: "ants.ANTsImage",
    sigma: float = 1.0,
    opt: Union[str, int] = "mean",
    mask: Optional[Union["ants.ANTsImage", np.ndarray, torch.Tensor]] = None,
    device: Optional[Union[str, torch.device]] = None,
    chunk_size: int = 100000,
) -> Union["ants.ANTsImage", tuple["ants.ANTsImage", ...]]:
    """
    Compute image mean, Gaussian, or surface characterization curvature using
    the Weingarten map in PyTorch with GPU/MPS/CPU acceleration.

    Implements the discrete level-set Weingarten curvature operator derived from
    differential geometry of implicit surfaces, supporting single-pass ``opt='both'``
    ``(H, K)`` and ``opt='all'`` ``(H, K, characterize)`` outputs as well as
    halo-cropped masked execution for high efficiency on large 3D volumes.

    Arguments
    ---------
    image : ANTsImage
        Input 2D or 3D ANTsImage from which curvature is calculated.
    sigma : float
        Gaussian smoothing scale parameter in physical space (mm). Must be finite
        and strictly greater than 0. Default is 1.0.
    opt : str or int
        Type of curvature to compute:
        - 'mean' (or 0): Mean curvature H = 0.5 * (k1 + k2).
        - 'gaussian' (or 6): Gaussian curvature K = k1 * k2.
        - 'characterize' (or 5): Topographic characterization into 8 discrete classes.
        - 'both': Return `(mean_img, gaussian_img)` in one pass.
        - 'all': Return `(mean_img, gaussian_img, characterize_img)` in one pass.
    mask : ANTsImage, np.ndarray, or torch.Tensor, optional
        Optional binary mask restricting computation to voxels where mask > 0.
        If None, all voxels with intensity > 0 (excluding a 3-voxel border) are processed.
    device : str or torch.device, optional
        Target device for PyTorch acceleration (e.g. 'cuda', 'mps', or 'cpu').
        If None, defaults to `antstorch.get_default_device()`.
    chunk_size : int
        Voxel batch chunk size for neighborhood sampling and Weingarten solve.
        Default is 100,000 to maintain low GPU memory footprint.
    """
    if opt == 0 or opt == "mean":
        opt_mode = "mean"
    elif opt == 6 or opt == "gaussian":
        opt_mode = "gaussian"
    elif opt == 5 or opt == "characterize":
        opt_mode = "characterize"
    elif opt == "both":
        opt_mode = "both"
    elif opt == "all":
        opt_mode = "all"
    else:
        raise ValueError(
            f"Unsupported opt {opt!r}; expected 'mean' (0), 'gaussian' (6), 'characterize' (5), 'both', or 'all'"
        )

    if image.dimension not in {2, 3}:
        raise ValueError("image must be 2D or 3D")

    sigma_f = float(sigma)
    if not np.isfinite(sigma_f) or sigma_f <= 0.0:
        raise ValueError(f"sigma must be finite and > 0, got {sigma!r}")

    if device is None:
        device = get_default_device()
    elif isinstance(device, str):
        device = torch.device(device)

    d_mat = np.asarray(image.direction, dtype=np.float64)
    if (
        d_mat.shape != (image.dimension, image.dimension)
        or not np.all(np.isfinite(d_mat))
        or abs(float(np.linalg.det(d_mat))) <= 1e-6
    ):
        raise ValueError("image.direction must be a finite non-singular matrix.")

    is_orthonormal = bool(
        np.allclose(d_mat.T @ d_mat, np.eye(image.dimension), atol=1e-3)
    )

    # Replicate 2D slice into a 3D volume matching ANTsPy/ITK conventions
    if image.dimension == 2:
        d = image.shape
        temp = np.zeros(list(d) + [10], dtype=np.float32)
        voxvals = image.numpy()
        for k in range(1, 7):
            temp[: d[0], : d[1], k] = voxvals
        spacing = np.array(list(image.spacing) + [min(image.spacing)], dtype=np.float32)
        array = temp
        d3_mat = np.eye(3, dtype=np.float64)
        d3_mat[:2, :2] = d_mat
    else:
        spacing = np.array(image.spacing, dtype=np.float32)
        img_np = image.view() if hasattr(image, "view") else image.numpy()
        array = np.ascontiguousarray(img_np, dtype=np.float32)
        d3_mat = d_mat

    if is_orthonormal:
        g_mat_np = np.eye(3, dtype=np.float32)
        v_mat_np = np.diag(1.0 / spacing.astype(np.float64)).astype(np.float32)
    else:
        inv_d3 = np.linalg.inv(d3_mat)
        g_mat_np = inv_d3.T.astype(np.float32)
        v_mat_np = (np.diag(1.0 / spacing.astype(np.float64)) @ inv_d3).astype(np.float32)

    g_mat_t = torch.from_numpy(np.ascontiguousarray(g_mat_np)).to(device=device, dtype=torch.float32)
    v_mat_t = torch.from_numpy(np.ascontiguousarray(v_mat_np)).to(device=device, dtype=torch.float32)

    # Process mask and 3-voxel border exclusion on full grid
    margin = 3
    has_user_mask = mask is not None
    if has_user_mask:
        if isinstance(mask, ants.ANTsImage):
            if mask.shape != image.shape or not ants.image_physical_space_consistency(image, mask):
                raise ValueError("mask physical space (origin/spacing/direction) and shape must match image.")
            mask_arr = mask.numpy() > 0
        elif isinstance(mask, torch.Tensor):
            mask_arr = mask.detach().cpu().numpy() > 0
            if mask_arr.shape != image.shape:
                raise ValueError(f"mask shape {mask_arr.shape} must match image shape {image.shape}.")
        else:
            mask_arr = np.asarray(mask) > 0
            if mask_arr.shape != image.shape:
                raise ValueError(f"mask shape {mask_arr.shape} must match image shape {image.shape}.")

        if image.dimension == 2:
            padded_mask = np.zeros_like(array, dtype=bool)
            for k in range(1, 7):
                padded_mask[:, :, k] = mask_arr
            mask_bool = padded_mask
        else:
            mask_bool = mask_arr
    else:
        mask_bool = array > 0.0

    full_shape = array.shape
    need_h = opt_mode in ("mean", "both", "all")
    need_k = opt_mode in ("gaussian", "both", "all")
    need_c = opt_mode in ("characterize", "all")

    def _package_single(full_arr: np.ndarray) -> "ants.ANTsImage":
        arr_out = full_arr[:, :, 4] if image.dimension == 2 else full_arr
        return ants.copy_image_info(image, ants.from_numpy(np.ascontiguousarray(arr_out)))

    def _package_outputs(
        h_full: Optional[np.ndarray],
        k_full: Optional[np.ndarray],
        c_full: Optional[np.ndarray],
    ) -> Union["ants.ANTsImage", tuple["ants.ANTsImage", ...]]:
        if opt_mode == "mean":
            assert h_full is not None
            return _package_single(h_full)
        if opt_mode == "gaussian":
            assert k_full is not None
            return _package_single(k_full)
        if opt_mode == "characterize":
            assert c_full is not None
            return _package_single(c_full)
        if opt_mode == "both":
            assert h_full is not None and k_full is not None
            return _package_single(h_full), _package_single(k_full)
        assert h_full is not None and k_full is not None and c_full is not None
        return _package_single(h_full), _package_single(k_full), _package_single(c_full)

    if min(full_shape) <= 2 * margin:
        zeros = np.zeros(full_shape, dtype=np.float32)
        return _package_outputs(
            zeros if need_h else None,
            zeros.copy() if need_k else None,
            zeros.copy() if need_c else None,
        )

    interior_view = mask_bool[
        margin : full_shape[0] - margin,
        margin : full_shape[1] - margin,
        margin : full_shape[2] - margin,
    ]
    proj0 = interior_view.any(axis=(1, 2))
    if not bool(proj0.any()):
        zeros = np.zeros(full_shape, dtype=np.float32)
        return _package_outputs(
            zeros if need_h else None,
            zeros.copy() if need_k else None,
            zeros.copy() if need_c else None,
        )

    nz0 = np.flatnonzero(proj0) + margin
    nz1 = np.flatnonzero(interior_view.any(axis=(0, 2))) + margin
    nz2 = np.flatnonzero(interior_view.any(axis=(0, 1))) + margin
    min_idx = np.array([int(nz0[0]), int(nz1[0]), int(nz2[0])], dtype=np.int64)
    max_idx = np.array([int(nz0[-1]), int(nz1[-1]), int(nz2[-1])], dtype=np.int64)

    # Halo-padded bounding box crop on 3D volumes when mask is localized (<85% of voxels)
    lo = np.array([0, 0, 0], dtype=np.int64)
    hi = np.array(full_shape, dtype=np.int64)
    if image.dimension == 3:
        delta_diag = 0.5 * float(np.sqrt(3.0)) * float(np.min(spacing))
        pads = np.array(
            [
                max(int(4.0 * (sigma_f / float(spacing[a])) + 0.5), 1)
                + int(np.ceil(delta_diag / float(spacing[a])))
                + 3
                for a in range(3)
            ],
            dtype=np.int64,
        )
        cand_lo = np.maximum(min_idx - pads, 0)
        cand_hi = np.minimum(max_idx + pads + 1, full_shape)
        if int(np.prod(cand_hi - cand_lo)) < int(0.85 * array.size):
            lo = cand_lo
            hi = cand_hi

    sub_array = np.ascontiguousarray(array[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]], dtype=np.float32)
    shape_d, shape_h, shape_w = sub_array.shape
    img_t = torch.from_numpy(sub_array).to(device)
    grad_vol = _compute_cse_gradient_3d(img_t, spacing, sigma_f, g_mat_t=g_mat_t)

    # Precompute 27-neighborhood offsets and pseudo-inverse matrix D_pinv
    delta = 0.5 * float(np.min(spacing))
    steps = [-delta, 0.0, delta]
    grid_coeffs = np.array(np.meshgrid(steps, steps, steps)).T.reshape(-1, 3)

    D = np.stack(
        [np.ones_like(grid_coeffs[:, 1]), -grid_coeffs[:, 1], -grid_coeffs[:, 2]],
        axis=1,
    )  # (27, 3)
    D_pinv = np.linalg.pinv(D)  # (3, 27)

    grid_coeffs_t = torch.from_numpy(np.ascontiguousarray(grid_coeffs, dtype=np.float32)).to(device)
    D_pinv_t = torch.from_numpy(np.ascontiguousarray(D_pinv, dtype=np.float32)).to(device)

    aot_w27 = get_aot_op(device, "weingarten_tangent27_3d")
    if aot_w27 is not None:
        if has_user_mask:
            sub_mask_u8 = torch.from_numpy(
                np.ascontiguousarray(mask_bool[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]], dtype=np.uint8)
            ).to(device)
        else:
            sub_mask_u8 = torch.empty(0, dtype=torch.uint8, device=device)
        d_pinv_uv_2d = D_pinv_t[1:3].contiguous()
        h_t, k_t, c_t = aot_w27(
            img_t,
            grad_vol,
            sub_mask_u8,
            grid_coeffs_t,
            d_pinv_uv_2d,
            v_mat_t,
            int(lo[0]),
            int(lo[1]),
            int(lo[2]),
            int(full_shape[0]),
            int(full_shape[1]),
            int(full_shape[2]),
            bool(need_h),
            bool(need_k),
            bool(need_c),
        )
        del img_t, grad_vol
        out_h_sub = h_t if need_h else None
        out_k_sub = k_t if need_k else None
        out_c_sub = c_t if need_c else None

        def _scatter_full_aot(sub_t: Optional[torch.Tensor]) -> Optional[np.ndarray]:
            if sub_t is None:
                return None
            sub_np = sub_t.cpu().numpy()
            if sub_np.shape == full_shape:
                return sub_np
            full_np = np.zeros(full_shape, dtype=np.float32)
            full_np[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]] = sub_np
            return full_np

        return _package_outputs(
            _scatter_full_aot(out_h_sub),
            _scatter_full_aot(out_k_sub),
            _scatter_full_aot(out_c_sub),
        )

    del img_t
    mask_np = np.array(mask_bool, copy=True)
    mask_np[:margin, :, :] = False
    mask_np[-margin:, :, :] = False
    mask_np[:, :margin, :] = False
    mask_np[:, -margin:, :] = False
    mask_np[:, :, :margin] = False
    mask_np[:, :, -margin:] = False
    valid_indices = np.argwhere(mask_np)
    num_voxels = len(valid_indices)

    out_h_sub = torch.zeros((shape_d, shape_h, shape_w), dtype=torch.float32, device=device) if need_h else None
    out_k_sub = torch.zeros((shape_d, shape_h, shape_w), dtype=torch.float32, device=device) if need_k else None
    out_c_sub = torch.zeros((shape_d, shape_h, shape_w), dtype=torch.float32, device=device) if need_c else None

    D_pinv_uv_t = D_pinv_t[1:3].unsqueeze(0)  # (1, 2, 27)
    ui = grid_coeffs_t[:, 1].view(1, 27, 1)
    vi = grid_coeffs_t[:, 2].view(1, 27, 1)
    zi = grid_coeffs_t[:, 0].view(1, 27, 1)

    valid_local_t = torch.from_numpy((valid_indices - lo[None, :]).astype(np.int64)).to(device)

    for start_idx in range(0, num_voxels, chunk_size):
        end_idx = min(start_idx + chunk_size, num_voxels)
        idx_chunk = valid_local_t[start_idx:end_idx]
        d_idx = idx_chunk[:, 0]
        h_idx = idx_chunk[:, 1]
        w_idx = idx_chunk[:, 2]

        # 1. Vectorized gradient at voxel centers
        normal_unnorm = grad_vol[0, :, d_idx, h_idx, w_idx].t()  # (M, 3)
        mag = torch.norm(normal_unnorm, dim=1, keepdim=True)
        stat_mask = (mag <= 1e-5).squeeze(1)
        normal = torch.where(mag > 1e-5, normal_unnorm / mag, torch.zeros_like(normal_unnorm))

        # 3. Construct orthonormal tangent frame (tangent1, tangent2)
        c0 = torch.abs(normal[:, 0]) > 0.1
        norm0 = 1.0 / torch.where(c0, normal[:, 0], torch.ones_like(normal[:, 0]))
        t1_c0 = torch.stack(
            [
                -1.0 * norm0 * (normal[:, 1] + normal[:, 2]),
                norm0 * normal[:, 0],
                norm0 * normal[:, 0],
            ],
            dim=1,
        )

        c1 = (~c0) & (torch.abs(normal[:, 1]) > 0.1)
        norm1 = 1.0 / torch.where(c1, normal[:, 1], torch.ones_like(normal[:, 1]))
        t1_c1 = torch.stack(
            [
                norm1 * normal[:, 1],
                -1.0 * norm1 * (normal[:, 0] + normal[:, 2]),
                norm1 * normal[:, 1],
            ],
            dim=1,
        )

        c2 = (~c0) & (~c1) & (torch.abs(normal[:, 2]) > 0.1)
        norm2 = 1.0 / torch.where(c2, normal[:, 2], torch.ones_like(normal[:, 2]))
        t1_c2 = torch.stack(
            [
                norm2 * normal[:, 2],
                norm2 * normal[:, 2],
                -1.0 * norm2 * (normal[:, 0] + normal[:, 1]),
            ],
            dim=1,
        )

        tangent1 = torch.zeros_like(normal)
        tangent1 = torch.where(c0.unsqueeze(1), t1_c0, tangent1)
        tangent1 = torch.where(c1.unsqueeze(1), t1_c1, tangent1)
        tangent1 = torch.where(c2.unsqueeze(1), t1_c2, tangent1)

        t1_mag = torch.norm(tangent1, dim=1, keepdim=True)
        t1_mag = torch.where(t1_mag > 1e-9, t1_mag, torch.ones_like(t1_mag))
        tangent1 = tangent1 / t1_mag

        tangent2 = torch.cross(normal, tangent1, dim=1)
        t2_mag = torch.norm(tangent2, dim=1, keepdim=True)
        t2_mag = torch.where(t2_mag > 1e-9, t2_mag, torch.ones_like(t2_mag))
        tangent2 = tangent2 / t2_mag

        # 4. Generate 27 neighborhood continuous voxel offsets via V_mat = diag(1/sp) @ D^{-1}
        phys_delta = (
            ui * tangent1.unsqueeze(1)
            + vi * tangent2.unsqueeze(1)
            + zi * normal.unsqueeze(1)
        )  # (M, 27, 3)
        voxel_coords = idx_chunk.to(torch.float32).unsqueeze(1) + torch.matmul(
            phys_delta, v_mat_t.t()
        )
        grid_w = 2.0 * voxel_coords[:, :, 2] / (shape_w - 1) - 1.0
        grid_h = 2.0 * voxel_coords[:, :, 1] / (shape_h - 1) - 1.0
        grid_d = 2.0 * voxel_coords[:, :, 0] / (shape_d - 1) - 1.0
        grid = torch.stack([grid_w, grid_h, grid_d], dim=-1).view(1, -1, 27, 1, 3)

        sampled = grid_sample(
            grad_vol,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        PN = sampled.squeeze(0).squeeze(-1).permute(1, 2, 0).contiguous()  # (M, 27, 3)

        g_mag = torch.norm(PN, dim=-1, keepdim=True)
        g_mag = torch.where(g_mag > 1e-9, g_mag, torch.ones_like(g_mag))
        PN = PN / g_mag

        # 5. Symmetric Weingarten shape matrix solve: C_uv = D_pinv_uv @ PN -> (M, 2, 3)
        C_uv = torch.matmul(D_pinv_uv_t, PN)
        dNdu = C_uv[:, 0, :]
        dNdv = C_uv[:, 1, :]

        a = torch.sum(dNdu * tangent1, dim=1)
        d = torch.sum(dNdv * tangent2, dim=1)
        if opt_mode == "mean":
            H = 0.5 * (a + d)
            H = torch.where(torch.isfinite(H) & (~stat_mask), H, torch.zeros_like(H))
            assert out_h_sub is not None
            out_h_sub[d_idx, h_idx, w_idx] = H
        else:
            b = torch.sum(dNdv * tangent1, dim=1)
            c = torch.sum(dNdu * tangent2, dim=1)
            m = 0.5 * (b + c)
            K = a * d - m * m
            if opt_mode == "gaussian":
                K = torch.where(torch.isfinite(K) & (~stat_mask), K, torch.zeros_like(K))
                assert out_k_sub is not None
                out_k_sub[d_idx, h_idx, w_idx] = K
            else:
                H = 0.5 * (a + d)
                valid_hk = torch.isfinite(H) & torch.isfinite(K) & (~stat_mask)
                H = torch.where(valid_hk, H, torch.zeros_like(H))
                K = torch.where(valid_hk, K, torch.zeros_like(K))
                if out_h_sub is not None:
                    out_h_sub[d_idx, h_idx, w_idx] = H
                if out_k_sub is not None:
                    out_k_sub[d_idx, h_idx, w_idx] = K
                if out_c_sub is not None:
                    out_c_sub[d_idx, h_idx, w_idx] = _classify_hk_8class(H, K)

    del valid_local_t, grad_vol

    def _scatter_full(sub_t: Optional[torch.Tensor]) -> Optional[np.ndarray]:
        if sub_t is None:
            return None
        sub_np = sub_t.cpu().numpy()
        if sub_np.shape == full_shape:
            return sub_np
        full_np = np.zeros(full_shape, dtype=np.float32)
        full_np[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]] = sub_np
        return full_np

    return _package_outputs(
        _scatter_full(out_h_sub),
        _scatter_full(out_k_sub),
        _scatter_full(out_c_sub),
    )
