"""Tensor implementation of the historical DiReCT thickness iteration."""

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor

from .._aot import get_aot_op
from .._torch_compat import grid_sample
from ..bspline_flows import ImageDomain
from ..bspline_flows.spatial_transform import ALIGN_CORNERS
from ..registration import reg_adam_direction
from ..syn.core.smoothing import get_boundary_mask
from . import _kernels
from ._kernels import (
    _BLOCK_SIZE,
    fused_direct_advect_3d,
    fused_direct_grad_force_3d,
    fused_direct_invert_3d,
)
from .forces import (
    binary_contour,
    direct_force,
    gaussian_scalar_fast,
    normalized_probability_gradient,
)
from .regularization import regularize_velocity


@dataclass
class DiReCTResult:
    thickness: Tensor
    velocity: Tensor
    energy_history: List[float]


def _validate_convergence_params(
    convergence_threshold: float | None,
    convergence_window: int,
    min_iterations: int,
) -> None:
    if convergence_threshold is None:
        return
    if float(convergence_threshold) < 0.0 or not math.isfinite(float(convergence_threshold)):
        raise ValueError("convergence_threshold must be a finite non-negative float")
    if int(convergence_window) < 2:
        raise ValueError("convergence_window must be >= 2")
    if int(min_iterations) < 1:
        raise ValueError("min_iterations must be >= 1")


def _has_direct_window_converged(
    e_win: Sequence[float],
    t_win: Sequence[float],
    threshold: float,
) -> bool:
    """Return True when both windowed OLS energy slope and GM thickness slope/step have stabilized."""
    w = len(e_win)
    if w < 2:
        return False
    x_mean = 0.5 * float(w - 1)
    denom_x = sum((float(i) - x_mean) ** 2 for i in range(w))
    if denom_x <= 0.0:
        return False
    e0 = max(abs(float(e_win[0])), 1e-8)
    e_slope = abs(sum((float(i) - x_mean) * (float(e_win[i]) / e0) for i in range(w)) / denom_x)
    if e_slope > threshold:
        return False
    t_mean = max(sum(float(v) for v in t_win) / float(w), 0.25)
    t_slope = abs(sum((float(i) - x_mean) * (float(t_win[i]) / t_mean) for i in range(w)) / denom_x)
    if t_slope > threshold:
        return False
    t_step_max = max(abs(float(t_win[i]) - float(t_win[i - 1])) / t_mean for i in range(1, w))
    return t_step_max <= 3.0 * threshold


class _DirectGridContext:
    """Precomputed normalized sampling grid and physical-to-normalized displacement transform on ``domain``."""

    def __init__(
        self,
        domain: ImageDomain,
        dtype: torch.dtype,
        device: torch.device,
        full_num_voxels: int | None = None,
    ) -> None:
        self.domain = domain
        self.dim = domain.dimension
        self.dtype = dtype
        self.device = device
        if full_num_voxels is not None:
            if int(full_num_voxels) < 1:
                raise ValueError("full_num_voxels must be positive")
            self.mean_denom = float(int(full_num_voxels))
        else:
            self.mean_denom = float(math.prod(domain.torch_size))

        size_t = torch.tensor(domain.size, dtype=dtype, device=device)
        spacing_t = torch.tensor(domain.spacing, dtype=dtype, device=device)
        dir_t = torch.tensor(domain.direction, dtype=dtype, device=device)
        inv_dir = torch.linalg.inv(dir_t)

        # Lazily allocated normalized base grid [-1, 1] of shape (1, *torch_size, dim);
        # skipped completely on 3-D float32 fused GPU runs (saves ~95 MB at 1 mm^3).
        self._denom = (size_t - 1.0).clamp_min(1.0)
        self._base_grid: Optional[Tensor] = None

        # Linear map from physical displacement u (x,y[,z] mm) to normalized grid offset:
        # delta_norm = diag(2 / ((size - 1) * spacing)) @ D^{-1} @ u
        scale_vec = 2.0 / (self._denom * spacing_t)
        u_mat = scale_vec.unsqueeze(-1) * inv_dir  # (dim, dim)
        off_diag = u_mat - torch.diag(torch.diagonal(u_mat))
        self.is_diagonal = bool(float(off_diag.abs().max().item()) <= 1e-7)
        self.u_scale = torch.diagonal(u_mat).contiguous()
        self.u_mat_t = u_mat.T.contiguous()

        # Continuous voxel offset matrix M_vox = diag(1 / spacing) @ D^{-1} (row d = 0 if size[d] <= 1)
        # plus inv_spacing = 1 / spacing, packed into 12 float32 scalars for 3-D fused GPU kernels.
        self._m_vox_inv_sp_buf: Optional[Tensor] = None
        if self.dim == 3:
            dir_np = np.asarray(domain.direction, dtype=np.float64)
            inv_dir_np = np.linalg.inv(dir_np)
            m_vox_np = np.zeros((3, 3), dtype=np.float64)
            inv_sp_np = np.zeros((3,), dtype=np.float64)
            for d in range(3):
                inv_sp_np[d] = 1.0 / float(domain.spacing[d])
                if int(domain.size[d]) > 1:
                    m_vox_np[d, :] = inv_dir_np[d, :] * inv_sp_np[d]
            packed12 = np.concatenate([m_vox_np.reshape(9), inv_sp_np], axis=0).astype(np.float32)
            self._m_vox_inv_sp_buf = torch.from_numpy(packed12).to(
                device=device, dtype=torch.float32
            ).contiguous()

        # Precomputed boundary mask (lazy for fallback) and inverse-spacing vector
        self._boundary_mask_cf: Optional[Tensor] = None
        self.inv_spacing_cf = (1.0 / spacing_t).view((1, self.dim) + (1,) * self.dim).contiguous()
        self.one_scalar = torch.ones((), dtype=dtype, device=device)

        # Lazily allocated reusable workspace buffers
        self._grid_buf: Optional[Tensor] = None
        self._error_buf: Optional[Tensor] = None
        self._work_field_buf: Optional[Tensor] = None
        self._scalar_buf: Optional[Tensor] = None
        self._clip_buf: Optional[Tensor] = None
        self._block_stats_buf: Optional[Tensor] = None
        self._energy_blocks_buf: Optional[Tensor] = None
        self._invert_state_buf: Optional[Tensor] = None
        self._smooth_buf: Optional[Tensor] = None
        self._gauss_scratch_1ch: Optional[Tensor] = None
        self._gauss_scratch_3ch: Optional[Tensor] = None

    @property
    def base_grid(self) -> Tensor:
        if self._base_grid is None:
            axes = [torch.arange(n, dtype=self.dtype, device=self.device) for n in self.domain.torch_size]
            torch_coords = torch.meshgrid(*axes, indexing="ij")
            itk_index = torch.stack(tuple(reversed(torch_coords)), dim=-1)
            self._base_grid = (2.0 * itk_index / self._denom - 1.0).unsqueeze(0).contiguous()
        return self._base_grid

    @property
    def boundary_mask_cf(self) -> Tensor:
        if self._boundary_mask_cf is None:
            bmask_zyx = get_boundary_mask(self.domain.torch_size, self.device, self.dtype)
            self._boundary_mask_cf = bmask_zyx.movedim(-1, 1).contiguous()
        return self._boundary_mask_cf

    def _ensure_fused_workspace(self) -> None:
        t_size = self.domain.torch_size
        if self._error_buf is None:
            self._error_buf = torch.empty((1, self.dim) + t_size, dtype=self.dtype, device=self.device)
        if self._scalar_buf is None:
            self._scalar_buf = torch.empty((1, 1) + t_size, dtype=self.dtype, device=self.device)
        if self._block_stats_buf is None:
            n_vox = int(math.prod(t_size))
            n_blocks = max(1, (n_vox + _BLOCK_SIZE - 1) // _BLOCK_SIZE)
            self._block_stats_buf = torch.empty((n_blocks, 2), dtype=torch.float32, device=self.device)
            self._energy_blocks_buf = torch.empty((n_blocks,), dtype=torch.float32, device=self.device)
            self._invert_state_buf = torch.empty((3,), dtype=torch.float32, device=self.device)
        if self._smooth_buf is None:
            self._smooth_buf = torch.empty((1, 1) + t_size, dtype=self.dtype, device=self.device)
            self._gauss_scratch_1ch = torch.empty((1, 1) + t_size, dtype=self.dtype, device=self.device)
            self._gauss_scratch_3ch = torch.empty((1, self.dim) + t_size, dtype=self.dtype, device=self.device)

    def _ensure_workspace(self) -> None:
        if self._grid_buf is not None:
            return
        t_size = self.domain.torch_size
        self._grid_buf = torch.empty((1,) + t_size + (self.dim,), dtype=self.dtype, device=self.device)
        if self._error_buf is None:
            self._error_buf = torch.empty((1, self.dim) + t_size, dtype=self.dtype, device=self.device)
        self._work_field_buf = torch.empty((1, self.dim) + t_size, dtype=self.dtype, device=self.device)
        if self._scalar_buf is None:
            self._scalar_buf = torch.empty((1, 1) + t_size, dtype=self.dtype, device=self.device)
        self._clip_buf = torch.empty((1, 1) + t_size, dtype=self.dtype, device=self.device)

    def sampling_grid(self, displacement: Tensor, out: Optional[Tensor] = None) -> Tensor:
        u_last = displacement.movedim(1, -1)
        if out is None:
            if self.is_diagonal:
                return self.base_grid + u_last * self.u_scale
            return self.base_grid + torch.matmul(u_last, self.u_mat_t)
        if self.is_diagonal:
            torch.mul(u_last, self.u_scale, out=out)
        else:
            torch.matmul(u_last, self.u_mat_t, out=out)
        out.add_(self.base_grid)
        return out


def _invert_with_ctx(
    field: Tensor,
    initial: Tensor,
    ctx: _DirectGridContext,
    iterations: int,
    max_error_threshold: float = 0.1,
    mean_error_threshold: float = 0.001,
    full_num_voxels: int | None = None,
    *,
    inplace: bool = False,
) -> Tensor:
    """Exact channel-first ITK fixed-point displacement inversion with preallocated workspace buffers."""
    if full_num_voxels is not None and int(full_num_voxels) < 1:
        raise ValueError("full_num_voxels must be positive")
    mean_denom = float(int(full_num_voxels)) if full_num_voxels is not None else ctx.mean_denom
    v = initial if inplace else initial.clone()
    if not v.is_contiguous():
        v = v.contiguous()

    fused_v = fused_direct_invert_3d(
        field,
        v,
        ctx,
        iterations,
        max_error_threshold,
        mean_error_threshold,
        mean_denom,
    )
    if fused_v is not None:
        return fused_v

    ctx._ensure_workspace()
    max_err = float("inf")
    mean_err = float("inf")
    for iteration in range(iterations):
        if iteration > 0 and (max_err <= max_error_threshold or mean_err <= mean_error_threshold):
            break
        coords_norm = ctx.sampling_grid(v, out=ctx._grid_buf)
        fwd_at_inv = grid_sample(field, coords_norm, mode="bilinear", padding_mode="border", align_corners=ALIGN_CORNERS)
        error = torch.add(v, fwd_at_inv, out=ctx._error_buf)
        del fwd_at_inv
        torch.mul(error, ctx.inv_spacing_cf, out=ctx._work_field_buf)
        ctx._work_field_buf.square_()
        scaled_norm = torch.sum(ctx._work_field_buf, dim=1, keepdim=True, out=ctx._scalar_buf)
        scaled_norm.sqrt_()
        max_err, mean_err = torch.stack([scaled_norm.amax(), scaled_norm.sum() / mean_denom]).tolist()

        epsilon = 0.75 if iteration == 0 else 0.5
        clip_threshold = epsilon * max_err
        torch.clamp_min(scaled_norm, 1e-10, out=ctx._clip_buf)
        torch.div(clip_threshold, ctx._clip_buf, out=ctx._clip_buf)
        torch.where(scaled_norm > clip_threshold, ctx._clip_buf, ctx.one_scalar, out=ctx._clip_buf)
        ctx._clip_buf.mul_(epsilon)
        torch.mul(ctx._clip_buf, error, out=ctx._work_field_buf)
        v.sub_(ctx._work_field_buf)
        v.mul_(ctx.boundary_mask_cf)
    return v


def _invert(
    field: Tensor,
    initial: Tensor,
    domain: ImageDomain,
    iterations: int,
    ctx: Optional[_DirectGridContext] = None,
) -> Tensor:
    if ctx is None:
        ctx = _DirectGridContext(domain, field.dtype, field.device)
    return _invert_with_ctx(field, initial, ctx, iterations)


@torch.no_grad()
def direct_cortical_thickness(
    segmentation: Tensor,
    gray_probability: Tensor,
    white_probability: Tensor,
    domain: ImageDomain,
    *,
    gray_label: int = 2,
    white_label: int = 3,
    iterations: int = 45,
    gradient_step: float = 0.025,
    integration_points: int = 10,
    thickness_prior: float = 10.0,
    smoothing_sigma: float = 1.0,
    velocity_smoothing_variance: float = 1.5,
    inverse_iterations: int = 20,
    optimizer: str = "direct",
    regularizer: str = "gaussian",
    adam_betas: Tuple[float, float] = (0.9, 0.999),
    adam_eps: float = 1e-8,
    verbose: bool = False,
    full_num_voxels: int | None = None,
    convergence_threshold: float | None = None,
    convergence_window: int = 5,
    min_iterations: int = 10,
) -> DiReCTResult:
    """Estimate cortical thickness from a hard segmentation and GM/WM probabilities."""
    expected_image_shape = (1, 1) + domain.torch_size
    for name, value in (("segmentation", segmentation), ("gray_probability", gray_probability),
                        ("white_probability", white_probability)):
        if tuple(value.shape) != expected_image_shape:
            raise ValueError(f"{name} must have shape {expected_image_shape}")
    if optimizer not in ("direct", "reg_adam"):
        raise ValueError("optimizer must be 'direct' or 'reg_adam'")
    if iterations < 1 or integration_points < 1:
        raise ValueError("iterations and integration_points must be positive")
    _validate_convergence_params(convergence_threshold, convergence_window, min_iterations)

    dtype, device = gray_probability.dtype, gray_probability.device
    gray_probability = gray_probability.contiguous()
    white_probability = white_probability.contiguous()
    ctx = _DirectGridContext(domain, dtype, device, full_num_voxels=full_num_voxels)

    gray_mask = (segmentation == gray_label).to(dtype).contiguous()
    white_mask = (segmentation == white_label).to(dtype)
    matter_mask = ((gray_mask + white_mask) > 0).to(dtype)
    matter_contour = binary_contour(matter_mask)
    white_contour = binary_contour(white_mask).contiguous()
    active = ((segmentation != 0) & ((white_contour > 0) | (matter_contour > 0) | (gray_mask > 0))).to(dtype).contiguous()
    gm_vox_denom = gray_mask.sum().clamp_min(1)
    gm_denom = gm_vox_denom * float(integration_points)
    ones_img = torch.ones_like(gray_probability)
    zeros_img = torch.zeros_like(gray_probability)

    field_shape = (1, domain.dimension) + domain.torch_size
    velocity = torch.zeros(field_shape, dtype=dtype, device=device)
    integrated = torch.zeros_like(velocity)
    thickness = torch.zeros_like(gray_probability)
    forward_increment = torch.zeros_like(velocity)
    inverse_field = torch.zeros_like(velocity)
    inverse_increment = torch.zeros_like(velocity)
    hit_total = torch.zeros((1, 2) + domain.torch_size, dtype=dtype, device=device)
    hit = hit_total[:, 0:1]
    total = hit_total[:, 1:2]
    warped_white_buf: Optional[Tensor] = None
    ct_buf: Optional[Tensor] = None
    energy_steps = torch.empty((iterations,), dtype=dtype, device=device)
    thk_steps = (
        torch.empty((iterations,), dtype=dtype, device=device)
        if convergence_threshold is not None
        else None
    )
    conv_win = int(convergence_window)
    conv_check_start = max(int(min_iterations), conv_win)
    completed_iters = iterations
    adam_state = None
    fused_checked = False
    use_fused = False

    for outer in range(iterations):
        forward_increment.zero_()
        inverse_field.zero_()
        energy = torch.zeros((), dtype=dtype, device=device)

        if not fused_checked:
            if domain.dimension == 3 and _kernels._can_use_3d_f32_kernel(gray_probability):
                warped_white_buf = torch.empty_like(gray_probability)
                use_fused = fused_direct_advect_3d(
                    inverse_field,
                    inverse_increment,
                    white_probability,
                    white_contour,
                    gray_mask,
                    active,
                    integrated,
                    velocity,
                    thickness,
                    hit,
                    total,
                    warped_white_buf,
                    ctx,
                    0,
                )
            fused_checked = True
            if use_fused:
                # Complete point == 0 of outer == 0 using the already-executed advection step
                # (inverse_field and integrated are identically zero at outer == 0, point == 0).
                fused_direct_grad_force_3d(
                    warped_white_buf,
                    gray_probability,
                    gray_mask,
                    forward_increment,
                    energy,
                    ctx,
                    smoothing_sigma=smoothing_sigma,
                    gradient_step=gradient_step,
                )
                start_point = 1
            else:
                warped_white_buf = None
                ct_buf = torch.empty((1, 2) + domain.torch_size, dtype=dtype, device=device)
                ct_buf[:, 0:1].copy_(white_contour)
                ctx._ensure_workspace()
                inverse_increment.zero_()
                hit.zero_()
                total.zero_()
                start_point = 0
        else:
            start_point = 0
            if not use_fused:
                inverse_increment.zero_()
                hit.zero_()
                total.zero_()

        if use_fused:
            for point in range(start_point, integration_points):
                inc_src = inverse_increment if point == 0 else velocity
                fused_direct_advect_3d(
                    inverse_field,
                    inc_src,
                    white_probability,
                    white_contour,
                    gray_mask,
                    active,
                    integrated,
                    velocity,
                    thickness,
                    hit,
                    total,
                    warped_white_buf,
                    ctx,
                    point,
                )
                fused_direct_grad_force_3d(
                    warped_white_buf,
                    gray_probability,
                    gray_mask,
                    forward_increment,
                    energy,
                    ctx,
                    smoothing_sigma=smoothing_sigma,
                    gradient_step=gradient_step,
                )
                if outer > 0 and point > 0:
                    integrated = _invert_with_ctx(inverse_field, integrated, ctx, inverse_iterations, inplace=True)
                    inverse_field = _invert_with_ctx(integrated, inverse_field, ctx, inverse_iterations, inplace=True)
        else:
            for point in range(start_point, integration_points):
                comp_grid = ctx.sampling_grid(inverse_field, out=ctx._grid_buf)
                step_disp = grid_sample(
                    inverse_increment, comp_grid, mode="bilinear", padding_mode="border", align_corners=ALIGN_CORNERS
                )
                inverse_field.add_(step_disp)
                del step_disp

                inv_grid = ctx.sampling_grid(inverse_field, out=ctx._grid_buf)
                warped_white = grid_sample(
                    white_probability, inv_grid, mode="bilinear", padding_mode="border", align_corners=ALIGN_CORNERS
                )
                if point > 0:
                    warped_ct = grid_sample(
                        ct_buf,
                        inv_grid,
                        mode="bilinear",
                        padding_mode="zeros",
                        align_corners=ALIGN_CORNERS,
                    )

                gradient = normalized_probability_gradient(
                    warped_white, sigma=smoothing_sigma, spacing=domain.spacing
                )
                force = direct_force(
                    warped_white, gray_probability, gray_mask, gradient, gradient_step
                )
                forward_increment.add_(force)
                energy.add_(((warped_white - gray_probability).abs() * gray_mask).sum())

                if point == 0:
                    hit.copy_(white_contour)
                    norm = torch.linalg.vector_norm(integrated, dim=1, keepdim=True)
                    thickness.copy_(norm * white_contour)
                    ct_buf[:, 1:2].copy_(thickness)
                    total.copy_(thickness)
                    integrated.zero_()
                else:
                    hit.add_(warped_ct[:, 0:1] * gray_mask)
                    total.add_(warped_ct[:, 1:2] * gray_mask)
                    del warped_ct

                inverse_field.mul_(active)
                velocity.mul_(active)
                integrated.mul_(active)
                torch.mul(velocity, active, out=inverse_increment)
                if outer > 0 and point > 0:
                    integrated = _invert_with_ctx(inverse_field, integrated, ctx, inverse_iterations, inplace=True)
                    inverse_field = _invert_with_ctx(integrated, inverse_field, ctx, inverse_iterations, inplace=True)

        # ANTs uses this parameter as variance here, but sigma for the gradient.
        # See direct/README.md for the distinct smoothing conventions.
        ht_out = ctx._error_buf[:, :2] if (ctx._error_buf is not None and ctx._error_buf.shape[1] >= 2) else None
        ht_scratch = (
            ctx._gauss_scratch_3ch[:, :2]
            if (ctx._gauss_scratch_3ch is not None and ctx._gauss_scratch_3ch.shape[1] >= 2)
            else None
        )
        smooth_ht = gaussian_scalar_fast(
            hit_total, smoothing_sigma ** 0.5, maximum_error=0.01, out=ht_out, scratch=ht_scratch
        )
        smooth_hit = smooth_ht[:, 0:1]
        smooth_total = smooth_ht[:, 1:2]
        estimate = torch.where(
            smooth_hit > 0.001,
            (smooth_total / smooth_hit.clamp_min(0.001)).clamp_min(0),
            zeros_img,
        ) * gray_mask
        thickness.copy_(estimate)

        update = forward_increment
        if optimizer == "reg_adam":
            adam_state, update_last = reg_adam_direction(
                update.movedim(1, -1), adam_state, betas=adam_betas, eps=adam_eps
            )
            update = update_last.movedim(-1, 1)
        velocity.add_(update)
        if thickness_prior > 0:
            fraction = (float(thickness_prior) / thickness.clamp_min(1e-6)).clamp(max=1.0)
            velocity.mul_(torch.where(gray_mask > 0, fraction.square(), ones_img))
        velocity = regularize_velocity(
            velocity,
            mode=regularizer,
            variance=velocity_smoothing_variance,
            spacing=domain.spacing,
            scratch=ctx._gauss_scratch_3ch,
        )

        # Tensor reduction order differs from ANTs sequential float accumulation.
        # Energy agreement alone is not a thickness-parity check (direct/README.md).
        step_energy = energy / gm_denom
        energy_steps[outer] = step_energy
        if verbose:
            print(f"DiReCT iteration {outer + 1}/{iterations}: energy={float(step_energy.item()):.8g}")
        if convergence_threshold is not None and thk_steps is not None:
            thk_steps[outer] = thickness[0, 0].sum() / gm_vox_denom
            if outer + 1 >= conv_check_start:
                w0 = outer + 1 - conv_win
                e_win = energy_steps[w0 : outer + 1].detach().cpu().tolist()
                t_win = thk_steps[w0 : outer + 1].detach().cpu().tolist()
                if _has_direct_window_converged(e_win, t_win, float(convergence_threshold)):
                    completed_iters = outer + 1
                    break

    energy_history = [float(v) for v in energy_steps[:completed_iters].tolist()]
    return DiReCTResult(thickness=thickness, velocity=velocity, energy_history=energy_history)


def _pack_1d_gaussian_table(
    sigmas: Sequence[float],
    device: torch.device,
    maximum_error: Optional[float] = None,
) -> Tuple[Tensor, Tensor, bool]:
    """Pack per-item 1-D discrete Bessel Gaussian kernels into ``(B, 2*R_max+1)`` float32 + ``(B,)`` int32."""
    from ..syn.core.smoothing import get_cached_gaussian_kernel_1d

    b_count = len(sigmas)
    kernels_1d: list[Optional[Tensor]] = []
    radii_list: list[int] = []
    max_r = 0
    any_active = False
    for sig in sigmas:
        if sig > 0.0:
            w = (
                get_cached_gaussian_kernel_1d(
                    float(sig), device, torch.float32, maximum_error=maximum_error
                )
                .reshape(-1)
                .contiguous()
            )
            r = int(w.numel() // 2)
            kernels_1d.append(w)
            radii_list.append(r)
            if r > max_r:
                max_r = r
            any_active = True
        else:
            kernels_1d.append(None)
            radii_list.append(0)

    w_stride = 2 * max_r + 1
    weights_2d = torch.zeros((b_count, w_stride), dtype=torch.float32, device=device)
    for b_idx, w in enumerate(kernels_1d):
        if w is not None:
            weights_2d[b_idx, : w.numel()].copy_(w)
        else:
            weights_2d[b_idx, 0] = 1.0
    radii_t = torch.tensor(radii_list, dtype=torch.int32, device=device)
    return weights_2d.contiguous(), radii_t.contiguous(), any_active


def _run_batched_separable_conv1d(
    conv_fn,
    src: Tensor,
    dst: Tensor,
    scratch: Tensor,
    axis_tables: Sequence[Tuple[Tensor, Tensor, bool]],
    dims_batch: Tensor,
) -> Tensor:
    """Execute up to 3 separable 1-D replicate-clamped convolutions per item with zero transposes."""
    active_axes = [(ax, w2d, rad) for ax, (w2d, rad, is_act) in enumerate(axis_tables) if is_act]
    if not active_axes:
        if dst.data_ptr() != src.data_ptr():
            dst.copy_(src)
        return dst

    b_sz, ch, z_max, y_max, x_max = (int(s) for s in src.shape)
    n_passes = len(active_axes)
    cur_in = src.clone() if (n_passes == 3 and src.data_ptr() == dst.data_ptr()) else src
    for pass_idx, (ax, w2d, rad) in enumerate(active_axes):
        rem = n_passes - 1 - pass_idx
        cur_out = dst if (rem % 2 == 0) else scratch
        conv_fn(cur_in, w2d, rad, dims_batch, cur_out, b_sz, ch, z_max, y_max, x_max, int(ax))
        cur_in = cur_out
    return dst


@torch.no_grad()
def direct_cortical_thickness_batch(
    segmentation: Tensor,
    gray_probability: Tensor,
    white_probability: Tensor,
    domains: Sequence[ImageDomain],
    *,
    gray_label: int = 2,
    white_label: int = 3,
    iterations: int = 45,
    gradient_step: float = 0.025,
    integration_points: int = 10,
    thickness_prior: float = 10.0,
    smoothing_sigma: float = 1.0,
    velocity_smoothing_variance: float = 1.5,
    inverse_iterations: int = 20,
    optimizer: str = "direct",
    regularizer: str = "gaussian",
    adam_betas: Tuple[float, float] = (0.9, 0.999),
    adam_eps: float = 1e-8,
    verbose: bool = False,
    full_num_voxels: Optional[Sequence[Optional[int]]] = None,
    convergence_threshold: float | None = None,
    convergence_window: int = 5,
    min_iterations: int = 10,
) -> List[DiReCTResult]:
    """Independent-batch 3-D DiReCT solver over ``(B, 1, Z_max, Y_max, X_max)`` with zero cross-item coupling."""
    b_count = len(domains)
    if b_count == 0:
        return []
    if optimizer not in ("direct", "reg_adam"):
        raise ValueError("optimizer must be 'direct' or 'reg_adam'")
    if regularizer not in ("gaussian", "sobolev", "dsti", "none"):
        raise ValueError("regularizer must be 'gaussian', 'sobolev', 'dsti', or 'none'")
    if iterations < 1 or integration_points < 1:
        raise ValueError("iterations and integration_points must be positive")
    _validate_convergence_params(convergence_threshold, convergence_window, min_iterations)
    if segmentation.ndim != 5 or segmentation.shape[0] != b_count or segmentation.shape[1] != 1:
        raise ValueError("segmentation must have shape (B, 1, Z_max, Y_max, X_max)")
    if gray_probability.shape != segmentation.shape or white_probability.shape != segmentation.shape:
        raise ValueError("gray_probability and white_probability must match segmentation shape")

    device = gray_probability.device
    dtype = gray_probability.dtype
    can_use_aot = (
        dtype == torch.float32
        and _kernels.custom_kernels_enabled()
        and all(dom.dimension == 3 for dom in domains)
        and get_aot_op(device, "direct_advect_batch_3d") is not None
    )
    if not can_use_aot:
        out_list: List[DiReCTResult] = []
        for b_idx, dom in enumerate(domains):
            nz_b, ny_b, nx_b = dom.torch_size
            fnv_b = full_num_voxels[b_idx] if full_num_voxels is not None else None
            out_list.append(
                direct_cortical_thickness(
                    segmentation[b_idx : b_idx + 1, :, :nz_b, :ny_b, :nx_b].contiguous(),
                    gray_probability[b_idx : b_idx + 1, :, :nz_b, :ny_b, :nx_b].contiguous(),
                    white_probability[b_idx : b_idx + 1, :, :nz_b, :ny_b, :nx_b].contiguous(),
                    dom,
                    gray_label=gray_label,
                    white_label=white_label,
                    iterations=iterations,
                    gradient_step=gradient_step,
                    integration_points=integration_points,
                    thickness_prior=thickness_prior,
                    smoothing_sigma=smoothing_sigma,
                    velocity_smoothing_variance=velocity_smoothing_variance,
                    inverse_iterations=inverse_iterations,
                    optimizer=optimizer,
                    regularizer=regularizer,
                    adam_betas=adam_betas,
                    adam_eps=adam_eps,
                    verbose=verbose,
                    full_num_voxels=fnv_b,
                    convergence_threshold=convergence_threshold,
                    convergence_window=convergence_window,
                    min_iterations=min_iterations,
                )
            )
        return out_list

    conv_batch_fn = get_aot_op(device, "conv1d_batch_3d_cf")
    contour_batch_fn = get_aot_op(device, "direct_binary_contour_batch_3d")
    invert_batch_fn = get_aot_op(device, "direct_invert_batch_3d")
    advect_batch_fn = get_aot_op(device, "direct_advect_batch_3d")
    grad_force_batch_fn = get_aot_op(device, "direct_grad_force_batch_3d")
    post_update_batch_fn = get_aot_op(device, "direct_post_update_batch_3d")
    zero_bdy_batch_fn = get_aot_op(device, "direct_zero_boundary_batch_3d")

    _, _, z_max, y_max, x_max = (int(s) for s in segmentation.shape)
    segmentation = segmentation.contiguous()
    gray_probability = gray_probability.contiguous()
    white_probability = white_probability.contiguous()

    dims_np = np.zeros((b_count, 3), dtype=np.int32)
    m_vox_np = np.zeros((b_count, 12), dtype=np.float32)
    denoms_np = np.zeros((b_count,), dtype=np.float32)
    grad_sigmas_axes: list[list[float]] = [[], [], []]

    for b_idx, dom in enumerate(domains):
        nz_b, ny_b, nx_b = (int(s) for s in dom.torch_size)
        if nz_b > z_max or ny_b > y_max or nx_b > x_max:
            raise ValueError("Item domain torch_size exceeds padded batch spatial extent")
        dims_np[b_idx, 0] = nz_b
        dims_np[b_idx, 1] = ny_b
        dims_np[b_idx, 2] = nx_b

        fnv_b = full_num_voxels[b_idx] if full_num_voxels is not None else None
        if fnv_b is not None:
            if int(fnv_b) < 1:
                raise ValueError("full_num_voxels must be positive")
            denoms_np[b_idx] = float(int(fnv_b))
        else:
            denoms_np[b_idx] = float(nz_b * ny_b * nx_b)

        dir_np = np.asarray(dom.direction, dtype=np.float64)
        inv_dir_np = np.linalg.inv(dir_np)
        mv = np.zeros((3, 3), dtype=np.float64)
        inv_sp = np.zeros((3,), dtype=np.float64)
        for d in range(3):
            inv_sp[d] = 1.0 / float(dom.spacing[d])
            if int(dom.size[d]) > 1:
                mv[d, :] = inv_dir_np[d, :] * inv_sp[d]
        m_vox_np[b_idx, :9] = mv.reshape(9).astype(np.float32)
        m_vox_np[b_idx, 9:12] = inv_sp.astype(np.float32)

        sigs_b = _kernels._resolve_gaussian_sigma_list(smoothing_sigma, dom.spacing, "physical", 3)
        for ax in range(3):
            grad_sigmas_axes[ax].append(float(sigs_b[ax]))

    dims_batch = torch.from_numpy(dims_np).to(device=device, dtype=torch.int32).contiguous()
    m_vox_batch = torch.from_numpy(m_vox_np).to(device=device, dtype=torch.float32).contiguous()
    mean_denoms = torch.from_numpy(denoms_np).to(device=device, dtype=torch.float32).contiguous()

    grad_tables = [
        _pack_1d_gaussian_table(grad_sigmas_axes[ax], device) for ax in range(3)
    ]
    ht_sigma = float(smoothing_sigma) ** 0.5
    ht_table_1d = _pack_1d_gaussian_table([ht_sigma] * b_count, device, maximum_error=0.01)
    ht_tables = [ht_table_1d, ht_table_1d, ht_table_1d]

    vel_sigma = math.sqrt(max(float(velocity_smoothing_variance), 0.0))
    vel_table_1d = _pack_1d_gaussian_table([vel_sigma] * b_count, device, maximum_error=0.001)
    vel_tables = [vel_table_1d, vel_table_1d, vel_table_1d]

    gray_mask = (segmentation == gray_label).to(dtype).contiguous()
    white_mask = (segmentation == white_label).to(dtype).contiguous()
    for b_idx in range(b_count):
        nz_b, ny_b, nx_b = int(dims_np[b_idx, 0]), int(dims_np[b_idx, 1]), int(dims_np[b_idx, 2])
        if nz_b < z_max:
            gray_mask[b_idx, :, nz_b:] = 0.0
            white_mask[b_idx, :, nz_b:] = 0.0
        if ny_b < y_max:
            gray_mask[b_idx, :, :, ny_b:] = 0.0
            white_mask[b_idx, :, :, ny_b:] = 0.0
        if nx_b < x_max:
            gray_mask[b_idx, :, :, :, nx_b:] = 0.0
            white_mask[b_idx, :, :, :, nx_b:] = 0.0

    matter_mask = ((gray_mask + white_mask) > 0).to(dtype).contiguous()
    matter_contour = torch.empty_like(matter_mask)
    white_contour = torch.empty_like(white_mask)
    contour_batch_fn(matter_mask, dims_batch, matter_contour)
    contour_batch_fn(white_mask, dims_batch, white_contour)
    active = (
        (segmentation != 0) & ((white_contour > 0) | (matter_contour > 0) | (gray_mask > 0))
    ).to(dtype).contiguous()
    for b_idx in range(b_count):
        nz_b, ny_b, nx_b = int(dims_np[b_idx, 0]), int(dims_np[b_idx, 1]), int(dims_np[b_idx, 2])
        if nz_b < z_max:
            active[b_idx, :, nz_b:] = 0.0
        if ny_b < y_max:
            active[b_idx, :, :, ny_b:] = 0.0
        if nx_b < x_max:
            active[b_idx, :, :, :, nx_b:] = 0.0

    gm_vox_denom = torch.stack(
        [
            gray_mask[b_idx, 0, : int(dims_np[b_idx, 0]), : int(dims_np[b_idx, 1]), : int(dims_np[b_idx, 2])]
            .sum()
            .clamp_min(1.0)
            for b_idx in range(b_count)
        ]
    )
    gm_denom = gm_vox_denom * float(integration_points)

    field_shape = (b_count, 3, z_max, y_max, x_max)
    velocity = torch.zeros(field_shape, dtype=dtype, device=device)
    integrated = torch.zeros_like(velocity)
    thickness = torch.zeros_like(gray_probability)
    forward_increment = torch.zeros_like(velocity)
    inverse_field = torch.zeros_like(velocity)
    zero_increment = torch.zeros_like(velocity)
    err_buf = torch.empty_like(velocity)
    vel_smooth_buf = torch.empty_like(velocity)
    vel_scratch_buf = torch.empty_like(velocity)
    snorm_buf = torch.empty_like(gray_probability)
    warped_white_buf = torch.empty_like(gray_probability)
    smooth_buf = torch.empty_like(gray_probability)
    scratch_1ch = torch.empty_like(gray_probability)

    hit = torch.zeros_like(gray_probability)
    total = torch.zeros_like(gray_probability)
    hit_total = torch.empty((b_count, 2, z_max, y_max, x_max), dtype=dtype, device=device)
    ht_smooth = torch.empty_like(hit_total)
    ht_scratch = torch.empty_like(hit_total)

    energy_batch = torch.zeros((b_count,), dtype=dtype, device=device)
    energy_steps = torch.empty((b_count, iterations), dtype=dtype, device=device)
    thk_steps = (
        torch.empty((b_count, iterations), dtype=dtype, device=device)
        if convergence_threshold is not None
        else None
    )
    frozen_results: List[Optional[DiReCTResult]] = [None] * b_count
    active_dims_np = dims_np.copy()
    conv_win = int(convergence_window)
    conv_check_start = max(int(min_iterations), conv_win)
    completed_iters = iterations
    adam_states: list = [None for _ in range(b_count)]

    for outer in range(iterations):
        forward_increment.zero_()
        inverse_field.zero_()
        energy_batch.zero_()

        for point in range(integration_points):
            inc_src = zero_increment if point == 0 else velocity
            advect_batch_fn(
                inverse_field,
                inc_src,
                white_probability,
                white_contour,
                gray_mask,
                active,
                m_vox_batch,
                dims_batch,
                integrated,
                velocity,
                thickness,
                hit,
                total,
                warped_white_buf,
                int(point),
            )
            _run_batched_separable_conv1d(
                conv_batch_fn, warped_white_buf, smooth_buf, scratch_1ch, grad_tables, dims_batch
            )
            grad_force_batch_fn(
                smooth_buf,
                warped_white_buf,
                gray_probability,
                gray_mask,
                m_vox_batch,
                dims_batch,
                forward_increment,
                energy_batch,
                float(gradient_step),
            )
            if outer > 0 and point > 0:
                invert_batch_fn(
                    inverse_field,
                    integrated,
                    m_vox_batch,
                    dims_batch,
                    mean_denoms,
                    err_buf,
                    snorm_buf,
                    int(inverse_iterations),
                    0.1,
                    0.001,
                )
                invert_batch_fn(
                    integrated,
                    inverse_field,
                    m_vox_batch,
                    dims_batch,
                    mean_denoms,
                    err_buf,
                    snorm_buf,
                    int(inverse_iterations),
                    0.1,
                    0.001,
                )

        hit_total[:, 0:1].copy_(hit)
        hit_total[:, 1:2].copy_(total)
        _run_batched_separable_conv1d(
            conv_batch_fn, hit_total, ht_smooth, ht_scratch, ht_tables, dims_batch
        )

        update_src = forward_increment
        if optimizer == "reg_adam":
            update_src = err_buf
            update_src.zero_()
            for b_idx in range(b_count):
                if frozen_results[b_idx] is not None:
                    continue
                nz_b, ny_b, nx_b = int(dims_np[b_idx, 0]), int(dims_np[b_idx, 1]), int(dims_np[b_idx, 2])
                sub_upd = forward_increment[b_idx : b_idx + 1, :, :nz_b, :ny_b, :nx_b]
                adam_states[b_idx], upd_last = reg_adam_direction(
                    sub_upd.movedim(1, -1), adam_states[b_idx], betas=adam_betas, eps=adam_eps
                )
                update_src[b_idx : b_idx + 1, :, :nz_b, :ny_b, :nx_b].copy_(upd_last.movedim(-1, 1))

        post_update_batch_fn(
            ht_smooth[:, 0:1],
            ht_smooth[:, 1:2],
            gray_mask,
            update_src,
            dims_batch,
            thickness,
            velocity,
            float(thickness_prior),
        )

        if velocity_smoothing_variance <= 0.0 or regularizer == "none":
            zero_bdy_batch_fn(velocity, dims_batch)
        elif regularizer == "gaussian":
            _run_batched_separable_conv1d(
                conv_batch_fn, velocity, vel_smooth_buf, vel_scratch_buf, vel_tables, dims_batch
            )
            if velocity_smoothing_variance < 0.5:
                w_blend = 1.0 - float(velocity_smoothing_variance) / 0.5
                vel_smooth_buf.mul_(w_blend).add_(velocity, alpha=1.0 - w_blend)
            zero_bdy_batch_fn(vel_smooth_buf, dims_batch)
            velocity, vel_smooth_buf = vel_smooth_buf, velocity
        else:
            for b_idx, dom in enumerate(domains):
                if frozen_results[b_idx] is not None:
                    continue
                nz_b, ny_b, nx_b = int(dims_np[b_idx, 0]), int(dims_np[b_idx, 1]), int(dims_np[b_idx, 2])
                sub_v = velocity[b_idx : b_idx + 1, :, :nz_b, :ny_b, :nx_b].contiguous()
                reg_v = regularize_velocity(
                    sub_v, mode=regularizer, variance=velocity_smoothing_variance, spacing=dom.spacing
                )
                velocity[b_idx : b_idx + 1, :, :nz_b, :ny_b, :nx_b].copy_(reg_v)

        step_e = energy_batch / gm_denom
        energy_steps[:, outer] = step_e
        if verbose:
            mean_e = float(step_e.mean().item())
            print(f"Batched DiReCT iteration {outer + 1}/{iterations} (B={b_count}): mean_energy={mean_e:.8g}")

        if convergence_threshold is not None and thk_steps is not None:
            for b_idx in range(b_count):
                if frozen_results[b_idx] is not None:
                    continue
                nz_b, ny_b, nx_b = int(dims_np[b_idx, 0]), int(dims_np[b_idx, 1]), int(dims_np[b_idx, 2])
                thk_steps[b_idx, outer] = (
                    thickness[b_idx, 0, :nz_b, :ny_b, :nx_b].sum() / gm_vox_denom[b_idx]
                )
            if outer + 1 >= conv_check_start:
                w0 = outer + 1 - conv_win
                e_win_all = energy_steps[:, w0 : outer + 1].detach().cpu().tolist()
                t_win_all = thk_steps[:, w0 : outer + 1].detach().cpu().tolist()
                newly_frozen = False
                for b_idx in range(b_count):
                    if frozen_results[b_idx] is not None:
                        continue
                    if _has_direct_window_converged(
                        e_win_all[b_idx], t_win_all[b_idx], float(convergence_threshold)
                    ):
                        nz_b, ny_b, nx_b = (
                            int(dims_np[b_idx, 0]),
                            int(dims_np[b_idx, 1]),
                            int(dims_np[b_idx, 2]),
                        )
                        e_hist_b = [
                            float(v)
                            for v in energy_steps[b_idx, : outer + 1].detach().cpu().tolist()
                        ]
                        frozen_results[b_idx] = DiReCTResult(
                            thickness=thickness[b_idx : b_idx + 1, :, :nz_b, :ny_b, :nx_b].clone(),
                            velocity=velocity[b_idx : b_idx + 1, :, :nz_b, :ny_b, :nx_b].clone(),
                            energy_history=e_hist_b,
                        )
                        active_dims_np[b_idx, :] = 0
                        newly_frozen = True
                if newly_frozen:
                    if all(res is not None for res in frozen_results):
                        completed_iters = outer + 1
                        break
                    dims_batch = (
                        torch.from_numpy(active_dims_np).to(device=device, dtype=torch.int32).contiguous()
                    )

    energy_cpu = energy_steps[:, :completed_iters].detach().cpu().tolist()
    results: List[DiReCTResult] = []
    for b_idx in range(b_count):
        if frozen_results[b_idx] is not None:
            results.append(frozen_results[b_idx])
            continue
        nz_b, ny_b, nx_b = int(dims_np[b_idx, 0]), int(dims_np[b_idx, 1]), int(dims_np[b_idx, 2])
        results.append(
            DiReCTResult(
                thickness=thickness[b_idx : b_idx + 1, :, :nz_b, :ny_b, :nx_b].contiguous(),
                velocity=velocity[b_idx : b_idx + 1, :, :nz_b, :ny_b, :nx_b].contiguous(),
                energy_history=[float(v) for v in energy_cpu[b_idx]],
            )
        )
    return results
