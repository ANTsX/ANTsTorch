"""Tensor implementation of the historical DiReCT thickness iteration."""

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch import Tensor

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
    gm_denom = gray_mask.sum().clamp_min(1) * float(integration_points)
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
                integrated = _invert_with_ctx(inverse_field, integrated, ctx, inverse_iterations, inplace=True)
                inverse_field = _invert_with_ctx(integrated, inverse_field, ctx, inverse_iterations, inplace=True)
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

    energy_history = [float(v) for v in energy_steps.tolist()]
    return DiReCTResult(thickness=thickness, velocity=velocity, energy_history=energy_history)
