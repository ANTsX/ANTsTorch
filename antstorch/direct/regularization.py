"""Velocity-field regularization for DiReCT."""

import math
import torch
from torch import Tensor

from ..syn.core.smoothing import (
    apply_dsti_green_operator,
    apply_sobolev_green_operator,
    separable_gaussian_filter,
)


def _zero_boundary_inplace(field: Tensor) -> Tensor:
    """Zero every spatial boundary face of a freshly allocated channel-first field in-place."""
    for axis in range(2, field.ndim):
        first = [slice(None)] * field.ndim
        last = [slice(None)] * field.ndim
        first[axis] = 0
        last[axis] = -1
        field[tuple(first)] = 0
        field[tuple(last)] = 0
    return field


def stationary_boundary(field: Tensor) -> Tensor:
    """Set every spatial boundary of a channel-first field to zero."""
    return _zero_boundary_inplace(field.clone())


def regularize_velocity(
    field: Tensor,
    *,
    mode: str = "gaussian",
    variance: float = 1.5,
    spacing=None,
    scratch: Tensor | None = None,
) -> Tensor:
    """Regularize a channel-first physical displacement field."""
    if variance <= 0 or mode == "none":
        return stationary_boundary(field)
    if mode == "gaussian" and field.ndim == 5:
        from ._kernels import fused_separable_gaussian_cf_3d

        smoothed_cf = fused_separable_gaussian_cf_3d(
            field, sigma=math.sqrt(variance), maximum_error=0.001, scratch=scratch
        )
        if smoothed_cf is not None:
            if variance < 0.5:
                weight = 1.0 - variance / 0.5
                smoothed_cf = weight * smoothed_cf + (1.0 - weight) * field
            return _zero_boundary_inplace(smoothed_cf)

    channel_last = field.movedim(1, -1)
    # Match ANTs GaussianSmoothDisplacementField cutoff and low-variance blend;
    # alternative regularizers are separate variants (see direct/README.md).
    if mode == "gaussian":
        smoothed = separable_gaussian_filter(channel_last, sigma=math.sqrt(variance), maximum_error=0.001)
    elif mode == "sobolev":
        smoothed = apply_sobolev_green_operator(
            channel_last, fluid_sigma=variance, alpha=variance, spacing=spacing
        )
    elif mode == "dsti":
        smoothed = apply_dsti_green_operator(channel_last, fluid_sigma=variance, alpha=variance)
    else:
        raise ValueError("regularizer must be 'gaussian', 'sobolev', 'dsti', or 'none'")
    if mode == "gaussian" and variance < 0.5:
        weight = 1.0 - variance / 0.5
        smoothed = weight * smoothed + (1.0 - weight) * channel_last
    return stationary_boundary(smoothed.movedim(-1, 1))
