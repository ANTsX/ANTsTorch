"""AOT triple-backend (CPU + Metal MPS + CUDA) kernels for ``syn.core.digital_diffeomorphism``.

Wires ``antstorch._C`` implementations of deterministic Q64/chunked ``scatter_add_f32``,
single-pass 3-D physical central-difference Jacobian determinant ``det(I + G D_rev^-1)``,
single-pass dual 2nd/4th-order physical Jacobian determinant ``min(det2, det4)``, and
fused 3-vector affine coordinate projection ``(base +/- x) @ M + b``. Falls back cleanly
(returning ``False`` / ``None``) whenever custom kernels are disabled or autograd is active.
"""

from __future__ import annotations

import torch

from ..._aot import get_aot_op


def has_gpu_kernel_backend(device) -> bool:
    """True when the runtime-compiled Metal / CUDA NVRTC kernels of ``_dd_fused_kernels`` (the fused
    sparse-row, chord and hinge autograd functions, ported from syntx) can run on ``device``.

    ``ANTSTORCH_DISABLE_FUSED_SYN_KERNELS=1`` (or ``ANTSTORCH_DISABLE_CUSTOM_KERNELS=1``) turns them off,
    restoring the PyTorch paths of ``digital_diffeomorphism``. Verifies (once, cached) that the shaders /
    NVRTC kernels actually compile on ``device`` before returning True, so compilation failures fall back
    cleanly to PyTorch instead of crashing inside ``autograd.Function``. The individual kernels below
    dispatch via AOT ops independently of this switch.
    """
    from ._dd_fused_kernels import dd_fused_kernels_ready

    return dd_fused_kernels_ready(device)


def fused_deterministic_scatter_add_f32(
    dst_2d: torch.Tensor,
    idx_1d: torch.Tensor,
    src_2d: torch.Tensor,
    add_into_dst: bool = True,
) -> bool:
    """Deterministic float32 row scatter-add via fixed-chunk double (CPU) or dynamic-exponent Q64 (MPS/CUDA)."""
    if (
        dst_2d.ndim != 2
        or src_2d.ndim != 2
        or idx_1d.ndim != 1
        or dst_2d.dtype != torch.float32
        or src_2d.dtype != torch.float32
        or not dst_2d.is_contiguous()
        or dst_2d.device != src_2d.device
        or dst_2d.device != idx_1d.device
        or dst_2d.shape[1] != src_2d.shape[1]
        or idx_1d.shape[0] != src_2d.shape[0]
    ):
        return False
    if torch.is_grad_enabled() and (dst_2d.requires_grad or src_2d.requires_grad):
        return False
    op = get_aot_op(dst_2d.device, "fused_deterministic_scatter_add_f32")
    if op is None:
        return False
    op(dst_2d, idx_1d, src_2d, bool(add_into_dst))
    return True


def fused_jacobian_det_3d(
    u: torch.Tensor,
    steps_rev,
    D_rev_inv: torch.Tensor,
) -> torch.Tensor | None:
    """Single-pass 3-D physical central-difference Jacobian determinant ``det(I + (du/d_axis) @ D_rev_inv)``."""
    if (
        u.ndim != 5
        or u.shape[-1] != 3
        or u.dtype != torch.float32
        or len(steps_rev) != 3
        or D_rev_inv.shape != (3, 3)
    ):
        return None
    if torch.is_grad_enabled() and (u.requires_grad or D_rev_inv.requires_grad):
        return None
    op = get_aot_op(u.device, "fused_jacobian_det_3d")
    if op is None:
        return None
    return op(
        u,
        float(steps_rev[0]),
        float(steps_rev[1]),
        float(steps_rev[2]),
        D_rev_inv,
    )


def fused_dual_fd_jacobian_min_3d(
    u_fd: torch.Tensor,
    steps_rev,
    D_rev_T: torch.Tensor,
    s_D: float,
    include_4th: bool = True,
) -> torch.Tensor | None:
    """Single-pass 2nd-order + 4th-order 3-D physical Jacobian determinant ``min(det2, det4)``."""
    if (
        u_fd.ndim != 5
        or u_fd.shape[-1] != 3
        or u_fd.dtype != torch.float32
        or len(steps_rev) != 3
        or D_rev_T.shape != (3, 3)
    ):
        return None
    if torch.is_grad_enabled() and (u_fd.requires_grad or D_rev_T.requires_grad):
        return None
    op = get_aot_op(u_fd.device, "fused_dual_fd_jacobian_min_3d")
    if op is None:
        return None
    return op(
        u_fd,
        float(steps_rev[0]),
        float(steps_rev[1]),
        float(steps_rev[2]),
        D_rev_T,
        float(s_D),
        bool(include_4th),
    )


def fused_vec3_affine_3d(
    x: torch.Tensor,
    m_mat: torch.Tensor,
    bias: torch.Tensor | None = None,
    add_base: torch.Tensor | None = None,
    subtract_x: bool = False,
) -> torch.Tensor | None:
    """Fused 3-vector affine projection ``((add_base - x) if subtract_x else (add_base + x)) @ m_mat + bias``."""
    if x.ndim < 2 or x.shape[-1] != 3 or x.dtype != torch.float32 or m_mat.shape != (3, 3):
        return None
    if torch.is_grad_enabled() and (
        x.requires_grad
        or m_mat.requires_grad
        or (bias is not None and bias.requires_grad)
        or (add_base is not None and add_base.requires_grad)
    ):
        return None
    if bias is not None and bias.numel() != 3:
        return None

    base_bcast = False
    if add_base is not None:
        if add_base.dtype != torch.float32 or add_base.device != x.device:
            return None
        if add_base.shape == x.shape:
            base_bcast = False
        elif (
            add_base.ndim == x.ndim
            and add_base.shape[0] == 1
            and add_base.shape[1:] == x.shape[1:]
        ):
            base_bcast = True
        else:
            return None
        base_arg = add_base
    else:
        base_arg = torch.empty(0, device=x.device, dtype=torch.float32)

    op = get_aot_op(x.device, "fused_vec3_affine_3d")
    if op is None:
        return None
    bias_arg = (
        bias
        if bias is not None
        else torch.empty(0, device=x.device, dtype=torch.float32)
    )
    return op(x, m_mat, bias_arg, base_arg, bool(subtract_x), bool(base_bcast))


_ZERO_VEC3: dict = {}


def _cached_zero_vec3(device) -> torch.Tensor:
    key = str(device)
    z = _ZERO_VEC3.get(key)
    if z is None:
        z = _ZERO_VEC3[key] = torch.zeros(3, device=device, dtype=torch.float32)
    return z


# The fused autograd functions used behind has_gpu_kernel_backend (ported from syntx, runtime-compiled).
from ._dd_fused_kernels import (  # noqa: E402,F401  (re-exported)
    FusedDDChordMov3D,
    FusedDDChordSA3D,
    FusedDDHingeLSE1D,
    FusedDDSparseRowStep3D,
)
