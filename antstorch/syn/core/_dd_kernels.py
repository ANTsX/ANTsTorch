"""Stand-ins for the fused GPU kernels of ``syntx.core.kernels`` used by ``core.digital_diffeomorphism``.

syntx (>= 6.47) dispatches parts of the digital-diffeomorphism polish to runtime-compiled Metal / CUDA
kernels and falls back to plain PyTorch when a kernel is unavailable (a ``None`` / ``False`` return, or
``has_gpu_kernel_backend(device) is False``). antstorch ships no such kernels: every entry point here
reports "unavailable", so the ported module always takes syntx's PyTorch path, on every device. The
fused paths are documented upstream as bitwise or float32-rounding equal to those PyTorch paths.
"""
from __future__ import annotations

import torch


def has_gpu_kernel_backend(device) -> bool:
    """syntx: True when its Metal / CUDA kernel library is available on ``device``. Never here."""
    return False


def fused_deterministic_scatter_add_f32(dst_2d, idx_1d, src_2d, add_into_dst: bool = True) -> bool:
    """Not available: the caller uses its sort-and-segment deterministic ``index_add_``."""
    return False


def fused_jacobian_det_3d(u, steps_rev, D_rev_inv):
    return None


def fused_dual_fd_jacobian_min_3d(u_fd, steps_rev, D_rev_T, s_D, include_4th: bool = True):
    return None


def fused_vec3_affine_3d(x, m_mat, bias=None, add_base=None, subtract_x: bool = False):
    return None


_ZERO_VEC3: dict = {}


def _cached_zero_vec3(device) -> torch.Tensor:
    key = str(device)
    z = _ZERO_VEC3.get(key)
    if z is None:
        z = _ZERO_VEC3[key] = torch.zeros(3, device=device, dtype=torch.float32)
    return z


class _Unavailable:
    """Fused autograd functions: only reached behind ``has_gpu_kernel_backend``, which is always False."""

    @staticmethod
    def apply(*args, **kwargs):
        raise RuntimeError("antstorch has no fused digital-diffeomorphism GPU kernels; this path should not be taken")


FusedDDSparseRowStep3D = _Unavailable
FusedDDHingeLSE1D = _Unavailable
FusedDDChordMov3D = _Unavailable
FusedDDChordSA3D = _Unavailable
