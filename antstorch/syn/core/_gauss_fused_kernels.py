"""Runtime-compiled separable 3-D Gaussian filter (MPS and CUDA), used by ``core.smoothing``.

Ported from ``syntx.core.kernels`` (syntx v6.52, Apache-2.0); ANTsTorch does not import syntx.
``fused_separable_gaussian_3d`` convolves a 3-D ``float32`` field with given 1-D kernels along z, y
and x, with replicate (or zero) boundaries, directly in channels-last or channels-first layout: one
launch per axis on a 3-D grid of threads (32-bit index arithmetic). It computes the same sums as
``antstorch.direct._kernels.fused_separable_gaussian_cl_3d`` (same weights, same order), whose 1-D
thread grid recovers each coordinate with 64-bit divisions -- slow on Apple GPUs. Kernel sources and
the wrapper are syntx's, copied verbatim; the runtime helpers come from :mod:`._fused_kernels` (same
backend detection, caches and ``ANTSTORCH_DISABLE_FUSED_SYN_KERNELS`` switch).
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch

from ._fused_kernels import (
    _cached_int4,
    _ceil_div,
    _get_cuda_kernel,
    _get_msl_lib,
    has_cuda_nvrtc_backend,
    has_mps_shader_backend,
)

_MSL_SEP_GAUSS_3D = """
#include <metal_stdlib>
using namespace metal;

kernel void sep_gauss_z_3d(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    device const float* w [[buffer(2)]],
    constant int4& dims [[buffer(3)]],
    constant int4& cfg [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    // dims = (nxc, ny, nz, nb), cfg = (klen, pad_zero, 0, 0)
    int ixc = int(gid.x), iy = int(gid.y), iz_b = int(gid.z);
    int nxc = dims.x, ny = dims.y, nz = dims.z, nb = dims.w;
    if (ixc >= nxc || iy >= ny || iz_b >= nz * nb) return;
    int klen = cfg.x;
    int pad_zero = cfg.y;
    int rad = klen >> 1;
    int b = iz_b / nz;
    int iz = iz_b % nz;
    long plane = long(ny) * nxc;
    long base = (long(b) * nz * ny + iy) * nxc + ixc;
    float acc = 0.0f;
    if (pad_zero != 0) {
        for (int t = 0; t < klen; ++t) {
            int pz = iz + t - rad;
            if (pz >= 0 && pz < nz) {
                acc += w[t] * src[base + long(pz) * plane];
            }
        }
    } else {
        for (int t = 0; t < klen; ++t) {
            int pz = clamp(iz + t - rad, 0, nz - 1);
            acc += w[t] * src[base + long(pz) * plane];
        }
    }
    dst[base + long(iz) * plane] = acc;
}

kernel void sep_gauss_y_3d(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    device const float* w [[buffer(2)]],
    constant int4& dims [[buffer(3)]],
    constant int4& cfg [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    // dims = (nxc, ny, n_planes, 0), cfg = (klen, pad_zero, 0, 0)
    int ixc = int(gid.x), iy = int(gid.y), iz_b = int(gid.z);
    int nxc = dims.x, ny = dims.y, n_planes = dims.z;
    if (ixc >= nxc || iy >= ny || iz_b >= n_planes) return;
    int klen = cfg.x;
    int pad_zero = cfg.y;
    int rad = klen >> 1;
    long base = long(iz_b) * ny * nxc + ixc;
    float acc = 0.0f;
    if (pad_zero != 0) {
        for (int t = 0; t < klen; ++t) {
            int py = iy + t - rad;
            if (py >= 0 && py < ny) {
                acc += w[t] * src[base + long(py) * nxc];
            }
        }
    } else {
        for (int t = 0; t < klen; ++t) {
            int py = clamp(iy + t - rad, 0, ny - 1);
            acc += w[t] * src[base + long(py) * nxc];
        }
    }
    dst[base + long(iy) * nxc] = acc;
}

kernel void sep_gauss_x_3d(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    device const float* w [[buffer(2)]],
    constant int4& dims [[buffer(3)]],
    constant int4& cfg [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    // dims = (nxc, ny, n_planes, nx), cfg = (klen, pad_zero, nc, 0)
    int ixc = int(gid.x), iy = int(gid.y), iz_b = int(gid.z);
    int nxc = dims.x, ny = dims.y, n_planes = dims.z, nx = dims.w;
    if (ixc >= nxc || iy >= ny || iz_b >= n_planes) return;
    int klen = cfg.x;
    int pad_zero = cfg.y;
    int nc = cfg.z;
    int rad = klen >> 1;
    int ix = (nc == 1) ? ixc : (ixc / nc);
    int ic = (nc == 1) ? 0 : (ixc - ix * nc);
    long row_base = (long(iz_b) * ny + iy) * nxc + ic;
    float acc = 0.0f;
    if (pad_zero != 0) {
        for (int t = 0; t < klen; ++t) {
            int px = ix + t - rad;
            if (px >= 0 && px < nx) {
                acc += w[t] * src[row_base + long(px) * nc];
            }
        }
    } else {
        for (int t = 0; t < klen; ++t) {
            int px = clamp(ix + t - rad, 0, nx - 1);
            acc += w[t] * src[row_base + long(px) * nc];
        }
    }
    dst[row_base + long(ix) * nc] = acc;
}
"""


_CUDA_SEP_GAUSS_3D = r"""
__device__ inline int gauss_clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

extern "C" __global__ void sep_gauss_z_3d(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ w,
    int nxc,
    int ny,
    int nz,
    int nb,
    int klen,
    int pad_zero
) {
    int ixc = blockIdx.x * blockDim.x + threadIdx.x;
    if (ixc >= nxc) return;
    int rad = klen >> 1;
    long long plane = (long long)ny * nxc;
    int nz_total = nz * nb;

    for (int iy = blockIdx.y * blockDim.y + threadIdx.y; iy < ny; iy += gridDim.y * blockDim.y) {
        for (int iz_b = blockIdx.z * blockDim.z + threadIdx.z; iz_b < nz_total; iz_b += gridDim.z * blockDim.z) {
            int b = iz_b / nz;
            int iz = iz_b - b * nz;
            long long base = ((long long)b * nz * ny + iy) * nxc + ixc;
            float acc = 0.0f;
            if (pad_zero != 0) {
                for (int t = 0; t < klen; ++t) {
                    int pz = iz + t - rad;
                    if (pz >= 0 && pz < nz) {
                        acc += w[t] * src[base + (long long)pz * plane];
                    }
                }
            } else {
                for (int t = 0; t < klen; ++t) {
                    int pz = gauss_clamp_i(iz + t - rad, 0, nz - 1);
                    acc += w[t] * src[base + (long long)pz * plane];
                }
            }
            dst[base + (long long)iz * plane] = acc;
        }
    }
}

extern "C" __global__ void sep_gauss_y_3d(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ w,
    int nxc,
    int ny,
    int n_planes,
    int klen,
    int pad_zero
) {
    int ixc = blockIdx.x * blockDim.x + threadIdx.x;
    if (ixc >= nxc) return;
    int rad = klen >> 1;

    for (int iy = blockIdx.y * blockDim.y + threadIdx.y; iy < ny; iy += gridDim.y * blockDim.y) {
        for (int iz_b = blockIdx.z * blockDim.z + threadIdx.z; iz_b < n_planes; iz_b += gridDim.z * blockDim.z) {
            long long base = (long long)iz_b * ny * nxc + ixc;
            float acc = 0.0f;
            if (pad_zero != 0) {
                for (int t = 0; t < klen; ++t) {
                    int py = iy + t - rad;
                    if (py >= 0 && py < ny) {
                        acc += w[t] * src[base + (long long)py * nxc];
                    }
                }
            } else {
                for (int t = 0; t < klen; ++t) {
                    int py = gauss_clamp_i(iy + t - rad, 0, ny - 1);
                    acc += w[t] * src[base + (long long)py * nxc];
                }
            }
            dst[base + (long long)iy * nxc] = acc;
        }
    }
}

extern "C" __global__ void sep_gauss_x_3d(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ w,
    int nxc,
    int ny,
    int n_planes,
    int nx,
    int nc,
    int klen,
    int pad_zero
) {
    int ixc = blockIdx.x * blockDim.x + threadIdx.x;
    if (ixc >= nxc) return;
    int rad = klen >> 1;
    int ix = (nc == 1) ? ixc : (ixc / nc);
    int ic = (nc == 1) ? 0 : (ixc - ix * nc);

    for (int iy = blockIdx.y * blockDim.y + threadIdx.y; iy < ny; iy += gridDim.y * blockDim.y) {
        for (int iz_b = blockIdx.z * blockDim.z + threadIdx.z; iz_b < n_planes; iz_b += gridDim.z * blockDim.z) {
            long long row_base = ((long long)iz_b * ny + iy) * nxc + ic;
            float acc = 0.0f;
            if (pad_zero != 0) {
                for (int t = 0; t < klen; ++t) {
                    int px = ix + t - rad;
                    if (px >= 0 && px < nx) {
                        acc += w[t] * src[row_base + (long long)px * nc];
                    }
                }
            } else {
                for (int t = 0; t < klen; ++t) {
                    int px = gauss_clamp_i(ix + t - rad, 0, nx - 1);
                    acc += w[t] * src[row_base + (long long)px * nc];
                }
            }
            dst[row_base + (long long)ix * nc] = acc;
        }
    }
}
"""


def fused_separable_gaussian_3d(
    grid_cl: torch.Tensor,
    kernels_zyx: Sequence[Optional[torch.Tensor]],
    *,
    channels_last: bool = True,
    mode: str = "replicate",
    out: Optional[torch.Tensor] = None,
    scratch: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Zero-transpose, zero-``F.pad`` separable 1-D discrete Gaussian filter for 3-D ``float32``
    tensors on Apple MPS (MSL) and NVIDIA CUDA (NVRTC).

    Supports both ``channels_last=True`` ``(B, Z, Y, X, C)`` and ``channels_last=False``
    ``(B, C, Z, Y, X)`` layouts natively without ``movedim`` or ``permute``, and both
    ``mode='replicate'`` (exact ``clamp(idx + k, 0, N - 1)``) and ``mode='constant'`` / ``'zeros'``.
    Returns ``None`` when autograd is active or custom GPU kernels are unavailable.
    """
    if (
        grid_cl.ndim != 5
        or grid_cl.dtype != torch.float32
        or len(kernels_zyx) != 3
        or (grid_cl.requires_grad and torch.is_grad_enabled())
        or mode not in ("replicate", "constant", "zeros")
    ):
        return None

    use_mps = has_mps_shader_backend(grid_cl.device)
    use_cuda = (not use_mps) and has_cuda_nvrtc_backend(grid_cl.device)
    if not (use_mps or use_cuda):
        return None

    if channels_last:
        nb, nz, ny, nx, nc = (int(s) for s in grid_cl.shape)
    else:
        b_in, c_in, nz, ny, nx = (int(s) for s in grid_cl.shape)
        nb = b_in * c_in
        nc = 1

    if nb == 0 or nz == 0 or ny == 0 or nx == 0 or nc == 0:
        if out is not None:
            out.copy_(grid_cl)
            return out
        return grid_cl if grid_cl.is_contiguous() else grid_cl.contiguous()

    dev = grid_cl.device
    active_passes: list[Tuple[int, torch.Tensor, int]] = []
    for ax_idx, k in enumerate(kernels_zyx):
        if k is None:
            continue
        k1d = k.reshape(-1)
        klen = int(k1d.numel())
        if klen == 0 or klen % 2 == 0 or klen > 255:
            return None
        active_passes.append((ax_idx, k1d.to(device=dev, dtype=torch.float32).contiguous(), klen))

    if not active_passes:
        if out is not None:
            out.copy_(grid_cl)
            return out
        return grid_cl if grid_cl.is_contiguous() else grid_cl.contiguous()

    cuda_fns: dict[int, object] = {}
    if use_cuda:
        ax_names = {0: "sep_gauss_z_3d", 1: "sep_gauss_y_3d", 2: "sep_gauss_x_3d"}
        for ax_idx, _, _ in active_passes:
            fn = _get_cuda_kernel("sep_gauss_3d", _CUDA_SEP_GAUSS_3D, ax_names[ax_idx], dev)
            if fn is None:
                return None
            cuda_fns[ax_idx] = fn

    src_c = grid_cl if grid_cl.is_contiguous() else grid_cl.contiguous()
    nxc = nx * nc
    n_planes = nb * nz
    pad_zero = 1 if mode in ("constant", "zeros") else 0

    lib_msl = _get_msl_lib("sep_gauss_3d", _MSL_SEP_GAUSS_3D) if use_mps else None
    if use_mps and lib_msl is None:
        return None

    n_passes = len(active_passes)
    dst_final = (
        out
        if (out is not None and out.is_contiguous() and out.shape == src_c.shape and out.device == dev and out.dtype == torch.float32)
        else torch.empty_like(src_c)
    )
    if n_passes >= 2:
        tmp = (
            scratch
            if (
                scratch is not None
                and scratch.is_contiguous()
                and scratch.shape == src_c.shape
                and scratch.device == dev
                and scratch.dtype == torch.float32
                and scratch.data_ptr() != dst_final.data_ptr()
                and scratch.data_ptr() != src_c.data_ptr()
            )
            else torch.empty_like(src_c)
        )
    else:
        tmp = dst_final

    # Odd pass count writes pass 0 directly to dst_final; avoid read/write aliasing.
    if (n_passes % 2 == 1) and src_c.data_ptr() == dst_final.data_ptr():
        src_c = src_c.clone()

    gx = _ceil_div(nxc, 32)
    gy = min(_ceil_div(ny, 8), 65535)
    gz = min(n_planes, 65535)

    cur_in = src_c
    for step_idx, (ax_idx, w_t, klen) in enumerate(active_passes):
        remaining = n_passes - 1 - step_idx
        cur_out = dst_final if (remaining % 2 == 0) else tmp
        if use_mps:
            if ax_idx == 0:
                dims_t = _cached_int4(dev, nxc, ny, nz, nb)
                cfg_t = _cached_int4(dev, klen, pad_zero, 0, 0)
                lib_msl.sep_gauss_z_3d(cur_in, cur_out, w_t, dims_t, cfg_t, threads=(nxc, ny, n_planes))
            elif ax_idx == 1:
                dims_t = _cached_int4(dev, nxc, ny, n_planes, 0)
                cfg_t = _cached_int4(dev, klen, pad_zero, 0, 0)
                lib_msl.sep_gauss_y_3d(cur_in, cur_out, w_t, dims_t, cfg_t, threads=(nxc, ny, n_planes))
            else:
                dims_t = _cached_int4(dev, nxc, ny, n_planes, nx)
                cfg_t = _cached_int4(dev, klen, pad_zero, nc, 0)
                lib_msl.sep_gauss_x_3d(cur_in, cur_out, w_t, dims_t, cfg_t, threads=(nxc, ny, n_planes))
        else:
            fn = cuda_fns[ax_idx]
            if ax_idx == 0:
                fn(
                    grid=(gx, gy, gz),
                    block=(32, 8, 1),
                    args=[cur_in, cur_out, w_t, int(nxc), int(ny), int(nz), int(nb), int(klen), int(pad_zero)],
                )
            elif ax_idx == 1:
                fn(
                    grid=(gx, gy, gz),
                    block=(32, 8, 1),
                    args=[cur_in, cur_out, w_t, int(nxc), int(ny), int(n_planes), int(klen), int(pad_zero)],
                )
            else:
                fn(
                    grid=(gx, gy, gz),
                    block=(32, 8, 1),
                    args=[cur_in, cur_out, w_t, int(nxc), int(ny), int(n_planes), int(nx), int(nc), int(klen), int(pad_zero)],
                )
        cur_in = cur_out

    if out is not None and out.data_ptr() != dst_final.data_ptr():
        out.copy_(dst_final)
        return out
    return dst_final
