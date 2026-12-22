"""Runtime-compiled fused GPU kernels for the dense-SyN similarity hot path.

Ported from ``syntx.core.kernels`` (syntx v6.52.0, Apache-2.0); ANTsTorch does not import
syntx. The kernels are compiled in-process on first use -- Metal Shading Language via
``torch.mps.compile_shader`` on Apple MPS, NVRTC via ``torch.cuda._compile_kernel`` on CUDA --
so no C++/``nvcc``/Xcode build step is needed, and they are cached per process. Every public
function has an exact PyTorch fallback, used on CPU, for ``float64``, when a backend is missing,
or when the kernels are disabled.

What is fused (step 1 of the syntx kernel port, see :func:`exact_lncc_2sided_loss_and_grad_3d`):

* ``trilinear_warp_and_grad_3d`` -- one pass that samples an image at a normalized grid and
  returns ``d(sample)/d(grid)``, replacing ``grid_sample`` + its autograd backward.
* ``box_mean_{x,y,z}_3d`` -- separable stride-1 local box means and, through
  :func:`fused_box_mean_adjoint_3d`, their exact transpose.
* ``in_bounds_pair_3d`` -- the midpoint in-bounds mask of both sampling grids in one launch.

Differences from syntx
----------------------
``trilinear_warp_and_grad_3d`` follows ATen's ``grid_sampler_3d_backward`` exactly for
``padding_mode='border'``: a coordinate lying *on* the border (``u == 0`` or ``u == size - 1``)
gets a zero grid gradient, as in ``torch.nn.functional.grid_sample`` (syntx treats the border
as inside). This keeps the fused SyN path equal to ANTsTorch's own autograd path.

At integer voxel coordinates (an identity warp samples only there) trilinear interpolation has a
kink, and its derivative is one-sided: ``floor`` picks the cell, so float32 rounding of the
coordinate decides which side -- in ``grid_sample`` and here alike. The fused path computes the
sampling grid with a different (equally valid) rounding than the autograd path, so from an
identity warp the two can take slightly different first steps; off kinks they agree to float32
precision.

Environment
-----------
``ANTSTORCH_DISABLE_FUSED_SYN_KERNELS=1`` disables these kernels only (useful to compare the
fused and autograd SyN paths); ``ANTSTORCH_DISABLE_CUSTOM_KERNELS=1`` disables every ANTsTorch
custom kernel, these included.
"""

from __future__ import annotations

import logging
import os
import threading
from collections import OrderedDict
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from .losses import _get_window_count_views, _separable_avg_pool_nd

_logger = logging.getLogger(__name__)

_CACHE_LOCK = threading.Lock()
_MSL_LIBRARY_CACHE: dict = {}
_MPS_SHADER_FAILED: bool = False
_MPS_SHADER_WARNED: bool = False
_CUDA_KERNEL_CACHE: dict = {}
_CUDA_NVRTC_FAILED: bool = False
_CUDA_NVRTC_WARNED: bool = False
_CONST_INT4_CACHE: "OrderedDict[tuple, torch.Tensor]" = OrderedDict()

_TRUE_VALUES = ("1", "true", "yes", "on")

# Largest odd box window the kernels accept (the Metal box kernels pack the radius into 8 bits;
# syntx uses the same bound).
MAX_FUSED_WINDOW = 31


def fused_syn_kernels_enabled() -> bool:
    """False when ``ANTSTORCH_DISABLE_FUSED_SYN_KERNELS`` or ``ANTSTORCH_DISABLE_CUSTOM_KERNELS`` is set."""
    for var in ("ANTSTORCH_DISABLE_FUSED_SYN_KERNELS", "ANTSTORCH_DISABLE_CUSTOM_KERNELS"):
        if os.environ.get(var, "0").strip().lower() in _TRUE_VALUES:
            return False
    return True


def _device_type(device) -> Optional[str]:
    if device is None:
        return None
    return device.type if isinstance(device, torch.device) else str(device).split(":")[0]


def has_mps_shader_backend(device=None) -> bool:
    """True when runtime Metal compute shaders are available (for ``device``, if given)."""
    if not fused_syn_kernels_enabled() or _MPS_SHADER_FAILED:
        return False
    dev_type = _device_type(device)
    if dev_type is not None and dev_type != "mps":
        return False
    return bool(torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"))


def has_cuda_nvrtc_backend(device=None) -> bool:
    """True when runtime NVRTC CUDA compilation is available (for ``device``, if given)."""
    if not fused_syn_kernels_enabled() or _CUDA_NVRTC_FAILED:
        return False
    dev_type = _device_type(device)
    if dev_type is not None and dev_type != "cuda":
        return False
    return bool(torch.cuda.is_available() and hasattr(torch.cuda, "_compile_kernel"))


def has_runtime_kernel_backend(device=None) -> bool:
    """True when either the Metal or the CUDA NVRTC backend of this module can run on ``device``."""
    return has_mps_shader_backend(device) or has_cuda_nvrtc_backend(device)


def _ceil_div(a: int, b: int) -> int:
    return (int(a) + int(b) - 1) // int(b)


def _cached_int4(dev: torch.device, a: int, b: int, c: int, d: int) -> torch.Tensor:
    key = (str(dev), int(a), int(b), int(c), int(d))
    with _CACHE_LOCK:
        t = _CONST_INT4_CACHE.get(key)
        if t is not None:
            _CONST_INT4_CACHE.move_to_end(key)
            return t
        if len(_CONST_INT4_CACHE) >= 2048:
            _CONST_INT4_CACHE.popitem(last=False)
        t = torch.tensor([int(a), int(b), int(c), int(d)], device=dev, dtype=torch.int32)
        _CONST_INT4_CACHE[key] = t
        return t


_CONST_FLOAT4_CACHE: "OrderedDict[tuple, torch.Tensor]" = OrderedDict()
_ZERO_VEC3_CACHE: dict = {}
_EYE3_CACHE: dict = {}


def _cached_float4(dev: torch.device, a: float, b: float, c: float, d: float) -> torch.Tensor:
    key = (str(dev), float(a), float(b), float(c), float(d))
    with _CACHE_LOCK:
        t = _CONST_FLOAT4_CACHE.get(key)
        if t is not None:
            _CONST_FLOAT4_CACHE.move_to_end(key)
            return t
        if len(_CONST_FLOAT4_CACHE) >= 2048:
            _CONST_FLOAT4_CACHE.popitem(last=False)
        t = torch.tensor([float(a), float(b), float(c), float(d)], device=dev, dtype=torch.float32)
        _CONST_FLOAT4_CACHE[key] = t
        return t


def _cached_zero_vec3(dev: torch.device) -> torch.Tensor:
    key = str(dev)
    with _CACHE_LOCK:
        t = _ZERO_VEC3_CACHE.get(key)
        if t is None:
            t = _ZERO_VEC3_CACHE[key] = torch.zeros((3,), device=dev, dtype=torch.float32)
        return t


def _cached_eye3(dev: torch.device) -> torch.Tensor:
    key = str(dev)
    with _CACHE_LOCK:
        t = _EYE3_CACHE.get(key)
        if t is None:
            t = _EYE3_CACHE[key] = torch.eye(3, device=dev, dtype=torch.float32)
        return t


def _get_msl_lib(name: str, source: str):
    """Compile (once) and return a Metal shader library, or ``None`` (and disable MPS shaders) on failure."""
    global _MPS_SHADER_FAILED, _MPS_SHADER_WARNED
    if not fused_syn_kernels_enabled() or _MPS_SHADER_FAILED:
        return None
    with _CACHE_LOCK:
        lib = _MSL_LIBRARY_CACHE.get(name)
        if lib is not None:
            return lib
    try:
        lib = torch.mps.compile_shader(source)
    except Exception as exc:  # noqa: BLE001 -- any Metal compiler/driver failure falls back to ATen
        with _CACHE_LOCK:
            _MPS_SHADER_FAILED = True
            if not _MPS_SHADER_WARNED:
                _MPS_SHADER_WARNED = True
                _logger.warning(
                    "antstorch: Metal shader compilation failed for %s (%s); using PyTorch operators instead.",
                    name, exc,
                )
        return None
    with _CACHE_LOCK:
        _MSL_LIBRARY_CACHE[name] = lib
    return lib


def _get_cuda_kernel(key: str, cuda_src: str, kernel_name: str, device: Optional[torch.device] = None):
    """Compile (once) and return an NVRTC kernel, or ``None`` (and disable the backend) on failure."""
    global _CUDA_NVRTC_FAILED, _CUDA_NVRTC_WARNED
    if not fused_syn_kernels_enabled() or _CUDA_NVRTC_FAILED:
        return None
    dev_idx = int(device.index) if (isinstance(device, torch.device) and device.index is not None) else 0
    cache_key = (key, dev_idx, kernel_name)
    with _CACHE_LOCK:
        fn = _CUDA_KERNEL_CACHE.get(cache_key)
        if fn is not None:
            return fn
    try:
        with torch.cuda.device(dev_idx):
            fn = torch.cuda._compile_kernel(cuda_src, kernel_name)
    except Exception as exc:  # noqa: BLE001 -- any compiler/driver failure falls back to ATen
        with _CACHE_LOCK:
            _CUDA_NVRTC_FAILED = True
            if not _CUDA_NVRTC_WARNED:
                _CUDA_NVRTC_WARNED = True
                _logger.warning(
                    "antstorch: CUDA NVRTC compilation failed for %s (%s); using PyTorch operators instead.",
                    kernel_name, exc,
                )
        return None
    with _CACHE_LOCK:
        _CUDA_KERNEL_CACHE[cache_key] = fn
    return fn


# ==============================================================================
# Kernel sources (Metal and CUDA): separable box mean, trilinear warp + grid
# gradient, midpoint in-bounds mask.
# ==============================================================================

_MSL_SYN_LNCC_3D = r"""
#include <metal_stdlib>
using namespace metal;

kernel void box_mean_x_3d(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant int4& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    // p = (nx, ny, n_planes, pad | include_pad << 8)
    int ix = int(gid.x), iy = int(gid.y), izc = int(gid.z);
    int nx = p.x, ny = p.y, n_planes = p.z;
    if (ix >= nx || iy >= ny || izc >= n_planes) return;
    int pad = p.w & 255;
    int inc_pad = (p.w >> 8) & 1;
    int x0 = max(0, ix - pad);
    int x1 = min(nx - 1, ix + pad);
    long base = (long(izc) * ny + iy) * nx;
    float s = 0.0f;
    for (int k = x0; k <= x1; ++k) {
        s += src[base + k];
    }
    float den = inc_pad ? float(2 * pad + 1) : float(x1 - x0 + 1);
    dst[base + ix] = s / den;
}

kernel void box_mean_y_3d(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant int4& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    int ix = int(gid.x), iy = int(gid.y), izc = int(gid.z);
    int nx = p.x, ny = p.y, n_planes = p.z;
    if (ix >= nx || iy >= ny || izc >= n_planes) return;
    int pad = p.w & 255;
    int inc_pad = (p.w >> 8) & 1;
    int y0 = max(0, iy - pad);
    int y1 = min(ny - 1, iy + pad);
    long base = long(izc) * ny * nx + ix;
    float s = 0.0f;
    for (int k = y0; k <= y1; ++k) {
        s += src[base + long(k) * nx];
    }
    float den = inc_pad ? float(2 * pad + 1) : float(y1 - y0 + 1);
    dst[base + long(iy) * nx] = s / den;
}

kernel void box_mean_z_3d(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant int4& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    // p = (nx, ny, nz, pad | include_pad << 8 | n_bc << 9)
    int ix = int(gid.x), iy = int(gid.y), iz_bc = int(gid.z);
    int nx = p.x, ny = p.y, nz = p.z;
    int pad = p.w & 255;
    int inc_pad = (p.w >> 8) & 1;
    int n_bc = p.w >> 9;
    if (ix >= nx || iy >= ny || iz_bc >= nz * n_bc) return;
    int bc = iz_bc / nz;
    int iz = iz_bc % nz;
    int z0 = max(0, iz - pad);
    int z1 = min(nz - 1, iz + pad);
    long plane = long(ny) * nx;
    long base = long(bc) * nz * plane + long(iy) * nx + ix;
    float s = 0.0f;
    for (int k = z0; k <= z1; ++k) {
        s += src[base + long(k) * plane];
    }
    float den = inc_pad ? float(2 * pad + 1) : float(z1 - z0 + 1);
    dst[base + long(iz) * plane] = s / den;
}

inline float fetch_zero_3d(device const float* vol, int x, int y, int z, int nx, int ny, int nz) {
    if (x < 0 || x >= nx || y < 0 || y >= ny || z < 0 || z >= nz) return 0.0f;
    return vol[(long(z) * ny + y) * nx + x];
}

kernel void trilinear_warp_and_grad_3d(
    device const float* img [[buffer(0)]],
    device const float* grid [[buffer(1)]],
    device float* out_val [[buffer(2)]],
    device float* out_dgrid [[buffer(3)]],
    constant int4& dims [[buffer(4)]],
    constant int4& cfg [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    // img (B_img, 1, Nz_i, Ny_i, Nx_i), B_img == B or 1; grid (B, Nz_o, Ny_o, Nx_o, 3) normalized
    // (gx, gy, gz), align_corners=True; out_val (B, 1, Nz_o, Ny_o, Nx_o); out_dgrid (B, Nz_o, Ny_o, Nx_o, 3).
    int ox = int(gid.x), oy = int(gid.y), oz_b = int(gid.z);
    int nox = dims.x, noy = dims.y, noz = dims.z, nb = dims.w;
    if (ox >= nox || oy >= noy || oz_b >= noz * nb) return;

    int b = oz_b / noz;
    int oz = oz_b % noz;
    int nix = cfg.x, niy = cfg.y, niz = cfg.z;
    int pad_border = cfg.w & 1;
    int img_batch_broadcast = (cfg.w >> 1) & 1;

    long out_idx = ((long(b) * noz + oz) * noy + oy) * nox + ox;
    device const float* gp = grid + out_idx * 3;
    float gx = gp[0], gy = gp[1], gz = gp[2];

    float sx = (nix > 1) ? 0.5f * float(nix - 1) : 0.0f;
    float sy = (niy > 1) ? 0.5f * float(niy - 1) : 0.0f;
    float sz = (niz > 1) ? 0.5f * float(niz - 1) : 0.0f;

    float ux = (nix > 1) ? (gx + 1.0f) * sx : 0.0f;
    float uy = (niy > 1) ? (gy + 1.0f) * sy : 0.0f;
    float uz = (niz > 1) ? (gz + 1.0f) * sz : 0.0f;

    device const float* vol = img + (img_batch_broadcast ? 0L : long(b) * long(niz) * niy * nix);

    if (pad_border) {
        // ATen clip_coordinates_set_grad: a coordinate on (or beyond) the border has zero gradient.
        bool in_x = (ux > 0.0f && ux < float(nix - 1));
        bool in_y = (uy > 0.0f && uy < float(niy - 1));
        bool in_z = (uz > 0.0f && uz < float(niz - 1));

        float uxc = clamp(ux, 0.0f, float(nix - 1));
        float uyc = clamp(uy, 0.0f, float(niy - 1));
        float uzc = clamp(uz, 0.0f, float(niz - 1));

        int x0 = clamp(int(floor(uxc)), 0, max(nix - 2, 0));
        int y0 = clamp(int(floor(uyc)), 0, max(niy - 2, 0));
        int z0 = clamp(int(floor(uzc)), 0, max(niz - 2, 0));
        int x1 = min(x0 + 1, nix - 1);
        int y1 = min(y0 + 1, niy - 1);
        int z1 = min(z0 + 1, niz - 1);

        float wx = uxc - float(x0);
        float wy = uyc - float(y0);
        float wz = uzc - float(z0);

        long stride_y = nix;
        long stride_z = long(nix) * niy;
        float c000 = vol[z0 * stride_z + y0 * stride_y + x0];
        float c001 = vol[z0 * stride_z + y0 * stride_y + x1];
        float c010 = vol[z0 * stride_z + y1 * stride_y + x0];
        float c011 = vol[z0 * stride_z + y1 * stride_y + x1];
        float c100 = vol[z1 * stride_z + y0 * stride_y + x0];
        float c101 = vol[z1 * stride_z + y0 * stride_y + x1];
        float c110 = vol[z1 * stride_z + y1 * stride_y + x0];
        float c111 = vol[z1 * stride_z + y1 * stride_y + x1];

        float c00 = c000 + wx * (c001 - c000);
        float c01 = c010 + wx * (c011 - c010);
        float c10 = c100 + wx * (c101 - c100);
        float c11 = c110 + wx * (c111 - c110);
        float c0 = c00 + wy * (c01 - c00);
        float c1 = c10 + wy * (c11 - c10);
        out_val[out_idx] = c0 + wz * (c1 - c0);

        float d_dux = in_x ? ((1.0f - wz) * ((1.0f - wy) * (c001 - c000) + wy * (c011 - c010))
                            + wz * ((1.0f - wy) * (c101 - c100) + wy * (c111 - c110))) : 0.0f;
        float d_duy = in_y ? ((1.0f - wz) * (c01 - c00) + wz * (c11 - c10)) : 0.0f;
        float d_duz = in_z ? (c1 - c0) : 0.0f;

        out_dgrid[out_idx * 3 + 0] = d_dux * sx;
        out_dgrid[out_idx * 3 + 1] = d_duy * sy;
        out_dgrid[out_idx * 3 + 2] = d_duz * sz;
    } else {
        // padding_mode == 'zeros': ATen grid_sampler_3d_backward semantics.
        if (ux <= -1.0f || ux >= float(nix) || uy <= -1.0f || uy >= float(niy) || uz <= -1.0f || uz >= float(niz)) {
            out_val[out_idx] = 0.0f;
            out_dgrid[out_idx * 3 + 0] = 0.0f;
            out_dgrid[out_idx * 3 + 1] = 0.0f;
            out_dgrid[out_idx * 3 + 2] = 0.0f;
            return;
        }
        int x0 = int(floor(ux)), x1 = x0 + 1;
        int y0 = int(floor(uy)), y1 = y0 + 1;
        int z0 = int(floor(uz)), z1 = z0 + 1;
        float wx = ux - float(x0);
        float wy = uy - float(y0);
        float wz = uz - float(z0);

        float c000 = fetch_zero_3d(vol, x0, y0, z0, nix, niy, niz);
        float c001 = fetch_zero_3d(vol, x1, y0, z0, nix, niy, niz);
        float c010 = fetch_zero_3d(vol, x0, y1, z0, nix, niy, niz);
        float c011 = fetch_zero_3d(vol, x1, y1, z0, nix, niy, niz);
        float c100 = fetch_zero_3d(vol, x0, y0, z1, nix, niy, niz);
        float c101 = fetch_zero_3d(vol, x1, y0, z1, nix, niy, niz);
        float c110 = fetch_zero_3d(vol, x0, y1, z1, nix, niy, niz);
        float c111 = fetch_zero_3d(vol, x1, y1, z1, nix, niy, niz);

        float c00 = c000 + wx * (c001 - c000);
        float c01 = c010 + wx * (c011 - c010);
        float c10 = c100 + wx * (c101 - c100);
        float c11 = c110 + wx * (c111 - c110);
        float c0 = c00 + wy * (c01 - c00);
        float c1 = c10 + wy * (c11 - c10);
        out_val[out_idx] = c0 + wz * (c1 - c0);

        float d_dux = (1.0f - wz) * ((1.0f - wy) * (c001 - c000) + wy * (c011 - c010))
                    + wz * ((1.0f - wy) * (c101 - c100) + wy * (c111 - c110));
        float d_duy = (1.0f - wz) * (c01 - c00) + wz * (c11 - c10);
        float d_duz = (c1 - c0);

        out_dgrid[out_idx * 3 + 0] = d_dux * sx;
        out_dgrid[out_idx * 3 + 1] = d_duy * sy;
        out_dgrid[out_idx * 3 + 2] = d_duz * sz;
    }
}

kernel void in_bounds_pair_3d(
    device const float* c_norm [[buffer(0)]],
    device const float* y_norm [[buffer(1)]],
    device float* out_mask [[buffer(2)]],
    constant int4& dims [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    int n_tot = dims.x;
    if (int(gid) >= n_tot) return;
    long p3 = long(gid) * 3L;
    float c0 = c_norm[p3 + 0], c1 = c_norm[p3 + 1], c2 = c_norm[p3 + 2];
    float y0 = y_norm[p3 + 0], y1 = y_norm[p3 + 1], y2 = y_norm[p3 + 2];
    bool ok = (c0 >= -1.0f && c0 <= 1.0f && c1 >= -1.0f && c1 <= 1.0f && c2 >= -1.0f && c2 <= 1.0f &&
               y0 >= -1.0f && y0 <= 1.0f && y1 >= -1.0f && y1 <= 1.0f && y2 >= -1.0f && y2 <= 1.0f);
    out_mask[gid] = ok ? 1.0f : 0.0f;
}
"""


_CUDA_SYN_LNCC_3D = r"""
__device__ inline int lncc_clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ inline float lncc_clamp_f(float v, float lo, float hi) {
    return fminf(fmaxf(v, lo), hi);
}

__device__ inline float fetch_zero_3d_cuda(const float* vol, int x, int y, int z, int nx, int ny, int nz) {
    if (x < 0 || x >= nx || y < 0 || y >= ny || z < 0 || z >= nz) return 0.0f;
    return vol[((long long)z * ny + y) * nx + x];
}

extern "C" __global__ void box_mean_x_3d(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int nx,
    int ny,
    int n_planes,
    int pad,
    int inc_pad
) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    if (ix >= nx) return;
    int x0 = ix - pad > 0 ? ix - pad : 0;
    int x1 = ix + pad < nx - 1 ? ix + pad : nx - 1;
    float inv_den = 1.0f / (inc_pad ? (float)(2 * pad + 1) : (float)(x1 - x0 + 1));

    for (int iy = blockIdx.y * blockDim.y + threadIdx.y; iy < ny; iy += gridDim.y * blockDim.y) {
        for (int izc = blockIdx.z * blockDim.z + threadIdx.z; izc < n_planes; izc += gridDim.z * blockDim.z) {
            long long base = ((long long)izc * ny + iy) * nx;
            float s = 0.0f;
            for (int k = x0; k <= x1; ++k) {
                s += src[base + k];
            }
            dst[base + ix] = s * inv_den;
        }
    }
}

extern "C" __global__ void box_mean_y_3d(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int nx,
    int ny,
    int n_planes,
    int pad,
    int inc_pad
) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    if (ix >= nx) return;

    for (int iy = blockIdx.y * blockDim.y + threadIdx.y; iy < ny; iy += gridDim.y * blockDim.y) {
        int y0 = iy - pad > 0 ? iy - pad : 0;
        int y1 = iy + pad < ny - 1 ? iy + pad : ny - 1;
        float inv_den = 1.0f / (inc_pad ? (float)(2 * pad + 1) : (float)(y1 - y0 + 1));
        for (int izc = blockIdx.z * blockDim.z + threadIdx.z; izc < n_planes; izc += gridDim.z * blockDim.z) {
            long long base = (long long)izc * ny * nx + ix;
            float s = 0.0f;
            for (int k = y0; k <= y1; ++k) {
                s += src[base + (long long)k * nx];
            }
            dst[base + (long long)iy * nx] = s * inv_den;
        }
    }
}

extern "C" __global__ void box_mean_z_3d(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int nx,
    int ny,
    int nz,
    int n_bc,
    int pad,
    int inc_pad
) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    if (ix >= nx) return;
    long long plane = (long long)ny * nx;
    int nz_total = nz * n_bc;

    for (int iy = blockIdx.y * blockDim.y + threadIdx.y; iy < ny; iy += gridDim.y * blockDim.y) {
        for (int iz_bc = blockIdx.z * blockDim.z + threadIdx.z; iz_bc < nz_total; iz_bc += gridDim.z * blockDim.z) {
            int bc = iz_bc / nz;
            int iz = iz_bc - bc * nz;
            int z0 = iz - pad > 0 ? iz - pad : 0;
            int z1 = iz + pad < nz - 1 ? iz + pad : nz - 1;
            float inv_den = 1.0f / (inc_pad ? (float)(2 * pad + 1) : (float)(z1 - z0 + 1));
            long long base = (long long)bc * nz * plane + (long long)iy * nx + ix;
            float s = 0.0f;
            for (int k = z0; k <= z1; ++k) {
                s += src[base + (long long)k * plane];
            }
            dst[base + (long long)iz * plane] = s * inv_den;
        }
    }
}

extern "C" __global__ void trilinear_warp_and_grad_3d(
    const float* __restrict__ img,
    const float* __restrict__ grid,
    float* __restrict__ out_val,
    float* __restrict__ out_dgrid,
    int nox,
    int noy,
    int noz,
    int nb,
    int nix,
    int niy,
    int niz,
    int flags
) {
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    if (ox >= nox) return;

    int pad_border = flags & 1;
    int img_batch_broadcast = (flags >> 1) & 1;
    float sx = (nix > 1) ? 0.5f * (float)(nix - 1) : 0.0f;
    float sy = (niy > 1) ? 0.5f * (float)(niy - 1) : 0.0f;
    float sz = (niz > 1) ? 0.5f * (float)(niz - 1) : 0.0f;
    int noz_total = noz * nb;

    for (int oy = blockIdx.y * blockDim.y + threadIdx.y; oy < noy; oy += gridDim.y * blockDim.y) {
        for (int oz_b = blockIdx.z * blockDim.z + threadIdx.z; oz_b < noz_total; oz_b += gridDim.z * blockDim.z) {
            int b = oz_b / noz;
            int oz = oz_b - b * noz;
            long long out_idx = (((long long)b * noz + oz) * noy + oy) * nox + ox;
            const float* gp = grid + out_idx * 3LL;
            float gx = gp[0], gy = gp[1], gz = gp[2];

            float ux = (nix > 1) ? (gx + 1.0f) * sx : 0.0f;
            float uy = (niy > 1) ? (gy + 1.0f) * sy : 0.0f;
            float uz = (niz > 1) ? (gz + 1.0f) * sz : 0.0f;

            const float* vol = img + (img_batch_broadcast ? 0LL : (long long)b * (long long)niz * niy * nix);

            if (pad_border) {
                // ATen clip_coordinates_set_grad: a coordinate on (or beyond) the border has zero gradient.
                bool in_x = (ux > 0.0f && ux < (float)(nix - 1));
                bool in_y = (uy > 0.0f && uy < (float)(niy - 1));
                bool in_z = (uz > 0.0f && uz < (float)(niz - 1));

                float uxc = lncc_clamp_f(ux, 0.0f, (float)(nix - 1));
                float uyc = lncc_clamp_f(uy, 0.0f, (float)(niy - 1));
                float uzc = lncc_clamp_f(uz, 0.0f, (float)(niz - 1));

                int max_x0 = nix - 2 > 0 ? nix - 2 : 0;
                int max_y0 = niy - 2 > 0 ? niy - 2 : 0;
                int max_z0 = niz - 2 > 0 ? niz - 2 : 0;
                int x0 = lncc_clamp_i((int)floorf(uxc), 0, max_x0);
                int y0 = lncc_clamp_i((int)floorf(uyc), 0, max_y0);
                int z0 = lncc_clamp_i((int)floorf(uzc), 0, max_z0);
                int x1 = x0 + 1 < nix - 1 ? x0 + 1 : nix - 1;
                int y1 = y0 + 1 < niy - 1 ? y0 + 1 : niy - 1;
                int z1 = z0 + 1 < niz - 1 ? z0 + 1 : niz - 1;

                float wx = uxc - (float)x0;
                float wy = uyc - (float)y0;
                float wz = uzc - (float)z0;

                long long stride_y = nix;
                long long stride_z = (long long)nix * niy;
                float c000 = vol[z0 * stride_z + y0 * stride_y + x0];
                float c001 = vol[z0 * stride_z + y0 * stride_y + x1];
                float c010 = vol[z0 * stride_z + y1 * stride_y + x0];
                float c011 = vol[z0 * stride_z + y1 * stride_y + x1];
                float c100 = vol[z1 * stride_z + y0 * stride_y + x0];
                float c101 = vol[z1 * stride_z + y0 * stride_y + x1];
                float c110 = vol[z1 * stride_z + y1 * stride_y + x0];
                float c111 = vol[z1 * stride_z + y1 * stride_y + x1];

                float c00 = c000 + wx * (c001 - c000);
                float c01 = c010 + wx * (c011 - c010);
                float c10 = c100 + wx * (c101 - c100);
                float c11 = c110 + wx * (c111 - c110);
                float c0 = c00 + wy * (c01 - c00);
                float c1 = c10 + wy * (c11 - c10);
                out_val[out_idx] = c0 + wz * (c1 - c0);

                float d_dux = in_x ? ((1.0f - wz) * ((1.0f - wy) * (c001 - c000) + wy * (c011 - c010))
                                    + wz * ((1.0f - wy) * (c101 - c100) + wy * (c111 - c110))) : 0.0f;
                float d_duy = in_y ? ((1.0f - wz) * (c01 - c00) + wz * (c11 - c10)) : 0.0f;
                float d_duz = in_z ? (c1 - c0) : 0.0f;

                out_dgrid[out_idx * 3LL + 0] = d_dux * sx;
                out_dgrid[out_idx * 3LL + 1] = d_duy * sy;
                out_dgrid[out_idx * 3LL + 2] = d_duz * sz;
            } else {
                if (ux <= -1.0f || ux >= (float)nix || uy <= -1.0f || uy >= (float)niy || uz <= -1.0f || uz >= (float)niz) {
                    out_val[out_idx] = 0.0f;
                    out_dgrid[out_idx * 3LL + 0] = 0.0f;
                    out_dgrid[out_idx * 3LL + 1] = 0.0f;
                    out_dgrid[out_idx * 3LL + 2] = 0.0f;
                    continue;
                }
                int x0 = (int)floorf(ux), x1 = x0 + 1;
                int y0 = (int)floorf(uy), y1 = y0 + 1;
                int z0 = (int)floorf(uz), z1 = z0 + 1;
                float wx = ux - (float)x0;
                float wy = uy - (float)y0;
                float wz = uz - (float)z0;

                float c000 = fetch_zero_3d_cuda(vol, x0, y0, z0, nix, niy, niz);
                float c001 = fetch_zero_3d_cuda(vol, x1, y0, z0, nix, niy, niz);
                float c010 = fetch_zero_3d_cuda(vol, x0, y1, z0, nix, niy, niz);
                float c011 = fetch_zero_3d_cuda(vol, x1, y1, z0, nix, niy, niz);
                float c100 = fetch_zero_3d_cuda(vol, x0, y0, z1, nix, niy, niz);
                float c101 = fetch_zero_3d_cuda(vol, x1, y0, z1, nix, niy, niz);
                float c110 = fetch_zero_3d_cuda(vol, x0, y1, z1, nix, niy, niz);
                float c111 = fetch_zero_3d_cuda(vol, x1, y1, z1, nix, niy, niz);

                float c00 = c000 + wx * (c001 - c000);
                float c01 = c010 + wx * (c011 - c010);
                float c10 = c100 + wx * (c101 - c100);
                float c11 = c110 + wx * (c111 - c110);
                float c0 = c00 + wy * (c01 - c00);
                float c1 = c10 + wy * (c11 - c10);
                out_val[out_idx] = c0 + wz * (c1 - c0);

                float d_dux = (1.0f - wz) * ((1.0f - wy) * (c001 - c000) + wy * (c011 - c010))
                            + wz * ((1.0f - wy) * (c101 - c100) + wy * (c111 - c110));
                float d_duy = (1.0f - wz) * (c01 - c00) + wz * (c11 - c10);
                float d_duz = (c1 - c0);

                out_dgrid[out_idx * 3LL + 0] = d_dux * sx;
                out_dgrid[out_idx * 3LL + 1] = d_duy * sy;
                out_dgrid[out_idx * 3LL + 2] = d_duz * sz;
            }
        }
    }
}

extern "C" __global__ void in_bounds_pair_3d(
    const float* __restrict__ c_norm,
    const float* __restrict__ y_norm,
    float* __restrict__ out_mask,
    int n_tot
) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_tot; i += gridDim.x * blockDim.x) {
        long long p3 = (long long)i * 3LL;
        float c0 = c_norm[p3 + 0], c1 = c_norm[p3 + 1], c2 = c_norm[p3 + 2];
        float y0 = y_norm[p3 + 0], y1 = y_norm[p3 + 1], y2 = y_norm[p3 + 2];
        bool ok = (c0 >= -1.0f && c0 <= 1.0f && c1 >= -1.0f && c1 <= 1.0f && c2 >= -1.0f && c2 <= 1.0f &&
                   y0 >= -1.0f && y0 <= 1.0f && y1 >= -1.0f && y1 <= 1.0f && y2 >= -1.0f && y2 <= 1.0f);
        out_mask[i] = ok ? 1.0f : 0.0f;
    }
}
"""

_LIB_KEY = "syn_lncc_3d"


# ==============================================================================
# Primitives
# ==============================================================================

def fused_box_mean_3d(x: torch.Tensor, window_size: int, count_include_pad: bool = False) -> torch.Tensor:
    """Separable stride-1 3-D box mean of ``(B, C, Z, Y, X)`` (zero padding ``window_size // 2``).

    ``count_include_pad=False`` averages over in-image voxels only (as
    :func:`antstorch.syn.core.losses.box_mean_nd`); ``True`` divides by the full window size.
    Uses the Metal / CUDA kernels for ``float32`` without autograd, otherwise exact PyTorch.
    """
    if window_size <= 1:
        return x.clone()
    if (
        x.ndim == 5
        and x.dtype == torch.float32
        and window_size % 2 == 1
        and window_size <= MAX_FUSED_WINDOW
        and not (x.requires_grad and torch.is_grad_enabled())
    ):
        b, c, nz, ny, nx = x.shape
        n_bc = b * c
        n_planes = n_bc * nz
        if n_bc < (1 << 20) and n_planes > 0 and nx > 0 and ny > 0:
            if has_mps_shader_backend(x.device):
                lib = _get_msl_lib(_LIB_KEY, _MSL_SYN_LNCC_3D)
                if lib is not None:
                    x_c = x if x.is_contiguous() else x.contiguous()
                    dev = x_c.device
                    pad = window_size // 2
                    inc = 1 if count_include_pad else 0
                    p_xy = _cached_int4(dev, nx, ny, n_planes, pad | (inc << 8))
                    p_z = _cached_int4(dev, nx, ny, nz, pad | (inc << 8) | (n_bc << 9))
                    buf1 = torch.empty_like(x_c)
                    buf2 = torch.empty_like(x_c)
                    lib.box_mean_x_3d(x_c, buf1, p_xy, threads=(nx, ny, n_planes))
                    lib.box_mean_y_3d(buf1, buf2, p_xy, threads=(nx, ny, n_planes))
                    lib.box_mean_z_3d(buf2, buf1, p_z, threads=(nx, ny, nz * n_bc))
                    return buf1
            if has_cuda_nvrtc_backend(x.device):
                dev = x.device
                fn_x = _get_cuda_kernel(_LIB_KEY, _CUDA_SYN_LNCC_3D, "box_mean_x_3d", dev)
                fn_y = _get_cuda_kernel(_LIB_KEY, _CUDA_SYN_LNCC_3D, "box_mean_y_3d", dev) if fn_x is not None else None
                fn_z = _get_cuda_kernel(_LIB_KEY, _CUDA_SYN_LNCC_3D, "box_mean_z_3d", dev) if fn_y is not None else None
                if fn_x is not None and fn_y is not None and fn_z is not None:
                    x_c = x if x.is_contiguous() else x.contiguous()
                    pad = int(window_size // 2)
                    inc = 1 if count_include_pad else 0
                    buf1 = torch.empty_like(x_c)
                    buf2 = torch.empty_like(x_c)
                    gx = _ceil_div(nx, 32)
                    gy = min(_ceil_div(ny, 8), 65535)
                    gz_xy = min(n_planes, 65535)
                    gz_z = min(nz * n_bc, 65535)
                    fn_x(grid=(gx, gy, gz_xy), block=(32, 8, 1), args=[x_c, buf1, int(nx), int(ny), int(n_planes), pad, inc])
                    fn_y(grid=(gx, gy, gz_xy), block=(32, 8, 1), args=[buf1, buf2, int(nx), int(ny), int(n_planes), pad, inc])
                    fn_z(grid=(gx, gy, gz_z), block=(32, 8, 1), args=[buf2, buf1, int(nx), int(ny), int(nz), int(n_bc), pad, inc])
                    return buf1
    return _separable_avg_pool_nd(x, window_size, count_include_pad=count_include_pad)


def fused_box_mean_adjoint_3d(g: torch.Tensor, window_size: int, pad_ratios: Tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Exact transpose of ``fused_box_mean_3d(..., count_include_pad=False)`` applied to ``g``.

    ``pad_ratios`` are the per-axis ``window_size / in-image count`` views from
    :func:`antstorch.syn.core.losses._get_window_count_views` (third element).
    """
    if window_size <= 1:
        return g.clone()
    scaled = g.clone()
    for pr in pad_ratios:
        scaled.mul_(pr)
    return fused_box_mean_3d(scaled, window_size, count_include_pad=True)


def fused_trilinear_warp_and_grad_3d(
    img: torch.Tensor,
    grid: torch.Tensor,
    padding_mode: str = "border",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Trilinear sample of ``img`` at ``grid`` and its exact derivative w.r.t. the grid, without autograd.

    Parameters
    ----------
    img : Tensor ``(B_img, 1, Z_i, Y_i, X_i)``, ``B_img`` equal to the grid batch or 1
    grid : Tensor ``(B, Z_o, Y_o, X_o, 3)``, normalized ``(gx, gy, gz)``, ``align_corners=True``
    padding_mode : ``'border'`` or ``'zeros'``

    Returns
    -------
    (warped ``(B, 1, Z_o, Y_o, X_o)``, d_grid ``(B, Z_o, Y_o, X_o, 3)``), equal to
    ``grid_sample(img, grid, mode='bilinear', align_corners=True)`` and the gradient of its sum
    with respect to ``grid``.
    """
    b, noz, noy, nox, _ = grid.shape
    b_img, c_img, niz, niy, nix = img.shape
    if (
        c_img == 1
        and img.dtype == torch.float32
        and grid.dtype == torch.float32
        and (b_img == b or b_img == 1)
        and padding_mode in ("zeros", "border")
        and b * noz * noy * nox > 0
        and img.device == grid.device
    ):
        flags = (1 if padding_mode == "border" else 0) | ((1 if (b_img == 1 and b > 1) else 0) << 1)
        if has_mps_shader_backend(img.device):
            lib = _get_msl_lib(_LIB_KEY, _MSL_SYN_LNCC_3D)
            if lib is not None:
                img_c = img if img.is_contiguous() else img.contiguous()
                grid_c = grid if grid.is_contiguous() else grid.contiguous()
                dev = img_c.device
                out_val = torch.empty((b, 1, noz, noy, nox), device=dev, dtype=torch.float32)
                out_dgrid = torch.empty((b, noz, noy, nox, 3), device=dev, dtype=torch.float32)
                dims_t = _cached_int4(dev, nox, noy, noz, b)
                cfg_t = _cached_int4(dev, nix, niy, niz, flags)
                lib.trilinear_warp_and_grad_3d(img_c, grid_c, out_val, out_dgrid, dims_t, cfg_t, threads=(nox, noy, noz * b))
                return out_val, out_dgrid
        if has_cuda_nvrtc_backend(img.device):
            dev = img.device
            fn = _get_cuda_kernel(_LIB_KEY, _CUDA_SYN_LNCC_3D, "trilinear_warp_and_grad_3d", dev)
            if fn is not None:
                img_c = img if img.is_contiguous() else img.contiguous()
                grid_c = grid if grid.is_contiguous() else grid.contiguous()
                out_val = torch.empty((b, 1, noz, noy, nox), device=dev, dtype=torch.float32)
                out_dgrid = torch.empty((b, noz, noy, nox, 3), device=dev, dtype=torch.float32)
                gx = _ceil_div(nox, 8)
                gy = min(_ceil_div(noy, 8), 65535)
                gz = min(_ceil_div(noz * b, 4), 65535)
                fn(
                    grid=(gx, gy, gz),
                    block=(8, 8, 4),
                    args=[img_c, grid_c, out_val, out_dgrid, int(nox), int(noy), int(noz), int(b),
                          int(nix), int(niy), int(niz), int(flags)],
                )
                return out_val, out_dgrid

    # Exact ATen fallback (CPU, float64, missing backend).
    img_exp = img.expand(b, -1, -1, -1, -1) if (b_img == 1 and b > 1) else img
    with torch.enable_grad():
        g_req = grid.detach().requires_grad_(True)
        w_out = F.grid_sample(img_exp.detach().to(grid.dtype), g_req, mode="bilinear",
                              padding_mode=padding_mode, align_corners=True)
        d_grid = torch.autograd.grad(w_out.sum(), g_req)[0]
    return w_out.detach(), d_grid.detach()


def fused_in_bounds_pair_3d(c_norm: torch.Tensor, y_norm: torch.Tensor) -> torch.Tensor:
    """``((c_norm in [-1, 1]^3) & (y_norm in [-1, 1]^3)).unsqueeze(1)`` as a float mask, one launch on GPU."""
    if (
        c_norm.ndim == 5
        and c_norm.shape[-1] == 3
        and y_norm.shape == c_norm.shape
        and c_norm.dtype == torch.float32
        and y_norm.dtype == torch.float32
        and c_norm.device == y_norm.device
    ):
        dev = c_norm.device
        b_sz, nz, ny, nx, _ = c_norm.shape
        n_tot = int(b_sz * nz * ny * nx)
        if n_tot > 0 and has_mps_shader_backend(dev):
            lib = _get_msl_lib(_LIB_KEY, _MSL_SYN_LNCC_3D)
            if lib is not None:
                c_c = c_norm if c_norm.is_contiguous() else c_norm.contiguous()
                y_c = y_norm if y_norm.is_contiguous() else y_norm.contiguous()
                out = torch.empty((b_sz, 1, nz, ny, nx), device=dev, dtype=torch.float32)
                lib.in_bounds_pair_3d(c_c, y_c, out, _cached_int4(dev, n_tot, 0, 0, 0), threads=(n_tot, 1, 1))
                return out
        if n_tot > 0 and has_cuda_nvrtc_backend(dev):
            fn = _get_cuda_kernel(_LIB_KEY, _CUDA_SYN_LNCC_3D, "in_bounds_pair_3d", dev)
            if fn is not None:
                c_c = c_norm if c_norm.is_contiguous() else c_norm.contiguous()
                y_c = y_norm if y_norm.is_contiguous() else y_norm.contiguous()
                out = torch.empty((b_sz, 1, nz, ny, nx), device=dev, dtype=torch.float32)
                gx = min(_ceil_div(n_tot, 256), 1_048_576)
                fn(grid=(gx, 1, 1), block=(256, 1, 1), args=[c_c, y_c, out, n_tot])
                return out
    in_c = ((c_norm >= -1.0) & (c_norm <= 1.0)).all(dim=-1)
    in_y = ((y_norm >= -1.0) & (y_norm <= 1.0)).all(dim=-1)
    return (in_c & in_y).unsqueeze(1).to(c_norm.dtype)


# ==============================================================================
# Two-sided LNCC / CC^2 loss and exact grid gradients
# ==============================================================================

def exact_lncc_2sided_loss_and_grad_3d(
    i_img: torch.Tensor,
    grid_i: torch.Tensor,
    j_img: torch.Tensor,
    grid_j: torch.Tensor,
    window_size: int,
    *,
    squared: bool = True,
    in_bounds_mask: Optional[torch.Tensor] = None,
    padding_mode: str = "border",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric LNCC / CC^2 loss of two resampled images and its exact gradients w.r.t. both grids.

    Computes, with no autograd graph, the value of
    ``local_ncc_loss_nd(grid_sample(i_img, grid_i), grid_sample(j_img, grid_j), mask=in_bounds_mask,
    window_size=window_size, squared=squared)`` (``align_corners=True``) and
    ``(d loss / d grid_i, d loss / d grid_j)`` -- the same numbers autograd gives for that
    expression, but from fused sampling/box-mean kernels and the hand-written adjoint of the
    local-moment chain. Ported from syntx's ``exact_lncc_2sided_loss_and_grad_3d``.

    Parameters
    ----------
    i_img, j_img : Tensor ``(1 or B, 1, Z, Y, X)``
    grid_i, grid_j : Tensor ``(B, Z_o, Y_o, X_o, 3)`` normalized sampling grids
    window_size : int
        Odd box-window size (the caller applies ``local_ncc_loss_nd``'s small-image reduction).
    squared : bool
        CC^2 (``'cc2'``/``'lncc2'``) when True, CC (``'cc'``/``'lncc'``) otherwise.
    in_bounds_mask : Tensor ``(B, 1, Z_o, Y_o, X_o)``, optional
        Voxels evaluated (with the usual ``var > 1e-6`` activity test); ``None`` averages over
        every voxel, like ``local_ncc_loss_nd(mask=None)``.
    padding_mode : ``'border'`` (SyN) or ``'zeros'``

    Returns
    -------
    (loss, grad_grid_i, grad_grid_j) : 0-dim tensor, ``grid_i``-shaped, ``grid_j``-shaped
    """
    with torch.no_grad():
        i_mid, di_dgrid = fused_trilinear_warp_and_grad_3d(i_img, grid_i, padding_mode=padding_mode)
        j_mid, dj_dgrid = fused_trilinear_warp_and_grad_3d(j_img, grid_j, padding_mode=padding_mode)
        b_sz = i_mid.shape[0]
        _, _, pad_ratios = _get_window_count_views(tuple(i_mid.shape[2:]), int(window_size), i_mid.device, i_mid.dtype)

        m1 = fused_box_mean_3d(torch.cat([i_mid, j_mid], dim=0), window_size, count_include_pad=False)
        f_c = i_mid - m1[:b_sz]
        m_c = j_mid - m1[b_sz:]
        del m1, i_mid, j_mid

        sec = fused_box_mean_3d(torch.cat([f_c.square(), m_c.square(), f_c * m_c], dim=0), window_size,
                                count_include_pad=False)
        ivar_raw = sec[:b_sz]
        jvar_raw = sec[b_sz: 2 * b_sz]
        ij_cov = sec[2 * b_sz:]
        ivar = torch.clamp(ivar_raw, min=0.0)
        jvar = torch.clamp(jvar_raw, min=0.0)
        s_i = torch.clamp(ivar, min=1e-6)
        s_j = torch.clamp(jvar, min=1e-6)

        if squared:
            denom = s_i * s_j + 1e-8
            cc_raw = (ij_cov * ij_cov) / denom
            cc_metric = torch.clamp(cc_raw, min=0.0, max=1.0)
            in_clamp = ((cc_raw >= 0.0) & (cc_raw <= 1.0)).to(f_c.dtype)
        else:
            sqrt_prod = torch.sqrt(s_i * s_j)
            denom = sqrt_prod + 1e-6
            cc_raw = ij_cov / denom
            cc_metric = torch.clamp(cc_raw, min=-1.0, max=1.0)
            in_clamp = ((cc_raw >= -1.0) & (cc_raw <= 1.0)).to(f_c.dtype)

        if in_bounds_mask is not None:
            m_b = in_bounds_mask if in_bounds_mask.dim() == 5 else in_bounds_mask.unsqueeze(1)
            active = ((ivar > 1e-6) & (jvar > 1e-6) & (m_b > 0.5)).to(f_c.dtype)
            num_b = (cc_metric * active).flatten(1).sum(dim=1)
            den_b = active.flatten(1).sum(dim=1) + 1e-8
            loss = -(num_b / den_b).sum()
            w_grad = -(active / den_b.view(b_sz, 1, 1, 1, 1)) * in_clamp
        else:
            n_elem = float(cc_metric[0].numel())
            loss = -cc_metric.flatten(1).mean(dim=1).sum()
            w_grad = (-1.0 / n_elem) * in_clamp

        # d loss / d (cov, var_i, var_j); the variance floors pass the gradient only where active.
        i_act = (ivar_raw >= 1e-6).to(f_c.dtype)
        j_act = (jvar_raw >= 1e-6).to(f_c.dtype)
        if squared:
            g_cov = w_grad * (2.0 * ij_cov / denom)
            g_ivar = -w_grad * (cc_raw * s_j / denom) * i_act
            g_jvar = -w_grad * (cc_raw * s_i / denom) * j_act
        else:
            g_cov = w_grad / denom
            inv_d = 0.5 * ij_cov / (denom * denom * torch.clamp(sqrt_prod, min=1e-12))
            g_ivar = -w_grad * (inv_d * s_j) * i_act
            g_jvar = -w_grad * (inv_d * s_i) * j_act

        # Back through sec = B[f_c^2, m_c^2, f_c m_c] and f_c = I - B[I], m_c = J - B[J].
        u_sec = fused_box_mean_adjoint_3d(torch.cat([g_ivar, g_jvar, g_cov], dim=0), window_size, pad_ratios)
        g_fc = 2.0 * u_sec[:b_sz] * f_c + u_sec[2 * b_sz:] * m_c
        g_mc = 2.0 * u_sec[b_sz: 2 * b_sz] * m_c + u_sec[2 * b_sz:] * f_c
        del u_sec, sec, ivar_raw, jvar_raw, ivar, jvar, s_i, s_j, ij_cov, f_c, m_c

        u_m1 = fused_box_mean_adjoint_3d(torch.cat([g_fc, g_mc], dim=0), window_size, pad_ratios)
        g_i = g_fc - u_m1[:b_sz]
        g_j = g_mc - u_m1[b_sz:]
        del g_fc, g_mc, u_m1

        grad_grid_i = di_dgrid.mul_(g_i.squeeze(1).unsqueeze(-1))
        grad_grid_j = dj_dgrid.mul_(g_j.squeeze(1).unsqueeze(-1))
        return loss, grad_grid_i, grad_grid_j
