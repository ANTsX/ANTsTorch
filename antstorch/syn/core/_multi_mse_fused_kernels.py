"""Fused multi-channel mean-squares term for label-guided (``label_msq``/``mse``) SyN.

The multi-metric SyN objective evaluates one mean-squares term per label (``label_msq``: the
binary masks ``label == value`` of the fixed and moving label maps) or per downsampled mask
(``mse`` at coarser levels). Through :class:`~antstorch.syn.core.grid.AnalyticalGridSample` each
term costs two ``grid_sample`` calls forward and, backward, the central-difference gradient of
both images plus two more 3-channel ``grid_sample`` calls -- about 34 full-volume passes per
iteration for 16 labels.

:class:`FusedMultiMSE3D` evaluates *all* the terms of a group in one GPU launch per objective
call, computing the same quantities as that path:

* ``a_l = trilinear(A_l, fixed_grid)``, ``b_l = trilinear(B_l, moving_grid)`` (``border``
  padding, ``align_corners=True``);
* the analytical grid gradient of :class:`AnalyticalGridSample`: the central-difference image
  gradient ``(A[i+1] - A[i-1]) / 2`` *with the same wrap-around at the volume edges as*
  ``torch.roll``, sampled trilinearly at the grid and scaled by ``(size - 1) / 2``;
* the loss ``sum_l w_l * sum(valid * (a_l - b_l)^2) / max(sum(valid), 1e-8)`` and its gradients
  with respect to both sampling grids.

In ``label`` mode the channel values are built inside the kernel from the label maps (the 32
label voxels a sample needs are read once and compared against every label value), so no mask
volume is ever materialized. In ``channel`` mode the channels are a stacked ``(1, L, Z, Y, X)``
tensor per side (the downsampled masks of the coarser levels).

The values agree with the per-term ``AnalyticalGridSample`` path to float32 rounding (the
trilinear weights are applied in lerp form, and the channel sums are accumulated per voxel).

The per-voxel body is written once and specialized for Metal (``torch.mps.compile_shader``)
and CUDA (NVRTC); :func:`c_source` gives the same body as plain C, which the tests compile on
the host to check the kernel arithmetic against the PyTorch path on CPU. The kernels are
covered by ``ANTSTORCH_DISABLE_FUSED_SYN_KERNELS`` / ``ANTSTORCH_DISABLE_CUSTOM_KERNELS``.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from ._fused_kernels import (
    _cached_int4,
    _ceil_div,
    _get_cuda_kernel,
    _get_msl_lib,
    has_cuda_nvrtc_backend,
    has_mps_shader_backend,
)

# ------------------------------------------------------------------------------------------------
# Shared per-voxel body. Tokens: QUAL (function qualifier), GCF (global const float*),
# GF (global float*), TF/TCF/TI (thread-local float*/const float*/int*), IDX (64-bit index),
# FLOOR, UNROLL (a line holding an unroll pragma or nothing).
# ------------------------------------------------------------------------------------------------
_BODY = r"""
QUAL float mm_clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }
QUAL int mm_clampi(int x, int lo, int hi) { return x < lo ? lo : (x > hi ? hi : x); }

// Offsets of the 32 voxels a trilinear sample of a central-difference gradient needs, and the
// weights/scales of one side. idx[k] (k = dz*4 + dy*2 + dx) are the 8 cell corners;
// idx[8 + k], idx[16 + k], idx[24 + k] the outer x/y/z neighbours of corner k (wrapping around
// the volume like torch.roll). w = (wx, wy, wz, sx, sy, sz).
QUAL void mm_setup(float g0, float g1, float g2, int nx, int ny, int nz, TI idx, TF w) {
    float sx = (nx > 1) ? 0.5f * (float)(nx - 1) : 0.0f;
    float sy = (ny > 1) ? 0.5f * (float)(ny - 1) : 0.0f;
    float sz = (nz > 1) ? 0.5f * (float)(nz - 1) : 0.0f;
    float ux = mm_clampf((nx > 1) ? (g0 + 1.0f) * sx : 0.0f, 0.0f, (float)(nx - 1));
    float uy = mm_clampf((ny > 1) ? (g1 + 1.0f) * sy : 0.0f, 0.0f, (float)(ny - 1));
    float uz = mm_clampf((nz > 1) ? (g2 + 1.0f) * sz : 0.0f, 0.0f, (float)(nz - 1));
    if (!(ux == ux)) ux = 0.0f;
    if (!(uy == uy)) uy = 0.0f;
    if (!(uz == uz)) uz = 0.0f;
    int x0 = mm_clampi((int)FLOOR(ux), 0, nx > 2 ? nx - 2 : 0);
    int y0 = mm_clampi((int)FLOOR(uy), 0, ny > 2 ? ny - 2 : 0);
    int z0 = mm_clampi((int)FLOOR(uz), 0, nz > 2 ? nz - 2 : 0);
    int x1 = (x0 + 1 < nx) ? x0 + 1 : nx - 1;
    int y1 = (y0 + 1 < ny) ? y0 + 1 : ny - 1;
    int z1 = (z0 + 1 < nz) ? z0 + 1 : nz - 1;
    int xs[2] = {x0, x1};
    int ys[2] = {y0, y1};
    int zs[2] = {z0, z1};
    int xo[2] = {(x0 - 1 + nx) % nx, (x1 + 1) % nx};
    int yo[2] = {(y0 - 1 + ny) % ny, (y1 + 1) % ny};
    int zo[2] = {(z0 - 1 + nz) % nz, (z1 + 1) % nz};
UNROLL
    for (int k = 0; k < 8; ++k) {
        int dx = k & 1, dy = (k >> 1) & 1, dz = (k >> 2) & 1;
        idx[k] = (zs[dz] * ny + ys[dy]) * nx + xs[dx];
        idx[8 + k] = (zs[dz] * ny + ys[dy]) * nx + xo[dx];
        idx[16 + k] = (zs[dz] * ny + yo[dy]) * nx + xs[dx];
        idx[24 + k] = (zo[dz] * ny + ys[dy]) * nx + xs[dx];
    }
    w[0] = ux - (float)x0;
    w[1] = uy - (float)y0;
    w[2] = uz - (float)z0;
    w[3] = sx;
    w[4] = sy;
    w[5] = sz;
}

QUAL float mm_tri(float c000, float c001, float c010, float c011,
                  float c100, float c101, float c110, float c111, float wx, float wy, float wz) {
    float c00 = c000 + wx * (c001 - c000);
    float c01 = c010 + wx * (c011 - c010);
    float c10 = c100 + wx * (c101 - c100);
    float c11 = c110 + wx * (c111 - c110);
    float c0 = c00 + wy * (c01 - c00);
    float c1 = c10 + wy * (c11 - c10);
    return c0 + wz * (c1 - c0);
}

// r[0] = trilinear value; r[1..3] = trilinear sample of the (x, y, z) central differences.
QUAL void mm_sample(TCF v, TCF w, TF r, int need_grad) {
    float wx = w[0], wy = w[1], wz = w[2];
    r[0] = mm_tri(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], wx, wy, wz);
    if (need_grad) {
        float gx[8], gy[8], gz[8];
UNROLL
        for (int k = 0; k < 8; ++k) {
            int dx = k & 1, dy = (k >> 1) & 1, dz = (k >> 2) & 1;
            gx[k] = dx ? (v[8 + k] - v[k - 1]) / 2.0f : (v[k + 1] - v[8 + k]) / 2.0f;
            gy[k] = dy ? (v[16 + k] - v[k - 2]) / 2.0f : (v[k + 2] - v[16 + k]) / 2.0f;
            gz[k] = dz ? (v[24 + k] - v[k - 4]) / 2.0f : (v[k + 4] - v[24 + k]) / 2.0f;
        }
        r[1] = mm_tri(gx[0], gx[1], gx[2], gx[3], gx[4], gx[5], gx[6], gx[7], wx, wy, wz);
        r[2] = mm_tri(gy[0], gy[1], gy[2], gy[3], gy[4], gy[5], gy[6], gy[7], wx, wy, wz);
        r[3] = mm_tri(gz[0], gz[1], gz[2], gz[3], gz[4], gz[5], gz[6], gz[7], wx, wy, wz);
    }
}

// One output voxel i: e = sum_l w_l (a_l - b_l)^2 and the unnormalized grid gradients
// gf = sum_l 2 w_l (a_l - b_l) grad a_l * s_fixed, gm = -sum_l 2 w_l (a_l - b_l) grad b_l * s_moving.
QUAL void mm_voxel(GCF grid_f, GCF grid_m, GCF src_a, GCF src_b, GCF labvals, GCF weights,
                   int fx, int fy, int fz, int mx, int my, int mz,
                   int n_ch, int label_mode, int need_grad, int i,
                   GF out_e, GF out_gf, GF out_gm) {
    int ia[32];
    int ib[32];
    float wa[6];
    float wb[6];
    IDX p3 = (IDX)i * 3;
    mm_setup(grid_f[p3], grid_f[p3 + 1], grid_f[p3 + 2], fx, fy, fz, ia, wa);
    mm_setup(grid_m[p3], grid_m[p3 + 1], grid_m[p3 + 2], mx, my, mz, ib, wb);
    float la[32];
    float lb[32];
    if (label_mode) {
UNROLL
        for (int j = 0; j < 32; ++j) {
            la[j] = src_a[ia[j]];
            lb[j] = src_b[ib[j]];
        }
    }
    IDX stride_a = (IDX)fx * fy * fz;
    IDX stride_b = (IDX)mx * my * mz;
    float va[32];
    float vb[32];
    float ra[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float rb[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float e = 0.0f, gf0 = 0.0f, gf1 = 0.0f, gf2 = 0.0f, gm0 = 0.0f, gm1 = 0.0f, gm2 = 0.0f;
    for (int l = 0; l < n_ch; ++l) {
        if (label_mode) {
            float lv = labvals[l];
UNROLL
            for (int j = 0; j < 32; ++j) {
                va[j] = (la[j] == lv) ? 1.0f : 0.0f;
                vb[j] = (lb[j] == lv) ? 1.0f : 0.0f;
            }
        } else {
            IDX oa = (IDX)l * stride_a;
            IDX ob = (IDX)l * stride_b;
UNROLL
            for (int j = 0; j < 32; ++j) {
                va[j] = src_a[oa + ia[j]];
                vb[j] = src_b[ob + ib[j]];
            }
        }
        mm_sample(va, wa, ra, need_grad);
        mm_sample(vb, wb, rb, need_grad);
        float wl = weights[l];
        float d = ra[0] - rb[0];
        e += wl * (d * d);
        if (need_grad) {
            float c = 2.0f * wl * d;
            gf0 += c * ra[1];
            gf1 += c * ra[2];
            gf2 += c * ra[3];
            gm0 -= c * rb[1];
            gm1 -= c * rb[2];
            gm2 -= c * rb[3];
        }
    }
    out_e[i] = e;
    if (need_grad) {
        out_gf[p3] = gf0 * wa[3];
        out_gf[p3 + 1] = gf1 * wa[4];
        out_gf[p3 + 2] = gf2 * wa[5];
        out_gm[p3] = gm0 * wb[3];
        out_gm[p3 + 1] = gm1 * wb[4];
        out_gm[p3 + 2] = gm2 * wb[5];
    }
}
"""


def _specialize(body: str, **tokens: str) -> str:
    out = body
    # Longest tokens first so that e.g. "TCF" is not clobbered by "TF"/"GCF" by "GF".
    for key in sorted(tokens, key=len, reverse=True):
        out = out.replace(key, tokens[key])
    return out


_MSL_TOKENS = dict(QUAL="inline", GCF="device const float*", GF="device float*", TCF="thread const float*",
                   TF="thread float*", TI="thread int*", IDX="long", FLOOR="floor", UNROLL="")
_CUDA_TOKENS = dict(QUAL="__device__ __forceinline__", GCF="const float* __restrict__", GF="float* __restrict__",
                    TCF="const float*", TF="float*", TI="int*", IDX="long long", FLOOR="floorf",
                    UNROLL="#pragma unroll")
_C_TOKENS = dict(QUAL="static inline", GCF="const float*", GF="float*", TCF="const float*", TF="float*",
                 TI="int*", IDX="long long", FLOOR="floorf", UNROLL="")

_MSL_MULTI_MSE_3D = "#include <metal_stdlib>\nusing namespace metal;\n" + _specialize(_BODY, **_MSL_TOKENS) + r"""
kernel void multi_mse_3d(
    device const float* grid_f [[buffer(0)]],
    device const float* grid_m [[buffer(1)]],
    device const float* src_a [[buffer(2)]],
    device const float* src_b [[buffer(3)]],
    device const float* labvals [[buffer(4)]],
    device const float* weights [[buffer(5)]],
    device float* out_e [[buffer(6)]],
    device float* out_gf [[buffer(7)]],
    device float* out_gm [[buffer(8)]],
    constant int4& fdims [[buffer(9)]],
    constant int4& mdims [[buffer(10)]],
    constant int4& cfg [[buffer(11)]],
    uint gid [[thread_position_in_grid]]
) {
    // fdims = (fx, fy, fz, n_vox), mdims = (mx, my, mz, n_ch), cfg = (label_mode, need_grad, 0, 0).
    int i = int(gid);
    if (i >= fdims.w) return;
    mm_voxel(grid_f, grid_m, src_a, src_b, labvals, weights, fdims.x, fdims.y, fdims.z,
             mdims.x, mdims.y, mdims.z, mdims.w, cfg.x, cfg.y, i, out_e, out_gf, out_gm);
}
"""

_CUDA_MULTI_MSE_3D = _specialize(_BODY, **_CUDA_TOKENS) + r"""
extern "C" __global__ void multi_mse_3d(
    const float* __restrict__ grid_f, const float* __restrict__ grid_m,
    const float* __restrict__ src_a, const float* __restrict__ src_b,
    const float* __restrict__ labvals, const float* __restrict__ weights,
    float* __restrict__ out_e, float* __restrict__ out_gf, float* __restrict__ out_gm,
    int fx, int fy, int fz, int n_vox, int mx, int my, int mz, int n_ch, int label_mode, int need_grad
) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_vox; i += gridDim.x * blockDim.x) {
        mm_voxel(grid_f, grid_m, src_a, src_b, labvals, weights, fx, fy, fz, mx, my, mz,
                 n_ch, label_mode, need_grad, i, out_e, out_gf, out_gm);
    }
}
"""


def c_source() -> str:
    """The per-voxel body as plain C plus a host loop ``multi_mse_3d_host`` (used by the tests)."""
    return "#include <math.h>\n" + _specialize(_BODY, **_C_TOKENS) + r"""
void multi_mse_3d_host(const float* grid_f, const float* grid_m, const float* src_a, const float* src_b,
                       const float* labvals, const float* weights, float* out_e, float* out_gf, float* out_gm,
                       int fx, int fy, int fz, int n_vox, int mx, int my, int mz, int n_ch,
                       int label_mode, int need_grad) {
    for (int i = 0; i < n_vox; ++i) {
        mm_voxel(grid_f, grid_m, src_a, src_b, labvals, weights, fx, fy, fz, mx, my, mz,
                 n_ch, label_mode, need_grad, i, out_e, out_gf, out_gm);
    }
}
"""


_LIB_KEY = "multi_mse_3d"


def fused_multi_mse_backend_available(device) -> bool:
    """Whether :func:`fused_multi_mse_3d` can run on ``device`` (Metal or CUDA NVRTC).

    Compiles the kernel on first use (cached), so a compiler or driver failure is reported here
    -- and the caller keeps the per-term path -- rather than in the middle of a registration.
    """
    device = torch.device(device)
    if has_mps_shader_backend(device):
        return _get_msl_lib(_LIB_KEY, _MSL_MULTI_MSE_3D) is not None
    if has_cuda_nvrtc_backend(device):
        return _get_cuda_kernel(_LIB_KEY, _CUDA_MULTI_MSE_3D, "multi_mse_3d", device) is not None
    return False


def fused_multi_mse_3d(
    grid_f: torch.Tensor,
    grid_m: torch.Tensor,
    src_a: torch.Tensor,
    src_b: torch.Tensor,
    labvals: torch.Tensor,
    weights: torch.Tensor,
    label_mode: bool,
    need_grad: bool,
) -> Optional[Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]]:
    """Per-voxel weighted squared differences and unnormalized grid gradients, or ``None``.

    ``grid_f``/``grid_m``: ``(1, Z, Y, X, 3)`` normalized sampling grids of the fixed and moving
    sides (``float32``). ``src_a``/``src_b``: ``(1, C, Za, Ya, Xa)`` / ``(1, C, Zb, Yb, Xb)`` --
    the label maps (``C == 1``, ``label_mode``) or the stacked channels (``C == n_ch``).
    ``labvals``/``weights``: ``(n_ch,)``. Returns ``(e, g_fixed, g_moving)`` with ``e`` of shape
    ``(1, 1, Z, Y, X)`` and the gradients shaped like the grids (``None`` unless ``need_grad``),
    or ``None`` when no runtime GPU backend is available.
    """
    dev = grid_f.device
    use_mps = has_mps_shader_backend(dev)
    use_cuda = (not use_mps) and has_cuda_nvrtc_backend(dev)
    if not (use_mps or use_cuda):
        return None
    _, nz, ny, nx, _ = grid_f.shape
    n_vox = int(nz * ny * nx)
    n_ch = int(weights.numel())
    fz, fy, fx = (int(s) for s in src_a.shape[2:])
    mz, my, mx = (int(s) for s in src_b.shape[2:])
    grid_f = grid_f.contiguous()
    grid_m = grid_m.contiguous()
    src_a = src_a.contiguous()
    src_b = src_b.contiguous()
    labvals = labvals.to(device=dev, dtype=torch.float32).contiguous()
    weights = weights.to(device=dev, dtype=torch.float32).contiguous()
    out_e = torch.empty((1, 1, nz, ny, nx), device=dev, dtype=torch.float32)
    if need_grad:
        out_gf = torch.empty_like(grid_f)
        out_gm = torch.empty_like(grid_m)
    else:
        # Never written (need_grad == 0); one-element placeholders keep the buffer list fixed.
        out_gf = out_gm = torch.empty((1,), device=dev, dtype=torch.float32)
    if use_mps:
        lib = _get_msl_lib(_LIB_KEY, _MSL_MULTI_MSE_3D)
        if lib is None:
            return None
        lib.multi_mse_3d(
            grid_f, grid_m, src_a, src_b, labvals, weights, out_e, out_gf, out_gm,
            _cached_int4(dev, fx, fy, fz, n_vox), _cached_int4(dev, mx, my, mz, n_ch),
            _cached_int4(dev, int(label_mode), int(need_grad), 0, 0),
            threads=(n_vox, 1, 1),
        )
    else:
        fn = _get_cuda_kernel(_LIB_KEY, _CUDA_MULTI_MSE_3D, "multi_mse_3d", dev)
        if fn is None:
            return None
        gx = min(_ceil_div(n_vox, 128), 1_048_576)
        fn(grid=(gx, 1, 1), block=(128, 1, 1),
           args=[grid_f, grid_m, src_a, src_b, labvals, weights, out_e, out_gf, out_gm,
                 fx, fy, fz, n_vox, mx, my, mz, n_ch, int(label_mode), int(need_grad)])
    if not need_grad:
        return out_e, None, None
    return out_e, out_gf, out_gm


class FusedMultiMSE3D(torch.autograd.Function):
    """``sum_l w_l * mse(a_l, b_l; valid)`` over a group of terms, with analytical grid gradients.

    ``apply(fixed_grid, moving_grid, valid, src_a, src_b, labvals, weights, label_mode)`` returns
    the scalar loss; gradients flow to the two grids only. ``valid`` is the ``(1, 1, Z, Y, X)``
    float mask of the objective. Call only when :func:`fused_multi_mse_backend_available`.
    """

    @staticmethod
    def forward(ctx, fixed_grid, moving_grid, valid, src_a, src_b, labvals, weights, label_mode):
        need_grad = bool(ctx.needs_input_grad[0] or ctx.needs_input_grad[1])
        result = fused_multi_mse_3d(fixed_grid.detach(), moving_grid.detach(), src_a, src_b,
                                    labvals, weights, bool(label_mode), need_grad)
        if result is None:
            raise RuntimeError("FusedMultiMSE3D: no runtime GPU kernel backend is available")
        e, g_f, g_m = result
        denom = valid.sum().clamp_min(1e-8)
        loss = (e * valid).sum() / denom
        if need_grad:
            ctx.save_for_backward(g_f, g_m, valid, denom)
        return loss

    @staticmethod
    def backward(ctx, grad_loss):
        g_f, g_m, valid, denom = ctx.saved_tensors
        scale = (valid / denom * grad_loss).squeeze(1).unsqueeze(-1)  # (1, Z, Y, X, 1)
        grad_f = g_f * scale if ctx.needs_input_grad[0] else None
        grad_m = g_m * scale if ctx.needs_input_grad[1] else None
        return grad_f, grad_m, None, None, None, None, None, None
