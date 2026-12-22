"""Runtime-compiled GPU kernels of the Anderson displacement-field inversion (``core.inverse``).

Ported from ``syntx.core.kernels`` (syntx v6.52, Apache-2.0); ANTsTorch does not import syntx:

* ``fused_inverse_residual_3d`` -- the fixed-point residual ``v + W(x + v)``, its spacing-scaled
  norm and the per-element ``[sum of squares, max, mean]`` in one pass (plus one reduction);
* ``fused_inverse_fp_step_3d`` -- the clipped, damped fixed-point step (and the Anderson residual
  difference ``g - v``) in one pass;
* ``fused_anderson_step_m5`` -- the Anderson least-squares step (Gram blocks, the <= 5x5 SPD solve
  on the device, the linear combination), with no host synchronization.

Each returns ``None`` when it cannot run (CPU, ``float64``, missing backend, kernels disabled), and
``core.inverse.update_inverse_field_nd_anderson`` then uses its PyTorch path. Kernel sources and
Python wrappers are syntx's, copied verbatim; the runtime helpers come from :mod:`._fused_kernels`
(same backend detection, caches and ``ANTSTORCH_DISABLE_FUSED_SYN_KERNELS`` switch).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from ._fused_kernels import (
    _cached_eye3,
    _cached_float4,
    _cached_int4,
    _cached_zero_vec3,
    _ceil_div,
    _get_cuda_kernel,
    _get_msl_lib,
    has_cuda_nvrtc_backend,
    has_mps_shader_backend,
)

_GRAM_GATHER_IDX_CACHE: dict = {}

_MSL_ANDERSON_3D = """
#include <metal_stdlib>
using namespace metal;

kernel void anderson_gram_blocks_m5(
    device const float* r_new [[buffer(0)]],
    device const float* r0 [[buffer(1)]],
    device const float* r1 [[buffer(2)]],
    device const float* r2 [[buffer(3)]],
    device const float* r3 [[buffer(4)]],
    device const float* r4 [[buffer(5)]],
    device float* out_blocks [[buffer(6)]],
    constant int4& dims [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    // Coalesced 256-thread (8 SIMD groups of 32) block reduction:
    // dims = (n_elem_per_b, b_sz, n_cols, block_sz), n_cols <= 5
    // out_blocks: (b_sz, n_blocks, 20) where first 5 are rhs[i] = <d_i, r_new>,
    // next 15 are upper-triangle gram[i, j] (i <= j) for i,j in [0, n_cols).
    threadgroup float smem[8 * 20];

    int n_elem = dims.x;
    int b_sz = dims.y;
    int n_cols = dims.z;
    int block_sz = dims.w;
    int n_blocks = (n_elem + block_sz - 1) / block_sz;
    int blk = int(tgid.x);
    int b = int(tgid.y);
    if (blk >= n_blocks || b >= b_sz) return;

    long base = long(b) * n_elem;
    int start = blk * block_sz;
    int end = min(start + block_sz, n_elem);

    float acc[20];
    for (int c = 0; c < 20; ++c) acc[c] = 0.0f;

    for (int idx = start + int(tid); idx < end; idx += 256) {
        long p = base + idx;
        float rn = r_new[p];
        float d[5];
        d[0] = rn - r0[p];
        if (n_cols > 1) d[1] = rn - r1[p];
        if (n_cols > 2) d[2] = rn - r2[p];
        if (n_cols > 3) d[3] = rn - r3[p];
        if (n_cols > 4) d[4] = rn - r4[p];

        int k = 5;
        for (int i = 0; i < n_cols; ++i) {
            float di = d[i];
            acc[i] += di * rn;
            for (int j = i; j < n_cols; ++j) {
                acc[k++] += di * d[j];
            }
        }
    }

    for (int c = 0; c < 20; ++c) {
        acc[c] = simd_sum(acc[c]);
    }
    if (simd_lane == 0 && simd_id < 8) {
        for (int c = 0; c < 20; ++c) {
            smem[simd_id * 20 + c] = acc[c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 20) {
        float s = 0.0f;
        for (int sg = 0; sg < 8; ++sg) {
            s += smem[sg * 20 + tid];
        }
        out_blocks[(long(b) * n_blocks + blk) * 20 + tid] = s;
    }
}

kernel void anderson_lincomb_m5(
    device const float* g_new [[buffer(0)]],
    device const float* r_new [[buffer(1)]],
    device const float* g0 [[buffer(2)]],
    device const float* g1 [[buffer(3)]],
    device const float* g2 [[buffer(4)]],
    device const float* g3 [[buffer(5)]],
    device const float* g4 [[buffer(6)]],
    device const float* r0 [[buffer(7)]],
    device const float* r1 [[buffer(8)]],
    device const float* r2 [[buffer(9)]],
    device const float* r3 [[buffer(10)]],
    device const float* r4 [[buffer(11)]],
    device const float* gamma [[buffer(12)]],
    device float* out_v [[buffer(13)]],
    constant int4& dims [[buffer(14)]],
    uint2 gid [[thread_position_in_grid]]
) {
    // dims = (n_elem_per_b, b_sz, n_cols, 0), gamma: (b_sz, n_cols)
    int idx = int(gid.x);
    int b = int(gid.y);
    int n_elem = dims.x;
    int b_sz = dims.y;
    int n_cols = dims.z;
    if (idx >= n_elem || b >= b_sz) return;

    long p = long(b) * n_elem + idx;
    device const float* gam = gamma + long(b) * n_cols;
    float gn = g_new[p];
    float rn = r_new[p];
    float gnrn = gn + rn;

    float v = gn - gam[0] * (gnrn - g0[p] - r0[p]);
    if (n_cols > 1) v -= gam[1] * (gnrn - g1[p] - r1[p]);
    if (n_cols > 2) v -= gam[2] * (gnrn - g2[p] - r2[p]);
    if (n_cols > 3) v -= gam[3] * (gnrn - g3[p] - r3[p]);
    if (n_cols > 4) v -= gam[4] * (gnrn - g4[p] - r4[p]);
    out_v[p] = v;
}

kernel void anderson_lincomb_vec4_m5(
    device const float4* g_new [[buffer(0)]],
    device const float4* r_new [[buffer(1)]],
    device const float4* g0 [[buffer(2)]],
    device const float4* g1 [[buffer(3)]],
    device const float4* g2 [[buffer(4)]],
    device const float4* g3 [[buffer(5)]],
    device const float4* g4 [[buffer(6)]],
    device const float4* r0 [[buffer(7)]],
    device const float4* r1 [[buffer(8)]],
    device const float4* r2 [[buffer(9)]],
    device const float4* r3 [[buffer(10)]],
    device const float4* r4 [[buffer(11)]],
    device const float* gamma [[buffer(12)]],
    device float4* out_v [[buffer(13)]],
    constant int4& dims [[buffer(14)]],
    uint2 gid [[thread_position_in_grid]]
) {
    // dims = (n_vec4_per_b, b_sz, n_cols, 0), gamma: (b_sz, n_cols)
    int idx4 = int(gid.x);
    int b = int(gid.y);
    int n_vec4 = dims.x;
    int b_sz = dims.y;
    int n_cols = dims.z;
    if (idx4 >= n_vec4 || b >= b_sz) return;

    long p = long(b) * n_vec4 + idx4;
    device const float* gam = gamma + long(b) * n_cols;
    float4 gn = g_new[p];
    float4 rn = r_new[p];
    float4 gnrn = gn + rn;

    float4 v = gn - gam[0] * (gnrn - g0[p] - r0[p]);
    if (n_cols > 1) v -= gam[1] * (gnrn - g1[p] - r1[p]);
    if (n_cols > 2) v -= gam[2] * (gnrn - g2[p] - r2[p]);
    if (n_cols > 3) v -= gam[3] * (gnrn - g3[p] - r3[p]);
    if (n_cols > 4) v -= gam[4] * (gnrn - g4[p] - r4[p]);
    out_v[p] = v;
}

kernel void anderson_reduce_and_solve_m5(
    device const float* out_blocks [[buffer(0)]],
    device float* gamma_out [[buffer(1)]],
    constant int4& dims [[buffer(2)]],
    constant float4& cfg [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid_u [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    // dims = (n_blocks, b_sz, n_cols, 0), cfg = (reg_eps, 0, 0, 0), group_size = (256, 1, 1)
    threadgroup float smem[8 * 20];
    int n_blocks = dims.x;
    int b_sz = dims.y;
    int n_cols = dims.z;
    int b = int(tgid.x);
    int tid = int(tid_u);
    if (b >= b_sz || n_cols < 1 || n_cols > 5) return;

    float acc[20];
    for (int c = 0; c < 20; ++c) acc[c] = 0.0f;
    device const float* base_p = out_blocks + long(b) * n_blocks * 20;
    for (int blk = tid; blk < n_blocks; blk += 256) {
        device const float* row_p = base_p + long(blk) * 20;
        for (int c = 0; c < 20; ++c) acc[c] += row_p[c];
    }
    for (int c = 0; c < 20; ++c) acc[c] = simd_sum(acc[c]);
    if (simd_lane == 0 && simd_id < 8) {
        for (int c = 0; c < 20; ++c) smem[simd_id * 20 + c] = acc[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float sum20[20];
        for (int c = 0; c < 20; ++c) {
            float s = 0.0f;
            for (int sg = 0; sg < 8; ++sg) s += smem[sg * 20 + c];
            sum20[c] = s;
        }
        float reg_eps = cfg.x;
        float A[5][5];
        float rhs_v[5];
        int k = 5;
        for (int i = 0; i < n_cols; ++i) {
            rhs_v[i] = sum20[i];
            for (int j = i; j < n_cols; ++j) {
                float g_ij = sum20[k++];
                if (i == j) g_ij += reg_eps;
                A[i][j] = g_ij;
                A[j][i] = g_ij;
            }
        }
        float d_inv[5];
        float M[5][6];
        for (int i = 0; i < n_cols; ++i) {
            d_inv[i] = rsqrt(fmax(A[i][i], 1e-30f));
        }
        for (int i = 0; i < n_cols; ++i) {
            for (int j = 0; j < n_cols; ++j) {
                M[i][j] = A[i][j] * d_inv[i] * d_inv[j];
            }
            M[i][n_cols] = rhs_v[i] * d_inv[i];
        }
        for (int i = 0; i < n_cols; ++i) {
            float inv_piv = 1.0f / M[i][i];
            float row_p[6];
            for (int c = 0; c <= n_cols; ++c) row_p[c] = M[i][c] * inv_piv;
            for (int r = 0; r < n_cols; ++r) {
                if (r == i) {
                    for (int c = 0; c <= n_cols; ++c) M[r][c] = row_p[c];
                } else {
                    float fac = M[r][i];
                    for (int c = 0; c <= n_cols; ++c) M[r][c] -= fac * row_p[c];
                }
            }
        }
        device float* g_dst = gamma_out + long(b) * n_cols;
        for (int i = 0; i < n_cols; ++i) {
            g_dst[i] = M[i][n_cols] * d_inv[i];
        }
    }
}
"""


_CUDA_ANDERSON_3D = r"""
extern "C" __global__ void anderson_gram_blocks_m5(
    const float* __restrict__ r_new,
    const float* __restrict__ r0,
    const float* __restrict__ r1,
    const float* __restrict__ r2,
    const float* __restrict__ r3,
    const float* __restrict__ r4,
    float* __restrict__ out_blocks,
    int n_elem,
    int b_sz,
    int n_cols,
    int block_sz
) {
#ifdef __CUDACC__
    __shared__ float smem[8 * 20];
#else
    __shared__ float smem[256 * 20];
#endif

    int n_blocks = (n_elem + block_sz - 1) / block_sz;
    int blk = blockIdx.x;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    if (blk >= n_blocks || bdim > 256) return;

    int start = blk * block_sz;
    int end = start + block_sz < n_elem ? start + block_sz : n_elem;

    for (int b = blockIdx.y; b < b_sz; b += gridDim.y) {
        float acc[20];
        for (int c = 0; c < 20; ++c) acc[c] = 0.0f;
        long long base = (long long)b * n_elem;

        for (int idx = start + tid; idx < end; idx += bdim) {
            long long p = base + idx;
            float rn = r_new[p];
            float d[5];
            d[0] = rn - r0[p];
            if (n_cols > 1) d[1] = rn - r1[p];
            if (n_cols > 2) d[2] = rn - r2[p];
            if (n_cols > 3) d[3] = rn - r3[p];
            if (n_cols > 4) d[4] = rn - r4[p];

            int k = 5;
            for (int i = 0; i < n_cols; ++i) {
                float di = d[i];
                acc[i] += di * rn;
                for (int j = i; j < n_cols; ++j) {
                    acc[k++] += di * d[j];
                }
            }
        }

#ifdef __CUDACC__
        int lane = tid & 31;
        int wid = tid >> 5;
        int n_warps = (bdim + 31) >> 5;
        for (int offset = 16; offset > 0; offset >>= 1) {
            for (int c = 0; c < 20; ++c) {
                acc[c] += __shfl_down_sync(0xffffffffu, acc[c], offset);
            }
        }
        if (lane == 0 && wid < 8) {
            for (int c = 0; c < 20; ++c) {
                smem[wid * 20 + c] = acc[c];
            }
        }
        __syncthreads();
        if (tid < 20) {
            float s = 0.0f;
            for (int w = 0; w < n_warps; ++w) {
                s += smem[w * 20 + tid];
            }
            out_blocks[((long long)b * n_blocks + blk) * 20 + tid] = s;
        }
        __syncthreads();
#else
        float* my_smem = smem + tid * 20;
        for (int c = 0; c < 20; ++c) my_smem[c] = acc[c];
        __syncthreads();

        for (int stride = bdim >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) {
                float* other = my_smem + stride * 20;
                for (int c = 0; c < 20; ++c) {
                    my_smem[c] += other[c];
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            float* dst = out_blocks + ((long long)b * n_blocks + blk) * 20;
            for (int c = 0; c < 20; ++c) {
                dst[c] = smem[c];
            }
        }
        __syncthreads();
#endif
    }
}

extern "C" __global__ void anderson_lincomb_m5(
    const float* __restrict__ g_new,
    const float* __restrict__ r_new,
    const float* __restrict__ g0,
    const float* __restrict__ g1,
    const float* __restrict__ g2,
    const float* __restrict__ g3,
    const float* __restrict__ g4,
    const float* __restrict__ r0,
    const float* __restrict__ r1,
    const float* __restrict__ r2,
    const float* __restrict__ r3,
    const float* __restrict__ r4,
    const float* __restrict__ gamma,
    float* __restrict__ out_v,
    int n_elem,
    int b_sz,
    int n_cols
) {
    for (int b = blockIdx.y * blockDim.y + threadIdx.y; b < b_sz; b += gridDim.y * blockDim.y) {
        const float* gam = gamma + (long long)b * n_cols;
        float gam0 = gam[0];
        float gam1 = (n_cols > 1) ? gam[1] : 0.0f;
        float gam2 = (n_cols > 2) ? gam[2] : 0.0f;
        float gam3 = (n_cols > 3) ? gam[3] : 0.0f;
        float gam4 = (n_cols > 4) ? gam[4] : 0.0f;
        long long base = (long long)b * n_elem;

        for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n_elem; idx += gridDim.x * blockDim.x) {
            long long p = base + idx;
            float gn = g_new[p];
            float rn = r_new[p];
            float gnrn = gn + rn;

            float v = gn - gam0 * (gnrn - g0[p] - r0[p]);
            if (n_cols > 1) v -= gam1 * (gnrn - g1[p] - r1[p]);
            if (n_cols > 2) v -= gam2 * (gnrn - g2[p] - r2[p]);
            if (n_cols > 3) v -= gam3 * (gnrn - g3[p] - r3[p]);
            if (n_cols > 4) v -= gam4 * (gnrn - g4[p] - r4[p]);
            out_v[p] = v;
        }
    }
}

extern "C" __global__ void anderson_reduce_and_solve_m5(
    const float* __restrict__ out_blocks,
    float* __restrict__ gamma_out,
    int n_blocks,
    int b_sz,
    int n_cols,
    double reg_eps_d
) {
#ifdef __CUDACC__
    __shared__ float smem[8 * 20];
#else
    __shared__ float smem[256 * 20];
#endif
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    if (bdim > 256 || n_cols < 1 || n_cols > 5) return;
    float reg_eps = (float)reg_eps_d;

    for (int b = blockIdx.x; b < b_sz; b += gridDim.x) {
        float acc[20];
        for (int c = 0; c < 20; ++c) acc[c] = 0.0f;
        const float* base_p = out_blocks + (long long)b * n_blocks * 20LL;
        for (int blk = tid; blk < n_blocks; blk += bdim) {
            const float* row_p = base_p + (long long)blk * 20LL;
            for (int c = 0; c < 20; ++c) acc[c] += row_p[c];
        }
        float sum20[20];
#ifdef __CUDACC__
        int lane = tid & 31;
        int wid = tid >> 5;
        int n_warps = (bdim + 31) >> 5;
        for (int offset = 16; offset > 0; offset >>= 1) {
            for (int c = 0; c < 20; ++c) {
                acc[c] += __shfl_down_sync(0xffffffffu, acc[c], offset);
            }
        }
        if (lane == 0 && wid < 8) {
            for (int c = 0; c < 20; ++c) smem[wid * 20 + c] = acc[c];
        }
        __syncthreads();
        if (tid == 0) {
            for (int c = 0; c < 20; ++c) {
                float s = 0.0f;
                for (int w = 0; w < n_warps; ++w) s += smem[w * 20 + c];
                sum20[c] = s;
            }
        }
        __syncthreads();
#else
        float* my_smem = smem + tid * 20;
        for (int c = 0; c < 20; ++c) my_smem[c] = acc[c];
        __syncthreads();
        for (int stride = bdim >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) {
                float* other = my_smem + stride * 20;
                for (int c = 0; c < 20; ++c) my_smem[c] += other[c];
            }
            __syncthreads();
        }
        if (tid == 0) {
            for (int c = 0; c < 20; ++c) sum20[c] = smem[c];
        }
        __syncthreads();
#endif
        if (tid == 0) {
            float A[5][5];
            float rhs_v[5];
            int k = 5;
            for (int i = 0; i < n_cols; ++i) {
                rhs_v[i] = sum20[i];
                for (int j = i; j < n_cols; ++j) {
                    float g_ij = sum20[k++];
                    if (i == j) g_ij += reg_eps;
                    A[i][j] = g_ij;
                    A[j][i] = g_ij;
                }
            }
            float d_inv[5];
            float M[5][6];
            for (int i = 0; i < n_cols; ++i) {
                d_inv[i] = 1.0f / sqrtf(fmaxf(A[i][i], 1e-30f));
            }
            for (int i = 0; i < n_cols; ++i) {
                for (int j = 0; j < n_cols; ++j) {
                    M[i][j] = A[i][j] * d_inv[i] * d_inv[j];
                }
                M[i][n_cols] = rhs_v[i] * d_inv[i];
            }
            for (int i = 0; i < n_cols; ++i) {
                float inv_piv = 1.0f / M[i][i];
                float row_p[6];
                for (int c = 0; c <= n_cols; ++c) row_p[c] = M[i][c] * inv_piv;
                for (int r = 0; r < n_cols; ++r) {
                    if (r == i) {
                        for (int c = 0; c <= n_cols; ++c) M[r][c] = row_p[c];
                    } else {
                        float fac = M[r][i];
                        for (int c = 0; c <= n_cols; ++c) M[r][c] -= fac * row_p[c];
                    }
                }
            }
            float* g_dst = gamma_out + (long long)b * n_cols;
            for (int i = 0; i < n_cols; ++i) {
                g_dst[i] = M[i][n_cols] * d_inv[i];
            }
        }
        __syncthreads();
    }
}
"""


_MSL_INVERSE_3D = """
#include <metal_stdlib>
using namespace metal;

kernel void inv_residual_blocks_3d(
    device const float* w_disp [[buffer(0)]],
    device const float* v_curr [[buffer(1)]],
    device const float* x_base [[buffer(2)]],
    constant float* m_norm [[buffer(3)]],
    constant float* b_norm [[buffer(4)]],
    constant float* scale_v [[buffer(5)]],
    device float* err_out [[buffer(6)]],
    device float* sn_out [[buffer(7)]],
    device float* out_blocks [[buffer(8)]],
    constant int4& dims [[buffer(9)]],
    constant int4& cfg [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid_u [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    // dims = (nx, ny, nz, b_sz), cfg = (block_sz, flags, 0, 0)
    // flags: bit0=use_phys, bit1=x_bcast, bit2=write_err, bit3=need_mean
    threadgroup float smem[8 * 3];
    int nx = dims.x, ny = dims.y, nz = dims.z, b_sz = dims.w;
    int block_sz = cfg.x;
    int flags = cfg.y;
    int n_vox = nx * ny * nz;
    int n_blocks = (n_vox + block_sz - 1) / block_sz;
    int blk = int(tgid.x);
    int b = int(tgid.y);
    int tid = int(tid_u);
    if (blk >= n_blocks || b >= b_sz) return;

    bool use_phys = (flags & 1) != 0;
    bool x_bcast = (flags & 2) != 0;
    bool write_err = (flags & 4) != 0;
    bool need_mean = (flags & 8) != 0;

    float sc0 = scale_v[0], sc1 = scale_v[1], sc2 = scale_v[2];
    float sx_g = (nx > 1) ? (0.5f * float(nx - 1)) : 0.0f;
    float sy_g = (ny > 1) ? (0.5f * float(ny - 1)) : 0.0f;
    float sz_g = (nz > 1) ? (0.5f * float(nz - 1)) : 0.0f;
    float max_fx = float(max(nx - 1, 0));
    float max_fy = float(max(ny - 1, 0));
    float max_fz = float(max(nz - 1, 0));
    int max_x0 = max(nx - 2, 0);
    int max_y0 = max(ny - 2, 0);
    int max_z0 = max(nz - 2, 0);
    int max_x1 = max(nx - 1, 0);
    int max_y1 = max(ny - 1, 0);
    int max_z1 = max(nz - 1, 0);

    long b_off = long(b) * n_vox;
    device const float* w_b = w_disp + b_off * 3;
    long stride_y = long(nx) * 3;
    long stride_z = long(ny) * nx * 3;

    int start = blk * block_sz;
    int end = min(start + block_sz, n_vox);
    float acc_sq = 0.0f;
    float acc_max = 0.0f;
    float acc_mean = 0.0f;

    for (int vox = start + tid; vox < end; vox += 256) {
        long p3 = (b_off + vox) * 3;
        long xb3 = ((x_bcast ? 0L : b_off) + vox) * 3;
        float v0 = v_curr[p3 + 0];
        float v1 = v_curr[p3 + 1];
        float v2 = v_curr[p3 + 2];
        float px = x_base[xb3 + 0] + v0;
        float py = x_base[xb3 + 1] + v1;
        float pz = x_base[xb3 + 2] + v2;

        float gx, gy, gz;
        if (use_phys) {
            gx = fma(pz, m_norm[6], fma(py, m_norm[3], px * m_norm[0]));
            gy = fma(pz, m_norm[7], fma(py, m_norm[4], px * m_norm[1]));
            gz = fma(pz, m_norm[8], fma(py, m_norm[5], px * m_norm[2]));
            {
#pragma clang fp contract(off)
                gx = gx + b_norm[0];
                gy = gy + b_norm[1];
                gz = gz + b_norm[2];
            }
        } else {
            gx = px;
            gy = py;
            gz = pz;
        }

        float ux = (nx > 1) ? clamp((gx + 1.0f) * sx_g, 0.0f, max_fx) : 0.0f;
        float uy = (ny > 1) ? clamp((gy + 1.0f) * sy_g, 0.0f, max_fy) : 0.0f;
        float uz = (nz > 1) ? clamp((gz + 1.0f) * sz_g, 0.0f, max_fz) : 0.0f;

        int x0 = clamp(int(floor(ux)), 0, max_x0);
        int y0 = clamp(int(floor(uy)), 0, max_y0);
        int z0 = clamp(int(floor(uz)), 0, max_z0);
        int x1 = min(x0 + 1, max_x1);
        int y1 = min(y0 + 1, max_y1);
        int z1 = min(z0 + 1, max_z1);
        float wx = ux - float(x0), wy = uy - float(y0), wz = uz - float(z0);
        float omx = 1.0f - wx, omy = 1.0f - wy, omz = 1.0f - wz;

        device const float* p000 = w_b + z0 * stride_z + y0 * stride_y + x0 * 3;
        device const float* p001 = w_b + z0 * stride_z + y0 * stride_y + x1 * 3;
        device const float* p010 = w_b + z0 * stride_z + y1 * stride_y + x0 * 3;
        device const float* p011 = w_b + z0 * stride_z + y1 * stride_y + x1 * 3;
        device const float* p100 = w_b + z1 * stride_z + y0 * stride_y + x0 * 3;
        device const float* p101 = w_b + z1 * stride_z + y0 * stride_y + x1 * 3;
        device const float* p110 = w_b + z1 * stride_z + y1 * stride_y + x0 * 3;
        device const float* p111 = w_b + z1 * stride_z + y1 * stride_y + x1 * 3;

        float3 c00 = float3(p000[0], p000[1], p000[2]) * omx + float3(p001[0], p001[1], p001[2]) * wx;
        float3 c01 = float3(p010[0], p010[1], p010[2]) * omx + float3(p011[0], p011[1], p011[2]) * wx;
        float3 c10 = float3(p100[0], p100[1], p100[2]) * omx + float3(p101[0], p101[1], p101[2]) * wx;
        float3 c11 = float3(p110[0], p110[1], p110[2]) * omx + float3(p111[0], p111[1], p111[2]) * wx;
        float3 f_samp = (c00 * omy + c01 * wy) * omz + (c10 * omy + c11 * wy) * wz;

        float e0 = f_samp.x + v0;
        float e1 = f_samp.y + v1;
        float e2 = f_samp.z + v2;
        float s0 = e0 * sc0, s1 = e1 * sc1, s2 = e2 * sc2;
        float sq = s0 * s0 + s1 * s1 + s2 * s2;
        float sn = sqrt(sq);

        if (write_err) {
            err_out[p3 + 0] = e0;
            err_out[p3 + 1] = e1;
            err_out[p3 + 2] = e2;
            sn_out[b_off + vox] = sn;
        }
        acc_sq += sq;
        acc_max = fmax(acc_max, sn);
        if (need_mean) acc_mean += sn;
    }

    acc_sq = simd_sum(acc_sq);
    acc_max = simd_max(acc_max);
    if (need_mean) acc_mean = simd_sum(acc_mean);

    if (simd_lane == 0 && simd_id < 8) {
        smem[simd_id * 3 + 0] = acc_sq;
        smem[simd_id * 3 + 1] = acc_max;
        smem[simd_id * 3 + 2] = acc_mean;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float tot_sq = 0.0f, tot_max = 0.0f, tot_mean = 0.0f;
        for (int sg = 0; sg < 8; ++sg) {
            tot_sq += smem[sg * 3 + 0];
            tot_max = fmax(tot_max, smem[sg * 3 + 1]);
            tot_mean += smem[sg * 3 + 2];
        }
        long o_idx = (long(b) * n_blocks + blk) * 3;
        out_blocks[o_idx + 0] = tot_sq;
        out_blocks[o_idx + 1] = tot_max;
        out_blocks[o_idx + 2] = tot_mean;
    }
}

kernel void inv_stats_reduce_3d(
    device const float* out_blocks [[buffer(0)]],
    device float* stats_out [[buffer(1)]],
    constant int4& dims [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid_u [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    // dims = (n_blocks, b_sz, n_vox, 0), stats_out: (b_sz, 3) = [res_fp, max_err, mean_err]
    threadgroup float smem[8 * 3];
    int n_blocks = dims.x;
    int b_sz = dims.y;
    int n_vox = dims.z;
    int b = int(tgid.x);
    int tid = int(tid_u);
    if (b >= b_sz) return;

    float acc_sq = 0.0f, acc_max = 0.0f, acc_mean = 0.0f;
    device const float* base_p = out_blocks + long(b) * n_blocks * 3;
    for (int blk = tid; blk < n_blocks; blk += 256) {
        acc_sq += base_p[blk * 3 + 0];
        acc_max = fmax(acc_max, base_p[blk * 3 + 1]);
        acc_mean += base_p[blk * 3 + 2];
    }
    acc_sq = simd_sum(acc_sq);
    acc_max = simd_max(acc_max);
    acc_mean = simd_sum(acc_mean);
    if (simd_lane == 0 && simd_id < 8) {
        smem[simd_id * 3 + 0] = acc_sq;
        smem[simd_id * 3 + 1] = acc_max;
        smem[simd_id * 3 + 2] = acc_mean;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t_sq = 0.0f, t_max = 0.0f, t_mean = 0.0f;
        for (int sg = 0; sg < 8; ++sg) {
            t_sq += smem[sg * 3 + 0];
            t_max = fmax(t_max, smem[sg * 3 + 1]);
            t_mean += smem[sg * 3 + 2];
        }
        stats_out[b * 3 + 0] = t_sq;
        stats_out[b * 3 + 1] = t_max;
        stats_out[b * 3 + 2] = t_mean / float(max(n_vox, 1));
    }
}

kernel void inv_fp_step_and_diff_3d(
    device const float* v_curr [[buffer(0)]],
    device const float* err_in [[buffer(1)]],
    device const float* sn_in [[buffer(2)]],
    device const float* stats_in [[buffer(3)]],
    device float* g_out [[buffer(4)]],
    device float* r_out [[buffer(5)]],
    constant int4& dims [[buffer(6)]],
    constant float4& cfg [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]]
) {
    // dims = (nx, ny, nz, b_sz), cfg = (epsilon, relaxation, stat_bnd, write_diff)
    int ix = int(gid.x), iy = int(gid.y), iz_b = int(gid.z);
    int nx = dims.x, ny = dims.y, nz = dims.z, b_sz = dims.w;
    if (ix >= nx || iy >= ny || iz_b >= nz * b_sz) return;
    int b = iz_b / nz;
    int iz = iz_b - b * nz;
    long vox = (long(b) * nz * ny + long(iz) * ny + iy) * nx + ix;
    long p3 = vox * 3;

    float v0 = v_curr[p3 + 0], v1 = v_curr[p3 + 1], v2 = v_curr[p3 + 2];
    bool is_bnd = (cfg.z > 0.5f) && (ix == 0 || ix == nx - 1 || iy == 0 || iy == ny - 1 || iz == 0 || iz == nz - 1);
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f;
    if (!is_bnd) {
        float eps = cfg.x;
        float relax = cfg.y;
        float clip_t = eps * stats_in[b * 3 + 1];
        float sn = sn_in[vox];
        float c_scale = (sn > clip_t) ? (clip_t / fmax(sn, 1e-10f)) : 1.0f;
        float fac = -relax * eps * c_scale;
        g0 = v0 + fac * err_in[p3 + 0];
        g1 = v1 + fac * err_in[p3 + 1];
        g2 = v2 + fac * err_in[p3 + 2];
    }
    g_out[p3 + 0] = g0;
    g_out[p3 + 1] = g1;
    g_out[p3 + 2] = g2;
    if (cfg.w > 0.5f) {
        r_out[p3 + 0] = g0 - v0;
        r_out[p3 + 1] = g1 - v1;
        r_out[p3 + 2] = g2 - v2;
    }
}
"""


_CUDA_INVERSE_3D = r"""
__device__ inline int inv_clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ inline float inv_clamp_f(float v, float lo, float hi) {
    return fminf(fmaxf(v, lo), hi);
}

extern "C" __global__ void inv_residual_blocks_3d(
    const float* __restrict__ w_disp,
    const float* __restrict__ v_curr,
    const float* __restrict__ x_base,
    const float* __restrict__ m_norm,
    const float* __restrict__ b_norm,
    const float* __restrict__ scale_v,
    float* __restrict__ err_out,
    float* __restrict__ sn_out,
    float* __restrict__ out_blocks,
    int nx,
    int ny,
    int nz,
    int b_sz,
    int block_sz,
    int flags
) {
#ifdef __CUDACC__
    __shared__ float smem[8 * 3];
#else
    __shared__ float smem[256 * 3];
#endif
    int n_vox = nx * ny * nz;
    int n_blocks = (n_vox + block_sz - 1) / block_sz;
    int blk = blockIdx.x;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    if (blk >= n_blocks || bdim > 256) return;

    bool use_phys = (flags & 1) != 0;
    bool x_bcast = (flags & 2) != 0;
    bool write_err = (flags & 4) != 0;
    bool need_mean = (flags & 8) != 0;

    float sc0 = scale_v[0], sc1 = scale_v[1], sc2 = scale_v[2];
    float m00 = m_norm[0], m01 = m_norm[1], m02 = m_norm[2];
    float m10 = m_norm[3], m11 = m_norm[4], m12 = m_norm[5];
    float m20 = m_norm[6], m21 = m_norm[7], m22 = m_norm[8];
    float bn0 = b_norm[0], bn1 = b_norm[1], bn2 = b_norm[2];

    float sx_g = (nx > 1) ? (0.5f * (float)(nx - 1)) : 0.0f;
    float sy_g = (ny > 1) ? (0.5f * (float)(ny - 1)) : 0.0f;
    float sz_g = (nz > 1) ? (0.5f * (float)(nz - 1)) : 0.0f;
    float max_fx = (float)(nx - 1 > 0 ? nx - 1 : 0);
    float max_fy = (float)(ny - 1 > 0 ? ny - 1 : 0);
    float max_fz = (float)(nz - 1 > 0 ? nz - 1 : 0);
    int max_x0 = nx - 2 > 0 ? nx - 2 : 0;
    int max_y0 = ny - 2 > 0 ? ny - 2 : 0;
    int max_z0 = nz - 2 > 0 ? nz - 2 : 0;
    int max_x1 = nx - 1 > 0 ? nx - 1 : 0;
    int max_y1 = ny - 1 > 0 ? ny - 1 : 0;
    int max_z1 = nz - 1 > 0 ? nz - 1 : 0;
    long long stride_y = (long long)nx * 3LL;
    long long stride_z = (long long)ny * nx * 3LL;

    int start = blk * block_sz;
    int end = start + block_sz < n_vox ? start + block_sz : n_vox;

    for (int b = blockIdx.y; b < b_sz; b += gridDim.y) {
        long long b_off = (long long)b * n_vox;
        const float* w_b = w_disp + b_off * 3LL;
        float acc_sq = 0.0f, acc_max = 0.0f, acc_mean = 0.0f;

        for (int vox = start + tid; vox < end; vox += bdim) {
            long long p3 = (b_off + vox) * 3LL;
            long long xb3 = ((x_bcast ? 0LL : b_off) + vox) * 3LL;
            float v0 = v_curr[p3 + 0], v1 = v_curr[p3 + 1], v2 = v_curr[p3 + 2];
            float px = x_base[xb3 + 0] + v0;
            float py = x_base[xb3 + 1] + v1;
            float pz = x_base[xb3 + 2] + v2;

            float gx, gy, gz;
            if (use_phys) {
                gx = fmaf(pz, m20, fmaf(py, m10, px * m00));
                gy = fmaf(pz, m21, fmaf(py, m11, px * m01));
                gz = fmaf(pz, m22, fmaf(py, m12, px * m02));
#ifdef __CUDACC__
                gx = __fadd_rn(gx, bn0);
                gy = __fadd_rn(gy, bn1);
                gz = __fadd_rn(gz, bn2);
#else
                {
#pragma clang fp contract(off)
                    gx = gx + bn0;
                    gy = gy + bn1;
                    gz = gz + bn2;
                }
#endif
            } else {
                gx = px; gy = py; gz = pz;
            }

            float ux = (nx > 1) ? inv_clamp_f((gx + 1.0f) * sx_g, 0.0f, max_fx) : 0.0f;
            float uy = (ny > 1) ? inv_clamp_f((gy + 1.0f) * sy_g, 0.0f, max_fy) : 0.0f;
            float uz = (nz > 1) ? inv_clamp_f((gz + 1.0f) * sz_g, 0.0f, max_fz) : 0.0f;

            int x0 = inv_clamp_i((int)floorf(ux), 0, max_x0);
            int y0 = inv_clamp_i((int)floorf(uy), 0, max_y0);
            int z0 = inv_clamp_i((int)floorf(uz), 0, max_z0);
            int x1 = x0 + 1 < max_x1 ? x0 + 1 : max_x1;
            int y1 = y0 + 1 < max_y1 ? y0 + 1 : max_y1;
            int z1 = z0 + 1 < max_z1 ? z0 + 1 : max_z1;
            float wx = ux - (float)x0, wy = uy - (float)y0, wz = uz - (float)z0;
            float omx = 1.0f - wx, omy = 1.0f - wy, omz = 1.0f - wz;

            const float* p000 = w_b + z0 * stride_z + y0 * stride_y + x0 * 3LL;
            const float* p001 = w_b + z0 * stride_z + y0 * stride_y + x1 * 3LL;
            const float* p010 = w_b + z0 * stride_z + y1 * stride_y + x0 * 3LL;
            const float* p011 = w_b + z0 * stride_z + y1 * stride_y + x1 * 3LL;
            const float* p100 = w_b + z1 * stride_z + y0 * stride_y + x0 * 3LL;
            const float* p101 = w_b + z1 * stride_z + y0 * stride_y + x1 * 3LL;
            const float* p110 = w_b + z1 * stride_z + y1 * stride_y + x0 * 3LL;
            const float* p111 = w_b + z1 * stride_z + y1 * stride_y + x1 * 3LL;

            float e0 = v0 + omz * (omy * (omx * p000[0] + wx * p001[0]) + wy * (omx * p010[0] + wx * p011[0]))
                          + wz  * (omy * (omx * p100[0] + wx * p101[0]) + wy * (omx * p110[0] + wx * p111[0]));
            float e1 = v1 + omz * (omy * (omx * p000[1] + wx * p001[1]) + wy * (omx * p010[1] + wx * p011[1]))
                          + wz  * (omy * (omx * p100[1] + wx * p101[1]) + wy * (omx * p110[1] + wx * p111[1]));
            float e2 = v2 + omz * (omy * (omx * p000[2] + wx * p001[2]) + wy * (omx * p010[2] + wx * p011[2]))
                          + wz  * (omy * (omx * p100[2] + wx * p101[2]) + wy * (omx * p110[2] + wx * p111[2]));

            float s0 = e0 * sc0, s1 = e1 * sc1, s2 = e2 * sc2;
            float sq = s0 * s0 + s1 * s1 + s2 * s2;
            float sn = sqrtf(sq);

            if (write_err) {
                err_out[p3 + 0] = e0;
                err_out[p3 + 1] = e1;
                err_out[p3 + 2] = e2;
                sn_out[b_off + vox] = sn;
            }
            acc_sq += sq;
            acc_max = fmaxf(acc_max, sn);
            if (need_mean) acc_mean += sn;
        }

#ifdef __CUDACC__
        int lane = tid & 31;
        int wid = tid >> 5;
        int n_warps = (bdim + 31) >> 5;
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc_sq += __shfl_down_sync(0xffffffffu, acc_sq, offset);
            acc_max = fmaxf(acc_max, __shfl_down_sync(0xffffffffu, acc_max, offset));
            if (need_mean) acc_mean += __shfl_down_sync(0xffffffffu, acc_mean, offset);
        }
        if (lane == 0 && wid < 8) {
            smem[wid * 3 + 0] = acc_sq;
            smem[wid * 3 + 1] = acc_max;
            smem[wid * 3 + 2] = acc_mean;
        }
        __syncthreads();
        if (tid == 0) {
            float t_sq = 0.0f, t_max = 0.0f, t_mean = 0.0f;
            for (int w = 0; w < n_warps; ++w) {
                t_sq += smem[w * 3 + 0];
                t_max = fmaxf(t_max, smem[w * 3 + 1]);
                t_mean += smem[w * 3 + 2];
            }
            long long o_idx = ((long long)b * n_blocks + blk) * 3LL;
            out_blocks[o_idx + 0] = t_sq;
            out_blocks[o_idx + 1] = t_max;
            out_blocks[o_idx + 2] = t_mean;
        }
        __syncthreads();
#else
        smem[tid * 3 + 0] = acc_sq;
        smem[tid * 3 + 1] = acc_max;
        smem[tid * 3 + 2] = acc_mean;
        __syncthreads();
        for (int stride = bdim >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) {
                smem[tid * 3 + 0] += smem[(tid + stride) * 3 + 0];
                smem[tid * 3 + 1] = fmaxf(smem[tid * 3 + 1], smem[(tid + stride) * 3 + 1]);
                smem[tid * 3 + 2] += smem[(tid + stride) * 3 + 2];
            }
            __syncthreads();
        }
        if (tid == 0) {
            long long o_idx = ((long long)b * n_blocks + blk) * 3LL;
            out_blocks[o_idx + 0] = smem[0];
            out_blocks[o_idx + 1] = smem[1];
            out_blocks[o_idx + 2] = smem[2];
        }
        __syncthreads();
#endif
    }
}

extern "C" __global__ void inv_stats_reduce_3d(
    const float* __restrict__ out_blocks,
    float* __restrict__ stats_out,
    int n_blocks,
    int b_sz,
    int n_vox
) {
#ifdef __CUDACC__
    __shared__ float smem[8 * 3];
#else
    __shared__ float smem[256 * 3];
#endif
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    if (bdim > 256) return;

    for (int b = blockIdx.x; b < b_sz; b += gridDim.x) {
        float acc_sq = 0.0f, acc_max = 0.0f, acc_mean = 0.0f;
        const float* base_p = out_blocks + (long long)b * n_blocks * 3LL;
        for (int blk = tid; blk < n_blocks; blk += bdim) {
            acc_sq += base_p[blk * 3 + 0];
            acc_max = fmaxf(acc_max, base_p[blk * 3 + 1]);
            acc_mean += base_p[blk * 3 + 2];
        }
#ifdef __CUDACC__
        int lane = tid & 31;
        int wid = tid >> 5;
        int n_warps = (bdim + 31) >> 5;
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc_sq += __shfl_down_sync(0xffffffffu, acc_sq, offset);
            acc_max = fmaxf(acc_max, __shfl_down_sync(0xffffffffu, acc_max, offset));
            acc_mean += __shfl_down_sync(0xffffffffu, acc_mean, offset);
        }
        if (lane == 0 && wid < 8) {
            smem[wid * 3 + 0] = acc_sq;
            smem[wid * 3 + 1] = acc_max;
            smem[wid * 3 + 2] = acc_mean;
        }
        __syncthreads();
        if (tid == 0) {
            float t_sq = 0.0f, t_max = 0.0f, t_mean = 0.0f;
            for (int w = 0; w < n_warps; ++w) {
                t_sq += smem[w * 3 + 0];
                t_max = fmaxf(t_max, smem[w * 3 + 1]);
                t_mean += smem[w * 3 + 2];
            }
            stats_out[b * 3 + 0] = t_sq;
            stats_out[b * 3 + 1] = t_max;
            stats_out[b * 3 + 2] = t_mean / (float)(n_vox > 0 ? n_vox : 1);
        }
        __syncthreads();
#else
        smem[tid * 3 + 0] = acc_sq;
        smem[tid * 3 + 1] = acc_max;
        smem[tid * 3 + 2] = acc_mean;
        __syncthreads();
        for (int stride = bdim >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) {
                smem[tid * 3 + 0] += smem[(tid + stride) * 3 + 0];
                smem[tid * 3 + 1] = fmaxf(smem[tid * 3 + 1], smem[(tid + stride) * 3 + 1]);
                smem[tid * 3 + 2] += smem[(tid + stride) * 3 + 2];
            }
            __syncthreads();
        }
        if (tid == 0) {
            stats_out[b * 3 + 0] = smem[0];
            stats_out[b * 3 + 1] = smem[1];
            stats_out[b * 3 + 2] = smem[2] / (float)(n_vox > 0 ? n_vox : 1);
        }
        __syncthreads();
#endif
    }
}

extern "C" __global__ void inv_fp_step_and_diff_3d(
    const float* __restrict__ v_curr,
    const float* __restrict__ err_in,
    const float* __restrict__ sn_in,
    const float* __restrict__ stats_in,
    float* __restrict__ g_out,
    float* __restrict__ r_out,
    int nx,
    int ny,
    int nz,
    int b_sz,
    double eps_d,
    double relax_d,
    int stat_bnd,
    int write_diff
) {
    float eps = (float)eps_d;
    float relax = (float)relax_d;
    int nz_total = nz * b_sz;
    for (int iz_b = blockIdx.z * blockDim.z + threadIdx.z; iz_b < nz_total; iz_b += gridDim.z * blockDim.z) {
        int b = iz_b / nz;
        int iz = iz_b - b * nz;
        float clip_t = eps * stats_in[b * 3 + 1];
        for (int iy = blockIdx.y * blockDim.y + threadIdx.y; iy < ny; iy += gridDim.y * blockDim.y) {
            for (int ix = blockIdx.x * blockDim.x + threadIdx.x; ix < nx; ix += gridDim.x * blockDim.x) {
                long long vox = ((long long)b * nz * ny + (long long)iz * ny + iy) * nx + ix;
                long long p3 = vox * 3LL;
                float v0 = v_curr[p3 + 0], v1 = v_curr[p3 + 1], v2 = v_curr[p3 + 2];
                bool is_bnd = (stat_bnd != 0) && (ix == 0 || ix == nx - 1 || iy == 0 || iy == ny - 1 || iz == 0 || iz == nz - 1);
                float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f;
                if (!is_bnd) {
                    float sn = sn_in[vox];
                    float c_scale = (sn > clip_t) ? (clip_t / fmaxf(sn, 1e-10f)) : 1.0f;
                    float fac = -relax * eps * c_scale;
                    g0 = v0 + fac * err_in[p3 + 0];
                    g1 = v1 + fac * err_in[p3 + 1];
                    g2 = v2 + fac * err_in[p3 + 2];
                }
                g_out[p3 + 0] = g0;
                g_out[p3 + 1] = g1;
                g_out[p3 + 2] = g2;
                if (write_diff != 0) {
                    r_out[p3 + 0] = g0 - v0;
                    r_out[p3 + 1] = g1 - v1;
                    r_out[p3 + 2] = g2 - v2;
                }
            }
        }
    }
}
"""


def _get_gram_gather_idx(dev: torch.device, n_cols: int) -> torch.Tensor:
    key = (str(dev), int(n_cols))
    t = _GRAM_GATHER_IDX_CACHE.get(key)
    if t is not None:
        return t
    idx_mat = [[0] * n_cols for _ in range(n_cols)]
    k = 0
    for i in range(n_cols):
        for j in range(i, n_cols):
            idx_mat[i][j] = 5 + k
            idx_mat[j][i] = 5 + k
            k += 1
    flat = [idx_mat[i][j] for i in range(n_cols) for j in range(n_cols)]
    t = torch.tensor(flat, device=dev, dtype=torch.long)
    _GRAM_GATHER_IDX_CACHE[key] = t
    return t


def fused_anderson_step_m5(
    r_newest: torch.Tensor,
    g_newest: torch.Tensor,
    r_hist: list[torch.Tensor],
    g_hist: list[torch.Tensor],
    eye_reg: torch.Tensor,
    solve_spd_fn=None,
    reg_eps: float = 1e-10,
) -> Optional[torch.Tensor]:
    """Single-read zero-scratch Anderson least-squares step for ``1 <= n_cols <= 5`` on MPS and CUDA NVRTC.

    Eliminates ``432 MiB`` of temporary ``diff_i`` / ``diff_j`` / ``tmp_flat`` allocations and
    ``~150`` chunked ``torch.dot`` launches per Anderson step at ``192x256x256``, using coalesced
    256-thread SIMD / warp-shuffle block reductions on both Apple MPS and NVIDIA CUDA.
    When ``solve_spd_fn is None``, reduces ``out_blocks`` and solves the Jacobi-equilibrated
    ``<= 5x5`` SPD system in a single fused on-device kernel with zero Python/CPU launches.
    """
    n_cols = len(r_hist) - 1
    if n_cols < 1 or n_cols > 5 or r_newest.dtype != torch.float32:
        return None
    use_mps = has_mps_shader_backend(r_newest.device)
    use_cuda = (not use_mps) and has_cuda_nvrtc_backend(r_newest.device)
    if not (use_mps or use_cuda):
        return None

    b_sz, n_elem = r_newest.shape
    if n_elem == 0 or b_sz == 0:
        return None

    dev = r_newest.device
    fn_gram = None
    fn_solve = None
    fn_lin = None
    lib = None
    if use_mps:
        lib = _get_msl_lib("anderson_3d", _MSL_ANDERSON_3D)
        if lib is None:
            return None
    if use_cuda:
        fn_gram = _get_cuda_kernel("anderson_3d", _CUDA_ANDERSON_3D, "anderson_gram_blocks_m5", dev)
        if fn_gram is not None:
            fn_lin = _get_cuda_kernel("anderson_3d", _CUDA_ANDERSON_3D, "anderson_lincomb_m5", dev)
        if solve_spd_fn is None and fn_lin is not None:
            fn_solve = _get_cuda_kernel("anderson_3d", _CUDA_ANDERSON_3D, "anderson_reduce_and_solve_m5", dev)
        if fn_gram is None or fn_lin is None or (solve_spd_fn is None and fn_solve is None):
            return None

    rn = r_newest if r_newest.is_contiguous() else r_newest.contiguous()
    gn = g_newest if g_newest.is_contiguous() else g_newest.contiguous()
    rs = [r_hist[i] if r_hist[i].is_contiguous() else r_hist[i].contiguous() for i in range(n_cols)]
    gs = [g_hist[i] if g_hist[i].is_contiguous() else g_hist[i].contiguous() for i in range(n_cols)]
    while len(rs) < 5:
        rs.append(rn)
        gs.append(gn)

    block_sz = 4096
    n_blocks = max(1, (n_elem + block_sz - 1) // block_sz)
    out_blocks = torch.empty((b_sz, n_blocks, 20), device=dev, dtype=torch.float32)
    if use_mps:
        dims_g = _cached_int4(dev, n_elem, b_sz, n_cols, block_sz)
        lib.anderson_gram_blocks_m5(
            rn, rs[0], rs[1], rs[2], rs[3], rs[4], out_blocks, dims_g,
            threads=(n_blocks * 256, b_sz, 1), group_size=(256, 1, 1),
        )
    else:
        fn_gram(
            grid=(int(n_blocks), min(int(b_sz), 65535), 1),
            block=(256, 1, 1),
            args=[
                rn, rs[0], rs[1], rs[2], rs[3], rs[4], out_blocks,
                int(n_elem), int(b_sz), int(n_cols), int(block_sz),
            ],
        )

    if solve_spd_fn is None and (use_mps or fn_solve is not None):
        gamma = torch.empty((b_sz, n_cols), device=dev, dtype=torch.float32)
        if use_mps:
            dims_s = _cached_int4(dev, n_blocks, b_sz, n_cols, 0)
            cfg_s = _cached_float4(dev, float(reg_eps), 0.0, 0.0, 0.0)
            lib.anderson_reduce_and_solve_m5(
                out_blocks, gamma, dims_s, cfg_s,
                threads=(b_sz * 256, 1, 1), group_size=(256, 1, 1),
            )
        else:
            fn_solve(
                grid=(min(int(b_sz), 65535), 1, 1),
                block=(256, 1, 1),
                args=[out_blocks, gamma, int(n_blocks), int(b_sz), int(n_cols), float(reg_eps)],
            )
        del out_blocks
    else:
        summed = out_blocks.sum(dim=1)  # (b_sz, 20)
        del out_blocks
        rhs = summed[:, :n_cols].unsqueeze(2)
        idx_gather = _get_gram_gather_idx(dev, n_cols)
        gram = summed[:, idx_gather].view(b_sz, n_cols, n_cols) + eye_reg[:n_cols, :n_cols]
        gamma = solve_spd_fn(gram, rhs).squeeze(1).contiguous()  # (b_sz, n_cols)

    out_v = torch.empty_like(gn)
    if use_mps:
        use_vec4 = (
            (n_elem & 3) == 0
            and (gn.storage_offset() & 3) == 0
            and (rn.storage_offset() & 3) == 0
            and all((t.storage_offset() & 3) == 0 for t in gs[:n_cols])
            and all((t.storage_offset() & 3) == 0 for t in rs[:n_cols])
        )
        if use_vec4:
            n_vec4 = n_elem >> 2
            dims_l4 = _cached_int4(dev, n_vec4, b_sz, n_cols, 0)
            lib.anderson_lincomb_vec4_m5(
                gn, rn,
                gs[0], gs[1], gs[2], gs[3], gs[4],
                rs[0], rs[1], rs[2], rs[3], rs[4],
                gamma, out_v, dims_l4,
                threads=(n_vec4, b_sz, 1),
            )
        else:
            dims_l = _cached_int4(dev, n_elem, b_sz, n_cols, 0)
            lib.anderson_lincomb_m5(
                gn, rn,
                gs[0], gs[1], gs[2], gs[3], gs[4],
                rs[0], rs[1], rs[2], rs[3], rs[4],
                gamma, out_v, dims_l,
                threads=(n_elem, b_sz, 1),
            )
    else:
        gx = min(_ceil_div(n_elem, 256), 1_048_576)
        gy = min(int(b_sz), 65535)
        fn_lin(
            grid=(gx, gy, 1),
            block=(256, 1, 1),
            args=[
                gn, rn,
                gs[0], gs[1], gs[2], gs[3], gs[4],
                rs[0], rs[1], rs[2], rs[3], rs[4],
                gamma, out_v,
                int(n_elem), int(b_sz), int(n_cols),
            ],
        )
    return out_v


def fused_inverse_residual_3d(
    w_disp: torch.Tensor,
    v_curr: torch.Tensor,
    x_base: torch.Tensor,
    scale_vec3: torch.Tensor,
    *,
    m_norm: Optional[torch.Tensor] = None,
    b_norm: Optional[torch.Tensor] = None,
    use_physical: bool = True,
    write_err: bool = True,
    need_mean: bool = True,
    err_buf: Optional[torch.Tensor] = None,
    sn_buf: Optional[torch.Tensor] = None,
) -> Optional[Tuple[Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]]:
    """Single-pass channel-last 3-D inverse residual evaluation + block reduction on MPS and CUDA NVRTC.

    Returns ``(err_out, sn_out, stats_b3)`` where ``stats_b3`` is ``(B, 3)`` = ``[residual_fp, max_err, mean_err]``.
    When ``write_err=False`` (e.g. Anderson candidate safeguard check), skips writing ``err_out`` and ``sn_out``
    to DRAM completely (`0` DRAM writes).
    """
    if (
        w_disp.ndim != 5
        or w_disp.shape[-1] != 3
        or v_curr.shape != w_disp.shape
        or w_disp.dtype != torch.float32
        or v_curr.dtype != torch.float32
        or (torch.is_grad_enabled() and (w_disp.requires_grad or v_curr.requires_grad))
    ):
        return None
    use_mps = has_mps_shader_backend(w_disp.device)
    use_cuda = (not use_mps) and has_cuda_nvrtc_backend(w_disp.device)
    if not (use_mps or use_cuda):
        return None

    b_sz, nz, ny, nx, _ = w_disp.shape
    n_vox = nz * ny * nx
    if b_sz == 0 or n_vox == 0:
        return None
    if x_base.ndim != 5 or x_base.shape[1:] != w_disp.shape[1:] or x_base.shape[0] not in (1, b_sz):
        return None

    dev = w_disp.device
    fn_res = None
    fn_red = None
    lib = None
    if use_mps:
        lib = _get_msl_lib("inverse_3d", _MSL_INVERSE_3D)
        if lib is None:
            return None
    if use_cuda:
        fn_res = _get_cuda_kernel("inverse_3d", _CUDA_INVERSE_3D, "inv_residual_blocks_3d", dev)
        if fn_res is not None:
            fn_red = _get_cuda_kernel("inverse_3d", _CUDA_INVERSE_3D, "inv_stats_reduce_3d", dev)
        if fn_res is None or fn_red is None:
            return None

    w_c = w_disp if w_disp.is_contiguous() else w_disp.contiguous()
    v_c = v_curr if v_curr.is_contiguous() else v_curr.contiguous()
    xb_c = x_base if x_base.is_contiguous() else x_base.contiguous()
    sc_v = scale_vec3.reshape(3)
    sc_c = sc_v if (sc_v.device == dev and sc_v.dtype == torch.float32 and sc_v.is_contiguous()) else sc_v.to(device=dev, dtype=torch.float32).contiguous()

    if use_physical:
        if m_norm is None or b_norm is None:
            return None
        m_c = m_norm if (m_norm.device == dev and m_norm.dtype == torch.float32 and m_norm.is_contiguous()) else m_norm.to(device=dev, dtype=torch.float32).contiguous()
        bn_v = b_norm.reshape(3)
        bn_c = bn_v if (bn_v.device == dev and bn_v.dtype == torch.float32 and bn_v.is_contiguous()) else bn_v.to(device=dev, dtype=torch.float32).contiguous()
    else:
        z3 = _cached_zero_vec3(dev)
        m_c = _cached_eye3(dev)
        bn_c = z3

    if write_err:
        err_out = err_buf if (err_buf is not None and err_buf.shape == w_c.shape and err_buf.is_contiguous()) else torch.empty_like(w_c)
        sn_out = sn_buf if (sn_buf is not None and sn_buf.shape == (b_sz, nz, ny, nx, 1) and sn_buf.is_contiguous()) else torch.empty((b_sz, nz, ny, nx, 1), device=dev, dtype=torch.float32)
    else:
        dummy = _cached_zero_vec3(dev)
        err_out = dummy
        sn_out = dummy

    block_sz = 2048
    n_blocks = max(1, (n_vox + block_sz - 1) // block_sz)
    out_blocks = torch.empty((b_sz, n_blocks, 3), device=dev, dtype=torch.float32)
    stats_out = torch.empty((b_sz, 3), device=dev, dtype=torch.float32)
    flags = (
        (1 if use_physical else 0)
        | ((1 if (xb_c.shape[0] == 1 and b_sz > 1) else 0) << 1)
        | ((1 if write_err else 0) << 2)
        | ((1 if need_mean else 0) << 3)
    )

    if use_mps:
        dims_r = _cached_int4(dev, nx, ny, nz, b_sz)
        cfg_r = _cached_int4(dev, block_sz, flags, 0, 0)
        dims_s = _cached_int4(dev, n_blocks, b_sz, n_vox, 0)
        lib.inv_residual_blocks_3d(
            w_c, v_c, xb_c, m_c, bn_c, sc_c, err_out, sn_out, out_blocks, dims_r, cfg_r,
            threads=(n_blocks * 256, b_sz, 1), group_size=(256, 1, 1),
        )
        lib.inv_stats_reduce_3d(
            out_blocks, stats_out, dims_s,
            threads=(b_sz * 256, 1, 1), group_size=(256, 1, 1),
        )
    else:
        fn_res(
            grid=(int(n_blocks), min(int(b_sz), 65535), 1),
            block=(256, 1, 1),
            args=[
                w_c, v_c, xb_c, m_c, bn_c, sc_c, err_out, sn_out, out_blocks,
                int(nx), int(ny), int(nz), int(b_sz), int(block_sz), int(flags),
            ],
        )
        fn_red(
            grid=(min(int(b_sz), 65535), 1, 1),
            block=(256, 1, 1),
            args=[out_blocks, stats_out, int(n_blocks), int(b_sz), int(n_vox)],
        )
    del out_blocks
    if not write_err:
        return None, None, stats_out
    return err_out, sn_out, stats_out


def fused_inverse_fp_step_3d(
    v_curr: torch.Tensor,
    err_in: torch.Tensor,
    sn_in: torch.Tensor,
    stats_in: torch.Tensor,
    *,
    epsilon: float,
    relaxation: float = 1.0,
    stationary_boundary: bool = True,
    r_diff_out: Optional[torch.Tensor] = None,
    g_out: Optional[torch.Tensor] = None,
) -> Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]]:
    """Single-pass clipped fixed-point step + analytical stationary boundary + optional ``r_k = g_k - v_k``."""
    if (
        v_curr.ndim != 5
        or v_curr.shape[-1] != 3
        or v_curr.dtype != torch.float32
        or err_in.shape != v_curr.shape
    ):
        return None
    use_mps = has_mps_shader_backend(v_curr.device)
    use_cuda = (not use_mps) and has_cuda_nvrtc_backend(v_curr.device)
    if not (use_mps or use_cuda):
        return None

    b_sz, nz, ny, nx, _ = v_curr.shape
    dev = v_curr.device
    fn_fp = None
    lib = None
    if use_mps:
        lib = _get_msl_lib("inverse_3d", _MSL_INVERSE_3D)
        if lib is None:
            return None
    if use_cuda:
        fn_fp = _get_cuda_kernel("inverse_3d", _CUDA_INVERSE_3D, "inv_fp_step_and_diff_3d", dev)
        if fn_fp is None:
            return None

    v_c = v_curr if v_curr.is_contiguous() else v_curr.contiguous()
    e_c = err_in if err_in.is_contiguous() else err_in.contiguous()
    sn_c = sn_in if sn_in.is_contiguous() else sn_in.contiguous()
    st_c = stats_in if stats_in.is_contiguous() else stats_in.contiguous()
    g_buf = g_out if (g_out is not None and g_out.shape == v_c.shape and g_out.is_contiguous()) else torch.empty_like(v_c)
    write_diff = r_diff_out is not None
    r_buf = r_diff_out if write_diff else _cached_zero_vec3(dev)

    if use_mps:
        dims_t = _cached_int4(dev, nx, ny, nz, b_sz)
        cfg_t = _cached_float4(
            dev, float(epsilon), float(relaxation), 1.0 if stationary_boundary else 0.0, 1.0 if write_diff else 0.0
        )
        lib.inv_fp_step_and_diff_3d(
            v_c, e_c, sn_c, st_c, g_buf, r_buf, dims_t, cfg_t, threads=(nx, ny, nz * b_sz)
        )
    else:
        gx = _ceil_div(nx, 8)
        gy = min(_ceil_div(ny, 8), 65535)
        gz = min(_ceil_div(nz * b_sz, 4), 65535)
        fn_fp(
            grid=(gx, gy, gz),
            block=(8, 8, 4),
            args=[
                v_c, e_c, sn_c, st_c, g_buf, r_buf,
                int(nx), int(ny), int(nz), int(b_sz),
                float(epsilon), float(relaxation),
                1 if stationary_boundary else 0,
                1 if write_diff else 0,
            ],
        )
    return g_buf, (r_buf if write_diff else None)
