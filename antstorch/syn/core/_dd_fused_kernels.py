"""Runtime-compiled GPU kernels of the digital-diffeomorphism projection (``core.digital_diffeomorphism``).

Ported from ``syntx.core.kernels`` (syntx v6.52, Apache-2.0); ANTsTorch does not import syntx. The four
autograd functions below are the ones ``digital_diffeomorphism`` uses on CUDA / MPS when
``_dd_kernels.has_gpu_kernel_backend`` is true (its PyTorch paths are used otherwise):

* ``FusedDDSparseRowStep3D`` -- sparse 3-D Jacobian stencil + smoothness term, one launch, with a
  deterministic (q64 integer-atomic) backward;
* ``FusedDDChordMov3D`` / ``FusedDDChordSA3D`` -- moving / static-active inverse-consistency chords;
* ``FusedDDHingeLSE1D`` -- the fused hinge + log-sum-exp penalty.

The kernel sources are syntx's, copied verbatim: the ``ddiffeo_3d`` library whole, and from syntx's
``r2_3d`` library its q64 helpers and the five ``dd_chord_sa_*`` / ``dd_hinge_*`` kernels only. The
Python classes are syntx's, with the shared runtime helpers taken from :mod:`._fused_kernels` (same
backend detection, compilation caches and ``ANTSTORCH_DISABLE_FUSED_SYN_KERNELS`` switch).
"""

from __future__ import annotations

from typing import Tuple

import torch

from ._fused_kernels import (
    _cached_float4,
    _cached_int4,
    _cached_zero_vec3,
    _ceil_div,
    _get_cuda_kernel,
    _get_msl_lib,
    has_cuda_nvrtc_backend,
    has_mps_shader_backend,
)

_DD_CUDA_KERNEL_SPECS = (
    ("ddiffeo_3d", "_CUDA_DDIFFEO_3D", "dd_sparse_row_fwd_3d"),
    ("ddiffeo_3d", "_CUDA_DDIFFEO_3D", "dd_sparse_row_bwd_q64_3d"),
    ("ddiffeo_3d", "_CUDA_DDIFFEO_3D", "dd_chord_mov_fwd_3d"),
    ("ddiffeo_3d", "_CUDA_DDIFFEO_3D", "dd_chord_mov_bwd_q64_3d"),
    ("ddiffeo_3d", "_CUDA_DDIFFEO_3D", "q64_finalize_f32"),
    ("r2_3d", "_CUDA_R2_3D", "dd_chord_sa_fwd_3d"),
    ("r2_3d", "_CUDA_R2_3D", "dd_chord_sa_bwd_q64_3d"),
    ("r2_3d", "_CUDA_R2_3D", "dd_hinge_stats_2d"),
    ("r2_3d", "_CUDA_R2_3D", "dd_hinge_exp_2d"),
    ("r2_3d", "_CUDA_R2_3D", "dd_hinge_bwd_2d"),
)


def dd_fused_kernels_ready(device) -> bool:
    """Compile-verify (cached) that every DD fused GPU kernel is callable on ``device``."""
    if has_mps_shader_backend(device):
        return (
            _get_msl_lib("ddiffeo_3d", _MSL_DDIFFEO_3D) is not None
            and _get_msl_lib("r2_3d", _MSL_R2_3D) is not None
        )
    if has_cuda_nvrtc_backend(device):
        src_map = {"_CUDA_DDIFFEO_3D": _CUDA_DDIFFEO_3D, "_CUDA_R2_3D": _CUDA_R2_3D}
        for key, src_name, kname in _DD_CUDA_KERNEL_SPECS:
            if _get_cuda_kernel(key, src_map[src_name], kname, device) is None:
                return False
        return True
    return False

# --- syntx ddiffeo_3d library (verbatim) ---
_MSL_DDIFFEO_3D = """
#include <metal_stdlib>
using namespace metal;

inline void q64_shifts_from_max_bits(uint mb, thread float& s1_f, thread float& s2_f) {
    int biased_exp = int((mb >> 23) & 0xFFu);
    int exp_m = (biased_exp == 0) ? -125 : (biased_exp - 126);
    int shift = 38 - exp_m;
    int s1 = clamp(shift, -120, 120);
    int s2 = clamp(shift - s1, -120, 120);
    s1_f = as_type<float>(uint(s1 + 127) << 23);
    s2_f = as_type<float>(uint(s2 + 127) << 23);
}

inline void q64_inv_shifts_from_max_bits(uint mb, thread float& inv_s1_f, thread float& inv_s2_f) {
    int biased_exp = int((mb >> 23) & 0xFFu);
    int exp_m = (biased_exp == 0) ? -125 : (biased_exp - 126);
    int shift = 38 - exp_m;
    int s1 = clamp(shift, -120, 120);
    int s2 = clamp(shift - s1, -120, 120);
    inv_s1_f = as_type<float>(uint(-s1 + 127) << 23);
    inv_s2_f = as_type<float>(uint(-s2 + 127) << 23);
}

inline void q64_atomic_add_scalar(device atomic_uint* lo_hi, long scalar_idx, float val, float s1_f, float s2_f) {
    if (val == 0.0f || !isfinite(val)) return;
    long q = long(rint((val * s1_f) * s2_f));
    ulong uq = ulong(q);
    if (uq == 0ul) return;
    uint lo_p = uint(uq & 0xFFFFFFFFul);
    uint hi_p = uint(uq >> 32);
    long base = scalar_idx * 2;
    uint old_lo = atomic_fetch_add_explicit(lo_hi + base, lo_p, memory_order_relaxed);
    uint carry = ((old_lo + lo_p) < old_lo) ? 1u : 0u;
    uint hi_add = hi_p + carry;
    if (hi_add != 0u) {
        atomic_fetch_add_explicit(lo_hi + base + 1, hi_add, memory_order_relaxed);
    }
}

inline void q64_atomic_add_vec3(device atomic_uint* lo_hi, int row_idx, float3 v, float s1_f, float s2_f) {
    long base_s = long(row_idx) * 3;
    q64_atomic_add_scalar(lo_hi, base_s + 0, v.x, s1_f, s2_f);
    q64_atomic_add_scalar(lo_hi, base_s + 1, v.y, s1_f, s2_f);
    q64_atomic_add_scalar(lo_hi, base_s + 2, v.z, s1_f, s2_f);
}

kernel void q64_scatter_max_abs_f32(
    device const float* src [[buffer(0)]],
    device const int* idx [[buffer(1)]],
    device atomic_uint* max_bits [[buffer(2)]],
    constant int4& dims [[buffer(3)]],
    uint tid_g [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]]
) {
    // dims = (n_items, k_rows, c_dim, 0)
    int n_items = dims.x, k_rows = dims.y, c_dim = dims.z;
    float m_loc = 0.0f;
    if (int(tid_g) < n_items) {
        int r = idx[tid_g];
        if (r >= 0 && r < k_rows) {
            long p = long(tid_g) * c_dim;
            for (int c = 0; c < c_dim; ++c) {
                float v = fabs(src[p + c]);
                if (isfinite(v)) m_loc = fmax(m_loc, v);
            }
        }
    }
    m_loc = simd_max(m_loc);
    if (simd_lane == 0 && m_loc > 0.0f) {
        atomic_fetch_max_explicit(max_bits, as_type<uint>(m_loc), memory_order_relaxed);
    }
}

kernel void q64_scatter_accum_f32(
    device const float* src [[buffer(0)]],
    device const int* idx [[buffer(1)]],
    device const uint* max_bits [[buffer(2)]],
    device atomic_uint* lo_hi [[buffer(3)]],
    constant int4& dims [[buffer(4)]],
    uint tid_g [[thread_position_in_grid]]
) {
    int i = int(tid_g);
    int n_items = dims.x, k_rows = dims.y, c_dim = dims.z;
    if (i >= n_items) return;
    uint mb = max_bits[0];
    if (mb == 0u) return;
    int r = idx[i];
    if (r < 0 || r >= k_rows) return;
    float s1_f, s2_f;
    q64_shifts_from_max_bits(mb, s1_f, s2_f);
    long p_in = long(i) * c_dim;
    long p_out = long(r) * c_dim;
    for (int c = 0; c < c_dim; ++c) {
        q64_atomic_add_scalar(lo_hi, p_out + c, src[p_in + c], s1_f, s2_f);
    }
}

kernel void q64_finalize_f32(
    device const uint* lo_hi [[buffer(0)]],
    device const uint* max_bits [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant int4& dims [[buffer(3)]],
    uint tid_g [[thread_position_in_grid]]
) {
    // dims = (n_scalars, add_into_dst, 0, 0)
    int i = int(tid_g);
    int n_scalars = dims.x;
    int add_into = dims.y;
    if (i >= n_scalars) return;
    uint mb = max_bits[0];
    if (mb == 0u) {
        if (add_into == 0) dst[i] = 0.0f;
        return;
    }
    float inv_s1, inv_s2;
    q64_inv_shifts_from_max_bits(mb, inv_s1, inv_s2);
    ulong lo = ulong(lo_hi[long(i) * 2 + 0]);
    ulong hi = ulong(lo_hi[long(i) * 2 + 1]);
    long q_sum = long((hi << 32) | lo);
    float val = (float(q_sum) * inv_s1) * inv_s2;
    if (add_into != 0) dst[i] += val;
    else dst[i] = val;
}

inline float3 dd_load_act_msl(device const float* d_fd, int idx) {
    if (idx < 0) return float3(0.0f);
    long p = long(idx) * 3;
    return float3(d_fd[p + 0], d_fd[p + 1], d_fd[p + 2]);
}

inline float dd_det3_msl(float3 r0, float3 r1, float3 r2, float s_d) {
    float cx = r1.y * r2.z - r1.z * r2.y;
    float cy = r1.z * r2.x - r1.x * r2.z;
    float cz = r1.x * r2.y - r1.y * r2.x;
    return s_d * (r0.x * cx + r0.y * cy + r0.z * cz);
}

inline void dd_cof_rows_msl(float3 r0, float3 r1, float3 r2, float scale, thread float3& c0, thread float3& c1, thread float3& c2) {
    c0 = cross(r1, r2) * scale;
    c1 = cross(r2, r0) * scale;
    c2 = cross(r0, r1) * scale;
}

kernel void dd_sparse_row_fwd_3d(
    device const float* d_fd [[buffer(0)]],
    device const int* idx13 [[buffer(1)]],
    device const float* m2 [[buffer(2)]],
    device const float* m4 [[buffer(3)]],
    device const float* mp [[buffer(4)]],
    device const float* mm [[buffer(5)]],
    device const float* scales9 [[buffer(6)]],
    constant float4& inv12h_sd [[buffer(7)]],
    device float* det2_out [[buffer(8)]],
    device float* det4_out [[buffer(9)]],
    device float* detp_out [[buffer(10)]],
    device float* detm_out [[buffer(11)]],
    device float* sm_blocks [[buffer(12)]],
    constant int4& dims [[buffer(13)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid_u [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    // dims = (k_sten, flags, 0, 0), flags: bit0=inc4, bit1=inc_cell
    threadgroup float smem[8];
    int k_sten = dims.x;
    int flags = dims.y;
    bool inc4 = (flags & 1) != 0;
    bool inc_cell = (flags & 2) != 0;
    int blk = int(tgid.x);
    int tid = int(tid_u);
    int s = blk * 256 + tid;

    float sm_loc = 0.0f;
    if (s < k_sten) {
        float s_d = inv12h_sd.w;
        float inv12[3] = {inv12h_sd.x, inv12h_sd.y, inv12h_sd.z};
        device const int* idp = idx13 + long(s) * 13;
        device const float* scp = scales9 + long(s) * 9;
        device const float* m2p = m2 + long(s) * 9;
        device const float* m4p = m4 + long(s) * 9;
        device const float* mpp = mp + long(s) * 9;
        device const float* mmp = mm + long(s) * 9;

        float3 dc = dd_load_act_msl(d_fd, idp[12]);
        float3 r2[3], r4[3], rp[3], rm[3];

        for (int ax = 0; ax < 3; ++ax) {
            float3 hi1 = dd_load_act_msl(d_fd, idp[ax]);
            float3 lo1 = dd_load_act_msl(d_fd, idp[3 + ax]);
            float3 fd = hi1 - dc;
            float3 bd = dc - lo1;
            float3 lap = fd - bd;
            sm_loc += dot(fd, fd) + dot(bd, bd) + 0.5f * dot(lap, lap);

            float3 b2 = float3(m2p[ax * 3 + 0], m2p[ax * 3 + 1], m2p[ax * 3 + 2]);
            r2[ax] = b2 + (hi1 - lo1) * scp[ax];
            if (inc4) {
                float3 hi2 = dd_load_act_msl(d_fd, idp[6 + ax]);
                float3 lo2 = dd_load_act_msl(d_fd, idp[9 + ax]);
                float3 b4 = float3(m4p[ax * 3 + 0], m4p[ax * 3 + 1], m4p[ax * 3 + 2]);
                r4[ax] = b4 + (lo2 - 8.0f * lo1 + 8.0f * hi1 - hi2) * inv12[ax];
            }
            if (inc_cell) {
                float3 bp = float3(mpp[ax * 3 + 0], mpp[ax * 3 + 1], mpp[ax * 3 + 2]);
                float3 bm = float3(mmp[ax * 3 + 0], mmp[ax * 3 + 1], mmp[ax * 3 + 2]);
                rp[ax] = bp + fd * scp[3 + ax];
                rm[ax] = bm + bd * scp[6 + ax];
            }
        }
        float d2 = dd_det3_msl(r2[0], r2[1], r2[2], s_d);
        det2_out[s] = d2;
        det4_out[s] = inc4 ? dd_det3_msl(r4[0], r4[1], r4[2], s_d) : d2;
        if (inc_cell) {
            detp_out[s] = dd_det3_msl(rp[0], rp[1], rp[2], s_d);
            detm_out[s] = dd_det3_msl(rm[0], rm[1], rm[2], s_d);
        }
    }

    sm_loc = simd_sum(sm_loc);
    if (simd_lane == 0 && simd_id < 8) smem[simd_id] = sm_loc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (int sg = 0; sg < 8; ++sg) tot += smem[sg];
        sm_blocks[blk] = tot;
    }
}

kernel void dd_sparse_row_bwd_q64_3d(
    device const float* d_fd [[buffer(0)]],
    device const int* idx13 [[buffer(1)]],
    device const float* m2 [[buffer(2)]],
    device const float* m4 [[buffer(3)]],
    device const float* mp [[buffer(4)]],
    device const float* mm [[buffer(5)]],
    device const float* scales9 [[buffer(6)]],
    constant float4& inv12h_sd [[buffer(7)]],
    device const float* g_det2 [[buffer(8)]],
    device const float* g_det4 [[buffer(9)]],
    device const float* g_detp [[buffer(10)]],
    device const float* g_detm [[buffer(11)]],
    device const float* g_sm_ptr [[buffer(12)]],
    device atomic_uint* max_bits [[buffer(13)]],
    device const uint* max_bits_ro [[buffer(14)]],
    device atomic_uint* lo_hi [[buffer(15)]],
    constant int4& dims [[buffer(16)]],
    uint tid_g [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]]
) {
    // dims = (k_sten, flags, mode, 0); mode 0 = max_abs pass, mode 1 = q64 scatter pass
    int k_sten = dims.x;
    int flags = dims.y;
    int mode = dims.z;
    bool inc4 = (flags & 1) != 0;
    bool inc_cell = (flags & 2) != 0;
    int s = int(tid_g);

    uint mb = (mode == 1) ? max_bits_ro[0] : 0u;
    if (mode == 1 && mb == 0u) return;

    float m_loc = 0.0f;
    if (s < k_sten) {
        float s_d = inv12h_sd.w;
        float inv12[3] = {inv12h_sd.x, inv12h_sd.y, inv12h_sd.z};
        device const int* idp = idx13 + long(s) * 13;
        device const float* scp = scales9 + long(s) * 9;
        device const float* m2p = m2 + long(s) * 9;
        device const float* m4p = m4 + long(s) * 9;
        device const float* mpp = mp + long(s) * 9;
        device const float* mmp = mm + long(s) * 9;

        float3 dc = dd_load_act_msl(d_fd, idp[12]);
        float3 hi1[3], lo1[3], r2[3], r4[3], rp[3], rm[3];
        float3 g_sm_hi[3], g_sm_lo[3];
        float gsm = g_sm_ptr[0];

        for (int ax = 0; ax < 3; ++ax) {
            hi1[ax] = dd_load_act_msl(d_fd, idp[ax]);
            lo1[ax] = dd_load_act_msl(d_fd, idp[3 + ax]);
            float3 fd = hi1[ax] - dc;
            float3 bd = dc - lo1[ax];
            float3 lap = fd - bd;
            g_sm_hi[ax] = gsm * (2.0f * fd + lap);
            g_sm_lo[ax] = gsm * (-2.0f * bd + lap);

            float3 b2 = float3(m2p[ax * 3 + 0], m2p[ax * 3 + 1], m2p[ax * 3 + 2]);
            r2[ax] = b2 + (hi1[ax] - lo1[ax]) * scp[ax];
            if (inc4) {
                float3 hi2 = dd_load_act_msl(d_fd, idp[6 + ax]);
                float3 lo2 = dd_load_act_msl(d_fd, idp[9 + ax]);
                float3 b4 = float3(m4p[ax * 3 + 0], m4p[ax * 3 + 1], m4p[ax * 3 + 2]);
                r4[ax] = b4 + (lo2 - 8.0f * lo1[ax] + 8.0f * hi1[ax] - hi2) * inv12[ax];
            }
            if (inc_cell) {
                float3 bp = float3(mpp[ax * 3 + 0], mpp[ax * 3 + 1], mpp[ax * 3 + 2]);
                float3 bm = float3(mmp[ax * 3 + 0], mmp[ax * 3 + 1], mmp[ax * 3 + 2]);
                rp[ax] = bp + fd * scp[3 + ax];
                rm[ax] = bm + bd * scp[6 + ax];
            }
        }

        float gd2 = g_det2[s] + (inc4 ? 0.0f : g_det4[s]);
        float3 c2[3];
        dd_cof_rows_msl(r2[0], r2[1], r2[2], gd2 * s_d, c2[0], c2[1], c2[2]);

        float3 c4[3] = {float3(0.0f), float3(0.0f), float3(0.0f)};
        if (inc4) {
            dd_cof_rows_msl(r4[0], r4[1], r4[2], g_det4[s] * s_d, c4[0], c4[1], c4[2]);
        }
        float3 cp[3] = {float3(0.0f), float3(0.0f), float3(0.0f)};
        float3 cm[3] = {float3(0.0f), float3(0.0f), float3(0.0f)};
        if (inc_cell) {
            dd_cof_rows_msl(rp[0], rp[1], rp[2], g_detp[s] * s_d, cp[0], cp[1], cp[2]);
            dd_cof_rows_msl(rm[0], rm[1], rm[2], g_detm[s] * s_d, cm[0], cm[1], cm[2]);
        }

        float3 g_hi1[3], g_lo1[3], g_hi2[3], g_lo2[3];
        float3 g_dc = float3(0.0f);
        for (int ax = 0; ax < 3; ++ax) {
            float3 u2 = c2[ax] * scp[ax];
            float3 gh = g_sm_hi[ax] + u2;
            float3 gl = g_sm_lo[ax] - u2;
            g_dc -= (g_sm_hi[ax] + g_sm_lo[ax]);
            if (inc4) {
                float3 u4 = c4[ax] * inv12[ax];
                gh += 8.0f * u4;
                gl -= 8.0f * u4;
                g_hi2[ax] = -u4;
                g_lo2[ax] = u4;
            }
            if (inc_cell) {
                float3 up = cp[ax] * scp[3 + ax];
                float3 um = cm[ax] * scp[6 + ax];
                gh += up;
                gl -= um;
                g_dc += (um - up);
            }
            g_hi1[ax] = gh;
            g_lo1[ax] = gl;
        }

        if (mode == 0) {
            for (int ax = 0; ax < 3; ++ax) {
                if (idp[ax] >= 0) m_loc = fmax(m_loc, fmax(fabs(g_hi1[ax].x), fmax(fabs(g_hi1[ax].y), fabs(g_hi1[ax].z))));
                if (idp[3 + ax] >= 0) m_loc = fmax(m_loc, fmax(fabs(g_lo1[ax].x), fmax(fabs(g_lo1[ax].y), fabs(g_lo1[ax].z))));
                if (inc4) {
                    if (idp[6 + ax] >= 0) m_loc = fmax(m_loc, fmax(fabs(g_hi2[ax].x), fmax(fabs(g_hi2[ax].y), fabs(g_hi2[ax].z))));
                    if (idp[9 + ax] >= 0) m_loc = fmax(m_loc, fmax(fabs(g_lo2[ax].x), fmax(fabs(g_lo2[ax].y), fabs(g_lo2[ax].z))));
                }
            }
            if (idp[12] >= 0) m_loc = fmax(m_loc, fmax(fabs(g_dc.x), fmax(fabs(g_dc.y), fabs(g_dc.z))));
        } else {
            float s1_f, s2_f;
            q64_shifts_from_max_bits(mb, s1_f, s2_f);
            for (int ax = 0; ax < 3; ++ax) {
                if (idp[ax] >= 0) q64_atomic_add_vec3(lo_hi, idp[ax], g_hi1[ax], s1_f, s2_f);
                if (idp[3 + ax] >= 0) q64_atomic_add_vec3(lo_hi, idp[3 + ax], g_lo1[ax], s1_f, s2_f);
                if (inc4) {
                    if (idp[6 + ax] >= 0) q64_atomic_add_vec3(lo_hi, idp[6 + ax], g_hi2[ax], s1_f, s2_f);
                    if (idp[9 + ax] >= 0) q64_atomic_add_vec3(lo_hi, idp[9 + ax], g_lo2[ax], s1_f, s2_f);
                }
            }
            if (idp[12] >= 0) q64_atomic_add_vec3(lo_hi, idp[12], g_dc, s1_f, s2_f);
        }
    }
    if (mode == 0) {
        m_loc = simd_max(m_loc);
        if (simd_lane == 0 && m_loc > 0.0f) {
            atomic_fetch_max_explicit(max_bits, as_type<uint>(m_loc), memory_order_relaxed);
        }
    }
}

kernel void dd_chord_mov_fwd_3d(
    device const float* u_self0 [[buffer(0)]],
    device const float* d_self [[buffer(1)]],
    device const int* mov_act_idx [[buffer(2)]],
    device const float* x_mov [[buffer(3)]],
    device const float* u_other_flat [[buffer(4)]],
    device const int* lut_act [[buffer(5)]],
    device const float* d_other [[buffer(6)]],
    device const int* mov_batch [[buffer(7)]],
    constant float* a_to_vox [[buffer(8)]],
    constant float* b_to_vox [[buffer(9)]],
    constant float* err_mat [[buffer(10)]],
    device float* out_norm [[buffer(11)]],
    constant int4& dims [[buffer(12)]],
    constant int4& cfg [[buffer(13)]],
    uint tid_g [[thread_position_in_grid]]
) {
    // dims = (m_mov, nz, ny, nx), cfg = (k_other, 0, 0, 0)
    int m = int(tid_g);
    int m_mov = dims.x, nz = dims.y, ny = dims.z, nx = dims.w;
    if (m >= m_mov) return;
    int k_other = cfg.x;

    int a_s = mov_act_idx[m];
    long m3 = long(m) * 3;
    long as3 = long(a_s) * 3;
    float us0 = u_self0[m3 + 0] + d_self[as3 + 0];
    float us1 = u_self0[m3 + 1] + d_self[as3 + 1];
    float us2 = u_self0[m3 + 2] + d_self[as3 + 2];

    float px = x_mov[m3 + 0] + us0;
    float py = x_mov[m3 + 1] + us1;
    float pz = x_mov[m3 + 2] + us2;

    float vvz = px * a_to_vox[0] + py * a_to_vox[3] + pz * a_to_vox[6] + b_to_vox[0];
    float vvy = px * a_to_vox[1] + py * a_to_vox[4] + pz * a_to_vox[7] + b_to_vox[1];
    float vvx = px * a_to_vox[2] + py * a_to_vox[5] + pz * a_to_vox[8] + b_to_vox[2];

    float max_z = float(max(nz - 1, 0));
    float max_y = float(max(ny - 1, 0));
    float max_x = float(max(nx - 1, 0));
    if (vvz < 0.0f || vvz > max_z || vvy < 0.0f || vvy > max_y || vvx < 0.0f || vvx > max_x) {
        out_norm[m] = 0.0f;
        return;
    }

    int iz0 = clamp(int(floor(vvz)), 0, max(nz - 2, 0));
    int iy0 = clamp(int(floor(vvy)), 0, max(ny - 2, 0));
    int ix0 = clamp(int(floor(vvx)), 0, max(nx - 2, 0));
    int iz1 = min(iz0 + 1, max(nz - 1, 0));
    int iy1 = min(iy0 + 1, max(ny - 1, 0));
    int ix1 = min(ix0 + 1, max(nx - 1, 0));
    float tz = vvz - float(iz0), ty = vvy - float(iy0), tx = vvx - float(ix0);
    float omz = 1.0f - tz, omy = 1.0f - ty, omx = 1.0f - tx;

    long sz = long(ny) * nx;
    long sy = long(nx);
    long b_off = long(mov_batch[m]) * nz * sz;
    long c_idx[8] = {
        b_off + iz0 * sz + iy0 * sy + ix0,
        b_off + iz0 * sz + iy0 * sy + ix1,
        b_off + iz0 * sz + iy1 * sy + ix0,
        b_off + iz0 * sz + iy1 * sy + ix1,
        b_off + iz1 * sz + iy0 * sy + ix0,
        b_off + iz1 * sz + iy0 * sy + ix1,
        b_off + iz1 * sz + iy1 * sy + ix0,
        b_off + iz1 * sz + iy1 * sy + ix1
    };
    float w_c[8] = {
        omz * omy * omx, omz * omy * tx, omz * ty * omx, omz * ty * tx,
        tz * omy * omx,  tz * omy * tx,  tz * ty * omx,  tz * ty * tx
    };
    float3 uo = float3(0.0f);
    for (int c = 0; c < 8; ++c) {
        long ci = c_idx[c];
        float3 val = float3(u_other_flat[ci * 3 + 0], u_other_flat[ci * 3 + 1], u_other_flat[ci * 3 + 2]);
        if (k_other > 0) {
            int ai = lut_act[ci];
            if (ai >= 0 && ai < k_other) {
                val += float3(d_other[long(ai) * 3 + 0], d_other[long(ai) * 3 + 1], d_other[long(ai) * 3 + 2]);
            }
        }
        uo += val * w_c[c];
    }
    float sx_sum = us0 + uo.x, sy_sum = us1 + uo.y, sz_sum = us2 + uo.z;
    float r0 = sx_sum * err_mat[0] + sy_sum * err_mat[3] + sz_sum * err_mat[6];
    float r1 = sx_sum * err_mat[1] + sy_sum * err_mat[4] + sz_sum * err_mat[7];
    float r2 = sx_sum * err_mat[2] + sy_sum * err_mat[5] + sz_sum * err_mat[8];
    out_norm[m] = sqrt(r0 * r0 + r1 * r1 + r2 * r2 + 1e-12f) - 1e-6f;
}

kernel void dd_chord_mov_bwd_q64_3d(
    device const float* u_self0 [[buffer(0)]],
    device const float* d_self [[buffer(1)]],
    device const int* mov_act_idx [[buffer(2)]],
    device const float* x_mov [[buffer(3)]],
    device const float* u_other_flat [[buffer(4)]],
    device const int* lut_act [[buffer(5)]],
    device const float* d_other [[buffer(6)]],
    device const int* mov_batch [[buffer(7)]],
    constant float* a_to_vox [[buffer(8)]],
    constant float* b_to_vox [[buffer(9)]],
    constant float* err_mat [[buffer(10)]],
    device const float* grad_out [[buffer(11)]],
    device float* grad_self [[buffer(12)]],
    device atomic_uint* max_bits [[buffer(13)]],
    device const uint* max_bits_ro [[buffer(14)]],
    device atomic_uint* lo_hi [[buffer(15)]],
    constant int4& dims [[buffer(16)]],
    constant int4& cfg [[buffer(17)]],
    uint tid_g [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]]
) {
    // dims = (m_mov, nz, ny, nx), cfg = (k_other, flags, mode, 0)
    // flags: bit0=need_self, bit1=need_other; mode: 0=self+max_abs, 1=q64_other
    int m = int(tid_g);
    int m_mov = dims.x, nz = dims.y, ny = dims.z, nx = dims.w;
    int k_other = cfg.x, flags = cfg.y, mode = cfg.z;
    bool need_self = (flags & 1) != 0;
    bool need_other = (flags & 2) != 0;

    uint mb = (mode == 1) ? max_bits_ro[0] : 0u;
    if (mode == 1 && (!need_other || mb == 0u)) return;

    float m_loc = 0.0f;
    if (m < m_mov) {
        float go = grad_out[m];
        if (go != 0.0f) {
            int a_s = mov_act_idx[m];
            long m3 = long(m) * 3;
            long as3 = long(a_s) * 3;
            float us0 = u_self0[m3 + 0] + d_self[as3 + 0];
            float us1 = u_self0[m3 + 1] + d_self[as3 + 1];
            float us2 = u_self0[m3 + 2] + d_self[as3 + 2];

            float px = x_mov[m3 + 0] + us0;
            float py = x_mov[m3 + 1] + us1;
            float pz = x_mov[m3 + 2] + us2;

            float vvz = px * a_to_vox[0] + py * a_to_vox[3] + pz * a_to_vox[6] + b_to_vox[0];
            float vvy = px * a_to_vox[1] + py * a_to_vox[4] + pz * a_to_vox[7] + b_to_vox[1];
            float vvx = px * a_to_vox[2] + py * a_to_vox[5] + pz * a_to_vox[8] + b_to_vox[2];

            float max_z = float(max(nz - 1, 0));
            float max_y = float(max(ny - 1, 0));
            float max_x = float(max(nx - 1, 0));
            if (vvz >= 0.0f && vvz <= max_z && vvy >= 0.0f && vvy <= max_y && vvx >= 0.0f && vvx <= max_x) {
                int iz0 = clamp(int(floor(vvz)), 0, max(nz - 2, 0));
                int iy0 = clamp(int(floor(vvy)), 0, max(ny - 2, 0));
                int ix0 = clamp(int(floor(vvx)), 0, max(nx - 2, 0));
                int iz1 = min(iz0 + 1, max(nz - 1, 0));
                int iy1 = min(iy0 + 1, max(ny - 1, 0));
                int ix1 = min(ix0 + 1, max(nx - 1, 0));
                float tz = vvz - float(iz0), ty = vvy - float(iy0), tx = vvx - float(ix0);
                float omz = 1.0f - tz, omy = 1.0f - ty, omx = 1.0f - tx;

                long sz = long(ny) * nx;
                long sy = long(nx);
                long b_off = long(mov_batch[m]) * nz * sz;
                long c_idx[8] = {
                    b_off + iz0 * sz + iy0 * sy + ix0,
                    b_off + iz0 * sz + iy0 * sy + ix1,
                    b_off + iz0 * sz + iy1 * sy + ix0,
                    b_off + iz0 * sz + iy1 * sy + ix1,
                    b_off + iz1 * sz + iy0 * sy + ix0,
                    b_off + iz1 * sz + iy0 * sy + ix1,
                    b_off + iz1 * sz + iy1 * sy + ix0,
                    b_off + iz1 * sz + iy1 * sy + ix1
                };
                float w_c[8] = {
                    omz * omy * omx, omz * omy * tx, omz * ty * omx, omz * ty * tx,
                    tz * omy * omx,  tz * omy * tx,  tz * ty * omx,  tz * ty * tx
                };
                float3 val[8];
                int a_o[8];
                for (int c = 0; c < 8; ++c) {
                    long ci = c_idx[c];
                    val[c] = float3(u_other_flat[ci * 3 + 0], u_other_flat[ci * 3 + 1], u_other_flat[ci * 3 + 2]);
                    int ai = (k_other > 0) ? lut_act[ci] : -1;
                    a_o[c] = ai;
                    if (ai >= 0 && ai < k_other) {
                        val[c] += float3(d_other[long(ai) * 3 + 0], d_other[long(ai) * 3 + 1], d_other[long(ai) * 3 + 2]);
                    }
                }
                float3 v00 = omx * val[0] + tx * val[1];
                float3 v01 = omx * val[2] + tx * val[3];
                float3 v10 = omx * val[4] + tx * val[5];
                float3 v11 = omx * val[6] + tx * val[7];
                float3 v0 = omy * v00 + ty * v01;
                float3 v1 = omy * v10 + ty * v11;
                float3 uo = omz * v0 + tz * v1;

                float sx_sum = us0 + uo.x, sy_sum = us1 + uo.y, sz_sum = us2 + uo.z;
                float r0 = sx_sum * err_mat[0] + sy_sum * err_mat[3] + sz_sum * err_mat[6];
                float r1 = sx_sum * err_mat[1] + sy_sum * err_mat[4] + sz_sum * err_mat[7];
                float r2 = sx_sum * err_mat[2] + sy_sum * err_mat[5] + sz_sum * err_mat[8];
                float inv_n = go / sqrt(r0 * r0 + r1 * r1 + r2 * r2 + 1e-12f);
                float gr0 = r0 * inv_n, gr1 = r1 * inv_n, gr2 = r2 * inv_n;

                float3 g_sum = float3(
                    gr0 * err_mat[0] + gr1 * err_mat[1] + gr2 * err_mat[2],
                    gr0 * err_mat[3] + gr1 * err_mat[4] + gr2 * err_mat[5],
                    gr0 * err_mat[6] + gr1 * err_mat[7] + gr2 * err_mat[8]
                );

                if (mode == 0 && need_self) {
                    float3 du_dvz = (nz > 1) ? (v1 - v0) : float3(0.0f);
                    float3 du_dvy = (ny > 1) ? (omz * (v01 - v00) + tz * (v11 - v10)) : float3(0.0f);
                    float3 du_dvx = (nx > 1) ? (omz * (omy * (val[1] - val[0]) + ty * (val[3] - val[2]))
                                              + tz  * (omy * (val[5] - val[4]) + ty * (val[7] - val[6]))) : float3(0.0f);
                    float gvz = dot(du_dvz, g_sum);
                    float gvy = dot(du_dvy, g_sum);
                    float gvx = dot(du_dvx, g_sum);
                    grad_self[as3 + 0] = g_sum.x + gvz * a_to_vox[0] + gvy * a_to_vox[1] + gvx * a_to_vox[2];
                    grad_self[as3 + 1] = g_sum.y + gvz * a_to_vox[3] + gvy * a_to_vox[4] + gvx * a_to_vox[5];
                    grad_self[as3 + 2] = g_sum.z + gvz * a_to_vox[6] + gvy * a_to_vox[7] + gvx * a_to_vox[8];
                }
                if (need_other) {
                    if (mode == 0) {
                        for (int c = 0; c < 8; ++c) {
                            if (a_o[c] >= 0 && a_o[c] < k_other) {
                                float3 gc = g_sum * w_c[c];
                                m_loc = fmax(m_loc, fmax(fabs(gc.x), fmax(fabs(gc.y), fabs(gc.z))));
                            }
                        }
                    } else {
                        float s1_f, s2_f;
                        q64_shifts_from_max_bits(mb, s1_f, s2_f);
                        for (int c = 0; c < 8; ++c) {
                            if (a_o[c] >= 0 && a_o[c] < k_other) {
                                q64_atomic_add_vec3(lo_hi, a_o[c], g_sum * w_c[c], s1_f, s2_f);
                            }
                        }
                    }
                }
            }
        }
    }
    if (mode == 0 && need_other) {
        m_loc = simd_max(m_loc);
        if (simd_lane == 0 && m_loc > 0.0f) {
            atomic_fetch_max_explicit(max_bits, as_type<uint>(m_loc), memory_order_relaxed);
        }
    }
}
"""

_CUDA_DDIFFEO_3D = r"""
struct dd_f3 {
    float x, y, z;
};

__device__ inline dd_f3 make_ddf3(float x, float y, float z) {
    dd_f3 r = {x, y, z};
    return r;
}

__device__ inline dd_f3 ddf3_add(dd_f3 a, dd_f3 b) { return make_ddf3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ inline dd_f3 ddf3_sub(dd_f3 a, dd_f3 b) { return make_ddf3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ inline dd_f3 ddf3_scale(dd_f3 a, float s) { return make_ddf3(a.x * s, a.y * s, a.z * s); }
__device__ inline float ddf3_dot(dd_f3 a, dd_f3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ inline dd_f3 ddf3_cross(dd_f3 a, dd_f3 b) {
    return make_ddf3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

__device__ inline int dd_clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ inline unsigned int dd_f2u(float f) {
    union { float f; unsigned int u; } b;
    b.f = f;
    return b.u;
}

__device__ inline float dd_u2f(unsigned int u) {
    union { float f; unsigned int u; } b;
    b.u = u;
    return b.f;
}

__device__ inline bool dd_isfinite_f32(float x) {
    return (dd_f2u(x) & 0x7f800000u) != 0x7f800000u;
}

__device__ inline unsigned int dd_atomic_add_u32(unsigned int* p, unsigned int v) {
#ifdef __CUDACC__
    return atomicAdd(p, v);
#else
    return __atomic_fetch_add(p, v, __ATOMIC_RELAXED);
#endif
}

__device__ inline void dd_atomic_max_u32(unsigned int* p, unsigned int v) {
#ifdef __CUDACC__
    atomicMax(p, v);
#else
    unsigned int cur = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (cur < v && !__atomic_compare_exchange_n(p, &cur, v, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
#endif
}

__device__ inline void q64_shifts_cu(unsigned int mb, float& s1_f, float& s2_f) {
    int biased_exp = (int)((mb >> 23) & 0xFFu);
    int exp_m = (biased_exp == 0) ? -125 : (biased_exp - 126);
    int shift = 38 - exp_m;
    int s1 = dd_clamp_i(shift, -120, 120);
    int s2 = dd_clamp_i(shift - s1, -120, 120);
    s1_f = dd_u2f((unsigned int)(s1 + 127) << 23);
    s2_f = dd_u2f((unsigned int)(s2 + 127) << 23);
}

__device__ inline void q64_inv_shifts_cu(unsigned int mb, float& inv_s1_f, float& inv_s2_f) {
    int biased_exp = (int)((mb >> 23) & 0xFFu);
    int exp_m = (biased_exp == 0) ? -125 : (biased_exp - 126);
    int shift = 38 - exp_m;
    int s1 = dd_clamp_i(shift, -120, 120);
    int s2 = dd_clamp_i(shift - s1, -120, 120);
    inv_s1_f = dd_u2f((unsigned int)(-s1 + 127) << 23);
    inv_s2_f = dd_u2f((unsigned int)(-s2 + 127) << 23);
}

__device__ inline void q64_atomic_add_scalar_cu(unsigned int* lo_hi, long long scalar_idx, float val, float s1_f, float s2_f) {
    if (val == 0.0f || !dd_isfinite_f32(val)) return;
    long long q = (long long)rintf((val * s1_f) * s2_f);
    unsigned long long uq = (unsigned long long)q;
    if (uq == 0ull) return;
    unsigned int lo_p = (unsigned int)(uq & 0xFFFFFFFFull);
    unsigned int hi_p = (unsigned int)(uq >> 32);
    long long base = scalar_idx * 2LL;
    unsigned int old_lo = dd_atomic_add_u32(lo_hi + base, lo_p);
    unsigned int carry = ((old_lo + lo_p) < old_lo) ? 1u : 0u;
    unsigned int hi_add = hi_p + carry;
    if (hi_add != 0u) {
        dd_atomic_add_u32(lo_hi + base + 1LL, hi_add);
    }
}

__device__ inline void q64_atomic_add_vec3_cu(unsigned int* lo_hi, int row_idx, dd_f3 v, float s1_f, float s2_f) {
    long long base_s = (long long)row_idx * 3LL;
    q64_atomic_add_scalar_cu(lo_hi, base_s + 0LL, v.x, s1_f, s2_f);
    q64_atomic_add_scalar_cu(lo_hi, base_s + 1LL, v.y, s1_f, s2_f);
    q64_atomic_add_scalar_cu(lo_hi, base_s + 2LL, v.z, s1_f, s2_f);
}

extern "C" __global__ void q64_scatter_max_abs_f32(
    const float* __restrict__ src,
    const int* __restrict__ idx,
    unsigned int* __restrict__ max_bits,
    int n_items,
    int k_rows,
    int c_dim
) {
    float m_loc = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_items; i += gridDim.x * blockDim.x) {
        int r = idx[i];
        if (r >= 0 && r < k_rows) {
            long long p = (long long)i * c_dim;
            for (int c = 0; c < c_dim; ++c) {
                float v = fabsf(src[p + c]);
                if (dd_isfinite_f32(v)) m_loc = fmaxf(m_loc, v);
            }
        }
    }
#ifdef __CUDACC__
    for (int offset = 16; offset > 0; offset >>= 1) {
        m_loc = fmaxf(m_loc, __shfl_down_sync(0xffffffffu, m_loc, offset));
    }
    if ((threadIdx.x & 31) == 0 && m_loc > 0.0f) {
        dd_atomic_max_u32(max_bits, dd_f2u(m_loc));
    }
#else
    if (m_loc > 0.0f) dd_atomic_max_u32(max_bits, dd_f2u(m_loc));
#endif
}

extern "C" __global__ void q64_scatter_accum_f32(
    const float* __restrict__ src,
    const int* __restrict__ idx,
    const unsigned int* __restrict__ max_bits,
    unsigned int* __restrict__ lo_hi,
    int n_items,
    int k_rows,
    int c_dim
) {
    unsigned int mb = max_bits[0];
    if (mb == 0u) return;
    float s1_f, s2_f;
    q64_shifts_cu(mb, s1_f, s2_f);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_items; i += gridDim.x * blockDim.x) {
        int r = idx[i];
        if (r < 0 || r >= k_rows) continue;
        long long p_in = (long long)i * c_dim;
        long long p_out = (long long)r * c_dim;
        for (int c = 0; c < c_dim; ++c) {
            q64_atomic_add_scalar_cu(lo_hi, p_out + c, src[p_in + c], s1_f, s2_f);
        }
    }
}

extern "C" __global__ void q64_finalize_f32(
    const unsigned int* __restrict__ lo_hi,
    const unsigned int* __restrict__ max_bits,
    float* __restrict__ dst,
    int n_scalars,
    int add_into
) {
    unsigned int mb = max_bits[0];
    if (mb == 0u) {
        if (add_into == 0) {
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_scalars; i += gridDim.x * blockDim.x) {
                dst[i] = 0.0f;
            }
        }
        return;
    }
    float inv_s1, inv_s2;
    q64_inv_shifts_cu(mb, inv_s1, inv_s2);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_scalars; i += gridDim.x * blockDim.x) {
        unsigned long long lo = (unsigned long long)lo_hi[(long long)i * 2LL + 0LL];
        unsigned long long hi = (unsigned long long)lo_hi[(long long)i * 2LL + 1LL];
        long long q_sum = (long long)((hi << 32) | lo);
        float val = ((float)q_sum * inv_s1) * inv_s2;
        if (add_into != 0) dst[i] += val;
        else dst[i] = val;
    }
}

__device__ inline dd_f3 dd_load_act_cu(const float* d_fd, int idx) {
    if (idx < 0) return make_ddf3(0.0f, 0.0f, 0.0f);
    long long p = (long long)idx * 3LL;
    return make_ddf3(d_fd[p + 0], d_fd[p + 1], d_fd[p + 2]);
}

__device__ inline float dd_det3_cu(dd_f3 r0, dd_f3 r1, dd_f3 r2, float s_d) {
    return s_d * ddf3_dot(r0, ddf3_cross(r1, r2));
}

extern "C" __global__ void dd_sparse_row_fwd_3d(
    const float* __restrict__ d_fd,
    const int* __restrict__ idx13,
    const float* __restrict__ m2,
    const float* __restrict__ m4,
    const float* __restrict__ mp,
    const float* __restrict__ mm,
    const float* __restrict__ scales9,
    float* __restrict__ det2_out,
    float* __restrict__ det4_out,
    float* __restrict__ detp_out,
    float* __restrict__ detm_out,
    float* __restrict__ sm_blocks,
    int k_sten,
    int flags,
    double inv12_0_d,
    double inv12_1_d,
    double inv12_2_d,
    double s_d_d
) {
#ifdef __CUDACC__
    __shared__ float smem[8];
#else
    __shared__ float smem[256];
#endif
    int blk = blockIdx.x;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int n_blocks = (k_sten + 255) / 256;
    if (blk >= n_blocks || bdim > 256) return;

    bool inc4 = (flags & 1) != 0;
    bool inc_cell = (flags & 2) != 0;
    float inv12[3] = {(float)inv12_0_d, (float)inv12_1_d, (float)inv12_2_d};
    float s_d = (float)s_d_d;
    int start = blk * 256;
    int end = start + 256 < k_sten ? start + 256 : k_sten;
    float sm_loc = 0.0f;

    for (int s = start + tid; s < end; s += bdim) {
        const int* idp = idx13 + (long long)s * 13LL;
        const float* scp = scales9 + (long long)s * 9LL;
        const float* m2p = m2 + (long long)s * 9LL;
        const float* m4p = m4 + (long long)s * 9LL;
        const float* mpp = mp + (long long)s * 9LL;
        const float* mmp = mm + (long long)s * 9LL;

        dd_f3 dc = dd_load_act_cu(d_fd, idp[12]);
        dd_f3 r2[3], r4[3], rp[3], rm[3];
        for (int ax = 0; ax < 3; ++ax) {
            dd_f3 hi1 = dd_load_act_cu(d_fd, idp[ax]);
            dd_f3 lo1 = dd_load_act_cu(d_fd, idp[3 + ax]);
            dd_f3 fd = ddf3_sub(hi1, dc);
            dd_f3 bd = ddf3_sub(dc, lo1);
            dd_f3 lap = ddf3_sub(fd, bd);
            sm_loc += ddf3_dot(fd, fd) + ddf3_dot(bd, bd) + 0.5f * ddf3_dot(lap, lap);

            dd_f3 b2 = make_ddf3(m2p[ax * 3 + 0], m2p[ax * 3 + 1], m2p[ax * 3 + 2]);
            r2[ax] = ddf3_add(b2, ddf3_scale(ddf3_sub(hi1, lo1), scp[ax]));
            if (inc4) {
                dd_f3 hi2 = dd_load_act_cu(d_fd, idp[6 + ax]);
                dd_f3 lo2 = dd_load_act_cu(d_fd, idp[9 + ax]);
                dd_f3 b4 = make_ddf3(m4p[ax * 3 + 0], m4p[ax * 3 + 1], m4p[ax * 3 + 2]);
                dd_f3 st4 = ddf3_add(ddf3_sub(lo2, hi2), ddf3_scale(ddf3_sub(hi1, lo1), 8.0f));
                r4[ax] = ddf3_add(b4, ddf3_scale(st4, inv12[ax]));
            }
            if (inc_cell) {
                dd_f3 bp = make_ddf3(mpp[ax * 3 + 0], mpp[ax * 3 + 1], mpp[ax * 3 + 2]);
                dd_f3 bm = make_ddf3(mmp[ax * 3 + 0], mmp[ax * 3 + 1], mmp[ax * 3 + 2]);
                rp[ax] = ddf3_add(bp, ddf3_scale(fd, scp[3 + ax]));
                rm[ax] = ddf3_add(bm, ddf3_scale(bd, scp[6 + ax]));
            }
        }
        float d2 = dd_det3_cu(r2[0], r2[1], r2[2], s_d);
        det2_out[s] = d2;
        det4_out[s] = inc4 ? dd_det3_cu(r4[0], r4[1], r4[2], s_d) : d2;
        if (inc_cell) {
            detp_out[s] = dd_det3_cu(rp[0], rp[1], rp[2], s_d);
            detm_out[s] = dd_det3_cu(rm[0], rm[1], rm[2], s_d);
        }
    }

#ifdef __CUDACC__
    int lane = tid & 31;
    int wid = tid >> 5;
    int n_warps = (bdim + 31) >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        sm_loc += __shfl_down_sync(0xffffffffu, sm_loc, offset);
    }
    if (lane == 0 && wid < 8) smem[wid] = sm_loc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < n_warps; ++w) tot += smem[w];
        sm_blocks[blk] = tot;
    }
    __syncthreads();
#else
    smem[tid] = sm_loc;
    __syncthreads();
    for (int stride = bdim >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    if (tid == 0) sm_blocks[blk] = smem[0];
    __syncthreads();
#endif
}

extern "C" __global__ void dd_sparse_row_bwd_q64_3d(
    const float* __restrict__ d_fd,
    const int* __restrict__ idx13,
    const float* __restrict__ m2,
    const float* __restrict__ m4,
    const float* __restrict__ mp,
    const float* __restrict__ mm,
    const float* __restrict__ scales9,
    const float* __restrict__ g_det2,
    const float* __restrict__ g_det4,
    const float* __restrict__ g_detp,
    const float* __restrict__ g_detm,
    const float* __restrict__ g_sm_ptr,
    unsigned int* __restrict__ max_bits,
    const unsigned int* __restrict__ max_bits_ro,
    unsigned int* __restrict__ lo_hi,
    int k_sten,
    int flags,
    int mode,
    double inv12_0_d,
    double inv12_1_d,
    double inv12_2_d,
    double s_d_d
) {
    bool inc4 = (flags & 1) != 0;
    bool inc_cell = (flags & 2) != 0;
    unsigned int mb = (mode == 1) ? max_bits_ro[0] : 0u;
    if (mode == 1 && mb == 0u) return;

    float inv12[3] = {(float)inv12_0_d, (float)inv12_1_d, (float)inv12_2_d};
    float s_d = (float)s_d_d;
    float gsm = g_sm_ptr[0];
    float s1_f = 1.0f, s2_f = 1.0f;
    if (mode == 1) q64_shifts_cu(mb, s1_f, s2_f);

    float m_loc = 0.0f;
    for (int s = blockIdx.x * blockDim.x + threadIdx.x; s < k_sten; s += gridDim.x * blockDim.x) {
        const int* idp = idx13 + (long long)s * 13LL;
        const float* scp = scales9 + (long long)s * 9LL;
        const float* m2p = m2 + (long long)s * 9LL;
        const float* m4p = m4 + (long long)s * 9LL;
        const float* mpp = mp + (long long)s * 9LL;
        const float* mmp = mm + (long long)s * 9LL;

        dd_f3 dc = dd_load_act_cu(d_fd, idp[12]);
        dd_f3 r2[3], r4[3], rp[3], rm[3], g_sm_hi[3], g_sm_lo[3];
        for (int ax = 0; ax < 3; ++ax) {
            dd_f3 hi1 = dd_load_act_cu(d_fd, idp[ax]);
            dd_f3 lo1 = dd_load_act_cu(d_fd, idp[3 + ax]);
            dd_f3 fd = ddf3_sub(hi1, dc);
            dd_f3 bd = ddf3_sub(dc, lo1);
            dd_f3 lap = ddf3_sub(fd, bd);
            g_sm_hi[ax] = ddf3_scale(ddf3_add(ddf3_scale(fd, 2.0f), lap), gsm);
            g_sm_lo[ax] = ddf3_scale(ddf3_add(ddf3_scale(bd, -2.0f), lap), gsm);

            dd_f3 b2 = make_ddf3(m2p[ax * 3 + 0], m2p[ax * 3 + 1], m2p[ax * 3 + 2]);
            r2[ax] = ddf3_add(b2, ddf3_scale(ddf3_sub(hi1, lo1), scp[ax]));
            if (inc4) {
                dd_f3 hi2 = dd_load_act_cu(d_fd, idp[6 + ax]);
                dd_f3 lo2 = dd_load_act_cu(d_fd, idp[9 + ax]);
                dd_f3 b4 = make_ddf3(m4p[ax * 3 + 0], m4p[ax * 3 + 1], m4p[ax * 3 + 2]);
                dd_f3 st4 = ddf3_add(ddf3_sub(lo2, hi2), ddf3_scale(ddf3_sub(hi1, lo1), 8.0f));
                r4[ax] = ddf3_add(b4, ddf3_scale(st4, inv12[ax]));
            }
            if (inc_cell) {
                dd_f3 bp = make_ddf3(mpp[ax * 3 + 0], mpp[ax * 3 + 1], mpp[ax * 3 + 2]);
                dd_f3 bm = make_ddf3(mmp[ax * 3 + 0], mmp[ax * 3 + 1], mmp[ax * 3 + 2]);
                rp[ax] = ddf3_add(bp, ddf3_scale(fd, scp[3 + ax]));
                rm[ax] = ddf3_add(bm, ddf3_scale(bd, scp[6 + ax]));
            }
        }

        float gd2 = (g_det2[s] + (inc4 ? 0.0f : g_det4[s])) * s_d;
        dd_f3 c2[3] = {ddf3_scale(ddf3_cross(r2[1], r2[2]), gd2), ddf3_scale(ddf3_cross(r2[2], r2[0]), gd2), ddf3_scale(ddf3_cross(r2[0], r2[1]), gd2)};
        dd_f3 c4[3] = {make_ddf3(0, 0, 0), make_ddf3(0, 0, 0), make_ddf3(0, 0, 0)};
        if (inc4) {
            float gd4 = g_det4[s] * s_d;
            c4[0] = ddf3_scale(ddf3_cross(r4[1], r4[2]), gd4);
            c4[1] = ddf3_scale(ddf3_cross(r4[2], r4[0]), gd4);
            c4[2] = ddf3_scale(ddf3_cross(r4[0], r4[1]), gd4);
        }
        dd_f3 cp[3] = {make_ddf3(0, 0, 0), make_ddf3(0, 0, 0), make_ddf3(0, 0, 0)};
        dd_f3 cm[3] = {make_ddf3(0, 0, 0), make_ddf3(0, 0, 0), make_ddf3(0, 0, 0)};
        if (inc_cell) {
            float gdp = g_detp[s] * s_d;
            float gdm = g_detm[s] * s_d;
            cp[0] = ddf3_scale(ddf3_cross(rp[1], rp[2]), gdp);
            cp[1] = ddf3_scale(ddf3_cross(rp[2], rp[0]), gdp);
            cp[2] = ddf3_scale(ddf3_cross(rp[0], rp[1]), gdp);
            cm[0] = ddf3_scale(ddf3_cross(rm[1], rm[2]), gdm);
            cm[1] = ddf3_scale(ddf3_cross(rm[2], rm[0]), gdm);
            cm[2] = ddf3_scale(ddf3_cross(rm[0], rm[1]), gdm);
        }

        dd_f3 g_hi1[3], g_lo1[3], g_hi2[3], g_lo2[3];
        dd_f3 g_dc = make_ddf3(0, 0, 0);
        for (int ax = 0; ax < 3; ++ax) {
            dd_f3 u2 = ddf3_scale(c2[ax], scp[ax]);
            dd_f3 gh = ddf3_add(g_sm_hi[ax], u2);
            dd_f3 gl = ddf3_sub(g_sm_lo[ax], u2);
            g_dc = ddf3_sub(g_dc, ddf3_add(g_sm_hi[ax], g_sm_lo[ax]));
            if (inc4) {
                dd_f3 u4 = ddf3_scale(c4[ax], inv12[ax]);
                gh = ddf3_add(gh, ddf3_scale(u4, 8.0f));
                gl = ddf3_sub(gl, ddf3_scale(u4, 8.0f));
                g_hi2[ax] = ddf3_scale(u4, -1.0f);
                g_lo2[ax] = u4;
            }
            if (inc_cell) {
                dd_f3 up = ddf3_scale(cp[ax], scp[3 + ax]);
                dd_f3 um = ddf3_scale(cm[ax], scp[6 + ax]);
                gh = ddf3_add(gh, up);
                gl = ddf3_sub(gl, um);
                g_dc = ddf3_add(g_dc, ddf3_sub(um, up));
            }
            g_hi1[ax] = gh;
            g_lo1[ax] = gl;
        }

        if (mode == 0) {
            for (int ax = 0; ax < 3; ++ax) {
                if (idp[ax] >= 0) m_loc = fmaxf(m_loc, fmaxf(fabsf(g_hi1[ax].x), fmaxf(fabsf(g_hi1[ax].y), fabsf(g_hi1[ax].z))));
                if (idp[3 + ax] >= 0) m_loc = fmaxf(m_loc, fmaxf(fabsf(g_lo1[ax].x), fmaxf(fabsf(g_lo1[ax].y), fabsf(g_lo1[ax].z))));
                if (inc4) {
                    if (idp[6 + ax] >= 0) m_loc = fmaxf(m_loc, fmaxf(fabsf(g_hi2[ax].x), fmaxf(fabsf(g_hi2[ax].y), fabsf(g_hi2[ax].z))));
                    if (idp[9 + ax] >= 0) m_loc = fmaxf(m_loc, fmaxf(fabsf(g_lo2[ax].x), fmaxf(fabsf(g_lo2[ax].y), fabsf(g_lo2[ax].z))));
                }
            }
            if (idp[12] >= 0) m_loc = fmaxf(m_loc, fmaxf(fabsf(g_dc.x), fmaxf(fabsf(g_dc.y), fabsf(g_dc.z))));
        } else {
            for (int ax = 0; ax < 3; ++ax) {
                if (idp[ax] >= 0) q64_atomic_add_vec3_cu(lo_hi, idp[ax], g_hi1[ax], s1_f, s2_f);
                if (idp[3 + ax] >= 0) q64_atomic_add_vec3_cu(lo_hi, idp[3 + ax], g_lo1[ax], s1_f, s2_f);
                if (inc4) {
                    if (idp[6 + ax] >= 0) q64_atomic_add_vec3_cu(lo_hi, idp[6 + ax], g_hi2[ax], s1_f, s2_f);
                    if (idp[9 + ax] >= 0) q64_atomic_add_vec3_cu(lo_hi, idp[9 + ax], g_lo2[ax], s1_f, s2_f);
                }
            }
            if (idp[12] >= 0) q64_atomic_add_vec3_cu(lo_hi, idp[12], g_dc, s1_f, s2_f);
        }
    }
    if (mode == 0) {
#ifdef __CUDACC__
        for (int offset = 16; offset > 0; offset >>= 1) {
            m_loc = fmaxf(m_loc, __shfl_down_sync(0xffffffffu, m_loc, offset));
        }
        if ((threadIdx.x & 31) == 0 && m_loc > 0.0f) dd_atomic_max_u32(max_bits, dd_f2u(m_loc));
#else
        if (m_loc > 0.0f) dd_atomic_max_u32(max_bits, dd_f2u(m_loc));
#endif
    }
}

extern "C" __global__ void dd_chord_mov_fwd_3d(
    const float* __restrict__ u_self0,
    const float* __restrict__ d_self,
    const int* __restrict__ mov_act_idx,
    const float* __restrict__ x_mov,
    const float* __restrict__ u_other_flat,
    const int* __restrict__ lut_act,
    const float* __restrict__ d_other,
    const int* __restrict__ mov_batch,
    const float* __restrict__ a_to_vox,
    const float* __restrict__ b_to_vox,
    const float* __restrict__ err_mat,
    float* __restrict__ out_norm,
    int m_mov,
    int nz,
    int ny,
    int nx,
    int k_other
) {
    float max_z = (float)(nz - 1 > 0 ? nz - 1 : 0);
    float max_y = (float)(ny - 1 > 0 ? ny - 1 : 0);
    float max_x = (float)(nx - 1 > 0 ? nx - 1 : 0);
    long long sz = (long long)ny * nx;
    long long sy = (long long)nx;

    for (int m = blockIdx.x * blockDim.x + threadIdx.x; m < m_mov; m += gridDim.x * blockDim.x) {
        int a_s = mov_act_idx[m];
        long long m3 = (long long)m * 3LL;
        long long as3 = (long long)a_s * 3LL;
        float us0 = u_self0[m3 + 0] + d_self[as3 + 0];
        float us1 = u_self0[m3 + 1] + d_self[as3 + 1];
        float us2 = u_self0[m3 + 2] + d_self[as3 + 2];

        float px = x_mov[m3 + 0] + us0;
        float py = x_mov[m3 + 1] + us1;
        float pz = x_mov[m3 + 2] + us2;

        float vvz = px * a_to_vox[0] + py * a_to_vox[3] + pz * a_to_vox[6] + b_to_vox[0];
        float vvy = px * a_to_vox[1] + py * a_to_vox[4] + pz * a_to_vox[7] + b_to_vox[1];
        float vvx = px * a_to_vox[2] + py * a_to_vox[5] + pz * a_to_vox[8] + b_to_vox[2];

        if (vvz < 0.0f || vvz > max_z || vvy < 0.0f || vvy > max_y || vvx < 0.0f || vvx > max_x) {
            out_norm[m] = 0.0f;
            continue;
        }
        int iz0 = dd_clamp_i((int)floorf(vvz), 0, nz - 2 > 0 ? nz - 2 : 0);
        int iy0 = dd_clamp_i((int)floorf(vvy), 0, ny - 2 > 0 ? ny - 2 : 0);
        int ix0 = dd_clamp_i((int)floorf(vvx), 0, nx - 2 > 0 ? nx - 2 : 0);
        int iz1 = iz0 + 1 < (nz - 1 > 0 ? nz - 1 : 0) ? iz0 + 1 : (nz - 1 > 0 ? nz - 1 : 0);
        int iy1 = iy0 + 1 < (ny - 1 > 0 ? ny - 1 : 0) ? iy0 + 1 : (ny - 1 > 0 ? ny - 1 : 0);
        int ix1 = ix0 + 1 < (nx - 1 > 0 ? nx - 1 : 0) ? ix0 + 1 : (nx - 1 > 0 ? nx - 1 : 0);
        float tz = vvz - (float)iz0, ty = vvy - (float)iy0, tx = vvx - (float)ix0;
        float omz = 1.0f - tz, omy = 1.0f - ty, omx = 1.0f - tx;

        long long b_off = (long long)mov_batch[m] * nz * sz;
        long long c_idx[8] = {
            b_off + iz0 * sz + iy0 * sy + ix0,
            b_off + iz0 * sz + iy0 * sy + ix1,
            b_off + iz0 * sz + iy1 * sy + ix0,
            b_off + iz0 * sz + iy1 * sy + ix1,
            b_off + iz1 * sz + iy0 * sy + ix0,
            b_off + iz1 * sz + iy0 * sy + ix1,
            b_off + iz1 * sz + iy1 * sy + ix0,
            b_off + iz1 * sz + iy1 * sy + ix1
        };
        float w_c[8] = {
            omz * omy * omx, omz * omy * tx, omz * ty * omx, omz * ty * tx,
            tz * omy * omx,  tz * omy * tx,  tz * ty * omx,  tz * ty * tx
        };
        dd_f3 uo = make_ddf3(0, 0, 0);
        for (int c = 0; c < 8; ++c) {
            long long ci = c_idx[c];
            dd_f3 val = make_ddf3(u_other_flat[ci * 3LL + 0], u_other_flat[ci * 3LL + 1], u_other_flat[ci * 3LL + 2]);
            if (k_other > 0) {
                int ai = lut_act[ci];
                if (ai >= 0 && ai < k_other) {
                    val = ddf3_add(val, make_ddf3(d_other[(long long)ai * 3LL + 0], d_other[(long long)ai * 3LL + 1], d_other[(long long)ai * 3LL + 2]));
                }
            }
            uo = ddf3_add(uo, ddf3_scale(val, w_c[c]));
        }
        float sx_sum = us0 + uo.x, sy_sum = us1 + uo.y, sz_sum = us2 + uo.z;
        float r0 = sx_sum * err_mat[0] + sy_sum * err_mat[3] + sz_sum * err_mat[6];
        float r1 = sx_sum * err_mat[1] + sy_sum * err_mat[4] + sz_sum * err_mat[7];
        float r2 = sx_sum * err_mat[2] + sy_sum * err_mat[5] + sz_sum * err_mat[8];
        out_norm[m] = sqrtf(r0 * r0 + r1 * r1 + r2 * r2 + 1e-12f) - 1e-6f;
    }
}

extern "C" __global__ void dd_chord_mov_bwd_q64_3d(
    const float* __restrict__ u_self0,
    const float* __restrict__ d_self,
    const int* __restrict__ mov_act_idx,
    const float* __restrict__ x_mov,
    const float* __restrict__ u_other_flat,
    const int* __restrict__ lut_act,
    const float* __restrict__ d_other,
    const int* __restrict__ mov_batch,
    const float* __restrict__ a_to_vox,
    const float* __restrict__ b_to_vox,
    const float* __restrict__ err_mat,
    const float* __restrict__ grad_out,
    float* __restrict__ grad_self,
    unsigned int* __restrict__ max_bits,
    const unsigned int* __restrict__ max_bits_ro,
    unsigned int* __restrict__ lo_hi,
    int m_mov,
    int nz,
    int ny,
    int nx,
    int k_other,
    int flags,
    int mode
) {
    bool need_self = (flags & 1) != 0;
    bool need_other = (flags & 2) != 0;
    unsigned int mb = (mode == 1) ? max_bits_ro[0] : 0u;
    if (mode == 1 && (!need_other || mb == 0u)) return;

    float s1_f = 1.0f, s2_f = 1.0f;
    if (mode == 1) q64_shifts_cu(mb, s1_f, s2_f);

    float max_z = (float)(nz - 1 > 0 ? nz - 1 : 0);
    float max_y = (float)(ny - 1 > 0 ? ny - 1 : 0);
    float max_x = (float)(nx - 1 > 0 ? nx - 1 : 0);
    long long sz = (long long)ny * nx;
    long long sy = (long long)nx;
    float m_loc = 0.0f;

    for (int m = blockIdx.x * blockDim.x + threadIdx.x; m < m_mov; m += gridDim.x * blockDim.x) {
        float go = grad_out[m];
        if (go == 0.0f) continue;
        int a_s = mov_act_idx[m];
        long long m3 = (long long)m * 3LL;
        long long as3 = (long long)a_s * 3LL;
        float us0 = u_self0[m3 + 0] + d_self[as3 + 0];
        float us1 = u_self0[m3 + 1] + d_self[as3 + 1];
        float us2 = u_self0[m3 + 2] + d_self[as3 + 2];

        float px = x_mov[m3 + 0] + us0;
        float py = x_mov[m3 + 1] + us1;
        float pz = x_mov[m3 + 2] + us2;

        float vvz = px * a_to_vox[0] + py * a_to_vox[3] + pz * a_to_vox[6] + b_to_vox[0];
        float vvy = px * a_to_vox[1] + py * a_to_vox[4] + pz * a_to_vox[7] + b_to_vox[1];
        float vvx = px * a_to_vox[2] + py * a_to_vox[5] + pz * a_to_vox[8] + b_to_vox[2];

        if (vvz < 0.0f || vvz > max_z || vvy < 0.0f || vvy > max_y || vvx < 0.0f || vvx > max_x) continue;

        int iz0 = dd_clamp_i((int)floorf(vvz), 0, nz - 2 > 0 ? nz - 2 : 0);
        int iy0 = dd_clamp_i((int)floorf(vvy), 0, ny - 2 > 0 ? ny - 2 : 0);
        int ix0 = dd_clamp_i((int)floorf(vvx), 0, nx - 2 > 0 ? nx - 2 : 0);
        int iz1 = iz0 + 1 < (nz - 1 > 0 ? nz - 1 : 0) ? iz0 + 1 : (nz - 1 > 0 ? nz - 1 : 0);
        int iy1 = iy0 + 1 < (ny - 1 > 0 ? ny - 1 : 0) ? iy0 + 1 : (ny - 1 > 0 ? ny - 1 : 0);
        int ix1 = ix0 + 1 < (nx - 1 > 0 ? nx - 1 : 0) ? ix0 + 1 : (nx - 1 > 0 ? nx - 1 : 0);
        float tz = vvz - (float)iz0, ty = vvy - (float)iy0, tx = vvx - (float)ix0;
        float omz = 1.0f - tz, omy = 1.0f - ty, omx = 1.0f - tx;

        long long b_off = (long long)mov_batch[m] * nz * sz;
        long long c_idx[8] = {
            b_off + iz0 * sz + iy0 * sy + ix0,
            b_off + iz0 * sz + iy0 * sy + ix1,
            b_off + iz0 * sz + iy1 * sy + ix0,
            b_off + iz0 * sz + iy1 * sy + ix1,
            b_off + iz1 * sz + iy0 * sy + ix0,
            b_off + iz1 * sz + iy0 * sy + ix1,
            b_off + iz1 * sz + iy1 * sy + ix0,
            b_off + iz1 * sz + iy1 * sy + ix1
        };
        float w_c[8] = {
            omz * omy * omx, omz * omy * tx, omz * ty * omx, omz * ty * tx,
            tz * omy * omx,  tz * omy * tx,  tz * ty * omx,  tz * ty * tx
        };
        dd_f3 val[8];
        int a_o[8];
        for (int c = 0; c < 8; ++c) {
            long long ci = c_idx[c];
            val[c] = make_ddf3(u_other_flat[ci * 3LL + 0], u_other_flat[ci * 3LL + 1], u_other_flat[ci * 3LL + 2]);
            int ai = (k_other > 0) ? lut_act[ci] : -1;
            a_o[c] = ai;
            if (ai >= 0 && ai < k_other) {
                val[c] = ddf3_add(val[c], make_ddf3(d_other[(long long)ai * 3LL + 0], d_other[(long long)ai * 3LL + 1], d_other[(long long)ai * 3LL + 2]));
            }
        }
        dd_f3 v00 = ddf3_add(ddf3_scale(val[0], omx), ddf3_scale(val[1], tx));
        dd_f3 v01 = ddf3_add(ddf3_scale(val[2], omx), ddf3_scale(val[3], tx));
        dd_f3 v10 = ddf3_add(ddf3_scale(val[4], omx), ddf3_scale(val[5], tx));
        dd_f3 v11 = ddf3_add(ddf3_scale(val[6], omx), ddf3_scale(val[7], tx));
        dd_f3 v0 = ddf3_add(ddf3_scale(v00, omy), ddf3_scale(v01, ty));
        dd_f3 v1 = ddf3_add(ddf3_scale(v10, omy), ddf3_scale(v11, ty));
        dd_f3 uo = ddf3_add(ddf3_scale(v0, omz), ddf3_scale(v1, tz));

        float sx_sum = us0 + uo.x, sy_sum = us1 + uo.y, sz_sum = us2 + uo.z;
        float r0 = sx_sum * err_mat[0] + sy_sum * err_mat[3] + sz_sum * err_mat[6];
        float r1 = sx_sum * err_mat[1] + sy_sum * err_mat[4] + sz_sum * err_mat[7];
        float r2 = sx_sum * err_mat[2] + sy_sum * err_mat[5] + sz_sum * err_mat[8];
        float inv_n = go / sqrtf(r0 * r0 + r1 * r1 + r2 * r2 + 1e-12f);
        float gr0 = r0 * inv_n, gr1 = r1 * inv_n, gr2 = r2 * inv_n;

        dd_f3 g_sum = make_ddf3(
            gr0 * err_mat[0] + gr1 * err_mat[1] + gr2 * err_mat[2],
            gr0 * err_mat[3] + gr1 * err_mat[4] + gr2 * err_mat[5],
            gr0 * err_mat[6] + gr1 * err_mat[7] + gr2 * err_mat[8]
        );

        if (mode == 0 && need_self) {
            dd_f3 du_dvz = (nz > 1) ? ddf3_sub(v1, v0) : make_ddf3(0, 0, 0);
            dd_f3 du_dvy = (ny > 1) ? ddf3_add(ddf3_scale(ddf3_sub(v01, v00), omz), ddf3_scale(ddf3_sub(v11, v10), tz)) : make_ddf3(0, 0, 0);
            dd_f3 dx0 = ddf3_add(ddf3_scale(ddf3_sub(val[1], val[0]), omy), ddf3_scale(ddf3_sub(val[3], val[2]), ty));
            dd_f3 dx1 = ddf3_add(ddf3_scale(ddf3_sub(val[5], val[4]), omy), ddf3_scale(ddf3_sub(val[7], val[6]), ty));
            dd_f3 du_dvx = (nx > 1) ? ddf3_add(ddf3_scale(dx0, omz), ddf3_scale(dx1, tz)) : make_ddf3(0, 0, 0);
            float gvz = ddf3_dot(du_dvz, g_sum);
            float gvy = ddf3_dot(du_dvy, g_sum);
            float gvx = ddf3_dot(du_dvx, g_sum);
            grad_self[as3 + 0] = g_sum.x + gvz * a_to_vox[0] + gvy * a_to_vox[1] + gvx * a_to_vox[2];
            grad_self[as3 + 1] = g_sum.y + gvz * a_to_vox[3] + gvy * a_to_vox[4] + gvx * a_to_vox[5];
            grad_self[as3 + 2] = g_sum.z + gvz * a_to_vox[6] + gvy * a_to_vox[7] + gvx * a_to_vox[8];
        }
        if (need_other) {
            if (mode == 0) {
                for (int c = 0; c < 8; ++c) {
                    if (a_o[c] >= 0 && a_o[c] < k_other) {
                        dd_f3 gc = ddf3_scale(g_sum, w_c[c]);
                        m_loc = fmaxf(m_loc, fmaxf(fabsf(gc.x), fmaxf(fabsf(gc.y), fabsf(gc.z))));
                    }
                }
            } else {
                for (int c = 0; c < 8; ++c) {
                    if (a_o[c] >= 0 && a_o[c] < k_other) {
                        q64_atomic_add_vec3_cu(lo_hi, a_o[c], ddf3_scale(g_sum, w_c[c]), s1_f, s2_f);
                    }
                }
            }
        }
    }
    if (mode == 0 && need_other) {
#ifdef __CUDACC__
        for (int offset = 16; offset > 0; offset >>= 1) {
            m_loc = fmaxf(m_loc, __shfl_down_sync(0xffffffffu, m_loc, offset));
        }
        if ((threadIdx.x & 31) == 0 && m_loc > 0.0f) dd_atomic_max_u32(max_bits, dd_f2u(m_loc));
#else
        if (m_loc > 0.0f) dd_atomic_max_u32(max_bits, dd_f2u(m_loc));
#endif
    }
}
"""

# --- syntx r2_3d library: q64 helpers + the dd_chord_sa_* / dd_hinge_* kernels (verbatim) ---
_MSL_R2_3D = """
#include <metal_stdlib>
using namespace metal;

inline void r2_q64_shifts(uint mb, thread float& s1_f, thread float& s2_f) {
    int biased_exp = int((mb >> 23) & 0xFFu);
    int exp_m = (biased_exp == 0) ? -125 : (biased_exp - 126);
    int shift = 38 - exp_m;
    int s1 = clamp(shift, -120, 120);
    int s2 = clamp(shift - s1, -120, 120);
    s1_f = as_type<float>(uint(s1 + 127) << 23);
    s2_f = as_type<float>(uint(s2 + 127) << 23);
}

inline void r2_q64_add_scalar(device atomic_uint* lo_hi, long scalar_idx, float val, float s1_f, float s2_f) {
    if (val == 0.0f || !isfinite(val)) return;
    long q = long(rint((val * s1_f) * s2_f));
    ulong uq = ulong(q);
    if (uq == 0ul) return;
    uint lo_p = uint(uq & 0xFFFFFFFFul);
    uint hi_p = uint(uq >> 32);
    long base = scalar_idx * 2L;
    uint old_lo = atomic_fetch_add_explicit(lo_hi + base, lo_p, memory_order_relaxed);
    uint carry = ((old_lo + lo_p) < old_lo) ? 1u : 0u;
    uint hi_add = hi_p + carry;
    if (hi_add != 0u) {
        atomic_fetch_add_explicit(lo_hi + base + 1L, hi_add, memory_order_relaxed);
    }
}

kernel void dd_chord_sa_fwd_3d(
    device const float* d_other [[buffer(0)]],
    device const float* base_sum [[buffer(1)]],
    device const float* in_sa [[buffer(2)]],
    device const int* a_sa [[buffer(3)]],
    device const float* w_sa [[buffer(4)]],
    constant float* err_mat [[buffer(5)]],
    device float* out_norm [[buffer(6)]],
    device float* out_ds [[buffer(7)]],
    constant int4& dims [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    int n_sa = dims.x;
    int k_other = dims.y;
    int save_ds = dims.z;
    if (int(gid) >= n_sa) return;
    int q = int(gid);

    float dux = 0.0f, duy = 0.0f, duz = 0.0f;
    if (k_other > 0) {
        device const int* ap = a_sa + long(q) * 8L;
        device const float* wp = w_sa + long(q) * 8L;
        for (int c = 0; c < 8; ++c) {
            int ai = ap[c];
            if (ai >= 0 && ai < k_other) {
                float w = wp[c];
                long o3 = long(ai) * 3L;
                dux += w * d_other[o3 + 0];
                duy += w * d_other[o3 + 1];
                duz += w * d_other[o3 + 2];
            }
        }
    }
    long q3 = long(q) * 3L;
    float sx = base_sum[q3 + 0] + dux;
    float sy = base_sum[q3 + 1] + duy;
    float sz = base_sum[q3 + 2] + duz;

    float r0 = sx * err_mat[0] + sy * err_mat[3] + sz * err_mat[6];
    float r1 = sx * err_mat[1] + sy * err_mat[4] + sz * err_mat[7];
    float r2 = sx * err_mat[2] + sy * err_mat[5] + sz * err_mat[8];
    float nrm = sqrt(r0 * r0 + r1 * r1 + r2 * r2 + 1e-12f);
    float inv_m = in_sa[q];
    out_norm[q] = (nrm - 1e-6f) * inv_m;
    if (save_ds != 0) {
        float sc = inv_m / nrm;
        float gr0 = r0 * sc, gr1 = r1 * sc, gr2 = r2 * sc;
        out_ds[q3 + 0] = gr0 * err_mat[0] + gr1 * err_mat[1] + gr2 * err_mat[2];
        out_ds[q3 + 1] = gr0 * err_mat[3] + gr1 * err_mat[4] + gr2 * err_mat[5];
        out_ds[q3 + 2] = gr0 * err_mat[6] + gr1 * err_mat[7] + gr2 * err_mat[8];
    }
}

kernel void dd_chord_sa_bwd_q64_3d(
    device const float* grad_out [[buffer(0)]],
    device const float* ds_saved [[buffer(1)]],
    device const int* a_sa [[buffer(2)]],
    device const float* w_sa [[buffer(3)]],
    device atomic_uint* max_bits [[buffer(4)]],
    device const uint* max_bits_ro [[buffer(5)]],
    device atomic_uint* lo_hi [[buffer(6)]],
    constant int4& dims [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    int n_sa = dims.x;
    int k_other = dims.y;
    int mode = dims.z;
    int q = int(gid);

    float s1_f = 0.0f, s2_f = 0.0f;
    if (mode == 1) {
        uint mb = max_bits_ro[0];
        if (mb == 0u) return;
        r2_q64_shifts(mb, s1_f, s2_f);
    }

    float m_loc = 0.0f;
    if (q < n_sa && k_other > 0) {
        float go = grad_out[q];
        if (go != 0.0f) {
            long q3 = long(q) * 3L;
            float gx = go * ds_saved[q3 + 0];
            float gy = go * ds_saved[q3 + 1];
            float gz = go * ds_saved[q3 + 2];
            device const int* ap = a_sa + long(q) * 8L;
            device const float* wp = w_sa + long(q) * 8L;
            if (mode == 0) {
                float gm = max(abs(gx), max(abs(gy), abs(gz)));
                for (int c = 0; c < 8; ++c) {
                    int ai = ap[c];
                    if (ai >= 0 && ai < k_other) {
                        m_loc = max(m_loc, gm * abs(wp[c]));
                    }
                }
            } else {
                for (int c = 0; c < 8; ++c) {
                    int ai = ap[c];
                    if (ai >= 0 && ai < k_other) {
                        float w = wp[c];
                        long base_s = long(ai) * 3L;
                        r2_q64_add_scalar(lo_hi, base_s + 0L, gx * w, s1_f, s2_f);
                        r2_q64_add_scalar(lo_hi, base_s + 1L, gy * w, s1_f, s2_f);
                        r2_q64_add_scalar(lo_hi, base_s + 2L, gz * w, s1_f, s2_f);
                    }
                }
            }
        }
    }
    if (mode == 0) {
        m_loc = simd_max(m_loc);
        if (simd_is_first() && m_loc > 0.0f) {
            atomic_fetch_max_explicit(max_bits, as_type<uint>(m_loc), memory_order_relaxed);
        }
    }
}

kernel void dd_hinge_stats_2d(
    device const float* x [[buffer(0)]],
    device const float* thr [[buffer(1)]],
    device float* out_blocks [[buffer(2)]],
    constant int4& dims [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_u [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    // dims = (n_elem, b_rows, flags, n_blocks); flags: bit0=lower_bound (v=relu(thr-x)), bit1=thr_per_elem
    threadgroup float sm_max[8];
    threadgroup float sm_s1[8];
    threadgroup float sm_s2[8];
    threadgroup float sm_min[8];
    int n_elem = dims.x, b_rows = dims.y, flags = dims.z, n_blocks = dims.w;
    int blk = int(tgid.x), row = int(tgid.y), tid = int(tid_u);
    if (row >= b_rows) return;
    bool lower = (flags & 1) != 0;
    bool thr_elem = (flags & 2) != 0;
    float thr_s = thr_elem ? 0.0f : thr[row];

    int idx = blk * 256 + tid;
    float vmax = 0.0f, s1 = 0.0f, s2 = 0.0f, xmin = INFINITY;
    if (idx < n_elem) {
        long off = long(row) * long(n_elem) + idx;
        float xv = x[off];
        xmin = xv;
        float tv = thr_elem ? thr[off] : thr_s;
        float v = max(lower ? (tv - xv) : (xv - tv), 0.0f);
        vmax = v;
        s1 = v;
        s2 = v * v;
    }
    vmax = simd_max(vmax);
    s1 = simd_sum(s1);
    s2 = simd_sum(s2);
    xmin = simd_min(xmin);
    if (simd_lane == 0 && simd_id < 8) {
        sm_max[simd_id] = vmax;
        sm_s1[simd_id] = s1;
        sm_s2[simd_id] = s2;
        sm_min[simd_id] = xmin;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float m0 = 0.0f, a1 = 0.0f, a2 = 0.0f, mn0 = INFINITY;
        for (int g = 0; g < 8; ++g) {
            m0 = max(m0, sm_max[g]);
            a1 += sm_s1[g];
            a2 += sm_s2[g];
            mn0 = min(mn0, sm_min[g]);
        }
        long bo = (long(row) * n_blocks + blk) * 4L;
        out_blocks[bo + 0] = m0;
        out_blocks[bo + 1] = a1;
        out_blocks[bo + 2] = a2;
        out_blocks[bo + 3] = mn0;
    }
}

kernel void dd_hinge_exp_2d(
    device const float* x [[buffer(0)]],
    device const float* thr [[buffer(1)]],
    device const float* vmax_row [[buffer(2)]],
    device float* out_exp_blocks [[buffer(3)]],
    constant int4& dims [[buffer(4)]],
    constant float4& cfg [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_u [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sm_e[8];
    int n_elem = dims.x, b_rows = dims.y, flags = dims.z, n_blocks = dims.w;
    int blk = int(tgid.x), row = int(tgid.y), tid = int(tid_u);
    if (row >= b_rows) return;
    float vm = vmax_row[row];
    if (vm <= 0.0f) {
        if (tid == 0) out_exp_blocks[long(row) * n_blocks + blk] = 0.0f;
        return;
    }
    bool lower = (flags & 1) != 0;
    bool thr_elem = (flags & 2) != 0;
    float thr_s = thr_elem ? 0.0f : thr[row];
    float beta = cfg.x;

    int idx = blk * 256 + tid;
    float es = 0.0f;
    if (idx < n_elem) {
        long off = long(row) * long(n_elem) + idx;
        float xv = x[off];
        float tv = thr_elem ? thr[off] : thr_s;
        float v = lower ? (tv - xv) : (xv - tv);
        if (v > 0.0f) {
            es = exp(beta * (v - vm));
        }
    }
    es = simd_sum(es);
    if (simd_lane == 0 && simd_id < 8) sm_e[simd_id] = es;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (int g = 0; g < 8; ++g) tot += sm_e[g];
        out_exp_blocks[long(row) * n_blocks + blk] = tot;
    }
}

kernel void dd_hinge_bwd_2d(
    device const float* x [[buffer(0)]],
    device const float* thr [[buffer(1)]],
    device const float* vmax_row [[buffer(2)]],
    device const float* s_exp_row [[buffer(3)]],
    device const float* grad_loss [[buffer(4)]],
    device float* grad_x [[buffer(5)]],
    constant int4& dims [[buffer(6)]],
    constant float4& cfg [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int idx = int(gid.x), row = int(gid.y);
    int n_elem = dims.x, b_rows = dims.y, flags = dims.z;
    if (idx >= n_elem || row >= b_rows) return;
    long off = long(row) * long(n_elem) + idx;
    float vm = vmax_row[row];
    float go = grad_loss[0];
    if (vm <= 0.0f || go == 0.0f) {
        grad_x[off] = 0.0f;
        return;
    }
    bool lower = (flags & 1) != 0;
    bool thr_elem = (flags & 2) != 0;
    float tv = thr_elem ? thr[off] : thr[row];
    float xv = x[off];
    float v = lower ? (tv - xv) : (xv - tv);
    if (v <= 0.0f) {
        grad_x[off] = 0.0f;
        return;
    }
    float beta = cfg.x, w_lse = cfg.y, w_sq2 = cfg.z, w_lin = cfg.w;
    float inv_s = 1.0f / max(s_exp_row[row], 1.0f);
    float dv = w_lse * (exp(beta * (v - vm)) * inv_s) + w_sq2 * v + w_lin;
    grad_x[off] = go * (lower ? -dv : dv);
}
"""

_CUDA_R2_3D = r"""
__device__ inline int r2_clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ inline unsigned int r2_f2u(float f) {
    union { float f; unsigned int u; } cvt;
    cvt.f = f;
    return cvt.u;
}

__device__ inline float r2_u2f(unsigned int u) {
    union { unsigned int u; float f; } cvt;
    cvt.u = u;
    return cvt.f;
}

__device__ inline bool r2_isfinite_f32(float f) {
    return (r2_f2u(f) & 0x7F800000u) != 0x7F800000u;
}

__device__ inline unsigned int r2_atomic_add_u32(unsigned int* p, unsigned int v) {
#ifdef __CUDACC__
    return atomicAdd(p, v);
#else
    return __atomic_fetch_add(p, v, __ATOMIC_RELAXED);
#endif
}

__device__ inline void r2_atomic_max_u32(unsigned int* p, unsigned int v) {
#ifdef __CUDACC__
    atomicMax(p, v);
#else
    unsigned int cur = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (cur < v && !__atomic_compare_exchange_n(p, &cur, v, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
#endif
}

__device__ inline void r2_q64_shifts_cu(unsigned int mb, float& s1_f, float& s2_f) {
    int biased_exp = (int)((mb >> 23) & 0xFFu);
    int exp_m = (biased_exp == 0) ? -125 : (biased_exp - 126);
    int shift = 38 - exp_m;
    int s1 = r2_clamp_i(shift, -120, 120);
    int s2 = r2_clamp_i(shift - s1, -120, 120);
    s1_f = r2_u2f((unsigned int)(s1 + 127) << 23);
    s2_f = r2_u2f((unsigned int)(s2 + 127) << 23);
}

__device__ inline void r2_q64_add_scalar_cu(unsigned int* lo_hi, long long scalar_idx, float val, float s1_f, float s2_f) {
    if (val == 0.0f || !r2_isfinite_f32(val)) return;
    long long q = (long long)rintf((val * s1_f) * s2_f);
    unsigned long long uq = (unsigned long long)q;
    if (uq == 0ull) return;
    unsigned int lo_p = (unsigned int)(uq & 0xFFFFFFFFull);
    unsigned int hi_p = (unsigned int)(uq >> 32);
    long long base = scalar_idx * 2LL;
    unsigned int old_lo = r2_atomic_add_u32(lo_hi + base, lo_p);
    unsigned int carry = ((old_lo + lo_p) < old_lo) ? 1u : 0u;
    unsigned int hi_add = hi_p + carry;
    if (hi_add != 0u) {
        r2_atomic_add_u32(lo_hi + base + 1LL, hi_add);
    }
}

extern "C" __global__ void dd_chord_sa_fwd_3d(
    const float* __restrict__ d_other,
    const float* __restrict__ base_sum,
    const float* __restrict__ in_sa,
    const int* __restrict__ a_sa,
    const float* __restrict__ w_sa,
    const float* __restrict__ err_mat,
    float* __restrict__ out_norm,
    float* __restrict__ out_ds,
    int n_sa,
    int k_other,
    int save_ds
) {
    for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < n_sa; q += gridDim.x * blockDim.x) {
        float dux = 0.0f, duy = 0.0f, duz = 0.0f;
        if (k_other > 0) {
            const int* ap = a_sa + (long long)q * 8LL;
            const float* wp = w_sa + (long long)q * 8LL;
            for (int c = 0; c < 8; ++c) {
                int ai = ap[c];
                if (ai >= 0 && ai < k_other) {
                    float w = wp[c];
                    long long o3 = (long long)ai * 3LL;
                    dux += w * d_other[o3 + 0];
                    duy += w * d_other[o3 + 1];
                    duz += w * d_other[o3 + 2];
                }
            }
        }
        long long q3 = (long long)q * 3LL;
        float sx = base_sum[q3 + 0] + dux;
        float sy = base_sum[q3 + 1] + duy;
        float sz = base_sum[q3 + 2] + duz;

        float r0 = sx * err_mat[0] + sy * err_mat[3] + sz * err_mat[6];
        float r1 = sx * err_mat[1] + sy * err_mat[4] + sz * err_mat[7];
        float r2 = sx * err_mat[2] + sy * err_mat[5] + sz * err_mat[8];
        float nrm = sqrtf(r0 * r0 + r1 * r1 + r2 * r2 + 1e-12f);
        float inv_m = in_sa[q];
        out_norm[q] = (nrm - 1e-6f) * inv_m;
        if (save_ds != 0) {
            float sc = inv_m / nrm;
            float gr0 = r0 * sc, gr1 = r1 * sc, gr2 = r2 * sc;
            out_ds[q3 + 0] = gr0 * err_mat[0] + gr1 * err_mat[1] + gr2 * err_mat[2];
            out_ds[q3 + 1] = gr0 * err_mat[3] + gr1 * err_mat[4] + gr2 * err_mat[5];
            out_ds[q3 + 2] = gr0 * err_mat[6] + gr1 * err_mat[7] + gr2 * err_mat[8];
        }
    }
}

extern "C" __global__ void dd_chord_sa_bwd_q64_3d(
    const float* __restrict__ grad_out,
    const float* __restrict__ ds_saved,
    const int* __restrict__ a_sa,
    const float* __restrict__ w_sa,
    unsigned int* __restrict__ max_bits,
    const unsigned int* __restrict__ max_bits_ro,
    unsigned int* __restrict__ lo_hi,
    int n_sa,
    int k_other,
    int mode
) {
    float s1_f = 0.0f, s2_f = 0.0f;
    if (mode == 1) {
        unsigned int mb = max_bits_ro[0];
        if (mb == 0u) return;
        r2_q64_shifts_cu(mb, s1_f, s2_f);
    }
    float m_loc = 0.0f;
    for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < n_sa; q += gridDim.x * blockDim.x) {
        if (k_other <= 0) continue;
        float go = grad_out[q];
        if (go == 0.0f) continue;
        long long q3 = (long long)q * 3LL;
        float gx = go * ds_saved[q3 + 0];
        float gy = go * ds_saved[q3 + 1];
        float gz = go * ds_saved[q3 + 2];
        const int* ap = a_sa + (long long)q * 8LL;
        const float* wp = w_sa + (long long)q * 8LL;
        if (mode == 0) {
            float gm = fmaxf(fabsf(gx), fmaxf(fabsf(gy), fabsf(gz)));
            for (int c = 0; c < 8; ++c) {
                int ai = ap[c];
                if (ai >= 0 && ai < k_other) {
                    m_loc = fmaxf(m_loc, gm * fabsf(wp[c]));
                }
            }
        } else {
            for (int c = 0; c < 8; ++c) {
                int ai = ap[c];
                if (ai >= 0 && ai < k_other) {
                    float w = wp[c];
                    long long base_s = (long long)ai * 3LL;
                    r2_q64_add_scalar_cu(lo_hi, base_s + 0LL, gx * w, s1_f, s2_f);
                    r2_q64_add_scalar_cu(lo_hi, base_s + 1LL, gy * w, s1_f, s2_f);
                    r2_q64_add_scalar_cu(lo_hi, base_s + 2LL, gz * w, s1_f, s2_f);
                }
            }
        }
    }
    if (mode == 0) {
#ifdef __CUDACC__
        for (int offset = 16; offset > 0; offset >>= 1) {
            m_loc = fmaxf(m_loc, __shfl_down_sync(0xffffffffu, m_loc, offset));
        }
        if ((threadIdx.x & 31) == 0 && m_loc > 0.0f) r2_atomic_max_u32(max_bits, r2_f2u(m_loc));
#else
        if (m_loc > 0.0f) r2_atomic_max_u32(max_bits, r2_f2u(m_loc));
#endif
    }
}

extern "C" __global__ void dd_hinge_stats_2d(
    const float* __restrict__ x,
    const float* __restrict__ thr,
    float* __restrict__ out_blocks,
    int n_elem,
    int b_rows,
    int flags,
    int n_blocks
) {
    __shared__ float sm_max[256];
    __shared__ float sm_s1[256];
    __shared__ float sm_s2[256];
    __shared__ float sm_min[256];
    int blk = blockIdx.x, row = blockIdx.y, tid = threadIdx.x, bdim = blockDim.x;
    if (row >= b_rows || blk >= n_blocks || bdim > 256) return;
    bool lower = (flags & 1) != 0;
    bool thr_elem = (flags & 2) != 0;
    float thr_s = thr_elem ? 0.0f : thr[row];

    int start = blk * 256;
    int end = start + 256 < n_elem ? start + 256 : n_elem;
    float vmax = 0.0f, s1 = 0.0f, s2 = 0.0f, xmin = 3.402823466e+38f;
    for (int idx = start + tid; idx < end; idx += bdim) {
        long long off = (long long)row * n_elem + idx;
        float xv = x[off];
        xmin = fminf(xmin, xv);
        float tv = thr_elem ? thr[off] : thr_s;
        float v = fmaxf(lower ? (tv - xv) : (xv - tv), 0.0f);
        vmax = fmaxf(vmax, v);
        s1 += v;
        s2 += v * v;
    }
    sm_max[tid] = vmax;
    sm_s1[tid] = s1;
    sm_s2[tid] = s2;
    sm_min[tid] = xmin;
    __syncthreads();
    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            sm_max[tid] = fmaxf(sm_max[tid], sm_max[tid + s]);
            sm_s1[tid] += sm_s1[tid + s];
            sm_s2[tid] += sm_s2[tid + s];
            sm_min[tid] = fminf(sm_min[tid], sm_min[tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        long long bo = ((long long)row * n_blocks + blk) * 4LL;
        out_blocks[bo + 0] = sm_max[0];
        out_blocks[bo + 1] = sm_s1[0];
        out_blocks[bo + 2] = sm_s2[0];
        out_blocks[bo + 3] = sm_min[0];
    }
}

extern "C" __global__ void dd_hinge_exp_2d(
    const float* __restrict__ x,
    const float* __restrict__ thr,
    const float* __restrict__ vmax_row,
    float* __restrict__ out_exp_blocks,
    int n_elem,
    int b_rows,
    int flags,
    int n_blocks,
    double beta_d
) {
    __shared__ float sm_e[256];
    int blk = blockIdx.x, row = blockIdx.y, tid = threadIdx.x, bdim = blockDim.x;
    if (row >= b_rows || blk >= n_blocks || bdim > 256) return;
    float vm = vmax_row[row];
    if (vm <= 0.0f) {
        if (tid == 0) out_exp_blocks[(long long)row * n_blocks + blk] = 0.0f;
        return;
    }
    bool lower = (flags & 1) != 0;
    bool thr_elem = (flags & 2) != 0;
    float thr_s = thr_elem ? 0.0f : thr[row];
    float beta = (float)beta_d;

    int start = blk * 256;
    int end = start + 256 < n_elem ? start + 256 : n_elem;
    float es = 0.0f;
    for (int idx = start + tid; idx < end; idx += bdim) {
        long long off = (long long)row * n_elem + idx;
        float xv = x[off];
        float tv = thr_elem ? thr[off] : thr_s;
        float v = lower ? (tv - xv) : (xv - tv);
        if (v > 0.0f) {
            es += expf(beta * (v - vm));
        }
    }
    sm_e[tid] = es;
    __syncthreads();
    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) sm_e[tid] += sm_e[tid + s];
        __syncthreads();
    }
    if (tid == 0) out_exp_blocks[(long long)row * n_blocks + blk] = sm_e[0];
}

extern "C" __global__ void dd_hinge_bwd_2d(
    const float* __restrict__ x,
    const float* __restrict__ thr,
    const float* __restrict__ vmax_row,
    const float* __restrict__ s_exp_row,
    const float* __restrict__ grad_loss,
    float* __restrict__ grad_x,
    int n_elem,
    int b_rows,
    int flags,
    double beta_d,
    double w_lse_d,
    double w_sq2_d,
    double w_lin_d
) {
    float go = grad_loss[0];
    float beta = (float)beta_d;
    float w_lse = (float)w_lse_d;
    float w_sq2 = (float)w_sq2_d;
    float w_lin = (float)w_lin_d;
    bool lower = (flags & 1) != 0;
    bool thr_elem = (flags & 2) != 0;
    for (int row = blockIdx.y; row < b_rows; row += gridDim.y) {
        float vm = vmax_row[row];
        float inv_s = 1.0f / fmaxf(s_exp_row[row], 1.0f);
        float thr_s = thr_elem ? 0.0f : thr[row];
        for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n_elem; idx += gridDim.x * blockDim.x) {
            long long off = (long long)row * n_elem + idx;
            if (vm <= 0.0f || go == 0.0f) {
                grad_x[off] = 0.0f;
                continue;
            }
            float tv = thr_elem ? thr[off] : thr_s;
            float xv = x[off];
            float v = lower ? (tv - xv) : (xv - tv);
            if (v <= 0.0f) {
                grad_x[off] = 0.0f;
                continue;
            }
            float dv = w_lse * (expf(beta * (v - vm)) * inv_s) + w_sq2 * v + w_lin;
            grad_x[off] = go * (lower ? -dv : dv);
        }
    }
}
"""


class FusedDDSparseRowStep3D(torch.autograd.Function):
    """Single-launch dual-backend sparse 3-D Jacobian stencil + smoothness forward and ``q64``-deterministic backward."""

    @staticmethod
    def forward(
        ctx,
        d_fd: torch.Tensor,
        idx13_i32: torch.Tensor,
        m2_9: torch.Tensor,
        m4_9: torch.Tensor,
        mp_9: torch.Tensor,
        mm_9: torch.Tensor,
        scales9: torch.Tensor,
        inv12h_sd: torch.Tensor,
        inc4: bool,
        inc_cell: bool,
    ):
        dev = d_fd.device
        k_sten = int(idx13_i32.shape[0])
        d_c = d_fd if d_fd.is_contiguous() else d_fd.contiguous()
        flags = (1 if inc4 else 0) | ((1 if inc_cell else 0) << 1)
        det2 = torch.empty((k_sten,), device=dev, dtype=torch.float32)
        det4 = torch.empty((k_sten,), device=dev, dtype=torch.float32)
        dummy = _cached_zero_vec3(dev)
        detp = torch.empty((k_sten,), device=dev, dtype=torch.float32) if inc_cell else dummy
        detm = torch.empty((k_sten,), device=dev, dtype=torch.float32) if inc_cell else dummy
        n_blocks = max(1, _ceil_div(k_sten, 256))
        sm_blocks = torch.empty((n_blocks,), device=dev, dtype=torch.float32)

        use_mps = has_mps_shader_backend(dev)
        ctx.use_mps = use_mps
        ctx.flags = flags
        ctx.inc4 = inc4
        ctx.inc_cell = inc_cell
        ctx.k_sten = k_sten
        ctx.k_act = int(d_c.shape[0])
        ctx.save_for_backward(d_c, idx13_i32, m2_9, m4_9, mp_9, mm_9, scales9, inv12h_sd)

        if use_mps:
            dims_t = _cached_int4(dev, k_sten, flags, 0, 0)
            lib = _get_msl_lib("ddiffeo_3d", _MSL_DDIFFEO_3D)
            lib.dd_sparse_row_fwd_3d(
                d_c, idx13_i32, m2_9, m4_9, mp_9, mm_9, scales9, inv12h_sd,
                det2, det4, detp, detm, sm_blocks, dims_t,
                threads=(n_blocks * 256, 1, 1), group_size=(256, 1, 1),
            )
        else:
            fn = _get_cuda_kernel("ddiffeo_3d", _CUDA_DDIFFEO_3D, "dd_sparse_row_fwd_3d", dev)
            iv = inv12h_sd.detach().cpu().tolist()
            ctx.iv = iv
            fn(
                grid=(int(n_blocks), 1, 1),
                block=(256, 1, 1),
                args=[
                    d_c, idx13_i32, m2_9, m4_9, mp_9, mm_9, scales9,
                    det2, det4, detp, detm, sm_blocks,
                    k_sten, flags, float(iv[0]), float(iv[1]), float(iv[2]), float(iv[3]),
                ],
            )
        sm = sm_blocks.sum() if k_sten > 0 else d_c.new_zeros(())
        if inc_cell:
            return det2, det4, detp, detm, sm
        return det2, det4, sm

    @staticmethod
    def backward(ctx, *grads):
        d_c, idx13_i32, m2_9, m4_9, mp_9, mm_9, scales9, inv12h_sd = ctx.saved_tensors
        dev = d_c.device
        k_act = ctx.k_act
        k_sten = ctx.k_sten
        if k_act == 0 or k_sten == 0:
            return d_c.new_zeros((k_act, 3)), None, None, None, None, None, None, None, None, None

        dummy = _cached_zero_vec3(dev)
        if ctx.inc_cell:
            g_d2, g_d4, g_dp, g_dm, g_sm = grads
            g_dp_c = g_dp.contiguous()
            g_dm_c = g_dm.contiguous()
        else:
            g_d2, g_d4, g_sm = grads
            g_dp_c = dummy
            g_dm_c = dummy
        g_d2_c = g_d2.contiguous()
        g_d4_c = g_d4.contiguous()
        g_sm_c = g_sm.reshape(1).contiguous()

        n_scalars = k_act * 3
        max_bits = torch.zeros((1,), device=dev, dtype=torch.int32)
        lo_hi = torch.zeros((n_scalars * 2,), device=dev, dtype=torch.int32)
        grad_d = torch.empty((k_act, 3), device=dev, dtype=torch.float32)

        if ctx.use_mps:
            lib = _get_msl_lib("ddiffeo_3d", _MSL_DDIFFEO_3D)
            d0 = _cached_int4(dev, k_sten, ctx.flags, 0, 0)
            d1 = _cached_int4(dev, k_sten, ctx.flags, 1, 0)
            df = _cached_int4(dev, n_scalars, 0, 0, 0)
            n_grp = _ceil_div(k_sten, 256) * 256
            lib.dd_sparse_row_bwd_q64_3d(
                d_c, idx13_i32, m2_9, m4_9, mp_9, mm_9, scales9, inv12h_sd,
                g_d2_c, g_d4_c, g_dp_c, g_dm_c, g_sm_c, max_bits, max_bits, lo_hi, d0,
                threads=(n_grp, 1, 1), group_size=(256, 1, 1),
            )
            lib.dd_sparse_row_bwd_q64_3d(
                d_c, idx13_i32, m2_9, m4_9, mp_9, mm_9, scales9, inv12h_sd,
                g_d2_c, g_d4_c, g_dp_c, g_dm_c, g_sm_c, max_bits, max_bits, lo_hi, d1,
                threads=(k_sten, 1, 1),
            )
            lib.q64_finalize_f32(lo_hi, max_bits, grad_d, df, threads=(n_scalars, 1, 1))
        else:
            fn_b = _get_cuda_kernel("ddiffeo_3d", _CUDA_DDIFFEO_3D, "dd_sparse_row_bwd_q64_3d", dev)
            fn_f = _get_cuda_kernel("ddiffeo_3d", _CUDA_DDIFFEO_3D, "q64_finalize_f32", dev)
            iv = getattr(ctx, "iv", None) or inv12h_sd.detach().cpu().tolist()
            gx = min(_ceil_div(k_sten, 256), 1_048_576)
            gx_s = min(_ceil_div(n_scalars, 256), 1_048_576)
            fn_b(
                grid=(gx, 1, 1), block=(256, 1, 1),
                args=[
                    d_c, idx13_i32, m2_9, m4_9, mp_9, mm_9, scales9,
                    g_d2_c, g_d4_c, g_dp_c, g_dm_c, g_sm_c, max_bits, max_bits, lo_hi,
                    k_sten, ctx.flags, 0, float(iv[0]), float(iv[1]), float(iv[2]), float(iv[3]),
                ],
            )
            fn_b(
                grid=(gx, 1, 1), block=(256, 1, 1),
                args=[
                    d_c, idx13_i32, m2_9, m4_9, mp_9, mm_9, scales9,
                    g_d2_c, g_d4_c, g_dp_c, g_dm_c, g_sm_c, max_bits, max_bits, lo_hi,
                    k_sten, ctx.flags, 1, float(iv[0]), float(iv[1]), float(iv[2]), float(iv[3]),
                ],
            )
            fn_f(grid=(gx_s, 1, 1), block=(256, 1, 1), args=[lo_hi, max_bits, grad_d, n_scalars, 0])
        return grad_d, None, None, None, None, None, None, None, None, None


class FusedDDChordMov3D(torch.autograd.Function):
    """Single-launch dual-backend moving-chord evaluation and ``q64``-deterministic backward."""

    @staticmethod
    def forward(
        ctx,
        d_self: torch.Tensor,
        d_other: torch.Tensor,
        u_self0: torch.Tensor,
        mov_act_i32: torch.Tensor,
        x_mov: torch.Tensor,
        u_other_flat: torch.Tensor,
        lut_act_i32: torch.Tensor,
        mov_batch_i32: torch.Tensor,
        a_to_vox: torch.Tensor,
        b_to_vox: torch.Tensor,
        err_mat: torch.Tensor,
        spatial: Tuple[int, int, int],
    ) -> torch.Tensor:
        dev = d_self.device
        m_mov = int(mov_act_i32.shape[0])
        nz, ny, nx = int(spatial[0]), int(spatial[1]), int(spatial[2])
        k_other = int(d_other.shape[0])
        ds_c = d_self if d_self.is_contiguous() else d_self.contiguous()
        do_c = (d_other if d_other.is_contiguous() else d_other.contiguous()) if k_other > 0 else _cached_zero_vec3(dev)
        lut_c = lut_act_i32 if k_other > 0 else torch.empty((1,), device=dev, dtype=torch.int32)
        out = torch.empty((m_mov,), device=dev, dtype=torch.float32)

        use_mps = has_mps_shader_backend(dev)
        ctx.use_mps = use_mps
        ctx.m_mov = m_mov
        ctx.spatial = (nz, ny, nx)
        ctx.k_self = int(ds_c.shape[0])
        ctx.k_other = k_other
        ctx.save_for_backward(ds_c, do_c, u_self0, mov_act_i32, x_mov, u_other_flat, lut_c, mov_batch_i32, a_to_vox, b_to_vox, err_mat)

        if m_mov == 0:
            return out

        if use_mps:
            dims_t = _cached_int4(dev, m_mov, nz, ny, nx)
            cfg_t = _cached_int4(dev, k_other, 0, 0, 0)
            lib = _get_msl_lib("ddiffeo_3d", _MSL_DDIFFEO_3D)
            lib.dd_chord_mov_fwd_3d(
                u_self0, ds_c, mov_act_i32, x_mov, u_other_flat, lut_c, do_c, mov_batch_i32,
                a_to_vox, b_to_vox, err_mat, out, dims_t, cfg_t, threads=(m_mov, 1, 1),
            )
        else:
            fn = _get_cuda_kernel("ddiffeo_3d", _CUDA_DDIFFEO_3D, "dd_chord_mov_fwd_3d", dev)
            gx = min(_ceil_div(m_mov, 256), 1_048_576)
            fn(
                grid=(gx, 1, 1), block=(256, 1, 1),
                args=[
                    u_self0, ds_c, mov_act_i32, x_mov, u_other_flat, lut_c, do_c, mov_batch_i32,
                    a_to_vox, b_to_vox, err_mat, out, m_mov, nz, ny, nx, k_other,
                ],
            )
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        ds_c, do_c, u_self0, mov_act_i32, x_mov, u_other_flat, lut_c, mov_batch_i32, a_to_vox, b_to_vox, err_mat = ctx.saved_tensors
        dev = ds_c.device
        need_self = bool(ctx.needs_input_grad[0]) and ctx.k_self > 0
        need_other = bool(ctx.needs_input_grad[1]) and ctx.k_other > 0
        grad_self = torch.zeros((ctx.k_self, 3), device=dev, dtype=torch.float32) if need_self else None
        grad_other = torch.empty((ctx.k_other, 3), device=dev, dtype=torch.float32) if need_other else None
        if ctx.m_mov == 0 or (not need_self and not need_other):
            if grad_other is not None:
                grad_other.zero_()
            return grad_self, grad_other, None, None, None, None, None, None, None, None, None, None

        go_c = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        gs_buf = grad_self if grad_self is not None else _cached_zero_vec3(dev)
        nz, ny, nx = ctx.spatial
        flags = (1 if need_self else 0) | ((1 if need_other else 0) << 1)
        max_bits = torch.zeros((1,), device=dev, dtype=torch.int32)
        n_other_sc = ctx.k_other * 3
        lo_hi = torch.zeros((max(n_other_sc * 2, 2),), device=dev, dtype=torch.int32) if need_other else max_bits

        if ctx.use_mps:
            lib = _get_msl_lib("ddiffeo_3d", _MSL_DDIFFEO_3D)
            dims_t = _cached_int4(dev, ctx.m_mov, nz, ny, nx)
            cfg0 = _cached_int4(dev, ctx.k_other, flags, 0, 0)
            n_grp = _ceil_div(ctx.m_mov, 256) * 256
            lib.dd_chord_mov_bwd_q64_3d(
                u_self0, ds_c, mov_act_i32, x_mov, u_other_flat, lut_c, do_c, mov_batch_i32,
                a_to_vox, b_to_vox, err_mat, go_c, gs_buf, max_bits, max_bits, lo_hi, dims_t, cfg0,
                threads=(n_grp, 1, 1), group_size=(256, 1, 1),
            )
            if need_other:
                cfg1 = _cached_int4(dev, ctx.k_other, flags, 1, 0)
                df = _cached_int4(dev, n_other_sc, 0, 0, 0)
                lib.dd_chord_mov_bwd_q64_3d(
                    u_self0, ds_c, mov_act_i32, x_mov, u_other_flat, lut_c, do_c, mov_batch_i32,
                    a_to_vox, b_to_vox, err_mat, go_c, gs_buf, max_bits, max_bits, lo_hi, dims_t, cfg1,
                    threads=(ctx.m_mov, 1, 1),
                )
                lib.q64_finalize_f32(lo_hi, max_bits, grad_other, df, threads=(n_other_sc, 1, 1))
        else:
            fn_b = _get_cuda_kernel("ddiffeo_3d", _CUDA_DDIFFEO_3D, "dd_chord_mov_bwd_q64_3d", dev)
            gx = min(_ceil_div(ctx.m_mov, 256), 1_048_576)
            fn_b(
                grid=(gx, 1, 1), block=(256, 1, 1),
                args=[
                    u_self0, ds_c, mov_act_i32, x_mov, u_other_flat, lut_c, do_c, mov_batch_i32,
                    a_to_vox, b_to_vox, err_mat, go_c, gs_buf, max_bits, max_bits, lo_hi,
                    ctx.m_mov, nz, ny, nx, ctx.k_other, flags, 0,
                ],
            )
            if need_other:
                fn_f = _get_cuda_kernel("ddiffeo_3d", _CUDA_DDIFFEO_3D, "q64_finalize_f32", dev)
                gx_s = min(_ceil_div(n_other_sc, 256), 1_048_576)
                fn_b(
                    grid=(gx, 1, 1), block=(256, 1, 1),
                    args=[
                        u_self0, ds_c, mov_act_i32, x_mov, u_other_flat, lut_c, do_c, mov_batch_i32,
                        a_to_vox, b_to_vox, err_mat, go_c, gs_buf, max_bits, max_bits, lo_hi,
                        ctx.m_mov, nz, ny, nx, ctx.k_other, flags, 1,
                    ],
                )
                fn_f(grid=(gx_s, 1, 1), block=(256, 1, 1), args=[lo_hi, max_bits, grad_other, n_other_sc, 0])
        return grad_self, grad_other, None, None, None, None, None, None, None, None, None, None


class FusedDDChordSA3D(torch.autograd.Function):
    """Single-launch 8-corner static-active chord evaluation and ``q64``-deterministic backward."""

    @staticmethod
    def forward(
        ctx,
        d_other: torch.Tensor,
        base_sum_sa: torch.Tensor,
        in_sa: torch.Tensor,
        a_sa_i32: torch.Tensor,
        w_sa_f32: torch.Tensor,
        err_mat: torch.Tensor,
    ) -> torch.Tensor:
        dev = d_other.device
        n_sa = int(base_sum_sa.shape[0])
        k_other = int(d_other.shape[0])
        do_c = (d_other if d_other.is_contiguous() else d_other.contiguous()) if k_other > 0 else _cached_zero_vec3(dev)
        out = torch.empty((n_sa,), device=dev, dtype=torch.float32)
        need_grad = bool(ctx.needs_input_grad[0] and k_other > 0 and n_sa > 0)
        ds_saved = torch.empty((n_sa, 3), device=dev, dtype=torch.float32) if need_grad else _cached_zero_vec3(dev)

        use_mps = has_mps_shader_backend(dev)
        ctx.use_mps = use_mps
        ctx.n_sa = n_sa
        ctx.k_other = k_other
        ctx.need_grad = need_grad
        if need_grad:
            ctx.save_for_backward(ds_saved, a_sa_i32, w_sa_f32)

        if n_sa == 0:
            return out

        if use_mps:
            dims_t = _cached_int4(dev, n_sa, k_other, 1 if need_grad else 0, 0)
            lib = _get_msl_lib("r2_3d", _MSL_R2_3D)
            lib.dd_chord_sa_fwd_3d(
                do_c, base_sum_sa, in_sa, a_sa_i32, w_sa_f32, err_mat, out, ds_saved, dims_t, threads=(n_sa, 1, 1)
            )
        else:
            fn = _get_cuda_kernel("r2_3d", _CUDA_R2_3D, "dd_chord_sa_fwd_3d", dev)
            gx = min(_ceil_div(n_sa, 256), 1_048_576)
            fn(
                grid=(gx, 1, 1),
                block=(256, 1, 1),
                args=[do_c, base_sum_sa, in_sa, a_sa_i32, w_sa_f32, err_mat, out, ds_saved, n_sa, k_other, 1 if need_grad else 0],
            )
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.need_grad or not ctx.needs_input_grad[0]:
            grad_z = torch.zeros((ctx.k_other, 3), device=grad_out.device, dtype=torch.float32) if ctx.needs_input_grad[0] else None
            return grad_z, None, None, None, None, None
        ds_saved, a_sa_i32, w_sa_f32 = ctx.saved_tensors
        dev = ds_saved.device
        go_c = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        n_sc = ctx.k_other * 3
        max_bits = torch.zeros((1,), device=dev, dtype=torch.int32)
        lo_hi = torch.zeros((max(n_sc * 2, 2),), device=dev, dtype=torch.int32)
        grad_other = torch.empty((ctx.k_other, 3), device=dev, dtype=torch.float32)

        if ctx.use_mps:
            lib = _get_msl_lib("r2_3d", _MSL_R2_3D)
            lib_dd = _get_msl_lib("ddiffeo_3d", _MSL_DDIFFEO_3D)
            d0 = _cached_int4(dev, ctx.n_sa, ctx.k_other, 0, 0)
            d1 = _cached_int4(dev, ctx.n_sa, ctx.k_other, 1, 0)
            df = _cached_int4(dev, n_sc, 0, 0, 0)
            n_grp = _ceil_div(ctx.n_sa, 256) * 256
            lib.dd_chord_sa_bwd_q64_3d(
                go_c, ds_saved, a_sa_i32, w_sa_f32, max_bits, max_bits, lo_hi, d0,
                threads=(n_grp, 1, 1), group_size=(256, 1, 1),
            )
            lib.dd_chord_sa_bwd_q64_3d(
                go_c, ds_saved, a_sa_i32, w_sa_f32, max_bits, max_bits, lo_hi, d1,
                threads=(ctx.n_sa, 1, 1),
            )
            lib_dd.q64_finalize_f32(lo_hi, max_bits, grad_other, df, threads=(n_sc, 1, 1))
        else:
            fn_b = _get_cuda_kernel("r2_3d", _CUDA_R2_3D, "dd_chord_sa_bwd_q64_3d", dev)
            fn_f = _get_cuda_kernel("ddiffeo_3d", _CUDA_DDIFFEO_3D, "q64_finalize_f32", dev)
            gx = min(_ceil_div(ctx.n_sa, 256), 1_048_576)
            gx_s = min(_ceil_div(n_sc, 256), 1_048_576)
            fn_b(grid=(gx, 1, 1), block=(256, 1, 1), args=[go_c, ds_saved, a_sa_i32, w_sa_f32, max_bits, max_bits, lo_hi, ctx.n_sa, ctx.k_other, 0])
            fn_b(grid=(gx, 1, 1), block=(256, 1, 1), args=[go_c, ds_saved, a_sa_i32, w_sa_f32, max_bits, max_bits, lo_hi, ctx.n_sa, ctx.k_other, 1])
            fn_f(grid=(gx_s, 1, 1), block=(256, 1, 1), args=[lo_hi, max_bits, grad_other, n_sc, 0])
        return grad_other, None, None, None, None, None


class FusedDDHingeLSE1D(torch.autograd.Function):
    """Fused ``w_lse * active_lse(v, beta) + w_sq * sum(v^2) + w_lin * sum(v)`` over ``(B_rows, N)``
    where ``v = relu(thr - x)`` (``lower_bound=True``) or ``v = relu(x - thr)`` (``lower_bound=False``).
    Returns ``(loss_scalar, vmax_per_row)`` with ``vmax_per_row`` detached."""

    @staticmethod
    def forward(
        ctx,
        x_2d: torch.Tensor,
        thr_t: torch.Tensor,
        lower_bound: bool,
        thr_per_elem: bool,
        beta: float,
        w_lse: float,
        w_sq: float,
        w_lin: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dev = x_2d.device
        b_rows, n_elem = int(x_2d.shape[0]), int(x_2d.shape[1])
        x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
        thr_c = thr_t if thr_t.is_contiguous() else thr_t.contiguous()

        if n_elem == 0 or b_rows == 0:
            z = torch.zeros((), device=dev, dtype=torch.float32)
            vm = torch.zeros((b_rows,), device=dev, dtype=torch.float32)
            xm = torch.full((b_rows,), float("inf"), device=dev, dtype=torch.float32)
            ctx.empty = True
            ctx.shape = x_2d.shape
            return z, vm, xm

        ctx.empty = False
        use_mps = has_mps_shader_backend(dev)
        n_blocks = _ceil_div(n_elem, 256)
        flags = (1 if lower_bound else 0) | ((1 if thr_per_elem else 0) << 1)
        stats_blk = torch.empty((b_rows, n_blocks, 4), device=dev, dtype=torch.float32)
        exp_blk = torch.empty((b_rows, n_blocks), device=dev, dtype=torch.float32)

        if use_mps:
            lib = _get_msl_lib("r2_3d", _MSL_R2_3D)
            dims_s = _cached_int4(dev, n_elem, b_rows, flags, n_blocks)
            cfg_e = _cached_float4(dev, float(beta), 0.0, 0.0, 0.0)
            lib.dd_hinge_stats_2d(
                x_c, thr_c, stats_blk, dims_s,
                threads=(n_blocks * 256, b_rows, 1), group_size=(256, 1, 1),
            )
            vmax_row = stats_blk[:, :, 0].amax(dim=1).contiguous()
            s1_row = stats_blk[:, :, 1].sum(dim=1)
            s2_row = stats_blk[:, :, 2].sum(dim=1)
            xmin_row = stats_blk[:, :, 3].amin(dim=1)
            if float(w_lse) != 0.0:
                lib.dd_hinge_exp_2d(
                    x_c, thr_c, vmax_row, exp_blk, dims_s, cfg_e,
                    threads=(n_blocks * 256, b_rows, 1), group_size=(256, 1, 1),
                )
                s_exp_row = exp_blk.sum(dim=1).contiguous()
            else:
                s_exp_row = torch.ones_like(vmax_row)
        else:
            fn_st = _get_cuda_kernel("r2_3d", _CUDA_R2_3D, "dd_hinge_stats_2d", dev)
            fn_ex = _get_cuda_kernel("r2_3d", _CUDA_R2_3D, "dd_hinge_exp_2d", dev)
            fn_st(
                grid=(int(n_blocks), int(b_rows), 1),
                block=(256, 1, 1),
                args=[x_c, thr_c, stats_blk, n_elem, b_rows, flags, n_blocks],
            )
            vmax_row = stats_blk[:, :, 0].amax(dim=1).contiguous()
            s1_row = stats_blk[:, :, 1].sum(dim=1)
            s2_row = stats_blk[:, :, 2].sum(dim=1)
            xmin_row = stats_blk[:, :, 3].amin(dim=1)
            if float(w_lse) != 0.0:
                fn_ex(
                    grid=(int(n_blocks), int(b_rows), 1),
                    block=(256, 1, 1),
                    args=[x_c, thr_c, vmax_row, exp_blk, n_elem, b_rows, flags, n_blocks, float(beta)],
                )
                s_exp_row = exp_blk.sum(dim=1).contiguous()
            else:
                s_exp_row = torch.ones_like(vmax_row)

        del stats_blk, exp_blk
        lse_row = torch.where(
            vmax_row > 0.0,
            vmax_row + torch.log(s_exp_row.clamp_min(1.0)) / float(beta),
            torch.zeros_like(vmax_row),
        )
        loss = (float(w_lse) * lse_row + float(w_sq) * s2_row + float(w_lin) * s1_row).sum()
        ctx.use_mps = use_mps
        ctx.flags = flags
        ctx.params = (float(beta), float(w_lse), 2.0 * float(w_sq), float(w_lin))
        ctx.save_for_backward(x_c, thr_c, vmax_row, s_exp_row)
        ctx.mark_non_differentiable(vmax_row, xmin_row)
        return loss, vmax_row, xmin_row

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, _grad_vmax: torch.Tensor, _grad_xmin: torch.Tensor):
        if getattr(ctx, "empty", False) or not ctx.needs_input_grad[0]:
            gx = torch.zeros(ctx.shape, device=grad_loss.device, dtype=torch.float32) if ctx.needs_input_grad[0] else None
            return gx, None, None, None, None, None, None, None
        x_c, thr_c, vmax_row, s_exp_row = ctx.saved_tensors
        dev = x_c.device
        b_rows, n_elem = int(x_c.shape[0]), int(x_c.shape[1])
        grad_x = torch.empty_like(x_c)
        go_c = grad_loss.reshape(1).to(torch.float32).contiguous()
        beta, w_lse, w_sq2, w_lin = ctx.params

        if ctx.use_mps:
            lib = _get_msl_lib("r2_3d", _MSL_R2_3D)
            dims_t = _cached_int4(dev, n_elem, b_rows, ctx.flags, 0)
            cfg_t = _cached_float4(dev, beta, w_lse, w_sq2, w_lin)
            lib.dd_hinge_bwd_2d(
                x_c, thr_c, vmax_row, s_exp_row, go_c, grad_x, dims_t, cfg_t, threads=(n_elem, b_rows, 1)
            )
        else:
            fn_bw = _get_cuda_kernel("r2_3d", _CUDA_R2_3D, "dd_hinge_bwd_2d", dev)
            gx = min(_ceil_div(n_elem, 256), 1_048_576)
            gy = min(int(b_rows), 65535)
            fn_bw(
                grid=(gx, gy, 1),
                block=(256, 1, 1),
                args=[x_c, thr_c, vmax_row, s_exp_row, go_c, grad_x, n_elem, b_rows, ctx.flags, beta, w_lse, w_sq2, w_lin],
            )
        return grad_x, None, None, None, None, None, None, None
