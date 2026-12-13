"""Dual-backend (Apple MPS Metal + NVIDIA CUDA NVRTC) fused float32 3-D kernels for DiReCT and Gaussian smoothing."""

from __future__ import annotations

import os
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor

_MSL_CACHE: dict[str, object] = {}
_CUDA_CACHE: dict[Tuple[int, str], object] = {}

_BLOCK_SIZE = 256

_MSL_SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

inline float sanitize_nan_inf_msl(float x) {
    if (isnan(x)) return 0.0f;
    if (isinf(x)) return x > 0.0f ? 3.402823466e+38f : -3.402823466e+38f;
    return x;
}

inline float abs_f32_msl(float x) {
    return x < 0.0f ? -x : x;
}

inline float clamp_coord_border_msl(float g, int n) {
    if (isnan(g)) return 0.0f;
    float hi = float(n - 1);
    return g < 0.0f ? 0.0f : (g > hi ? hi : g);
}

inline float sample_border_1ch_msl(
    const device float* img,
    float gx,
    float gy,
    float gz,
    int nz,
    int ny,
    int nx
) {
    float cx = clamp_coord_border_msl(gx, nx);
    float cy = clamp_coord_border_msl(gy, ny);
    float cz = clamp_coord_border_msl(gz, nz);
    int ix0 = int(floor(cx));
    int iy0 = int(floor(cy));
    int iz0 = int(floor(cz));
    float fx = cx - float(ix0);
    float fy = cy - float(iy0);
    float fz = cz - float(iz0);
    int ix1 = ix0 + 1 < nx ? ix0 + 1 : nx - 1;
    int iy1 = iy0 + 1 < ny ? iy0 + 1 : ny - 1;
    int iz1 = iz0 + 1 < nz ? iz0 + 1 : nz - 1;
    long plane = long(ny) * long(nx);
    long z0 = long(iz0) * plane;
    long z1 = long(iz1) * plane;
    long y0 = long(iy0) * long(nx);
    long y1 = long(iy1) * long(nx);
    float wx0 = 1.0f - fx;
    float wy0 = 1.0f - fy;
    float wz0 = 1.0f - fz;
    float c00 = img[z0 + y0 + ix0] * wx0 + img[z0 + y0 + ix1] * fx;
    float c01 = img[z0 + y1 + ix0] * wx0 + img[z0 + y1 + ix1] * fx;
    float c10 = img[z1 + y0 + ix0] * wx0 + img[z1 + y0 + ix1] * fx;
    float c11 = img[z1 + y1 + ix0] * wx0 + img[z1 + y1 + ix1] * fx;
    return (c00 * wy0 + c01 * fy) * wz0 + (c10 * wy0 + c11 * fy) * fz;
}

inline void sample_border_3ch_msl(
    const device float* fld,
    float gx,
    float gy,
    float gz,
    int nz,
    int ny,
    int nx,
    thread float& ox,
    thread float& oy,
    thread float& oz
) {
    float cx = clamp_coord_border_msl(gx, nx);
    float cy = clamp_coord_border_msl(gy, ny);
    float cz = clamp_coord_border_msl(gz, nz);
    int ix0 = int(floor(cx));
    int iy0 = int(floor(cy));
    int iz0 = int(floor(cz));
    float fx = cx - float(ix0);
    float fy = cy - float(iy0);
    float fz = cz - float(iz0);
    int ix1 = ix0 + 1 < nx ? ix0 + 1 : nx - 1;
    int iy1 = iy0 + 1 < ny ? iy0 + 1 : ny - 1;
    int iz1 = iz0 + 1 < nz ? iz0 + 1 : nz - 1;
    long plane = long(ny) * long(nx);
    long vol = long(nz) * plane;
    long z0 = long(iz0) * plane;
    long z1 = long(iz1) * plane;
    long y0 = long(iy0) * long(nx);
    long y1 = long(iy1) * long(nx);
    long i000 = z0 + y0 + ix0;
    long i001 = z0 + y0 + ix1;
    long i010 = z0 + y1 + ix0;
    long i011 = z0 + y1 + ix1;
    long i100 = z1 + y0 + ix0;
    long i101 = z1 + y0 + ix1;
    long i110 = z1 + y1 + ix0;
    long i111 = z1 + y1 + ix1;
    float wx0 = 1.0f - fx;
    float wy0 = 1.0f - fy;
    float wz0 = 1.0f - fz;

    const device float* p0 = fld;
    float c00 = p0[i000] * wx0 + p0[i001] * fx;
    float c01 = p0[i010] * wx0 + p0[i011] * fx;
    float c10 = p0[i100] * wx0 + p0[i101] * fx;
    float c11 = p0[i110] * wx0 + p0[i111] * fx;
    ox = (c00 * wy0 + c01 * fy) * wz0 + (c10 * wy0 + c11 * fy) * fz;

    const device float* p1 = fld + vol;
    c00 = p1[i000] * wx0 + p1[i001] * fx;
    c01 = p1[i010] * wx0 + p1[i011] * fx;
    c10 = p1[i100] * wx0 + p1[i101] * fx;
    c11 = p1[i110] * wx0 + p1[i111] * fx;
    oy = (c00 * wy0 + c01 * fy) * wz0 + (c10 * wy0 + c11 * fy) * fz;

    const device float* p2 = fld + 2 * vol;
    c00 = p2[i000] * wx0 + p2[i001] * fx;
    c01 = p2[i010] * wx0 + p2[i011] * fx;
    c10 = p2[i100] * wx0 + p2[i101] * fx;
    c11 = p2[i110] * wx0 + p2[i111] * fx;
    oz = (c00 * wy0 + c01 * fy) * wz0 + (c10 * wy0 + c11 * fy) * fz;
}

inline void sample_zeros_2ch_msl(
    const device float* ch0,
    const device float* ch1,
    float gx,
    float gy,
    float gz,
    int nz,
    int ny,
    int nx,
    thread float& o0,
    thread float& o1
) {
    if (!isfinite(gx) || !isfinite(gy) || !isfinite(gz) ||
        gx <= -1.0f || gx >= float(nx) ||
        gy <= -1.0f || gy >= float(ny) ||
        gz <= -1.0f || gz >= float(nz)) {
        o0 = 0.0f;
        o1 = 0.0f;
        return;
    }
    int ix0 = int(floor(gx));
    int iy0 = int(floor(gy));
    int iz0 = int(floor(gz));
    float fx = gx - float(ix0);
    float fy = gy - float(iy0);
    float fz = gz - float(iz0);
    long plane = long(ny) * long(nx);
    float s0 = 0.0f;
    float s1 = 0.0f;
    for (int dz = 0; dz < 2; ++dz) {
        int iz = iz0 + dz;
        if (iz < 0 || iz >= nz) continue;
        float wz = dz ? fz : (1.0f - fz);
        long zb = long(iz) * plane;
        for (int dy = 0; dy < 2; ++dy) {
            int iy = iy0 + dy;
            if (iy < 0 || iy >= ny) continue;
            float wyz = wz * (dy ? fy : (1.0f - fy));
            long yb = zb + long(iy) * long(nx);
            for (int dx = 0; dx < 2; ++dx) {
                int ix = ix0 + dx;
                if (ix < 0 || ix >= nx) continue;
                float w = wyz * (dx ? fx : (1.0f - fx));
                long idx = yb + ix;
                s0 += ch0[idx] * w;
                s1 += ch1[idx] * w;
            }
        }
    }
    o0 = s0;
    o1 = s1;
}

kernel void conv1d_3d_cf(
    const device float* src,
    const device float* weights,
    device float* dst,
    constant long& bc,
    constant long& nz,
    constant long& ny,
    constant long& nx,
    constant long& radius,
    constant long& axis,
    uint tid [[thread_position_in_grid]]
) {
    long plane = ny * nx;
    long vol = nz * plane;
    long total = bc * vol;
    if (long(tid) >= total) return;

    long rem = long(tid);
    int ix = int(rem % nx);
    rem /= nx;
    int iy = int(rem % ny);
    rem /= ny;
    int iz = int(rem % nz);
    long b = rem / nz;

    int r = int(radius);
    int n_z = int(nz);
    int n_y = int(ny);
    int n_x = int(nx);
    float acc = 0.0f;
    if (axis == 0) {
        long base = b * vol + long(iy) * nx + ix;
        for (int k = -r; k <= r; ++k) {
            int cz = iz + k;
            cz = cz < 0 ? 0 : (cz >= n_z ? n_z - 1 : cz);
            acc += weights[k + r] * src[base + long(cz) * plane];
        }
    } else if (axis == 1) {
        long base = (b * nz + iz) * plane + ix;
        for (int k = -r; k <= r; ++k) {
            int cy = iy + k;
            cy = cy < 0 ? 0 : (cy >= n_y ? n_y - 1 : cy);
            acc += weights[k + r] * src[base + long(cy) * nx];
        }
    } else {
        long base = ((b * nz + iz) * ny + iy) * nx;
        for (int k = -r; k <= r; ++k) {
            int cx = ix + k;
            cx = cx < 0 ? 0 : (cx >= n_x ? n_x - 1 : cx);
            acc += weights[k + r] * src[base + cx];
        }
    }
    dst[tid] = acc;
}

[[max_total_threads_per_threadgroup(256)]]
kernel void conv1d_3d_cf_tiled_x(
    const device float* src,
    const device float* weights,
    device float* dst,
    constant long& bc,
    constant long& nz,
    constant long& ny,
    constant long& nx,
    constant long& radius,
    uint tid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]
) {
    threadgroup float s_w[49];
    threadgroup float s_row[304];

    int r = int(radius);
    int n_x = int(nx);
    long n_rows = bc * nz * ny;
    long n_tiles_x = (nx + 255) / 256;
    long gid = long(tid >> 8u);
    long row = (n_tiles_x > 0) ? (gid / n_tiles_x) : n_rows;
    int tile_x0 = (n_tiles_x > 0) ? int(gid % n_tiles_x) * 256 : 0;

    int tap_len = 2 * r + 1;
    if (int(lid) < tap_len) {
        s_w[lid] = weights[lid];
    }
    if (row < n_rows && n_x > 0) {
        long row_base = row * nx;
        int span = 256 + 2 * r;
        for (int i = int(lid); i < span; i += 256) {
            int gx = tile_x0 - r + i;
            int cx = gx < 0 ? 0 : (gx >= n_x ? n_x - 1 : gx);
            s_row[i] = src[row_base + cx];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int ix = tile_x0 + int(lid);
    if (row < n_rows && ix < n_x) {
        float acc = 0.0f;
        int center = int(lid) + r;
        for (int k = -r; k <= r; ++k) {
            acc += s_w[k + r] * s_row[center + k];
        }
        dst[row * nx + ix] = acc;
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void conv1d_3d_cf_tiled_yz(
    const device float* src,
    const device float* weights,
    device float* dst,
    constant long& bc,
    constant long& nz,
    constant long& ny,
    constant long& nx,
    constant long& radius,
    constant long& axis,
    uint tid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]
) {
    threadgroup float s_w[49];
    threadgroup float s_tile[56 * 33];

    int r = int(radius);
    int n_z = int(nz);
    int n_y = int(ny);
    int n_x = int(nx);
    int lx = int(lid & 31u);
    int la = int(lid >> 5u);

    int tap_len = 2 * r + 1;
    if (int(lid) < tap_len) {
        s_w[lid] = weights[lid];
    }

    long gid = long(tid >> 8u);
    long n_tiles_x = (nx + 31) / 32;
    long plane = ny * nx;

    if (axis == 1) {
        long n_tiles_a = (ny + 7) / 8;
        long n_outer = bc * nz;
        long tx = (n_tiles_x > 0) ? (gid % n_tiles_x) : 0;
        long tmp = (n_tiles_x > 0) ? (gid / n_tiles_x) : n_outer * n_tiles_a;
        long ta = (n_tiles_a > 0) ? (tmp % n_tiles_a) : 0;
        long bz = (n_tiles_a > 0) ? (tmp / n_tiles_a) : n_outer;
        int ix = int(tx) * 32 + lx;
        int iy0 = int(ta) * 8;
        if (bz < n_outer && ix < n_x && n_y > 0) {
            long p_base = bz * plane + ix;
            int span = 8 + 2 * r;
            for (int rl = la; rl < span; rl += 8) {
                int gy = iy0 - r + rl;
                int cy = gy < 0 ? 0 : (gy >= n_y ? n_y - 1 : gy);
                s_tile[rl * 33 + lx] = src[p_base + long(cy) * nx];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int iy = iy0 + la;
        if (bz < n_outer && ix < n_x && iy < n_y) {
            float acc = 0.0f;
            int center = la + r;
            for (int k = -r; k <= r; ++k) {
                acc += s_w[k + r] * s_tile[(center + k) * 33 + lx];
            }
            dst[bz * plane + long(iy) * nx + ix] = acc;
        }
    } else {
        long n_tiles_a = (nz + 7) / 8;
        long n_outer = bc * ny;
        long tx = (n_tiles_x > 0) ? (gid % n_tiles_x) : 0;
        long tmp = (n_tiles_x > 0) ? (gid / n_tiles_x) : n_outer * n_tiles_a;
        long ta = (n_tiles_a > 0) ? (tmp % n_tiles_a) : 0;
        long outer = (n_tiles_a > 0) ? (tmp / n_tiles_a) : n_outer;
        int ix = int(tx) * 32 + lx;
        int iz0 = int(ta) * 8;
        long vol = nz * plane;
        if (outer < n_outer && ix < n_x && n_z > 0) {
            long b = outer / ny;
            long iy = outer % ny;
            long c_base = b * vol + iy * nx + ix;
            int span = 8 + 2 * r;
            for (int rl = la; rl < span; rl += 8) {
                int gz = iz0 - r + rl;
                int cz = gz < 0 ? 0 : (gz >= n_z ? n_z - 1 : gz);
                s_tile[rl * 33 + lx] = src[c_base + long(cz) * plane];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int iz = iz0 + la;
        if (outer < n_outer && ix < n_x && iz < n_z) {
            long b = outer / ny;
            long iy = outer % ny;
            float acc = 0.0f;
            int center = la + r;
            for (int k = -r; k <= r; ++k) {
                acc += s_w[k + r] * s_tile[(center + k) * 33 + lx];
            }
            dst[b * vol + long(iz) * plane + iy * nx + ix] = acc;
        }
    }
}

kernel void conv1d_3d_cl(
    const device float* src,
    const device float* weights,
    device float* dst,
    constant long& batch,
    constant long& nz,
    constant long& ny,
    constant long& nx,
    constant long& channels,
    constant long& radius,
    constant long& axis,
    uint tid [[thread_position_in_grid]]
) {
    long row_s = nx * channels;
    long plane_s = ny * row_s;
    long vol_s = nz * plane_s;
    long total = batch * vol_s;
    if (long(tid) >= total) return;

    long rem = long(tid);
    int c = int(rem % channels);
    rem /= channels;
    int ix = int(rem % nx);
    rem /= nx;
    int iy = int(rem % ny);
    rem /= ny;
    int iz = int(rem % nz);
    long b = rem / nz;

    int r = int(radius);
    int n_z = int(nz);
    int n_y = int(ny);
    int n_x = int(nx);
    float acc = 0.0f;
    if (axis == 0) {
        long base = b * vol_s + long(iy) * row_s + long(ix) * channels + c;
        for (int k = -r; k <= r; ++k) {
            int cz = iz + k;
            cz = cz < 0 ? 0 : (cz >= n_z ? n_z - 1 : cz);
            acc += weights[k + r] * src[base + long(cz) * plane_s];
        }
    } else if (axis == 1) {
        long base = (b * nz + iz) * plane_s + long(ix) * channels + c;
        for (int k = -r; k <= r; ++k) {
            int cy = iy + k;
            cy = cy < 0 ? 0 : (cy >= n_y ? n_y - 1 : cy);
            acc += weights[k + r] * src[base + long(cy) * row_s];
        }
    } else {
        long base = ((b * nz + iz) * ny + iy) * row_s + c;
        for (int k = -r; k <= r; ++k) {
            int cx = ix + k;
            cx = cx < 0 ? 0 : (cx >= n_x ? n_x - 1 : cx);
            acc += weights[k + r] * src[base + long(cx) * channels];
        }
    }
    dst[tid] = acc;
}

[[max_total_threads_per_threadgroup(256)]]
kernel void direct_invert_residual_3d(
    const device float* field,
    const device float* v,
    const device float* m_vox_inv_sp,
    device float* err_out,
    device float* snorm_out,
    device float* block_stats_out,
    constant long& nz,
    constant long& ny,
    constant long& nx,
    uint tid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]
) {
    threadgroup float s_max[256];
    threadgroup float s_sum[256];

    long n_vox = nz * ny * nx;
    float local_max = 0.0f;
    float local_sum = 0.0f;

    if (long(tid) < n_vox) {
        long idx = long(tid);
        int ix = int(idx % nx);
        long t1 = idx / nx;
        int iy = int(t1 % ny);
        int iz = int(t1 / ny);

        float vx = v[idx];
        float vy = v[n_vox + idx];
        float vz = v[2 * n_vox + idx];

        bool zero_fast = false;
        if (vx == 0.0f && vy == 0.0f && vz == 0.0f) {
            float fx_c = field[idx];
            float fy_c = field[n_vox + idx];
            float fz_c = field[2 * n_vox + idx];
            if (fx_c == 0.0f && fy_c == 0.0f && fz_c == 0.0f) {
                err_out[idx] = 0.0f;
                err_out[n_vox + idx] = 0.0f;
                err_out[2 * n_vox + idx] = 0.0f;
                snorm_out[idx] = 0.0f;
                zero_fast = true;
            }
        }

        if (!zero_fast) {
            float gx = float(ix) + m_vox_inv_sp[0] * vx + m_vox_inv_sp[1] * vy + m_vox_inv_sp[2] * vz;
            float gy = float(iy) + m_vox_inv_sp[3] * vx + m_vox_inv_sp[4] * vy + m_vox_inv_sp[5] * vz;
            float gz = float(iz) + m_vox_inv_sp[6] * vx + m_vox_inv_sp[7] * vy + m_vox_inv_sp[8] * vz;

            float fx_v, fy_v, fz_v;
            sample_border_3ch_msl(field, gx, gy, gz, int(nz), int(ny), int(nx), fx_v, fy_v, fz_v);

            float ex = vx + fx_v;
            float ey = vy + fy_v;
            float ez = vz + fz_v;

            err_out[idx] = ex;
            err_out[n_vox + idx] = ey;
            err_out[2 * n_vox + idx] = ez;

            float dx = ex * m_vox_inv_sp[9];
            float dy = ey * m_vox_inv_sp[10];
            float dz = ez * m_vox_inv_sp[11];
            float sn = sqrt(dx * dx + dy * dy + dz * dz);
            snorm_out[idx] = sn;
            local_max = sn;
            local_sum = sn;
        }
    }

    s_max[lid] = local_max;
    s_sum[lid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            float a = s_max[lid];
            float b = s_max[lid + s];
            s_max[lid] = (isnan(b) || b > a) ? b : a;
            s_sum[lid] += s_sum[lid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lid == 0u) {
        long bid = long(tid >> 8u);
        block_stats_out[2 * bid] = s_max[0];
        block_stats_out[2 * bid + 1] = s_sum[0];
    }
}

kernel void direct_invert_update_3d(
    device float* v,
    const device float* err,
    const device float* snorm,
    constant long& nz,
    constant long& ny,
    constant long& nx,
    constant float& eps,
    constant float& clip_threshold,
    uint tid [[thread_position_in_grid]]
) {
    long n_vox = nz * ny * nx;
    if (long(tid) >= n_vox) return;

    long idx = long(tid);
    int ix = int(idx % nx);
    long t1 = idx / nx;
    int iy = int(t1 % ny);
    int iz = int(t1 / ny);

    if (ix == 0 || ix == int(nx) - 1 || iy == 0 || iy == int(ny) - 1 || iz == 0 || iz == int(nz) - 1) {
        v[idx] = 0.0f;
        v[n_vox + idx] = 0.0f;
        v[2 * n_vox + idx] = 0.0f;
        return;
    }

    float sn = snorm[idx];
    float denom = sn < 1e-10f ? 1e-10f : sn;
    float clip_scale = (sn > clip_threshold) ? (clip_threshold / denom) : 1.0f;
    float factor = eps * clip_scale;

    v[idx] -= factor * err[idx];
    v[n_vox + idx] -= factor * err[n_vox + idx];
    v[2 * n_vox + idx] -= factor * err[2 * n_vox + idx];
}

[[max_total_threads_per_threadgroup(256)]]
kernel void direct_invert_residual_guarded_3d(
    const device float* field,
    const device float* v,
    const device float* m_vox_inv_sp,
    const device float* state,
    device float* err_out,
    device float* snorm_out,
    device float* block_stats_out,
    constant long& nz,
    constant long& ny,
    constant long& nx,
    constant long& iteration,
    uint tid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]
) {
    if (iteration > 0 && state[2] < 0.5f) return;

    threadgroup float s_max[256];
    threadgroup float s_sum[256];

    long n_vox = nz * ny * nx;
    float local_max = 0.0f;
    float local_sum = 0.0f;

    if (long(tid) < n_vox) {
        long idx = long(tid);
        int ix = int(idx % nx);
        long t1 = idx / nx;
        int iy = int(t1 % ny);
        int iz = int(t1 / ny);

        float vx = v[idx];
        float vy = v[n_vox + idx];
        float vz = v[2 * n_vox + idx];

        bool zero_fast = false;
        if (vx == 0.0f && vy == 0.0f && vz == 0.0f) {
            float fx_c = field[idx];
            float fy_c = field[n_vox + idx];
            float fz_c = field[2 * n_vox + idx];
            if (fx_c == 0.0f && fy_c == 0.0f && fz_c == 0.0f) {
                err_out[idx] = 0.0f;
                err_out[n_vox + idx] = 0.0f;
                err_out[2 * n_vox + idx] = 0.0f;
                snorm_out[idx] = 0.0f;
                zero_fast = true;
            }
        }

        if (!zero_fast) {
            float gx = float(ix) + m_vox_inv_sp[0] * vx + m_vox_inv_sp[1] * vy + m_vox_inv_sp[2] * vz;
            float gy = float(iy) + m_vox_inv_sp[3] * vx + m_vox_inv_sp[4] * vy + m_vox_inv_sp[5] * vz;
            float gz = float(iz) + m_vox_inv_sp[6] * vx + m_vox_inv_sp[7] * vy + m_vox_inv_sp[8] * vz;

            float fx_v, fy_v, fz_v;
            sample_border_3ch_msl(field, gx, gy, gz, int(nz), int(ny), int(nx), fx_v, fy_v, fz_v);

            float ex = vx + fx_v;
            float ey = vy + fy_v;
            float ez = vz + fz_v;

            err_out[idx] = ex;
            err_out[n_vox + idx] = ey;
            err_out[2 * n_vox + idx] = ez;

            float dx = ex * m_vox_inv_sp[9];
            float dy = ey * m_vox_inv_sp[10];
            float dz = ez * m_vox_inv_sp[11];
            float sn = sqrt(dx * dx + dy * dy + dz * dz);
            snorm_out[idx] = sn;
            local_max = sn;
            local_sum = sn;
        }
    }

    s_max[lid] = local_max;
    s_sum[lid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            float a = s_max[lid];
            float b = s_max[lid + s];
            s_max[lid] = (isnan(b) || b > a) ? b : a;
            s_sum[lid] += s_sum[lid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lid == 0u) {
        long bid = long(tid >> 8u);
        block_stats_out[2 * bid] = s_max[0];
        block_stats_out[2 * bid + 1] = s_sum[0];
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void direct_invert_reduce_state_3d(
    const device float* block_stats,
    device float* state,
    constant long& n_blocks,
    constant float& mean_denom,
    constant float& max_thresh,
    constant float& mean_thresh,
    constant long& iteration,
    uint lid [[thread_position_in_threadgroup]]
) {
    if (iteration > 0 && state[2] < 0.5f) {
        if (lid == 0u) {
            state[1] = 0.0f;
            state[2] = 0.0f;
        }
        return;
    }

    threadgroup float s_max[256];
    threadgroup float s_sum[256];

    float local_max = 0.0f;
    float local_sum = 0.0f;
    for (long b = long(lid); b < n_blocks; b += 256) {
        float bm = block_stats[2 * b];
        float bs = block_stats[2 * b + 1];
        local_max = (isnan(bm) || bm > local_max) ? bm : local_max;
        local_sum += bs;
    }

    s_max[lid] = local_max;
    s_sum[lid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            float a = s_max[lid];
            float b = s_max[lid + s];
            s_max[lid] = (isnan(b) || b > a) ? b : a;
            s_sum[lid] += s_sum[lid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lid == 0u) {
        float max_err = s_max[0];
        float mean_err = s_sum[0] / mean_denom;
        state[0] = max_err;
        state[1] = 1.0f;
        bool converged = (max_err <= max_thresh) || (mean_err <= mean_thresh);
        state[2] = converged ? 0.0f : 1.0f;
    }
}

kernel void direct_invert_update_state_3d(
    device float* v,
    const device float* err,
    const device float* snorm,
    const device float* state,
    constant long& nz,
    constant long& ny,
    constant long& nx,
    constant float& eps,
    uint tid [[thread_position_in_grid]]
) {
    if (state[1] < 0.5f) return;

    long n_vox = nz * ny * nx;
    if (long(tid) >= n_vox) return;

    long idx = long(tid);
    int ix = int(idx % nx);
    long t1 = idx / nx;
    int iy = int(t1 % ny);
    int iz = int(t1 / ny);

    if (ix == 0 || ix == int(nx) - 1 || iy == 0 || iy == int(ny) - 1 || iz == 0 || iz == int(nz) - 1) {
        v[idx] = 0.0f;
        v[n_vox + idx] = 0.0f;
        v[2 * n_vox + idx] = 0.0f;
        return;
    }

    float sn = snorm[idx];
    if (sn == 0.0f) return;
    float clip_threshold = eps * state[0];
    float denom = sn < 1e-10f ? 1e-10f : sn;
    float clip_scale = (sn > clip_threshold) ? (clip_threshold / denom) : 1.0f;
    float factor = eps * clip_scale;

    v[idx] -= factor * err[idx];
    v[n_vox + idx] -= factor * err[n_vox + idx];
    v[2 * n_vox + idx] -= factor * err[2 * n_vox + idx];
}

kernel void direct_advect_3d(
    device float* inv_field,
    const device float* inv_inc,
    const device float* white_prob,
    const device float* white_contour,
    const device float* gray_mask,
    const device float* active,
    const device float* m_vox_inv_sp,
    device float* integrated,
    device float* velocity,
    device float* thickness,
    device float* hit,
    device float* total,
    device float* warped_white_out,
    constant long& nz,
    constant long& ny,
    constant long& nx,
    constant long& point,
    uint tid [[thread_position_in_grid]]
) {
    long n_vox = nz * ny * nx;
    if (long(tid) >= n_vox) return;

    long idx = long(tid);
    int ix = int(idx % nx);
    long t1 = idx / nx;
    int iy = int(t1 % ny);
    int iz = int(t1 / ny);

    float act = active[idx];
    float ivx = inv_field[idx];
    float ivy = inv_field[n_vox + idx];
    float ivz = inv_field[2 * n_vox + idx];

    bool zero_adv = (act == 0.0f) && (ivx == 0.0f) && (ivy == 0.0f) && (ivz == 0.0f) &&
                    (inv_inc[idx] == 0.0f) && (inv_inc[n_vox + idx] == 0.0f) && (inv_inc[2 * n_vox + idx] == 0.0f);
    if (zero_adv) {
        warped_white_out[idx] = white_prob[idx];
        if (point == 0) {
            hit[idx] = 0.0f;
            thickness[idx] = 0.0f;
            total[idx] = 0.0f;
            integrated[idx] = 0.0f;
            integrated[n_vox + idx] = 0.0f;
            integrated[2 * n_vox + idx] = 0.0f;
            velocity[idx] = 0.0f;
            velocity[n_vox + idx] = 0.0f;
            velocity[2 * n_vox + idx] = 0.0f;
        }
        return;
    }

    float cgx = float(ix) + m_vox_inv_sp[0] * ivx + m_vox_inv_sp[1] * ivy + m_vox_inv_sp[2] * ivz;
    float cgy = float(iy) + m_vox_inv_sp[3] * ivx + m_vox_inv_sp[4] * ivy + m_vox_inv_sp[5] * ivz;
    float cgz = float(iz) + m_vox_inv_sp[6] * ivx + m_vox_inv_sp[7] * ivy + m_vox_inv_sp[8] * ivz;

    float sdx, sdy, sdz;
    sample_border_3ch_msl(inv_inc, cgx, cgy, cgz, int(nz), int(ny), int(nx), sdx, sdy, sdz);

    float nvx = ivx + sdx;
    float nvy = ivy + sdy;
    float nvz = ivz + sdz;

    float igx = float(ix) + m_vox_inv_sp[0] * nvx + m_vox_inv_sp[1] * nvy + m_vox_inv_sp[2] * nvz;
    float igy = float(iy) + m_vox_inv_sp[3] * nvx + m_vox_inv_sp[4] * nvy + m_vox_inv_sp[5] * nvz;
    float igz = float(iz) + m_vox_inv_sp[6] * nvx + m_vox_inv_sp[7] * nvy + m_vox_inv_sp[8] * nvz;

    warped_white_out[idx] = sample_border_1ch_msl(white_prob, igx, igy, igz, int(nz), int(ny), int(nx));

    if (point == 0) {
        float ux = integrated[idx];
        float uy = integrated[n_vox + idx];
        float uz = integrated[2 * n_vox + idx];
        float norm = sqrt(ux * ux + uy * uy + uz * uz);
        float wc = white_contour[idx];
        float th = norm * wc;
        hit[idx] = wc;
        thickness[idx] = th;
        total[idx] = th;
        integrated[idx] = 0.0f;
        integrated[n_vox + idx] = 0.0f;
        integrated[2 * n_vox + idx] = 0.0f;
        velocity[idx] *= act;
        velocity[n_vox + idx] *= act;
        velocity[2 * n_vox + idx] *= act;
    } else {
        float gm = gray_mask[idx];
        if (gm != 0.0f) {
            float wc_s, th_s;
            sample_zeros_2ch_msl(white_contour, thickness, igx, igy, igz, int(nz), int(ny), int(nx), wc_s, th_s);
            hit[idx] += wc_s * gm;
            total[idx] += th_s * gm;
        }
        integrated[idx] *= act;
        integrated[n_vox + idx] *= act;
        integrated[2 * n_vox + idx] *= act;
    }

    inv_field[idx] = nvx * act;
    inv_field[n_vox + idx] = nvy * act;
    inv_field[2 * n_vox + idx] = nvz * act;
}

[[max_total_threads_per_threadgroup(256)]]
kernel void direct_grad_force_3d(
    const device float* smoothed_white,
    const device float* warped_white,
    const device float* gray_prob,
    const device float* gray_mask,
    const device float* m_vox_inv_sp,
    device float* fwd_inc,
    device float* energy_blocks_out,
    constant long& nz,
    constant long& ny,
    constant long& nx,
    constant float& grad_step,
    uint tid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]
) {
    threadgroup float s_sum[256];

    long n_vox = nz * ny * nx;
    float local_e = 0.0f;

    if (long(tid) < n_vox) {
        long idx = long(tid);
        float gm = gray_mask[idx];

        if (gm != 0.0f) {
            float ww = warped_white[idx];
            float gp = gray_prob[idx];
            float delta = ww - gp;
            local_e = abs_f32_msl(delta) * gm;

            int ix = int(idx % nx);
            long t1 = idx / nx;
            int iy = int(t1 % ny);
            int iz = int(t1 / ny);
            long plane = ny * nx;

            float inv_sx = m_vox_inv_sp[9];
            float inv_sy = m_vox_inv_sp[10];
            float inv_sz = m_vox_inv_sp[11];

            float gx = 0.0f;
            if (nx > 1) {
                if (ix == 0) gx = (smoothed_white[idx + 1] - smoothed_white[idx]) * inv_sx;
                else if (ix == int(nx) - 1) gx = (smoothed_white[idx] - smoothed_white[idx - 1]) * inv_sx;
                else gx = (smoothed_white[idx + 1] - smoothed_white[idx - 1]) * (0.5f * inv_sx);
            }

            float gy = 0.0f;
            if (ny > 1) {
                if (iy == 0) gy = (smoothed_white[idx + nx] - smoothed_white[idx]) * inv_sy;
                else if (iy == int(ny) - 1) gy = (smoothed_white[idx] - smoothed_white[idx - nx]) * inv_sy;
                else gy = (smoothed_white[idx + nx] - smoothed_white[idx - nx]) * (0.5f * inv_sy);
            }

            float gz = 0.0f;
            if (nz > 1) {
                if (iz == 0) gz = (smoothed_white[idx + plane] - smoothed_white[idx]) * inv_sz;
                else if (iz == int(nz) - 1) gz = (smoothed_white[idx] - smoothed_white[idx - plane]) * inv_sz;
                else gz = (smoothed_white[idx + plane] - smoothed_white[idx - plane]) * (0.5f * inv_sz);
            }

            float norm = sqrt(gx * gx + gy * gy + gz * gz);
            if (norm > 1e-3f) {
                float inv_n = 1.0f / norm;
                gx *= inv_n;
                gy *= inv_n;
                gz *= inv_n;
            } else {
                gx = 0.0f;
                gy = 0.0f;
                gz = 0.0f;
            }

            float speed = -delta * gp * gm * grad_step;
            fwd_inc[idx] += sanitize_nan_inf_msl(gx * speed);
            fwd_inc[n_vox + idx] += sanitize_nan_inf_msl(gy * speed);
            fwd_inc[2 * n_vox + idx] += sanitize_nan_inf_msl(gz * speed);
        } else {
            float ww = warped_white[idx];
            float gp = gray_prob[idx];
            float delta = ww - gp;
            if (!isfinite(delta)) {
                local_e = abs_f32_msl(delta) * gm;
            }
        }
    }

    s_sum[lid] = local_e;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            s_sum[lid] += s_sum[lid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lid == 0u) {
        energy_blocks_out[tid >> 8u] = s_sum[0];
    }
}
"""


_CUDA_SOURCE = r"""
__device__ __forceinline__ float sanitize_nan_inf_cuda(float x) {
    if (isnan(x)) return 0.0f;
    if (isinf(x)) return x > 0.0f ? 3.402823466e+38f : -3.402823466e+38f;
    return x;
}

__device__ __forceinline__ float abs_f32_cuda(float x) {
    return x < 0.0f ? -x : x;
}

__device__ __forceinline__ float clamp_coord_border_cuda(float g, int n) {
    if (isnan(g)) return 0.0f;
    float hi = (float)(n - 1);
    return g < 0.0f ? 0.0f : (g > hi ? hi : g);
}

__device__ __forceinline__ float sample_border_1ch_cuda(
    const float* __restrict__ img,
    float gx,
    float gy,
    float gz,
    int nz,
    int ny,
    int nx
) {
    float cx = clamp_coord_border_cuda(gx, nx);
    float cy = clamp_coord_border_cuda(gy, ny);
    float cz = clamp_coord_border_cuda(gz, nz);
    int ix0 = (int)floorf(cx);
    int iy0 = (int)floorf(cy);
    int iz0 = (int)floorf(cz);
    float fx = cx - (float)ix0;
    float fy = cy - (float)iy0;
    float fz = cz - (float)iz0;
    int ix1 = ix0 + 1 < nx ? ix0 + 1 : nx - 1;
    int iy1 = iy0 + 1 < ny ? iy0 + 1 : ny - 1;
    int iz1 = iz0 + 1 < nz ? iz0 + 1 : nz - 1;
    long long plane = (long long)ny * (long long)nx;
    long long z0 = (long long)iz0 * plane;
    long long z1 = (long long)iz1 * plane;
    long long y0 = (long long)iy0 * (long long)nx;
    long long y1 = (long long)iy1 * (long long)nx;
    float wx0 = 1.0f - fx;
    float wy0 = 1.0f - fy;
    float wz0 = 1.0f - fz;
    float c00 = img[z0 + y0 + ix0] * wx0 + img[z0 + y0 + ix1] * fx;
    float c01 = img[z0 + y1 + ix0] * wx0 + img[z0 + y1 + ix1] * fx;
    float c10 = img[z1 + y0 + ix0] * wx0 + img[z1 + y0 + ix1] * fx;
    float c11 = img[z1 + y1 + ix0] * wx0 + img[z1 + y1 + ix1] * fx;
    return (c00 * wy0 + c01 * fy) * wz0 + (c10 * wy0 + c11 * fy) * fz;
}

__device__ __forceinline__ void sample_border_3ch_cuda(
    const float* __restrict__ fld,
    float gx,
    float gy,
    float gz,
    int nz,
    int ny,
    int nx,
    float* ox,
    float* oy,
    float* oz
) {
    float cx = clamp_coord_border_cuda(gx, nx);
    float cy = clamp_coord_border_cuda(gy, ny);
    float cz = clamp_coord_border_cuda(gz, nz);
    int ix0 = (int)floorf(cx);
    int iy0 = (int)floorf(cy);
    int iz0 = (int)floorf(cz);
    float fx = cx - (float)ix0;
    float fy = cy - (float)iy0;
    float fz = cz - (float)iz0;
    int ix1 = ix0 + 1 < nx ? ix0 + 1 : nx - 1;
    int iy1 = iy0 + 1 < ny ? iy0 + 1 : ny - 1;
    int iz1 = iz0 + 1 < nz ? iz0 + 1 : nz - 1;
    long long plane = (long long)ny * (long long)nx;
    long long vol = (long long)nz * plane;
    long long z0 = (long long)iz0 * plane;
    long long z1 = (long long)iz1 * plane;
    long long y0 = (long long)iy0 * (long long)nx;
    long long y1 = (long long)iy1 * (long long)nx;
    long long i000 = z0 + y0 + ix0;
    long long i001 = z0 + y0 + ix1;
    long long i010 = z0 + y1 + ix0;
    long long i011 = z0 + y1 + ix1;
    long long i100 = z1 + y0 + ix0;
    long long i101 = z1 + y0 + ix1;
    long long i110 = z1 + y1 + ix0;
    long long i111 = z1 + y1 + ix1;
    float wx0 = 1.0f - fx;
    float wy0 = 1.0f - fy;
    float wz0 = 1.0f - fz;

    const float* p0 = fld;
    float c00 = p0[i000] * wx0 + p0[i001] * fx;
    float c01 = p0[i010] * wx0 + p0[i011] * fx;
    float c10 = p0[i100] * wx0 + p0[i101] * fx;
    float c11 = p0[i110] * wx0 + p0[i111] * fx;
    *ox = (c00 * wy0 + c01 * fy) * wz0 + (c10 * wy0 + c11 * fy) * fz;

    const float* p1 = fld + vol;
    c00 = p1[i000] * wx0 + p1[i001] * fx;
    c01 = p1[i010] * wx0 + p1[i011] * fx;
    c10 = p1[i100] * wx0 + p1[i101] * fx;
    c11 = p1[i110] * wx0 + p1[i111] * fx;
    *oy = (c00 * wy0 + c01 * fy) * wz0 + (c10 * wy0 + c11 * fy) * fz;

    const float* p2 = fld + 2 * vol;
    c00 = p2[i000] * wx0 + p2[i001] * fx;
    c01 = p2[i010] * wx0 + p2[i011] * fx;
    c10 = p2[i100] * wx0 + p2[i101] * fx;
    c11 = p2[i110] * wx0 + p2[i111] * fx;
    *oz = (c00 * wy0 + c01 * fy) * wz0 + (c10 * wy0 + c11 * fy) * fz;
}

__device__ __forceinline__ void sample_zeros_2ch_cuda(
    const float* __restrict__ ch0,
    const float* __restrict__ ch1,
    float gx,
    float gy,
    float gz,
    int nz,
    int ny,
    int nx,
    float* o0,
    float* o1
) {
    if (!isfinite(gx) || !isfinite(gy) || !isfinite(gz) ||
        gx <= -1.0f || gx >= (float)nx ||
        gy <= -1.0f || gy >= (float)ny ||
        gz <= -1.0f || gz >= (float)nz) {
        *o0 = 0.0f;
        *o1 = 0.0f;
        return;
    }
    int ix0 = (int)floorf(gx);
    int iy0 = (int)floorf(gy);
    int iz0 = (int)floorf(gz);
    float fx = gx - (float)ix0;
    float fy = gy - (float)iy0;
    float fz = gz - (float)iz0;
    long long plane = (long long)ny * (long long)nx;
    float s0 = 0.0f;
    float s1 = 0.0f;
    for (int dz = 0; dz < 2; ++dz) {
        int iz = iz0 + dz;
        if (iz < 0 || iz >= nz) continue;
        float wz = dz ? fz : (1.0f - fz);
        long long zb = (long long)iz * plane;
        for (int dy = 0; dy < 2; ++dy) {
            int iy = iy0 + dy;
            if (iy < 0 || iy >= ny) continue;
            float wyz = wz * (dy ? fy : (1.0f - fy));
            long long yb = zb + (long long)iy * (long long)nx;
            for (int dx = 0; dx < 2; ++dx) {
                int ix = ix0 + dx;
                if (ix < 0 || ix >= nx) continue;
                float w = wyz * (dx ? fx : (1.0f - fx));
                long long idx = yb + ix;
                s0 += ch0[idx] * w;
                s1 += ch1[idx] * w;
            }
        }
    }
    *o0 = s0;
    *o1 = s1;
}

extern "C" __global__ void conv1d_3d_cf(
    const float* __restrict__ src,
    const float* __restrict__ weights,
    float* __restrict__ dst,
    int bc,
    int nz,
    int ny,
    int nx,
    int radius,
    int axis
) {
    long long tid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    long long plane = (long long)ny * (long long)nx;
    long long vol = (long long)nz * plane;
    long long total = (long long)bc * vol;
    if (tid >= total) return;

    long long rem = tid;
    int ix = (int)(rem % nx);
    rem /= nx;
    int iy = (int)(rem % ny);
    rem /= ny;
    int iz = (int)(rem % nz);
    long long b = rem / nz;

    float acc = 0.0f;
    if (axis == 0) {
        long long base = b * vol + (long long)iy * nx + ix;
        for (int k = -radius; k <= radius; ++k) {
            int cz = iz + k;
            cz = cz < 0 ? 0 : (cz >= nz ? nz - 1 : cz);
            acc += weights[k + radius] * src[base + (long long)cz * plane];
        }
    } else if (axis == 1) {
        long long base = (b * nz + iz) * plane + ix;
        for (int k = -radius; k <= radius; ++k) {
            int cy = iy + k;
            cy = cy < 0 ? 0 : (cy >= ny ? ny - 1 : cy);
            acc += weights[k + radius] * src[base + (long long)cy * nx];
        }
    } else {
        long long base = ((b * nz + iz) * ny + iy) * nx;
        for (int k = -radius; k <= radius; ++k) {
            int cx = ix + k;
            cx = cx < 0 ? 0 : (cx >= nx ? nx - 1 : cx);
            acc += weights[k + radius] * src[base + cx];
        }
    }
    dst[tid] = acc;
}

extern "C" __global__ void conv1d_3d_cf_tiled_x(
    const float* __restrict__ src,
    const float* __restrict__ weights,
    float* __restrict__ dst,
    int bc,
    int nz,
    int ny,
    int nx,
    int radius
) {
    __shared__ float s_w[49];
    __shared__ float s_row[304];

    int lid = (int)threadIdx.x;
    long long gid = (long long)blockIdx.x;
    long long n_rows = (long long)bc * (long long)nz * (long long)ny;
    long long n_tiles_x = ((long long)nx + 255LL) / 256LL;
    long long row = (n_tiles_x > 0) ? (gid / n_tiles_x) : n_rows;
    int tile_x0 = (n_tiles_x > 0) ? (int)(gid % n_tiles_x) * 256 : 0;

    int tap_len = 2 * radius + 1;
    if (lid < tap_len) {
        s_w[lid] = weights[lid];
    }
    if (row < n_rows && nx > 0) {
        long long row_base = row * (long long)nx;
        int span = 256 + 2 * radius;
        for (int i = lid; i < span; i += 256) {
            int gx = tile_x0 - radius + i;
            int cx = gx < 0 ? 0 : (gx >= nx ? nx - 1 : gx);
            s_row[i] = src[row_base + cx];
        }
    }
    __syncthreads();

    int ix = tile_x0 + lid;
    if (row < n_rows && ix < nx) {
        float acc = 0.0f;
        int center = lid + radius;
        for (int k = -radius; k <= radius; ++k) {
            acc += s_w[k + radius] * s_row[center + k];
        }
        dst[row * (long long)nx + ix] = acc;
    }
}

extern "C" __global__ void conv1d_3d_cf_tiled_yz(
    const float* __restrict__ src,
    const float* __restrict__ weights,
    float* __restrict__ dst,
    int bc,
    int nz,
    int ny,
    int nx,
    int radius,
    int axis
) {
    __shared__ float s_w[49];
    __shared__ float s_tile[56 * 33];

    int lid = (int)threadIdx.x;
    int lx = lid & 31;
    int la = lid >> 5;
    int tap_len = 2 * radius + 1;
    if (lid < tap_len) {
        s_w[lid] = weights[lid];
    }

    long long gid = (long long)blockIdx.x;
    long long n_tiles_x = ((long long)nx + 31LL) / 32LL;
    long long plane = (long long)ny * (long long)nx;

    if (axis == 1) {
        long long n_tiles_a = ((long long)ny + 7LL) / 8LL;
        long long n_outer = (long long)bc * (long long)nz;
        long long tx = (n_tiles_x > 0) ? (gid % n_tiles_x) : 0;
        long long tmp = (n_tiles_x > 0) ? (gid / n_tiles_x) : n_outer * n_tiles_a;
        long long ta = (n_tiles_a > 0) ? (tmp % n_tiles_a) : 0;
        long long bz = (n_tiles_a > 0) ? (tmp / n_tiles_a) : n_outer;
        int ix = (int)tx * 32 + lx;
        int iy0 = (int)ta * 8;
        if (bz < n_outer && ix < nx && ny > 0) {
            long long p_base = bz * plane + ix;
            int span = 8 + 2 * radius;
            for (int rl = la; rl < span; rl += 8) {
                int gy = iy0 - radius + rl;
                int cy = gy < 0 ? 0 : (gy >= ny ? ny - 1 : gy);
                s_tile[rl * 33 + lx] = src[p_base + (long long)cy * (long long)nx];
            }
        }
        __syncthreads();

        int iy = iy0 + la;
        if (bz < n_outer && ix < nx && iy < ny) {
            float acc = 0.0f;
            int center = la + radius;
            for (int k = -radius; k <= radius; ++k) {
                acc += s_w[k + radius] * s_tile[(center + k) * 33 + lx];
            }
            dst[bz * plane + (long long)iy * (long long)nx + ix] = acc;
        }
    } else {
        long long n_tiles_a = ((long long)nz + 7LL) / 8LL;
        long long n_outer = (long long)bc * (long long)ny;
        long long tx = (n_tiles_x > 0) ? (gid % n_tiles_x) : 0;
        long long tmp = (n_tiles_x > 0) ? (gid / n_tiles_x) : n_outer * n_tiles_a;
        long long ta = (n_tiles_a > 0) ? (tmp % n_tiles_a) : 0;
        long long outer = (n_tiles_a > 0) ? (tmp / n_tiles_a) : n_outer;
        int ix = (int)tx * 32 + lx;
        int iz0 = (int)ta * 8;
        long long vol = (long long)nz * plane;
        if (outer < n_outer && ix < nx && nz > 0) {
            long long b = outer / (long long)ny;
            long long iy = outer % (long long)ny;
            long long c_base = b * vol + iy * (long long)nx + ix;
            int span = 8 + 2 * radius;
            for (int rl = la; rl < span; rl += 8) {
                int gz = iz0 - radius + rl;
                int cz = gz < 0 ? 0 : (gz >= nz ? nz - 1 : gz);
                s_tile[rl * 33 + lx] = src[c_base + (long long)cz * plane];
            }
        }
        __syncthreads();

        int iz = iz0 + la;
        if (outer < n_outer && ix < nx && iz < nz) {
            long long b = outer / (long long)ny;
            long long iy = outer % (long long)ny;
            float acc = 0.0f;
            int center = la + radius;
            for (int k = -radius; k <= radius; ++k) {
                acc += s_w[k + radius] * s_tile[(center + k) * 33 + lx];
            }
            dst[b * vol + (long long)iz * plane + iy * (long long)nx + ix] = acc;
        }
    }
}

extern "C" __global__ void conv1d_3d_cl(
    const float* __restrict__ src,
    const float* __restrict__ weights,
    float* __restrict__ dst,
    int batch,
    int nz,
    int ny,
    int nx,
    int channels,
    int radius,
    int axis
) {
    long long tid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    long long row_s = (long long)nx * (long long)channels;
    long long plane_s = (long long)ny * row_s;
    long long vol_s = (long long)nz * plane_s;
    long long total = (long long)batch * vol_s;
    if (tid >= total) return;

    long long rem = tid;
    int c = (int)(rem % channels);
    rem /= channels;
    int ix = (int)(rem % nx);
    rem /= nx;
    int iy = (int)(rem % ny);
    rem /= ny;
    int iz = (int)(rem % nz);
    long long b = rem / nz;

    float acc = 0.0f;
    if (axis == 0) {
        long long base = b * vol_s + (long long)iy * row_s + (long long)ix * channels + c;
        for (int k = -radius; k <= radius; ++k) {
            int cz = iz + k;
            cz = cz < 0 ? 0 : (cz >= nz ? nz - 1 : cz);
            acc += weights[k + radius] * src[base + (long long)cz * plane_s];
        }
    } else if (axis == 1) {
        long long base = (b * nz + iz) * plane_s + (long long)ix * channels + c;
        for (int k = -radius; k <= radius; ++k) {
            int cy = iy + k;
            cy = cy < 0 ? 0 : (cy >= ny ? ny - 1 : cy);
            acc += weights[k + radius] * src[base + (long long)cy * row_s];
        }
    } else {
        long long base = ((b * nz + iz) * ny + iy) * row_s + c;
        for (int k = -radius; k <= radius; ++k) {
            int cx = ix + k;
            cx = cx < 0 ? 0 : (cx >= nx ? nx - 1 : cx);
            acc += weights[k + radius] * src[base + (long long)cx * channels];
        }
    }
    dst[tid] = acc;
}

extern "C" __global__ void direct_invert_residual_3d(
    const float* __restrict__ field,
    const float* __restrict__ v,
    const float* __restrict__ m_vox_inv_sp,
    float* __restrict__ err_out,
    float* __restrict__ snorm_out,
    float* __restrict__ block_stats_out,
    int nz,
    int ny,
    int nx
) {
    __shared__ float s_max[256];
    __shared__ float s_sum[256];

    int lid = (int)threadIdx.x;
    long long tid = (long long)blockIdx.x * 256LL + (long long)lid;
    long long n_vox = (long long)nz * (long long)ny * (long long)nx;

    float local_max = 0.0f;
    float local_sum = 0.0f;

    if (tid < n_vox) {
        int ix = (int)(tid % nx);
        long long t1 = tid / nx;
        int iy = (int)(t1 % ny);
        int iz = (int)(t1 / ny);

        float vx = v[tid];
        float vy = v[n_vox + tid];
        float vz = v[2 * n_vox + tid];

        bool zero_fast = false;
        if (vx == 0.0f && vy == 0.0f && vz == 0.0f) {
            float fx_c = field[tid];
            float fy_c = field[n_vox + tid];
            float fz_c = field[2 * n_vox + tid];
            if (fx_c == 0.0f && fy_c == 0.0f && fz_c == 0.0f) {
                err_out[tid] = 0.0f;
                err_out[n_vox + tid] = 0.0f;
                err_out[2 * n_vox + tid] = 0.0f;
                snorm_out[tid] = 0.0f;
                zero_fast = true;
            }
        }

        if (!zero_fast) {
            float gx = (float)ix + m_vox_inv_sp[0] * vx + m_vox_inv_sp[1] * vy + m_vox_inv_sp[2] * vz;
            float gy = (float)iy + m_vox_inv_sp[3] * vx + m_vox_inv_sp[4] * vy + m_vox_inv_sp[5] * vz;
            float gz = (float)iz + m_vox_inv_sp[6] * vx + m_vox_inv_sp[7] * vy + m_vox_inv_sp[8] * vz;

            float fx_v, fy_v, fz_v;
            sample_border_3ch_cuda(field, gx, gy, gz, nz, ny, nx, &fx_v, &fy_v, &fz_v);

            float ex = vx + fx_v;
            float ey = vy + fy_v;
            float ez = vz + fz_v;

            err_out[tid] = ex;
            err_out[n_vox + tid] = ey;
            err_out[2 * n_vox + tid] = ez;

            float dx = ex * m_vox_inv_sp[9];
            float dy = ey * m_vox_inv_sp[10];
            float dz = ez * m_vox_inv_sp[11];
            float sn = sqrtf(dx * dx + dy * dy + dz * dz);
            snorm_out[tid] = sn;
            local_max = sn;
            local_sum = sn;
        }
    }

    s_max[lid] = local_max;
    s_sum[lid] = local_sum;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (lid < s) {
            float a = s_max[lid];
            float b = s_max[lid + s];
            s_max[lid] = (isnan(b) || b > a) ? b : a;
            s_sum[lid] += s_sum[lid + s];
        }
        __syncthreads();
    }

    if (lid == 0) {
        long long bid = (long long)blockIdx.x;
        block_stats_out[2 * bid] = s_max[0];
        block_stats_out[2 * bid + 1] = s_sum[0];
    }
}

extern "C" __global__ void direct_invert_update_3d(
    float* __restrict__ v,
    const float* __restrict__ err,
    const float* __restrict__ snorm,
    int nz,
    int ny,
    int nx,
    double eps_d,
    double clip_threshold_d
) {
    long long tid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    long long n_vox = (long long)nz * (long long)ny * (long long)nx;
    if (tid >= n_vox) return;

    int ix = (int)(tid % nx);
    long long t1 = tid / nx;
    int iy = (int)(t1 % ny);
    int iz = (int)(t1 / ny);

    if (ix == 0 || ix == nx - 1 || iy == 0 || iy == ny - 1 || iz == 0 || iz == nz - 1) {
        v[tid] = 0.0f;
        v[n_vox + tid] = 0.0f;
        v[2 * n_vox + tid] = 0.0f;
        return;
    }

    float eps = (float)eps_d;
    float clip_threshold = (float)clip_threshold_d;
    float sn = snorm[tid];
    float denom = sn < 1e-10f ? 1e-10f : sn;
    float clip_scale = (sn > clip_threshold) ? (clip_threshold / denom) : 1.0f;
    float factor = eps * clip_scale;

    v[tid] -= factor * err[tid];
    v[n_vox + tid] -= factor * err[n_vox + tid];
    v[2 * n_vox + tid] -= factor * err[2 * n_vox + tid];
}

extern "C" __global__ void direct_invert_residual_guarded_3d(
    const float* __restrict__ field,
    const float* __restrict__ v,
    const float* __restrict__ m_vox_inv_sp,
    const float* __restrict__ state,
    float* __restrict__ err_out,
    float* __restrict__ snorm_out,
    float* __restrict__ block_stats_out,
    int nz,
    int ny,
    int nx,
    int iteration
) {
    if (iteration > 0 && state[2] < 0.5f) return;

    __shared__ float s_max[256];
    __shared__ float s_sum[256];

    int lid = (int)threadIdx.x;
    long long tid = (long long)blockIdx.x * 256LL + (long long)lid;
    long long n_vox = (long long)nz * (long long)ny * (long long)nx;

    float local_max = 0.0f;
    float local_sum = 0.0f;

    if (tid < n_vox) {
        int ix = (int)(tid % nx);
        long long t1 = tid / nx;
        int iy = (int)(t1 % ny);
        int iz = (int)(t1 / ny);

        float vx = v[tid];
        float vy = v[n_vox + tid];
        float vz = v[2 * n_vox + tid];

        bool zero_fast = false;
        if (vx == 0.0f && vy == 0.0f && vz == 0.0f) {
            float fx_c = field[tid];
            float fy_c = field[n_vox + tid];
            float fz_c = field[2 * n_vox + tid];
            if (fx_c == 0.0f && fy_c == 0.0f && fz_c == 0.0f) {
                err_out[tid] = 0.0f;
                err_out[n_vox + tid] = 0.0f;
                err_out[2 * n_vox + tid] = 0.0f;
                snorm_out[tid] = 0.0f;
                zero_fast = true;
            }
        }

        if (!zero_fast) {
            float gx = (float)ix + m_vox_inv_sp[0] * vx + m_vox_inv_sp[1] * vy + m_vox_inv_sp[2] * vz;
            float gy = (float)iy + m_vox_inv_sp[3] * vx + m_vox_inv_sp[4] * vy + m_vox_inv_sp[5] * vz;
            float gz = (float)iz + m_vox_inv_sp[6] * vx + m_vox_inv_sp[7] * vy + m_vox_inv_sp[8] * vz;

            float fx_v, fy_v, fz_v;
            sample_border_3ch_cuda(field, gx, gy, gz, nz, ny, nx, &fx_v, &fy_v, &fz_v);

            float ex = vx + fx_v;
            float ey = vy + fy_v;
            float ez = vz + fz_v;

            err_out[tid] = ex;
            err_out[n_vox + tid] = ey;
            err_out[2 * n_vox + tid] = ez;

            float dx = ex * m_vox_inv_sp[9];
            float dy = ey * m_vox_inv_sp[10];
            float dz = ez * m_vox_inv_sp[11];
            float sn = sqrtf(dx * dx + dy * dy + dz * dz);
            snorm_out[tid] = sn;
            local_max = sn;
            local_sum = sn;
        }
    }

    s_max[lid] = local_max;
    s_sum[lid] = local_sum;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (lid < s) {
            float a = s_max[lid];
            float b = s_max[lid + s];
            s_max[lid] = (isnan(b) || b > a) ? b : a;
            s_sum[lid] += s_sum[lid + s];
        }
        __syncthreads();
    }

    if (lid == 0) {
        long long bid = (long long)blockIdx.x;
        block_stats_out[2 * bid] = s_max[0];
        block_stats_out[2 * bid + 1] = s_sum[0];
    }
}

extern "C" __global__ void direct_invert_reduce_state_3d(
    const float* __restrict__ block_stats,
    float* __restrict__ state,
    int n_blocks,
    double mean_denom_d,
    double max_thresh_d,
    double mean_thresh_d,
    int iteration
) {
    int lid = (int)threadIdx.x;
    if (iteration > 0 && state[2] < 0.5f) {
        if (lid == 0) {
            state[1] = 0.0f;
            state[2] = 0.0f;
        }
        return;
    }

    __shared__ float s_max[256];
    __shared__ float s_sum[256];

    float local_max = 0.0f;
    float local_sum = 0.0f;
    for (int b = lid; b < n_blocks; b += 256) {
        float bm = block_stats[2 * b];
        float bs = block_stats[2 * b + 1];
        local_max = (isnan(bm) || bm > local_max) ? bm : local_max;
        local_sum += bs;
    }

    s_max[lid] = local_max;
    s_sum[lid] = local_sum;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (lid < s) {
            float a = s_max[lid];
            float b = s_max[lid + s];
            s_max[lid] = (isnan(b) || b > a) ? b : a;
            s_sum[lid] += s_sum[lid + s];
        }
        __syncthreads();
    }

    if (lid == 0) {
        float max_err = s_max[0];
        float mean_err = s_sum[0] / (float)mean_denom_d;
        state[0] = max_err;
        state[1] = 1.0f;
        bool converged = (max_err <= (float)max_thresh_d) || (mean_err <= (float)mean_thresh_d);
        state[2] = converged ? 0.0f : 1.0f;
    }
}

extern "C" __global__ void direct_invert_update_state_3d(
    float* __restrict__ v,
    const float* __restrict__ err,
    const float* __restrict__ snorm,
    const float* __restrict__ state,
    int nz,
    int ny,
    int nx,
    double eps_d
) {
    if (state[1] < 0.5f) return;

    long long tid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    long long n_vox = (long long)nz * (long long)ny * (long long)nx;
    if (tid >= n_vox) return;

    int ix = (int)(tid % nx);
    long long t1 = tid / nx;
    int iy = (int)(t1 % ny);
    int iz = (int)(t1 / ny);

    if (ix == 0 || ix == nx - 1 || iy == 0 || iy == ny - 1 || iz == 0 || iz == nz - 1) {
        v[tid] = 0.0f;
        v[n_vox + tid] = 0.0f;
        v[2 * n_vox + tid] = 0.0f;
        return;
    }

    float sn = snorm[tid];
    if (sn == 0.0f) return;
    float eps = (float)eps_d;
    float clip_threshold = eps * state[0];
    float denom = sn < 1e-10f ? 1e-10f : sn;
    float clip_scale = (sn > clip_threshold) ? (clip_threshold / denom) : 1.0f;
    float factor = eps * clip_scale;

    v[tid] -= factor * err[tid];
    v[n_vox + tid] -= factor * err[n_vox + tid];
    v[2 * n_vox + tid] -= factor * err[2 * n_vox + tid];
}

extern "C" __global__ void direct_advect_3d(
    float* __restrict__ inv_field,
    const float* __restrict__ inv_inc,
    const float* __restrict__ white_prob,
    const float* __restrict__ white_contour,
    const float* __restrict__ gray_mask,
    const float* __restrict__ active,
    const float* __restrict__ m_vox_inv_sp,
    float* __restrict__ integrated,
    float* __restrict__ velocity,
    float* __restrict__ thickness,
    float* __restrict__ hit,
    float* __restrict__ total,
    float* __restrict__ warped_white_out,
    int nz,
    int ny,
    int nx,
    int point
) {
    long long tid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    long long n_vox = (long long)nz * (long long)ny * (long long)nx;
    if (tid >= n_vox) return;

    int ix = (int)(tid % nx);
    long long t1 = tid / nx;
    int iy = (int)(t1 % ny);
    int iz = (int)(t1 / ny);

    float act = active[tid];
    float ivx = inv_field[tid];
    float ivy = inv_field[n_vox + tid];
    float ivz = inv_field[2 * n_vox + tid];

    bool zero_adv = (act == 0.0f) && (ivx == 0.0f) && (ivy == 0.0f) && (ivz == 0.0f) &&
                    (inv_inc[tid] == 0.0f) && (inv_inc[n_vox + tid] == 0.0f) && (inv_inc[2 * n_vox + tid] == 0.0f);
    if (zero_adv) {
        warped_white_out[tid] = white_prob[tid];
        if (point == 0) {
            hit[tid] = 0.0f;
            thickness[tid] = 0.0f;
            total[tid] = 0.0f;
            integrated[tid] = 0.0f;
            integrated[n_vox + tid] = 0.0f;
            integrated[2 * n_vox + tid] = 0.0f;
            velocity[tid] = 0.0f;
            velocity[n_vox + tid] = 0.0f;
            velocity[2 * n_vox + tid] = 0.0f;
        }
        return;
    }

    float cgx = (float)ix + m_vox_inv_sp[0] * ivx + m_vox_inv_sp[1] * ivy + m_vox_inv_sp[2] * ivz;
    float cgy = (float)iy + m_vox_inv_sp[3] * ivx + m_vox_inv_sp[4] * ivy + m_vox_inv_sp[5] * ivz;
    float cgz = (float)iz + m_vox_inv_sp[6] * ivx + m_vox_inv_sp[7] * ivy + m_vox_inv_sp[8] * ivz;

    float sdx, sdy, sdz;
    sample_border_3ch_cuda(inv_inc, cgx, cgy, cgz, nz, ny, nx, &sdx, &sdy, &sdz);

    float nvx = ivx + sdx;
    float nvy = ivy + sdy;
    float nvz = ivz + sdz;

    float igx = (float)ix + m_vox_inv_sp[0] * nvx + m_vox_inv_sp[1] * nvy + m_vox_inv_sp[2] * nvz;
    float igy = (float)iy + m_vox_inv_sp[3] * nvx + m_vox_inv_sp[4] * nvy + m_vox_inv_sp[5] * nvz;
    float igz = (float)iz + m_vox_inv_sp[6] * nvx + m_vox_inv_sp[7] * nvy + m_vox_inv_sp[8] * nvz;

    warped_white_out[tid] = sample_border_1ch_cuda(white_prob, igx, igy, igz, nz, ny, nx);

    if (point == 0) {
        float ux = integrated[tid];
        float uy = integrated[n_vox + tid];
        float uz = integrated[2 * n_vox + tid];
        float norm = sqrtf(ux * ux + uy * uy + uz * uz);
        float wc = white_contour[tid];
        float th = norm * wc;
        hit[tid] = wc;
        thickness[tid] = th;
        total[tid] = th;
        integrated[tid] = 0.0f;
        integrated[n_vox + tid] = 0.0f;
        integrated[2 * n_vox + tid] = 0.0f;
        velocity[tid] *= act;
        velocity[n_vox + tid] *= act;
        velocity[2 * n_vox + tid] *= act;
    } else {
        float gm = gray_mask[tid];
        if (gm != 0.0f) {
            float wc_s, th_s;
            sample_zeros_2ch_cuda(white_contour, thickness, igx, igy, igz, nz, ny, nx, &wc_s, &th_s);
            hit[tid] += wc_s * gm;
            total[tid] += th_s * gm;
        }
        integrated[tid] *= act;
        integrated[n_vox + tid] *= act;
        integrated[2 * n_vox + tid] *= act;
    }

    inv_field[tid] = nvx * act;
    inv_field[n_vox + tid] = nvy * act;
    inv_field[2 * n_vox + tid] = nvz * act;
}

extern "C" __global__ void direct_grad_force_3d(
    const float* __restrict__ smoothed_white,
    const float* __restrict__ warped_white,
    const float* __restrict__ gray_prob,
    const float* __restrict__ gray_mask,
    const float* __restrict__ m_vox_inv_sp,
    float* __restrict__ fwd_inc,
    float* __restrict__ energy_blocks_out,
    int nz,
    int ny,
    int nx,
    double grad_step_d
) {
    __shared__ float s_sum[256];

    int lid = (int)threadIdx.x;
    long long tid = (long long)blockIdx.x * 256LL + (long long)lid;
    long long n_vox = (long long)nz * (long long)ny * (long long)nx;
    float local_e = 0.0f;

    if (tid < n_vox) {
        float gm = gray_mask[tid];
        float ww = warped_white[tid];
        float gp = gray_prob[tid];
        float delta = ww - gp;

        if (gm != 0.0f) {
            local_e = abs_f32_cuda(delta) * gm;

            int ix = (int)(tid % nx);
            long long t1 = tid / nx;
            int iy = (int)(t1 % ny);
            int iz = (int)(t1 / ny);
            long long plane = (long long)ny * (long long)nx;

            float inv_sx = m_vox_inv_sp[9];
            float inv_sy = m_vox_inv_sp[10];
            float inv_sz = m_vox_inv_sp[11];

            float gx = 0.0f;
            if (nx > 1) {
                if (ix == 0) gx = (smoothed_white[tid + 1] - smoothed_white[tid]) * inv_sx;
                else if (ix == nx - 1) gx = (smoothed_white[tid] - smoothed_white[tid - 1]) * inv_sx;
                else gx = (smoothed_white[tid + 1] - smoothed_white[tid - 1]) * (0.5f * inv_sx);
            }

            float gy = 0.0f;
            if (ny > 1) {
                if (iy == 0) gy = (smoothed_white[tid + nx] - smoothed_white[tid]) * inv_sy;
                else if (iy == ny - 1) gy = (smoothed_white[tid] - smoothed_white[tid - nx]) * inv_sy;
                else gy = (smoothed_white[tid + nx] - smoothed_white[tid - nx]) * (0.5f * inv_sy);
            }

            float gz = 0.0f;
            if (nz > 1) {
                if (iz == 0) gz = (smoothed_white[tid + plane] - smoothed_white[tid]) * inv_sz;
                else if (iz == nz - 1) gz = (smoothed_white[tid] - smoothed_white[tid - plane]) * inv_sz;
                else gz = (smoothed_white[tid + plane] - smoothed_white[tid - plane]) * (0.5f * inv_sz);
            }

            float norm = sqrtf(gx * gx + gy * gy + gz * gz);
            if (norm > 1e-3f) {
                float inv_n = 1.0f / norm;
                gx *= inv_n;
                gy *= inv_n;
                gz *= inv_n;
            } else {
                gx = 0.0f;
                gy = 0.0f;
                gz = 0.0f;
            }

            float speed = -delta * gp * gm * (float)grad_step_d;
            fwd_inc[tid] += sanitize_nan_inf_cuda(gx * speed);
            fwd_inc[n_vox + tid] += sanitize_nan_inf_cuda(gy * speed);
            fwd_inc[2 * n_vox + tid] += sanitize_nan_inf_cuda(gz * speed);
        } else if (!isfinite(delta)) {
            local_e = abs_f32_cuda(delta) * gm;
        }
    }

    s_sum[lid] = local_e;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (lid < s) {
            s_sum[lid] += s_sum[lid + s];
        }
        __syncthreads();
    }

    if (lid == 0) {
        energy_blocks_out[blockIdx.x] = s_sum[0];
    }
}
"""


def custom_kernels_enabled() -> bool:
    """Return False when ANTSTORCH_DISABLE_CUSTOM_KERNELS disables custom Metal/CUDA kernels."""
    val = os.environ.get("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "0").strip().lower()
    return val not in ("1", "true", "yes", "on")


def _can_use_3d_f32_kernel(*tensors: Tensor) -> bool:
    if not custom_kernels_enabled() or not tensors:
        return False
    dev = tensors[0].device
    if dev.type not in ("mps", "cuda"):
        return False
    grad_on = torch.is_grad_enabled()
    for t in tensors:
        if t.device != dev or t.dtype != torch.float32:
            return False
        if grad_on and t.requires_grad:
            return False
        if t.numel() <= 0 or t.numel() >= 2**31:
            return False
    return True


def _get_msl_library():
    if "direct_3d" in _MSL_CACHE:
        return _MSL_CACHE["direct_3d"]
    if not hasattr(torch.mps, "compile_shader"):
        _MSL_CACHE["direct_3d"] = None
        return None
    try:
        lib = torch.mps.compile_shader(_MSL_SOURCE)
    except Exception:
        lib = None
    _MSL_CACHE["direct_3d"] = lib
    return lib


def _get_cuda_kernel(device: torch.device, kernel_name: str):
    dev_idx = 0 if device.index is None else int(device.index)
    key = (dev_idx, kernel_name)
    if key in _CUDA_CACHE:
        return _CUDA_CACHE[key]
    if not hasattr(torch.cuda, "_compile_kernel"):
        _CUDA_CACHE[key] = None
        return None
    try:
        with torch.cuda.device(dev_idx):
            kern = torch.cuda._compile_kernel(_CUDA_SOURCE, kernel_name)
    except Exception:
        kern = None
    _CUDA_CACHE[key] = kern
    return kern


def _resolve_gaussian_sigma_list(
    sigma,
    spacing: Optional[Sequence[float]],
    sigma_mode: str,
    num_spatial: int = 3,
) -> list[float]:
    if isinstance(sigma, (tuple, list)):
        return [float(s) for s in sigma]
    if sigma_mode == "physical" and spacing is not None:
        spacing_rev = tuple(reversed(spacing))
        return [float(np.clip(float(sigma) / float(sp), 0.5, 10.0)) for sp in spacing_rev]
    return [float(sigma)] * num_spatial


def fused_separable_gaussian_cf_3d(
    x: Tensor,
    sigma,
    spacing: Optional[Sequence[float]] = None,
    sigma_mode: str = "voxel",
    maximum_error: Optional[float] = None,
    *,
    out: Optional[Tensor] = None,
    scratch: Optional[Tensor] = None,
) -> Optional[Tensor]:
    """Zero-transpose 3-D discrete Bessel Gaussian on channel-first ``(B, C, Z, Y, X)`` float32 tensors."""
    if x.ndim != 5 or not _can_use_3d_f32_kernel(x):
        return None

    sigma_list = _resolve_gaussian_sigma_list(sigma, spacing, sigma_mode, 3)
    active_axes = [(ax, s) for ax, s in enumerate(sigma_list) if s > 0.0]
    if not active_axes:
        if out is not None:
            out.copy_(x)
            return out
        return x

    dev = x.device
    kern_tx = None
    kern_tyz = None
    if dev.type == "mps":
        lib = _get_msl_library()
        if lib is None:
            return None
    else:
        kern = _get_cuda_kernel(dev, "conv1d_3d_cf")
        if kern is None:
            return None
        kern_tx = _get_cuda_kernel(dev, "conv1d_3d_cf_tiled_x")
        kern_tyz = _get_cuda_kernel(dev, "conv1d_3d_cf_tiled_yz")

    from ..syn.core.smoothing import get_cached_gaussian_kernel_1d

    src = x if x.is_contiguous() else x.contiguous()
    B, C, nz, ny, nx = (int(v) for v in src.shape)
    bc = B * C
    total = bc * nz * ny * nx
    n_blocks = (total + _BLOCK_SIZE - 1) // _BLOCK_SIZE

    dst_final = out if (out is not None and out.is_contiguous() and out.shape == src.shape) else torch.empty_like(src)
    n_passes = len(active_axes)
    if n_passes >= 2:
        tmp = (
            scratch
            if (scratch is not None and scratch.is_contiguous() and scratch.shape == src.shape and scratch.data_ptr() != dst_final.data_ptr())
            else torch.empty_like(src)
        )
    else:
        tmp = dst_final

    # Choose ping-pong targets so the final pass always lands directly in dst_final:
    # 1 pass: src -> dst_final
    # 2 passes: src -> tmp -> dst_final
    # 3 passes: src -> dst_final -> tmp -> dst_final (safe when src is not dst_final; if src aliases dst_final, use extra copy)
    if n_passes == 3 and src.data_ptr() == dst_final.data_ptr():
        src = src.clone()

    cur_in = src
    for pass_idx, (ax, sig) in enumerate(active_axes):
        remaining = n_passes - 1 - pass_idx
        cur_out = dst_final if (remaining % 2 == 0) else tmp
        w_1d = get_cached_gaussian_kernel_1d(sig, dev, torch.float32, maximum_error=maximum_error).contiguous()
        radius = int(w_1d.numel() // 2)
        ax_i = int(ax)
        if radius <= 24 and total > 0:
            if ax_i == 2:
                n_grp = bc * nz * ny * ((nx + 255) // 256)
                if dev.type == "mps":
                    lib.conv1d_3d_cf_tiled_x(
                        cur_in, w_1d, cur_out, bc, nz, ny, nx, radius,
                        threads=[n_grp * _BLOCK_SIZE], group_size=[_BLOCK_SIZE],
                    )
                elif kern_tx is not None:
                    kern_tx(
                        grid=(n_grp, 1, 1),
                        block=(_BLOCK_SIZE, 1, 1),
                        args=[cur_in, w_1d, cur_out, bc, nz, ny, nx, radius],
                    )
                else:
                    kern(
                        grid=(n_blocks, 1, 1),
                        block=(_BLOCK_SIZE, 1, 1),
                        args=[cur_in, w_1d, cur_out, bc, nz, ny, nx, radius, ax_i],
                    )
            else:
                n_tx = (nx + 31) // 32
                n_grp = (bc * nz * ((ny + 7) // 8) * n_tx) if ax_i == 1 else (bc * ny * ((nz + 7) // 8) * n_tx)
                if dev.type == "mps":
                    lib.conv1d_3d_cf_tiled_yz(
                        cur_in, w_1d, cur_out, bc, nz, ny, nx, radius, ax_i,
                        threads=[n_grp * _BLOCK_SIZE], group_size=[_BLOCK_SIZE],
                    )
                elif kern_tyz is not None:
                    kern_tyz(
                        grid=(n_grp, 1, 1),
                        block=(_BLOCK_SIZE, 1, 1),
                        args=[cur_in, w_1d, cur_out, bc, nz, ny, nx, radius, ax_i],
                    )
                else:
                    kern(
                        grid=(n_blocks, 1, 1),
                        block=(_BLOCK_SIZE, 1, 1),
                        args=[cur_in, w_1d, cur_out, bc, nz, ny, nx, radius, ax_i],
                    )
        elif dev.type == "mps":
            lib.conv1d_3d_cf(
                cur_in, w_1d, cur_out, bc, nz, ny, nx, radius, ax_i,
                threads=[n_blocks * _BLOCK_SIZE], group_size=[_BLOCK_SIZE],
            )
        else:
            kern(
                grid=(n_blocks, 1, 1),
                block=(_BLOCK_SIZE, 1, 1),
                args=[cur_in, w_1d, cur_out, bc, nz, ny, nx, radius, ax_i],
            )
        cur_in = cur_out

    if out is not None and out.data_ptr() != dst_final.data_ptr():
        out.copy_(dst_final)
        return out
    return dst_final


def fused_separable_gaussian_cl_3d(
    grid: Tensor,
    sigma,
    spacing: Optional[Sequence[float]] = None,
    sigma_mode: str = "voxel",
    maximum_error: Optional[float] = None,
    *,
    out: Optional[Tensor] = None,
    scratch: Optional[Tensor] = None,
) -> Optional[Tensor]:
    """Zero-transpose 3-D discrete Bessel Gaussian on channel-last ``(B, Z, Y, X, C)`` float32 tensors."""
    if grid.ndim != 5 or not _can_use_3d_f32_kernel(grid):
        return None

    sigma_list = _resolve_gaussian_sigma_list(sigma, spacing, sigma_mode, 3)
    active_axes = [(ax, s) for ax, s in enumerate(sigma_list) if s > 0.0]
    if not active_axes:
        if out is not None:
            out.copy_(grid)
            return out
        return grid

    dev = grid.device
    if dev.type == "mps":
        lib = _get_msl_library()
        if lib is None:
            return None
    else:
        kern = _get_cuda_kernel(dev, "conv1d_3d_cl")
        if kern is None:
            return None

    from ..syn.core.smoothing import get_cached_gaussian_kernel_1d

    src = grid if grid.is_contiguous() else grid.contiguous()
    B, nz, ny, nx, C = (int(v) for v in src.shape)
    total = B * nz * ny * nx * C
    n_blocks = (total + _BLOCK_SIZE - 1) // _BLOCK_SIZE

    dst_final = out if (out is not None and out.is_contiguous() and out.shape == src.shape) else torch.empty_like(src)
    n_passes = len(active_axes)
    if n_passes >= 2:
        tmp = (
            scratch
            if (scratch is not None and scratch.is_contiguous() and scratch.shape == src.shape and scratch.data_ptr() != dst_final.data_ptr())
            else torch.empty_like(src)
        )
    else:
        tmp = dst_final

    if n_passes == 3 and src.data_ptr() == dst_final.data_ptr():
        src = src.clone()

    cur_in = src
    for pass_idx, (ax, sig) in enumerate(active_axes):
        remaining = n_passes - 1 - pass_idx
        cur_out = dst_final if (remaining % 2 == 0) else tmp
        w_1d = get_cached_gaussian_kernel_1d(sig, dev, torch.float32, maximum_error=maximum_error).contiguous()
        radius = int(w_1d.numel() // 2)
        if dev.type == "mps":
            lib.conv1d_3d_cl(
                cur_in, w_1d, cur_out, B, nz, ny, nx, C, radius, int(ax),
                threads=[n_blocks * _BLOCK_SIZE], group_size=[_BLOCK_SIZE],
            )
        else:
            kern(
                grid=(n_blocks, 1, 1),
                block=(_BLOCK_SIZE, 1, 1),
                args=[cur_in, w_1d, cur_out, B, nz, ny, nx, C, radius, int(ax)],
            )
        cur_in = cur_out

    if out is not None and out.data_ptr() != dst_final.data_ptr():
        out.copy_(dst_final)
        return out
    return dst_final


def fused_direct_invert_3d(
    field: Tensor,
    v: Tensor,
    ctx,
    iterations: int,
    max_error_threshold: float,
    mean_error_threshold: float,
    mean_denom: float,
) -> Optional[Tensor]:
    """Fused 3-D fixed-point displacement field inversion updating ``v`` in-place."""
    if field.ndim != 5 or v.ndim != 5 or field.shape[0] != 1 or field.shape[1] != 3:
        return None
    if not _can_use_3d_f32_kernel(field, v):
        return None
    if not field.is_contiguous():
        field = field.contiguous()
    if not v.is_contiguous():
        return None

    dev = field.device
    if dev.type == "mps":
        lib = _get_msl_library()
        if lib is None:
            return None
        res_fn = lib.direct_invert_residual_guarded_3d
        red_fn = lib.direct_invert_reduce_state_3d
        upd_fn = lib.direct_invert_update_state_3d
    else:
        res_fn = _get_cuda_kernel(dev, "direct_invert_residual_guarded_3d")
        red_fn = _get_cuda_kernel(dev, "direct_invert_reduce_state_3d")
        upd_fn = _get_cuda_kernel(dev, "direct_invert_update_state_3d")
        if res_fn is None or red_fn is None or upd_fn is None:
            return None

    ctx._ensure_fused_workspace()
    _, _, nz, ny, nx = (int(s) for s in field.shape)
    n_vox = nz * ny * nx
    n_blocks = (n_vox + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    err_buf = ctx._error_buf
    snorm_buf = ctx._scalar_buf
    stats_buf = ctx._block_stats_buf
    state_buf = ctx._invert_state_buf
    m_vox_inv_sp = ctx._m_vox_inv_sp_buf

    mean_denom_f = float(mean_denom)
    max_thresh_f = float(max_error_threshold)
    mean_thresh_f = float(mean_error_threshold)

    for iteration in range(iterations):
        epsilon = 0.75 if iteration == 0 else 0.5
        if dev.type == "mps":
            res_fn(
                field, v, m_vox_inv_sp, state_buf, err_buf, snorm_buf, stats_buf, nz, ny, nx, iteration,
                threads=[n_blocks * _BLOCK_SIZE], group_size=[_BLOCK_SIZE],
            )
            red_fn(
                stats_buf, state_buf, n_blocks, mean_denom_f, max_thresh_f, mean_thresh_f, iteration,
                threads=[_BLOCK_SIZE], group_size=[_BLOCK_SIZE],
            )
            upd_fn(
                v, err_buf, snorm_buf, state_buf, nz, ny, nx, float(epsilon),
                threads=[n_blocks * _BLOCK_SIZE], group_size=[_BLOCK_SIZE],
            )
        else:
            res_fn(
                grid=(n_blocks, 1, 1),
                block=(_BLOCK_SIZE, 1, 1),
                args=[field, v, m_vox_inv_sp, state_buf, err_buf, snorm_buf, stats_buf, nz, ny, nx, iteration],
            )
            red_fn(
                grid=(1, 1, 1),
                block=(_BLOCK_SIZE, 1, 1),
                args=[stats_buf, state_buf, n_blocks, mean_denom_f, max_thresh_f, mean_thresh_f, iteration],
            )
            upd_fn(
                grid=(n_blocks, 1, 1),
                block=(_BLOCK_SIZE, 1, 1),
                args=[v, err_buf, snorm_buf, state_buf, nz, ny, nx, float(epsilon)],
            )
        if (iteration in (1, 3, 7, 11) and (iteration + 1 < iterations)):
            if float(state_buf[2].item()) < 0.5:
                break

    return v


def fused_direct_advect_3d(
    inverse_field: Tensor,
    inverse_increment: Tensor,
    white_probability: Tensor,
    white_contour: Tensor,
    gray_mask: Tensor,
    active: Tensor,
    integrated: Tensor,
    velocity: Tensor,
    thickness: Tensor,
    hit: Tensor,
    total: Tensor,
    warped_white_out: Tensor,
    ctx,
    point: int,
) -> bool:
    """Fused DiReCT semi-Lagrangian advection, probability/contour/thickness sampling, and active masking."""
    tensors = (
        inverse_field, inverse_increment, white_probability, white_contour,
        gray_mask, active, integrated, velocity, thickness, hit, total, warped_white_out,
    )
    if inverse_field.ndim != 5 or inverse_field.shape[0] != 1 or inverse_field.shape[1] != 3:
        return False
    if not _can_use_3d_f32_kernel(*tensors):
        return False
    if not all(t.is_contiguous() for t in tensors):
        return False

    dev = inverse_field.device
    if dev.type == "mps":
        lib = _get_msl_library()
        if lib is None:
            return False
        adv_fn = lib.direct_advect_3d
    else:
        adv_fn = _get_cuda_kernel(dev, "direct_advect_3d")
        if adv_fn is None:
            return False

    ctx._ensure_fused_workspace()
    _, _, nz, ny, nx = (int(s) for s in inverse_field.shape)
    n_vox = nz * ny * nx
    n_blocks = (n_vox + _BLOCK_SIZE - 1) // _BLOCK_SIZE

    if dev.type == "mps":
        adv_fn(
            inverse_field, inverse_increment, white_probability, white_contour,
            gray_mask, active, ctx._m_vox_inv_sp_buf, integrated, velocity,
            thickness, hit, total, warped_white_out, nz, ny, nx, int(point),
            threads=[n_blocks * _BLOCK_SIZE], group_size=[_BLOCK_SIZE],
        )
    else:
        adv_fn(
            grid=(n_blocks, 1, 1),
            block=(_BLOCK_SIZE, 1, 1),
            args=[
                inverse_field, inverse_increment, white_probability, white_contour,
                gray_mask, active, ctx._m_vox_inv_sp_buf, integrated, velocity,
                thickness, hit, total, warped_white_out, nz, ny, nx, int(point),
            ],
        )
    return True


def fused_direct_grad_force_3d(
    warped_white: Tensor,
    gray_probability: Tensor,
    gray_mask: Tensor,
    forward_increment: Tensor,
    energy: Tensor,
    ctx,
    *,
    smoothing_sigma: float,
    gradient_step: float,
) -> bool:
    """Fused physical Gaussian smoothing + normalized finite-difference gradient + Demons force + energy."""
    tensors = (warped_white, gray_probability, gray_mask, forward_increment)
    if warped_white.ndim != 5 or forward_increment.shape[1] != 3:
        return False
    if not _can_use_3d_f32_kernel(*tensors):
        return False
    if not all(t.is_contiguous() for t in tensors):
        return False

    dev = warped_white.device
    if dev.type == "mps":
        lib = _get_msl_library()
        if lib is None:
            return False
        gf_fn = lib.direct_grad_force_3d
    else:
        gf_fn = _get_cuda_kernel(dev, "direct_grad_force_3d")
        if gf_fn is None:
            return False

    ctx._ensure_fused_workspace()
    smoothed = fused_separable_gaussian_cf_3d(
        warped_white,
        sigma=smoothing_sigma,
        spacing=ctx.domain.spacing,
        sigma_mode="physical",
        out=ctx._smooth_buf,
        scratch=ctx._gauss_scratch_1ch,
    )
    if smoothed is None:
        return False

    _, _, nz, ny, nx = (int(s) for s in warped_white.shape)
    n_vox = nz * ny * nx
    n_blocks = (n_vox + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    ebuf = ctx._energy_blocks_buf

    if dev.type == "mps":
        gf_fn(
            smoothed, warped_white, gray_probability, gray_mask,
            ctx._m_vox_inv_sp_buf, forward_increment, ebuf,
            nz, ny, nx, float(gradient_step),
            threads=[n_blocks * _BLOCK_SIZE], group_size=[_BLOCK_SIZE],
        )
    else:
        gf_fn(
            grid=(n_blocks, 1, 1),
            block=(_BLOCK_SIZE, 1, 1),
            args=[
                smoothed, warped_white, gray_probability, gray_mask,
                ctx._m_vox_inv_sp_buf, forward_increment, ebuf,
                nz, ny, nx, float(gradient_step),
            ],
        )

    energy.add_(ebuf[:n_blocks].sum())
    return True
