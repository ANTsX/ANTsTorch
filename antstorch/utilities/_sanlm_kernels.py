"""Dual-backend (Apple MPS Metal + NVIDIA CUDA NVRTC) fused float32 3-D SANLM kernels."""

from __future__ import annotations

import os
import threading
from typing import Optional, Tuple

import torch
from torch import Tensor

from .._aot import get_aot_op

_CACHE_LOCK = threading.Lock()
_MSL_CACHE: dict[str, object] = {}
_CUDA_CACHE: dict[Tuple[int, str], object] = {}
_BLOCK_SIZE = 256
_MAX_PATCH_ELEMENTS = 27


_MSL_SANLM_3D = r"""
#include <metal_stdlib>
using namespace metal;

inline float sanlm_inf_msl() {
    union { unsigned int u; float f; } cvt;
    cvt.u = 0x7f800000u;
    return cvt.f;
}

kernel void sanlm_min_dist_3d(
    device const float* tensor [[buffer(0)]],
    device const float* mean_t [[buffer(1)]],
    device const float* var_t [[buffer(2)]],
    device const float* local_noise_var [[buffer(3)]],
    device const float* max_val [[buffer(4)]],
    device float* min_dist_out [[buffer(5)]],
    constant int& B [[buffer(6)]],
    constant int& nz [[buffer(7)]],
    constant int& ny [[buffer(8)]],
    constant int& nx [[buffer(9)]],
    constant int& rz [[buffer(10)]],
    constant int& ry [[buffer(11)]],
    constant int& rx [[buffer(12)]],
    constant float& eps [[buffer(13)]],
    constant float& mean_t_th [[buffer(14)]],
    constant float& mean_t_inv [[buffer(15)]],
    constant float& var_t_th [[buffer(16)]],
    constant float& var_t_inv [[buffer(17)]],
    uint gid [[thread_position_in_grid]]
) {
    long total = long(B) * long(nz) * long(ny) * long(nx);
    long tid = long(gid);
    if (tid >= total) return;

    long plane = long(ny) * long(nx);
    long vol = long(nz) * plane;
    int b = int(tid / vol);
    long rem = tid - long(b) * vol;
    int cz = int(rem / plane);
    long rem2 = rem - long(cz) * plane;
    int cy = int(rem2 / long(nx));
    int cx = int(rem2 - long(cy) * long(nx));
    long b_off = long(b) * vol;

    float c_mean = mean_t[tid];
    float c_var = var_t[tid];
    float mval = max_val[b];
    float c_inv_diff = mval - c_mean;
    float best = sanlm_inf_msl();

    for (int dz = -rz; dz <= rz; ++dz) {
        int sz = cz + dz;
        if (sz < 0 || sz >= nz) continue;
        long sz_off = b_off + long(sz) * plane;
        for (int dy = -ry; dy <= ry; ++dy) {
            int sy = cy + dy;
            if (sy < 0 || sy >= ny) continue;
            long sy_off = sz_off + long(sy) * long(nx);
            for (int dx = -rx; dx <= rx; ++dx) {
                if (dz == 0 && dy == 0 && dx == 0) continue;
                int sx = cx + dx;
                if (sx < 0 || sx >= nx) continue;
                long s_idx = sy_off + long(sx);
                float s_in = tensor[s_idx];
                float s_mean = mean_t[s_idx];
                float s_var = var_t[s_idx];
                if (!(s_in > 0.0f && s_mean > eps && s_var > eps)) continue;

                float mr = c_mean / s_mean;
                float mri = c_inv_diff / (mval - s_mean);
                float vr = c_var / s_var;
                bool c1 = ((mr > mean_t_th && mr < mean_t_inv) || (mri > mean_t_th && mri < mean_t_inv));
                bool c2 = (vr > var_t_th && vr < var_t_inv);
                if (c1 && c2) {
                    float cand = local_noise_var[s_idx];
                    if (cand < best) best = cand;
                }
            }
        }
    }
    if (best == 0.0f) best = 1.0f;
    min_dist_out[tid] = best;
}

kernel void sanlm_center_est_slab_3d(
    device const float* tensor [[buffer(0)]],
    device const float* mean_t [[buffer(1)]],
    device const float* var_t [[buffer(2)]],
    device const float* res [[buffer(3)]],
    device const float* min_dist [[buffer(4)]],
    device const float* val_img [[buffer(5)]],
    device const uchar* c_valid_u8 [[buffer(6)]],
    device const float* max_val [[buffer(7)]],
    device float* est_slab [[buffer(8)]],
    device float* sw_mask_slab [[buffer(9)]],
    constant int& B [[buffer(10)]],
    constant int& nz [[buffer(11)]],
    constant int& ny [[buffer(12)]],
    constant int& nx [[buffer(13)]],
    constant int& cz0 [[buffer(14)]],
    constant int& cz_slab_len [[buffer(15)]],
    constant int& pz [[buffer(16)]],
    constant int& py [[buffer(17)]],
    constant int& px [[buffer(18)]],
    constant int& rz [[buffer(19)]],
    constant int& ry [[buffer(20)]],
    constant int& rx [[buffer(21)]],
    constant float& eps [[buffer(22)]],
    constant float& mean_t_th [[buffer(23)]],
    constant float& mean_t_inv [[buffer(24)]],
    constant float& var_t_th [[buffer(25)]],
    constant float& var_t_inv [[buffer(26)]],
    uint gid [[thread_position_in_grid]]
) {
    long plane = long(ny) * long(nx);
    long slab_vol = long(cz_slab_len) * plane;
    long total = long(B) * slab_vol;
    long tid = long(gid);
    if (tid >= total) return;

    int b = int(tid / slab_vol);
    long rem = tid - long(b) * slab_vol;
    int local_z = int(rem / plane);
    int cz = cz0 + local_z;
    long rem2 = rem - long(local_z) * plane;
    int cy = int(rem2 / long(nx));
    int cx = int(rem2 - long(cy) * long(nx));

    long vol = long(nz) * plane;
    long b_off = long(b) * vol;
    long c_idx = b_off + long(cz) * plane + long(cy) * long(nx) + long(cx);

    int pz_sz = 2 * pz + 1;
    int py_sz = 2 * py + 1;
    int px_sz = 2 * px + 1;
    int num_patch = pz_sz * py_sz * px_sz;

    float est[27];
    for (int k = 0; k < num_patch; ++k) est[k] = 0.0f;

    float c_mean = mean_t[c_idx];
    float c_var = var_t[c_idx];
    float mval = max_val[b];
    float c_inv_diff = mval - c_mean;
    float md = min_dist[c_idx];
    bool c_v = (c_valid_u8[c_idx] != 0);

    float sum_w = 0.0f;
    float max_w = 0.0f;

    if (isfinite(md)) {
        for (int dz = -rz; dz <= rz; ++dz) {
            int sz = cz + dz;
            if (sz < 0 || sz >= nz) continue;
            int oz_lo = (-pz > ((dz < 0 ? -dz : 0) - cz)) ? -pz : ((dz < 0 ? -dz : 0) - cz);
            int cz_hi_lim = (nz < nz - dz) ? nz : (nz - dz);
            int oz_hi = (pz < (cz_hi_lim - 1 - cz)) ? pz : (cz_hi_lim - 1 - cz);
            long sz_off = b_off + long(sz) * plane;

            for (int dy = -ry; dy <= ry; ++dy) {
                int sy = cy + dy;
                if (sy < 0 || sy >= ny) continue;
                int oy_lo = (-py > ((dy < 0 ? -dy : 0) - cy)) ? -py : ((dy < 0 ? -dy : 0) - cy);
                int cy_hi_lim = (ny < ny - dy) ? ny : (ny - dy);
                int oy_hi = (py < (cy_hi_lim - 1 - cy)) ? py : (cy_hi_lim - 1 - cy);
                long sy_off = sz_off + long(sy) * long(nx);

                for (int dx = -rx; dx <= rx; ++dx) {
                    if (dz == 0 && dy == 0 && dx == 0) continue;
                    int sx = cx + dx;
                    if (sx < 0 || sx >= nx) continue;
                    long s_idx = sy_off + long(sx);
                    float s_in = tensor[s_idx];
                    float s_mean = mean_t[s_idx];
                    float s_var = var_t[s_idx];
                    if (!(s_in > 0.0f && s_mean > eps && s_var > eps)) continue;

                    float mr = c_mean / s_mean;
                    float mri = c_inv_diff / (mval - s_mean);
                    float vr = c_var / s_var;
                    bool c1 = ((mr > mean_t_th && mr < mean_t_inv) || (mri > mean_t_th && mri < mean_t_inv));
                    bool c2 = (vr > var_t_th && vr < var_t_inv);
                    if (!(c1 && c2)) continue;

                    int ox_lo = (-px > ((dx < 0 ? -dx : 0) - cx)) ? -px : ((dx < 0 ? -dx : 0) - cx);
                    int cx_hi_lim = (nx < nx - dx) ? nx : (nx - dx);
                    int ox_hi = (px < (cx_hi_lim - 1 - cx)) ? px : (cx_hi_lim - 1 - cx);
                    int cnt_diff = (oz_hi - oz_lo + 1) * (oy_hi - oy_lo + 1) * (ox_hi - ox_lo + 1);

                    float sum_diff = 0.0f;
                    for (int poz = oz_lo; poz <= oz_hi; ++poz) {
                        long czq = b_off + long(cz + poz) * plane;
                        long szq = b_off + long(sz + poz) * plane;
                        for (int poy = oy_lo; poy <= oy_hi; ++poy) {
                            long cyq = czq + long(cy + poy) * long(nx);
                            long syq = szq + long(sy + poy) * long(nx);
                            for (int pox = ox_lo; pox <= ox_hi; ++pox) {
                                float d = res[syq + long(sx + pox)] - res[cyq + long(cx + pox)];
                                sum_diff += d * d;
                            }
                        }
                    }

                    float avg_dist = sum_diff / float(cnt_diff);
                    if (avg_dist <= 3.0f * md) {
                        float w = exp(-avg_dist / md);
                        if (w > max_w) max_w = w;
                        sum_w += w;
                        for (int poz = oz_lo; poz <= oz_hi; ++poz) {
                            long szq = b_off + long(sz + poz) * plane;
                            int nz_i = (poz + pz) * py_sz;
                            for (int poy = oy_lo; poy <= oy_hi; ++poy) {
                                long syq = szq + long(sy + poy) * long(nx);
                                int nxy_i = (nz_i + (poy + py)) * px_sz;
                                for (int pox = ox_lo; pox <= ox_hi; ++pox) {
                                    int k = nxy_i + (pox + px);
                                    est[k] += w * val_img[syq + long(sx + pox)];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    float mw = (!c_v || max_w == 0.0f) ? 1.0f : max_w;
    sum_w += mw;
    int czp_lo = (-pz > -cz) ? -pz : -cz;
    int czp_hi = (pz < nz - 1 - cz) ? pz : (nz - 1 - cz);
    int cyp_lo = (-py > -cy) ? -py : -cy;
    int cyp_hi = (py < ny - 1 - cy) ? py : (ny - 1 - cy);
    int cxp_lo = (-px > -cx) ? -px : -cx;
    int cxp_hi = (px < nx - 1 - cx) ? px : (nx - 1 - cx);

    for (int poz = czp_lo; poz <= czp_hi; ++poz) {
        long czq = b_off + long(cz + poz) * plane;
        int nz_i = (poz + pz) * py_sz;
        for (int poy = cyp_lo; poy <= cyp_hi; ++poy) {
            long cyq = czq + long(cy + poy) * long(nx);
            int nxy_i = (nz_i + (poy + py)) * px_sz;
            for (int pox = cxp_lo; pox <= cxp_hi; ++pox) {
                int k = nxy_i + (pox + px);
                est[k] += mw * val_img[cyq + long(cx + pox)];
            }
        }
    }

    long slab_spatial = long(local_z) * plane + long(cy) * long(nx) + long(cx);
    if (sum_w > 0.0f) {
        float inv_sw = 1.0f / (sum_w > 1e-12f ? sum_w : 1e-12f);
        sw_mask_slab[long(b) * slab_vol + slab_spatial] = 1.0f;
        for (int k = 0; k < num_patch; ++k) {
            long dst = (long(b) * long(num_patch) + long(k)) * slab_vol + slab_spatial;
            est_slab[dst] = est[k] * inv_sw;
        }
    } else {
        sw_mask_slab[long(b) * slab_vol + slab_spatial] = 0.0f;
        for (int k = 0; k < num_patch; ++k) {
            long dst = (long(b) * long(num_patch) + long(k)) * slab_vol + slab_spatial;
            est_slab[dst] = 0.0f;
        }
    }
}

kernel void sanlm_gather_output_slab_3d(
    device const float* est_slab [[buffer(0)]],
    device const float* sw_mask_slab [[buffer(1)]],
    device float* output_out [[buffer(2)]],
    device float* count_out [[buffer(3)]],
    constant int& B [[buffer(4)]],
    constant int& nz [[buffer(5)]],
    constant int& ny [[buffer(6)]],
    constant int& nx [[buffer(7)]],
    constant int& cz0 [[buffer(8)]],
    constant int& cz_slab_len [[buffer(9)]],
    constant int& oz0 [[buffer(10)]],
    constant int& oz_slab_len [[buffer(11)]],
    constant int& pz [[buffer(12)]],
    constant int& py [[buffer(13)]],
    constant int& px [[buffer(14)]],
    uint gid [[thread_position_in_grid]]
) {
    long plane = long(ny) * long(nx);
    long out_slab_vol = long(oz_slab_len) * plane;
    long total = long(B) * out_slab_vol;
    long tid = long(gid);
    if (tid >= total) return;

    int b = int(tid / out_slab_vol);
    long rem = tid - long(b) * out_slab_vol;
    int local_oz = int(rem / plane);
    int oz = oz0 + local_oz;
    long rem2 = rem - long(local_oz) * plane;
    int oy = int(rem2 / long(nx));
    int ox = int(rem2 - long(oy) * long(nx));

    int pz_sz = 2 * pz + 1;
    int py_sz = 2 * py + 1;
    int px_sz = 2 * px + 1;
    int num_patch = pz_sz * py_sz * px_sz;
    long cz_slab_vol = long(cz_slab_len) * plane;

    float acc_out = 0.0f;
    float acc_cnt = 0.0f;
    for (int poz = -pz; poz <= pz; ++poz) {
        int cz = oz - poz;
        if (cz < 0 || cz >= nz) continue;
        int local_cz = cz - cz0;
        long z_off = long(local_cz) * plane;
        int nz_i = (poz + pz) * py_sz;
        for (int poy = -py; poy <= py; ++poy) {
            int cy = oy - poy;
            if (cy < 0 || cy >= ny) continue;
            long yz_off = z_off + long(cy) * long(nx);
            int nxy_i = (nz_i + (poy + py)) * px_sz;
            for (int pox = -px; pox <= px; ++pox) {
                int cx = ox - pox;
                if (cx < 0 || cx >= nx) continue;
                long c_spatial = yz_off + long(cx);
                int k = nxy_i + (pox + px);
                acc_out += est_slab[(long(b) * long(num_patch) + long(k)) * cz_slab_vol + c_spatial];
                acc_cnt += sw_mask_slab[long(b) * cz_slab_vol + c_spatial];
            }
        }
    }

    long out_idx = (long(b) * long(nz) + long(oz)) * plane + long(oy) * long(nx) + long(ox);
    output_out[out_idx] = acc_out;
    count_out[out_idx] = acc_cnt;
}
"""


_CUDA_SANLM_3D = r"""
__device__ inline float sanlm_inf_cu() {
    union { unsigned int u; float f; } cvt;
    cvt.u = 0x7f800000u;
    return cvt.f;
}

extern "C" __global__ void sanlm_min_dist_3d(
    const float* __restrict__ tensor,
    const float* __restrict__ mean_t,
    const float* __restrict__ var_t,
    const float* __restrict__ local_noise_var,
    const float* __restrict__ max_val,
    float* __restrict__ min_dist_out,
    int B,
    int nz,
    int ny,
    int nx,
    int rz,
    int ry,
    int rx,
    double eps_d,
    double mean_t_d,
    double mean_inv_d,
    double var_t_d,
    double var_inv_d
) {
    long long total = (long long)B * (long long)nz * (long long)ny * (long long)nx;
    long long plane = (long long)ny * (long long)nx;
    long long vol = (long long)nz * plane;
    float eps = (float)eps_d;
    float mean_t_th = (float)mean_t_d;
    float mean_t_inv = (float)mean_inv_d;
    float var_t_th = (float)var_t_d;
    float var_t_inv = (float)var_inv_d;

    for (long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         tid < total;
         tid += (long long)gridDim.x * blockDim.x) {
        int b = (int)(tid / vol);
        long long rem = tid - (long long)b * vol;
        int cz = (int)(rem / plane);
        long long rem2 = rem - (long long)cz * plane;
        int cy = (int)(rem2 / (long long)nx);
        int cx = (int)(rem2 - (long long)cy * (long long)nx);
        long long b_off = (long long)b * vol;

        float c_mean = mean_t[tid];
        float c_var = var_t[tid];
        float mval = max_val[b];
        float c_inv_diff = mval - c_mean;
        float best = sanlm_inf_cu();

        for (int dz = -rz; dz <= rz; ++dz) {
            int sz = cz + dz;
            if (sz < 0 || sz >= nz) continue;
            long long sz_off = b_off + (long long)sz * plane;
            for (int dy = -ry; dy <= ry; ++dy) {
                int sy = cy + dy;
                if (sy < 0 || sy >= ny) continue;
                long long sy_off = sz_off + (long long)sy * (long long)nx;
                for (int dx = -rx; dx <= rx; ++dx) {
                    if (dz == 0 && dy == 0 && dx == 0) continue;
                    int sx = cx + dx;
                    if (sx < 0 || sx >= nx) continue;
                    long long s_idx = sy_off + (long long)sx;
                    float s_in = tensor[s_idx];
                    float s_mean = mean_t[s_idx];
                    float s_var = var_t[s_idx];
                    if (!(s_in > 0.0f && s_mean > eps && s_var > eps)) continue;

                    float mr = c_mean / s_mean;
                    float mri = c_inv_diff / (mval - s_mean);
                    float vr = c_var / s_var;
                    bool c1 = ((mr > mean_t_th && mr < mean_t_inv) || (mri > mean_t_th && mri < mean_t_inv));
                    bool c2 = (vr > var_t_th && vr < var_t_inv);
                    if (c1 && c2) {
                        float cand = local_noise_var[s_idx];
                        if (cand < best) best = cand;
                    }
                }
            }
        }
        if (best == 0.0f) best = 1.0f;
        min_dist_out[tid] = best;
    }
}

extern "C" __global__ void sanlm_center_est_slab_3d(
    const float* __restrict__ tensor,
    const float* __restrict__ mean_t,
    const float* __restrict__ var_t,
    const float* __restrict__ res,
    const float* __restrict__ min_dist,
    const float* __restrict__ val_img,
    const unsigned char* __restrict__ c_valid_u8,
    const float* __restrict__ max_val,
    float* __restrict__ est_slab,
    float* __restrict__ sw_mask_slab,
    int B,
    int nz,
    int ny,
    int nx,
    int cz0,
    int cz_slab_len,
    int pz,
    int py,
    int px,
    int rz,
    int ry,
    int rx,
    double eps_d,
    double mean_t_d,
    double mean_inv_d,
    double var_t_d,
    double var_inv_d
) {
    long long plane = (long long)ny * (long long)nx;
    long long slab_vol = (long long)cz_slab_len * plane;
    long long total = (long long)B * slab_vol;
    long long vol = (long long)nz * plane;

    float eps = (float)eps_d;
    float mean_t_th = (float)mean_t_d;
    float mean_t_inv = (float)mean_inv_d;
    float var_t_th = (float)var_t_d;
    float var_t_inv = (float)var_inv_d;

    int pz_sz = 2 * pz + 1;
    int py_sz = 2 * py + 1;
    int px_sz = 2 * px + 1;
    int num_patch = pz_sz * py_sz * px_sz;

    for (long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         tid < total;
         tid += (long long)gridDim.x * blockDim.x) {
        int b = (int)(tid / slab_vol);
        long long rem = tid - (long long)b * slab_vol;
        int local_z = (int)(rem / plane);
        int cz = cz0 + local_z;
        long long rem2 = rem - (long long)local_z * plane;
        int cy = (int)(rem2 / (long long)nx);
        int cx = (int)(rem2 - (long long)cy * (long long)nx);
        long long b_off = (long long)b * vol;
        long long c_idx = b_off + (long long)cz * plane + (long long)cy * (long long)nx + (long long)cx;

        float est[27];
        for (int k = 0; k < num_patch; ++k) est[k] = 0.0f;

        float c_mean = mean_t[c_idx];
        float c_var = var_t[c_idx];
        float mval = max_val[b];
        float c_inv_diff = mval - c_mean;
        float md = min_dist[c_idx];
        bool c_v = (c_valid_u8[c_idx] != 0);

        float sum_w = 0.0f;
        float max_w = 0.0f;

        if (isfinite(md)) {
            for (int dz = -rz; dz <= rz; ++dz) {
                int sz = cz + dz;
                if (sz < 0 || sz >= nz) continue;
                int oz_lo = (-pz > ((dz < 0 ? -dz : 0) - cz)) ? -pz : ((dz < 0 ? -dz : 0) - cz);
                int cz_hi_lim = (nz < nz - dz) ? nz : (nz - dz);
                int oz_hi = (pz < (cz_hi_lim - 1 - cz)) ? pz : (cz_hi_lim - 1 - cz);
                long long sz_off = b_off + (long long)sz * plane;

                for (int dy = -ry; dy <= ry; ++dy) {
                    int sy = cy + dy;
                    if (sy < 0 || sy >= ny) continue;
                    int oy_lo = (-py > ((dy < 0 ? -dy : 0) - cy)) ? -py : ((dy < 0 ? -dy : 0) - cy);
                    int cy_hi_lim = (ny < ny - dy) ? ny : (ny - dy);
                    int oy_hi = (py < (cy_hi_lim - 1 - cy)) ? py : (cy_hi_lim - 1 - cy);
                    long long sy_off = sz_off + (long long)sy * (long long)nx;

                    for (int dx = -rx; dx <= rx; ++dx) {
                        if (dz == 0 && dy == 0 && dx == 0) continue;
                        int sx = cx + dx;
                        if (sx < 0 || sx >= nx) continue;
                        long long s_idx = sy_off + (long long)sx;
                        float s_in = tensor[s_idx];
                        float s_mean = mean_t[s_idx];
                        float s_var = var_t[s_idx];
                        if (!(s_in > 0.0f && s_mean > eps && s_var > eps)) continue;

                        float mr = c_mean / s_mean;
                        float mri = c_inv_diff / (mval - s_mean);
                        float vr = c_var / s_var;
                        bool c1 = ((mr > mean_t_th && mr < mean_t_inv) || (mri > mean_t_th && mri < mean_t_inv));
                        bool c2 = (vr > var_t_th && vr < var_t_inv);
                        if (!(c1 && c2)) continue;

                        int ox_lo = (-px > ((dx < 0 ? -dx : 0) - cx)) ? -px : ((dx < 0 ? -dx : 0) - cx);
                        int cx_hi_lim = (nx < nx - dx) ? nx : (nx - dx);
                        int ox_hi = (px < (cx_hi_lim - 1 - cx)) ? px : (cx_hi_lim - 1 - cx);
                        int cnt_diff = (oz_hi - oz_lo + 1) * (oy_hi - oy_lo + 1) * (ox_hi - ox_lo + 1);

                        float sum_diff = 0.0f;
                        for (int poz = oz_lo; poz <= oz_hi; ++poz) {
                            long long czq = b_off + (long long)(cz + poz) * plane;
                            long long szq = b_off + (long long)(sz + poz) * plane;
                            for (int poy = oy_lo; poy <= oy_hi; ++poy) {
                                long long cyq = czq + (long long)(cy + poy) * (long long)nx;
                                long long syq = szq + (long long)(sy + poy) * (long long)nx;
                                for (int pox = ox_lo; pox <= ox_hi; ++pox) {
                                    float d = res[syq + (long long)(sx + pox)] - res[cyq + (long long)(cx + pox)];
                                    sum_diff += d * d;
                                }
                            }
                        }

                        float avg_dist = sum_diff / (float)cnt_diff;
                        if (avg_dist <= 3.0f * md) {
                            float w = expf(-avg_dist / md);
                            if (w > max_w) max_w = w;
                            sum_w += w;
                            for (int poz = oz_lo; poz <= oz_hi; ++poz) {
                                long long szq = b_off + (long long)(sz + poz) * plane;
                                int nz_i = (poz + pz) * py_sz;
                                for (int poy = oy_lo; poy <= oy_hi; ++poy) {
                                    long long syq = szq + (long long)(sy + poy) * (long long)nx;
                                    int nxy_i = (nz_i + (poy + py)) * px_sz;
                                    for (int pox = ox_lo; pox <= ox_hi; ++pox) {
                                        int k = nxy_i + (pox + px);
                                        est[k] += w * val_img[syq + (long long)(sx + pox)];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        float mw = (!c_v || max_w == 0.0f) ? 1.0f : max_w;
        sum_w += mw;
        int czp_lo = (-pz > -cz) ? -pz : -cz;
        int czp_hi = (pz < nz - 1 - cz) ? pz : (nz - 1 - cz);
        int cyp_lo = (-py > -cy) ? -py : -cy;
        int cyp_hi = (py < ny - 1 - cy) ? py : (ny - 1 - cy);
        int cxp_lo = (-px > -cx) ? -px : -cx;
        int cxp_hi = (px < nx - 1 - cx) ? px : (nx - 1 - cx);

        for (int poz = czp_lo; poz <= czp_hi; ++poz) {
            long long czq = b_off + (long long)(cz + poz) * plane;
            int nz_i = (poz + pz) * py_sz;
            for (int poy = cyp_lo; poy <= cyp_hi; ++poy) {
                long long cyq = czq + (long long)(cy + poy) * (long long)nx;
                int nxy_i = (nz_i + (poy + py)) * px_sz;
                for (int pox = cxp_lo; pox <= cxp_hi; ++pox) {
                    int k = nxy_i + (pox + px);
                    est[k] += mw * val_img[cyq + (long long)(cx + pox)];
                }
            }
        }

        long long slab_spatial = (long long)local_z * plane + (long long)cy * (long long)nx + (long long)cx;
        if (sum_w > 0.0f) {
            float inv_sw = 1.0f / (sum_w > 1e-12f ? sum_w : 1e-12f);
            sw_mask_slab[(long long)b * slab_vol + slab_spatial] = 1.0f;
            for (int k = 0; k < num_patch; ++k) {
                long long dst = ((long long)b * (long long)num_patch + (long long)k) * slab_vol + slab_spatial;
                est_slab[dst] = est[k] * inv_sw;
            }
        } else {
            sw_mask_slab[(long long)b * slab_vol + slab_spatial] = 0.0f;
            for (int k = 0; k < num_patch; ++k) {
                long long dst = ((long long)b * (long long)num_patch + (long long)k) * slab_vol + slab_spatial;
                est_slab[dst] = 0.0f;
            }
        }
    }
}

extern "C" __global__ void sanlm_gather_output_slab_3d(
    const float* __restrict__ est_slab,
    const float* __restrict__ sw_mask_slab,
    float* __restrict__ output_out,
    float* __restrict__ count_out,
    int B,
    int nz,
    int ny,
    int nx,
    int cz0,
    int cz_slab_len,
    int oz0,
    int oz_slab_len,
    int pz,
    int py,
    int px
) {
    long long plane = (long long)ny * (long long)nx;
    long long out_slab_vol = (long long)oz_slab_len * plane;
    long long total = (long long)B * out_slab_vol;
    long long cz_slab_vol = (long long)cz_slab_len * plane;

    int pz_sz = 2 * pz + 1;
    int py_sz = 2 * py + 1;
    int px_sz = 2 * px + 1;
    int num_patch = pz_sz * py_sz * px_sz;

    for (long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         tid < total;
         tid += (long long)gridDim.x * blockDim.x) {
        int b = (int)(tid / out_slab_vol);
        long long rem = tid - (long long)b * out_slab_vol;
        int local_oz = (int)(rem / plane);
        int oz = oz0 + local_oz;
        long long rem2 = rem - (long long)local_oz * plane;
        int oy = (int)(rem2 / (long long)nx);
        int ox = (int)(rem2 - (long long)oy * (long long)nx);

        float acc_out = 0.0f;
        float acc_cnt = 0.0f;
        for (int poz = -pz; poz <= pz; ++poz) {
            int cz = oz - poz;
            if (cz < 0 || cz >= nz) continue;
            int local_cz = cz - cz0;
            long long z_off = (long long)local_cz * plane;
            int nz_i = (poz + pz) * py_sz;
            for (int poy = -py; poy <= py; ++poy) {
                int cy = oy - poy;
                if (cy < 0 || cy >= ny) continue;
                long long yz_off = z_off + (long long)cy * (long long)nx;
                int nxy_i = (nz_i + (poy + py)) * px_sz;
                for (int pox = -px; pox <= px; ++pox) {
                    int cx = ox - pox;
                    if (cx < 0 || cx >= nx) continue;
                    long long c_spatial = yz_off + (long long)cx;
                    int k = nxy_i + (pox + px);
                    acc_out += est_slab[((long long)b * (long long)num_patch + (long long)k) * cz_slab_vol + c_spatial];
                    acc_cnt += sw_mask_slab[(long long)b * cz_slab_vol + c_spatial];
                }
            }
        }

        long long out_idx = ((long long)b * (long long)nz + (long long)oz) * plane + (long long)oy * (long long)nx + (long long)ox;
        output_out[out_idx] = acc_out;
        count_out[out_idx] = acc_cnt;
    }
}
"""


def custom_kernels_enabled() -> bool:
    """Return False when ANTSTORCH_DISABLE_CUSTOM_KERNELS disables custom Metal/CUDA kernels."""
    val = os.environ.get("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "0").strip().lower()
    return val not in ("1", "true", "yes", "on")


def has_mps_shader_backend(device: torch.device) -> bool:
    """Check whether Metal shader or AOT MPS kernel execution is available for ``device``."""
    return bool(
        custom_kernels_enabled()
        and device.type == "mps"
        and (
            get_aot_op(device, "sanlm_denoise_core_3d") is not None
            or hasattr(torch.mps, "compile_shader")
        )
    )


def cephes_i0e(x: Tensor) -> Tensor:
    """Evaluate float32 Chebyshev-approximated ``i0e(x)`` via AOT ``antstorch._C`` or ``torch.special.i0e``."""
    if x.dtype == torch.float32 and not (torch.is_grad_enabled() and x.requires_grad):
        op = get_aot_op(x.device, "cephes_i0e")
        if op is not None:
            return op(x)
    return torch.special.i0e(x.cpu() if x.device.type == "mps" else x).to(x.device)


def cephes_i1e(x: Tensor) -> Tensor:
    """Evaluate float32 Chebyshev-approximated ``i1e(x)`` via AOT ``antstorch._C`` or ``torch.special.i1e``."""
    if x.dtype == torch.float32 and not (torch.is_grad_enabled() and x.requires_grad):
        op = get_aot_op(x.device, "cephes_i1e")
        if op is not None:
            return op(x)
    return torch.special.i1e(x.cpu() if x.device.type == "mps" else x).to(x.device)


def has_cuda_nvrtc_backend(device: torch.device) -> bool:
    """Check whether CUDA NVRTC custom kernel compilation is available for ``device``."""
    return bool(
        custom_kernels_enabled()
        and device.type == "cuda"
        and hasattr(torch.cuda, "_compile_kernel")
    )


def _get_msl_library():
    with _CACHE_LOCK:
        if "sanlm_3d" in _MSL_CACHE:
            return _MSL_CACHE["sanlm_3d"]
        if not hasattr(torch.mps, "compile_shader"):
            _MSL_CACHE["sanlm_3d"] = None
            return None
        try:
            lib = torch.mps.compile_shader(_MSL_SANLM_3D)
        except Exception:
            lib = None
        _MSL_CACHE["sanlm_3d"] = lib
        return lib


def _get_cuda_kernel(device: torch.device, kernel_name: str):
    dev_idx = 0 if device.index is None else int(device.index)
    key = (dev_idx, kernel_name)
    with _CACHE_LOCK:
        if key in _CUDA_CACHE:
            return _CUDA_CACHE[key]
        if not hasattr(torch.cuda, "_compile_kernel"):
            _CUDA_CACHE[key] = None
            return None
        try:
            with torch.cuda.device(dev_idx):
                kern = torch.cuda._compile_kernel(_CUDA_SANLM_3D, kernel_name)
        except Exception:
            kern = None
        _CUDA_CACHE[key] = kern
        return kern


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def sanlm_denoise_core_3d(
    tensor: Tensor,
    mean_t: Tensor,
    var_t: Tensor,
    res: Tensor,
    local_noise_var: Tensor,
    val_img: Tensor,
    c_valid: Tensor,
    max_val: Tensor,
    *,
    p_rad: Tuple[int, int, int],
    r_rad: Tuple[int, int, int],
    epsilon: float,
    mean_thresh: float,
    var_thresh: float,
) -> Optional[Tuple[Tensor, Tensor, Tensor]]:
    """Run fused Steps 1-3 of 3-D SANLM returning ``(output, count, min_dist)`` on MPS/CUDA NVRTC.

    Returns ``None`` when custom kernels are disabled or inputs exceed kernel limits.
    """
    if (
        not custom_kernels_enabled()
        or tensor.ndim != 5
        or tensor.dtype != torch.float32
        or tensor.shape[1] != 1
    ):
        return None

    dev = tensor.device
    b_sz, _, nz, ny, nx = (int(d) for d in tensor.shape)
    pz, py, px = (int(v) for v in p_rad)
    rz, ry, rx = (int(v) for v in r_rad)
    num_patch = (2 * pz + 1) * (2 * py + 1) * (2 * px + 1)
    if num_patch > _MAX_PATCH_ELEMENTS or b_sz <= 0 or nz <= 0 or ny <= 0 or nx <= 0:
        return None
    if min(pz, py, px, rz, ry, rx) < 0:
        return None

    use_mps = has_mps_shader_backend(dev)
    use_cuda = (not use_mps) and has_cuda_nvrtc_backend(dev)

    if dev.type == "cpu" and not use_mps and not use_cuda:
        aot_cpu = get_aot_op(dev, "sanlm_denoise_core_3d")
        if aot_cpu is not None:
            return aot_cpu(
                tensor,
                mean_t,
                var_t,
                res,
                local_noise_var,
                val_img,
                c_valid.to(torch.uint8),
                max_val,
                pz,
                py,
                px,
                rz,
                ry,
                rx,
                float(epsilon),
                float(mean_thresh),
                float(var_thresh),
            )
        return None

    if not (use_mps or use_cuda):
        return None

    if dev.type in ("mps", "cuda") and max(pz, py, px) <= 1 and max(rz, ry, rx) <= 2:
        aot_gpu = get_aot_op(dev, "sanlm_denoise_core_3d")
        if aot_gpu is not None:
            return aot_gpu(
                tensor,
                mean_t,
                var_t,
                res,
                local_noise_var,
                val_img,
                c_valid.to(torch.uint8),
                max_val,
                pz,
                py,
                px,
                rz,
                ry,
                rx,
                float(epsilon),
                float(mean_thresh),
                float(var_thresh),
            )

    if use_mps:
        lib = _get_msl_library()
        if lib is None:
            return None
        fn_md_msl = lib.sanlm_min_dist_3d
        fn_ce_msl = lib.sanlm_center_est_slab_3d
        fn_ga_msl = lib.sanlm_gather_output_slab_3d
    else:
        fn_md_cu = _get_cuda_kernel(dev, "sanlm_min_dist_3d")
        fn_ce_cu = _get_cuda_kernel(dev, "sanlm_center_est_slab_3d")
        fn_ga_cu = _get_cuda_kernel(dev, "sanlm_gather_output_slab_3d")
        if fn_md_cu is None or fn_ce_cu is None or fn_ga_cu is None:
            return None

    ten_c = tensor.squeeze(1).contiguous()
    mean_c = mean_t.squeeze(1).contiguous()
    var_c = var_t.squeeze(1).contiguous()
    res_c = res.squeeze(1).contiguous()
    lnv_c = local_noise_var.squeeze(1).contiguous()
    val_c = val_img.squeeze(1).contiguous()
    cval_u8 = c_valid.squeeze(1).to(torch.uint8).contiguous()
    mval_c = max_val.reshape(b_sz).contiguous()

    min_dist_4d = torch.empty((b_sz, nz, ny, nx), device=dev, dtype=torch.float32)
    output_4d = torch.empty((b_sz, nz, ny, nx), device=dev, dtype=torch.float32)
    count_4d = torch.empty((b_sz, nz, ny, nx), device=dev, dtype=torch.float32)

    eps_f = float(epsilon)
    mt_f = float(mean_thresh)
    mti_f = 1.0 / mt_f
    vt_f = float(var_thresh)
    vti_f = 1.0 / vt_f

    total_vox = b_sz * nz * ny * nx
    if use_mps:
        nb_md = _ceil_div(total_vox, _BLOCK_SIZE)
        fn_md_msl(
            ten_c, mean_c, var_c, lnv_c, mval_c, min_dist_4d,
            b_sz, nz, ny, nx, rz, ry, rx, eps_f, mt_f, mti_f, vt_f, vti_f,
            threads=[nb_md * _BLOCK_SIZE], group_size=[_BLOCK_SIZE],
        )
    else:
        gx_md = min(_ceil_div(total_vox, _BLOCK_SIZE), 1_048_576)
        fn_md_cu(
            grid=(gx_md, 1, 1),
            block=(_BLOCK_SIZE, 1, 1),
            args=[
                ten_c, mean_c, var_c, lnv_c, mval_c, min_dist_4d,
                b_sz, nz, ny, nx, rz, ry, rx, eps_f, mt_f, mti_f, vt_f, vti_f,
            ],
        )

    # Bound the 3-D patch-prediction slab to <= ~4M floats (~16 MB) to fit GPU caches comfortably.
    slab_target_z = max(1, min(nz, 4_000_000 // max(b_sz * num_patch * ny * nx, 1)))
    max_cz_slab = min(nz, slab_target_z + 2 * pz)
    est_slab_buf = torch.empty((b_sz, num_patch, max_cz_slab, ny, nx), device=dev, dtype=torch.float32)
    sw_slab_buf = torch.empty((b_sz, max_cz_slab, ny, nx), device=dev, dtype=torch.float32)

    plane = ny * nx
    for oz0 in range(0, nz, slab_target_z):
        oz1 = min(nz, oz0 + slab_target_z)
        oz_len = oz1 - oz0
        cz0 = max(0, oz0 - pz)
        cz1 = min(nz, oz1 + pz)
        cz_len = cz1 - cz0

        # Zero-copy contiguous prefix views matching the raw-pointer layout of the GPU kernels.
        est_view = est_slab_buf.reshape(-1)[: b_sz * num_patch * cz_len * plane].reshape(
            b_sz, num_patch, cz_len, ny, nx
        )
        sw_view = sw_slab_buf.reshape(-1)[: b_sz * cz_len * plane].reshape(b_sz, cz_len, ny, nx)

        ce_elems = b_sz * cz_len * plane
        ga_elems = b_sz * oz_len * plane
        if use_mps:
            nb_ce = _ceil_div(ce_elems, _BLOCK_SIZE)
            fn_ce_msl(
                ten_c, mean_c, var_c, res_c, min_dist_4d, val_c, cval_u8, mval_c, est_view, sw_view,
                b_sz, nz, ny, nx, cz0, cz_len, pz, py, px, rz, ry, rx, eps_f, mt_f, mti_f, vt_f, vti_f,
                threads=[nb_ce * _BLOCK_SIZE], group_size=[_BLOCK_SIZE],
            )
            nb_ga = _ceil_div(ga_elems, _BLOCK_SIZE)
            fn_ga_msl(
                est_view, sw_view, output_4d, count_4d,
                b_sz, nz, ny, nx, cz0, cz_len, oz0, oz_len, pz, py, px,
                threads=[nb_ga * _BLOCK_SIZE], group_size=[_BLOCK_SIZE],
            )
        else:
            gx_ce = min(_ceil_div(ce_elems, _BLOCK_SIZE), 1_048_576)
            fn_ce_cu(
                grid=(gx_ce, 1, 1),
                block=(_BLOCK_SIZE, 1, 1),
                args=[
                    ten_c, mean_c, var_c, res_c, min_dist_4d, val_c, cval_u8, mval_c, est_view, sw_view,
                    b_sz, nz, ny, nx, cz0, cz_len, pz, py, px, rz, ry, rx, eps_f, mt_f, mti_f, vt_f, vti_f,
                ],
            )
            gx_ga = min(_ceil_div(ga_elems, _BLOCK_SIZE), 1_048_576)
            fn_ga_cu(
                grid=(gx_ga, 1, 1),
                block=(_BLOCK_SIZE, 1, 1),
                args=[
                    est_view, sw_view, output_4d, count_4d,
                    b_sz, nz, ny, nx, cz0, cz_len, oz0, oz_len, pz, py, px,
                ],
            )

    return output_4d.unsqueeze(1), count_4d.unsqueeze(1), min_dist_4d.unsqueeze(1)
