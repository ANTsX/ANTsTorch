#if defined(ANTSTORCH_WITH_CUDA)

#include "ops.h"

#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/zeros.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace antstorch {

namespace {

__device__ __forceinline__ float sanitize_nan_inf_cu(float x) {
    if (isnan(x)) return 0.0f;
    if (isinf(x)) return x > 0.0f ? 3.402823466e+38f : -3.402823466e+38f;
    return x;
}

__device__ __forceinline__ float clamp_coord_border_cu(float g, int n) {
    if (isnan(g)) return 0.0f;
    float hi = static_cast<float>(n - 1);
    return g < 0.0f ? 0.0f : (g > hi ? hi : g);
}

__device__ __forceinline__ float sample_border_1ch_strided_cu(
    const float* __restrict__ img,
    float gx, float gy, float gz,
    int nz, int ny, int nx,
    int64_t plane_s, int64_t row_s) {
    float cx = clamp_coord_border_cu(gx, nx);
    float cy = clamp_coord_border_cu(gy, ny);
    float cz = clamp_coord_border_cu(gz, nz);
    int ix0 = static_cast<int>(floorf(cx));
    int iy0 = static_cast<int>(floorf(cy));
    int iz0 = static_cast<int>(floorf(cz));
    float fx = cx - static_cast<float>(ix0);
    float fy = cy - static_cast<float>(iy0);
    float fz = cz - static_cast<float>(iz0);
    int ix1 = ix0 + 1 < nx ? ix0 + 1 : nx - 1;
    int iy1 = iy0 + 1 < ny ? iy0 + 1 : ny - 1;
    int iz1 = iz0 + 1 < nz ? iz0 + 1 : nz - 1;
    int64_t z0 = static_cast<int64_t>(iz0) * plane_s;
    int64_t z1 = static_cast<int64_t>(iz1) * plane_s;
    int64_t y0 = static_cast<int64_t>(iy0) * row_s;
    int64_t y1 = static_cast<int64_t>(iy1) * row_s;
    float wx0 = 1.0f - fx, wy0 = 1.0f - fy, wz0 = 1.0f - fz;
    float c00 = img[z0 + y0 + ix0] * wx0 + img[z0 + y0 + ix1] * fx;
    float c01 = img[z0 + y1 + ix0] * wx0 + img[z0 + y1 + ix1] * fx;
    float c10 = img[z1 + y0 + ix0] * wx0 + img[z1 + y0 + ix1] * fx;
    float c11 = img[z1 + y1 + ix0] * wx0 + img[z1 + y1 + ix1] * fx;
    return (c00 * wy0 + c01 * fy) * wz0 + (c10 * wy0 + c11 * fy) * fz;
}

__device__ __forceinline__ void sample_border_3ch_strided_cu(
    const float* __restrict__ fld,
    float gx, float gy, float gz,
    int nz, int ny, int nx,
    int64_t vol_s, int64_t plane_s, int64_t row_s,
    float& ox, float& oy, float& oz) {
    float cx = clamp_coord_border_cu(gx, nx);
    float cy = clamp_coord_border_cu(gy, ny);
    float cz = clamp_coord_border_cu(gz, nz);
    int ix0 = static_cast<int>(floorf(cx));
    int iy0 = static_cast<int>(floorf(cy));
    int iz0 = static_cast<int>(floorf(cz));
    float fx = cx - static_cast<float>(ix0);
    float fy = cy - static_cast<float>(iy0);
    float fz = cz - static_cast<float>(iz0);
    int ix1 = ix0 + 1 < nx ? ix0 + 1 : nx - 1;
    int iy1 = iy0 + 1 < ny ? iy0 + 1 : ny - 1;
    int iz1 = iz0 + 1 < nz ? iz0 + 1 : nz - 1;
    int64_t z0 = static_cast<int64_t>(iz0) * plane_s;
    int64_t z1 = static_cast<int64_t>(iz1) * plane_s;
    int64_t y0 = static_cast<int64_t>(iy0) * row_s;
    int64_t y1 = static_cast<int64_t>(iy1) * row_s;
    int64_t i000 = z0 + y0 + ix0, i001 = z0 + y0 + ix1;
    int64_t i010 = z0 + y1 + ix0, i011 = z0 + y1 + ix1;
    int64_t i100 = z1 + y0 + ix0, i101 = z1 + y0 + ix1;
    int64_t i110 = z1 + y1 + ix0, i111 = z1 + y1 + ix1;
    float wx0 = 1.0f - fx, wy0 = 1.0f - fy, wz0 = 1.0f - fz;
    const float* p0 = fld;
    ox = ((p0[i000] * wx0 + p0[i001] * fx) * wy0 + (p0[i010] * wx0 + p0[i011] * fx) * fy) * wz0 +
         ((p0[i100] * wx0 + p0[i101] * fx) * wy0 + (p0[i110] * wx0 + p0[i111] * fx) * fy) * fz;
    const float* p1 = fld + vol_s;
    oy = ((p1[i000] * wx0 + p1[i001] * fx) * wy0 + (p1[i010] * wx0 + p1[i011] * fx) * fy) * wz0 +
         ((p1[i100] * wx0 + p1[i101] * fx) * wy0 + (p1[i110] * wx0 + p1[i111] * fx) * fy) * fz;
    const float* p2 = fld + 2 * vol_s;
    oz = ((p2[i000] * wx0 + p2[i001] * fx) * wy0 + (p2[i010] * wx0 + p2[i011] * fx) * fy) * wz0 +
         ((p2[i100] * wx0 + p2[i101] * fx) * wy0 + (p2[i110] * wx0 + p2[i111] * fx) * fy) * fz;
}

__device__ __forceinline__ void sample_zeros_2ch_strided_cu(
    const float* __restrict__ ch0, const float* __restrict__ ch1,
    float gx, float gy, float gz, int nz, int ny, int nx,
    int64_t plane_s, int64_t row_s, float& o0, float& o1) {
    if (!isfinite(gx) || !isfinite(gy) || !isfinite(gz) ||
        gx <= -1.0f || gx >= static_cast<float>(nx) ||
        gy <= -1.0f || gy >= static_cast<float>(ny) ||
        gz <= -1.0f || gz >= static_cast<float>(nz)) {
        o0 = 0.0f; o1 = 0.0f; return;
    }
    int ix0 = static_cast<int>(floorf(gx)), iy0 = static_cast<int>(floorf(gy)), iz0 = static_cast<int>(floorf(gz));
    float fx = gx - ix0, fy = gy - iy0, fz = gz - iz0;
    float s0 = 0.0f, s1 = 0.0f;
    for (int dz = 0; dz < 2; ++dz) {
        int iz = iz0 + dz;
        if (iz < 0 || iz >= nz) continue;
        float wz = dz ? fz : (1.0f - fz);
        int64_t zb = static_cast<int64_t>(iz) * plane_s;
        for (int dy = 0; dy < 2; ++dy) {
            int iy = iy0 + dy;
            if (iy < 0 || iy >= ny) continue;
            float wyz = wz * (dy ? fy : (1.0f - fy));
            int64_t yb = zb + static_cast<int64_t>(iy) * row_s;
            for (int dx = 0; dx < 2; ++dx) {
                int ix = ix0 + dx;
                if (ix < 0 || ix >= nx) continue;
                float w = wyz * (dx ? fx : (1.0f - fx));
                s0 += ch0[yb + ix] * w;
                s1 += ch1[yb + ix] * w;
            }
        }
    }
    o0 = s0; o1 = s1;
}

__global__ void conv1d_3d_cf_cu_kern(
    const float* __restrict__ src, const float* __restrict__ weights, float* __restrict__ dst,
    int64_t bc, int nz, int ny, int nx, int radius, int axis, bool replicate_pad) {
    int64_t plane = static_cast<int64_t>(ny) * nx;
    int64_t vol = static_cast<int64_t>(nz) * plane;
    int64_t total = bc * vol;
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;

    int64_t rem = tid;
    int ix = static_cast<int>(rem % nx); rem /= nx;
    int iy = static_cast<int>(rem % ny); rem /= ny;
    int iz = static_cast<int>(rem % nz);
    int64_t b = rem / nz;
    float acc = 0.0f;
    if (axis == 0) {
        int64_t base = b * vol + static_cast<int64_t>(iy) * nx + ix;
        for (int k = -radius; k <= radius; ++k) {
            int cz = iz + k;
            if (replicate_pad) { cz = cz < 0 ? 0 : (cz >= nz ? nz - 1 : cz); acc += weights[k + radius] * src[base + cz * plane]; }
            else if (cz >= 0 && cz < nz) acc += weights[k + radius] * src[base + cz * plane];
        }
    } else if (axis == 1) {
        int64_t base = (b * nz + iz) * plane + ix;
        for (int k = -radius; k <= radius; ++k) {
            int cy = iy + k;
            if (replicate_pad) { cy = cy < 0 ? 0 : (cy >= ny ? ny - 1 : cy); acc += weights[k + radius] * src[base + static_cast<int64_t>(cy) * nx]; }
            else if (cy >= 0 && cy < ny) acc += weights[k + radius] * src[base + static_cast<int64_t>(cy) * nx];
        }
    } else {
        int64_t base = ((b * nz + iz) * ny + iy) * nx;
        for (int k = -radius; k <= radius; ++k) {
            int cx = ix + k;
            if (replicate_pad) { cx = cx < 0 ? 0 : (cx >= nx ? nx - 1 : cx); acc += weights[k + radius] * src[base + cx]; }
            else if (cx >= 0 && cx < nx) acc += weights[k + radius] * src[base + cx];
        }
    }
    dst[tid] = acc;
}

__global__ void conv1d_batch_3d_cf_cu_kern(
    const float* __restrict__ src, const float* __restrict__ weights_2d,
    const int32_t* __restrict__ radii, const int32_t* __restrict__ dims,
    float* __restrict__ dst, int batch, int channels, int z_max, int y_max, int x_max, int w_stride, int axis) {
    int64_t plane = static_cast<int64_t>(y_max) * x_max;
    int64_t vol = static_cast<int64_t>(z_max) * plane;
    int64_t total = static_cast<int64_t>(batch) * channels * vol;
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;

    int64_t rem = tid;
    int ix = static_cast<int>(rem % x_max); rem /= x_max;
    int iy = static_cast<int>(rem % y_max); rem /= y_max;
    int iz = static_cast<int>(rem % z_max);
    int64_t bc_idx = rem / z_max;
    int64_t b = bc_idx / channels;
    int nz_b = dims[3 * b], ny_b = dims[3 * b + 1], nx_b = dims[3 * b + 2];
    if (iz >= nz_b || iy >= ny_b || ix >= nx_b) { dst[tid] = 0.0f; return; }
    int r = radii[b];
    if (r <= 0) { dst[tid] = src[tid]; return; }
    const float* w = weights_2d + b * w_stride;
    float acc = 0.0f;
    if (axis == 0) {
        int64_t base = bc_idx * vol + static_cast<int64_t>(iy) * x_max + ix;
        for (int k = -r; k <= r; ++k) {
            int cz = iz + k; cz = cz < 0 ? 0 : (cz >= nz_b ? nz_b - 1 : cz);
            acc += w[k + r] * src[base + cz * plane];
        }
    } else if (axis == 1) {
        int64_t base = (bc_idx * z_max + iz) * plane + ix;
        for (int k = -r; k <= r; ++k) {
            int cy = iy + k; cy = cy < 0 ? 0 : (cy >= ny_b ? ny_b - 1 : cy);
            acc += w[k + r] * src[base + static_cast<int64_t>(cy) * x_max];
        }
    } else {
        int64_t base = ((bc_idx * z_max + iz) * y_max + iy) * x_max;
        for (int k = -r; k <= r; ++k) {
            int cx = ix + k; cx = cx < 0 ? 0 : (cx >= nx_b ? nx_b - 1 : cx);
            acc += w[k + r] * src[base + cx];
        }
    }
    dst[tid] = acc;
}

__global__ void direct_binary_contour_batch_cu_kern(
    const float* __restrict__ mask, const int32_t* __restrict__ dims, float* __restrict__ out,
    int batch, int z_max, int y_max, int x_max) {
    int64_t plane = static_cast<int64_t>(y_max) * x_max;
    int64_t vol = static_cast<int64_t>(z_max) * plane;
    int64_t total = static_cast<int64_t>(batch) * vol;
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    int64_t b = tid / vol, idx = tid % vol;
    int ix = static_cast<int>(idx % x_max);
    int iy = static_cast<int>((idx / x_max) % y_max);
    int iz = static_cast<int>(idx / plane);
    int nz_b = dims[3 * b], ny_b = dims[3 * b + 1], nx_b = dims[3 * b + 2];
    if (iz >= nz_b || iy >= ny_b || ix >= nx_b || !(mask[tid] > 0.0f)) { out[tid] = 0.0f; return; }
    const float* m_vol = mask + b * vol;
    for (int cz = max(0, iz - 1); cz <= min(nz_b - 1, iz + 1); ++cz) {
        for (int cy = max(0, iy - 1); cy <= min(ny_b - 1, iy + 1); ++cy) {
            for (int cx = max(0, ix - 1); cx <= min(nx_b - 1, ix + 1); ++cx) {
                if (!(m_vol[cz * plane + static_cast<int64_t>(cy) * x_max + cx] > 0.0f)) {
                    out[tid] = 1.0f; return;
                }
            }
        }
    }
    out[tid] = 0.0f;
}

__global__ void direct_invert_res_batch_cu_kern(
    const float* __restrict__ field, const float* __restrict__ v,
    const float* __restrict__ m_vox_batch, const int32_t* __restrict__ dims,
    const float* __restrict__ state_batch, float* __restrict__ err_out,
    float* __restrict__ snorm_out, float* __restrict__ block_stats,
    int batch, int z_max, int y_max, int x_max, int n_blocks_per_b, int iteration) {
    int64_t b = blockIdx.x / n_blocks_per_b;
    int64_t local_blk = blockIdx.x % n_blocks_per_b;
    if (b >= batch) return;
    if (iteration > 0 && state_batch[3 * b + 2] < 0.5f) return;

    __shared__ float s_max[256];
    __shared__ float s_sum[256];
    int lid = threadIdx.x;
    int64_t plane = static_cast<int64_t>(y_max) * x_max;
    int64_t vol = static_cast<int64_t>(z_max) * plane;
    int64_t vox_idx = local_blk * 256 + lid;
    int nz_b = dims[3 * b], ny_b = dims[3 * b + 1], nx_b = dims[3 * b + 2];

    float lmax = 0.0f, lsum = 0.0f;
    if (vox_idx < vol) {
        int ix = static_cast<int>(vox_idx % x_max);
        int iy = static_cast<int>((vox_idx / x_max) % y_max);
        int iz = static_cast<int>(vox_idx / plane);
        if (iz < nz_b && iy < ny_b && ix < nx_b) {
            const float* fld_b = field + b * 3 * vol;
            const float* v_b = v + b * 3 * vol;
            float* err_b = err_out + b * 3 * vol;
            float* sn_b = snorm_out + b * vol;
            const float* mv = m_vox_batch + 12 * b;
            float vx = v_b[vox_idx], vy = v_b[vol + vox_idx], vz = v_b[2 * vol + vox_idx];
            if (vx == 0.0f && vy == 0.0f && vz == 0.0f &&
                fld_b[vox_idx] == 0.0f && fld_b[vol + vox_idx] == 0.0f && fld_b[2 * vol + vox_idx] == 0.0f) {
                sn_b[vox_idx] = 0.0f;
            } else {
                float gx = ix + mv[0] * vx + mv[1] * vy + mv[2] * vz;
                float gy = iy + mv[3] * vx + mv[4] * vy + mv[5] * vz;
                float gz = iz + mv[6] * vx + mv[7] * vy + mv[8] * vz;
                float fx_v = 0.0f, fy_v = 0.0f, fz_v = 0.0f;
                sample_border_3ch_strided_cu(fld_b, gx, gy, gz, nz_b, ny_b, nx_b, vol, plane, x_max, fx_v, fy_v, fz_v);
                float ex = vx + fx_v, ey = vy + fy_v, ez = vz + fz_v;
                err_b[vox_idx] = ex; err_b[vol + vox_idx] = ey; err_b[2 * vol + vox_idx] = ez;
                float dx = ex * mv[9], dy = ey * mv[10], dz = ez * mv[11];
                float sn = sqrtf(dx * dx + dy * dy + dz * dz);
                sn_b[vox_idx] = sn;
                lmax = sn; lsum = sn;
            }
        }
    }
    s_max[lid] = lmax; s_sum[lid] = lsum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (lid < s) {
            float a = s_max[lid], bb = s_max[lid + s];
            s_max[lid] = (isnan(bb) || bb > a) ? bb : a;
            s_sum[lid] += s_sum[lid + s];
        }
        __syncthreads();
    }
    if (lid == 0) {
        int64_t off = (b * n_blocks_per_b + local_blk) * 2;
        block_stats[off] = s_max[0];
        block_stats[off + 1] = s_sum[0];
    }
}

__global__ void direct_invert_reduce_batch_cu_kern(
    const float* __restrict__ block_stats, const float* __restrict__ mean_denoms,
    const int32_t* __restrict__ dims,
    float* __restrict__ state_batch, int batch, int n_blocks_per_b,
    float max_thresh, float mean_thresh, int iteration) {
    int b = blockIdx.x;
    if (b >= batch) return;
    int lid = threadIdx.x;
    if (dims[3 * b] <= 0 || dims[3 * b + 1] <= 0 || dims[3 * b + 2] <= 0) {
        if (lid == 0) {
            state_batch[3 * b] = 0.0f;
            state_batch[3 * b + 1] = 0.0f;
            state_batch[3 * b + 2] = 0.0f;
        }
        return;
    }
    if (iteration > 0 && state_batch[3 * b + 2] < 0.5f) {
        if (lid == 0) { state_batch[3 * b + 1] = 0.0f; state_batch[3 * b + 2] = 0.0f; }
        return;
    }
    __shared__ float s_max[256];
    __shared__ float s_sum[256];
    float lmax = 0.0f, lsum = 0.0f;
    int64_t base = static_cast<int64_t>(b) * n_blocks_per_b * 2;
    for (int k = lid; k < n_blocks_per_b; k += 256) {
        float bm = block_stats[base + 2 * k], bs = block_stats[base + 2 * k + 1];
        lmax = (isnan(bm) || bm > lmax) ? bm : lmax;
        lsum += bs;
    }
    s_max[lid] = lmax; s_sum[lid] = lsum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (lid < s) {
            float a = s_max[lid], bb = s_max[lid + s];
            s_max[lid] = (isnan(bb) || bb > a) ? bb : a;
            s_sum[lid] += s_sum[lid + s];
        }
        __syncthreads();
    }
    if (lid == 0) {
        float max_err = s_max[0];
        float mean_err = s_sum[0] / mean_denoms[b];
        state_batch[3 * b] = max_err;
        state_batch[3 * b + 1] = 1.0f;
        state_batch[3 * b + 2] = (max_err <= max_thresh || mean_err <= mean_thresh) ? 0.0f : 1.0f;
    }
}

__global__ void direct_invert_upd_batch_cu_kern(
    float* __restrict__ v, const float* __restrict__ err, const float* __restrict__ snorm,
    const int32_t* __restrict__ dims, const float* __restrict__ state_batch,
    int batch, int z_max, int y_max, int x_max, float eps) {
    int64_t plane = static_cast<int64_t>(y_max) * x_max;
    int64_t vol = static_cast<int64_t>(z_max) * plane;
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= static_cast<int64_t>(batch) * vol) return;
    int64_t b = tid / vol, idx = tid % vol;
    if (state_batch[3 * b + 1] < 0.5f) return;
    int ix = static_cast<int>(idx % x_max), iy = static_cast<int>((idx / x_max) % y_max), iz = static_cast<int>(idx / plane);
    int nz_b = dims[3 * b], ny_b = dims[3 * b + 1], nx_b = dims[3 * b + 2];
    float* v_b = v + b * 3 * vol;
    if (iz >= nz_b || iy >= ny_b || ix >= nx_b ||
        iz == 0 || iz == nz_b - 1 || iy == 0 || iy == ny_b - 1 || ix == 0 || ix == nx_b - 1) {
        v_b[idx] = 0.0f; v_b[vol + idx] = 0.0f; v_b[2 * vol + idx] = 0.0f; return;
    }
    float sn = snorm[b * vol + idx];
    if (sn == 0.0f) return;
    float clip_th = eps * state_batch[3 * b];
    float denom = sn < 1e-10f ? 1e-10f : sn;
    float factor = eps * ((sn > clip_th) ? (clip_th / denom) : 1.0f);
    const float* err_b = err + b * 3 * vol;
    v_b[idx] -= factor * err_b[idx];
    v_b[vol + idx] -= factor * err_b[vol + idx];
    v_b[2 * vol + idx] -= factor * err_b[2 * vol + idx];
}

__global__ void direct_advect_batch_cu_kern(
    float* __restrict__ inv_field, const float* __restrict__ inv_inc,
    const float* __restrict__ white_prob, const float* __restrict__ white_contour,
    const float* __restrict__ gray_mask, const float* __restrict__ active,
    const float* __restrict__ m_vox_batch, const int32_t* __restrict__ dims,
    float* __restrict__ integrated, float* __restrict__ velocity,
    float* __restrict__ thickness, float* __restrict__ hit,
    float* __restrict__ total_out, float* __restrict__ warped_white_out,
    int batch, int z_max, int y_max, int x_max, int point) {
    int64_t plane = static_cast<int64_t>(y_max) * x_max;
    int64_t vol = static_cast<int64_t>(z_max) * plane;
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= static_cast<int64_t>(batch) * vol) return;
    int64_t b = tid / vol, idx = tid % vol;
    int ix = static_cast<int>(idx % x_max), iy = static_cast<int>((idx / x_max) % y_max), iz = static_cast<int>(idx / plane);
    int nz_b = dims[3 * b], ny_b = dims[3 * b + 1], nx_b = dims[3 * b + 2];
    if (iz >= nz_b || iy >= ny_b || ix >= nx_b) return;

    int64_t b3 = b * 3 * vol, b1 = b * vol;
    float* inv_f = inv_field + b3;
    const float* inc = inv_inc + b3;
    float* integ = integrated + b3;
    float* vel = velocity + b3;
    const float* wp = white_prob + b1;
    const float* wc = white_contour + b1;
    const float* gm_p = gray_mask + b1;
    const float* act_p = active + b1;
    float* th = thickness + b1;
    float* hit_p = hit + b1;
    float* tot_p = total_out + b1;
    float* ww_p = warped_white_out + b1;
    const float* mv = m_vox_batch + 12 * b;

    float act = act_p[idx];
    float ivx = inv_f[idx], ivy = inv_f[vol + idx], ivz = inv_f[2 * vol + idx];
    if (act == 0.0f && ivx == 0.0f && ivy == 0.0f && ivz == 0.0f &&
        inc[idx] == 0.0f && inc[vol + idx] == 0.0f && inc[2 * vol + idx] == 0.0f) {
        ww_p[idx] = wp[idx];
        if (point == 0) {
            hit_p[idx] = 0.0f; th[idx] = 0.0f; tot_p[idx] = 0.0f;
            integ[idx] = 0.0f; integ[vol + idx] = 0.0f; integ[2 * vol + idx] = 0.0f;
            vel[idx] = 0.0f; vel[vol + idx] = 0.0f; vel[2 * vol + idx] = 0.0f;
        }
        return;
    }
    float cgx = ix + mv[0] * ivx + mv[1] * ivy + mv[2] * ivz;
    float cgy = iy + mv[3] * ivx + mv[4] * ivy + mv[5] * ivz;
    float cgz = iz + mv[6] * ivx + mv[7] * ivy + mv[8] * ivz;
    float sdx = 0.0f, sdy = 0.0f, sdz = 0.0f;
    sample_border_3ch_strided_cu(inc, cgx, cgy, cgz, nz_b, ny_b, nx_b, vol, plane, x_max, sdx, sdy, sdz);
    float nvx = ivx + sdx, nvy = ivy + sdy, nvz = ivz + sdz;
    float igx = ix + mv[0] * nvx + mv[1] * nvy + mv[2] * nvz;
    float igy = iy + mv[3] * nvx + mv[4] * nvy + mv[5] * nvz;
    float igz = iz + mv[6] * nvx + mv[7] * nvy + mv[8] * nvz;
    ww_p[idx] = sample_border_1ch_strided_cu(wp, igx, igy, igz, nz_b, ny_b, nx_b, plane, x_max);

    if (point == 0) {
        float ux = integ[idx], uy = integ[vol + idx], uz = integ[2 * vol + idx];
        float thv = sqrtf(ux * ux + uy * uy + uz * uz) * wc[idx];
        hit_p[idx] = wc[idx]; th[idx] = thv; tot_p[idx] = thv;
        integ[idx] = 0.0f; integ[vol + idx] = 0.0f; integ[2 * vol + idx] = 0.0f;
        vel[idx] *= act; vel[vol + idx] *= act; vel[2 * vol + idx] *= act;
    } else {
        float gm = gm_p[idx];
        if (gm != 0.0f) {
            float wc_s = 0.0f, th_s = 0.0f;
            sample_zeros_2ch_strided_cu(wc, th, igx, igy, igz, nz_b, ny_b, nx_b, plane, x_max, wc_s, th_s);
            hit_p[idx] += wc_s * gm;
            tot_p[idx] += th_s * gm;
        }
        integ[idx] *= act; integ[vol + idx] *= act; integ[2 * vol + idx] *= act;
    }
    inv_f[idx] = nvx * act; inv_f[vol + idx] = nvy * act; inv_f[2 * vol + idx] = nvz * act;
}

__global__ void direct_grad_force_batch_cu_kern(
    const float* __restrict__ smoothed_white, const float* __restrict__ warped_white,
    const float* __restrict__ gray_prob, const float* __restrict__ gray_mask,
    const float* __restrict__ m_vox_batch, const int32_t* __restrict__ dims,
    float* __restrict__ fwd_inc, float* __restrict__ energy_blocks,
    int batch, int z_max, int y_max, int x_max, int n_blocks_per_b, float grad_step) {
    int64_t b = blockIdx.x / n_blocks_per_b;
    int64_t local_blk = blockIdx.x % n_blocks_per_b;
    if (b >= batch) return;
    __shared__ float s_sum[256];
    int lid = threadIdx.x;
    int64_t plane = static_cast<int64_t>(y_max) * x_max;
    int64_t vol = static_cast<int64_t>(z_max) * plane;
    int64_t idx = local_blk * 256 + lid;
    int nz_b = dims[3 * b], ny_b = dims[3 * b + 1], nx_b = dims[3 * b + 2];
    float local_e = 0.0f;
    if (idx < vol) {
        int ix = static_cast<int>(idx % x_max), iy = static_cast<int>((idx / x_max) % y_max), iz = static_cast<int>(idx / plane);
        if (iz < nz_b && iy < ny_b && ix < nx_b) {
            int64_t b1 = b * vol, b3 = b * 3 * vol;
            const float* sw = smoothed_white + b1;
            const float* mv = m_vox_batch + 12 * b;
            float gm = gray_mask[b1 + idx], gp = gray_prob[b1 + idx];
            float delta = warped_white[b1 + idx] - gp;
            if (gm != 0.0f) {
                local_e = fabsf(delta) * gm;
                float gx = 0.0f, gy = 0.0f, gz = 0.0f;
                if (nx_b > 1) {
                    if (ix == 0) gx = (sw[idx + 1] - sw[idx]) * mv[9];
                    else if (ix == nx_b - 1) gx = (sw[idx] - sw[idx - 1]) * mv[9];
                    else gx = (sw[idx + 1] - sw[idx - 1]) * (0.5f * mv[9]);
                }
                if (ny_b > 1) {
                    if (iy == 0) gy = (sw[idx + x_max] - sw[idx]) * mv[10];
                    else if (iy == ny_b - 1) gy = (sw[idx] - sw[idx - x_max]) * mv[10];
                    else gy = (sw[idx + x_max] - sw[idx - x_max]) * (0.5f * mv[10]);
                }
                if (nz_b > 1) {
                    if (iz == 0) gz = (sw[idx + plane] - sw[idx]) * mv[11];
                    else if (iz == nz_b - 1) gz = (sw[idx] - sw[idx - plane]) * mv[11];
                    else gz = (sw[idx + plane] - sw[idx - plane]) * (0.5f * mv[11]);
                }
                float norm = sqrtf(gx * gx + gy * gy + gz * gz);
                if (norm > 1e-3f) { float inv_n = 1.0f / norm; gx *= inv_n; gy *= inv_n; gz *= inv_n; }
                else { gx = 0.0f; gy = 0.0f; gz = 0.0f; }
                float speed = -delta * gp * gm * grad_step;
                fwd_inc[b3 + idx] += sanitize_nan_inf_cu(gx * speed);
                fwd_inc[b3 + vol + idx] += sanitize_nan_inf_cu(gy * speed);
                fwd_inc[b3 + 2 * vol + idx] += sanitize_nan_inf_cu(gz * speed);
            }
        }
    }
    s_sum[lid] = local_e;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (lid < s) s_sum[lid] += s_sum[lid + s]; __syncthreads(); }
    if (lid == 0) energy_blocks[b * n_blocks_per_b + local_blk] = s_sum[0];
}

__global__ void direct_reduce_energy_batch_cu_kern(
    const float* __restrict__ energy_blocks, float* __restrict__ energy_batch,
    int batch, int n_blocks_per_b) {
    int b = blockIdx.x;
    if (b >= batch) return;
    __shared__ float s_sum[256];
    int lid = threadIdx.x;
    float lsum = 0.0f;
    for (int k = lid; k < n_blocks_per_b; k += 256) lsum += energy_blocks[static_cast<int64_t>(b) * n_blocks_per_b + k];
    s_sum[lid] = lsum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (lid < s) s_sum[lid] += s_sum[lid + s]; __syncthreads(); }
    if (lid == 0) energy_batch[b] += s_sum[0];
}

__global__ void direct_post_update_batch_cu_kern(
    const float* __restrict__ smooth_hit, const float* __restrict__ smooth_total,
    const float* __restrict__ gray_mask, const float* __restrict__ fwd_inc,
    const int32_t* __restrict__ dims, float* __restrict__ thickness,
    float* __restrict__ velocity, int batch, int z_max, int y_max, int x_max,
    int64_t hit_b_stride, int64_t tot_b_stride, float prior) {
    int64_t plane = static_cast<int64_t>(y_max) * x_max;
    int64_t vol = static_cast<int64_t>(z_max) * plane;
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= static_cast<int64_t>(batch) * vol) return;
    int64_t b = tid / vol, idx = tid % vol;
    int ix = static_cast<int>(idx % x_max), iy = static_cast<int>((idx / x_max) % y_max), iz = static_cast<int>(idx / plane);
    int nz_b = dims[3 * b], ny_b = dims[3 * b + 1], nx_b = dims[3 * b + 2];
    int64_t b3 = b * 3 * vol, b1 = b * vol;
    if (iz >= nz_b || iy >= ny_b || ix >= nx_b) {
        thickness[b1 + idx] = 0.0f;
        velocity[b3 + idx] = 0.0f; velocity[b3 + vol + idx] = 0.0f; velocity[b3 + 2 * vol + idx] = 0.0f;
        return;
    }
    float sh = smooth_hit[b * hit_b_stride + idx];
    float st = smooth_total[b * tot_b_stride + idx];
    float gm = gray_mask[b1 + idx];
    float est = (sh > 0.001f) ? (fmaxf(st / fmaxf(sh, 0.001f), 0.0f) * gm) : 0.0f;
    thickness[b1 + idx] = est;
    float vx = velocity[b3 + idx] + fwd_inc[b3 + idx];
    float vy = velocity[b3 + vol + idx] + fwd_inc[b3 + vol + idx];
    float vz = velocity[b3 + 2 * vol + idx] + fwd_inc[b3 + 2 * vol + idx];
    if (prior > 0.0f && gm > 0.0f) {
        float frac = fminf(prior / fmaxf(est, 1e-6f), 1.0f);
        float sc = frac * frac;
        vx *= sc; vy *= sc; vz *= sc;
    }
    velocity[b3 + idx] = vx; velocity[b3 + vol + idx] = vy; velocity[b3 + 2 * vol + idx] = vz;
}

__global__ void direct_zero_boundary_batch_cu_kern(
    float* __restrict__ field, const int32_t* __restrict__ dims,
    int batch, int channels, int z_max, int y_max, int x_max) {
    int64_t plane = static_cast<int64_t>(y_max) * x_max;
    int64_t vol = static_cast<int64_t>(z_max) * plane;
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= static_cast<int64_t>(batch) * channels * vol) return;
    int64_t b = (tid / vol) / channels, idx = tid % vol;
    int ix = static_cast<int>(idx % x_max), iy = static_cast<int>((idx / x_max) % y_max), iz = static_cast<int>(idx / plane);
    int nz_b = dims[3 * b], ny_b = dims[3 * b + 1], nx_b = dims[3 * b + 2];
    if (iz == 0 || iz >= nz_b - 1 || iy == 0 || iy >= ny_b - 1 || ix == 0 || ix >= nx_b - 1) field[tid] = 0.0f;
}

}  // namespace

void conv1d_3d_cf_cuda(
    at::Tensor src, at::Tensor weights, at::Tensor dst,
    int64_t bc, int64_t nz, int64_t ny, int64_t nx, int64_t radius, int64_t axis) {
    int64_t total = bc * nz * ny * nx;
    if (total <= 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    conv1d_3d_cf_cu_kern<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
        src.data_ptr<float>(), weights.data_ptr<float>(), dst.data_ptr<float>(),
        bc, static_cast<int>(nz), static_cast<int>(ny), static_cast<int>(nx),
        static_cast<int>(radius), static_cast<int>(axis), true);
}

void conv1d_zero_3d_cf_cuda(
    at::Tensor src, at::Tensor weights, at::Tensor dst,
    int64_t bc, int64_t nz, int64_t ny, int64_t nx, int64_t radius, int64_t axis) {
    int64_t total = bc * nz * ny * nx;
    if (total <= 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    conv1d_3d_cf_cu_kern<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
        src.data_ptr<float>(), weights.data_ptr<float>(), dst.data_ptr<float>(),
        bc, static_cast<int>(nz), static_cast<int>(ny), static_cast<int>(nx),
        static_cast<int>(radius), static_cast<int>(axis), false);
}

void conv1d_batch_3d_cf_cuda(
    at::Tensor src, at::Tensor weights_2d, at::Tensor radii, at::Tensor dims, at::Tensor dst,
    int64_t batch, int64_t channels, int64_t z_max, int64_t y_max, int64_t x_max, int64_t axis) {
    int64_t total = batch * channels * z_max * y_max * x_max;
    if (total <= 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    conv1d_batch_3d_cf_cu_kern<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
        src.data_ptr<float>(), weights_2d.data_ptr<float>(),
        radii.data_ptr<int32_t>(), dims.data_ptr<int32_t>(), dst.data_ptr<float>(),
        static_cast<int>(batch), static_cast<int>(channels),
        static_cast<int>(z_max), static_cast<int>(y_max), static_cast<int>(x_max),
        static_cast<int>(weights_2d.size(1)), static_cast<int>(axis));
}

void direct_binary_contour_batch_3d_cuda(at::Tensor mask, at::Tensor dims, at::Tensor contour_out) {
    int64_t batch = mask.size(0), z_max = mask.size(2), y_max = mask.size(3), x_max = mask.size(4);
    int64_t total = batch * z_max * y_max * x_max;
    if (total <= 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    direct_binary_contour_batch_cu_kern<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
        mask.data_ptr<float>(), dims.data_ptr<int32_t>(), contour_out.data_ptr<float>(),
        static_cast<int>(batch), static_cast<int>(z_max), static_cast<int>(y_max), static_cast<int>(x_max));
}

void direct_invert_batch_3d_cuda(
    at::Tensor field, at::Tensor v, at::Tensor m_vox_batch, at::Tensor dims,
    at::Tensor mean_denoms, at::Tensor err, at::Tensor snorm,
    int64_t iterations, double max_thresh, double mean_thresh) {
    int64_t batch = field.size(0), z_max = field.size(2), y_max = field.size(3), x_max = field.size(4);
    int64_t vol = z_max * y_max * x_max;
    if (batch <= 0 || vol <= 0 || iterations <= 0) return;
    int n_blocks_per_b = static_cast<int>((vol + 255) / 256);
    auto block_stats = at::empty({batch, n_blocks_per_b, 2}, field.options());
    auto state_batch = at::zeros({batch, 3}, field.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream.stream(), &cap_status);
    const bool can_host_poll = (cap_status == cudaStreamCaptureStatusNone);

    for (int it = 0; it < static_cast<int>(iterations); ++it) {
        direct_invert_res_batch_cu_kern<<<static_cast<unsigned>(batch * n_blocks_per_b), 256, 0, stream>>>(
            field.data_ptr<float>(), v.data_ptr<float>(), m_vox_batch.data_ptr<float>(),
            dims.data_ptr<int32_t>(), state_batch.data_ptr<float>(),
            err.data_ptr<float>(), snorm.data_ptr<float>(), block_stats.data_ptr<float>(),
            static_cast<int>(batch), static_cast<int>(z_max), static_cast<int>(y_max), static_cast<int>(x_max),
            n_blocks_per_b, it);
        direct_invert_reduce_batch_cu_kern<<<static_cast<unsigned>(batch), 256, 0, stream>>>(
            block_stats.data_ptr<float>(), mean_denoms.data_ptr<float>(), dims.data_ptr<int32_t>(),
            state_batch.data_ptr<float>(),
            static_cast<int>(batch), n_blocks_per_b, static_cast<float>(max_thresh), static_cast<float>(mean_thresh), it);
        direct_invert_upd_batch_cu_kern<<<static_cast<unsigned>((batch * vol + 255) / 256), 256, 0, stream>>>(
            v.data_ptr<float>(), err.data_ptr<float>(), snorm.data_ptr<float>(),
            dims.data_ptr<int32_t>(), state_batch.data_ptr<float>(),
            static_cast<int>(batch), static_cast<int>(z_max), static_cast<int>(y_max), static_cast<int>(x_max),
            it == 0 ? 0.75f : 0.5f);
        if (can_host_poll && ((it + 1) % 4 == 0) && (it + 1 < static_cast<int>(iterations))) {
            if (state_batch.select(1, 2).sum().item<float>() < 0.5f) {
                break;
            }
        }
    }
}

void direct_advect_batch_3d_cuda(
    at::Tensor inv_field, at::Tensor inv_inc, at::Tensor white_prob, at::Tensor white_contour,
    at::Tensor gray_mask, at::Tensor active, at::Tensor m_vox_batch, at::Tensor dims,
    at::Tensor integrated, at::Tensor velocity, at::Tensor thickness,
    at::Tensor hit, at::Tensor total, at::Tensor warped_white_out, int64_t point) {
    int64_t batch = inv_field.size(0), z_max = inv_field.size(2), y_max = inv_field.size(3), x_max = inv_field.size(4);
    int64_t tot = batch * z_max * y_max * x_max;
    if (tot <= 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    direct_advect_batch_cu_kern<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, stream>>>(
        inv_field.data_ptr<float>(), inv_inc.data_ptr<float>(),
        white_prob.data_ptr<float>(), white_contour.data_ptr<float>(),
        gray_mask.data_ptr<float>(), active.data_ptr<float>(),
        m_vox_batch.data_ptr<float>(), dims.data_ptr<int32_t>(),
        integrated.data_ptr<float>(), velocity.data_ptr<float>(),
        thickness.data_ptr<float>(), hit.data_ptr<float>(),
        total.data_ptr<float>(), warped_white_out.data_ptr<float>(),
        static_cast<int>(batch), static_cast<int>(z_max), static_cast<int>(y_max), static_cast<int>(x_max),
        static_cast<int>(point));
}

void direct_grad_force_batch_3d_cuda(
    at::Tensor smoothed_white, at::Tensor warped_white, at::Tensor gray_prob, at::Tensor gray_mask,
    at::Tensor m_vox_batch, at::Tensor dims, at::Tensor fwd_inc, at::Tensor energy_batch,
    double grad_step) {
    int64_t batch = warped_white.size(0), z_max = warped_white.size(2), y_max = warped_white.size(3), x_max = warped_white.size(4);
    int64_t vol = z_max * y_max * x_max;
    if (batch <= 0 || vol <= 0) return;
    int n_blocks_per_b = static_cast<int>((vol + 255) / 256);
    auto energy_blocks = at::empty({batch, n_blocks_per_b}, warped_white.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    direct_grad_force_batch_cu_kern<<<static_cast<unsigned>(batch * n_blocks_per_b), 256, 0, stream>>>(
        smoothed_white.data_ptr<float>(), warped_white.data_ptr<float>(),
        gray_prob.data_ptr<float>(), gray_mask.data_ptr<float>(),
        m_vox_batch.data_ptr<float>(), dims.data_ptr<int32_t>(),
        fwd_inc.data_ptr<float>(), energy_blocks.data_ptr<float>(),
        static_cast<int>(batch), static_cast<int>(z_max), static_cast<int>(y_max), static_cast<int>(x_max),
        n_blocks_per_b, static_cast<float>(grad_step));
    direct_reduce_energy_batch_cu_kern<<<static_cast<unsigned>(batch), 256, 0, stream>>>(
        energy_blocks.data_ptr<float>(), energy_batch.data_ptr<float>(),
        static_cast<int>(batch), n_blocks_per_b);
}

void direct_post_update_batch_3d_cuda(
    at::Tensor smooth_hit, at::Tensor smooth_total, at::Tensor gray_mask,
    at::Tensor fwd_inc, at::Tensor dims, at::Tensor thickness, at::Tensor velocity,
    double thickness_prior) {
    int64_t batch = gray_mask.size(0), z_max = gray_mask.size(2), y_max = gray_mask.size(3), x_max = gray_mask.size(4);
    int64_t tot = batch * z_max * y_max * x_max;
    if (tot <= 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    direct_post_update_batch_cu_kern<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, stream>>>(
        smooth_hit.data_ptr<float>(), smooth_total.data_ptr<float>(),
        gray_mask.data_ptr<float>(), fwd_inc.data_ptr<float>(),
        dims.data_ptr<int32_t>(), thickness.data_ptr<float>(), velocity.data_ptr<float>(),
        static_cast<int>(batch), static_cast<int>(z_max), static_cast<int>(y_max), static_cast<int>(x_max),
        smooth_hit.stride(0), smooth_total.stride(0), static_cast<float>(thickness_prior));
}

void direct_zero_boundary_batch_3d_cuda(at::Tensor field, at::Tensor dims) {
    int64_t batch = field.size(0), channels = field.size(1);
    int64_t z_max = field.size(2), y_max = field.size(3), x_max = field.size(4);
    int64_t tot = batch * channels * z_max * y_max * x_max;
    if (tot <= 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    direct_zero_boundary_batch_cu_kern<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, stream>>>(
        field.data_ptr<float>(), dims.data_ptr<int32_t>(),
        static_cast<int>(batch), static_cast<int>(channels),
        static_cast<int>(z_max), static_cast<int>(y_max), static_cast<int>(x_max));
}

}  // namespace antstorch

#endif  // ANTSTORCH_WITH_CUDA
