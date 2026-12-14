#if defined(ANTSTORCH_WITH_CUDA)

#include "ops.h"

#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/abs.h>
#include <ATen/ops/amax.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <ATen/ops/zeros.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace antstorch {

namespace {

__device__ __forceinline__ void atomic_add_q64_cu(int64_t* acc, int64_t pos, float val, double scale) {
    int64_t q = llrint(static_cast<double>(val) * scale);
    if (q != 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&acc[pos]), static_cast<unsigned long long>(q));
    }
}

__global__ void scatter_add_q64_accum_cu_kern(
    const int64_t* __restrict__ idx_1d, const float* __restrict__ src_2d,
    int64_t* __restrict__ acc_q64, int64_t n_items, int64_t k_rows, int64_t c_dim, double scale) {
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= n_items * c_dim) return;
    int64_t i = tid / c_dim, c = tid % c_dim;
    int64_t row = idx_1d[i];
    if (row < 0 || row >= k_rows) return;
    atomic_add_q64_cu(acc_q64, row * c_dim + c, src_2d[tid], scale);
}

__global__ void scatter_add_q64_finalize_cu_kern(
    const int64_t* __restrict__ acc_q64, float* __restrict__ dst_2d,
    int64_t total, double inv_scale, bool add_into_dst) {
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    float delta = static_cast<float>(static_cast<double>(acc_q64[tid]) * inv_scale);
    dst_2d[tid] = add_into_dst ? (dst_2d[tid] + delta) : delta;
}

__global__ void jacobian_det_3d_cu_kern(
    const float* __restrict__ u, const float* __restrict__ dm, float* __restrict__ out,
    int batch, int nz, int ny, int nx, float inv_hz, float inv_hy, float inv_hx) {
    int64_t plane = static_cast<int64_t>(ny) * nx;
    int64_t vol = static_cast<int64_t>(nz) * plane;
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= static_cast<int64_t>(batch) * vol) return;

    int64_t b = tid / vol, rem = tid % vol;
    int ix = static_cast<int>(rem % nx), iy = static_cast<int>((rem / nx) % ny), iz = static_cast<int>(rem / plane);
    int64_t row_s = static_cast<int64_t>(nx) * 3, plane_s = static_cast<int64_t>(ny) * row_s;
    const float* ub = u + b * nz * plane_s;

    int zm = max(0, iz - 1), zp = min(nz - 1, iz + 1);
    int ym = max(0, iy - 1), yp = min(ny - 1, iy + 1);
    int xm = max(0, ix - 1), xp = min(nx - 1, ix + 1);
    float sz = (nz <= 1) ? 0.0f : ((iz == 0 || iz == nz - 1) ? inv_hz : 0.5f * inv_hz);
    float sy = (ny <= 1) ? 0.0f : ((iy == 0 || iy == ny - 1) ? inv_hy : 0.5f * inv_hy);
    float sx = (nx <= 1) ? 0.0f : ((ix == 0 || ix == nx - 1) ? inv_hx : 0.5f * inv_hx);

    int64_t c3 = static_cast<int64_t>(ix) * 3;
    int64_t zp_o = static_cast<int64_t>(zp) * plane_s + static_cast<int64_t>(iy) * row_s + c3;
    int64_t zm_o = static_cast<int64_t>(zm) * plane_s + static_cast<int64_t>(iy) * row_s + c3;
    int64_t yp_o = static_cast<int64_t>(iz) * plane_s + static_cast<int64_t>(yp) * row_s + c3;
    int64_t ym_o = static_cast<int64_t>(iz) * plane_s + static_cast<int64_t>(ym) * row_s + c3;
    int64_t cur = static_cast<int64_t>(iz) * plane_s + static_cast<int64_t>(iy) * row_s;

    float g00 = (ub[zp_o] - ub[zm_o]) * sz, g10 = (ub[zp_o + 1] - ub[zm_o + 1]) * sz, g20 = (ub[zp_o + 2] - ub[zm_o + 2]) * sz;
    float g01 = (ub[yp_o] - ub[ym_o]) * sy, g11 = (ub[yp_o + 1] - ub[ym_o + 1]) * sy, g21 = (ub[yp_o + 2] - ub[ym_o + 2]) * sy;
    float g02 = (ub[cur + xp * 3] - ub[cur + xm * 3]) * sx;
    float g12 = (ub[cur + xp * 3 + 1] - ub[cur + xm * 3 + 1]) * sx;
    float g22 = (ub[cur + xp * 3 + 2] - ub[cur + xm * 3 + 2]) * sx;

    float f00 = 1.0f + g00 * dm[0] + g01 * dm[3] + g02 * dm[6];
    float f01 = g00 * dm[1] + g01 * dm[4] + g02 * dm[7];
    float f02 = g00 * dm[2] + g01 * dm[5] + g02 * dm[8];
    float f10 = g10 * dm[0] + g11 * dm[3] + g12 * dm[6];
    float f11 = 1.0f + g10 * dm[1] + g11 * dm[4] + g12 * dm[7];
    float f12 = g10 * dm[2] + g11 * dm[5] + g12 * dm[8];
    float f20 = g20 * dm[0] + g21 * dm[3] + g22 * dm[6];
    float f21 = g20 * dm[1] + g21 * dm[4] + g22 * dm[7];
    float f22 = 1.0f + g20 * dm[2] + g21 * dm[5] + g22 * dm[8];
    out[tid] = f00 * (f11 * f22 - f12 * f21) - f01 * (f10 * f22 - f12 * f20) + f02 * (f10 * f21 - f11 * f20);
}

__device__ __forceinline__ float det3_cu(const float* r0, const float* r1, const float* r2, float sc) {
    return sc * (r0[0] * (r1[1] * r2[2] - r1[2] * r2[1]) +
                 r0[1] * (r1[2] * r2[0] - r1[0] * r2[2]) +
                 r0[2] * (r1[0] * r2[1] - r1[1] * r2[0]));
}

__global__ void dual_fd_jacobian_min_3d_cu_kern(
    const float* __restrict__ u, const float* __restrict__ dm, float* __restrict__ out,
    int batch, int nz, int ny, int nx, float hz, float hy, float hx,
    float inv_12hz, float inv_12hy, float inv_12hx, float s_d, bool include_4th) {
    int64_t plane = static_cast<int64_t>(ny) * nx;
    int64_t vol = static_cast<int64_t>(nz) * plane;
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= static_cast<int64_t>(batch) * vol) return;

    int64_t b = tid / vol, rem = tid % vol;
    int ix = static_cast<int>(rem % nx), iy = static_cast<int>((rem / nx) % ny), iz = static_cast<int>(rem / plane);
    int64_t row_s = static_cast<int64_t>(nx) * 3, plane_s = static_cast<int64_t>(ny) * row_s;
    const float* ub = u + b * nz * plane_s;

    int zm1 = max(0, iz - 1), zp1 = min(nz - 1, iz + 1);
    int ym1 = max(0, iy - 1), yp1 = min(ny - 1, iy + 1);
    int xm1 = max(0, ix - 1), xp1 = min(nx - 1, ix + 1);
    float inv_sz2 = (nz <= 1) ? 0.0f : (1.0f / fmaxf((zp1 - zm1) * hz, 1e-12f));
    float inv_sy2 = (ny <= 1) ? 0.0f : (1.0f / fmaxf((yp1 - ym1) * hy, 1e-12f));
    float inv_sx2 = (nx <= 1) ? 0.0f : (1.0f / fmaxf((xp1 - xm1) * hx, 1e-12f));

    int64_t y_cur = static_cast<int64_t>(iy) * row_s, z_cur = static_cast<int64_t>(iz) * plane_s, c3 = static_cast<int64_t>(ix) * 3;
    const float* uz_m1 = ub + static_cast<int64_t>(zm1) * plane_s + y_cur + c3;
    const float* uz_p1 = ub + static_cast<int64_t>(zp1) * plane_s + y_cur + c3;
    const float* uy_m1 = ub + z_cur + static_cast<int64_t>(ym1) * row_s + c3;
    const float* uy_p1 = ub + z_cur + static_cast<int64_t>(yp1) * row_s + c3;
    const float* ux_m1 = ub + z_cur + y_cur + static_cast<int64_t>(xm1) * 3;
    const float* ux_p1 = ub + z_cur + y_cur + static_cast<int64_t>(xp1) * 3;

    float r2_0[3], r2_1[3], r2_2[3];
    for (int c = 0; c < 3; ++c) {
        r2_0[c] = dm[c] + ((nz <= 1) ? 0.0f : (uz_p1[c] - uz_m1[c]) * inv_sz2);
        r2_1[c] = dm[3 + c] + ((ny <= 1) ? 0.0f : (uy_p1[c] - uy_m1[c]) * inv_sy2);
        r2_2[c] = dm[6 + c] + ((nx <= 1) ? 0.0f : (ux_p1[c] - ux_m1[c]) * inv_sx2);
    }
    float det2 = det3_cu(r2_0, r2_1, r2_2, s_d);
    if (!include_4th) { out[tid] = det2; return; }

    int zm2 = max(0, iz - 2), zp2 = min(nz - 1, iz + 2);
    int ym2 = max(0, iy - 2), yp2 = min(ny - 1, iy + 2);
    int xm2 = max(0, ix - 2), xp2 = min(nx - 1, ix + 2);
    const float* uz_m2 = ub + static_cast<int64_t>(zm2) * plane_s + y_cur + c3;
    const float* uz_p2 = ub + static_cast<int64_t>(zp2) * plane_s + y_cur + c3;
    const float* uy_m2 = ub + z_cur + static_cast<int64_t>(ym2) * row_s + c3;
    const float* uy_p2 = ub + z_cur + static_cast<int64_t>(yp2) * row_s + c3;
    const float* ux_m2 = ub + z_cur + y_cur + static_cast<int64_t>(xm2) * 3;
    const float* ux_p2 = ub + z_cur + y_cur + static_cast<int64_t>(xp2) * 3;

    float r4_0[3], r4_1[3], r4_2[3];
    for (int c = 0; c < 3; ++c) {
        r4_0[c] = dm[c] + ((nz <= 1) ? 0.0f : (uz_m2[c] - 8.0f * uz_m1[c] + 8.0f * uz_p1[c] - uz_p2[c]) * inv_12hz);
        r4_1[c] = dm[3 + c] + ((ny <= 1) ? 0.0f : (uy_m2[c] - 8.0f * uy_m1[c] + 8.0f * uy_p1[c] - uy_p2[c]) * inv_12hy);
        r4_2[c] = dm[6 + c] + ((nx <= 1) ? 0.0f : (ux_m2[c] - 8.0f * ux_m1[c] + 8.0f * ux_p1[c] - ux_p2[c]) * inv_12hx);
    }
    out[tid] = fminf(det2, det3_cu(r4_0, r4_1, r4_2, s_d));
}

__global__ void vec3_affine_3d_cu_kern(
    const float* __restrict__ x, const float* __restrict__ m, const float* __restrict__ base,
    float* __restrict__ out, int64_t n_total, int64_t n_vox, bool has_base, bool base_bcast,
    float sign, float b0, float b1, float b2) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_total) return;
    float v0 = sign * x[3 * i], v1 = sign * x[3 * i + 1], v2 = sign * x[3 * i + 2];
    if (has_base) {
        int64_t bi = base_bcast ? (i % n_vox) : i;
        v0 += base[3 * bi]; v1 += base[3 * bi + 1]; v2 += base[3 * bi + 2];
    }
    out[3 * i] = v0 * m[0] + v1 * m[3] + v2 * m[6] + b0;
    out[3 * i + 1] = v0 * m[1] + v1 * m[4] + v2 * m[7] + b1;
    out[3 * i + 2] = v0 * m[2] + v1 * m[5] + v2 * m[8] + b2;
}

__global__ void n4_hist_block_accum_cu_kern(
    const float* __restrict__ log_img, const uint8_t* __restrict__ included,
    const float* __restrict__ minimum, const float* __restrict__ slope,
    float* __restrict__ partial_hist, int bc, int64_t n_vox, int bins, int n_blocks_per_bc) {
    __shared__ unsigned long long s_q64[512];
    int lid = threadIdx.x;
    for (int k = lid; k < bins; k += 256) s_q64[k] = 0ULL;
    __syncthreads();

    int c_idx = blockIdx.x / n_blocks_per_bc;
    int blk = blockIdx.x % n_blocks_per_bc;
    if (c_idx >= bc) return;

    int64_t v = static_cast<int64_t>(blk) * 256 + lid;
    if (v < n_vox) {
        int64_t idx = static_cast<int64_t>(c_idx) * n_vox + v;
        if (included[idx] != 0) {
            float cont = fminf(fmaxf((log_img[idx] - minimum[c_idx]) / slope[c_idx], 0.0f), static_cast<float>(bins - 1));
            int lo = static_cast<int>(floorf(cont));
            float frac = cont - lo;
            int hi = min(lo + 1, bins - 1);
            atomicAdd(&s_q64[lo], static_cast<unsigned long long>(llrint((1.0 - frac) * 16777216.0)));
            atomicAdd(&s_q64[hi], static_cast<unsigned long long>(llrint(frac * 16777216.0)));
        }
    }
    __syncthreads();

    int64_t out_base = static_cast<int64_t>(blockIdx.x) * bins;
    for (int b = lid; b < bins; b += 256) {
        partial_hist[out_base + b] = static_cast<float>(static_cast<double>(s_q64[b]) * (1.0 / 16777216.0));
    }
}

__global__ void n4_hist_reduce_blocks_cu_kern(
    const float* __restrict__ partial_hist, float* __restrict__ hist_out,
    int bc, int bins, int n_blocks_per_bc) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= bc * bins) return;
    int c_idx = tid / bins, b = tid % bins;
    double acc = 0.0;
    int64_t base = static_cast<int64_t>(c_idx) * n_blocks_per_bc * bins + b;
    for (int blk = 0; blk < n_blocks_per_bc; ++blk) acc += partial_hist[base + static_cast<int64_t>(blk) * bins];
    hist_out[tid] = static_cast<float>(acc);
}

__global__ void n4_hist_lookup_cu_kern(
    const float* __restrict__ log_img, const uint8_t* __restrict__ included,
    const float* __restrict__ minimum, const float* __restrict__ slope,
    const float* __restrict__ hist_range, const float* __restrict__ mapping,
    float* __restrict__ out, int bc, int64_t n_vox, int bins, float eps) {
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= static_cast<int64_t>(bc) * n_vox) return;
    if (included[tid] == 0) { out[tid] = 0.0f; return; }
    int c_idx = static_cast<int>(tid / n_vox);
    if (hist_range[c_idx] <= eps) { out[tid] = log_img[tid]; return; }
    float cont = fminf(fmaxf((log_img[tid] - minimum[c_idx]) / slope[c_idx], 0.0f), static_cast<float>(bins - 1));
    int lo = static_cast<int>(floorf(cont));
    float frac = cont - lo;
    int hi = min(lo + 1, bins - 1);
    const float* mrow = mapping + static_cast<int64_t>(c_idx) * bins;
    float m_lo = mrow[lo];
    out[tid] = m_lo + (mrow[hi] - m_lo) * frac;
}

__global__ void bspline_synthesize_3d_cu_kern(
    const float* __restrict__ coeff,
    const int32_t* __restrict__ idx_z, const float* __restrict__ w_z,
    const int32_t* __restrict__ idx_y, const float* __restrict__ w_y,
    const int32_t* __restrict__ idx_x, const float* __restrict__ w_x,
    float* __restrict__ out, int bc, int kz, int ky, int kx, int dz, int dy, int dx, bool stat_bnd) {
    int64_t d_plane = static_cast<int64_t>(dy) * dx, d_vol = static_cast<int64_t>(dz) * d_plane;
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= static_cast<int64_t>(bc) * d_vol) return;

    int64_t bc_i = tid / d_vol, rem = tid % d_vol;
    int ix = static_cast<int>(rem % dx), iy = static_cast<int>((rem / dx) % dy), iz = static_cast<int>(rem / d_plane);
    if (stat_bnd && (iz == 0 || iz == dz - 1 || iy == 0 || iy == dy - 1 || ix == 0 || ix == dx - 1)) {
        out[tid] = 0.0f; return;
    }

    int64_t k_plane = static_cast<int64_t>(ky) * kx, k_vol = static_cast<int64_t>(kz) * k_plane;
    const float* cvol = coeff + bc_i * k_vol;
    int ix0 = idx_x[4 * ix], ix1 = idx_x[4 * ix + 1], ix2 = idx_x[4 * ix + 2], ix3 = idx_x[4 * ix + 3];
    float wx0 = w_x[4 * ix], wx1 = w_x[4 * ix + 1], wx2 = w_x[4 * ix + 2], wx3 = w_x[4 * ix + 3];
    float acc = 0.0f;
    for (int a = 0; a < 4; ++a) {
        int64_t z_off = static_cast<int64_t>(idx_z[4 * iz + a]) * k_plane;
        float sy = 0.0f;
        for (int b = 0; b < 4; ++b) {
            const float* crow = cvol + z_off + static_cast<int64_t>(idx_y[4 * iy + b]) * kx;
            sy += w_y[4 * iy + b] * (crow[ix0] * wx0 + crow[ix1] * wx1 + crow[ix2] * wx2 + crow[ix3] * wx3);
        }
        acc += w_z[4 * iz + a] * sy;
    }
    out[tid] = acc;
}

__global__ void bspline_synthesize_bwd_q64_cu_kern(
    const float* __restrict__ gout,
    const int32_t* __restrict__ idx_z, const float* __restrict__ w_z,
    const int32_t* __restrict__ idx_y, const float* __restrict__ w_y,
    const int32_t* __restrict__ idx_x, const float* __restrict__ w_x,
    int64_t* __restrict__ acc_q64, int bc, int kz, int ky, int kx, int dz, int dy, int dx, bool stat_bnd, double scale) {
    int64_t d_plane = static_cast<int64_t>(dy) * dx, d_vol = static_cast<int64_t>(dz) * d_plane;
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= static_cast<int64_t>(bc) * d_vol) return;
    float gv = gout[tid];
    if (gv == 0.0f) return;
    int64_t bc_i = tid / d_vol, rem = tid % d_vol;
    int ix = static_cast<int>(rem % dx), iy = static_cast<int>((rem / dx) % dy), iz = static_cast<int>(rem / d_plane);
    if (stat_bnd && (iz == 0 || iz == dz - 1 || iy == 0 || iy == dy - 1 || ix == 0 || ix == dx - 1)) return;

    int64_t k_plane = static_cast<int64_t>(ky) * kx, base_k = bc_i * kz * k_plane;
    for (int a = 0; a < 4; ++a) {
        int64_t z_off = base_k + static_cast<int64_t>(idx_z[4 * iz + a]) * k_plane;
        float gwz = gv * w_z[4 * iz + a];
        for (int b = 0; b < 4; ++b) {
            int64_t yz_off = z_off + static_cast<int64_t>(idx_y[4 * iy + b]) * kx;
            float gwzy = gwz * w_y[4 * iy + b];
            for (int c = 0; c < 4; ++c) {
                atomic_add_q64_cu(acc_q64, yz_off + idx_x[4 * ix + c], gwzy * w_x[4 * ix + c], scale);
            }
        }
    }
}

__global__ void bspline_dense_fit_q64_cu_kern(
    const float* __restrict__ vals, const float* __restrict__ wgts,
    const int32_t* __restrict__ idx_z, const float* __restrict__ w_z,
    const int32_t* __restrict__ idx_y, const float* __restrict__ w_y,
    const int32_t* __restrict__ idx_x, const float* __restrict__ w_x,
    int64_t* __restrict__ om_q64, int64_t* __restrict__ de_q64,
    int bc, int kz, int ky, int kx, int dz, int dy, int dx, float eps, double scale_om, double scale_de) {
    int64_t d_plane = static_cast<int64_t>(dy) * dx, d_vol = static_cast<int64_t>(dz) * d_plane;
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= static_cast<int64_t>(bc) * d_vol) return;
    float wv = wgts[tid];
    if (wv == 0.0f) return;
    float vv = vals[tid];

    int64_t bc_i = tid / d_vol, rem = tid % d_vol;
    int ix = static_cast<int>(rem % dx), iy = static_cast<int>((rem / dx) % dy), iz = static_cast<int>(rem / d_plane);
    float sx2 = 0.0f, sy2 = 0.0f, sz2 = 0.0f;
    for (int l = 0; l < 4; ++l) {
        float bx = w_x[4 * ix + l], by = w_y[4 * iy + l], bz = w_z[4 * iz + l];
        sx2 += bx * bx; sy2 += by * by; sz2 += bz * bz;
    }
    float vws = (vv * wv) / fmaxf(sx2 * sy2 * sz2, eps);
    int64_t k_plane = static_cast<int64_t>(ky) * kx, base_k = bc_i * kz * k_plane;
    for (int a = 0; a < 4; ++a) {
        int64_t z_off = base_k + static_cast<int64_t>(idx_z[4 * iz + a]) * k_plane;
        float bz = w_z[4 * iz + a];
        for (int b = 0; b < 4; ++b) {
            int64_t yz_off = z_off + static_cast<int64_t>(idx_y[4 * iy + b]) * kx;
            float bzy = bz * w_y[4 * iy + b];
            for (int c = 0; c < 4; ++c) {
                float bv = bzy * w_x[4 * ix + c];
                float b2 = bv * bv;
                int64_t pos = yz_off + idx_x[4 * ix + c];
                atomic_add_q64_cu(om_q64, pos, wv * b2, scale_om);
                atomic_add_q64_cu(de_q64, pos, vws * b2 * bv, scale_de);
            }
        }
    }
}

__global__ void bspline_dense_fit_solve_q64_cu_kern(
    const int64_t* __restrict__ om_q64, const int64_t* __restrict__ de_q64,
    float* __restrict__ out, int64_t total, double inv_scale_om, double inv_scale_de, float eps) {
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    double om = static_cast<double>(om_q64[tid]) * inv_scale_om;
    double de = static_cast<double>(de_q64[tid]) * inv_scale_de;
    out[tid] = (om > static_cast<double>(eps)) ? static_cast<float>(de / om) : 0.0f;
}

}  // namespace

void fused_deterministic_scatter_add_f32_cuda(
    at::Tensor dst_2d, at::Tensor idx_1d_in, at::Tensor src_2d_in, bool add_into_dst) {
    auto src_2d = src_2d_in.contiguous();
    auto idx_1d = (idx_1d_in.scalar_type() == at::kLong)
                      ? idx_1d_in.contiguous()
                      : idx_1d_in.to(at::kLong).contiguous();
    int64_t k_rows = dst_2d.size(0), c_dim = dst_2d.size(1), n_items = idx_1d.numel();
    if (!add_into_dst) dst_2d.zero_();
    if (n_items <= 0 || k_rows <= 0 || c_dim <= 0) return;

    float max_abs = src_2d.abs().amax().item<float>();
    if (!(max_abs > 0.0f) || !std::isfinite(max_abs)) return;
    int exp_m = std::ilogb(max_abs);
    double scale = std::ldexp(1.0, 31 - exp_m), inv_scale = std::ldexp(1.0, exp_m - 31);

    auto acc_q64 = at::zeros({k_rows * c_dim}, dst_2d.options().dtype(at::kLong));
    auto stream = at::cuda::getCurrentCUDAStream();
    scatter_add_q64_accum_cu_kern<<<static_cast<unsigned>((n_items * c_dim + 255) / 256), 256, 0, stream>>>(
        idx_1d.data_ptr<int64_t>(), src_2d.data_ptr<float>(), acc_q64.data_ptr<int64_t>(),
        n_items, k_rows, c_dim, scale);
    scatter_add_q64_finalize_cu_kern<<<static_cast<unsigned>((k_rows * c_dim + 255) / 256), 256, 0, stream>>>(
        acc_q64.data_ptr<int64_t>(), dst_2d.data_ptr<float>(), k_rows * c_dim, inv_scale, true);
}

at::Tensor fused_jacobian_det_3d_cuda(
    at::Tensor u_t, double hz, double hy, double hx, at::Tensor d_rev_inv_t) {
    auto u = u_t.contiguous();
    auto d_inv = d_rev_inv_t.to(u.device(), at::kFloat).contiguous();
    auto out = at::empty({u.size(0), u.size(1), u.size(2), u.size(3)}, u.options());
    if (out.numel() <= 0) return out;
    jacobian_det_3d_cu_kern<<<static_cast<unsigned>((out.numel() + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        u.data_ptr<float>(), d_inv.data_ptr<float>(), out.data_ptr<float>(),
        static_cast<int>(u.size(0)), static_cast<int>(u.size(1)), static_cast<int>(u.size(2)), static_cast<int>(u.size(3)),
        1.0f / static_cast<float>(hz), 1.0f / static_cast<float>(hy), 1.0f / static_cast<float>(hx));
    return out;
}

at::Tensor fused_dual_fd_jacobian_min_3d_cuda(
    at::Tensor u_fd_t, double hz, double hy, double hx,
    at::Tensor d_rev_t_in, double s_d, bool include_4th) {
    auto u = u_fd_t.contiguous();
    auto dt = d_rev_t_in.to(u.device(), at::kFloat).contiguous();
    auto out = at::empty({u.size(0), u.size(1), u.size(2), u.size(3)}, u.options());
    if (out.numel() <= 0) return out;
    float fhz = static_cast<float>(hz), fhy = static_cast<float>(hy), fhx = static_cast<float>(hx);
    dual_fd_jacobian_min_3d_cu_kern<<<static_cast<unsigned>((out.numel() + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        u.data_ptr<float>(), dt.data_ptr<float>(), out.data_ptr<float>(),
        static_cast<int>(u.size(0)), static_cast<int>(u.size(1)), static_cast<int>(u.size(2)), static_cast<int>(u.size(3)),
        fhz, fhy, fhx,
        1.0f / std::max(12.0f * fhz, 1e-12f), 1.0f / std::max(12.0f * fhy, 1e-12f), 1.0f / std::max(12.0f * fhx, 1e-12f),
        static_cast<float>(s_d), include_4th);
    return out;
}

at::Tensor fused_vec3_affine_3d_cuda(
    at::Tensor x_t, at::Tensor m_mat_t, at::Tensor bias_opt_t, at::Tensor add_base_opt_t,
    bool subtract_x, bool base_bcast) {
    auto x = x_t.contiguous();
    auto out = at::empty_like(x);
    int64_t n_total = x.numel() / 3;
    if (n_total <= 0) return out;
    auto m_dev = m_mat_t.to(x.device(), at::kFloat).contiguous();
    bool has_bias = bias_opt_t.defined() && bias_opt_t.numel() == 3;
    auto bias_cpu = has_bias ? bias_opt_t.to(at::kCPU, at::kFloat).reshape({3}).contiguous() : at::Tensor();
    bool has_base = add_base_opt_t.defined() && add_base_opt_t.numel() > 0;
    auto base_c = has_base ? add_base_opt_t.contiguous() : at::Tensor();
    int64_t b_sz = (has_base && base_bcast) ? x.size(0) : 1;
    int64_t n_vox = n_total / std::max<int64_t>(1, b_sz);

    vec3_affine_3d_cu_kern<<<static_cast<unsigned>((n_total + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), m_dev.data_ptr<float>(), has_base ? base_c.data_ptr<float>() : nullptr,
        out.data_ptr<float>(), n_total, n_vox, has_base, base_bcast, subtract_x ? -1.0f : 1.0f,
        has_bias ? bias_cpu.data_ptr<float>()[0] : 0.0f,
        has_bias ? bias_cpu.data_ptr<float>()[1] : 0.0f,
        has_bias ? bias_cpu.data_ptr<float>()[2] : 0.0f);
    return out;
}

at::Tensor n4_histogram_accumulate_cuda(
    at::Tensor log_image_t, at::Tensor included_u8_t,
    at::Tensor minimum_t, at::Tensor slope_t, int64_t bins_i) {
    auto log_img = log_image_t.to(at::kFloat).contiguous();
    auto inc_u8 = (included_u8_t.scalar_type() == at::kByte)
                      ? included_u8_t.contiguous()
                      : included_u8_t.to(at::kByte).contiguous();
    int bc = static_cast<int>(log_img.size(0) * log_img.size(1));
    int64_t n_vox = log_img.numel() / std::max(1, bc);
    int bins = static_cast<int>(bins_i);
    TORCH_CHECK(bins <= 512, "n4_histogram_accumulate_cuda supports up to 512 bins");
    auto hist = at::zeros({bc, bins}, log_img.options());
    if (bc <= 0 || n_vox <= 0) return hist;

    auto min_c = minimum_t.to(at::kFloat).reshape({bc}).contiguous();
    auto slp_c = slope_t.to(at::kFloat).reshape({bc}).contiguous();
    int n_blk = static_cast<int>((n_vox + 255) / 256);
    auto partial = at::empty({bc * n_blk, bins}, log_img.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    n4_hist_block_accum_cu_kern<<<static_cast<unsigned>(bc * n_blk), 256, 0, stream>>>(
        log_img.data_ptr<float>(), inc_u8.data_ptr<uint8_t>(),
        min_c.data_ptr<float>(), slp_c.data_ptr<float>(),
        partial.data_ptr<float>(), bc, n_vox, bins, n_blk);
    n4_hist_reduce_blocks_cu_kern<<<static_cast<unsigned>((bc * bins + 255) / 256), 256, 0, stream>>>(
        partial.data_ptr<float>(), hist.data_ptr<float>(), bc, bins, n_blk);
    return hist;
}

at::Tensor n4_histogram_lookup_cuda(
    at::Tensor log_image_t, at::Tensor included_u8_t,
    at::Tensor minimum_t, at::Tensor slope_t, at::Tensor hist_range_t,
    at::Tensor mapping_t, int64_t bins_i, double eps_d) {
    auto log_img = log_image_t.to(at::kFloat).contiguous();
    auto inc_u8 = (included_u8_t.scalar_type() == at::kByte)
                      ? included_u8_t.contiguous()
                      : included_u8_t.to(at::kByte).contiguous();
    int bc = static_cast<int>(log_img.size(0) * log_img.size(1));
    int64_t n_vox = log_img.numel() / std::max(1, bc);
    int bins = static_cast<int>(bins_i);
    auto out = at::empty_like(log_img);
    if (bc <= 0 || n_vox <= 0) return out;

    auto min_c = minimum_t.to(at::kFloat).reshape({bc}).contiguous();
    auto slp_c = slope_t.to(at::kFloat).reshape({bc}).contiguous();
    auto rng_c = hist_range_t.to(at::kFloat).reshape({bc}).contiguous();
    auto map_c = mapping_t.to(at::kFloat).reshape({bc, bins}).contiguous();
    n4_hist_lookup_cu_kern<<<static_cast<unsigned>((log_img.numel() + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        log_img.data_ptr<float>(), inc_u8.data_ptr<uint8_t>(),
        min_c.data_ptr<float>(), slp_c.data_ptr<float>(),
        rng_c.data_ptr<float>(), map_c.data_ptr<float>(),
        out.data_ptr<float>(), bc, n_vox, bins, static_cast<float>(eps_d));
    return out;
}

at::Tensor bspline_synthesize_3d_cuda(
    at::Tensor coefficients_t,
    at::Tensor idx_z_t, at::Tensor w_z_t,
    at::Tensor idx_y_t, at::Tensor w_y_t,
    at::Tensor idx_x_t, at::Tensor w_x_t,
    bool stationary_boundary) {
    auto coeff = coefficients_t.to(at::kFloat).contiguous();
    auto idx_z = idx_z_t.to(coeff.device(), at::kInt).contiguous();
    auto w_z = w_z_t.to(coeff.device(), at::kFloat).contiguous();
    auto idx_y = idx_y_t.to(coeff.device(), at::kInt).contiguous();
    auto w_y = w_y_t.to(coeff.device(), at::kFloat).contiguous();
    auto idx_x = idx_x_t.to(coeff.device(), at::kInt).contiguous();
    auto w_x = w_x_t.to(coeff.device(), at::kFloat).contiguous();
    int64_t n_batch = coeff.size(0), n_chan = coeff.size(1);
    int dz = static_cast<int>(idx_z.size(0)), dy = static_cast<int>(idx_y.size(0)), dx = static_cast<int>(idx_x.size(0));
    auto out = at::empty({n_batch, n_chan, dz, dy, dx}, coeff.options());
    if (out.numel() <= 0) return out;
    bspline_synthesize_3d_cu_kern<<<static_cast<unsigned>((out.numel() + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        coeff.data_ptr<float>(),
        idx_z.data_ptr<int32_t>(), w_z.data_ptr<float>(),
        idx_y.data_ptr<int32_t>(), w_y.data_ptr<float>(),
        idx_x.data_ptr<int32_t>(), w_x.data_ptr<float>(),
        out.data_ptr<float>(), static_cast<int>(n_batch * n_chan),
        static_cast<int>(coeff.size(2)), static_cast<int>(coeff.size(3)), static_cast<int>(coeff.size(4)),
        dz, dy, dx, stationary_boundary);
    return out;
}

at::Tensor bspline_synthesize_backward_3d_cuda(
    at::Tensor grad_out_t,
    int64_t kz, int64_t ky, int64_t kx,
    at::Tensor idx_z_t, at::Tensor w_z_t,
    at::Tensor idx_y_t, at::Tensor w_y_t,
    at::Tensor idx_x_t, at::Tensor w_x_t,
    bool stationary_boundary) {
    auto gout = grad_out_t.to(at::kFloat).contiguous();
    int64_t n_batch = gout.size(0), n_chan = gout.size(1), bc = n_batch * n_chan, k_vol = kz * ky * kx;
    auto gcoeff = at::zeros({n_batch, n_chan, kz, ky, kx}, gout.options());
    if (gout.numel() <= 0 || k_vol <= 0) return gcoeff;
    float max_abs = gout.abs().amax().item<float>();
    if (!(max_abs > 0.0f) || !std::isfinite(max_abs)) return gcoeff;
    int exp_m = std::ilogb(max_abs);
    double scale = std::ldexp(1.0, 31 - exp_m), inv_scale = std::ldexp(1.0, exp_m - 31);

    auto idx_z = idx_z_t.to(gout.device(), at::kInt).contiguous();
    auto w_z = w_z_t.to(gout.device(), at::kFloat).contiguous();
    auto idx_y = idx_y_t.to(gout.device(), at::kInt).contiguous();
    auto w_y = w_y_t.to(gout.device(), at::kFloat).contiguous();
    auto idx_x = idx_x_t.to(gout.device(), at::kInt).contiguous();
    auto w_x = w_x_t.to(gout.device(), at::kFloat).contiguous();
    auto acc_q64 = at::zeros({bc * k_vol}, gout.options().dtype(at::kLong));
    auto stream = at::cuda::getCurrentCUDAStream();

    bspline_synthesize_bwd_q64_cu_kern<<<static_cast<unsigned>((gout.numel() + 255) / 256), 256, 0, stream>>>(
        gout.data_ptr<float>(),
        idx_z.data_ptr<int32_t>(), w_z.data_ptr<float>(),
        idx_y.data_ptr<int32_t>(), w_y.data_ptr<float>(),
        idx_x.data_ptr<int32_t>(), w_x.data_ptr<float>(),
        acc_q64.data_ptr<int64_t>(), static_cast<int>(bc),
        static_cast<int>(kz), static_cast<int>(ky), static_cast<int>(kx),
        static_cast<int>(gout.size(2)), static_cast<int>(gout.size(3)), static_cast<int>(gout.size(4)),
        stationary_boundary, scale);
    scatter_add_q64_finalize_cu_kern<<<static_cast<unsigned>((bc * k_vol + 255) / 256), 256, 0, stream>>>(
        acc_q64.data_ptr<int64_t>(), gcoeff.data_ptr<float>(), bc * k_vol, inv_scale, false);
    return gcoeff;
}

at::Tensor bspline_dense_fit_3d_cuda(
    at::Tensor values_flat_t, at::Tensor weight_flat_t,
    int64_t dz, int64_t dy, int64_t dx,
    int64_t kz, int64_t ky, int64_t kx,
    at::Tensor idx_z_t, at::Tensor w_z_t,
    at::Tensor idx_y_t, at::Tensor w_y_t,
    at::Tensor idx_x_t, at::Tensor w_x_t,
    double eps_d) {
    auto vals = values_flat_t.to(at::kFloat).contiguous();
    auto wgts = weight_flat_t.to(at::kFloat).contiguous();
    int64_t bc = vals.size(0), k_vol = kz * ky * kx;
    auto out = at::zeros({bc, k_vol}, vals.options());
    if (vals.numel() <= 0 || k_vol <= 0) return out;
    float max_w = wgts.abs().amax().item<float>();
    if (!(max_w > 0.0f) || !std::isfinite(max_w)) return out;
    float max_vw = (vals.abs() * wgts.abs()).amax().item<float>() * 216.0f;
    int exp_om = std::ilogb(max_w);
    int exp_de = (max_vw > 0.0f && std::isfinite(max_vw)) ? std::ilogb(max_vw) : 0;
    double scale_om = std::ldexp(1.0, 30 - exp_om), inv_scale_om = std::ldexp(1.0, exp_om - 30);
    double scale_de = std::ldexp(1.0, 30 - exp_de), inv_scale_de = std::ldexp(1.0, exp_de - 30);

    auto idx_z = idx_z_t.to(vals.device(), at::kInt).contiguous();
    auto w_z = w_z_t.to(vals.device(), at::kFloat).contiguous();
    auto idx_y = idx_y_t.to(vals.device(), at::kInt).contiguous();
    auto w_y = w_y_t.to(vals.device(), at::kFloat).contiguous();
    auto idx_x = idx_x_t.to(vals.device(), at::kInt).contiguous();
    auto w_x = w_x_t.to(vals.device(), at::kFloat).contiguous();
    auto om_q64 = at::zeros({bc * k_vol}, vals.options().dtype(at::kLong));
    auto de_q64 = at::zeros({bc * k_vol}, vals.options().dtype(at::kLong));
    auto stream = at::cuda::getCurrentCUDAStream();

    bspline_dense_fit_q64_cu_kern<<<static_cast<unsigned>((vals.numel() + 255) / 256), 256, 0, stream>>>(
        vals.data_ptr<float>(), wgts.data_ptr<float>(),
        idx_z.data_ptr<int32_t>(), w_z.data_ptr<float>(),
        idx_y.data_ptr<int32_t>(), w_y.data_ptr<float>(),
        idx_x.data_ptr<int32_t>(), w_x.data_ptr<float>(),
        om_q64.data_ptr<int64_t>(), de_q64.data_ptr<int64_t>(),
        static_cast<int>(bc), static_cast<int>(kz), static_cast<int>(ky), static_cast<int>(kx),
        static_cast<int>(dz), static_cast<int>(dy), static_cast<int>(dx),
        static_cast<float>(eps_d), scale_om, scale_de);
    bspline_dense_fit_solve_q64_cu_kern<<<static_cast<unsigned>((bc * k_vol + 255) / 256), 256, 0, stream>>>(
        om_q64.data_ptr<int64_t>(), de_q64.data_ptr<int64_t>(),
        out.data_ptr<float>(), bc * k_vol, inv_scale_om, inv_scale_de, static_cast<float>(eps_d));
    return out;
}

}  // namespace antstorch

#endif  // ANTSTORCH_WITH_CUDA
