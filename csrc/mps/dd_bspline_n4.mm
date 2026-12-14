#if defined(ANTSTORCH_WITH_MPS)

#include "mps/mps_common.h"
#include "ops.h"

#include <ATen/ops/abs.h>
#include <ATen/ops/amax.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <ATen/ops/zeros.h>

#include <algorithm>
#include <cmath>

namespace antstorch {

namespace {

constexpr const char* kDDBsplineN4MSL = R"MSL(
#include <metal_stdlib>
using namespace metal;

inline void atomic_add_q64_2limb(device atomic_uint* acc_u32, long pos, float val, float scale) {
    long q = long(rint(val * scale));
    if (q == 0) return;
    ulong u = ulong(q);
    uint add_lo = uint(u & 0xfffffffful);
    uint add_hi = uint(u >> 32);
    long base = 2 * pos;
    uint old_lo = atomic_fetch_add_explicit(&acc_u32[base], add_lo, memory_order_relaxed);
    uint carry = (old_lo + add_lo < old_lo) ? 1u : 0u;
    atomic_fetch_add_explicit(&acc_u32[base + 1], add_hi + carry, memory_order_relaxed);
}

inline float read_q64_2limb(const device uint* acc_u32, long pos, float inv_scale) {
    long base = 2 * pos;
    ulong u = (ulong(acc_u32[base + 1]) << 32) | ulong(acc_u32[base]);
    return float(long(u)) * inv_scale;
}

struct ScatterQ64Params {
    int n_items;
    int k_rows;
    int c_dim;
    int add_into_dst;
    float scale;
    float inv_scale;
};

kernel void scatter_add_q64_accum_kern(
    const device long* idx_1d [[buffer(0)]],
    const device float* src_2d [[buffer(1)]],
    device atomic_uint* acc_u32 [[buffer(2)]],
    constant ScatterQ64Params& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    long total = long(p.n_items) * long(p.c_dim);
    if (long(tid) >= total) return;
    long i = long(tid) / p.c_dim;
    int c = int(long(tid) % p.c_dim);
    long row = idx_1d[i];
    if (row < 0 || row >= p.k_rows) return;
    atomic_add_q64_2limb(acc_u32, row * p.c_dim + c, src_2d[tid], p.scale);
}

kernel void scatter_add_q64_finalize_kern(
    const device uint* acc_u32 [[buffer(0)]],
    device float* dst_2d [[buffer(1)]],
    constant ScatterQ64Params& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    long total = long(p.k_rows) * long(p.c_dim);
    if (long(tid) >= total) return;
    float delta = read_q64_2limb(acc_u32, long(tid), p.inv_scale);
    dst_2d[tid] = p.add_into_dst ? (dst_2d[tid] + delta) : delta;
}

struct JacParams {
    int batch, nz, ny, nx;
    int include_4th;
    float hz, hy, hx;
    float inv_hz, inv_hy, inv_hx;
    float inv_12hz, inv_12hy, inv_12hx;
    float s_d;
};

kernel void jacobian_det_3d_kern(
    const device float* u [[buffer(0)]],
    const device float* dm [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant JacParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    long plane = long(p.ny) * long(p.nx);
    long vol = long(p.nz) * plane;
    long total = long(p.batch) * vol;
    if (long(tid) >= total) return;

    long b = long(tid) / vol;
    long rem = long(tid) % vol;
    int ix = int(rem % p.nx);
    int iy = int((rem / p.nx) % p.ny);
    int iz = int(rem / plane);

    long row_s = long(p.nx) * 3;
    long plane_s = long(p.ny) * row_s;
    const device float* ub = u + b * long(p.nz) * plane_s;

    int zm = max(0, iz - 1), zp = min(p.nz - 1, iz + 1);
    int ym = max(0, iy - 1), yp = min(p.ny - 1, iy + 1);
    int xm = max(0, ix - 1), xp = min(p.nx - 1, ix + 1);
    float sz = (p.nz <= 1) ? 0.0f : ((iz == 0 || iz == p.nz - 1) ? p.inv_hz : 0.5f * p.inv_hz);
    float sy = (p.ny <= 1) ? 0.0f : ((iy == 0 || iy == p.ny - 1) ? p.inv_hy : 0.5f * p.inv_hy);
    float sx = (p.nx <= 1) ? 0.0f : ((ix == 0 || ix == p.nx - 1) ? p.inv_hx : 0.5f * p.inv_hx);

    long c3 = long(ix) * 3;
    long zp_o = long(zp) * plane_s + long(iy) * row_s + c3;
    long zm_o = long(zm) * plane_s + long(iy) * row_s + c3;
    long yp_o = long(iz) * plane_s + long(yp) * row_s + c3;
    long ym_o = long(iz) * plane_s + long(ym) * row_s + c3;
    long cur = long(iz) * plane_s + long(iy) * row_s;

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

inline float det3_msl(thread const float* r0, thread const float* r1, thread const float* r2, float sc) {
    float cx = r1[1] * r2[2] - r1[2] * r2[1];
    float cy = r1[2] * r2[0] - r1[0] * r2[2];
    float cz = r1[0] * r2[1] - r1[1] * r2[0];
    return sc * (r0[0] * cx + r0[1] * cy + r0[2] * cz);
}

kernel void dual_fd_jacobian_min_3d_kern(
    const device float* u [[buffer(0)]],
    const device float* dm [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant JacParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    long plane = long(p.ny) * long(p.nx);
    long vol = long(p.nz) * plane;
    long total = long(p.batch) * vol;
    if (long(tid) >= total) return;

    long b = long(tid) / vol;
    long rem = long(tid) % vol;
    int ix = int(rem % p.nx);
    int iy = int((rem / p.nx) % p.ny);
    int iz = int(rem / plane);

    long row_s = long(p.nx) * 3;
    long plane_s = long(p.ny) * row_s;
    const device float* ub = u + b * long(p.nz) * plane_s;

    int zm1 = max(0, iz - 1), zp1 = min(p.nz - 1, iz + 1);
    int ym1 = max(0, iy - 1), yp1 = min(p.ny - 1, iy + 1);
    int xm1 = max(0, ix - 1), xp1 = min(p.nx - 1, ix + 1);
    float inv_sz2 = (p.nz <= 1) ? 0.0f : (1.0f / max(float(zp1 - zm1) * p.hz, 1e-12f));
    float inv_sy2 = (p.ny <= 1) ? 0.0f : (1.0f / max(float(yp1 - ym1) * p.hy, 1e-12f));
    float inv_sx2 = (p.nx <= 1) ? 0.0f : (1.0f / max(float(xp1 - xm1) * p.hx, 1e-12f));

    long y_cur = long(iy) * row_s, z_cur = long(iz) * plane_s, c3 = long(ix) * 3;
    const device float* uz_m1 = ub + long(zm1) * plane_s + y_cur + c3;
    const device float* uz_p1 = ub + long(zp1) * plane_s + y_cur + c3;
    const device float* uy_m1 = ub + z_cur + long(ym1) * row_s + c3;
    const device float* uy_p1 = ub + z_cur + long(yp1) * row_s + c3;
    const device float* ux_m1 = ub + z_cur + y_cur + long(xm1) * 3;
    const device float* ux_p1 = ub + z_cur + y_cur + long(xp1) * 3;

    float r2_0[3], r2_1[3], r2_2[3];
    for (int c = 0; c < 3; ++c) {
        r2_0[c] = dm[c] + ((p.nz <= 1) ? 0.0f : (uz_p1[c] - uz_m1[c]) * inv_sz2);
        r2_1[c] = dm[3 + c] + ((p.ny <= 1) ? 0.0f : (uy_p1[c] - uy_m1[c]) * inv_sy2);
        r2_2[c] = dm[6 + c] + ((p.nx <= 1) ? 0.0f : (ux_p1[c] - ux_m1[c]) * inv_sx2);
    }
    float det2 = det3_msl(r2_0, r2_1, r2_2, p.s_d);
    if (!p.include_4th) { out[tid] = det2; return; }

    int zm2 = max(0, iz - 2), zp2 = min(p.nz - 1, iz + 2);
    int ym2 = max(0, iy - 2), yp2 = min(p.ny - 1, iy + 2);
    int xm2 = max(0, ix - 2), xp2 = min(p.nx - 1, ix + 2);
    const device float* uz_m2 = ub + long(zm2) * plane_s + y_cur + c3;
    const device float* uz_p2 = ub + long(zp2) * plane_s + y_cur + c3;
    const device float* uy_m2 = ub + z_cur + long(ym2) * row_s + c3;
    const device float* uy_p2 = ub + z_cur + long(yp2) * row_s + c3;
    const device float* ux_m2 = ub + z_cur + y_cur + long(xm2) * 3;
    const device float* ux_p2 = ub + z_cur + y_cur + long(xp2) * 3;

    float r4_0[3], r4_1[3], r4_2[3];
    for (int c = 0; c < 3; ++c) {
        r4_0[c] = dm[c] + ((p.nz <= 1) ? 0.0f : (uz_m2[c] - 8.0f * uz_m1[c] + 8.0f * uz_p1[c] - uz_p2[c]) * p.inv_12hz);
        r4_1[c] = dm[3 + c] + ((p.ny <= 1) ? 0.0f : (uy_m2[c] - 8.0f * uy_m1[c] + 8.0f * uy_p1[c] - uy_p2[c]) * p.inv_12hy);
        r4_2[c] = dm[6 + c] + ((p.nx <= 1) ? 0.0f : (ux_m2[c] - 8.0f * ux_m1[c] + 8.0f * ux_p1[c] - ux_p2[c]) * p.inv_12hx);
    }
    float det4 = det3_msl(r4_0, r4_1, r4_2, p.s_d);
    out[tid] = min(det2, det4);
}

struct Vec3AffineParams {
    long n_total;
    long n_vox;
    int has_base;
    int base_bcast;
    float sign;
    float b0, b1, b2;
};

kernel void vec3_affine_3d_kern(
    const device float* x [[buffer(0)]],
    const device float* m [[buffer(1)]],
    const device float* base [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Vec3AffineParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    long i = long(tid);
    if (i >= p.n_total) return;
    float v0 = p.sign * x[3 * i];
    float v1 = p.sign * x[3 * i + 1];
    float v2 = p.sign * x[3 * i + 2];
    if (p.has_base) {
        long bi = p.base_bcast ? (i % p.n_vox) : i;
        v0 += base[3 * bi];
        v1 += base[3 * bi + 1];
        v2 += base[3 * bi + 2];
    }
    out[3 * i] = v0 * m[0] + v1 * m[3] + v2 * m[6] + p.b0;
    out[3 * i + 1] = v0 * m[1] + v1 * m[4] + v2 * m[7] + p.b1;
    out[3 * i + 2] = v0 * m[2] + v1 * m[5] + v2 * m[8] + p.b2;
}

struct N4HistParams {
    int bc;
    int n_vox;
    int bins;
    int n_blocks_per_bc;
    float eps;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void n4_hist_block_accum_kern(
    const device float* log_img [[buffer(0)]],
    const device uchar* included [[buffer(1)]],
    const device float* minimum [[buffer(2)]],
    const device float* slope [[buffer(3)]],
    device float* partial_hist [[buffer(4)]],
    constant N4HistParams& p [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]
) {
    // 256 threads * 2^23 (8,388,608) = 2^31 < UINT32_MAX: exact 23-bit single-limb threadgroup accumulation.
    threadgroup atomic_uint s_q23[512];
    for (int k = int(lid); k < p.bins; k += 256) {
        atomic_store_explicit(&s_q23[k], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int c_idx = int(gid) / p.n_blocks_per_bc;
    int blk = int(gid) % p.n_blocks_per_bc;
    if (c_idx >= p.bc) return;

    long v = long(blk) * 256 + long(lid);
    if (v < long(p.n_vox)) {
        long idx = long(c_idx) * long(p.n_vox) + v;
        if (included[idx] != 0) {
            float hi_clamp = float(p.bins - 1);
            float cont = clamp((log_img[idx] - minimum[c_idx]) / slope[c_idx], 0.0f, hi_clamp);
            int lo = int(floor(cont));
            float frac = cont - float(lo);
            int hi = min(lo + 1, p.bins - 1);
            uint q_lo = uint(rint((1.0f - frac) * 8388608.0f));
            uint q_hi = uint(rint(frac * 8388608.0f));
            atomic_fetch_add_explicit(&s_q23[lo], q_lo, memory_order_relaxed);
            atomic_fetch_add_explicit(&s_q23[hi], q_hi, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    long out_base = long(gid) * long(p.bins);
    for (int b = int(lid); b < p.bins; b += 256) {
        uint u = atomic_load_explicit(&s_q23[b], memory_order_relaxed);
        partial_hist[out_base + b] = float(u) * (1.0f / 8388608.0f);
    }
}

kernel void n4_hist_reduce_blocks_kern(
    const device float* partial_hist [[buffer(0)]],
    device float* hist_out [[buffer(1)]],
    constant N4HistParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    int total = p.bc * p.bins;
    if (int(tid) >= total) return;
    int c_idx = int(tid) / p.bins;
    int b = int(tid) % p.bins;
    float acc = 0.0f;
    long base = long(c_idx) * long(p.n_blocks_per_bc) * long(p.bins) + b;
    for (int blk = 0; blk < p.n_blocks_per_bc; ++blk) {
        acc += partial_hist[base + long(blk) * long(p.bins)];
    }
    hist_out[tid] = acc;
}

kernel void n4_hist_lookup_kern(
    const device float* log_img [[buffer(0)]],
    const device uchar* included [[buffer(1)]],
    const device float* minimum [[buffer(2)]],
    const device float* slope [[buffer(3)]],
    const device float* hist_range [[buffer(4)]],
    const device float* mapping [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant N4HistParams& p [[buffer(7)]],
    uint tid [[thread_position_in_grid]]
) {
    long total = long(p.bc) * long(p.n_vox);
    if (long(tid) >= total) return;
    if (included[tid] == 0) { out[tid] = 0.0f; return; }
    int c_idx = int(long(tid) / long(p.n_vox));
    if (hist_range[c_idx] <= p.eps) { out[tid] = log_img[tid]; return; }
    float cont = clamp((log_img[tid] - minimum[c_idx]) / slope[c_idx], 0.0f, float(p.bins - 1));
    int lo = int(floor(cont));
    float frac = cont - float(lo);
    int hi = min(lo + 1, p.bins - 1);
    const device float* mrow = mapping + long(c_idx) * p.bins;
    float m_lo = mrow[lo];
    out[tid] = m_lo + (mrow[hi] - m_lo) * frac;
}

struct BSpline3DParams {
    int bc;
    int kz, ky, kx;
    int dz, dy, dx;
    int stationary_boundary;
    float eps;
    float scale_om;
    float inv_scale_om;
    float scale_de;
    float inv_scale_de;
};

kernel void bspline_synthesize_3d_kern(
    const device float* coeff [[buffer(0)]],
    const device int* idx_z [[buffer(1)]],
    const device float* w_z [[buffer(2)]],
    const device int* idx_y [[buffer(3)]],
    const device float* w_y [[buffer(4)]],
    const device int* idx_x [[buffer(5)]],
    const device float* w_x [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant BSpline3DParams& p [[buffer(8)]],
    uint tid [[thread_position_in_grid]]
) {
    long d_plane = long(p.dy) * long(p.dx);
    long d_vol = long(p.dz) * d_plane;
    long total = long(p.bc) * d_vol;
    if (long(tid) >= total) return;

    long bc_i = long(tid) / d_vol;
    long rem = long(tid) % d_vol;
    int ix = int(rem % p.dx);
    int iy = int((rem / p.dx) % p.dy);
    int iz = int(rem / d_plane);

    if (p.stationary_boundary &&
        (iz == 0 || iz == p.dz - 1 || iy == 0 || iy == p.dy - 1 || ix == 0 || ix == p.dx - 1)) {
        out[tid] = 0.0f;
        return;
    }

    long k_plane = long(p.ky) * long(p.kx);
    long k_vol = long(p.kz) * k_plane;
    const device float* cvol = coeff + bc_i * k_vol;

    int ix0 = idx_x[4 * ix], ix1 = idx_x[4 * ix + 1], ix2 = idx_x[4 * ix + 2], ix3 = idx_x[4 * ix + 3];
    float wx0 = w_x[4 * ix], wx1 = w_x[4 * ix + 1], wx2 = w_x[4 * ix + 2], wx3 = w_x[4 * ix + 3];

    float acc = 0.0f;
    for (int a = 0; a < 4; ++a) {
        long z_off = long(idx_z[4 * iz + a]) * k_plane;
        float sy = 0.0f;
        for (int b = 0; b < 4; ++b) {
            const device float* crow = cvol + z_off + long(idx_y[4 * iy + b]) * p.kx;
            sy += w_y[4 * iy + b] * (crow[ix0] * wx0 + crow[ix1] * wx1 + crow[ix2] * wx2 + crow[ix3] * wx3);
        }
        acc += w_z[4 * iz + a] * sy;
    }
    out[tid] = acc;
}

kernel void bspline_synthesize_bwd_q64_kern(
    const device float* gout [[buffer(0)]],
    const device int* idx_z [[buffer(1)]],
    const device float* w_z [[buffer(2)]],
    const device int* idx_y [[buffer(3)]],
    const device float* w_y [[buffer(4)]],
    const device int* idx_x [[buffer(5)]],
    const device float* w_x [[buffer(6)]],
    device atomic_uint* acc_u32 [[buffer(7)]],
    constant BSpline3DParams& p [[buffer(8)]],
    uint tid [[thread_position_in_grid]]
) {
    long d_plane = long(p.dy) * long(p.dx);
    long d_vol = long(p.dz) * d_plane;
    long total = long(p.bc) * d_vol;
    if (long(tid) >= total) return;

    float gv = gout[tid];
    if (gv == 0.0f) return;

    long bc_i = long(tid) / d_vol;
    long rem = long(tid) % d_vol;
    int ix = int(rem % p.dx);
    int iy = int((rem / p.dx) % p.dy);
    int iz = int(rem / d_plane);
    if (p.stationary_boundary &&
        (iz == 0 || iz == p.dz - 1 || iy == 0 || iy == p.dy - 1 || ix == 0 || ix == p.dx - 1)) {
        return;
    }

    long k_plane = long(p.ky) * long(p.kx);
    long k_vol = long(p.kz) * k_plane;
    long base_k = bc_i * k_vol;
    for (int a = 0; a < 4; ++a) {
        long z_off = base_k + long(idx_z[4 * iz + a]) * k_plane;
        float gwz = gv * w_z[4 * iz + a];
        for (int b = 0; b < 4; ++b) {
            long yz_off = z_off + long(idx_y[4 * iy + b]) * p.kx;
            float gwzy = gwz * w_y[4 * iy + b];
            for (int c = 0; c < 4; ++c) {
                atomic_add_q64_2limb(acc_u32, yz_off + idx_x[4 * ix + c], gwzy * w_x[4 * ix + c], p.scale_de);
            }
        }
    }
}

kernel void bspline_dense_fit_q64_kern(
    const device float* vals [[buffer(0)]],
    const device float* wgts [[buffer(1)]],
    const device int* idx_z [[buffer(2)]],
    const device float* w_z [[buffer(3)]],
    const device int* idx_y [[buffer(4)]],
    const device float* w_y [[buffer(5)]],
    const device int* idx_x [[buffer(6)]],
    const device float* w_x [[buffer(7)]],
    device atomic_uint* om_u32 [[buffer(8)]],
    device atomic_uint* de_u32 [[buffer(9)]],
    constant BSpline3DParams& p [[buffer(10)]],
    uint tid [[thread_position_in_grid]]
) {
    long d_plane = long(p.dy) * long(p.dx);
    long d_vol = long(p.dz) * d_plane;
    long total = long(p.bc) * d_vol;
    if (long(tid) >= total) return;

    float wv = wgts[tid];
    if (wv == 0.0f) return;
    float vv = vals[tid];

    long bc_i = long(tid) / d_vol;
    long rem = long(tid) % d_vol;
    int ix = int(rem % p.dx);
    int iy = int((rem / p.dx) % p.dy);
    int iz = int(rem / d_plane);

    float sx2 = 0.0f, sy2 = 0.0f, sz2 = 0.0f;
    for (int l = 0; l < 4; ++l) {
        float bx = w_x[4 * ix + l], by = w_y[4 * iy + l], bz = w_z[4 * iz + l];
        sx2 += bx * bx; sy2 += by * by; sz2 += bz * bz;
    }
    float vws = (vv * wv) / max(sx2 * sy2 * sz2, p.eps);

    long k_plane = long(p.ky) * long(p.kx);
    long k_vol = long(p.kz) * k_plane;
    long base_k = bc_i * k_vol;
    for (int a = 0; a < 4; ++a) {
        long z_off = base_k + long(idx_z[4 * iz + a]) * k_plane;
        float bz = w_z[4 * iz + a];
        for (int b = 0; b < 4; ++b) {
            long yz_off = z_off + long(idx_y[4 * iy + b]) * p.kx;
            float bzy = bz * w_y[4 * iy + b];
            for (int c = 0; c < 4; ++c) {
                float bv = bzy * w_x[4 * ix + c];
                float b2 = bv * bv;
                long pos = yz_off + idx_x[4 * ix + c];
                atomic_add_q64_2limb(om_u32, pos, wv * b2, p.scale_om);
                atomic_add_q64_2limb(de_u32, pos, vws * b2 * bv, p.scale_de);
            }
        }
    }
}

kernel void bspline_dense_fit_solve_q64_kern(
    const device uint* om_u32 [[buffer(0)]],
    const device uint* de_u32 [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant BSpline3DParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    long k_vol = long(p.kz) * long(p.ky) * long(p.kx);
    long total = long(p.bc) * k_vol;
    if (long(tid) >= total) return;
    float om = read_q64_2limb(om_u32, long(tid), p.inv_scale_om);
    float de = read_q64_2limb(de_u32, long(tid), p.inv_scale_de);
    out[tid] = (om > p.eps) ? (de / om) : 0.0f;
}
)MSL";

struct ScatterQ64Params {
    int n_items;
    int k_rows;
    int c_dim;
    int add_into_dst;
    float scale;
    float inv_scale;
};

struct JacParams {
    int batch, nz, ny, nx;
    int include_4th;
    float hz, hy, hx;
    float inv_hz, inv_hy, inv_hx;
    float inv_12hz, inv_12hy, inv_12hx;
    float s_d;
};

struct Vec3AffineParams {
    int64_t n_total;
    int64_t n_vox;
    int has_base;
    int base_bcast;
    float sign;
    float b0, b1, b2;
};

struct N4HistParams {
    int bc;
    int n_vox;
    int bins;
    int n_blocks_per_bc;
    float eps;
};

struct BSpline3DParams {
    int bc;
    int kz, ky, kx;
    int dz, dy, dx;
    int stationary_boundary;
    float eps;
    float scale_om;
    float inv_scale_om;
    float scale_de;
    float inv_scale_de;
};

}  // namespace

void fused_deterministic_scatter_add_f32_mps(
    at::Tensor dst_2d, at::Tensor idx_1d_in, at::Tensor src_2d_in, bool add_into_dst) {
    TORCH_CHECK(dst_2d.device().is_mps() && dst_2d.is_contiguous() && dst_2d.scalar_type() == at::kFloat,
                "dst_2d must be contiguous MPS float32");
    auto src_2d = src_2d_in.contiguous();
    auto idx_1d = (idx_1d_in.scalar_type() == at::kLong)
                      ? idx_1d_in.contiguous()
                      : idx_1d_in.to(at::kLong).contiguous();
    const int64_t k_rows = dst_2d.size(0);
    const int64_t c_dim = dst_2d.size(1);
    const int64_t n_items = idx_1d.numel();
    if (!add_into_dst) dst_2d.zero_();
    if (n_items <= 0 || k_rows <= 0 || c_dim <= 0) return;

    const float max_abs = src_2d.abs().amax().item<float>();
    if (!(max_abs > 0.0f) || !std::isfinite(max_abs)) return;
    const int exp_m = std::ilogb(max_abs);
    const float scale = std::ldexp(1.0f, 30 - exp_m);
    const float inv_scale = std::ldexp(1.0f, exp_m - 30);

    auto acc_u32 = at::zeros({k_rows * c_dim * 2}, dst_2d.options().dtype(at::kInt));
    ScatterQ64Params p{
        static_cast<int>(n_items), static_cast<int>(k_rows), static_cast<int>(c_dim),
        1, scale, inv_scale};

    id<MTLComputePipelineState> pso_acc = mps::get_pso("dd_bspline_n4", kDDBsplineN4MSL, "scatter_add_q64_accum_kern");
    id<MTLComputePipelineState> pso_fin = mps::get_pso("dd_bspline_n4", kDDBsplineN4MSL, "scatter_add_q64_finalize_kern");
    at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();

    at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
        @autoreleasepool {
            id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
            mps::set_tensor(enc, idx_1d, 0);
            mps::set_tensor(enc, src_2d, 1);
            mps::set_tensor(enc, acc_u32, 2);
            mps::set_scalar(enc, p, 3);
            mps::dispatch_1d(enc, pso_acc, static_cast<NSUInteger>(n_items * c_dim), 256);

            mps::set_tensor(enc, acc_u32, 0);
            mps::set_tensor(enc, dst_2d, 1);
            mps::set_scalar(enc, p, 2);
            mps::dispatch_1d(enc, pso_fin, static_cast<NSUInteger>(k_rows * c_dim), 256);
        }
    });
}

at::Tensor fused_jacobian_det_3d_mps(
    at::Tensor u_t, double hz, double hy, double hx, at::Tensor d_rev_inv_t) {
    auto u = u_t.contiguous();
    auto d_inv = d_rev_inv_t.to(u.device(), at::kFloat).contiguous();
    auto out = at::empty({u.size(0), u.size(1), u.size(2), u.size(3)}, u.options());
    if (out.numel() <= 0) return out;
    JacParams p{
        static_cast<int>(u.size(0)), static_cast<int>(u.size(1)),
        static_cast<int>(u.size(2)), static_cast<int>(u.size(3)), 0,
        static_cast<float>(hz), static_cast<float>(hy), static_cast<float>(hx),
        1.0f / static_cast<float>(hz), 1.0f / static_cast<float>(hy), 1.0f / static_cast<float>(hx),
        0.0f, 0.0f, 0.0f, 1.0f};
    id<MTLComputePipelineState> pso = mps::get_pso("dd_bspline_n4", kDDBsplineN4MSL, "jacobian_det_3d_kern");
    at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
    at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
        @autoreleasepool {
            id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
            mps::set_tensor(enc, u, 0);
            mps::set_tensor(enc, d_inv, 1);
            mps::set_tensor(enc, out, 2);
            mps::set_scalar(enc, p, 3);
            mps::dispatch_1d(enc, pso, static_cast<NSUInteger>(out.numel()), 256);
        }
    });
    return out;
}

at::Tensor fused_dual_fd_jacobian_min_3d_mps(
    at::Tensor u_fd_t, double hz, double hy, double hx,
    at::Tensor d_rev_t_in, double s_d, bool include_4th) {
    auto u = u_fd_t.contiguous();
    auto dt = d_rev_t_in.to(u.device(), at::kFloat).contiguous();
    auto out = at::empty({u.size(0), u.size(1), u.size(2), u.size(3)}, u.options());
    if (out.numel() <= 0) return out;
    float fhz = static_cast<float>(hz), fhy = static_cast<float>(hy), fhx = static_cast<float>(hx);
    JacParams p{
        static_cast<int>(u.size(0)), static_cast<int>(u.size(1)),
        static_cast<int>(u.size(2)), static_cast<int>(u.size(3)), include_4th ? 1 : 0,
        fhz, fhy, fhx, 1.0f / fhz, 1.0f / fhy, 1.0f / fhx,
        1.0f / std::max(12.0f * fhz, 1e-12f),
        1.0f / std::max(12.0f * fhy, 1e-12f),
        1.0f / std::max(12.0f * fhx, 1e-12f),
        static_cast<float>(s_d)};
    id<MTLComputePipelineState> pso = mps::get_pso("dd_bspline_n4", kDDBsplineN4MSL, "dual_fd_jacobian_min_3d_kern");
    at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
    at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
        @autoreleasepool {
            id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
            mps::set_tensor(enc, u, 0);
            mps::set_tensor(enc, dt, 1);
            mps::set_tensor(enc, out, 2);
            mps::set_scalar(enc, p, 3);
            mps::dispatch_1d(enc, pso, static_cast<NSUInteger>(out.numel()), 256);
        }
    });
    return out;
}

at::Tensor fused_vec3_affine_3d_mps(
    at::Tensor x_t, at::Tensor m_mat_t, at::Tensor bias_opt_t, at::Tensor add_base_opt_t,
    bool subtract_x, bool base_bcast) {
    auto x = x_t.contiguous();
    auto out = at::empty_like(x);
    const int64_t n_total = x.numel() / 3;
    if (n_total <= 0) return out;

    auto m_mps = m_mat_t.to(x.device(), at::kFloat).contiguous();
    const bool has_bias = bias_opt_t.defined() && bias_opt_t.numel() == 3;
    auto bias_cpu = has_bias ? bias_opt_t.to(at::kCPU, at::kFloat).reshape({3}).contiguous() : at::Tensor();
    const bool has_base = add_base_opt_t.defined() && add_base_opt_t.numel() > 0;
    auto base_c = has_base ? add_base_opt_t.contiguous() : at::Tensor();
    const int64_t b_sz = (has_base && base_bcast) ? x.size(0) : 1;
    const int64_t n_vox = n_total / std::max<int64_t>(1, b_sz);

    Vec3AffineParams p{
        n_total, n_vox, has_base ? 1 : 0, base_bcast ? 1 : 0,
        subtract_x ? -1.0f : 1.0f,
        has_bias ? bias_cpu.data_ptr<float>()[0] : 0.0f,
        has_bias ? bias_cpu.data_ptr<float>()[1] : 0.0f,
        has_bias ? bias_cpu.data_ptr<float>()[2] : 0.0f};
    id<MTLComputePipelineState> pso = mps::get_pso("dd_bspline_n4", kDDBsplineN4MSL, "vec3_affine_3d_kern");
    at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
    at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
        @autoreleasepool {
            id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
            mps::set_tensor(enc, x, 0);
            mps::set_tensor(enc, m_mps, 1);
            mps::set_tensor(enc, base_c, 2);
            mps::set_tensor(enc, out, 3);
            mps::set_scalar(enc, p, 4);
            mps::dispatch_1d(enc, pso, static_cast<NSUInteger>(n_total), 256);
        }
    });
    return out;
}

at::Tensor n4_histogram_accumulate_mps(
    at::Tensor log_image_t, at::Tensor included_u8_t,
    at::Tensor minimum_t, at::Tensor slope_t, int64_t bins_i) {
    auto log_img = log_image_t.to(at::kFloat).contiguous();
    auto inc_u8 = (included_u8_t.scalar_type() == at::kByte)
                      ? included_u8_t.contiguous()
                      : included_u8_t.to(at::kByte).contiguous();
    const int bc = static_cast<int>(log_img.size(0) * log_img.size(1));
    const int n_vox = static_cast<int>(log_img.numel() / std::max(1, bc));
    const int bins = static_cast<int>(bins_i);
    TORCH_CHECK(bins <= 512, "n4_histogram_accumulate_mps supports up to 512 bins");
    auto hist = at::zeros({bc, bins}, log_img.options());
    if (bc <= 0 || n_vox <= 0) return hist;

    auto min_c = minimum_t.to(at::kFloat).reshape({bc}).contiguous();
    auto slp_c = slope_t.to(at::kFloat).reshape({bc}).contiguous();
    const int n_blk = (n_vox + 255) / 256;
    auto partial = at::empty({bc * n_blk, bins}, log_img.options());
    N4HistParams p{bc, n_vox, bins, n_blk, 1e-6f};

    id<MTLComputePipelineState> pso_acc = mps::get_pso("dd_bspline_n4", kDDBsplineN4MSL, "n4_hist_block_accum_kern");
    id<MTLComputePipelineState> pso_red = mps::get_pso("dd_bspline_n4", kDDBsplineN4MSL, "n4_hist_reduce_blocks_kern");
    at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
    at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
        @autoreleasepool {
            id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
            mps::set_tensor(enc, log_img, 0);
            mps::set_tensor(enc, inc_u8, 1);
            mps::set_tensor(enc, min_c, 2);
            mps::set_tensor(enc, slp_c, 3);
            mps::set_tensor(enc, partial, 4);
            mps::set_scalar(enc, p, 5);
            mps::dispatch_groups_1d(enc, pso_acc, static_cast<NSUInteger>(bc * n_blk), 256);

            mps::set_tensor(enc, partial, 0);
            mps::set_tensor(enc, hist, 1);
            mps::set_scalar(enc, p, 2);
            mps::dispatch_1d(enc, pso_red, static_cast<NSUInteger>(bc * bins), 256);
        }
    });
    return hist;
}

at::Tensor n4_histogram_lookup_mps(
    at::Tensor log_image_t, at::Tensor included_u8_t,
    at::Tensor minimum_t, at::Tensor slope_t, at::Tensor hist_range_t,
    at::Tensor mapping_t, int64_t bins_i, double eps_d) {
    auto log_img = log_image_t.to(at::kFloat).contiguous();
    auto inc_u8 = (included_u8_t.scalar_type() == at::kByte)
                      ? included_u8_t.contiguous()
                      : included_u8_t.to(at::kByte).contiguous();
    const int bc = static_cast<int>(log_img.size(0) * log_img.size(1));
    const int n_vox = static_cast<int>(log_img.numel() / std::max(1, bc));
    const int bins = static_cast<int>(bins_i);
    auto out = at::empty_like(log_img);
    if (bc <= 0 || n_vox <= 0) return out;

    auto min_c = minimum_t.to(at::kFloat).reshape({bc}).contiguous();
    auto slp_c = slope_t.to(at::kFloat).reshape({bc}).contiguous();
    auto rng_c = hist_range_t.to(at::kFloat).reshape({bc}).contiguous();
    auto map_c = mapping_t.to(at::kFloat).reshape({bc, bins}).contiguous();
    N4HistParams p{bc, n_vox, bins, 1, static_cast<float>(eps_d)};
    id<MTLComputePipelineState> pso = mps::get_pso("dd_bspline_n4", kDDBsplineN4MSL, "n4_hist_lookup_kern");
    at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
    at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
        @autoreleasepool {
            id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
            mps::set_tensor(enc, log_img, 0);
            mps::set_tensor(enc, inc_u8, 1);
            mps::set_tensor(enc, min_c, 2);
            mps::set_tensor(enc, slp_c, 3);
            mps::set_tensor(enc, rng_c, 4);
            mps::set_tensor(enc, map_c, 5);
            mps::set_tensor(enc, out, 6);
            mps::set_scalar(enc, p, 7);
            mps::dispatch_1d(enc, pso, static_cast<NSUInteger>(log_img.numel()), 256);
        }
    });
    return out;
}

at::Tensor bspline_synthesize_3d_mps(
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

    const int64_t n_batch = coeff.size(0), n_chan = coeff.size(1);
    const int dz = static_cast<int>(idx_z.size(0)), dy = static_cast<int>(idx_y.size(0)), dx = static_cast<int>(idx_x.size(0));
    auto out = at::empty({n_batch, n_chan, dz, dy, dx}, coeff.options());
    if (out.numel() <= 0) return out;

    BSpline3DParams p{
        static_cast<int>(n_batch * n_chan),
        static_cast<int>(coeff.size(2)), static_cast<int>(coeff.size(3)), static_cast<int>(coeff.size(4)),
        dz, dy, dx, stationary_boundary ? 1 : 0, 1e-6f, 1.0f, 1.0f, 1.0f, 1.0f};
    id<MTLComputePipelineState> pso = mps::get_pso("dd_bspline_n4", kDDBsplineN4MSL, "bspline_synthesize_3d_kern");
    at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
    at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
        @autoreleasepool {
            id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
            mps::set_tensor(enc, coeff, 0);
            mps::set_tensor(enc, idx_z, 1);
            mps::set_tensor(enc, w_z, 2);
            mps::set_tensor(enc, idx_y, 3);
            mps::set_tensor(enc, w_y, 4);
            mps::set_tensor(enc, idx_x, 5);
            mps::set_tensor(enc, w_x, 6);
            mps::set_tensor(enc, out, 7);
            mps::set_scalar(enc, p, 8);
            mps::dispatch_1d(enc, pso, static_cast<NSUInteger>(out.numel()), 256);
        }
    });
    return out;
}

at::Tensor bspline_synthesize_backward_3d_mps(
    at::Tensor grad_out_t,
    int64_t kz, int64_t ky, int64_t kx,
    at::Tensor idx_z_t, at::Tensor w_z_t,
    at::Tensor idx_y_t, at::Tensor w_y_t,
    at::Tensor idx_x_t, at::Tensor w_x_t,
    bool stationary_boundary) {
    auto gout = grad_out_t.to(at::kFloat).contiguous();
    const int64_t n_batch = gout.size(0), n_chan = gout.size(1);
    const int64_t bc = n_batch * n_chan;
    const int64_t k_vol = kz * ky * kx;
    auto gcoeff = at::zeros({n_batch, n_chan, kz, ky, kx}, gout.options());
    if (gout.numel() <= 0 || k_vol <= 0) return gcoeff;

    const float max_abs = gout.abs().amax().item<float>();
    if (!(max_abs > 0.0f) || !std::isfinite(max_abs)) return gcoeff;
    const int exp_m = std::ilogb(max_abs);
    const float scale = std::ldexp(1.0f, 30 - exp_m);
    const float inv_scale = std::ldexp(1.0f, exp_m - 30);

    auto idx_z = idx_z_t.to(gout.device(), at::kInt).contiguous();
    auto w_z = w_z_t.to(gout.device(), at::kFloat).contiguous();
    auto idx_y = idx_y_t.to(gout.device(), at::kInt).contiguous();
    auto w_y = w_y_t.to(gout.device(), at::kFloat).contiguous();
    auto idx_x = idx_x_t.to(gout.device(), at::kInt).contiguous();
    auto w_x = w_x_t.to(gout.device(), at::kFloat).contiguous();
    auto acc_u32 = at::zeros({bc * k_vol * 2}, gout.options().dtype(at::kInt));

    BSpline3DParams p{
        static_cast<int>(bc), static_cast<int>(kz), static_cast<int>(ky), static_cast<int>(kx),
        static_cast<int>(gout.size(2)), static_cast<int>(gout.size(3)), static_cast<int>(gout.size(4)),
        stationary_boundary ? 1 : 0, 1e-6f, 1.0f, 1.0f, scale, inv_scale};
    ScatterQ64Params sp{0, static_cast<int>(bc * k_vol), 1, 0, scale, inv_scale};

    id<MTLComputePipelineState> pso_bwd = mps::get_pso("dd_bspline_n4", kDDBsplineN4MSL, "bspline_synthesize_bwd_q64_kern");
    id<MTLComputePipelineState> pso_fin = mps::get_pso("dd_bspline_n4", kDDBsplineN4MSL, "scatter_add_q64_finalize_kern");
    at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
    at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
        @autoreleasepool {
            id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
            mps::set_tensor(enc, gout, 0);
            mps::set_tensor(enc, idx_z, 1);
            mps::set_tensor(enc, w_z, 2);
            mps::set_tensor(enc, idx_y, 3);
            mps::set_tensor(enc, w_y, 4);
            mps::set_tensor(enc, idx_x, 5);
            mps::set_tensor(enc, w_x, 6);
            mps::set_tensor(enc, acc_u32, 7);
            mps::set_scalar(enc, p, 8);
            mps::dispatch_1d(enc, pso_bwd, static_cast<NSUInteger>(gout.numel()), 256);

            mps::set_tensor(enc, acc_u32, 0);
            mps::set_tensor(enc, gcoeff, 1);
            mps::set_scalar(enc, sp, 2);
            mps::dispatch_1d(enc, pso_fin, static_cast<NSUInteger>(bc * k_vol), 256);
        }
    });
    return gcoeff;
}

at::Tensor bspline_dense_fit_3d_mps(
    at::Tensor values_flat_t, at::Tensor weight_flat_t,
    int64_t dz, int64_t dy, int64_t dx,
    int64_t kz, int64_t ky, int64_t kx,
    at::Tensor idx_z_t, at::Tensor w_z_t,
    at::Tensor idx_y_t, at::Tensor w_y_t,
    at::Tensor idx_x_t, at::Tensor w_x_t,
    double eps_d) {
    auto vals = values_flat_t.to(at::kFloat).contiguous();
    auto wgts = weight_flat_t.to(at::kFloat).contiguous();
    const int64_t bc = vals.size(0);
    const int64_t k_vol = kz * ky * kx;
    auto out = at::zeros({bc, k_vol}, vals.options());
    if (vals.numel() <= 0 || k_vol <= 0) return out;

    const float max_w = wgts.abs().amax().item<float>();
    if (!(max_w > 0.0f) || !std::isfinite(max_w)) return out;
    const float max_vw = (vals.abs() * wgts.abs()).amax().item<float>() * 216.0f;
    const int exp_om = std::ilogb(max_w);
    const int exp_de = (max_vw > 0.0f && std::isfinite(max_vw)) ? std::ilogb(max_vw) : 0;
    const float scale_om = std::ldexp(1.0f, 29 - exp_om);
    const float inv_scale_om = std::ldexp(1.0f, exp_om - 29);
    const float scale_de = std::ldexp(1.0f, 29 - exp_de);
    const float inv_scale_de = std::ldexp(1.0f, exp_de - 29);

    auto idx_z = idx_z_t.to(vals.device(), at::kInt).contiguous();
    auto w_z = w_z_t.to(vals.device(), at::kFloat).contiguous();
    auto idx_y = idx_y_t.to(vals.device(), at::kInt).contiguous();
    auto w_y = w_y_t.to(vals.device(), at::kFloat).contiguous();
    auto idx_x = idx_x_t.to(vals.device(), at::kInt).contiguous();
    auto w_x = w_x_t.to(vals.device(), at::kFloat).contiguous();
    auto om_u32 = at::zeros({bc * k_vol * 2}, vals.options().dtype(at::kInt));
    auto de_u32 = at::zeros({bc * k_vol * 2}, vals.options().dtype(at::kInt));

    BSpline3DParams p{
        static_cast<int>(bc), static_cast<int>(kz), static_cast<int>(ky), static_cast<int>(kx),
        static_cast<int>(dz), static_cast<int>(dy), static_cast<int>(dx),
        0, static_cast<float>(eps_d), scale_om, inv_scale_om, scale_de, inv_scale_de};

    id<MTLComputePipelineState> pso_fit = mps::get_pso("dd_bspline_n4", kDDBsplineN4MSL, "bspline_dense_fit_q64_kern");
    id<MTLComputePipelineState> pso_slv = mps::get_pso("dd_bspline_n4", kDDBsplineN4MSL, "bspline_dense_fit_solve_q64_kern");
    at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
    at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
        @autoreleasepool {
            id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
            mps::set_tensor(enc, vals, 0);
            mps::set_tensor(enc, wgts, 1);
            mps::set_tensor(enc, idx_z, 2);
            mps::set_tensor(enc, w_z, 3);
            mps::set_tensor(enc, idx_y, 4);
            mps::set_tensor(enc, w_y, 5);
            mps::set_tensor(enc, idx_x, 6);
            mps::set_tensor(enc, w_x, 7);
            mps::set_tensor(enc, om_u32, 8);
            mps::set_tensor(enc, de_u32, 9);
            mps::set_scalar(enc, p, 10);
            mps::dispatch_1d(enc, pso_fit, static_cast<NSUInteger>(vals.numel()), 256);

            mps::set_tensor(enc, om_u32, 0);
            mps::set_tensor(enc, de_u32, 1);
            mps::set_tensor(enc, out, 2);
            mps::set_scalar(enc, p, 3);
            mps::dispatch_1d(enc, pso_slv, static_cast<NSUInteger>(bc * k_vol), 256);
        }
    });
    return out;
}

}  // namespace antstorch

#endif  // ANTSTORCH_WITH_MPS
