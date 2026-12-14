#if defined(ANTSTORCH_WITH_CUDA)

#include "ops.h"

#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <ATen/ops/zeros.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace antstorch {

namespace {

__device__ __forceinline__ int sym_idx_cu(int g, int n) {
    if (g < 0) { int m = -g - 1; return m < n ? m : (n - 1); }
    if (g >= n) { int m = n - 1 - (g - n); return m > 0 ? m : 0; }
    return g;
}

__device__ __forceinline__ float clamp_border_cu(float g, int n) {
    if (isnan(g)) return 0.0f;
    float hi = static_cast<float>(n - 1);
    return g < 0.0f ? 0.0f : (g > hi ? hi : g);
}

__device__ __forceinline__ void sample_grad3_border_cu(
    const float* __restrict__ g0, const float* __restrict__ g1, const float* __restrict__ g2,
    float cd, float ch, float cw, int nd, int nh, int nw, int64_t plane,
    float& o0, float& o1, float& o2) {
    float d = clamp_border_cu(cd, nd), h = clamp_border_cu(ch, nh), w = clamp_border_cu(cw, nw);
    int id0 = static_cast<int>(floorf(d)), ih0 = static_cast<int>(floorf(h)), iw0 = static_cast<int>(floorf(w));
    float fd = d - id0, fh = h - ih0, fw = w - iw0;
    int id1 = min(id0 + 1, nd - 1), ih1 = min(ih0 + 1, nh - 1), iw1 = min(iw0 + 1, nw - 1);
    int64_t d0 = id0 * plane, d1 = id1 * plane;
    int64_t h0 = static_cast<int64_t>(ih0) * nw, h1 = static_cast<int64_t>(ih1) * nw;
    int64_t i000 = d0 + h0 + iw0, i001 = d0 + h0 + iw1, i010 = d0 + h1 + iw0, i011 = d0 + h1 + iw1;
    int64_t i100 = d1 + h0 + iw0, i101 = d1 + h0 + iw1, i110 = d1 + h1 + iw0, i111 = d1 + h1 + iw1;
    float ww0 = 1.0f - fw, wh0 = 1.0f - fh, wd0 = 1.0f - fd;
    o0 = ((g0[i000] * ww0 + g0[i001] * fw) * wh0 + (g0[i010] * ww0 + g0[i011] * fw) * fh) * wd0 +
         ((g0[i100] * ww0 + g0[i101] * fw) * wh0 + (g0[i110] * ww0 + g0[i111] * fw) * fh) * fd;
    o1 = ((g1[i000] * ww0 + g1[i001] * fw) * wh0 + (g1[i010] * ww0 + g1[i011] * fw) * fh) * wd0 +
         ((g1[i100] * ww0 + g1[i101] * fw) * wh0 + (g1[i110] * ww0 + g1[i111] * fw) * fh) * fd;
    o2 = ((g2[i000] * ww0 + g2[i001] * fw) * wh0 + (g2[i010] * ww0 + g2[i011] * fw) * fh) * wd0 +
         ((g2[i100] * ww0 + g2[i101] * fw) * wh0 + (g2[i110] * ww0 + g2[i111] * fw) * fh) * fd;
}

__device__ __forceinline__ float classify_hk_8class_cu(float h, float k) {
    float th_h = 1e-6f, th_k = 1e-12f, cls = 0.0f;
    if (h > th_h && k > th_k) cls = 1.0f;
    if (h < -th_h && k > th_k) cls = 2.0f;
    if (h > th_h && k < -th_k) cls = 3.0f;
    if (h < -th_h && k < -th_k) cls = 4.0f;
    if (h > th_h && fabsf(k) <= th_k) cls = 5.0f;
    if (h < -th_h && fabsf(k) <= th_k) cls = 6.0f;
    if (fabsf(h) <= th_h && fabsf(k) <= th_k) cls = 7.0f;
    if (fabsf(h) <= th_h && k < -th_k) cls = 8.0f;
    return cls;
}

__global__ void conv1d_sym_single_cu_kern(
    const float* __restrict__ src, const float* __restrict__ ker, float* __restrict__ dst,
    int nd, int nh, int nw, int rad, int axis) {
    int64_t plane = static_cast<int64_t>(nh) * nw;
    int64_t total = static_cast<int64_t>(nd) * plane;
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    int iw = static_cast<int>(tid % nw), ih = static_cast<int>((tid / nw) % nh), id = static_cast<int>(tid / plane);
    float acc = 0.0f;
    if (axis == 2) {
        int64_t base = (static_cast<int64_t>(id) * nh + ih) * nw;
        for (int k = -rad; k <= rad; ++k) acc += ker[k + rad] * src[base + sym_idx_cu(iw + k, nw)];
    } else if (axis == 1) {
        int64_t base = static_cast<int64_t>(id) * plane + iw;
        for (int k = -rad; k <= rad; ++k) acc += ker[k + rad] * src[base + static_cast<int64_t>(sym_idx_cu(ih + k, nh)) * nw];
    } else {
        int64_t base = static_cast<int64_t>(ih) * nw + iw;
        for (int k = -rad; k <= rad; ++k) acc += ker[k + rad] * src[static_cast<int64_t>(sym_idx_cu(id + k, nd)) * plane + base];
    }
    dst[tid] = acc;
}

__global__ void conv1d_sym_dual_cu_kern(
    const float* __restrict__ src, const float* __restrict__ ker0, const float* __restrict__ ker1,
    float* __restrict__ dst0, float* __restrict__ dst1, int nd, int nh, int nw, int rad, int axis) {
    int64_t plane = static_cast<int64_t>(nh) * nw;
    int64_t total = static_cast<int64_t>(nd) * plane;
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    int iw = static_cast<int>(tid % nw), ih = static_cast<int>((tid / nw) % nh), id = static_cast<int>(tid / plane);
    float a0 = 0.0f, a1 = 0.0f;
    if (axis == 2) {
        int64_t base = (static_cast<int64_t>(id) * nh + ih) * nw;
        for (int k = -rad; k <= rad; ++k) {
            float v = src[base + sym_idx_cu(iw + k, nw)];
            a0 += ker0[k + rad] * v; a1 += ker1[k + rad] * v;
        }
    } else {
        int64_t base = static_cast<int64_t>(id) * plane + iw;
        for (int k = -rad; k <= rad; ++k) {
            float v = src[base + static_cast<int64_t>(sym_idx_cu(ih + k, nh)) * nw];
            a0 += ker0[k + rad] * v; a1 += ker1[k + rad] * v;
        }
    }
    dst0[tid] = a0; dst1[tid] = a1;
}

__global__ void conv1d_sym_cse_final_d_cu_kern(
    const float* __restrict__ gh00, const float* __restrict__ gh10, const float* __restrict__ gh01,
    const float* __restrict__ k0d, const float* __restrict__ k1d, const float* __restrict__ g_mat,
    float* __restrict__ grad_vol, int nd, int nh, int nw, int rad, bool is_id,
    float inv_s0, float inv_s1, float inv_s2) {
    int64_t plane = static_cast<int64_t>(nh) * nw;
    int64_t vol = static_cast<int64_t>(nd) * plane;
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= vol) return;
    int iw = static_cast<int>(tid % nw), ih = static_cast<int>((tid / nw) % nh), id = static_cast<int>(tid / plane);
    int64_t base = static_cast<int64_t>(ih) * nw + iw;
    float ax = 0.0f, ay = 0.0f, az = 0.0f;
    for (int k = -rad; k <= rad; ++k) {
        int64_t off = static_cast<int64_t>(sym_idx_cu(id + k, nd)) * plane + base;
        ax += k1d[k + rad] * gh00[off];
        ay += k0d[k + rad] * gh10[off];
        az += k0d[k + rad] * gh01[off];
    }
    float gx = ax * inv_s0, gy = ay * inv_s1, gz = az * inv_s2;
    if (is_id) {
        grad_vol[tid] = gx; grad_vol[vol + tid] = gy; grad_vol[2 * vol + tid] = gz;
    } else {
        grad_vol[tid] = g_mat[0] * gx + g_mat[1] * gy + g_mat[2] * gz;
        grad_vol[vol + tid] = g_mat[3] * gx + g_mat[4] * gy + g_mat[5] * gz;
        grad_vol[2 * vol + tid] = g_mat[6] * gx + g_mat[7] * gy + g_mat[8] * gz;
    }
}

__global__ void weingarten_tangent27_cu_kern(
    const float* __restrict__ vol3, const float* __restrict__ grad_vol,
    const uint8_t* __restrict__ mask_u8, const float* __restrict__ grid_uvz,
    const float* __restrict__ d_pinv_uv, const float* __restrict__ vm,
    float* __restrict__ out_h, float* __restrict__ out_k, float* __restrict__ out_c,
    int nd, int nh, int nw, int lo_d, int lo_h, int lo_w,
    int full_d, int full_h, int full_w, bool has_mask, bool need_h, bool need_k, bool need_c) {
    int64_t plane = static_cast<int64_t>(nh) * nw;
    int64_t vol = static_cast<int64_t>(nd) * plane;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= vol) return;

    int iw = static_cast<int>(idx % nw), ih = static_cast<int>((idx / nw) % nh), id = static_cast<int>(idx / plane);
    int gd = lo_d + id, gh = lo_h + ih, gw = lo_w + iw;
    if (gd < 3 || gd >= full_d - 3 || gh < 3 || gh >= full_h - 3 || gw < 3 || gw >= full_w - 3) return;
    if (has_mask ? (mask_u8[idx] == 0) : !(vol3[idx] > 0.0f)) return;

    const float* g0 = grad_vol;
    const float* g1 = grad_vol + vol;
    const float* g2 = grad_vol + 2 * vol;
    float nx0 = g0[idx], ny0 = g1[idx], nz0 = g2[idx];
    float mag = sqrtf(nx0 * nx0 + ny0 * ny0 + nz0 * nz0);
    if (!(mag > 1e-5f)) {
        if (need_h) out_h[idx] = 0.0f;
        if (need_k) out_k[idx] = 0.0f;
        if (need_c) out_c[idx] = 7.0f;
        return;
    }
    float n0 = nx0 / mag, n1 = ny0 / mag, n2 = nz0 / mag;
    float t1_0 = 0.0f, t1_1 = 0.0f, t1_2 = 0.0f;
    if (fabsf(n0) > 0.1f) { t1_0 = -(n1 + n2) / n0; t1_1 = 1.0f; t1_2 = 1.0f; }
    else if (fabsf(n1) > 0.1f) { t1_0 = 1.0f; t1_1 = -(n0 + n2) / n1; t1_2 = 1.0f; }
    else if (fabsf(n2) > 0.1f) { t1_0 = 1.0f; t1_1 = 1.0f; t1_2 = -(n0 + n1) / n2; }
    float t1_mag = sqrtf(t1_0 * t1_0 + t1_1 * t1_1 + t1_2 * t1_2);
    if (t1_mag > 1e-9f) { t1_0 /= t1_mag; t1_1 /= t1_mag; t1_2 /= t1_mag; }
    float t2_0 = n1 * t1_2 - n2 * t1_1, t2_1 = n2 * t1_0 - n0 * t1_2, t2_2 = n0 * t1_1 - n1 * t1_0;
    float t2_mag = sqrtf(t2_0 * t2_0 + t2_1 * t2_1 + t2_2 * t2_2);
    if (t2_mag > 1e-9f) { t2_0 /= t2_mag; t2_1 /= t2_mag; t2_2 /= t2_mag; }

    float vt1_0 = vm[0] * t1_0 + vm[1] * t1_1 + vm[2] * t1_2;
    float vt1_1 = vm[3] * t1_0 + vm[4] * t1_1 + vm[5] * t1_2;
    float vt1_2 = vm[6] * t1_0 + vm[7] * t1_1 + vm[8] * t1_2;
    float vt2_0 = vm[0] * t2_0 + vm[1] * t2_1 + vm[2] * t2_2;
    float vt2_1 = vm[3] * t2_0 + vm[4] * t2_1 + vm[5] * t2_2;
    float vt2_2 = vm[6] * t2_0 + vm[7] * t2_1 + vm[8] * t2_2;
    float vn_0 = vm[0] * n0 + vm[1] * n1 + vm[2] * n2;
    float vn_1 = vm[3] * n0 + vm[4] * n1 + vm[5] * n2;
    float vn_2 = vm[6] * n0 + vm[7] * n1 + vm[8] * n2;

    float dndu_0 = 0.0f, dndu_1 = 0.0f, dndu_2 = 0.0f;
    float dndv_0 = 0.0f, dndv_1 = 0.0f, dndv_2 = 0.0f;
    for (int q = 0; q < 27; ++q) {
        float z = grid_uvz[3 * q], u = grid_uvz[3 * q + 1], v = grid_uvz[3 * q + 2];
        float cd = id + u * vt1_0 + v * vt2_0 + z * vn_0;
        float ch = ih + u * vt1_1 + v * vt2_1 + z * vn_1;
        float cw = iw + u * vt1_2 + v * vt2_2 + z * vn_2;
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f;
        sample_grad3_border_cu(g0, g1, g2, cd, ch, cw, nd, nh, nw, plane, p0, p1, p2);
        float gm = sqrtf(p0 * p0 + p1 * p1 + p2 * p2);
        if (gm > 1e-9f) { p0 /= gm; p1 /= gm; p2 /= gm; }
        float cu = d_pinv_uv[q], cv = d_pinv_uv[27 + q];
        dndu_0 += cu * p0; dndu_1 += cu * p1; dndu_2 += cu * p2;
        dndv_0 += cv * p0; dndv_1 += cv * p1; dndv_2 += cv * p2;
    }
    float a = dndu_0 * t1_0 + dndu_1 * t1_1 + dndu_2 * t1_2;
    float d = dndv_0 * t2_0 + dndv_1 * t2_1 + dndv_2 * t2_2;
    float b = dndv_0 * t1_0 + dndv_1 * t1_1 + dndv_2 * t1_2;
    float c = dndu_0 * t2_0 + dndu_1 * t2_1 + dndu_2 * t2_2;
    float m = 0.5f * (b + c);
    float h_val = 0.5f * (a + d);
    float k_val = a * d - m * m;
    if (!need_k && !need_c) {
        out_h[idx] = isfinite(h_val) ? h_val : 0.0f;
    } else if (!need_h && !need_c) {
        out_k[idx] = isfinite(k_val) ? k_val : 0.0f;
    } else {
        if (!(isfinite(h_val) && isfinite(k_val))) { h_val = 0.0f; k_val = 0.0f; }
        if (need_h) out_h[idx] = h_val;
        if (need_k) out_k[idx] = k_val;
        if (need_c) out_c[idx] = classify_hk_8class_cu(h_val, k_val);
    }
}

__device__ __forceinline__ float fd1_ax0_cu(const float* __restrict__ s, int id, int ih, int iw, int nd, int nw, int64_t plane, float inv_s0) {
    if (nd <= 1) return 0.0f;
    int64_t base = static_cast<int64_t>(ih) * nw + iw;
    if (id == 0) return (s[plane + base] - s[base]) * inv_s0;
    if (id == nd - 1) return (s[static_cast<int64_t>(nd - 1) * plane + base] - s[static_cast<int64_t>(nd - 2) * plane + base]) * inv_s0;
    return (s[static_cast<int64_t>(id + 1) * plane + base] - s[static_cast<int64_t>(id - 1) * plane + base]) * (0.5f * inv_s0);
}

__device__ __forceinline__ float fd1_ax1_cu(const float* __restrict__ s, int id, int ih, int iw, int nh, int nw, int64_t plane, float inv_s1) {
    if (nh <= 1) return 0.0f;
    int64_t base = static_cast<int64_t>(id) * plane + iw;
    if (ih == 0) return (s[base + nw] - s[base]) * inv_s1;
    if (ih == nh - 1) return (s[base + static_cast<int64_t>(nh - 1) * nw] - s[base + static_cast<int64_t>(nh - 2) * nw]) * inv_s1;
    return (s[base + static_cast<int64_t>(ih + 1) * nw] - s[base + static_cast<int64_t>(ih - 1) * nw]) * (0.5f * inv_s1);
}

__device__ __forceinline__ float fd1_ax2_cu(const float* __restrict__ s, int id, int ih, int iw, int nw, int64_t plane, float inv_s2) {
    if (nw <= 1) return 0.0f;
    int64_t base = static_cast<int64_t>(id) * plane + static_cast<int64_t>(ih) * nw;
    if (iw == 0) return (s[base + 1] - s[base]) * inv_s2;
    if (iw == nw - 1) return (s[base + nw - 1] - s[base + nw - 2]) * inv_s2;
    return (s[base + iw + 1] - s[base + iw - 1]) * (0.5f * inv_s2);
}

__global__ void sato_hessian_eig_cu_kern(
    const float* __restrict__ smt, const int64_t* __restrict__ cand_idx,
    const float* __restrict__ idt, float* __restrict__ lam3_out,
    float* __restrict__ sheet_out, float* __restrict__ gproj_out,
    int nd, int nh, int nw, int64_t n_cand, bool is_id,
    float inv_s0, float inv_s1, float inv_s2) {
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= n_cand) return;
    int64_t plane = static_cast<int64_t>(nh) * nw;
    int64_t lin = cand_idx[tid];
    int iw = static_cast<int>(lin % nw), ih = static_cast<int>((lin / nw) % nh), id = static_cast<int>(lin / plane);

    float gx = fd1_ax0_cu(smt, id, ih, iw, nd, nw, plane, inv_s0);
    float gy = fd1_ax1_cu(smt, id, ih, iw, nh, nw, plane, inv_s1);
    float gz = fd1_ax2_cu(smt, id, ih, iw, nw, plane, inv_s2);

    float h00 = 0.0f, h01 = 0.0f, h02 = 0.0f, h11 = 0.0f, h12 = 0.0f, h22 = 0.0f;
    if (nd > 1) {
        if (id == 0) h00 = (fd1_ax0_cu(smt, 1, ih, iw, nd, nw, plane, inv_s0) - gx) * inv_s0;
        else if (id == nd - 1) h00 = (gx - fd1_ax0_cu(smt, nd - 2, ih, iw, nd, nw, plane, inv_s0)) * inv_s0;
        else h00 = (fd1_ax0_cu(smt, id + 1, ih, iw, nd, nw, plane, inv_s0) - fd1_ax0_cu(smt, id - 1, ih, iw, nd, nw, plane, inv_s0)) * (0.5f * inv_s0);
    }
    if (nh > 1) {
        if (ih == 0) {
            h01 = (fd1_ax0_cu(smt, id, 1, iw, nd, nw, plane, inv_s0) - gx) * inv_s1;
            h11 = (fd1_ax1_cu(smt, id, 1, iw, nh, nw, plane, inv_s1) - gy) * inv_s1;
        } else if (ih == nh - 1) {
            h01 = (gx - fd1_ax0_cu(smt, id, nh - 2, iw, nd, nw, plane, inv_s0)) * inv_s1;
            h11 = (gy - fd1_ax1_cu(smt, id, nh - 2, iw, nh, nw, plane, inv_s1)) * inv_s1;
        } else {
            h01 = (fd1_ax0_cu(smt, id, ih + 1, iw, nd, nw, plane, inv_s0) - fd1_ax0_cu(smt, id, ih - 1, iw, nd, nw, plane, inv_s0)) * (0.5f * inv_s1);
            h11 = (fd1_ax1_cu(smt, id, ih + 1, iw, nh, nw, plane, inv_s1) - fd1_ax1_cu(smt, id, ih - 1, iw, nh, nw, plane, inv_s1)) * (0.5f * inv_s1);
        }
    }
    if (nw > 1) {
        if (iw == 0) {
            h02 = (fd1_ax0_cu(smt, id, ih, 1, nd, nw, plane, inv_s0) - gx) * inv_s2;
            h12 = (fd1_ax1_cu(smt, id, ih, 1, nh, nw, plane, inv_s1) - gy) * inv_s2;
            h22 = (fd1_ax2_cu(smt, id, ih, 1, nw, plane, inv_s2) - gz) * inv_s2;
        } else if (iw == nw - 1) {
            h02 = (gx - fd1_ax0_cu(smt, id, ih, nw - 2, nd, nw, plane, inv_s0)) * inv_s2;
            h12 = (gy - fd1_ax1_cu(smt, id, ih, nw - 2, nh, nw, plane, inv_s1)) * inv_s2;
            h22 = (gz - fd1_ax2_cu(smt, id, ih, nw - 2, nw, plane, inv_s2)) * inv_s2;
        } else {
            h02 = (fd1_ax0_cu(smt, id, ih, iw + 1, nd, nw, plane, inv_s0) - fd1_ax0_cu(smt, id, ih, iw - 1, nd, nw, plane, inv_s0)) * (0.5f * inv_s2);
            h12 = (fd1_ax1_cu(smt, id, ih, iw + 1, nh, nw, plane, inv_s1) - fd1_ax1_cu(smt, id, ih, iw - 1, nh, nw, plane, inv_s1)) * (0.5f * inv_s1);
            h22 = (fd1_ax2_cu(smt, id, ih, iw + 1, nw, plane, inv_s2) - fd1_ax2_cu(smt, id, ih, iw - 1, nw, plane, inv_s2)) * (0.5f * inv_s2);
        }
    }

    if (!is_id) {
        float ng0 = idt[0] * gx + idt[1] * gy + idt[2] * gz;
        float ng1 = idt[3] * gx + idt[4] * gy + idt[5] * gz;
        float ng2 = idt[6] * gx + idt[7] * gy + idt[8] * gz;
        gx = ng0; gy = ng1; gz = ng2;
        float hm[3][3] = {{h00, h01, h02}, {h01, h11, h12}, {h02, h12, h22}};
        float th[3][3], nhm[3][3];
        for (int a = 0; a < 3; ++a)
            for (int c = 0; c < 3; ++c)
                th[a][c] = idt[3 * a] * hm[0][c] + idt[3 * a + 1] * hm[1][c] + idt[3 * a + 2] * hm[2][c];
        for (int a = 0; a < 3; ++a)
            for (int d = a; d < 3; ++d)
                nhm[a][d] = th[a][0] * idt[3 * d] + th[a][1] * idt[3 * d + 1] + th[a][2] * idt[3 * d + 2];
        h00 = nhm[0][0]; h01 = nhm[0][1]; h02 = nhm[0][2];
        h11 = nhm[1][1]; h12 = nhm[1][2]; h22 = nhm[2][2];
    }

    double a[3][3] = {{h00, h01, h02}, {h01, h11, h12}, {h02, h12, h22}};
    double v[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
    const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int sw = 0; sw < 6; ++sw) {
        if (fabs(a[0][1]) + fabs(a[0][2]) + fabs(a[1][2]) < 1e-13) break;
        for (int pi = 0; pi < 3; ++pi) {
            int p0 = pairs[pi][0], q0 = pairs[pi][1];
            double apq = a[p0][q0];
            if (fabs(apq) < 1e-15) continue;
            double app = a[p0][p0], aqq = a[q0][q0];
            double tau = (aqq - app) / (2.0 * apq);
            double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                    : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
            double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
            a[p0][p0] = app - t * apq; a[q0][q0] = aqq + t * apq; a[p0][q0] = a[q0][p0] = 0.0;
            int r0 = 3 - p0 - q0;
            double arp = a[r0][p0], arq = a[r0][q0];
            a[r0][p0] = a[p0][r0] = c * arp - s * arq;
            a[r0][q0] = a[q0][r0] = s * arp + c * arq;
            for (int i = 0; i < 3; ++i) {
                double vip = v[i][p0], viq = v[i][q0];
                v[i][p0] = c * vip - s * viq; v[i][q0] = s * vip + c * viq;
            }
        }
    }
    double ev[3] = {a[0][0], a[1][1], a[2][2]};
    int o0 = 0, o1 = 1, o2 = 2;
    if (ev[o0] > ev[o1]) { int tmp = o0; o0 = o1; o1 = tmp; }
    if (ev[o1] > ev[o2]) { int tmp = o1; o1 = o2; o2 = tmp; }
    if (ev[o0] > ev[o1]) { int tmp = o0; o0 = o1; o1 = tmp; }

    float lam2 = static_cast<float>(ev[o1]), lam3 = static_cast<float>(ev[o2]);
    float e3x = static_cast<float>(v[0][o2]), e3y = static_cast<float>(v[1][o2]), e3z = static_cast<float>(v[2][o2]);
    float g_mag = fmaxf(sqrtf(gx * gx + gy * gy + gz * gz), 1e-6f);
    float ratio = lam2 / fmaxf(0.55f * lam3, 1e-5f);
    lam3_out[tid] = lam3;
    sheet_out[tid] = lam3 * expf(-0.5f * ratio * ratio);
    gproj_out[tid] = fabsf(gx * e3x + gy * e3y + gz * e3z) / g_mag;
}

}  // namespace

at::Tensor weingarten_cse_grad_3d_cuda(
    at::Tensor vol3_t,
    at::Tensor k0_d_t, at::Tensor k1_d_t,
    at::Tensor k0_h_t, at::Tensor k1_h_t,
    at::Tensor k0_w_t, at::Tensor k1_w_t,
    double s0_d, double s1_d, double s2_d,
    at::Tensor g_mat_t) {
    auto vol3 = vol3_t.contiguous();
    int nd = static_cast<int>(vol3.size(0)), nh = static_cast<int>(vol3.size(1)), nw = static_cast<int>(vol3.size(2));
    auto grad_vol = at::empty({1, 3, nd, nh, nw}, vol3.options());
    if (vol3.numel() <= 0) return grad_vol;

    auto k0_d = k0_d_t.contiguous(), k1_d = k1_d_t.contiguous();
    auto k0_h = k0_h_t.contiguous(), k1_h = k1_h_t.contiguous();
    auto k0_w = k0_w_t.contiguous(), k1_w = k1_w_t.contiguous();
    auto gm_cpu = g_mat_t.to(at::kCPU, at::kFloat).contiguous();
    const float* gm = gm_cpu.data_ptr<float>();
    bool is_id = (
        std::fabs(gm[0] - 1.0f) < 1e-7f && std::fabs(gm[1]) < 1e-7f && std::fabs(gm[2]) < 1e-7f &&
        std::fabs(gm[3]) < 1e-7f && std::fabs(gm[4] - 1.0f) < 1e-7f && std::fabs(gm[5]) < 1e-7f &&
        std::fabs(gm[6]) < 1e-7f && std::fabs(gm[7]) < 1e-7f && std::fabs(gm[8] - 1.0f) < 1e-7f);
    auto gm_dev = gm_cpu.to(vol3.device()).contiguous();

    auto gw0 = at::empty_like(vol3), gw1 = at::empty_like(vol3);
    auto gh00 = at::empty_like(vol3), gh10 = at::empty_like(vol3);
    unsigned grid = static_cast<unsigned>((vol3.numel() + 255) / 256);
    auto stream = at::cuda::getCurrentCUDAStream();

    conv1d_sym_dual_cu_kern<<<grid, 256, 0, stream>>>(
        vol3.data_ptr<float>(), k0_w.data_ptr<float>(), k1_w.data_ptr<float>(),
        gw0.data_ptr<float>(), gw1.data_ptr<float>(), nd, nh, nw, static_cast<int>(k0_w.numel() / 2), 2);
    conv1d_sym_dual_cu_kern<<<grid, 256, 0, stream>>>(
        gw0.data_ptr<float>(), k0_h.data_ptr<float>(), k1_h.data_ptr<float>(),
        gh00.data_ptr<float>(), gh10.data_ptr<float>(), nd, nh, nw, static_cast<int>(k0_h.numel() / 2), 1);
    conv1d_sym_single_cu_kern<<<grid, 256, 0, stream>>>(
        gw1.data_ptr<float>(), k0_h.data_ptr<float>(), gw0.data_ptr<float>(),
        nd, nh, nw, static_cast<int>(k0_h.numel() / 2), 1);
    conv1d_sym_cse_final_d_cu_kern<<<grid, 256, 0, stream>>>(
        gh00.data_ptr<float>(), gh10.data_ptr<float>(), gw0.data_ptr<float>(),
        k0_d.data_ptr<float>(), k1_d.data_ptr<float>(), gm_dev.data_ptr<float>(),
        grad_vol.data_ptr<float>(), nd, nh, nw, static_cast<int>(k0_d.numel() / 2), is_id,
        1.0f / static_cast<float>(s0_d), 1.0f / static_cast<float>(s1_d), 1.0f / static_cast<float>(s2_d));
    return grad_vol;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> weingarten_tangent27_3d_cuda(
    at::Tensor vol3_t, at::Tensor grad_vol_t, at::Tensor mask_u8_opt_t,
    at::Tensor grid_uvz_t, at::Tensor d_pinv_uv_t, at::Tensor v_mat_t,
    int64_t lo_d, int64_t lo_h, int64_t lo_w,
    int64_t full_d, int64_t full_h, int64_t full_w,
    bool need_h, bool need_k, bool need_c) {
    auto vol3 = vol3_t.contiguous();
    auto grad_vol = grad_vol_t.contiguous();
    int nd = static_cast<int>(vol3.size(0)), nh = static_cast<int>(vol3.size(1)), nw = static_cast<int>(vol3.size(2));
    auto out_h = need_h ? at::zeros({nd, nh, nw}, vol3.options()) : at::empty({0}, vol3.options());
    auto out_k = need_k ? at::zeros({nd, nh, nw}, vol3.options()) : at::empty({0}, vol3.options());
    auto out_c = need_c ? at::zeros({nd, nh, nw}, vol3.options()) : at::empty({0}, vol3.options());
    if (vol3.numel() <= 0 || full_d <= 6 || full_h <= 6 || full_w <= 6) {
        return std::make_tuple(out_h, out_k, out_c);
    }
    bool has_mask = mask_u8_opt_t.defined() && mask_u8_opt_t.numel() > 0;
    auto mask_u8 = has_mask ? mask_u8_opt_t.to(at::kByte).contiguous() : at::Tensor();
    auto grid_uvz = grid_uvz_t.to(vol3.device(), at::kFloat).contiguous();
    auto d_pinv_uv = d_pinv_uv_t.to(vol3.device(), at::kFloat).contiguous();
    auto v_mat = v_mat_t.to(vol3.device(), at::kFloat).contiguous();

    weingarten_tangent27_cu_kern<<<static_cast<unsigned>((vol3.numel() + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        vol3.data_ptr<float>(), grad_vol.data_ptr<float>(),
        has_mask ? mask_u8.data_ptr<uint8_t>() : nullptr,
        grid_uvz.data_ptr<float>(), d_pinv_uv.data_ptr<float>(), v_mat.data_ptr<float>(),
        need_h ? out_h.data_ptr<float>() : nullptr,
        need_k ? out_k.data_ptr<float>() : nullptr,
        need_c ? out_c.data_ptr<float>() : nullptr,
        nd, nh, nw, static_cast<int>(lo_d), static_cast<int>(lo_h), static_cast<int>(lo_w),
        static_cast<int>(full_d), static_cast<int>(full_h), static_cast<int>(full_w),
        has_mask, need_h, need_k, need_c);
    return std::make_tuple(out_h, out_k, out_c);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> sato_valley_crease_3d_cuda(
    at::Tensor intensity_3d_t, at::Tensor cand_idx_t,
    at::Tensor k0_d_t, at::Tensor k0_h_t, at::Tensor k0_w_t,
    double s0_d, double s1_d, double s2_d,
    at::Tensor inv_dt_t) {
    auto vol = intensity_3d_t.to(at::kFloat).contiguous();
    auto cand_idx = cand_idx_t.to(at::kLong).contiguous();
    int64_t n_cand = cand_idx.numel();
    auto lam3_out = at::empty({n_cand}, vol.options());
    auto sheet_out = at::empty({n_cand}, vol.options());
    auto gproj_out = at::empty({n_cand}, vol.options());
    if (n_cand <= 0 || vol.numel() <= 0) return std::make_tuple(lam3_out, sheet_out, gproj_out);

    auto k0_d = k0_d_t.to(vol.device(), at::kFloat).contiguous();
    auto k0_h = k0_h_t.to(vol.device(), at::kFloat).contiguous();
    auto k0_w = k0_w_t.to(vol.device(), at::kFloat).contiguous();
    auto idt_cpu = inv_dt_t.to(at::kCPU, at::kFloat).contiguous();
    const float* ip = idt_cpu.data_ptr<float>();
    bool is_id = (
        std::fabs(ip[0] - 1.0f) < 1e-5f && std::fabs(ip[1]) < 1e-5f && std::fabs(ip[2]) < 1e-5f &&
        std::fabs(ip[3]) < 1e-5f && std::fabs(ip[4] - 1.0f) < 1e-5f && std::fabs(ip[5]) < 1e-5f &&
        std::fabs(ip[6]) < 1e-5f && std::fabs(ip[7]) < 1e-5f && std::fabs(ip[8] - 1.0f) < 1e-5f);
    auto idt_dev = idt_cpu.to(vol.device()).contiguous();

    auto tmp1 = at::empty_like(vol), smt = at::empty_like(vol);
    int nd = static_cast<int>(vol.size(0)), nh = static_cast<int>(vol.size(1)), nw = static_cast<int>(vol.size(2));
    unsigned grid = static_cast<unsigned>((vol.numel() + 255) / 256);
    auto stream = at::cuda::getCurrentCUDAStream();

    conv1d_sym_single_cu_kern<<<grid, 256, 0, stream>>>(
        vol.data_ptr<float>(), k0_w.data_ptr<float>(), smt.data_ptr<float>(), nd, nh, nw, static_cast<int>(k0_w.numel() / 2), 2);
    conv1d_sym_single_cu_kern<<<grid, 256, 0, stream>>>(
        smt.data_ptr<float>(), k0_h.data_ptr<float>(), tmp1.data_ptr<float>(), nd, nh, nw, static_cast<int>(k0_h.numel() / 2), 1);
    conv1d_sym_single_cu_kern<<<grid, 256, 0, stream>>>(
        tmp1.data_ptr<float>(), k0_d.data_ptr<float>(), smt.data_ptr<float>(), nd, nh, nw, static_cast<int>(k0_d.numel() / 2), 0);

    sato_hessian_eig_cu_kern<<<static_cast<unsigned>((n_cand + 255) / 256), 256, 0, stream>>>(
        smt.data_ptr<float>(), cand_idx.data_ptr<int64_t>(), idt_dev.data_ptr<float>(),
        lam3_out.data_ptr<float>(), sheet_out.data_ptr<float>(), gproj_out.data_ptr<float>(),
        nd, nh, nw, n_cand, is_id,
        1.0f / static_cast<float>(s0_d), 1.0f / static_cast<float>(s1_d), 1.0f / static_cast<float>(s2_d));
    return std::make_tuple(lam3_out, sheet_out, gproj_out);
}

}  // namespace antstorch

#endif  // ANTSTORCH_WITH_CUDA
