#if defined(ANTSTORCH_WITH_MPS)

#include "mps/mps_common.h"
#include "ops.h"

#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <ATen/ops/zeros.h>

#include <cmath>

namespace antstorch {

namespace {

constexpr const char* kWeingarten3DMSL = R"MSL(
#include <metal_stdlib>
using namespace metal;

inline int sym_idx_msl(int g, int n) {
    if (g < 0) {
        int m = -g - 1;
        return m < n ? m : (n - 1);
    }
    if (g >= n) {
        int m = n - 1 - (g - n);
        return m > 0 ? m : 0;
    }
    return g;
}

inline float clamp_border_msl(float g, int n) {
    if (isnan(g)) return 0.0f;
    float hi = float(n - 1);
    return g < 0.0f ? 0.0f : (g > hi ? hi : g);
}

inline void sample_grad3_border_msl(
    const device float* g0,
    const device float* g1,
    const device float* g2,
    float cd, float ch, float cw,
    int nd, int nh, int nw,
    long plane,
    thread float& o0, thread float& o1, thread float& o2
) {
    float d = clamp_border_msl(cd, nd);
    float h = clamp_border_msl(ch, nh);
    float w = clamp_border_msl(cw, nw);
    int id0 = int(floor(d)), ih0 = int(floor(h)), iw0 = int(floor(w));
    float fd = d - float(id0), fh = h - float(ih0), fw = w - float(iw0);
    int id1 = min(id0 + 1, nd - 1), ih1 = min(ih0 + 1, nh - 1), iw1 = min(iw0 + 1, nw - 1);

    long d0 = long(id0) * plane, d1 = long(id1) * plane;
    long h0 = long(ih0) * long(nw), h1 = long(ih1) * long(nw);
    long i000 = d0 + h0 + iw0, i001 = d0 + h0 + iw1;
    long i010 = d0 + h1 + iw0, i011 = d0 + h1 + iw1;
    long i100 = d1 + h0 + iw0, i101 = d1 + h0 + iw1;
    long i110 = d1 + h1 + iw0, i111 = d1 + h1 + iw1;
    float ww0 = 1.0f - fw, wh0 = 1.0f - fh, wd0 = 1.0f - fd;

    o0 = ((g0[i000] * ww0 + g0[i001] * fw) * wh0 + (g0[i010] * ww0 + g0[i011] * fw) * fh) * wd0 +
         ((g0[i100] * ww0 + g0[i101] * fw) * wh0 + (g0[i110] * ww0 + g0[i111] * fw) * fh) * fd;
    o1 = ((g1[i000] * ww0 + g1[i001] * fw) * wh0 + (g1[i010] * ww0 + g1[i011] * fw) * fh) * wd0 +
         ((g1[i100] * ww0 + g1[i101] * fw) * wh0 + (g1[i110] * ww0 + g1[i111] * fw) * fh) * fd;
    o2 = ((g2[i000] * ww0 + g2[i001] * fw) * wh0 + (g2[i010] * ww0 + g2[i011] * fw) * fh) * wd0 +
         ((g2[i100] * ww0 + g2[i101] * fw) * wh0 + (g2[i110] * ww0 + g2[i111] * fw) * fh) * fd;
}

inline float classify_hk_8class_msl(float h, float k) {
    float th_h = 1e-6f;
    float th_k = 1e-12f;
    float cls = 0.0f;
    if (h > th_h && k > th_k) cls = 1.0f;
    if (h < -th_h && k > th_k) cls = 2.0f;
    if (h > th_h && k < -th_k) cls = 3.0f;
    if (h < -th_h && k < -th_k) cls = 4.0f;
    if (h > th_h && abs(k) <= th_k) cls = 5.0f;
    if (h < -th_h && abs(k) <= th_k) cls = 6.0f;
    if (abs(h) <= th_h && abs(k) <= th_k) cls = 7.0f;
    if (abs(h) <= th_h && k < -th_k) cls = 8.0f;
    return cls;
}

struct SymConvParams {
    int nd;
    int nh;
    int nw;
    int rad;
    int axis;
    int is_identity;
    float inv_s0;
    float inv_s1;
    float inv_s2;
};

kernel void conv1d_sym_single_kern(
    const device float* src [[buffer(0)]],
    const device float* ker [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant SymConvParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    long plane = long(p.nh) * long(p.nw);
    long total = long(p.nd) * plane;
    if (long(tid) >= total) return;
    int iw = int(long(tid) % p.nw);
    int ih = int((long(tid) / p.nw) % p.nh);
    int id = int(long(tid) / plane);
    float acc = 0.0f;
    if (p.axis == 2) {
        long base = (long(id) * p.nh + ih) * p.nw;
        for (int k = -p.rad; k <= p.rad; ++k) acc += ker[k + p.rad] * src[base + sym_idx_msl(iw + k, p.nw)];
    } else if (p.axis == 1) {
        long base = long(id) * plane + iw;
        for (int k = -p.rad; k <= p.rad; ++k) acc += ker[k + p.rad] * src[base + long(sym_idx_msl(ih + k, p.nh)) * p.nw];
    } else {
        long base = long(ih) * p.nw + iw;
        for (int k = -p.rad; k <= p.rad; ++k) acc += ker[k + p.rad] * src[long(sym_idx_msl(id + k, p.nd)) * plane + base];
    }
    dst[tid] = acc;
}

kernel void conv1d_sym_dual_kern(
    const device float* src [[buffer(0)]],
    const device float* ker0 [[buffer(1)]],
    const device float* ker1 [[buffer(2)]],
    device float* dst0 [[buffer(3)]],
    device float* dst1 [[buffer(4)]],
    constant SymConvParams& p [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    long plane = long(p.nh) * long(p.nw);
    long total = long(p.nd) * plane;
    if (long(tid) >= total) return;
    int iw = int(long(tid) % p.nw);
    int ih = int((long(tid) / p.nw) % p.nh);
    int id = int(long(tid) / plane);
    float a0 = 0.0f, a1 = 0.0f;
    if (p.axis == 2) {
        long base = (long(id) * p.nh + ih) * p.nw;
        for (int k = -p.rad; k <= p.rad; ++k) {
            float v = src[base + sym_idx_msl(iw + k, p.nw)];
            a0 += ker0[k + p.rad] * v;
            a1 += ker1[k + p.rad] * v;
        }
    } else {
        long base = long(id) * plane + iw;
        for (int k = -p.rad; k <= p.rad; ++k) {
            float v = src[base + long(sym_idx_msl(ih + k, p.nh)) * p.nw];
            a0 += ker0[k + p.rad] * v;
            a1 += ker1[k + p.rad] * v;
        }
    }
    dst0[tid] = a0;
    dst1[tid] = a1;
}

kernel void conv1d_sym_cse_final_d_kern(
    const device float* gh00 [[buffer(0)]],
    const device float* gh10 [[buffer(1)]],
    const device float* gh01 [[buffer(2)]],
    const device float* k0d [[buffer(3)]],
    const device float* k1d [[buffer(4)]],
    const device float* g_mat [[buffer(5)]],
    device float* grad_vol [[buffer(6)]],
    constant SymConvParams& p [[buffer(7)]],
    uint tid [[thread_position_in_grid]]
) {
    long plane = long(p.nh) * long(p.nw);
    long vol = long(p.nd) * plane;
    if (long(tid) >= vol) return;
    int iw = int(long(tid) % p.nw);
    int ih = int((long(tid) / p.nw) % p.nh);
    int id = int(long(tid) / plane);
    long base = long(ih) * p.nw + iw;

    float ax = 0.0f, ay = 0.0f, az = 0.0f;
    for (int k = -p.rad; k <= p.rad; ++k) {
        long off = long(sym_idx_msl(id + k, p.nd)) * plane + base;
        float w0 = k0d[k + p.rad];
        float w1 = k1d[k + p.rad];
        ax += w1 * gh00[off];
        ay += w0 * gh10[off];
        az += w0 * gh01[off];
    }
    float gx = ax * p.inv_s0;
    float gy = ay * p.inv_s1;
    float gz = az * p.inv_s2;
    if (p.is_identity) {
        grad_vol[tid] = gx;
        grad_vol[vol + tid] = gy;
        grad_vol[2 * vol + tid] = gz;
    } else {
        grad_vol[tid] = g_mat[0] * gx + g_mat[1] * gy + g_mat[2] * gz;
        grad_vol[vol + tid] = g_mat[3] * gx + g_mat[4] * gy + g_mat[5] * gz;
        grad_vol[2 * vol + tid] = g_mat[6] * gx + g_mat[7] * gy + g_mat[8] * gz;
    }
}

struct WeingartenParams {
    int nd, nh, nw;
    int lo_d, lo_h, lo_w;
    int full_d, full_h, full_w;
    int has_mask;
    int need_h, need_k, need_c;
};

kernel void weingarten_tangent27_kern(
    const device float* vol3 [[buffer(0)]],
    const device float* grad_vol [[buffer(1)]],
    const device uchar* mask_u8 [[buffer(2)]],
    const device float* grid_uvz [[buffer(3)]],
    const device float* d_pinv_uv [[buffer(4)]],
    const device float* vm [[buffer(5)]],
    device float* out_h [[buffer(6)]],
    device float* out_k [[buffer(7)]],
    device float* out_c [[buffer(8)]],
    constant WeingartenParams& p [[buffer(9)]],
    uint tid [[thread_position_in_grid]]
) {
    long plane = long(p.nh) * long(p.nw);
    long vol = long(p.nd) * plane;
    long idx = long(tid);
    if (idx >= vol) return;

    int iw = int(idx % p.nw);
    int ih = int((idx / p.nw) % p.nh);
    int id = int(idx / plane);
    int gd = p.lo_d + id, gh = p.lo_h + ih, gw = p.lo_w + iw;
    if (gd < 3 || gd >= p.full_d - 3 || gh < 3 || gh >= p.full_h - 3 || gw < 3 || gw >= p.full_w - 3) return;

    if (p.has_mask) {
        if (mask_u8[idx] == 0) return;
    } else {
        if (!(vol3[idx] > 0.0f)) return;
    }

    const device float* g0 = grad_vol;
    const device float* g1 = grad_vol + vol;
    const device float* g2 = grad_vol + 2 * vol;

    float nx0 = g0[idx], ny0 = g1[idx], nz0 = g2[idx];
    float mag = sqrt(nx0 * nx0 + ny0 * ny0 + nz0 * nz0);
    if (!(mag > 1e-5f)) {
        if (p.need_h) out_h[idx] = 0.0f;
        if (p.need_k) out_k[idx] = 0.0f;
        if (p.need_c) out_c[idx] = 7.0f;
        return;
    }

    float inv_m = 1.0f / mag;
    float n0 = nx0 * inv_m, n1 = ny0 * inv_m, n2 = nz0 * inv_m;

    float t1_0 = 0.0f, t1_1 = 0.0f, t1_2 = 0.0f;
    if (abs(n0) > 0.1f) {
        t1_0 = -(n1 + n2) / n0; t1_1 = 1.0f; t1_2 = 1.0f;
    } else if (abs(n1) > 0.1f) {
        t1_0 = 1.0f; t1_1 = -(n0 + n2) / n1; t1_2 = 1.0f;
    } else if (abs(n2) > 0.1f) {
        t1_0 = 1.0f; t1_1 = 1.0f; t1_2 = -(n0 + n1) / n2;
    }
    float t1_mag = sqrt(t1_0 * t1_0 + t1_1 * t1_1 + t1_2 * t1_2);
    if (t1_mag > 1e-9f) { t1_0 /= t1_mag; t1_1 /= t1_mag; t1_2 /= t1_mag; }

    float t2_0 = n1 * t1_2 - n2 * t1_1;
    float t2_1 = n2 * t1_0 - n0 * t1_2;
    float t2_2 = n0 * t1_1 - n1 * t1_0;
    float t2_mag = sqrt(t2_0 * t2_0 + t2_1 * t2_1 + t2_2 * t2_2);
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

    float fid = float(id), fih = float(ih), fiw = float(iw);
    float dndu_0 = 0.0f, dndu_1 = 0.0f, dndu_2 = 0.0f;
    float dndv_0 = 0.0f, dndv_1 = 0.0f, dndv_2 = 0.0f;

    for (int q = 0; q < 27; ++q) {
        float z = grid_uvz[3 * q], u = grid_uvz[3 * q + 1], v = grid_uvz[3 * q + 2];
        float cd = fid + u * vt1_0 + v * vt2_0 + z * vn_0;
        float ch = fih + u * vt1_1 + v * vt2_1 + z * vn_1;
        float cw = fiw + u * vt1_2 + v * vt2_2 + z * vn_2;
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f;
        sample_grad3_border_msl(g0, g1, g2, cd, ch, cw, p.nd, p.nh, p.nw, plane, p0, p1, p2);
        float gm = sqrt(p0 * p0 + p1 * p1 + p2 * p2);
        if (gm > 1e-9f) { p0 /= gm; p1 /= gm; p2 /= gm; }
        float cu = d_pinv_uv[q];
        float cv = d_pinv_uv[27 + q];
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

    if (!p.need_k && !p.need_c) {
        out_h[idx] = isfinite(h_val) ? h_val : 0.0f;
    } else if (!p.need_h && !p.need_c) {
        out_k[idx] = isfinite(k_val) ? k_val : 0.0f;
    } else {
        if (!(isfinite(h_val) && isfinite(k_val))) { h_val = 0.0f; k_val = 0.0f; }
        if (p.need_h) out_h[idx] = h_val;
        if (p.need_k) out_k[idx] = k_val;
        if (p.need_c) out_c[idx] = classify_hk_8class_msl(h_val, k_val);
    }
}

inline float fd1_ax0_msl(const device float* s, int id, int ih, int iw, int nd, int nw, long plane, float inv_s0) {
    if (nd <= 1) return 0.0f;
    long base = long(ih) * nw + iw;
    if (id == 0) return (s[plane + base] - s[base]) * inv_s0;
    if (id == nd - 1) return (s[long(nd - 1) * plane + base] - s[long(nd - 2) * plane + base]) * inv_s0;
    return (s[long(id + 1) * plane + base] - s[long(id - 1) * plane + base]) * (0.5f * inv_s0);
}

inline float fd1_ax1_msl(const device float* s, int id, int ih, int iw, int nh, int nw, long plane, float inv_s1) {
    if (nh <= 1) return 0.0f;
    long base = long(id) * plane + iw;
    if (ih == 0) return (s[base + nw] - s[base]) * inv_s1;
    if (ih == nh - 1) return (s[base + long(nh - 1) * nw] - s[base + long(nh - 2) * nw]) * inv_s1;
    return (s[base + long(ih + 1) * nw] - s[base + long(ih - 1) * nw]) * (0.5f * inv_s1);
}

inline float fd1_ax2_msl(const device float* s, int id, int ih, int iw, int nw, long plane, float inv_s2) {
    if (nw <= 1) return 0.0f;
    long base = long(id) * plane + long(ih) * nw;
    if (iw == 0) return (s[base + 1] - s[base]) * inv_s2;
    if (iw == nw - 1) return (s[base + nw - 1] - s[base + nw - 2]) * inv_s2;
    return (s[base + iw + 1] - s[base + iw - 1]) * (0.5f * inv_s2);
}

struct SatoParams {
    int nd, nh, nw;
    int n_cand;
    int is_identity;
    float inv_s0, inv_s1, inv_s2;
};

kernel void sato_hessian_eig_kern(
    const device float* smt [[buffer(0)]],
    const device long* cand_idx [[buffer(1)]],
    const device float* idt [[buffer(2)]],
    device float* lam3_out [[buffer(3)]],
    device float* sheet_out [[buffer(4)]],
    device float* gproj_out [[buffer(5)]],
    constant SatoParams& p [[buffer(6)]],
    uint tid [[thread_position_in_grid]]
) {
    if (int(tid) >= p.n_cand) return;
    long plane = long(p.nh) * long(p.nw);
    long lin = cand_idx[tid];
    int iw = int(lin % p.nw);
    long t1 = lin / p.nw;
    int ih = int(t1 % p.nh);
    int id = int(t1 / p.nh);

    float gx = fd1_ax0_msl(smt, id, ih, iw, p.nd, p.nw, plane, p.inv_s0);
    float gy = fd1_ax1_msl(smt, id, ih, iw, p.nh, p.nw, plane, p.inv_s1);
    float gz = fd1_ax2_msl(smt, id, ih, iw, p.nw, plane, p.inv_s2);

    float h00 = 0.0f, h01 = 0.0f, h02 = 0.0f, h11 = 0.0f, h12 = 0.0f, h22 = 0.0f;
    if (p.nd > 1) {
        if (id == 0) h00 = (fd1_ax0_msl(smt, 1, ih, iw, p.nd, p.nw, plane, p.inv_s0) - gx) * p.inv_s0;
        else if (id == p.nd - 1) h00 = (gx - fd1_ax0_msl(smt, p.nd - 2, ih, iw, p.nd, p.nw, plane, p.inv_s0)) * p.inv_s0;
        else h00 = (fd1_ax0_msl(smt, id + 1, ih, iw, p.nd, p.nw, plane, p.inv_s0) - fd1_ax0_msl(smt, id - 1, ih, iw, p.nd, p.nw, plane, p.inv_s0)) * (0.5f * p.inv_s0);
    }
    if (p.nh > 1) {
        if (ih == 0) {
            h01 = (fd1_ax0_msl(smt, id, 1, iw, p.nd, p.nw, plane, p.inv_s0) - gx) * p.inv_s1;
            h11 = (fd1_ax1_msl(smt, id, 1, iw, p.nh, p.nw, plane, p.inv_s1) - gy) * p.inv_s1;
        } else if (ih == p.nh - 1) {
            h01 = (gx - fd1_ax0_msl(smt, id, p.nh - 2, iw, p.nd, p.nw, plane, p.inv_s0)) * p.inv_s1;
            h11 = (gy - fd1_ax1_msl(smt, id, p.nh - 2, iw, p.nh, p.nw, plane, p.inv_s1)) * p.inv_s1;
        } else {
            h01 = (fd1_ax0_msl(smt, id, ih + 1, iw, p.nd, p.nw, plane, p.inv_s0) - fd1_ax0_msl(smt, id, ih - 1, iw, p.nd, p.nw, plane, p.inv_s0)) * (0.5f * p.inv_s1);
            h11 = (fd1_ax1_msl(smt, id, ih + 1, iw, p.nh, p.nw, plane, p.inv_s1) - fd1_ax1_msl(smt, id, ih - 1, iw, p.nh, p.nw, plane, p.inv_s1)) * (0.5f * p.inv_s1);
        }
    }
    if (p.nw > 1) {
        if (iw == 0) {
            h02 = (fd1_ax0_msl(smt, id, ih, 1, p.nd, p.nw, plane, p.inv_s0) - gx) * p.inv_s2;
            h12 = (fd1_ax1_msl(smt, id, ih, 1, p.nh, p.nw, plane, p.inv_s1) - gy) * p.inv_s2;
            h22 = (fd1_ax2_msl(smt, id, ih, 1, p.nw, plane, p.inv_s2) - gz) * p.inv_s2;
        } else if (iw == p.nw - 1) {
            h02 = (gx - fd1_ax0_msl(smt, id, ih, p.nw - 2, p.nd, p.nw, plane, p.inv_s0)) * p.inv_s2;
            h12 = (gy - fd1_ax1_msl(smt, id, ih, p.nw - 2, p.nh, p.nw, plane, p.inv_s1)) * p.inv_s2;
            h22 = (gz - fd1_ax2_msl(smt, id, ih, p.nw - 2, p.nw, plane, p.inv_s2)) * p.inv_s2;
        } else {
            h02 = (fd1_ax0_msl(smt, id, ih, iw + 1, p.nd, p.nw, plane, p.inv_s0) - fd1_ax0_msl(smt, id, ih, iw - 1, p.nd, p.nw, plane, p.inv_s0)) * (0.5f * p.inv_s2);
            h12 = (fd1_ax1_msl(smt, id, ih, iw + 1, p.nh, p.nw, plane, p.inv_s1) - fd1_ax1_msl(smt, id, ih, iw - 1, p.nh, p.nw, plane, p.inv_s1)) * (0.5f * p.inv_s1);
            h22 = (fd1_ax2_msl(smt, id, ih, iw + 1, p.nw, plane, p.inv_s2) - fd1_ax2_msl(smt, id, ih, iw - 1, p.nw, plane, p.inv_s2)) * (0.5f * p.inv_s2);
        }
    }

    if (!p.is_identity) {
        float ng0 = idt[0] * gx + idt[1] * gy + idt[2] * gz;
        float ng1 = idt[3] * gx + idt[4] * gy + idt[5] * gz;
        float ng2 = idt[6] * gx + idt[7] * gy + idt[8] * gz;
        gx = ng0; gy = ng1; gz = ng2;

        float hm[3][3] = {{h00, h01, h02}, {h01, h11, h12}, {h02, h12, h22}};
        float th[3][3];
        for (int a = 0; a < 3; ++a)
            for (int c = 0; c < 3; ++c)
                th[a][c] = idt[3 * a] * hm[0][c] + idt[3 * a + 1] * hm[1][c] + idt[3 * a + 2] * hm[2][c];
        float nhm[3][3];
        for (int a = 0; a < 3; ++a)
            for (int d = a; d < 3; ++d)
                nhm[a][d] = th[a][0] * idt[3 * d] + th[a][1] * idt[3 * d + 1] + th[a][2] * idt[3 * d + 2];
        h00 = nhm[0][0]; h01 = nhm[0][1]; h02 = nhm[0][2];
        h11 = nhm[1][1]; h12 = nhm[1][2]; h22 = nhm[2][2];
    }

    float a[3][3] = {{h00, h01, h02}, {h01, h11, h12}, {h02, h12, h22}};
    float v[3][3] = {{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}};
    const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int sw = 0; sw < 6; ++sw) {
        if (abs(a[0][1]) + abs(a[0][2]) + abs(a[1][2]) < 1e-7f) break;
        for (int pi = 0; pi < 3; ++pi) {
            int p0 = pairs[pi][0], q0 = pairs[pi][1];
            float apq = a[p0][q0];
            if (abs(apq) < 1e-8f) continue;
            float app = a[p0][p0], aqq = a[q0][q0];
            float tau = (aqq - app) / (2.0f * apq);
            float t = (tau >= 0.0f) ? (1.0f / (tau + sqrt(1.0f + tau * tau)))
                                    : (-1.0f / (-tau + sqrt(1.0f + tau * tau)));
            float c = rsqrt(1.0f + t * t);
            float s = t * c;
            a[p0][p0] = app - t * apq;
            a[q0][q0] = aqq + t * apq;
            a[p0][q0] = a[q0][p0] = 0.0f;
            int r0 = 3 - p0 - q0;
            float arp = a[r0][p0], arq = a[r0][q0];
            a[r0][p0] = a[p0][r0] = c * arp - s * arq;
            a[r0][q0] = a[q0][r0] = s * arp + c * arq;
            for (int i = 0; i < 3; ++i) {
                float vip = v[i][p0], viq = v[i][q0];
                v[i][p0] = c * vip - s * viq;
                v[i][q0] = s * vip + c * viq;
            }
        }
    }
    float ev[3] = {a[0][0], a[1][1], a[2][2]};
    int o0 = 0, o1 = 1, o2 = 2;
    if (ev[o0] > ev[o1]) { int tmp = o0; o0 = o1; o1 = tmp; }
    if (ev[o1] > ev[o2]) { int tmp = o1; o1 = o2; o2 = tmp; }
    if (ev[o0] > ev[o1]) { int tmp = o0; o0 = o1; o1 = tmp; }

    float lam2 = ev[o1], lam3 = ev[o2];
    float e3x = v[0][o2], e3y = v[1][o2], e3z = v[2][o2];
    float g_mag = max(sqrt(gx * gx + gy * gy + gz * gz), 1e-6f);
    float g_proj = abs(gx * e3x + gy * e3y + gz * e3z) / g_mag;
    float ratio = lam2 / max(0.55f * lam3, 1e-5f);
    lam3_out[tid] = lam3;
    sheet_out[tid] = lam3 * exp(-0.5f * ratio * ratio);
    gproj_out[tid] = g_proj;
}
)MSL";

struct SymConvParams {
    int nd;
    int nh;
    int nw;
    int rad;
    int axis;
    int is_identity;
    float inv_s0;
    float inv_s1;
    float inv_s2;
};

struct WeingartenParams {
    int nd, nh, nw;
    int lo_d, lo_h, lo_w;
    int full_d, full_h, full_w;
    int has_mask;
    int need_h, need_k, need_c;
};

struct SatoParams {
    int nd, nh, nw;
    int n_cand;
    int is_identity;
    float inv_s0, inv_s1, inv_s2;
};

}  // namespace

at::Tensor weingarten_cse_grad_3d_mps(
    at::Tensor vol3_t,
    at::Tensor k0_d_t, at::Tensor k1_d_t,
    at::Tensor k0_h_t, at::Tensor k1_h_t,
    at::Tensor k0_w_t, at::Tensor k1_w_t,
    double s0_d, double s1_d, double s2_d,
    at::Tensor g_mat_t) {
    auto vol3 = vol3_t.contiguous();
    const int nd = static_cast<int>(vol3.size(0));
    const int nh = static_cast<int>(vol3.size(1));
    const int nw = static_cast<int>(vol3.size(2));
    auto grad_vol = at::empty({1, 3, nd, nh, nw}, vol3.options());
    if (vol3.numel() <= 0) return grad_vol;

    auto k0_d = k0_d_t.contiguous(), k1_d = k1_d_t.contiguous();
    auto k0_h = k0_h_t.contiguous(), k1_h = k1_h_t.contiguous();
    auto k0_w = k0_w_t.contiguous(), k1_w = k1_w_t.contiguous();
    auto gm_cpu = g_mat_t.to(at::kCPU, at::kFloat).contiguous();
    const float* gm = gm_cpu.data_ptr<float>();
    const int is_id = (
        std::fabs(gm[0] - 1.0f) < 1e-7f && std::fabs(gm[1]) < 1e-7f && std::fabs(gm[2]) < 1e-7f &&
        std::fabs(gm[3]) < 1e-7f && std::fabs(gm[4] - 1.0f) < 1e-7f && std::fabs(gm[5]) < 1e-7f &&
        std::fabs(gm[6]) < 1e-7f && std::fabs(gm[7]) < 1e-7f && std::fabs(gm[8] - 1.0f) < 1e-7f) ? 1 : 0;
    auto gm_mps = gm_cpu.to(vol3.device()).contiguous();

    auto gw0 = at::empty_like(vol3);
    auto gw1 = at::empty_like(vol3);
    auto gh00 = at::empty_like(vol3);
    auto gh10 = at::empty_like(vol3);

    const NSUInteger total = static_cast<NSUInteger>(vol3.numel());
    id<MTLComputePipelineState> pso_dual = mps::get_pso("weingarten_3d", kWeingarten3DMSL, "conv1d_sym_dual_kern");
    id<MTLComputePipelineState> pso_sing = mps::get_pso("weingarten_3d", kWeingarten3DMSL, "conv1d_sym_single_kern");
    id<MTLComputePipelineState> pso_fin = mps::get_pso("weingarten_3d", kWeingarten3DMSL, "conv1d_sym_cse_final_d_kern");
    at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();

    const int rw = static_cast<int>(k0_w.numel() / 2);
    const int rh = static_cast<int>(k0_h.numel() / 2);
    const int rd = static_cast<int>(k0_d.numel() / 2);
    const float inv_s0 = 1.0f / static_cast<float>(s0_d);
    const float inv_s1 = 1.0f / static_cast<float>(s1_d);
    const float inv_s2 = 1.0f / static_cast<float>(s2_d);

    at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
        @autoreleasepool {
            id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
            SymConvParams pw{nd, nh, nw, rw, 2, is_id, inv_s0, inv_s1, inv_s2};
            mps::set_tensor(enc, vol3, 0);
            mps::set_tensor(enc, k0_w, 1);
            mps::set_tensor(enc, k1_w, 2);
            mps::set_tensor(enc, gw0, 3);
            mps::set_tensor(enc, gw1, 4);
            mps::set_scalar(enc, pw, 5);
            mps::dispatch_1d(enc, pso_dual, total, 256);

            SymConvParams ph{nd, nh, nw, rh, 1, is_id, inv_s0, inv_s1, inv_s2};
            mps::set_tensor(enc, gw0, 0);
            mps::set_tensor(enc, k0_h, 1);
            mps::set_tensor(enc, k1_h, 2);
            mps::set_tensor(enc, gh00, 3);
            mps::set_tensor(enc, gh10, 4);
            mps::set_scalar(enc, ph, 5);
            mps::dispatch_1d(enc, pso_dual, total, 256);

            mps::set_tensor(enc, gw1, 0);
            mps::set_tensor(enc, k0_h, 1);
            mps::set_tensor(enc, gw0, 2);
            mps::set_scalar(enc, ph, 3);
            mps::dispatch_1d(enc, pso_sing, total, 256);

            SymConvParams pd{nd, nh, nw, rd, 0, is_id, inv_s0, inv_s1, inv_s2};
            mps::set_tensor(enc, gh00, 0);
            mps::set_tensor(enc, gh10, 1);
            mps::set_tensor(enc, gw0, 2);
            mps::set_tensor(enc, k0_d, 3);
            mps::set_tensor(enc, k1_d, 4);
            mps::set_tensor(enc, gm_mps, 5);
            mps::set_tensor(enc, grad_vol, 6);
            mps::set_scalar(enc, pd, 7);
            mps::dispatch_1d(enc, pso_fin, total, 256);
        }
    });
    return grad_vol;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> weingarten_tangent27_3d_mps(
    at::Tensor vol3_t, at::Tensor grad_vol_t, at::Tensor mask_u8_opt_t,
    at::Tensor grid_uvz_t, at::Tensor d_pinv_uv_t, at::Tensor v_mat_t,
    int64_t lo_d, int64_t lo_h, int64_t lo_w,
    int64_t full_d, int64_t full_h, int64_t full_w,
    bool need_h, bool need_k, bool need_c) {
    auto vol3 = vol3_t.contiguous();
    auto grad_vol = grad_vol_t.contiguous();
    const int nd = static_cast<int>(vol3.size(0));
    const int nh = static_cast<int>(vol3.size(1));
    const int nw = static_cast<int>(vol3.size(2));
    auto out_h = need_h ? at::zeros({nd, nh, nw}, vol3.options()) : at::empty({0}, vol3.options());
    auto out_k = need_k ? at::zeros({nd, nh, nw}, vol3.options()) : at::empty({0}, vol3.options());
    auto out_c = need_c ? at::zeros({nd, nh, nw}, vol3.options()) : at::empty({0}, vol3.options());
    if (vol3.numel() <= 0 || full_d <= 6 || full_h <= 6 || full_w <= 6) {
        return std::make_tuple(out_h, out_k, out_c);
    }

    const bool has_mask = mask_u8_opt_t.defined() && mask_u8_opt_t.numel() > 0;
    auto mask_u8 = has_mask ? mask_u8_opt_t.to(at::kByte).contiguous() : at::empty({0}, vol3.options().dtype(at::kByte));
    auto grid_uvz = grid_uvz_t.to(vol3.device(), at::kFloat).contiguous();
    auto d_pinv_uv = d_pinv_uv_t.to(vol3.device(), at::kFloat).contiguous();
    auto v_mat = v_mat_t.to(vol3.device(), at::kFloat).contiguous();

    WeingartenParams p{
        nd, nh, nw,
        static_cast<int>(lo_d), static_cast<int>(lo_h), static_cast<int>(lo_w),
        static_cast<int>(full_d), static_cast<int>(full_h), static_cast<int>(full_w),
        has_mask ? 1 : 0, need_h ? 1 : 0, need_k ? 1 : 0, need_c ? 1 : 0};

    id<MTLComputePipelineState> pso = mps::get_pso("weingarten_3d", kWeingarten3DMSL, "weingarten_tangent27_kern");
    at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
    const NSUInteger total = static_cast<NSUInteger>(vol3.numel());

    at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
        @autoreleasepool {
            id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
            mps::set_tensor(enc, vol3, 0);
            mps::set_tensor(enc, grad_vol, 1);
            mps::set_tensor(enc, mask_u8, 2);
            mps::set_tensor(enc, grid_uvz, 3);
            mps::set_tensor(enc, d_pinv_uv, 4);
            mps::set_tensor(enc, v_mat, 5);
            mps::set_tensor(enc, out_h, 6);
            mps::set_tensor(enc, out_k, 7);
            mps::set_tensor(enc, out_c, 8);
            mps::set_scalar(enc, p, 9);
            mps::dispatch_1d(enc, pso, total, 256);
        }
    });
    return std::make_tuple(out_h, out_k, out_c);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> sato_valley_crease_3d_mps(
    at::Tensor intensity_3d_t, at::Tensor cand_idx_t,
    at::Tensor k0_d_t, at::Tensor k0_h_t, at::Tensor k0_w_t,
    double s0_d, double s1_d, double s2_d,
    at::Tensor inv_dt_t) {
    auto vol = intensity_3d_t.to(at::kFloat).contiguous();
    auto cand_idx = cand_idx_t.to(at::kLong).contiguous();
    const int64_t n_cand = cand_idx.numel();
    auto lam3_out = at::empty({n_cand}, vol.options());
    auto sheet_out = at::empty({n_cand}, vol.options());
    auto gproj_out = at::empty({n_cand}, vol.options());
    if (n_cand <= 0 || vol.numel() <= 0) {
        return std::make_tuple(lam3_out, sheet_out, gproj_out);
    }

    auto k0_d = k0_d_t.to(vol.device(), at::kFloat).contiguous();
    auto k0_h = k0_h_t.to(vol.device(), at::kFloat).contiguous();
    auto k0_w = k0_w_t.to(vol.device(), at::kFloat).contiguous();
    auto idt_cpu = inv_dt_t.to(at::kCPU, at::kFloat).contiguous();
    const float* ip = idt_cpu.data_ptr<float>();
    const int is_id = (
        std::fabs(ip[0] - 1.0f) < 1e-5f && std::fabs(ip[1]) < 1e-5f && std::fabs(ip[2]) < 1e-5f &&
        std::fabs(ip[3]) < 1e-5f && std::fabs(ip[4] - 1.0f) < 1e-5f && std::fabs(ip[5]) < 1e-5f &&
        std::fabs(ip[6]) < 1e-5f && std::fabs(ip[7]) < 1e-5f && std::fabs(ip[8] - 1.0f) < 1e-5f) ? 1 : 0;
    auto idt_mps = idt_cpu.to(vol.device()).contiguous();

    auto tmp1 = at::empty_like(vol);
    auto smt = at::empty_like(vol);
    const int nd = static_cast<int>(vol.size(0)), nh = static_cast<int>(vol.size(1)), nw = static_cast<int>(vol.size(2));
    const int rd = static_cast<int>(k0_d.numel() / 2);
    const int rh = static_cast<int>(k0_h.numel() / 2);
    const int rw = static_cast<int>(k0_w.numel() / 2);
    const float inv_s0 = 1.0f / static_cast<float>(s0_d);
    const float inv_s1 = 1.0f / static_cast<float>(s1_d);
    const float inv_s2 = 1.0f / static_cast<float>(s2_d);

    id<MTLComputePipelineState> pso_sing = mps::get_pso("weingarten_3d", kWeingarten3DMSL, "conv1d_sym_single_kern");
    id<MTLComputePipelineState> pso_sato = mps::get_pso("weingarten_3d", kWeingarten3DMSL, "sato_hessian_eig_kern");
    at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
    const NSUInteger total = static_cast<NSUInteger>(vol.numel());

    at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
        @autoreleasepool {
            id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
            SymConvParams pw{nd, nh, nw, rw, 2, is_id, inv_s0, inv_s1, inv_s2};
            mps::set_tensor(enc, vol, 0); mps::set_tensor(enc, k0_w, 1); mps::set_tensor(enc, smt, 2); mps::set_scalar(enc, pw, 3);
            mps::dispatch_1d(enc, pso_sing, total, 256);

            SymConvParams ph{nd, nh, nw, rh, 1, is_id, inv_s0, inv_s1, inv_s2};
            mps::set_tensor(enc, smt, 0); mps::set_tensor(enc, k0_h, 1); mps::set_tensor(enc, tmp1, 2); mps::set_scalar(enc, ph, 3);
            mps::dispatch_1d(enc, pso_sing, total, 256);

            SymConvParams pd{nd, nh, nw, rd, 0, is_id, inv_s0, inv_s1, inv_s2};
            mps::set_tensor(enc, tmp1, 0); mps::set_tensor(enc, k0_d, 1); mps::set_tensor(enc, smt, 2); mps::set_scalar(enc, pd, 3);
            mps::dispatch_1d(enc, pso_sing, total, 256);

            SatoParams sp{nd, nh, nw, static_cast<int>(n_cand), is_id, inv_s0, inv_s1, inv_s2};
            mps::set_tensor(enc, smt, 0);
            mps::set_tensor(enc, cand_idx, 1);
            mps::set_tensor(enc, idt_mps, 2);
            mps::set_tensor(enc, lam3_out, 3);
            mps::set_tensor(enc, sheet_out, 4);
            mps::set_tensor(enc, gproj_out, 5);
            mps::set_scalar(enc, sp, 6);
            mps::dispatch_1d(enc, pso_sato, static_cast<NSUInteger>(n_cand), 256);
        }
    });
    return std::make_tuple(lam3_out, sheet_out, gproj_out);
}

}  // namespace antstorch

#endif  // ANTSTORCH_WITH_MPS
