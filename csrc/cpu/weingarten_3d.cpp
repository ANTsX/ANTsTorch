#include "ops.h"

#include <ATen/Parallel.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/zeros.h>
#include <torch/csrc/utils/pybind.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace antstorch {

namespace {

inline int sym_idx_cpu(int g, int n) {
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

inline float clamp_border_cpu(float g, int n) {
    if (std::isnan(g)) return 0.0f;
    float hi = static_cast<float>(n - 1);
    return g < 0.0f ? 0.0f : (g > hi ? hi : g);
}

inline void sample_grad3_border_cpu(
    const float* __restrict__ g0,
    const float* __restrict__ g1,
    const float* __restrict__ g2,
    float cd, float ch, float cw,
    int nd, int nh, int nw,
    int64_t plane,
    float& o0, float& o1, float& o2) {
    float d = clamp_border_cpu(cd, nd);
    float h = clamp_border_cpu(ch, nh);
    float w = clamp_border_cpu(cw, nw);
    int id0 = static_cast<int>(std::floor(d));
    int ih0 = static_cast<int>(std::floor(h));
    int iw0 = static_cast<int>(std::floor(w));
    float fd = d - static_cast<float>(id0);
    float fh = h - static_cast<float>(ih0);
    float fw = w - static_cast<float>(iw0);
    int id1 = id0 + 1 < nd ? id0 + 1 : nd - 1;
    int ih1 = ih0 + 1 < nh ? ih0 + 1 : nh - 1;
    int iw1 = iw0 + 1 < nw ? iw0 + 1 : nw - 1;

    int64_t d0 = static_cast<int64_t>(id0) * plane;
    int64_t d1 = static_cast<int64_t>(id1) * plane;
    int64_t h0 = static_cast<int64_t>(ih0) * nw;
    int64_t h1 = static_cast<int64_t>(ih1) * nw;
    int64_t i000 = d0 + h0 + iw0, i001 = d0 + h0 + iw1;
    int64_t i010 = d0 + h1 + iw0, i011 = d0 + h1 + iw1;
    int64_t i100 = d1 + h0 + iw0, i101 = d1 + h0 + iw1;
    int64_t i110 = d1 + h1 + iw0, i111 = d1 + h1 + iw1;

    float ww0 = 1.0f - fw, wh0 = 1.0f - fh, wd0 = 1.0f - fd;
    auto interp = [&](const float* __restrict__ p) -> float {
        float c00 = p[i000] * ww0 + p[i001] * fw;
        float c01 = p[i010] * ww0 + p[i011] * fw;
        float c10 = p[i100] * ww0 + p[i101] * fw;
        float c11 = p[i110] * ww0 + p[i111] * fw;
        return (c00 * wh0 + c01 * fh) * wd0 + (c10 * wh0 + c11 * fh) * fd;
    };
    o0 = interp(g0);
    o1 = interp(g1);
    o2 = interp(g2);
}

inline float classify_hk_8class_cpu(float h, float k) {
    constexpr float th_h = 1e-6f;
    constexpr float th_k = 1e-12f;
    float cls = 0.0f;
    if (h > th_h && k > th_k) cls = 1.0f;
    if (h < -th_h && k > th_k) cls = 2.0f;
    if (h > th_h && k < -th_k) cls = 3.0f;
    if (h < -th_h && k < -th_k) cls = 4.0f;
    if (h > th_h && std::fabs(k) <= th_k) cls = 5.0f;
    if (h < -th_h && std::fabs(k) <= th_k) cls = 6.0f;
    if (std::fabs(h) <= th_h && std::fabs(k) <= th_k) cls = 7.0f;
    if (std::fabs(h) <= th_h && k < -th_k) cls = 8.0f;
    return cls;
}

void conv1d_sym_single_3d_cpu(
    const float* __restrict__ src,
    const float* __restrict__ ker,
    float* __restrict__ dst,
    int nd, int nh, int nw, int rad, int axis) {
    const int64_t plane = static_cast<int64_t>(nh) * nw;
    const int64_t n_rows = static_cast<int64_t>(nd) * nh;
    const int64_t grain = std::max<int64_t>(1, 4096 / std::max<int>(1, nw));

    if (axis == 2) {
        at::parallel_for(0, n_rows, grain, [&](int64_t rb, int64_t re) {
            for (int64_t row = rb; row < re; ++row) {
                const float* __restrict__ sr = src + row * nw;
                float* __restrict__ dr = dst + row * nw;
                for (int iw = 0; iw < nw; ++iw) {
                    float acc = 0.0f;
                    for (int k = -rad; k <= rad; ++k) {
                        acc += ker[k + rad] * sr[sym_idx_cpu(iw + k, nw)];
                    }
                    dr[iw] = acc;
                }
            }
        });
    } else if (axis == 1) {
        at::parallel_for(0, n_rows, grain, [&](int64_t rb, int64_t re) {
            for (int64_t row = rb; row < re; ++row) {
                const int ih = static_cast<int>(row % nh);
                const int64_t id = row / nh;
                const float* __restrict__ sp = src + id * plane;
                float* __restrict__ dr = dst + row * nw;
                for (int x0 = 0; x0 < nw; x0 += 64) {
                    const int xlen = (x0 + 64 <= nw) ? 64 : (nw - x0);
                    float acc[64];
                    for (int i = 0; i < xlen; ++i) acc[i] = 0.0f;
                    for (int k = -rad; k <= rad; ++k) {
                        const int ch = sym_idx_cpu(ih + k, nh);
                        const float wk = ker[k + rad];
                        const float* __restrict__ pr = sp + static_cast<int64_t>(ch) * nw + x0;
                        for (int i = 0; i < xlen; ++i) acc[i] += wk * pr[i];
                    }
                    for (int i = 0; i < xlen; ++i) dr[x0 + i] = acc[i];
                }
            }
        });
    } else {
        at::parallel_for(0, n_rows, grain, [&](int64_t rb, int64_t re) {
            for (int64_t row = rb; row < re; ++row) {
                const int ih = static_cast<int>(row % nh);
                const int id = static_cast<int>(row / nh);
                const float* __restrict__ sy = src + static_cast<int64_t>(ih) * nw;
                float* __restrict__ dr = dst + row * nw;
                for (int x0 = 0; x0 < nw; x0 += 64) {
                    const int xlen = (x0 + 64 <= nw) ? 64 : (nw - x0);
                    float acc[64];
                    for (int i = 0; i < xlen; ++i) acc[i] = 0.0f;
                    for (int k = -rad; k <= rad; ++k) {
                        const int cd = sym_idx_cpu(id + k, nd);
                        const float wk = ker[k + rad];
                        const float* __restrict__ pr = sy + static_cast<int64_t>(cd) * plane + x0;
                        for (int i = 0; i < xlen; ++i) acc[i] += wk * pr[i];
                    }
                    for (int i = 0; i < xlen; ++i) dr[x0 + i] = acc[i];
                }
            }
        });
    }
}

// Exact 3x3 real symmetric cyclic Jacobi eigensolver sorting lam1 <= lam2 <= lam3 and unit e3
inline void sym_eigen_3x3_cpu(
    double a00, double a01, double a02,
    double a11, double a12, double a22,
    float& lam2_out, float& lam3_out,
    float& e3x_out, float& e3y_out, float& e3z_out) {
    double a[3][3] = {{a00, a01, a02}, {a01, a11, a12}, {a02, a12, a22}};
    double v[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};

    const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int sweep = 0; sweep < 6; ++sweep) {
        if (std::fabs(a[0][1]) + std::fabs(a[0][2]) + std::fabs(a[1][2]) < 1e-13) break;
        for (int p_i = 0; p_i < 3; ++p_i) {
            int p = pairs[p_i][0];
            int q = pairs[p_i][1];
            double apq = a[p][q];
            if (std::fabs(apq) < 1e-15) continue;
            double app = a[p][p];
            double aqq = a[q][q];
            double tau = (aqq - app) / (2.0 * apq);
            double t = (tau >= 0.0)
                           ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                           : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
            double c = 1.0 / std::sqrt(1.0 + t * t);
            double s = t * c;

            a[p][p] = app - t * apq;
            a[q][q] = aqq + t * apq;
            a[p][q] = a[q][p] = 0.0;
            int r = 3 - p - q;
            double arp = a[r][p];
            double arq = a[r][q];
            a[r][p] = a[p][r] = c * arp - s * arq;
            a[r][q] = a[q][r] = s * arp + c * arq;

            for (int i = 0; i < 3; ++i) {
                double vip = v[i][p];
                double viq = v[i][q];
                v[i][p] = c * vip - s * viq;
                v[i][q] = s * vip + c * viq;
            }
        }
    }

    double evals[3] = {a[0][0], a[1][1], a[2][2]};
    int ord[3] = {0, 1, 2};
    if (evals[ord[0]] > evals[ord[1]]) std::swap(ord[0], ord[1]);
    if (evals[ord[1]] > evals[ord[2]]) std::swap(ord[1], ord[2]);
    if (evals[ord[0]] > evals[ord[1]]) std::swap(ord[0], ord[1]);

    lam2_out = static_cast<float>(evals[ord[1]]);
    lam3_out = static_cast<float>(evals[ord[2]]);
    int i3 = ord[2];
    e3x_out = static_cast<float>(v[0][i3]);
    e3y_out = static_cast<float>(v[1][i3]);
    e3z_out = static_cast<float>(v[2][i3]);
}

inline float fd1_axis0_cpu(const float* __restrict__ s, int id, int ih, int iw, int nd, int nw, int64_t plane, float inv_s0) {
    if (nd <= 1) return 0.0f;
    const int64_t base = static_cast<int64_t>(ih) * nw + iw;
    if (id == 0) return (s[plane + base] - s[base]) * inv_s0;
    if (id == nd - 1) return (s[static_cast<int64_t>(nd - 1) * plane + base] - s[static_cast<int64_t>(nd - 2) * plane + base]) * inv_s0;
    return (s[static_cast<int64_t>(id + 1) * plane + base] - s[static_cast<int64_t>(id - 1) * plane + base]) * (0.5f * inv_s0);
}

inline float fd1_axis1_cpu(const float* __restrict__ s, int id, int ih, int iw, int nh, int nw, int64_t plane, float inv_s1) {
    if (nh <= 1) return 0.0f;
    const int64_t base = static_cast<int64_t>(id) * plane + iw;
    if (ih == 0) return (s[base + nw] - s[base]) * inv_s1;
    if (ih == nh - 1) return (s[base + static_cast<int64_t>(nh - 1) * nw] - s[base + static_cast<int64_t>(nh - 2) * nw]) * inv_s1;
    return (s[base + static_cast<int64_t>(ih + 1) * nw] - s[base + static_cast<int64_t>(ih - 1) * nw]) * (0.5f * inv_s1);
}

inline float fd1_axis2_cpu(const float* __restrict__ s, int id, int ih, int iw, int nw, int64_t plane, float inv_s2) {
    if (nw <= 1) return 0.0f;
    const int64_t base = static_cast<int64_t>(id) * plane + static_cast<int64_t>(ih) * nw;
    if (iw == 0) return (s[base + 1] - s[base]) * inv_s2;
    if (iw == nw - 1) return (s[base + nw - 1] - s[base + nw - 2]) * inv_s2;
    return (s[base + iw + 1] - s[base + iw - 1]) * (0.5f * inv_s2);
}

}  // namespace

at::Tensor weingarten_cse_grad_3d_cpu(
    at::Tensor vol3_t,
    at::Tensor k0_d_t, at::Tensor k1_d_t,
    at::Tensor k0_h_t, at::Tensor k1_h_t,
    at::Tensor k0_w_t, at::Tensor k1_w_t,
    double s0_d, double s1_d, double s2_d,
    at::Tensor g_mat_t) {
    auto vol3 = vol3_t.contiguous();
    auto k0_d = k0_d_t.contiguous(), k1_d = k1_d_t.contiguous();
    auto k0_h = k0_h_t.contiguous(), k1_h = k1_h_t.contiguous();
    auto k0_w = k0_w_t.contiguous(), k1_w = k1_w_t.contiguous();
    auto g_mat = g_mat_t.to(at::kFloat).contiguous();

    const int nd = static_cast<int>(vol3.size(0));
    const int nh = static_cast<int>(vol3.size(1));
    const int nw = static_cast<int>(vol3.size(2));
    const int rd = static_cast<int>(k0_d.numel() / 2);
    const int rh = static_cast<int>(k0_h.numel() / 2);
    const int rw = static_cast<int>(k0_w.numel() / 2);
    const float inv_s0 = 1.0f / static_cast<float>(s0_d);
    const float inv_s1 = 1.0f / static_cast<float>(s1_d);
    const float inv_s2 = 1.0f / static_cast<float>(s2_d);

    auto grad_vol = at::empty({1, 3, nd, nh, nw}, vol3.options());
    if (vol3.numel() <= 0) return grad_vol;

    auto gw0 = at::empty_like(vol3);
    auto gw1 = at::empty_like(vol3);
    auto gh00 = at::empty_like(vol3);
    auto gh10 = at::empty_like(vol3);

    const float* __restrict__ v_p = vol3.data_ptr<float>();
    const float* __restrict__ k0d = k0_d.data_ptr<float>();
    const float* __restrict__ k1d = k1_d.data_ptr<float>();
    const float* __restrict__ k0h = k0_h.data_ptr<float>();
    const float* __restrict__ k1h = k1_h.data_ptr<float>();
    const float* __restrict__ k0w = k0_w.data_ptr<float>();
    const float* __restrict__ k1w = k1_w.data_ptr<float>();
    const float* __restrict__ gm = g_mat.data_ptr<float>();

    const bool is_identity_g =
        std::fabs(gm[0] - 1.0f) < 1e-7f && std::fabs(gm[1]) < 1e-7f && std::fabs(gm[2]) < 1e-7f &&
        std::fabs(gm[3]) < 1e-7f && std::fabs(gm[4] - 1.0f) < 1e-7f && std::fabs(gm[5]) < 1e-7f &&
        std::fabs(gm[6]) < 1e-7f && std::fabs(gm[7]) < 1e-7f && std::fabs(gm[8] - 1.0f) < 1e-7f;

    float* __restrict__ p_gw0 = gw0.data_ptr<float>();
    float* __restrict__ p_gw1 = gw1.data_ptr<float>();
    float* __restrict__ p_gh00 = gh00.data_ptr<float>();
    float* __restrict__ p_gh10 = gh10.data_ptr<float>();
    float* __restrict__ g_out0 = grad_vol.data_ptr<float>();
    const int64_t plane = static_cast<int64_t>(nh) * nw;
    const int64_t vol = static_cast<int64_t>(nd) * plane;
    float* __restrict__ g_out1 = g_out0 + vol;
    float* __restrict__ g_out2 = g_out0 + 2 * vol;

    const int64_t n_rows = static_cast<int64_t>(nd) * nh;
    const int64_t grain = std::max<int64_t>(1, 4096 / std::max<int>(1, nw));
    pybind11::gil_scoped_release no_gil;

    // Pass W: dual k0_w & k1_w
    at::parallel_for(0, n_rows, grain, [&](int64_t rb, int64_t re) {
        for (int64_t row = rb; row < re; ++row) {
            const float* __restrict__ sr = v_p + row * nw;
            float* __restrict__ d0 = p_gw0 + row * nw;
            float* __restrict__ d1 = p_gw1 + row * nw;
            for (int iw = 0; iw < nw; ++iw) {
                float a0 = 0.0f, a1 = 0.0f;
                for (int k = -rw; k <= rw; ++k) {
                    const float sv = sr[sym_idx_cpu(iw + k, nw)];
                    a0 += k0w[k + rw] * sv;
                    a1 += k1w[k + rw] * sv;
                }
                d0[iw] = a0;
                d1[iw] = a1;
            }
        }
    });

    // Pass H: dual on gw0 -> (gh00, gh10) and single on gw1 -> reuse gw0 as gh01
    at::parallel_for(0, n_rows, grain, [&](int64_t rb, int64_t re) {
        for (int64_t row = rb; row < re; ++row) {
            const int ih = static_cast<int>(row % nh);
            const int64_t id = row / nh;
            const float* __restrict__ sp0 = p_gw0 + id * plane;
            float* __restrict__ d00 = p_gh00 + row * nw;
            float* __restrict__ d10 = p_gh10 + row * nw;
            for (int x0 = 0; x0 < nw; x0 += 64) {
                const int xlen = (x0 + 64 <= nw) ? 64 : (nw - x0);
                float a00[64], a10[64];
                for (int i = 0; i < xlen; ++i) { a00[i] = 0.0f; a10[i] = 0.0f; }
                for (int k = -rh; k <= rh; ++k) {
                    const int ch = sym_idx_cpu(ih + k, nh);
                    const float w0 = k0h[k + rh];
                    const float w1 = k1h[k + rh];
                    const float* __restrict__ pr0 = sp0 + static_cast<int64_t>(ch) * nw + x0;
                    for (int i = 0; i < xlen; ++i) {
                        const float v = pr0[i];
                        a00[i] += w0 * v;
                        a10[i] += w1 * v;
                    }
                }
                for (int i = 0; i < xlen; ++i) {
                    d00[x0 + i] = a00[i];
                    d10[x0 + i] = a10[i];
                }
            }
        }
    });

    // Reuse gw0 buffer to hold gh01
    float* __restrict__ p_gh01 = p_gw0;
    conv1d_sym_single_3d_cpu(p_gw1, k0h, p_gh01, nd, nh, nw, rh, 1);

    // Pass D: fused triple output + physical gradient matrix G_mat
    at::parallel_for(0, n_rows, grain, [&](int64_t rb, int64_t re) {
        for (int64_t row = rb; row < re; ++row) {
            const int ih = static_cast<int>(row % nh);
            const int id = static_cast<int>(row / nh);
            const int64_t y_off = static_cast<int64_t>(ih) * nw;
            float* __restrict__ o0 = g_out0 + row * nw;
            float* __restrict__ o1 = g_out1 + row * nw;
            float* __restrict__ o2 = g_out2 + row * nw;

            for (int x0 = 0; x0 < nw; x0 += 64) {
                const int xlen = (x0 + 64 <= nw) ? 64 : (nw - x0);
                float ax[64], ay[64], az[64];
                for (int i = 0; i < xlen; ++i) { ax[i] = 0.0f; ay[i] = 0.0f; az[i] = 0.0f; }
                for (int k = -rd; k <= rd; ++k) {
                    const int cd = sym_idx_cpu(id + k, nd);
                    const float w0 = k0d[k + rd];
                    const float w1 = k1d[k + rd];
                    const int64_t off = static_cast<int64_t>(cd) * plane + y_off + x0;
                    const float* __restrict__ p00 = p_gh00 + off;
                    const float* __restrict__ p10 = p_gh10 + off;
                    const float* __restrict__ p01 = p_gh01 + off;
                    for (int i = 0; i < xlen; ++i) {
                        ax[i] += w1 * p00[i];
                        ay[i] += w0 * p10[i];
                        az[i] += w0 * p01[i];
                    }
                }
                if (is_identity_g) {
                    for (int i = 0; i < xlen; ++i) {
                        o0[x0 + i] = ax[i] * inv_s0;
                        o1[x0 + i] = ay[i] * inv_s1;
                        o2[x0 + i] = az[i] * inv_s2;
                    }
                } else {
                    for (int i = 0; i < xlen; ++i) {
                        const float gx = ax[i] * inv_s0;
                        const float gy = ay[i] * inv_s1;
                        const float gz = az[i] * inv_s2;
                        o0[x0 + i] = gm[0] * gx + gm[1] * gy + gm[2] * gz;
                        o1[x0 + i] = gm[3] * gx + gm[4] * gy + gm[5] * gz;
                        o2[x0 + i] = gm[6] * gx + gm[7] * gy + gm[8] * gz;
                    }
                }
            }
        }
    });

    return grad_vol;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> weingarten_tangent27_3d_cpu(
    at::Tensor vol3_t,
    at::Tensor grad_vol_t,
    at::Tensor mask_u8_opt_t,
    at::Tensor grid_uvz_t,
    at::Tensor d_pinv_uv_t,
    at::Tensor v_mat_t,
    int64_t lo_d, int64_t lo_h, int64_t lo_w,
    int64_t full_d, int64_t full_h, int64_t full_w,
    bool need_h, bool need_k, bool need_c) {
    auto vol3 = vol3_t.contiguous();
    auto grad_vol = grad_vol_t.contiguous();
    auto grid_uvz = grid_uvz_t.to(at::kFloat).contiguous();
    auto d_pinv_uv = d_pinv_uv_t.to(at::kFloat).contiguous();
    auto v_mat = v_mat_t.to(at::kFloat).contiguous();

    const bool has_mask = mask_u8_opt_t.defined() && mask_u8_opt_t.numel() > 0;
    at::Tensor mask_u8 = has_mask ? mask_u8_opt_t.to(at::kByte).contiguous() : at::Tensor();

    const int nd = static_cast<int>(vol3.size(0));
    const int nh = static_cast<int>(vol3.size(1));
    const int nw = static_cast<int>(vol3.size(2));
    const int64_t plane = static_cast<int64_t>(nh) * nw;
    const int64_t vol = static_cast<int64_t>(nd) * plane;

    auto out_h = need_h ? at::zeros({nd, nh, nw}, vol3.options()) : at::empty({0}, vol3.options());
    auto out_k = need_k ? at::zeros({nd, nh, nw}, vol3.options()) : at::empty({0}, vol3.options());
    auto out_c = need_c ? at::zeros({nd, nh, nw}, vol3.options()) : at::empty({0}, vol3.options());
    if (vol <= 0 || full_d <= 6 || full_h <= 6 || full_w <= 6) {
        return std::make_tuple(out_h, out_k, out_c);
    }

    const float* __restrict__ v_p = vol3.data_ptr<float>();
    const uint8_t* __restrict__ m_p = has_mask ? mask_u8.data_ptr<uint8_t>() : nullptr;
    const float* __restrict__ g0 = grad_vol.data_ptr<float>();
    const float* __restrict__ g1 = g0 + vol;
    const float* __restrict__ g2 = g0 + 2 * vol;
    const float* __restrict__ guvz = grid_uvz.data_ptr<float>();
    const float* __restrict__ dpu = d_pinv_uv.data_ptr<float>();
    const float* __restrict__ dpv = dpu + 27;
    const float* __restrict__ vm = v_mat.data_ptr<float>();

    float* __restrict__ ph = need_h ? out_h.data_ptr<float>() : nullptr;
    float* __restrict__ pk = need_k ? out_k.data_ptr<float>() : nullptr;
    float* __restrict__ pc = need_c ? out_c.data_ptr<float>() : nullptr;

    float zq[27], uq[27], vq[27], wu[27], wv[27];
    for (int q = 0; q < 27; ++q) {
        zq[q] = guvz[3 * q];
        uq[q] = guvz[3 * q + 1];
        vq[q] = guvz[3 * q + 2];
        wu[q] = dpu[q];
        wv[q] = dpv[q];
    }

    const int64_t n_rows = static_cast<int64_t>(nd) * nh;
    const int64_t grain = std::max<int64_t>(1, 1024 / std::max<int>(1, nw));
    pybind11::gil_scoped_release no_gil;

    at::parallel_for(0, n_rows, grain, [&](int64_t rb, int64_t re) {
        for (int64_t row = rb; row < re; ++row) {
            const int ih = static_cast<int>(row % nh);
            const int id = static_cast<int>(row / nh);
            const int64_t gd = lo_d + id;
            const int64_t gh = lo_h + ih;
            if (gd < 3 || gd >= full_d - 3 || gh < 3 || gh >= full_h - 3) continue;

            const int64_t row_off = row * nw;
            const int iw_lo = static_cast<int>(std::max<int64_t>(0, 3 - lo_w));
            const int iw_hi = static_cast<int>(std::min<int64_t>(nw, full_w - 3 - lo_w));

            for (int iw = iw_lo; iw < iw_hi; ++iw) {
                const int64_t idx = row_off + iw;
                if (m_p != nullptr) {
                    if (m_p[idx] == 0) continue;
                } else {
                    if (!(v_p[idx] > 0.0f)) continue;
                }

                const float nx0 = g0[idx];
                const float ny0 = g1[idx];
                const float nz0 = g2[idx];
                const float mag = std::sqrt(nx0 * nx0 + ny0 * ny0 + nz0 * nz0);
                if (!(mag > 1e-5f)) {
                    if (ph != nullptr) ph[idx] = 0.0f;
                    if (pk != nullptr) pk[idx] = 0.0f;
                    if (pc != nullptr) pc[idx] = 7.0f;
                    continue;
                }

                const float inv_m = 1.0f / mag;
                const float n0 = nx0 * inv_m;
                const float n1 = ny0 * inv_m;
                const float n2 = nz0 * inv_m;

                float t1_0 = 0.0f, t1_1 = 0.0f, t1_2 = 0.0f;
                if (std::fabs(n0) > 0.1f) {
                    float inv_n0 = 1.0f / n0;
                    t1_0 = -inv_n0 * (n1 + n2);
                    t1_1 = 1.0f;
                    t1_2 = 1.0f;
                } else if (std::fabs(n1) > 0.1f) {
                    float inv_n1 = 1.0f / n1;
                    t1_0 = 1.0f;
                    t1_1 = -inv_n1 * (n0 + n2);
                    t1_2 = 1.0f;
                } else if (std::fabs(n2) > 0.1f) {
                    float inv_n2 = 1.0f / n2;
                    t1_0 = 1.0f;
                    t1_1 = 1.0f;
                    t1_2 = -inv_n2 * (n0 + n1);
                }

                const float t1_mag = std::sqrt(t1_0 * t1_0 + t1_1 * t1_1 + t1_2 * t1_2);
                if (t1_mag > 1e-9f) {
                    const float inv_t1 = 1.0f / t1_mag;
                    t1_0 *= inv_t1;
                    t1_1 *= inv_t1;
                    t1_2 *= inv_t1;
                }

                float t2_0 = n1 * t1_2 - n2 * t1_1;
                float t2_1 = n2 * t1_0 - n0 * t1_2;
                float t2_2 = n0 * t1_1 - n1 * t1_0;
                const float t2_mag = std::sqrt(t2_0 * t2_0 + t2_1 * t2_1 + t2_2 * t2_2);
                if (t2_mag > 1e-9f) {
                    const float inv_t2 = 1.0f / t2_mag;
                    t2_0 *= inv_t2;
                    t2_1 *= inv_t2;
                    t2_2 *= inv_t2;
                }

                const float fid = static_cast<float>(id);
                const float fih = static_cast<float>(ih);
                const float fiw = static_cast<float>(iw);

                // Pre-map orthonormal frame (T1, T2, N) through V_mat once per voxel!
                const float vt1_0 = vm[0] * t1_0 + vm[1] * t1_1 + vm[2] * t1_2;
                const float vt1_1 = vm[3] * t1_0 + vm[4] * t1_1 + vm[5] * t1_2;
                const float vt1_2 = vm[6] * t1_0 + vm[7] * t1_1 + vm[8] * t1_2;

                const float vt2_0 = vm[0] * t2_0 + vm[1] * t2_1 + vm[2] * t2_2;
                const float vt2_1 = vm[3] * t2_0 + vm[4] * t2_1 + vm[5] * t2_2;
                const float vt2_2 = vm[6] * t2_0 + vm[7] * t2_1 + vm[8] * t2_2;

                const float vn_0 = vm[0] * n0 + vm[1] * n1 + vm[2] * n2;
                const float vn_1 = vm[3] * n0 + vm[4] * n1 + vm[5] * n2;
                const float vn_2 = vm[6] * n0 + vm[7] * n1 + vm[8] * n2;

                float dndu_0 = 0.0f, dndu_1 = 0.0f, dndu_2 = 0.0f;
                float dndv_0 = 0.0f, dndv_1 = 0.0f, dndv_2 = 0.0f;

                for (int q = 0; q < 27; ++q) {
                    const float u = uq[q], v = vq[q], z = zq[q];
                    const float cd = fid + u * vt1_0 + v * vt2_0 + z * vn_0;
                    const float ch = fih + u * vt1_1 + v * vt2_1 + z * vn_1;
                    const float cw = fiw + u * vt1_2 + v * vt2_2 + z * vn_2;

                    float p0, p1, p2;
                    sample_grad3_border_cpu(g0, g1, g2, cd, ch, cw, nd, nh, nw, plane, p0, p1, p2);
                    const float g_mag = std::sqrt(p0 * p0 + p1 * p1 + p2 * p2);
                    if (g_mag > 1e-9f) {
                        const float inv_g = 1.0f / g_mag;
                        p0 *= inv_g;
                        p1 *= inv_g;
                        p2 *= inv_g;
                    }
                    const float cu = wu[q];
                    const float cv = wv[q];
                    dndu_0 += cu * p0;
                    dndu_1 += cu * p1;
                    dndu_2 += cu * p2;
                    dndv_0 += cv * p0;
                    dndv_1 += cv * p1;
                    dndv_2 += cv * p2;
                }

                const float a = dndu_0 * t1_0 + dndu_1 * t1_1 + dndu_2 * t1_2;
                const float d = dndv_0 * t2_0 + dndv_1 * t2_1 + dndv_2 * t2_2;
                float h_val = 0.5f * (a + d);

                if (!need_k && !need_c) {
                    if (!std::isfinite(h_val)) h_val = 0.0f;
                    ph[idx] = h_val;
                } else {
                    const float b = dndv_0 * t1_0 + dndv_1 * t1_1 + dndv_2 * t1_2;
                    const float c = dndu_0 * t2_0 + dndu_1 * t2_1 + dndu_2 * t2_2;
                    const float m = 0.5f * (b + c);
                    float k_val = a * d - m * m;
                    if (!need_h && !need_c) {
                        if (!std::isfinite(k_val)) k_val = 0.0f;
                        pk[idx] = k_val;
                    } else {
                        if (!(std::isfinite(h_val) && std::isfinite(k_val))) {
                            h_val = 0.0f;
                            k_val = 0.0f;
                        }
                        if (ph != nullptr) ph[idx] = h_val;
                        if (pk != nullptr) pk[idx] = k_val;
                        if (pc != nullptr) pc[idx] = classify_hk_8class_cpu(h_val, k_val);
                    }
                }
            }
        }
    });

    return std::make_tuple(out_h, out_k, out_c);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> sato_valley_crease_3d_cpu(
    at::Tensor intensity_3d_t,
    at::Tensor cand_idx_t,
    at::Tensor k0_d_t,
    at::Tensor k0_h_t,
    at::Tensor k0_w_t,
    double s0_d,
    double s1_d,
    double s2_d,
    at::Tensor inv_dt_t) {
    auto vol = intensity_3d_t.to(at::kFloat).contiguous();
    auto cand_idx = cand_idx_t.to(at::kLong).contiguous();
    auto k0_d = k0_d_t.to(at::kFloat).contiguous();
    auto k0_h = k0_h_t.to(at::kFloat).contiguous();
    auto k0_w = k0_w_t.to(at::kFloat).contiguous();
    auto inv_dt = inv_dt_t.to(at::kFloat).contiguous();

    const int nd = static_cast<int>(vol.size(0));
    const int nh = static_cast<int>(vol.size(1));
    const int nw = static_cast<int>(vol.size(2));
    const int rd = static_cast<int>(k0_d.numel() / 2);
    const int rh = static_cast<int>(k0_h.numel() / 2);
    const int rw = static_cast<int>(k0_w.numel() / 2);
    const int64_t n_cand = cand_idx.numel();

    auto lam3_out = at::empty({n_cand}, vol.options());
    auto sheet_out = at::empty({n_cand}, vol.options());
    auto gproj_out = at::empty({n_cand}, vol.options());
    if (n_cand <= 0 || vol.numel() <= 0) {
        return std::make_tuple(lam3_out, sheet_out, gproj_out);
    }

    auto tmp1 = at::empty_like(vol);
    auto smt = at::empty_like(vol);

    const float inv_s0 = 1.0f / static_cast<float>(s0_d);
    const float inv_s1 = 1.0f / static_cast<float>(s1_d);
    const float inv_s2 = 1.0f / static_cast<float>(s2_d);
    const int64_t plane = static_cast<int64_t>(nh) * nw;

    const float* __restrict__ idt = inv_dt.data_ptr<float>();
    const bool is_identity =
        std::fabs(idt[0] - 1.0f) < 1e-5f && std::fabs(idt[1]) < 1e-5f && std::fabs(idt[2]) < 1e-5f &&
        std::fabs(idt[3]) < 1e-5f && std::fabs(idt[4] - 1.0f) < 1e-5f && std::fabs(idt[5]) < 1e-5f &&
        std::fabs(idt[6]) < 1e-5f && std::fabs(idt[7]) < 1e-5f && std::fabs(idt[8] - 1.0f) < 1e-5f;

    const int64_t* __restrict__ cidx_p = cand_idx.data_ptr<int64_t>();
    float* __restrict__ l3_p = lam3_out.data_ptr<float>();
    float* __restrict__ sh_p = sheet_out.data_ptr<float>();
    float* __restrict__ gp_p = gproj_out.data_ptr<float>();

    pybind11::gil_scoped_release no_gil;

    // 3-pass zero-transpose symmetric 1D Gaussian smoothing -> smt
    conv1d_sym_single_3d_cpu(vol.data_ptr<float>(), k0_w.data_ptr<float>(), smt.data_ptr<float>(), nd, nh, nw, rw, 2);
    conv1d_sym_single_3d_cpu(smt.data_ptr<float>(), k0_h.data_ptr<float>(), tmp1.data_ptr<float>(), nd, nh, nw, rh, 1);
    conv1d_sym_single_3d_cpu(tmp1.data_ptr<float>(), k0_d.data_ptr<float>(), smt.data_ptr<float>(), nd, nh, nw, rd, 0);

    const float* __restrict__ s = smt.data_ptr<float>();

    at::parallel_for(0, n_cand, 512, [&](int64_t b, int64_t e) {
        for (int64_t m = b; m < e; ++m) {
            const int64_t lin = cidx_p[m];
            const int iw = static_cast<int>(lin % nw);
            const int64_t t1 = lin / nw;
            const int ih = static_cast<int>(t1 % nh);
            const int id = static_cast<int>(t1 / nh);

            float gx = fd1_axis0_cpu(s, id, ih, iw, nd, nw, plane, inv_s0);
            float gy = fd1_axis1_cpu(s, id, ih, iw, nh, nw, plane, inv_s1);
            float gz = fd1_axis2_cpu(s, id, ih, iw, nw, plane, inv_s2);

            // Second derivatives matching composed torch.gradient(torch.gradient(smt))
            auto gx_at = [&](int d_i, int h_i, int w_i) { return fd1_axis0_cpu(s, d_i, h_i, w_i, nd, nw, plane, inv_s0); };
            auto gy_at = [&](int d_i, int h_i, int w_i) { return fd1_axis1_cpu(s, d_i, h_i, w_i, nh, nw, plane, inv_s1); };
            auto gz_at = [&](int d_i, int h_i, int w_i) { return fd1_axis2_cpu(s, d_i, h_i, w_i, nw, plane, inv_s2); };

            float h00 = 0.0f, h01 = 0.0f, h02 = 0.0f, h11 = 0.0f, h12 = 0.0f, h22 = 0.0f;
            if (nd > 1) {
                if (id == 0) h00 = (gx_at(1, ih, iw) - gx) * inv_s0;
                else if (id == nd - 1) h00 = (gx - gx_at(nd - 2, ih, iw)) * inv_s0;
                else h00 = (gx_at(id + 1, ih, iw) - gx_at(id - 1, ih, iw)) * (0.5f * inv_s0);
            }
            if (nh > 1) {
                if (ih == 0) {
                    h01 = (gx_at(id, 1, iw) - gx) * inv_s1;
                    h11 = (gy_at(id, 1, iw) - gy) * inv_s1;
                } else if (ih == nh - 1) {
                    h01 = (gx - gx_at(id, nh - 2, iw)) * inv_s1;
                    h11 = (gy - gy_at(id, nh - 2, iw)) * inv_s1;
                } else {
                    h01 = (gx_at(id, ih + 1, iw) - gx_at(id, ih - 1, iw)) * (0.5f * inv_s1);
                    h11 = (gy_at(id, ih + 1, iw) - gy_at(id, ih - 1, iw)) * (0.5f * inv_s1);
                }
            }
            if (nw > 1) {
                if (iw == 0) {
                    h02 = (gx_at(id, ih, 1) - gx) * inv_s2;
                    h12 = (gy_at(id, ih, 1) - gy) * inv_s2;
                    h22 = (gz_at(id, ih, 1) - gz) * inv_s2;
                } else if (iw == nw - 1) {
                    h02 = (gx - gx_at(id, ih, nw - 2)) * inv_s2;
                    h12 = (gy - gy_at(id, ih, nw - 2)) * inv_s2;
                    h22 = (gz - gz_at(id, ih, nw - 2)) * inv_s2;
                } else {
                    h02 = (gx_at(id, ih, iw + 1) - gx_at(id, ih, iw - 1)) * (0.5f * inv_s2);
                    h12 = (gy_at(id, ih, iw + 1) - gy_at(id, ih, iw - 1)) * (0.5f * inv_s2);
                    h22 = (gz_at(id, ih, iw + 1) - gz_at(id, ih, iw - 1)) * (0.5f * inv_s2);
                }
            }

            if (!is_identity) {
                const float ng0 = idt[0] * gx + idt[1] * gy + idt[2] * gz;
                const float ng1 = idt[3] * gx + idt[4] * gy + idt[5] * gz;
                const float ng2 = idt[6] * gx + idt[7] * gy + idt[8] * gz;
                gx = ng0; gy = ng1; gz = ng2;

                float hm[3][3] = {{h00, h01, h02}, {h01, h11, h12}, {h02, h12, h22}};
                float th[3][3];
                for (int a = 0; a < 3; ++a) {
                    for (int c = 0; c < 3; ++c) {
                        th[a][c] = idt[3 * a] * hm[0][c] + idt[3 * a + 1] * hm[1][c] + idt[3 * a + 2] * hm[2][c];
                    }
                }
                float nhm[3][3];
                for (int a = 0; a < 3; ++a) {
                    for (int d = a; d < 3; ++d) {
                        nhm[a][d] = th[a][0] * idt[3 * d] + th[a][1] * idt[3 * d + 1] + th[a][2] * idt[3 * d + 2];
                    }
                }
                h00 = nhm[0][0]; h01 = nhm[0][1]; h02 = nhm[0][2];
                h11 = nhm[1][1]; h12 = nhm[1][2]; h22 = nhm[2][2];
            }

            float lam2 = 0.0f, lam3 = 0.0f, e3x = 0.0f, e3y = 0.0f, e3z = 1.0f;
            sym_eigen_3x3_cpu(h00, h01, h02, h11, h12, h22, lam2, lam3, e3x, e3y, e3z);

            const float g_mag = std::max(std::sqrt(gx * gx + gy * gy + gz * gz), 1e-6f);
            const float g_proj = std::fabs(gx * e3x + gy * e3y + gz * e3z) / g_mag;
            const float denom_s = std::max(0.55f * lam3, 1e-5f);
            const float ratio = lam2 / denom_s;
            const float sheet = lam3 * std::exp(-0.5f * ratio * ratio);

            l3_p[m] = lam3;
            sh_p[m] = sheet;
            gp_p[m] = g_proj;
        }
    });

    return std::make_tuple(lam3_out, sheet_out, gproj_out);
}

}  // namespace antstorch
