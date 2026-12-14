#include "bessel_cephes.h"
#include "ops.h"

#include <ATen/Parallel.h>
#include <ATen/ops/abs.h>
#include <ATen/ops/amax.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/zeros.h>
#include <torch/csrc/utils/pybind.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace antstorch {

namespace {

inline int64_t atomic_fetch_add_i64(int64_t* ptr, int64_t val) {
#if defined(_MSC_VER)
    return _InterlockedExchangeAdd64(reinterpret_cast<volatile __int64*>(ptr), val);
#else
    return __atomic_fetch_add(ptr, val, __ATOMIC_RELAXED);
#endif
}

}  // namespace

// ============================================================================
// 5A. SyN Digital Diffeomorphism Kernels (CPU)
// ============================================================================

void fused_deterministic_scatter_add_f32_cpu(
    at::Tensor dst_2d,
    at::Tensor idx_1d_in,
    at::Tensor src_2d_in,
    bool add_into_dst) {
    TORCH_CHECK(dst_2d.is_contiguous() && dst_2d.scalar_type() == at::kFloat, "dst_2d must be contiguous float32");
    auto src_2d = src_2d_in.contiguous();
    auto idx_1d = (idx_1d_in.scalar_type() == at::kLong)
                      ? idx_1d_in.contiguous()
                      : idx_1d_in.to(at::kLong).contiguous();

    const int64_t k_rows = dst_2d.size(0);
    const int64_t c_dim = dst_2d.size(1);
    const int64_t n_items = idx_1d.numel();
    if (!add_into_dst) {
        dst_2d.zero_();
    }
    if (n_items <= 0 || k_rows <= 0 || c_dim <= 0) return;

    const float max_abs = src_2d.abs().amax().item<float>();
    if (!(max_abs > 0.0f) || !std::isfinite(max_abs)) return;

    const int exp_m = std::ilogb(max_abs);
    const double scale = std::ldexp(1.0, 31 - exp_m);
    const double inv_scale = std::ldexp(1.0, exp_m - 31);

    std::vector<int64_t> acc_q64(static_cast<size_t>(k_rows * c_dim), 0);
    int64_t* __restrict__ acc_p = acc_q64.data();
    const int64_t* __restrict__ idx_p = idx_1d.data_ptr<int64_t>();
    const float* __restrict__ src_p = src_2d.data_ptr<float>();
    float* __restrict__ dst_p = dst_2d.data_ptr<float>();

    pybind11::gil_scoped_release no_gil;
    at::parallel_for(0, n_items, 4096, [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i) {
            const int64_t row = idx_p[i];
            if (row < 0 || row >= k_rows) continue;
            int64_t* __restrict__ arow = acc_p + row * c_dim;
            const float* __restrict__ srow = src_p + i * c_dim;
            for (int64_t c = 0; c < c_dim; ++c) {
                const int64_t qv = static_cast<int64_t>(std::llrint(static_cast<double>(srow[c]) * scale));
                if (qv != 0) atomic_fetch_add_i64(&arow[c], qv);
            }
        }
    });

    const int64_t total_out = k_rows * c_dim;
    at::parallel_for(0, total_out, 8192, [&](int64_t b, int64_t e) {
        for (int64_t k = b; k < e; ++k) {
            const int64_t qsum = acc_p[k];
            if (qsum != 0) {
                dst_p[k] += static_cast<float>(static_cast<double>(qsum) * inv_scale);
            }
        }
    });
}

at::Tensor fused_jacobian_det_3d_cpu(
    at::Tensor u_t,
    double hz_d,
    double hy_d,
    double hx_d,
    at::Tensor d_rev_inv_t) {
    auto u = u_t.contiguous();
    auto d_inv = d_rev_inv_t.to(at::kCPU, at::kFloat).contiguous();

    const int64_t batch = u.size(0);
    const int nz = static_cast<int>(u.size(1));
    const int ny = static_cast<int>(u.size(2));
    const int nx = static_cast<int>(u.size(3));
    auto out = at::empty({batch, nz, ny, nx}, u.options());
    if (out.numel() <= 0) return out;

    const float inv_hz = 1.0f / static_cast<float>(hz_d);
    const float inv_hy = 1.0f / static_cast<float>(hy_d);
    const float inv_hx = 1.0f / static_cast<float>(hx_d);

    const float* __restrict__ up = u.data_ptr<float>();
    const float* __restrict__ dm = d_inv.data_ptr<float>();
    float* __restrict__ op = out.data_ptr<float>();
    const float d00 = dm[0], d01 = dm[1], d02 = dm[2];
    const float d10 = dm[3], d11 = dm[4], d12 = dm[5];
    const float d20 = dm[6], d21 = dm[7], d22 = dm[8];

    const int64_t row_s = static_cast<int64_t>(nx) * 3;
    const int64_t plane_s = static_cast<int64_t>(ny) * row_s;
    const int64_t vol_s = static_cast<int64_t>(nz) * plane_s;
    const int64_t n_rows = batch * nz * ny;
    const int64_t grain = std::max<int64_t>(1, 2048 / std::max<int>(1, nx));

    pybind11::gil_scoped_release no_gil;
    at::parallel_for(0, n_rows, grain, [&](int64_t rb, int64_t re) {
        for (int64_t row = rb; row < re; ++row) {
            const int iy = static_cast<int>(row % ny);
            const int64_t tmp = row / ny;
            const int iz = static_cast<int>(tmp % nz);
            const int64_t b = tmp / nz;

            const float* __restrict__ ub = up + b * vol_s;
            float* __restrict__ orow = op + row * nx;

            const int zm = std::max(0, iz - 1), zp = std::min(nz - 1, iz + 1);
            const float sz = (nz <= 1) ? 0.0f : ((iz == 0 || iz == nz - 1) ? inv_hz : (0.5f * inv_hz));
            const int ym = std::max(0, iy - 1), yp = std::min(ny - 1, iy + 1);
            const float sy = (ny <= 1) ? 0.0f : ((iy == 0 || iy == ny - 1) ? inv_hy : (0.5f * inv_hy));

            const int64_t z_off = static_cast<int64_t>(iz) * plane_s;
            const int64_t zm_off = static_cast<int64_t>(zm) * plane_s + static_cast<int64_t>(iy) * row_s;
            const int64_t zp_off = static_cast<int64_t>(zp) * plane_s + static_cast<int64_t>(iy) * row_s;
            const int64_t ym_off = z_off + static_cast<int64_t>(ym) * row_s;
            const int64_t yp_off = z_off + static_cast<int64_t>(yp) * row_s;
            const int64_t cur_off = z_off + static_cast<int64_t>(iy) * row_s;

            for (int ix = 0; ix < nx; ++ix) {
                const int xm = std::max(0, ix - 1), xp = std::min(nx - 1, ix + 1);
                const float sx = (nx <= 1) ? 0.0f : ((ix == 0 || ix == nx - 1) ? inv_hx : (0.5f * inv_hx));
                const int64_t c3 = static_cast<int64_t>(ix) * 3;
                const int64_t xm3 = static_cast<int64_t>(xm) * 3;
                const int64_t xp3 = static_cast<int64_t>(xp) * 3;

                const float g00 = (ub[zp_off + c3] - ub[zm_off + c3]) * sz;
                const float g10 = (ub[zp_off + c3 + 1] - ub[zm_off + c3 + 1]) * sz;
                const float g20 = (ub[zp_off + c3 + 2] - ub[zm_off + c3 + 2]) * sz;

                const float g01 = (ub[yp_off + c3] - ub[ym_off + c3]) * sy;
                const float g11 = (ub[yp_off + c3 + 1] - ub[ym_off + c3 + 1]) * sy;
                const float g21 = (ub[yp_off + c3 + 2] - ub[ym_off + c3 + 2]) * sy;

                const float g02 = (ub[cur_off + xp3] - ub[cur_off + xm3]) * sx;
                const float g12 = (ub[cur_off + xp3 + 1] - ub[cur_off + xm3 + 1]) * sx;
                const float g22 = (ub[cur_off + xp3 + 2] - ub[cur_off + xm3 + 2]) * sx;

                const float f00 = 1.0f + g00 * d00 + g01 * d10 + g02 * d20;
                const float f01 = g00 * d01 + g01 * d11 + g02 * d21;
                const float f02 = g00 * d02 + g01 * d12 + g02 * d22;

                const float f10 = g10 * d00 + g11 * d10 + g12 * d20;
                const float f11 = 1.0f + g10 * d01 + g11 * d11 + g12 * d21;
                const float f12 = g10 * d02 + g11 * d12 + g12 * d22;

                const float f20 = g20 * d00 + g21 * d10 + g22 * d20;
                const float f21 = g20 * d01 + g21 * d11 + g22 * d21;
                const float f22 = 1.0f + g20 * d02 + g21 * d12 + g22 * d22;

                orow[ix] = f00 * (f11 * f22 - f12 * f21)
                         - f01 * (f10 * f22 - f12 * f20)
                         + f02 * (f10 * f21 - f11 * f20);
            }
        }
    });
    return out;
}

at::Tensor fused_dual_fd_jacobian_min_3d_cpu(
    at::Tensor u_fd_t,
    double hz_d,
    double hy_d,
    double hx_d,
    at::Tensor d_rev_t_in,
    double s_d_in,
    bool include_4th) {
    auto u = u_fd_t.contiguous();
    auto dt = d_rev_t_in.to(at::kCPU, at::kFloat).contiguous();

    const int64_t batch = u.size(0);
    const int nz = static_cast<int>(u.size(1));
    const int ny = static_cast<int>(u.size(2));
    const int nx = static_cast<int>(u.size(3));
    auto out = at::empty({batch, nz, ny, nx}, u.options());
    if (out.numel() <= 0) return out;

    const float hz = static_cast<float>(hz_d);
    const float hy = static_cast<float>(hy_d);
    const float hx = static_cast<float>(hx_d);
    const float inv_12hz = 1.0f / std::max(12.0f * hz, 1e-12f);
    const float inv_12hy = 1.0f / std::max(12.0f * hy, 1e-12f);
    const float inv_12hx = 1.0f / std::max(12.0f * hx, 1e-12f);
    const float s_d = static_cast<float>(s_d_in);

    const float* __restrict__ up = u.data_ptr<float>();
    const float* __restrict__ dm = dt.data_ptr<float>();
    float* __restrict__ op = out.data_ptr<float>();

    const int64_t row_s = static_cast<int64_t>(nx) * 3;
    const int64_t plane_s = static_cast<int64_t>(ny) * row_s;
    const int64_t vol_s = static_cast<int64_t>(nz) * plane_s;
    const int64_t n_rows = batch * nz * ny;
    const int64_t grain = std::max<int64_t>(1, 2048 / std::max<int>(1, nx));

    auto det3_rows = [](const float* r0, const float* r1, const float* r2, float scale) -> float {
        const float cx = r1[1] * r2[2] - r1[2] * r2[1];
        const float cy = r1[2] * r2[0] - r1[0] * r2[2];
        const float cz = r1[0] * r2[1] - r1[1] * r2[0];
        return scale * (r0[0] * cx + r0[1] * cy + r0[2] * cz);
    };

    pybind11::gil_scoped_release no_gil;
    at::parallel_for(0, n_rows, grain, [&](int64_t rb, int64_t re) {
        for (int64_t row = rb; row < re; ++row) {
            const int iy = static_cast<int>(row % ny);
            const int64_t tmp = row / ny;
            const int iz = static_cast<int>(tmp % nz);
            const int64_t b = tmp / nz;

            const float* __restrict__ ub = up + b * vol_s;
            float* __restrict__ orow = op + row * nx;

            const int zm1 = std::max(0, iz - 1), zp1 = std::min(nz - 1, iz + 1);
            const int zm2 = std::max(0, iz - 2), zp2 = std::min(nz - 1, iz + 2);
            const float inv_sz2 = (nz <= 1) ? 0.0f : (1.0f / std::max(static_cast<float>(zp1 - zm1) * hz, 1e-12f));

            const int ym1 = std::max(0, iy - 1), yp1 = std::min(ny - 1, iy + 1);
            const int ym2 = std::max(0, iy - 2), yp2 = std::min(ny - 1, iy + 2);
            const float inv_sy2 = (ny <= 1) ? 0.0f : (1.0f / std::max(static_cast<float>(yp1 - ym1) * hy, 1e-12f));

            const int64_t y_cur = static_cast<int64_t>(iy) * row_s;
            const int64_t z_cur = static_cast<int64_t>(iz) * plane_s;

            for (int ix = 0; ix < nx; ++ix) {
                const int xm1 = std::max(0, ix - 1), xp1 = std::min(nx - 1, ix + 1);
                const float inv_sx2 = (nx <= 1) ? 0.0f : (1.0f / std::max(static_cast<float>(xp1 - xm1) * hx, 1e-12f));
                const int64_t c3 = static_cast<int64_t>(ix) * 3;

                float r2_0[3], r2_1[3], r2_2[3];
                const float* uz_m1 = ub + static_cast<int64_t>(zm1) * plane_s + y_cur + c3;
                const float* uz_p1 = ub + static_cast<int64_t>(zp1) * plane_s + y_cur + c3;
                const float* uy_m1 = ub + z_cur + static_cast<int64_t>(ym1) * row_s + c3;
                const float* uy_p1 = ub + z_cur + static_cast<int64_t>(yp1) * row_s + c3;
                const float* ux_m1 = ub + z_cur + y_cur + static_cast<int64_t>(xm1) * 3;
                const float* ux_p1 = ub + z_cur + y_cur + static_cast<int64_t>(xp1) * 3;

                for (int c = 0; c < 3; ++c) {
                    r2_0[c] = dm[c] + ((nz <= 1) ? 0.0f : (uz_p1[c] - uz_m1[c]) * inv_sz2);
                    r2_1[c] = dm[3 + c] + ((ny <= 1) ? 0.0f : (uy_p1[c] - uy_m1[c]) * inv_sy2);
                    r2_2[c] = dm[6 + c] + ((nx <= 1) ? 0.0f : (ux_p1[c] - ux_m1[c]) * inv_sx2);
                }
                const float det2 = det3_rows(r2_0, r2_1, r2_2, s_d);
                if (!include_4th) {
                    orow[ix] = det2;
                    continue;
                }

                const int xm2 = std::max(0, ix - 2), xp2 = std::min(nx - 1, ix + 2);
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
                const float det4 = det3_rows(r4_0, r4_1, r4_2, s_d);
                orow[ix] = std::min(det2, det4);
            }
        }
    });
    return out;
}

at::Tensor fused_vec3_affine_3d_cpu(
    at::Tensor x_t,
    at::Tensor m_mat_t,
    at::Tensor bias_opt_t,
    at::Tensor add_base_opt_t,
    bool subtract_x,
    bool base_bcast) {
    auto x = x_t.contiguous();
    auto m_mat = m_mat_t.to(at::kCPU, at::kFloat).contiguous();
    auto out = at::empty_like(x);
    const int64_t n_total = x.numel() / 3;
    if (n_total <= 0) return out;

    const bool has_bias = bias_opt_t.defined() && bias_opt_t.numel() == 3;
    auto bias_cpu = has_bias ? bias_opt_t.to(at::kCPU, at::kFloat).reshape({3}).contiguous() : at::Tensor();
    const bool has_base = add_base_opt_t.defined() && add_base_opt_t.numel() > 0;
    auto base_c = has_base ? add_base_opt_t.contiguous() : at::Tensor();

    const int64_t b_sz = (has_base && base_bcast) ? x.size(0) : 1;
    const int64_t n_vox = n_total / std::max<int64_t>(1, b_sz);

    const float* __restrict__ xp = x.data_ptr<float>();
    const float* __restrict__ mp = m_mat.data_ptr<float>();
    const float* __restrict__ bp = has_base ? base_c.data_ptr<float>() : nullptr;
    float* __restrict__ op = out.data_ptr<float>();

    const float m00 = mp[0], m01 = mp[1], m02 = mp[2];
    const float m10 = mp[3], m11 = mp[4], m12 = mp[5];
    const float m20 = mp[6], m21 = mp[7], m22 = mp[8];
    const float b0 = has_bias ? bias_cpu.data_ptr<float>()[0] : 0.0f;
    const float b1 = has_bias ? bias_cpu.data_ptr<float>()[1] : 0.0f;
    const float b2 = has_bias ? bias_cpu.data_ptr<float>()[2] : 0.0f;
    const float sign = subtract_x ? -1.0f : 1.0f;

    pybind11::gil_scoped_release no_gil;
    at::parallel_for(0, n_total, 8192, [&](int64_t s, int64_t e) {
        for (int64_t i = s; i < e; ++i) {
            float v0 = sign * xp[3 * i];
            float v1 = sign * xp[3 * i + 1];
            float v2 = sign * xp[3 * i + 2];
            if (bp != nullptr) {
                const int64_t bi = base_bcast ? (i % n_vox) : i;
                v0 += bp[3 * bi];
                v1 += bp[3 * bi + 1];
                v2 += bp[3 * bi + 2];
            }
            op[3 * i] = v0 * m00 + v1 * m10 + v2 * m20 + b0;
            op[3 * i + 1] = v0 * m01 + v1 * m11 + v2 * m21 + b1;
            op[3 * i + 2] = v0 * m02 + v1 * m12 + v2 * m22 + b2;
        }
    });
    return out;
}

// ============================================================================
// 5B. N4 200-Bin Linear-Interp Histogram Sharpening (CPU, 0.0 thread variance)
// ============================================================================

at::Tensor n4_histogram_accumulate_cpu(
    at::Tensor log_image_t,
    at::Tensor included_u8_t,
    at::Tensor minimum_t,
    at::Tensor slope_t,
    int64_t bins_i) {
    auto log_img = log_image_t.to(at::kFloat).contiguous();
    auto inc_u8 = (included_u8_t.scalar_type() == at::kByte)
                      ? included_u8_t.contiguous()
                      : included_u8_t.to(at::kByte).contiguous();
    const int64_t bc = log_img.size(0) * log_img.size(1);
    const int64_t n_vox = log_img.numel() / std::max<int64_t>(1, bc);
    const int bins = static_cast<int>(bins_i);

    auto min_c = minimum_t.to(at::kFloat).reshape({bc}).contiguous();
    auto slp_c = slope_t.to(at::kFloat).reshape({bc}).contiguous();
    auto hist = at::zeros({bc, bins}, log_image_t.options().dtype(at::kFloat));
    if (bc <= 0 || n_vox <= 0 || bins <= 1) return hist;

    const float* __restrict__ lp = log_img.data_ptr<float>();
    const uint8_t* __restrict__ ip = inc_u8.data_ptr<uint8_t>();
    const float* __restrict__ min_p = min_c.data_ptr<float>();
    const float* __restrict__ slp_p = slp_c.data_ptr<float>();
    float* __restrict__ hp = hist.data_ptr<float>();

    const int64_t n_chunks = std::min<int64_t>(64, std::max<int64_t>(1, (n_vox + 4095) / 4096));
    const int64_t chunk_sz = (n_vox + n_chunks - 1) / n_chunks;
    std::vector<double> partial(static_cast<size_t>(bc * n_chunks * bins), 0.0);

    pybind11::gil_scoped_release no_gil;
    at::parallel_for(0, bc * n_chunks, 1, [&](int64_t tb, int64_t te) {
        const float hi_clamp = static_cast<float>(bins - 1);
        for (int64_t task = tb; task < te; ++task) {
            const int64_t c_idx = task / n_chunks;
            const int64_t chk = task % n_chunks;
            const int64_t v0 = chk * chunk_sz;
            const int64_t v1 = std::min(n_vox, v0 + chunk_sz);
            if (v0 >= v1) continue;

            double* __restrict__ lh = partial.data() + task * bins;
            const float* __restrict__ lrow = lp + c_idx * n_vox;
            const uint8_t* __restrict__ irow = ip + c_idx * n_vox;
            const float mn = min_p[c_idx];
            const float slp = slp_p[c_idx];

            for (int64_t v = v0; v < v1; ++v) {
                if (irow[v] == 0) continue;
                float cont = (lrow[v] - mn) / slp;
                cont = cont < 0.0f ? 0.0f : (cont > hi_clamp ? hi_clamp : cont);
                int lo = static_cast<int>(std::floor(cont));
                float frac = cont - static_cast<float>(lo);
                int hi = (lo + 1 < bins) ? (lo + 1) : (bins - 1);
                lh[lo] += static_cast<double>(1.0f - frac);
                lh[hi] += static_cast<double>(frac);
            }
        }
    });

    for (int64_t c_idx = 0; c_idx < bc; ++c_idx) {
        for (int b = 0; b < bins; ++b) {
            double acc = 0.0;
            for (int64_t chk = 0; chk < n_chunks; ++chk) {
                acc += partial[static_cast<size_t>((c_idx * n_chunks + chk) * bins + b)];
            }
            hp[c_idx * bins + b] = static_cast<float>(acc);
        }
    }
    return hist;
}

at::Tensor n4_histogram_lookup_cpu(
    at::Tensor log_image_t,
    at::Tensor included_u8_t,
    at::Tensor minimum_t,
    at::Tensor slope_t,
    at::Tensor hist_range_t,
    at::Tensor mapping_t,
    int64_t bins_i,
    double eps_d) {
    auto log_img = log_image_t.to(at::kFloat).contiguous();
    auto inc_u8 = (included_u8_t.scalar_type() == at::kByte)
                      ? included_u8_t.contiguous()
                      : included_u8_t.to(at::kByte).contiguous();
    const int64_t bc = log_img.size(0) * log_img.size(1);
    const int64_t n_vox = log_img.numel() / std::max<int64_t>(1, bc);
    const int bins = static_cast<int>(bins_i);
    const float eps = static_cast<float>(eps_d);

    auto min_c = minimum_t.to(at::kFloat).reshape({bc}).contiguous();
    auto slp_c = slope_t.to(at::kFloat).reshape({bc}).contiguous();
    auto rng_c = hist_range_t.to(at::kFloat).reshape({bc}).contiguous();
    auto map_c = mapping_t.to(at::kFloat).reshape({bc, bins}).contiguous();
    auto out = at::empty_like(log_img);
    if (bc <= 0 || n_vox <= 0) return out;

    const float* __restrict__ lp = log_img.data_ptr<float>();
    const uint8_t* __restrict__ ip = inc_u8.data_ptr<uint8_t>();
    const float* __restrict__ min_p = min_c.data_ptr<float>();
    const float* __restrict__ slp_p = slp_c.data_ptr<float>();
    const float* __restrict__ rng_p = rng_c.data_ptr<float>();
    const float* __restrict__ map_p = map_c.data_ptr<float>();
    float* __restrict__ op = out.data_ptr<float>();

    pybind11::gil_scoped_release no_gil;
    at::parallel_for(0, bc * n_vox, 8192, [&](int64_t b, int64_t e) {
        const float hi_clamp = static_cast<float>(bins - 1);
        for (int64_t idx = b; idx < e; ++idx) {
            if (ip[idx] == 0) {
                op[idx] = 0.0f;
                continue;
            }
            const int64_t c_idx = idx / n_vox;
            if (rng_p[c_idx] <= eps) {
                op[idx] = lp[idx];
                continue;
            }
            float cont = (lp[idx] - min_p[c_idx]) / slp_p[c_idx];
            cont = cont < 0.0f ? 0.0f : (cont > hi_clamp ? hi_clamp : cont);
            const int lo = static_cast<int>(std::floor(cont));
            const float frac = cont - static_cast<float>(lo);
            const int hi = (lo + 1 < bins) ? (lo + 1) : (bins - 1);
            const float* __restrict__ mrow = map_p + c_idx * bins;
            const float m_lo = mrow[lo];
            op[idx] = m_lo + (mrow[hi] - m_lo) * frac;
        }
    });
    return out;
}

// ============================================================================
// 5C. 64-Tap Cubic B-Spline Synthesis, Adjoint & Dense/Scattered Fit (CPU)
// ============================================================================

at::Tensor bspline_synthesize_3d_cpu(
    at::Tensor coefficients_t,
    at::Tensor idx_z_t, at::Tensor w_z_t,
    at::Tensor idx_y_t, at::Tensor w_y_t,
    at::Tensor idx_x_t, at::Tensor w_x_t,
    bool stationary_boundary) {
    auto coeff = coefficients_t.to(at::kFloat).contiguous();
    auto idx_z = idx_z_t.to(at::kInt).contiguous();
    auto w_z = w_z_t.to(at::kFloat).contiguous();
    auto idx_y = idx_y_t.to(at::kInt).contiguous();
    auto w_y = w_y_t.to(at::kFloat).contiguous();
    auto idx_x = idx_x_t.to(at::kInt).contiguous();
    auto w_x = w_x_t.to(at::kFloat).contiguous();

    const int64_t n_batch = coeff.size(0);
    const int64_t n_chan = coeff.size(1);
    const int64_t kz = coeff.size(2);
    const int64_t ky = coeff.size(3);
    const int64_t kx = coeff.size(4);
    const int dz = static_cast<int>(idx_z.size(0));
    const int dy = static_cast<int>(idx_y.size(0));
    const int dx = static_cast<int>(idx_x.size(0));

    auto out = at::empty({n_batch, n_chan, dz, dy, dx}, coeff.options());
    const int64_t bc = n_batch * n_chan;
    const int64_t n_rows = bc * dz * dy;
    if (n_rows <= 0 || dx <= 0) return out;

    const float* __restrict__ cp = coeff.data_ptr<float>();
    const int32_t* __restrict__ iz_p = idx_z.data_ptr<int32_t>();
    const float* __restrict__ wz_p = w_z.data_ptr<float>();
    const int32_t* __restrict__ iy_p = idx_y.data_ptr<int32_t>();
    const float* __restrict__ wy_p = w_y.data_ptr<float>();
    const int32_t* __restrict__ ix_p = idx_x.data_ptr<int32_t>();
    const float* __restrict__ wx_p = w_x.data_ptr<float>();
    float* __restrict__ op = out.data_ptr<float>();

    const int64_t k_plane = ky * kx;
    const int64_t k_vol = kz * k_plane;
    const int64_t grain = std::max<int64_t>(1, 1024 / std::max<int>(1, dx));

    pybind11::gil_scoped_release no_gil;
    at::parallel_for(0, n_rows, grain, [&](int64_t rb, int64_t re) {
        for (int64_t row = rb; row < re; ++row) {
            const int iy = static_cast<int>(row % dy);
            const int64_t tmp = row / dy;
            const int iz = static_cast<int>(tmp % dz);
            const int64_t bc_i = tmp / dz;
            float* __restrict__ orow = op + row * dx;

            if (stationary_boundary && (iz == 0 || iz == dz - 1 || iy == 0 || iy == dy - 1)) {
                for (int ix = 0; ix < dx; ++ix) orow[ix] = 0.0f;
                continue;
            }

            const float* __restrict__ c_vol = cp + bc_i * k_vol;
            const int32_t kz0 = iz_p[4 * iz], kz1 = iz_p[4 * iz + 1], kz2 = iz_p[4 * iz + 2], kz3 = iz_p[4 * iz + 3];
            const float wz0 = wz_p[4 * iz], wz1 = wz_p[4 * iz + 1], wz2 = wz_p[4 * iz + 2], wz3 = wz_p[4 * iz + 3];
            const int32_t ky0 = iy_p[4 * iy], ky1 = iy_p[4 * iy + 1], ky2 = iy_p[4 * iy + 2], ky3 = iy_p[4 * iy + 3];
            const float wy0 = wy_p[4 * iy], wy1 = wy_p[4 * iy + 1], wy2 = wy_p[4 * iy + 2], wy3 = wy_p[4 * iy + 3];

            // Pre-contract Z and Y onto a 1-D line of length Kx (16 scalar combinations per (iz, iy) row!)
            //Wait: only touch the needed X indices or pre-contract 16 row pointers!
            const float* r_ptr[16];
            float r_w[16];
            const int32_t kzs[4] = {kz0, kz1, kz2, kz3};
            const float wzs[4] = {wz0, wz1, wz2, wz3};
            const int32_t kys[4] = {ky0, ky1, ky2, ky3};
            const float wys[4] = {wy0, wy1, wy2, wy3};
            for (int a = 0; a < 4; ++a) {
                for (int b = 0; b < 4; ++b) {
                    r_ptr[4 * a + b] = c_vol + static_cast<int64_t>(kzs[a]) * k_plane + static_cast<int64_t>(kys[b]) * kx;
                    r_w[4 * a + b] = wzs[a] * wys[b];
                }
            }

            for (int ix = 0; ix < dx; ++ix) {
                if (stationary_boundary && (ix == 0 || ix == dx - 1)) {
                    orow[ix] = 0.0f;
                    continue;
                }
                const int32_t i0 = ix_p[4 * ix], i1 = ix_p[4 * ix + 1], i2 = ix_p[4 * ix + 2], i3 = ix_p[4 * ix + 3];
                const float x0 = wx_p[4 * ix], x1 = wx_p[4 * ix + 1], x2 = wx_p[4 * ix + 2], x3 = wx_p[4 * ix + 3];
                float sum = 0.0f;
                for (int q = 0; q < 16; ++q) {
                    const float* __restrict__ rp = r_ptr[q];
                    sum += r_w[q] * (rp[i0] * x0 + rp[i1] * x1 + rp[i2] * x2 + rp[i3] * x3);
                }
                orow[ix] = sum;
            }
        }
    });
    return out;
}

at::Tensor bspline_synthesize_backward_3d_cpu(
    at::Tensor grad_out_t,
    int64_t kz, int64_t ky, int64_t kx,
    at::Tensor idx_z_t, at::Tensor w_z_t,
    at::Tensor idx_y_t, at::Tensor w_y_t,
    at::Tensor idx_x_t, at::Tensor w_x_t,
    bool stationary_boundary) {
    auto gout = grad_out_t.to(at::kFloat).contiguous();
    auto idx_z = idx_z_t.to(at::kInt).contiguous();
    auto w_z = w_z_t.to(at::kFloat).contiguous();
    auto idx_y = idx_y_t.to(at::kInt).contiguous();
    auto w_y = w_y_t.to(at::kFloat).contiguous();
    auto idx_x = idx_x_t.to(at::kInt).contiguous();
    auto w_x = w_x_t.to(at::kFloat).contiguous();

    const int64_t n_batch = gout.size(0);
    const int64_t n_chan = gout.size(1);
    const int dz = static_cast<int>(gout.size(2));
    const int dy = static_cast<int>(gout.size(3));
    const int dx = static_cast<int>(gout.size(4));
    const int64_t bc = n_batch * n_chan;
    const int64_t k_plane = ky * kx;
    const int64_t k_vol = kz * k_plane;

    auto gcoeff = at::zeros({n_batch, n_chan, kz, ky, kx}, gout.options());
    if (gout.numel() <= 0 || k_vol <= 0) return gcoeff;

    const float* __restrict__ gp = gout.data_ptr<float>();
    const int32_t* __restrict__ iz_p = idx_z.data_ptr<int32_t>();
    const float* __restrict__ wz_p = w_z.data_ptr<float>();
    const int32_t* __restrict__ iy_p = idx_y.data_ptr<int32_t>();
    const float* __restrict__ wy_p = w_y.data_ptr<float>();
    const int32_t* __restrict__ ix_p = idx_x.data_ptr<int32_t>();
    const float* __restrict__ wx_p = w_x.data_ptr<float>();
    float* __restrict__ gcp = gcoeff.data_ptr<float>();

    // Partition Z slices into fixed deterministic chunks (<= 16 chunks)
    const int n_zchunks = std::min(dz, 16);
    const int z_step = (dz + n_zchunks - 1) / n_zchunks;
    std::vector<double> partial(static_cast<size_t>(bc * n_zchunks * k_vol), 0.0);

    pybind11::gil_scoped_release no_gil;
    at::parallel_for(0, bc * n_zchunks, 1, [&](int64_t tb, int64_t te) {
        for (int64_t task = tb; task < te; ++task) {
            const int64_t bc_i = task / n_zchunks;
            const int zc = static_cast<int>(task % n_zchunks);
            const int z0 = zc * z_step;
            const int z1 = std::min(dz, z0 + z_step);
            if (z0 >= z1) continue;

            double* __restrict__ lacc = partial.data() + task * k_vol;
            const float* __restrict__ g_vol = gp + bc_i * static_cast<int64_t>(dz) * dy * dx;

            for (int iz = z0; iz < z1; ++iz) {
                if (stationary_boundary && (iz == 0 || iz == dz - 1)) continue;
                for (int iy = 0; iy < dy; ++iy) {
                    if (stationary_boundary && (iy == 0 || iy == dy - 1)) continue;
                    const float* __restrict__ grow = g_vol + (static_cast<int64_t>(iz) * dy + iy) * dx;
                    // Accumulate X into a local line of length kx first (reduces 64x inner scatter to 4x + 16x!)
                    std::vector<double> x_line(static_cast<size_t>(kx), 0.0);
                    const int x_lo = stationary_boundary ? 1 : 0;
                    const int x_hi = stationary_boundary ? (dx - 1) : dx;
                    for (int ix = x_lo; ix < x_hi; ++ix) {
                        const double gv = static_cast<double>(grow[ix]);
                        if (gv == 0.0) continue;
                        for (int c = 0; c < 4; ++c) {
                            x_line[static_cast<size_t>(ix_p[4 * ix + c])] += gv * static_cast<double>(wx_p[4 * ix + c]);
                        }
                    }
                    for (int a = 0; a < 4; ++a) {
                        const int64_t kz_off = static_cast<int64_t>(iz_p[4 * iz + a]) * k_plane;
                        const double wz = static_cast<double>(wz_p[4 * iz + a]);
                        for (int b = 0; b < 4; ++b) {
                            const double wzy = wz * static_cast<double>(wy_p[4 * iy + b]);
                            double* __restrict__ dst_row = lacc + kz_off + static_cast<int64_t>(iy_p[4 * iy + b]) * kx;
                            for (int64_t kxi = 0; kxi < kx; ++kxi) {
                                dst_row[kxi] += wzy * x_line[static_cast<size_t>(kxi)];
                            }
                        }
                    }
                }
            }
        }
    });

    for (int64_t bc_i = 0; bc_i < bc; ++bc_i) {
        float* __restrict__ dst = gcp + bc_i * k_vol;
        for (int64_t k = 0; k < k_vol; ++k) {
            double s = 0.0;
            for (int zc = 0; zc < n_zchunks; ++zc) {
                s += partial[static_cast<size_t>((bc_i * n_zchunks + zc) * k_vol + k)];
            }
            dst[k] = static_cast<float>(s);
        }
    }
    return gcoeff;
}

at::Tensor bspline_dense_fit_3d_cpu(
    at::Tensor values_flat_t,
    at::Tensor weight_flat_t,
    int64_t dz_i, int64_t dy_i, int64_t dx_i,
    int64_t kz, int64_t ky, int64_t kx,
    at::Tensor idx_z_t, at::Tensor w_z_t,
    at::Tensor idx_y_t, at::Tensor w_y_t,
    at::Tensor idx_x_t, at::Tensor w_x_t,
    double eps_d) {
    auto vals = values_flat_t.to(at::kFloat).contiguous();
    auto wgts = weight_flat_t.to(at::kFloat).contiguous();
    auto idx_z = idx_z_t.to(at::kInt).contiguous();
    auto w_z = w_z_t.to(at::kFloat).contiguous();
    auto idx_y = idx_y_t.to(at::kInt).contiguous();
    auto w_y = w_y_t.to(at::kFloat).contiguous();
    auto idx_x = idx_x_t.to(at::kInt).contiguous();
    auto w_x = w_x_t.to(at::kFloat).contiguous();

    const int64_t bc = vals.size(0);
    const int dz = static_cast<int>(dz_i);
    const int dy = static_cast<int>(dy_i);
    const int dx = static_cast<int>(dx_i);
    const int64_t n_pts = static_cast<int64_t>(dz) * dy * dx;
    const int64_t k_plane = ky * kx;
    const int64_t k_vol = kz * k_plane;
    const float eps = static_cast<float>(eps_d);

    auto out = at::zeros({bc, k_vol}, vals.options());
    if (bc <= 0 || n_pts <= 0 || k_vol <= 0) return out;

    const float* __restrict__ vp = vals.data_ptr<float>();
    const float* __restrict__ wp = wgts.data_ptr<float>();
    const int32_t* __restrict__ iz_p = idx_z.data_ptr<int32_t>();
    const float* __restrict__ wz_p = w_z.data_ptr<float>();
    const int32_t* __restrict__ iy_p = idx_y.data_ptr<int32_t>();
    const float* __restrict__ wy_p = w_y.data_ptr<float>();
    const int32_t* __restrict__ ix_p = idx_x.data_ptr<int32_t>();
    const float* __restrict__ wx_p = w_x.data_ptr<float>();
    float* __restrict__ op = out.data_ptr<float>();

    // Precompute 1D squared basis sums along Z, Y, X
    std::vector<float> sz2(static_cast<size_t>(dz)), sy2(static_cast<size_t>(dy)), sx2(static_cast<size_t>(dx));
    for (int i = 0; i < dz; ++i) {
        sz2[static_cast<size_t>(i)] =
            wz_p[4 * i] * wz_p[4 * i] + wz_p[4 * i + 1] * wz_p[4 * i + 1] +
            wz_p[4 * i + 2] * wz_p[4 * i + 2] + wz_p[4 * i + 3] * wz_p[4 * i + 3];
    }
    for (int i = 0; i < dy; ++i) {
        sy2[static_cast<size_t>(i)] =
            wy_p[4 * i] * wy_p[4 * i] + wy_p[4 * i + 1] * wy_p[4 * i + 1] +
            wy_p[4 * i + 2] * wy_p[4 * i + 2] + wy_p[4 * i + 3] * wy_p[4 * i + 3];
    }
    for (int i = 0; i < dx; ++i) {
        sx2[static_cast<size_t>(i)] =
            wx_p[4 * i] * wx_p[4 * i] + wx_p[4 * i + 1] * wx_p[4 * i + 1] +
            wx_p[4 * i + 2] * wx_p[4 * i + 2] + wx_p[4 * i + 3] * wx_p[4 * i + 3];
    }

    const int n_zchunks = std::min(dz, 16);
    const int z_step = (dz + n_zchunks - 1) / n_zchunks;
    std::vector<double> omega_part(static_cast<size_t>(bc * n_zchunks * k_vol), 0.0);
    std::vector<double> delta_part(static_cast<size_t>(bc * n_zchunks * k_vol), 0.0);

    pybind11::gil_scoped_release no_gil;
    at::parallel_for(0, bc * n_zchunks, 1, [&](int64_t tb, int64_t te) {
        std::vector<double> ox_line(static_cast<size_t>(kx));
        std::vector<double> dx_line(static_cast<size_t>(kx));
        for (int64_t task = tb; task < te; ++task) {
            const int64_t bc_i = task / n_zchunks;
            const int zc = static_cast<int>(task % n_zchunks);
            const int z0 = zc * z_step;
            const int z1 = std::min(dz, z0 + z_step);
            if (z0 >= z1) continue;

            double* __restrict__ l_om = omega_part.data() + task * k_vol;
            double* __restrict__ l_de = delta_part.data() + task * k_vol;
            const float* __restrict__ v_vol = vp + bc_i * n_pts;
            const float* __restrict__ w_vol = wp + bc_i * n_pts;

            for (int iz = z0; iz < z1; ++iz) {
                const float sz2_v = sz2[static_cast<size_t>(iz)];
                for (int iy = 0; iy < dy; ++iy) {
                    const float szy2 = sz2_v * sy2[static_cast<size_t>(iy)];
                    const int64_t row_off = (static_cast<int64_t>(iz) * dy + iy) * dx;
                    std::fill(ox_line.begin(), ox_line.end(), 0.0);
                    std::fill(dx_line.begin(), dx_line.end(), 0.0);

                    for (int ix = 0; ix < dx; ++ix) {
                        const float wv = w_vol[row_off + ix];
                        if (wv == 0.0f) continue;
                        const float s_tot = std::max(szy2 * sx2[static_cast<size_t>(ix)], eps);
                        const double w_d = static_cast<double>(wv);
                        const double vw_over_s = static_cast<double>(v_vol[row_off + ix] * wv / s_tot);
                        for (int c = 0; c < 4; ++c) {
                            const double bx = static_cast<double>(wx_p[4 * ix + c]);
                            const double bx2 = bx * bx;
                            const size_t kxi = static_cast<size_t>(ix_p[4 * ix + c]);
                            ox_line[kxi] += w_d * bx2;
                            dx_line[kxi] += vw_over_s * (bx2 * bx);
                        }
                    }

                    for (int a = 0; a < 4; ++a) {
                        const int64_t kz_off = static_cast<int64_t>(iz_p[4 * iz + a]) * k_plane;
                        const double bz = static_cast<double>(wz_p[4 * iz + a]);
                        const double bz2 = bz * bz;
                        const double bz3 = bz2 * bz;
                        for (int b = 0; b < 4; ++b) {
                            const double by = static_cast<double>(wy_p[4 * iy + b]);
                            const double by2 = by * by;
                            const double bzy2 = bz2 * by2;
                            const double bzy3 = bz3 * (by2 * by);
                            const int64_t dst_off = kz_off + static_cast<int64_t>(iy_p[4 * iy + b]) * kx;
                            for (int64_t kxi = 0; kxi < kx; ++kxi) {
                                l_om[dst_off + kxi] += bzy2 * ox_line[static_cast<size_t>(kxi)];
                                l_de[dst_off + kxi] += bzy3 * dx_line[static_cast<size_t>(kxi)];
                            }
                        }
                    }
                }
            }
        }
    });

    for (int64_t bc_i = 0; bc_i < bc; ++bc_i) {
        float* __restrict__ dst = op + bc_i * k_vol;
        for (int64_t k = 0; k < k_vol; ++k) {
            double om = 0.0, de = 0.0;
            for (int zc = 0; zc < n_zchunks; ++zc) {
                const size_t p_idx = static_cast<size_t>((bc_i * n_zchunks + zc) * k_vol + k);
                om += omega_part[p_idx];
                de += delta_part[p_idx];
            }
            dst[k] = (om > static_cast<double>(eps)) ? static_cast<float>(de / om) : 0.0f;
        }
    }
    return out;
}

std::tuple<at::Tensor, at::Tensor> bspline_scattered_omega_delta_3d_cpu(
    at::Tensor values_flat_t,
    at::Tensor weight_flat_t,
    at::Tensor u_x_t,
    at::Tensor u_y_t,
    at::Tensor u_z_t,
    int64_t kx_i, int64_t ky_i, int64_t kz_i,
    bool closed_x, bool closed_y, bool closed_z,
    double eps_d) {
    auto vals = values_flat_t.to(at::kFloat).contiguous();
    auto wgts = weight_flat_t.to(at::kFloat).contiguous();
    auto ux = u_x_t.to(at::kFloat).contiguous();
    auto uy = u_y_t.to(at::kFloat).contiguous();
    auto uz = u_z_t.to(at::kFloat).contiguous();

    const int64_t bc = vals.size(0);
    const int64_t n_pts = ux.numel();
    const int kx = static_cast<int>(kx_i);
    const int ky = static_cast<int>(ky_i);
    const int kz = static_cast<int>(kz_i);
    const int64_t k_plane = static_cast<int64_t>(ky) * kx;
    const int64_t k_vol = static_cast<int64_t>(kz) * k_plane;
    const float eps = static_cast<float>(eps_d);

    auto omega = at::zeros({bc, k_vol}, vals.options());
    auto delta = at::zeros({bc, k_vol}, vals.options());
    if (bc <= 0 || n_pts <= 0 || k_vol <= 0) return std::make_tuple(omega, delta);

    const float* __restrict__ vp = vals.data_ptr<float>();
    const float* __restrict__ wp = wgts.data_ptr<float>();
    const float* __restrict__ uxp = ux.data_ptr<float>();
    const float* __restrict__ uyp = uy.data_ptr<float>();
    const float* __restrict__ uzp = uz.data_ptr<float>();
    float* __restrict__ om_out = omega.data_ptr<float>();
    float* __restrict__ de_out = delta.data_ptr<float>();

    const int64_t n_chunks = std::min<int64_t>(16, std::max<int64_t>(1, (n_pts + 4095) / 4096));
    const int64_t chunk_sz = (n_pts + n_chunks - 1) / n_chunks;
    std::vector<double> om_part(static_cast<size_t>(bc * n_chunks * k_vol), 0.0);
    std::vector<double> de_part(static_cast<size_t>(bc * n_chunks * k_vol), 0.0);

    auto wrap_idx = [](int idx, int k, bool closed) -> int {
        if (!closed) return std::max(0, std::min(k - 1, idx));
        int r = idx % k;
        return r < 0 ? r + k : r;
    };

    pybind11::gil_scoped_release no_gil;
    at::parallel_for(0, n_chunks, 1, [&](int64_t cb, int64_t ce) {
        for (int64_t ci = cb; ci < ce; ++ci) {
            const int64_t p0 = ci * chunk_sz;
            const int64_t p1 = std::min(n_pts, p0 + chunk_sz);
            for (int64_t p = p0; p < p1; ++p) {
                const float cx = uxp[p], cy = uyp[p], cz = uzp[p];
                const int bx0 = static_cast<int>(std::floor(cx));
                const int by0 = static_cast<int>(std::floor(cy));
                const int bz0 = static_cast<int>(std::floor(cz));

                int ix[4], iy[4], iz[4];
                float wx[4], wy[4], wz[4];
                float sx2 = 0.0f, sy2 = 0.0f, sz2 = 0.0f;
                for (int l = 0; l < 4; ++l) {
                    ix[l] = wrap_idx(bx0 + l, kx, closed_x);
                    iy[l] = wrap_idx(by0 + l, ky, closed_y);
                    iz[l] = wrap_idx(bz0 + l, kz, closed_z);
                    wx[l] = cubic_bspline_basis_f32(cx - static_cast<float>(bx0 + l) + 1.0f);
                    wy[l] = cubic_bspline_basis_f32(cy - static_cast<float>(by0 + l) + 1.0f);
                    wz[l] = cubic_bspline_basis_f32(cz - static_cast<float>(bz0 + l) + 1.0f);
                    sx2 += wx[l] * wx[l];
                    sy2 += wy[l] * wy[l];
                    sz2 += wz[l] * wz[l];
                }
                const float s_tot = std::max(sx2 * sy2 * sz2, eps);

                for (int64_t bc_i = 0; bc_i < bc; ++bc_i) {
                    const float wv = wp[bc_i * n_pts + p];
                    if (wv == 0.0f) continue;
                    const double wd = static_cast<double>(wv);
                    const double vws = static_cast<double>(vp[bc_i * n_pts + p] * wv / s_tot);
                    double* __restrict__ lom = om_part.data() + (bc_i * n_chunks + ci) * k_vol;
                    double* __restrict__ lde = de_part.data() + (bc_i * n_chunks + ci) * k_vol;

                    for (int a = 0; a < 4; ++a) {
                        const int64_t z_off = static_cast<int64_t>(iz[a]) * k_plane;
                        const double bz = static_cast<double>(wz[a]);
                        for (int b = 0; b < 4; ++b) {
                            const int64_t yz_off = z_off + static_cast<int64_t>(iy[b]) * kx;
                            const double bzy = bz * static_cast<double>(wy[b]);
                            for (int g = 0; g < 4; ++g) {
                                const double b_val = bzy * static_cast<double>(wx[g]);
                                const double b2 = b_val * b_val;
                                const int64_t k_idx = yz_off + ix[g];
                                lom[k_idx] += wd * b2;
                                lde[k_idx] += vws * (b2 * b_val);
                            }
                        }
                    }
                }
            }
        }
    });

    for (int64_t bc_i = 0; bc_i < bc; ++bc_i) {
        for (int64_t k = 0; k < k_vol; ++k) {
            double om = 0.0, de = 0.0;
            for (int64_t ci = 0; ci < n_chunks; ++ci) {
                const size_t idx = static_cast<size_t>((bc_i * n_chunks + ci) * k_vol + k);
                om += om_part[idx];
                de += de_part[idx];
            }
            om_out[bc_i * k_vol + k] = static_cast<float>(om);
            de_out[bc_i * k_vol + k] = static_cast<float>(de);
        }
    }
    return std::make_tuple(omega, delta);
}

at::Tensor bspline_eval_points_3d_cpu(
    at::Tensor coefficients_t,
    at::Tensor u_x_t,
    at::Tensor u_y_t,
    at::Tensor u_z_t,
    bool closed_x,
    bool closed_y,
    bool closed_z) {
    auto coeff = coefficients_t.to(at::kFloat).contiguous();
    auto ux = u_x_t.to(at::kFloat).contiguous();
    auto uy = u_y_t.to(at::kFloat).contiguous();
    auto uz = u_z_t.to(at::kFloat).contiguous();

    const int64_t n_batch = coeff.size(0);
    const int64_t n_chan = coeff.size(1);
    const int kz = static_cast<int>(coeff.size(2));
    const int ky = static_cast<int>(coeff.size(3));
    const int kx = static_cast<int>(coeff.size(4));
    const int64_t bc = n_batch * n_chan;
    const int64_t n_pts = ux.numel();
    const int64_t k_plane = static_cast<int64_t>(ky) * kx;
    const int64_t k_vol = static_cast<int64_t>(kz) * k_plane;

    auto out = at::empty({n_batch, n_chan, n_pts}, coeff.options());
    if (bc <= 0 || n_pts <= 0) return out;

    const float* __restrict__ cp = coeff.data_ptr<float>();
    const float* __restrict__ uxp = ux.data_ptr<float>();
    const float* __restrict__ uyp = uy.data_ptr<float>();
    const float* __restrict__ uzp = uz.data_ptr<float>();
    float* __restrict__ op = out.data_ptr<float>();

    auto wrap_idx = [](int idx, int k, bool closed) -> int {
        if (!closed) return std::max(0, std::min(k - 1, idx));
        int r = idx % k;
        return r < 0 ? r + k : r;
    };

    pybind11::gil_scoped_release no_gil;
    at::parallel_for(0, n_pts, 2048, [&](int64_t pb, int64_t pe) {
        for (int64_t p = pb; p < pe; ++p) {
            const float cx = uxp[p], cy = uyp[p], cz = uzp[p];
            const int bx0 = static_cast<int>(std::floor(cx));
            const int by0 = static_cast<int>(std::floor(cy));
            const int bz0 = static_cast<int>(std::floor(cz));
            int ix[4], iy[4], iz[4];
            float wx[4], wy[4], wz[4];
            for (int l = 0; l < 4; ++l) {
                ix[l] = wrap_idx(bx0 + l, kx, closed_x);
                iy[l] = wrap_idx(by0 + l, ky, closed_y);
                iz[l] = wrap_idx(bz0 + l, kz, closed_z);
                wx[l] = cubic_bspline_basis_f32(cx - static_cast<float>(bx0 + l) + 1.0f);
                wy[l] = cubic_bspline_basis_f32(cy - static_cast<float>(by0 + l) + 1.0f);
                wz[l] = cubic_bspline_basis_f32(cz - static_cast<float>(bz0 + l) + 1.0f);
            }

            for (int64_t bc_i = 0; bc_i < bc; ++bc_i) {
                const float* __restrict__ cvol = cp + bc_i * k_vol;
                float acc = 0.0f;
                for (int a = 0; a < 4; ++a) {
                    const int64_t z_off = static_cast<int64_t>(iz[a]) * k_plane;
                    float sy = 0.0f;
                    for (int b = 0; b < 4; ++b) {
                        const float* __restrict__ crow = cvol + z_off + static_cast<int64_t>(iy[b]) * kx;
                        const float sx = crow[ix[0]] * wx[0] + crow[ix[1]] * wx[1] +
                                         crow[ix[2]] * wx[2] + crow[ix[3]] * wx[3];
                        sy += wy[b] * sx;
                    }
                    acc += wz[a] * sy;
                }
                op[bc_i * n_pts + p] = acc;
            }
        }
    });
    return out;
}

}  // namespace antstorch
