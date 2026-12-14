#include "ops.h"

#include <ATen/Dispatch.h>
#include <ATen/Parallel.h>
#include <ATen/cpu/vec/vec.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/full.h>
#include <torch/csrc/utils/pybind.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace antstorch {

namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;

template <typename scalar_t>
void fused_quad_diag_impl_cpu(
    const scalar_t* __restrict__ y,
    const scalar_t* __restrict__ ma, bool sp_ma,
    const scalar_t* __restrict__ mb, bool sp_mb,
    const scalar_t* __restrict__ va, bool sp_va,
    const scalar_t* __restrict__ vb, bool sp_vb,
    const scalar_t* __restrict__ alpha_q,
    const scalar_t* __restrict__ log_wq,
    scalar_t* __restrict__ log_prob_out,
    scalar_t* __restrict__ alpha_out,
    int64_t n_vox,
    int n_chan,
    int n_quad,
    scalar_t vf) {
    const bool stat_var = (!sp_va && !sp_vb);
    const scalar_t two_pi = static_cast<scalar_t>(kTwoPi);
    const scalar_t half = static_cast<scalar_t>(0.5);
    const scalar_t one = static_cast<scalar_t>(1.0);
    const scalar_t zero = static_cast<scalar_t>(0.0);

    if (stat_var) {
        std::vector<scalar_t> var_q(static_cast<size_t>(n_quad * n_chan));
        std::vector<scalar_t> log_base_q(static_cast<size_t>(n_quad));
        std::vector<scalar_t> mu_q(static_cast<size_t>((!sp_ma && !sp_mb) ? (n_quad * n_chan) : 1));
        for (int q = 0; q < n_quad; ++q) {
            const scalar_t aq = alpha_q[q];
            const scalar_t oma = one - aq;
            scalar_t lnorm = zero;
            for (int c = 0; c < n_chan; ++c) {
                const scalar_t vc = std::max(oma * oma * std::max(va[c], vf) + aq * aq * std::max(vb[c], vf), vf);
                var_q[static_cast<size_t>(q * n_chan + c)] = vc;
                lnorm -= half * std::log(two_pi * vc);
                if (!sp_ma && !sp_mb) {
                    mu_q[static_cast<size_t>(q * n_chan + c)] = oma * ma[c] + aq * mb[c];
                }
            }
            log_base_q[static_cast<size_t>(q)] = log_wq[q] + lnorm;
        }

        const scalar_t* __restrict__ mu_p = mu_q.data();
        const scalar_t* __restrict__ vr_p = var_q.data();
        const scalar_t* __restrict__ lb_p = log_base_q.data();

        at::parallel_for(0, n_vox, 2048, [&](int64_t b, int64_t e) {
            if (n_chan == 1 && n_quad <= 64) {
                using Vec = at::vec::Vectorized<scalar_t>;
                constexpr int kV = Vec::size();
                const Vec half_v(half);
                const Vec zero_v(zero);
                const Vec one_v(one);
                int64_t i = b;
                for (; i + kV <= e; i += kV) {
                    const Vec yi_v = Vec::loadu(y + i);
                    const Vec mai_v = sp_ma ? Vec::loadu(ma + i) : Vec(ma[0]);
                    const Vec mbi_v = sp_mb ? Vec::loadu(mb + i) : Vec(mb[0]);
                    Vec lj_v[64];
                    Vec m_v(-std::numeric_limits<scalar_t>::infinity());
                    for (int q = 0; q < n_quad; ++q) {
                        const scalar_t aq = alpha_q[q];
                        const Vec mc_v = (!sp_ma && !sp_mb)
                                             ? Vec(mu_p[q])
                                             : (Vec(one - aq) * mai_v + Vec(aq) * mbi_v);
                        const Vec d_v = yi_v - mc_v;
                        const Vec lq = Vec(lb_p[q]) - half_v * ((d_v * d_v) / Vec(vr_p[q]));
                        lj_v[q] = lq;
                        m_v = at::vec::maximum(m_v, lq);
                    }
                    Vec s_v(zero);
                    Vec sal_v(zero);
                    for (int q = 0; q < n_quad; ++q) {
                        const Vec w_v = (lj_v[q] - m_v).exp();
                        s_v = s_v + w_v;
                        sal_v = sal_v + w_v * Vec(alpha_q[q]);
                    }
                    (m_v + s_v.log()).store(log_prob_out + i);
                    at::vec::clamp(sal_v / s_v, zero_v, one_v).store(alpha_out + i);
                }
                for (; i < e; ++i) {
                    const scalar_t yi = y[i];
                    const scalar_t mai = sp_ma ? ma[i] : ma[0];
                    const scalar_t mbi = sp_mb ? mb[i] : mb[0];
                    scalar_t lj_s[64];
                    scalar_t m = -std::numeric_limits<scalar_t>::infinity();
                    for (int q = 0; q < n_quad; ++q) {
                        const scalar_t aq = alpha_q[q];
                        const scalar_t mc = (!sp_ma && !sp_mb) ? mu_p[q] : ((one - aq) * mai + aq * mbi);
                        const scalar_t d = yi - mc;
                        const scalar_t lq = lb_p[q] - half * ((d * d) / vr_p[q]);
                        lj_s[q] = lq;
                        if (lq > m) m = lq;
                    }
                    scalar_t s = zero;
                    scalar_t s_al = zero;
                    for (int q = 0; q < n_quad; ++q) {
                        const scalar_t w = std::exp(lj_s[q] - m);
                        s += w;
                        s_al += w * alpha_q[q];
                    }
                    log_prob_out[i] = m + std::log(s);
                    const scalar_t al = s_al / s;
                    alpha_out[i] = al < zero ? zero : (al > one ? one : al);
                }
            } else {
                for (int64_t i = b; i < e; ++i) {
                    const scalar_t* __restrict__ yi = y + i * n_chan;
                    const scalar_t* __restrict__ mai = sp_ma ? (ma + i * n_chan) : ma;
                    const scalar_t* __restrict__ mbi = sp_mb ? (mb + i * n_chan) : mb;
                    scalar_t m = -std::numeric_limits<scalar_t>::infinity();
                    scalar_t s = zero;
                    scalar_t s_al = zero;
                    for (int q = 0; q < n_quad; ++q) {
                        const scalar_t aq = alpha_q[q];
                        const scalar_t oma = one - aq;
                        const scalar_t* __restrict__ vrq = vr_p + q * n_chan;
                        scalar_t quad = zero;
                        if (!sp_ma && !sp_mb) {
                            const scalar_t* __restrict__ mq = mu_p + q * n_chan;
                            for (int c = 0; c < n_chan; ++c) {
                                const scalar_t d = yi[c] - mq[c];
                                quad += (d * d) / vrq[c];
                            }
                        } else {
                            for (int c = 0; c < n_chan; ++c) {
                                const scalar_t d = yi[c] - (oma * mai[c] + aq * mbi[c]);
                                quad += (d * d) / vrq[c];
                            }
                        }
                        const scalar_t lj = lb_p[q] - half * quad;
                        if (lj > m) {
                            const scalar_t sc = std::isinf(m) ? zero : std::exp(m - lj);
                            s = s * sc + one;
                            s_al = s_al * sc + aq;
                            m = lj;
                        } else {
                            const scalar_t w = std::exp(lj - m);
                            s += w;
                            s_al += w * aq;
                        }
                    }
                    log_prob_out[i] = m + std::log(s);
                    const scalar_t al = s_al / s;
                    alpha_out[i] = al < zero ? zero : (al > one ? one : al);
                }
            }
        });
        return;
    }

    // Spatially varying local-field quadrature path
    at::parallel_for(0, n_vox, 2048, [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i) {
            const scalar_t* __restrict__ yi = y + i * n_chan;
            const scalar_t* __restrict__ mai = sp_ma ? (ma + i * n_chan) : ma;
            const scalar_t* __restrict__ mbi = sp_mb ? (mb + i * n_chan) : mb;
            const scalar_t* __restrict__ vai = sp_va ? (va + i * n_chan) : va;
            const scalar_t* __restrict__ vbi = sp_vb ? (vb + i * n_chan) : vb;

            scalar_t m = -std::numeric_limits<scalar_t>::infinity();
            scalar_t s = zero;
            scalar_t s_al = zero;
            for (int q = 0; q < n_quad; ++q) {
                const scalar_t aq = alpha_q[q];
                const scalar_t oma = one - aq;
                const scalar_t oma2 = oma * oma;
                const scalar_t aq2 = aq * aq;
                scalar_t lnorm = zero;
                scalar_t quad = zero;
                for (int c = 0; c < n_chan; ++c) {
                    const scalar_t vc = std::max(oma2 * std::max(vai[c], vf) + aq2 * std::max(vbi[c], vf), vf);
                    const scalar_t mc = oma * mai[c] + aq * mbi[c];
                    const scalar_t d = yi[c] - mc;
                    lnorm -= half * std::log(two_pi * vc);
                    quad += (d * d) / vc;
                }
                const scalar_t lj = log_wq[q] + lnorm - half * quad;
                if (lj > m) {
                    const scalar_t sc = std::isinf(m) ? zero : std::exp(m - lj);
                    s = s * sc + one;
                    s_al = s_al * sc + aq;
                    m = lj;
                } else {
                    const scalar_t w = std::exp(lj - m);
                    s += w;
                    s_al += w * aq;
                }
            }
            log_prob_out[i] = m + std::log(s);
            const scalar_t al = s_al / s;
            alpha_out[i] = al < zero ? zero : (al > one ? one : al);
        }
    });
}

template <typename scalar_t>
void fused_quad_chol_impl_cpu(
    const scalar_t* __restrict__ y,
    const scalar_t* __restrict__ ma, bool sp_ma,
    const scalar_t* __restrict__ mb, bool sp_mb,
    const scalar_t* __restrict__ inv_chol_q,
    const scalar_t* __restrict__ log_norm_q,
    const scalar_t* __restrict__ alpha_q,
    const scalar_t* __restrict__ log_wq,
    scalar_t* __restrict__ log_prob_out,
    scalar_t* __restrict__ alpha_out,
    int64_t n_vox,
    int n_chan,
    int n_quad) {
    const scalar_t half = static_cast<scalar_t>(0.5);
    const scalar_t one = static_cast<scalar_t>(1.0);
    const scalar_t zero = static_cast<scalar_t>(0.0);

    at::parallel_for(0, n_vox, 1024, [&](int64_t b, int64_t e) {
        std::vector<scalar_t> diff_buf(static_cast<size_t>(n_chan));
        for (int64_t i = b; i < e; ++i) {
            const scalar_t* __restrict__ yi = y + i * n_chan;
            const scalar_t* __restrict__ mai = sp_ma ? (ma + i * n_chan) : ma;
            const scalar_t* __restrict__ mbi = sp_mb ? (mb + i * n_chan) : mb;

            scalar_t m = -std::numeric_limits<scalar_t>::infinity();
            scalar_t s = zero;
            scalar_t s_al = zero;

            for (int q = 0; q < n_quad; ++q) {
                const scalar_t aq = alpha_q[q];
                const scalar_t oma = one - aq;
                for (int c = 0; c < n_chan; ++c) {
                    diff_buf[static_cast<size_t>(c)] = yi[c] - (oma * mai[c] + aq * mbi[c]);
                }
                const scalar_t* __restrict__ lq = inv_chol_q + static_cast<int64_t>(q) * n_chan * n_chan;
                scalar_t quad = zero;
                for (int d = 0; d < n_chan; ++d) {
                    scalar_t zd = zero;
                    const scalar_t* __restrict__ lrow = lq + d * n_chan;
                    for (int c = 0; c <= d; ++c) {
                        zd += lrow[c] * diff_buf[static_cast<size_t>(c)];
                    }
                    quad += zd * zd;
                }
                const scalar_t lj = log_wq[q] + log_norm_q[q] - half * quad;
                if (lj > m) {
                    const scalar_t sc = std::isinf(m) ? zero : std::exp(m - lj);
                    s = s * sc + one;
                    s_al = s_al * sc + aq;
                    m = lj;
                } else {
                    const scalar_t w = std::exp(lj - m);
                    s += w;
                    s_al += w * aq;
                }
            }
            log_prob_out[i] = m + std::log(s);
            const scalar_t al = s_al / s;
            alpha_out[i] = al < zero ? zero : (al > one ? one : al);
        }
    });
}

inline float register_lse_cpu(const float* v, int n) {
    float m = v[0];
    for (int i = 1; i < n; ++i) {
        if (v[i] > m) m = v[i];
    }
    float s = 0.0f;
    for (int i = 0; i < n; ++i) {
        s += std::exp(v[i] - m);
    }
    return m + std::log(s);
}

}  // namespace

std::tuple<at::Tensor, at::Tensor> socrates_fused_quadrature_diag_cpu(
    at::Tensor y_t,
    at::Tensor ma_t, bool sp_ma,
    at::Tensor mb_t, bool sp_mb,
    at::Tensor va_t, bool sp_va,
    at::Tensor vb_t, bool sp_vb,
    at::Tensor alpha_q_t,
    at::Tensor log_wq_t,
    double var_floor_d) {
    auto y = y_t.contiguous();
    auto ma = ma_t.contiguous();
    auto mb = mb_t.contiguous();
    auto va = va_t.contiguous();
    auto vb = vb_t.contiguous();
    auto alpha_q = alpha_q_t.contiguous();
    auto log_wq = log_wq_t.contiguous();

    const int64_t n_vox = y.size(0);
    const int n_chan = static_cast<int>(y.size(1));
    const int n_quad = static_cast<int>(alpha_q.size(0));
    auto log_prob_out = at::empty({n_vox}, y.options());
    auto alpha_out = at::empty({n_vox}, y.options());
    if (n_vox <= 0) return std::make_tuple(log_prob_out, alpha_out);

    pybind11::gil_scoped_release no_gil;
    if (y.scalar_type() == at::kDouble) {
        fused_quad_diag_impl_cpu<double>(
            y.data_ptr<double>(),
            ma.data_ptr<double>(), sp_ma,
            mb.data_ptr<double>(), sp_mb,
            va.data_ptr<double>(), sp_va,
            vb.data_ptr<double>(), sp_vb,
            alpha_q.data_ptr<double>(), log_wq.data_ptr<double>(),
            log_prob_out.data_ptr<double>(), alpha_out.data_ptr<double>(),
            n_vox, n_chan, n_quad, var_floor_d);
    } else {
        fused_quad_diag_impl_cpu<float>(
            y.data_ptr<float>(),
            ma.data_ptr<float>(), sp_ma,
            mb.data_ptr<float>(), sp_mb,
            va.data_ptr<float>(), sp_va,
            vb.data_ptr<float>(), sp_vb,
            alpha_q.data_ptr<float>(), log_wq.data_ptr<float>(),
            log_prob_out.data_ptr<float>(), alpha_out.data_ptr<float>(),
            n_vox, n_chan, n_quad, static_cast<float>(var_floor_d));
    }
    return std::make_tuple(log_prob_out, alpha_out);
}

std::tuple<at::Tensor, at::Tensor> socrates_fused_quadrature_chol_cpu(
    at::Tensor y_t,
    at::Tensor ma_t, bool sp_ma,
    at::Tensor mb_t, bool sp_mb,
    at::Tensor inv_chol_q_t,
    at::Tensor log_norm_q_t,
    at::Tensor alpha_q_t,
    at::Tensor log_wq_t) {
    auto y = y_t.contiguous();
    auto ma = ma_t.contiguous();
    auto mb = mb_t.contiguous();
    auto inv_chol_q = inv_chol_q_t.contiguous();
    auto log_norm_q = log_norm_q_t.contiguous();
    auto alpha_q = alpha_q_t.contiguous();
    auto log_wq = log_wq_t.contiguous();

    const int64_t n_vox = y.size(0);
    const int n_chan = static_cast<int>(y.size(1));
    const int n_quad = static_cast<int>(alpha_q.size(0));
    auto log_prob_out = at::empty({n_vox}, y.options());
    auto alpha_out = at::empty({n_vox}, y.options());
    if (n_vox <= 0) return std::make_tuple(log_prob_out, alpha_out);

    pybind11::gil_scoped_release no_gil;
    if (y.scalar_type() == at::kDouble) {
        fused_quad_chol_impl_cpu<double>(
            y.data_ptr<double>(),
            ma.data_ptr<double>(), sp_ma,
            mb.data_ptr<double>(), sp_mb,
            inv_chol_q.data_ptr<double>(), log_norm_q.data_ptr<double>(),
            alpha_q.data_ptr<double>(), log_wq.data_ptr<double>(),
            log_prob_out.data_ptr<double>(), alpha_out.data_ptr<double>(),
            n_vox, n_chan, n_quad);
    } else {
        fused_quad_chol_impl_cpu<float>(
            y.data_ptr<float>(),
            ma.data_ptr<float>(), sp_ma,
            mb.data_ptr<float>(), sp_mb,
            inv_chol_q.data_ptr<float>(), log_norm_q.data_ptr<float>(),
            alpha_q.data_ptr<float>(), log_wq.data_ptr<float>(),
            log_prob_out.data_ptr<float>(), alpha_out.data_ptr<float>(),
            n_vox, n_chan, n_quad);
    }
    return std::make_tuple(log_prob_out, alpha_out);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> socrates_build_mrf_graph_cpu(
    at::Tensor mask_u8_t,
    at::Tensor ker_3d_t,
    int64_t rx_i,
    int64_t ry_i,
    int64_t rz_i) {
    auto mask_u8 = mask_u8_t.to(at::kCPU, at::kByte).contiguous();
    auto ker_3d = ker_3d_t.to(at::kCPU, at::kFloat).contiguous();

    const int nx = static_cast<int>(mask_u8.size(0));
    const int ny = static_cast<int>(mask_u8.size(1));
    const int nz = static_cast<int>(mask_u8.size(2));
    const int rx = static_cast<int>(rx_i);
    const int ry = static_cast<int>(ry_i);
    const int rz = static_cast<int>(rz_i);

    const int h0 = nx + 2 * rx;
    const int h1 = ny + 2 * ry;
    const int h2 = nz + 2 * rz;
    const int64_t h_total = static_cast<int64_t>(h0) * h1 * h2;

    auto act_map = at::full({h_total}, -1, at::TensorOptions().dtype(at::kInt));
    int32_t* __restrict__ map_p = act_map.data_ptr<int32_t>();
    const uint8_t* __restrict__ m_p = mask_u8.data_ptr<uint8_t>();

    std::vector<int32_t> pos_vec;
    pos_vec.reserve(static_cast<size_t>(nx) * ny * nz / 2 + 1);
    for (int ix = 0; ix < nx; ++ix) {
        for (int iy = 0; iy < ny; ++iy) {
            const int64_t m_row = (static_cast<int64_t>(ix) * ny + iy) * nz;
            const int64_t h_row = (static_cast<int64_t>(ix + rx) * h1 + (iy + ry)) * h2 + rz;
            for (int iz = 0; iz < nz; ++iz) {
                if (m_p[m_row + iz] != 0) {
                    const int32_t aid = static_cast<int32_t>(pos_vec.size());
                    const int32_t hp = static_cast<int32_t>(h_row + iz);
                    map_p[hp] = aid;
                    pos_vec.push_back(hp);
                }
            }
        }
    }

    const int64_t n_act = static_cast<int64_t>(pos_vec.size());
    auto act_pos = at::empty({n_act}, at::TensorOptions().dtype(at::kInt));
    if (n_act > 0) {
        std::memcpy(act_pos.data_ptr<int32_t>(), pos_vec.data(), static_cast<size_t>(n_act) * sizeof(int32_t));
    }

    std::vector<int32_t> step_vec;
    std::vector<float> w_vec;
    const float* __restrict__ kp = ker_3d.data_ptr<float>();
    const int ky_sz = 2 * ry + 1;
    const int kz_sz = 2 * rz + 1;
    for (int dx = -rx; dx <= rx; ++dx) {
        for (int dy = -ry; dy <= ry; ++dy) {
            for (int dz = -rz; dz <= rz; ++dz) {
                if (dx == 0 && dy == 0 && dz == 0) continue;
                // Note: F.conv3d performs cross-correlation (neighbor at +dx,+dy,+dz multiplies kernel[dx+rx, dy+ry, dz+rz])
                const float w = kp[((dx + rx) * ky_sz + (dy + ry)) * kz_sz + (dz + rz)];
                if (w > 0.0f) {
                    step_vec.push_back((dx * h1 + dy) * h2 + dz);
                    w_vec.push_back(w);
                }
            }
        }
    }

    const int64_t m_nb = static_cast<int64_t>(step_vec.size());
    auto nb_steps = at::empty({m_nb}, at::TensorOptions().dtype(at::kInt));
    auto w_nb = at::empty({m_nb}, at::TensorOptions().dtype(at::kFloat));
    if (m_nb > 0) {
        std::memcpy(nb_steps.data_ptr<int32_t>(), step_vec.data(), static_cast<size_t>(m_nb) * sizeof(int32_t));
        std::memcpy(w_nb.data_ptr<float>(), w_vec.data(), static_cast<size_t>(m_nb) * sizeof(float));
    }

    auto inv_nb_denom = at::empty({n_act}, at::TensorOptions().dtype(at::kFloat));
    if (n_act > 0) {
        const int32_t* __restrict__ pp = act_pos.data_ptr<int32_t>();
        const int32_t* __restrict__ sp = nb_steps.data_ptr<int32_t>();
        const float* __restrict__ wp = w_nb.data_ptr<float>();
        float* __restrict__ dp = inv_nb_denom.data_ptr<float>();
        pybind11::gil_scoped_release no_gil;
        at::parallel_for(0, n_act, 4096, [&](int64_t b, int64_t e) {
            for (int64_t a = b; a < e; ++a) {
                const int32_t p0 = pp[a];
                float acc = 0.0f;
                for (int64_t m = 0; m < m_nb; ++m) {
                    if (map_p[p0 + sp[m]] >= 0) acc += wp[m];
                }
                dp[a] = 1.0f / std::max(acc, 1e-6f);
            }
        });
    }

    return std::make_tuple(act_map, act_pos, nb_steps, w_nb, inv_nb_denom);
}

std::tuple<double, double> socrates_active_mrf_estep_cpu(
    at::Tensor q_vox_t,
    at::Tensor q_out_vox_t,
    at::Tensor pi_vox_t,
    at::Tensor log_ll_vox_t,
    at::Tensor log_tau_t,
    at::Tensor log_dist_vox_opt_t,
    at::Tensor plato_mask_u32_opt_t,
    at::Tensor act_map_t,
    at::Tensor act_pos_t,
    at::Tensor nb_steps_t,
    at::Tensor w_nb_t,
    at::Tensor inv_nb_denom_t,
    at::Tensor delta_mat_t,
    int64_t k_pure_i,
    bool use_mrf,
    double mrf_beta_d,
    double w_pr_d,
    double temp_d,
    double damp_d,
    int64_t iteration) {
    const int64_t n_act = q_vox_t.size(0);
    const int n_tot = static_cast<int>(q_vox_t.size(1));
    const int k_pure = static_cast<int>(k_pure_i);
    TORCH_CHECK(n_tot > 0 && n_tot <= 32, "socrates_active_mrf_estep_cpu supports 1..32 classes");
    if (n_act <= 0) return std::make_tuple(0.0, 0.0);

    const float* __restrict__ q_vox = q_vox_t.data_ptr<float>();
    float* __restrict__ q_out = q_out_vox_t.data_ptr<float>();
    const float* __restrict__ pi_vox = pi_vox_t.data_ptr<float>();
    const float* __restrict__ log_ll = log_ll_vox_t.data_ptr<float>();
    const float* __restrict__ log_tau = log_tau_t.data_ptr<float>();

    const bool has_dist = log_dist_vox_opt_t.defined() && log_dist_vox_opt_t.numel() > 0;
    const float* __restrict__ log_dist = has_dist ? log_dist_vox_opt_t.data_ptr<float>() : nullptr;
    const bool has_plato = plato_mask_u32_opt_t.defined() && plato_mask_u32_opt_t.numel() > 0;
    const int32_t* __restrict__ plato_mask = has_plato ? plato_mask_u32_opt_t.data_ptr<int32_t>() : nullptr;

    const int32_t* __restrict__ act_map = use_mrf ? act_map_t.data_ptr<int32_t>() : nullptr;
    const int32_t* __restrict__ act_pos = use_mrf ? act_pos_t.data_ptr<int32_t>() : nullptr;
    const int32_t* __restrict__ nb_steps = use_mrf ? nb_steps_t.data_ptr<int32_t>() : nullptr;
    const float* __restrict__ w_nb = use_mrf ? w_nb_t.data_ptr<float>() : nullptr;
    const float* __restrict__ inv_nb_den = use_mrf ? inv_nb_denom_t.data_ptr<float>() : nullptr;
    const float* __restrict__ delta_mat = use_mrf ? delta_mat_t.data_ptr<float>() : nullptr;
    const int m_nb = use_mrf ? static_cast<int>(nb_steps_t.numel()) : 0;

    const float mrf_beta = static_cast<float>(mrf_beta_d);
    const float w_pr = static_cast<float>(w_pr_d);
    const float one_m_w = 1.0f - w_pr;
    const float inv_temp = 1.0f / static_cast<float>(temp_d);
    const float damp = static_cast<float>(damp_d);
    const float one_m_damp = 1.0f - damp;

    // Deterministic fixed-chunk reduction (0.0 multi-thread variance)
    const int64_t chunk_sz = 2048;
    const int64_t n_chunks = (n_act + chunk_sz - 1) / chunk_sz;
    std::vector<float> chunk_max(static_cast<size_t>(n_chunks), 0.0f);
    std::vector<double> chunk_lnorm(static_cast<size_t>(n_chunks), 0.0);

    float lt_local[32];
    for (int l = 0; l < n_tot; ++l) lt_local[l] = log_tau[l];

    pybind11::gil_scoped_release no_gil;

    at::parallel_for(0, n_chunks, 1, [&](int64_t cb, int64_t ce) {
        for (int64_t ci = cb; ci < ce; ++ci) {
            const int64_t a0 = ci * chunk_sz;
            const int64_t a1 = std::min(n_act, a0 + chunk_sz);
            float c_max = 0.0f;
            double c_sum = 0.0;

            for (int64_t a = a0; a < a1; ++a) {
                const int64_t off = a * n_tot;
                float log_mrf[32];
                if (use_mrf) {
                    float h_norm[32];
                    for (int k = 0; k < n_tot; ++k) h_norm[k] = 0.0f;
                    const int32_t pos = act_pos[a];
                    for (int m = 0; m < m_nb; ++m) {
                        const int32_t nbr = act_map[pos + nb_steps[m]];
                        if (nbr >= 0) {
                            const float wm = w_nb[m];
                            const float* __restrict__ qn = q_vox + static_cast<int64_t>(nbr) * n_tot;
                            for (int k = 0; k < n_tot; ++k) {
                                h_norm[k] += wm * qn[k];
                            }
                        }
                    }
                    const float inv_den = inv_nb_den[a];
                    for (int k = 0; k < n_tot; ++k) h_norm[k] *= inv_den;
                    for (int l = 0; l < n_tot; ++l) {
                        float acc = 0.0f;
                        const float* __restrict__ drow = delta_mat + l * n_tot;
                        for (int k = 0; k < n_tot; ++k) acc += drow[k] * h_norm[k];
                        log_mrf[l] = -mrf_beta * acc;
                    }
                    const float lse_m = register_lse_cpu(log_mrf, n_tot);
                    for (int l = 0; l < n_tot; ++l) log_mrf[l] -= lse_m;
                } else {
                    for (int l = 0; l < n_tot; ++l) log_mrf[l] = 0.0f;
                }

                float log_pi_mod[32];
                for (int l = 0; l < n_tot; ++l) {
                    const float pv = pi_vox[off + l];
                    log_pi_mod[l] = (pv > 1e-4f ? std::log(std::max(pv, 1e-6f)) : -60.0f) + lt_local[l];
                }
                const float lse_pi = register_lse_cpu(log_pi_mod, n_tot);

                float log_unnorm[32];
                const uint32_t pbits = has_plato ? static_cast<uint32_t>(plato_mask[a]) : 0u;
                if (pbits != 0u) {
                    for (int l = 0; l < n_tot; ++l) {
                        log_unnorm[l] = (l < k_pure && ((pbits & (1u << l)) != 0u)) ? 0.0f : -50.0f;
                    }
                } else {
                    for (int l = 0; l < n_tot; ++l) {
                        float lp = log_pi_mod[l] - lse_pi;
                        if (has_dist) lp += log_dist[off + l];
                        log_unnorm[l] = (w_pr * lp + one_m_w * (log_ll[off + l] + log_mrf[l])) * inv_temp;
                    }
                }

                float m_u = log_unnorm[0];
                for (int l = 1; l < n_tot; ++l) {
                    if (log_unnorm[l] > m_u) m_u = log_unnorm[l];
                }
                float exp_u[32];
                float s_u = 0.0f;
                for (int l = 0; l < n_tot; ++l) {
                    const float eu = std::exp(log_unnorm[l] - m_u);
                    exp_u[l] = eu;
                    s_u += eu;
                }
                const float lse_u = m_u + std::log(s_u);
                c_sum += static_cast<double>(lse_u);

                const float inv_su = 1.0f / s_u;
                float q_u[32];
                float q_sum = 0.0f;
                for (int l = 0; l < n_tot; ++l) {
                    const float q_new = exp_u[l] * inv_su;
                    const float qu = (iteration > 0) ? (one_m_damp * q_vox[off + l] + damp * q_new) : q_new;
                    q_u[l] = qu;
                    q_sum += qu;
                }
                const float inv_qs = 1.0f / std::max(q_sum, 1e-6f);
                for (int l = 0; l < n_tot; ++l) {
                    const float qf = q_u[l] * inv_qs;
                    const float diff = std::fabs(qf - q_vox[off + l]);
                    if (diff > c_max) c_max = diff;
                    q_out[off + l] = qf;
                }
            }

            chunk_max[static_cast<size_t>(ci)] = c_max;
            chunk_lnorm[static_cast<size_t>(ci)] = c_sum;
        }
    });

    float max_delta = 0.0f;
    double total_lnorm = 0.0;
    for (int64_t ci = 0; ci < n_chunks; ++ci) {
        if (chunk_max[static_cast<size_t>(ci)] > max_delta) max_delta = chunk_max[static_cast<size_t>(ci)];
        total_lnorm += chunk_lnorm[static_cast<size_t>(ci)];
    }
    return std::make_tuple(static_cast<double>(max_delta), total_lnorm / static_cast<double>(n_act));
}

}  // namespace antstorch
