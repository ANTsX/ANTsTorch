#if defined(ANTSTORCH_WITH_CUDA)

#include "ops.h"

#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/empty.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace antstorch {

namespace {

__global__ void socrates_quad_diag_cu_kern(
    const float* __restrict__ y,
    const float* __restrict__ ma, bool sp_ma,
    const float* __restrict__ mb, bool sp_mb,
    const float* __restrict__ va, bool sp_va,
    const float* __restrict__ vb, bool sp_vb,
    const float* __restrict__ alpha_q, const float* __restrict__ log_wq,
    float* __restrict__ log_prob_out, float* __restrict__ alpha_out,
    int64_t n_vox, int n_chan, int n_quad, float vf) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_vox) return;

    const float* yi = y + i * n_chan;
    const float* mai = sp_ma ? (ma + i * n_chan) : ma;
    const float* mbi = sp_mb ? (mb + i * n_chan) : mb;
    const float* vai = sp_va ? (va + i * n_chan) : va;
    const float* vbi = sp_vb ? (vb + i * n_chan) : vb;

    float m = -INFINITY, s = 0.0f, s_al = 0.0f;
    for (int q = 0; q < n_quad; ++q) {
        float aq = alpha_q[q], oma = 1.0f - aq;
        float oma2 = oma * oma, aq2 = aq * aq;
        float lnorm = 0.0f, quad = 0.0f;
        for (int c = 0; c < n_chan; ++c) {
            float vc = fmaxf(oma2 * fmaxf(vai[c], vf) + aq2 * fmaxf(vbi[c], vf), vf);
            float mc = oma * mai[c] + aq * mbi[c];
            float d = yi[c] - mc;
            lnorm -= 0.5f * logf(6.283185307179586f * vc);
            quad += (d * d) / vc;
        }
        float lj = log_wq[q] + lnorm - 0.5f * quad;
        if (lj > m) {
            float sc = isinf(m) ? 0.0f : expf(m - lj);
            s = s * sc + 1.0f; s_al = s_al * sc + aq; m = lj;
        } else {
            float w = expf(lj - m);
            s += w; s_al += w * aq;
        }
    }
    log_prob_out[i] = m + logf(s);
    alpha_out[i] = fminf(fmaxf(s_al / s, 0.0f), 1.0f);
}

__global__ void socrates_quad_chol_cu_kern(
    const float* __restrict__ y,
    const float* __restrict__ ma, bool sp_ma,
    const float* __restrict__ mb, bool sp_mb,
    const float* __restrict__ inv_chol_q, const float* __restrict__ log_norm_q,
    const float* __restrict__ alpha_q, const float* __restrict__ log_wq,
    float* __restrict__ log_prob_out, float* __restrict__ alpha_out,
    int64_t n_vox, int n_chan, int n_quad) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_vox) return;
    const float* yi = y + i * n_chan;
    const float* mai = sp_ma ? (ma + i * n_chan) : ma;
    const float* mbi = sp_mb ? (mb + i * n_chan) : mb;
    float diff_buf[16];
    float m = -INFINITY, s = 0.0f, s_al = 0.0f;
    for (int q = 0; q < n_quad; ++q) {
        float aq = alpha_q[q], oma = 1.0f - aq;
        for (int c = 0; c < n_chan; ++c) diff_buf[c] = yi[c] - (oma * mai[c] + aq * mbi[c]);
        const float* lq = inv_chol_q + static_cast<int64_t>(q) * n_chan * n_chan;
        float quad = 0.0f;
        for (int d = 0; d < n_chan; ++d) {
            float zd = 0.0f;
            const float* lrow = lq + d * n_chan;
            for (int c = 0; c <= d; ++c) zd += lrow[c] * diff_buf[c];
            quad += zd * zd;
        }
        float lj = log_wq[q] + log_norm_q[q] - 0.5f * quad;
        if (lj > m) {
            float sc = isinf(m) ? 0.0f : expf(m - lj);
            s = s * sc + 1.0f; s_al = s_al * sc + aq; m = lj;
        } else {
            float w = expf(lj - m);
            s += w; s_al += w * aq;
        }
    }
    log_prob_out[i] = m + logf(s);
    alpha_out[i] = fminf(fmaxf(s_al / s, 0.0f), 1.0f);
}

__device__ __forceinline__ float reg_lse_cu(const float* v, int n) {
    float m = v[0];
    for (int i = 1; i < n; ++i) if (v[i] > m) m = v[i];
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += expf(v[i] - m);
    return m + logf(s);
}

__global__ void socrates_active_mrf_estep_cu_kern(
    const float* __restrict__ q_vox, float* __restrict__ q_out,
    const float* __restrict__ pi_vox, const float* __restrict__ log_ll,
    const float* __restrict__ log_tau, const float* __restrict__ log_dist,
    const int32_t* __restrict__ plato_mask,
    const int32_t* __restrict__ act_map, const int32_t* __restrict__ act_pos,
    const int32_t* __restrict__ nb_steps, const float* __restrict__ w_nb,
    const float* __restrict__ inv_nb_den, const float* __restrict__ delta_mat,
    float* __restrict__ block_max, float* __restrict__ block_lnorm,
    int64_t n_act, int n_tot, int k_pure, int m_nb,
    bool use_mrf, bool has_dist, bool has_plato, int iteration,
    float mrf_beta, float w_pr, float inv_temp, float damp) {
    __shared__ float s_max[256];
    __shared__ float s_sum[256];
    int lid = threadIdx.x;
    int64_t a = static_cast<int64_t>(blockIdx.x) * 256 + lid;
    float local_max = 0.0f, local_lnorm = 0.0f;

    if (a < n_act) {
        int64_t off = a * n_tot;
        float log_mrf[32];
        if (use_mrf) {
            float h_norm[32];
            for (int k = 0; k < n_tot; ++k) h_norm[k] = 0.0f;
            int pos = act_pos[a];
            for (int m = 0; m < m_nb; ++m) {
                int nbr = act_map[pos + nb_steps[m]];
                if (nbr >= 0) {
                    float wm = w_nb[m];
                    const float* qn = q_vox + static_cast<int64_t>(nbr) * n_tot;
                    for (int k = 0; k < n_tot; ++k) h_norm[k] += wm * qn[k];
                }
            }
            float inv_den = inv_nb_den[a];
            for (int k = 0; k < n_tot; ++k) h_norm[k] *= inv_den;
            for (int l = 0; l < n_tot; ++l) {
                float acc = 0.0f;
                const float* drow = delta_mat + l * n_tot;
                for (int k = 0; k < n_tot; ++k) acc += drow[k] * h_norm[k];
                log_mrf[l] = -mrf_beta * acc;
            }
            float lse_m = reg_lse_cu(log_mrf, n_tot);
            for (int l = 0; l < n_tot; ++l) log_mrf[l] -= lse_m;
        } else {
            for (int l = 0; l < n_tot; ++l) log_mrf[l] = 0.0f;
        }

        float log_pi_mod[32];
        for (int l = 0; l < n_tot; ++l) {
            float pv = pi_vox[off + l];
            log_pi_mod[l] = (pv > 1e-4f ? logf(fmaxf(pv, 1e-6f)) : -60.0f) + log_tau[l];
        }
        float lse_pi = reg_lse_cu(log_pi_mod, n_tot);

        float log_unnorm[32];
        uint32_t pbits = has_plato ? static_cast<uint32_t>(plato_mask[a]) : 0u;
        if (pbits != 0u) {
            for (int l = 0; l < n_tot; ++l) {
                log_unnorm[l] = (l < k_pure && ((pbits & (1u << l)) != 0u)) ? 0.0f : -50.0f;
            }
        } else {
            float one_m_w = 1.0f - w_pr;
            for (int l = 0; l < n_tot; ++l) {
                float lp = log_pi_mod[l] - lse_pi + (has_dist ? log_dist[off + l] : 0.0f);
                log_unnorm[l] = (w_pr * lp + one_m_w * (log_ll[off + l] + log_mrf[l])) * inv_temp;
            }
        }

        float lse_u = reg_lse_cu(log_unnorm, n_tot);
        local_lnorm = lse_u;

        float q_u[32], q_sum = 0.0f;
        for (int l = 0; l < n_tot; ++l) {
            float q_new = expf(log_unnorm[l] - lse_u);
            float qu = (iteration > 0) ? ((1.0f - damp) * q_vox[off + l] + damp * q_new) : q_new;
            q_u[l] = qu; q_sum += qu;
        }
        float inv_qs = 1.0f / fmaxf(q_sum, 1e-6f);
        for (int l = 0; l < n_tot; ++l) {
            float qf = q_u[l] * inv_qs;
            float diff = fabsf(qf - q_vox[off + l]);
            if (diff > local_max) local_max = diff;
            q_out[off + l] = qf;
        }
    }

    s_max[lid] = local_max; s_sum[lid] = local_lnorm;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (lid < s) {
            if (s_max[lid + s] > s_max[lid]) s_max[lid] = s_max[lid + s];
            s_sum[lid] += s_sum[lid + s];
        }
        __syncthreads();
    }
    if (lid == 0) {
        block_max[blockIdx.x] = s_max[0];
        block_lnorm[blockIdx.x] = s_sum[0];
    }
}

}  // namespace

std::tuple<at::Tensor, at::Tensor> socrates_fused_quadrature_diag_cuda(
    at::Tensor y_t, at::Tensor ma_t, bool sp_ma, at::Tensor mb_t, bool sp_mb,
    at::Tensor va_t, bool sp_va, at::Tensor vb_t, bool sp_vb,
    at::Tensor alpha_q_t, at::Tensor log_wq_t, double var_floor_d) {
    auto y = y_t.to(at::kFloat).contiguous();
    int64_t n_vox = y.size(0);
    auto log_prob_out = at::empty({n_vox}, y.options());
    auto alpha_out = at::empty({n_vox}, y.options());
    if (n_vox <= 0) return std::make_tuple(log_prob_out, alpha_out);

    auto ma = ma_t.to(at::kFloat).contiguous(), mb = mb_t.to(at::kFloat).contiguous();
    auto va = va_t.to(at::kFloat).contiguous(), vb = vb_t.to(at::kFloat).contiguous();
    auto alpha_q = alpha_q_t.to(at::kFloat).contiguous(), log_wq = log_wq_t.to(at::kFloat).contiguous();
    socrates_quad_diag_cu_kern<<<static_cast<unsigned>((n_vox + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        y.data_ptr<float>(), ma.data_ptr<float>(), sp_ma, mb.data_ptr<float>(), sp_mb,
        va.data_ptr<float>(), sp_va, vb.data_ptr<float>(), sp_vb,
        alpha_q.data_ptr<float>(), log_wq.data_ptr<float>(),
        log_prob_out.data_ptr<float>(), alpha_out.data_ptr<float>(),
        n_vox, static_cast<int>(y.size(1)), static_cast<int>(alpha_q.size(0)), static_cast<float>(var_floor_d));
    return std::make_tuple(log_prob_out, alpha_out);
}

std::tuple<at::Tensor, at::Tensor> socrates_fused_quadrature_chol_cuda(
    at::Tensor y_t, at::Tensor ma_t, bool sp_ma, at::Tensor mb_t, bool sp_mb,
    at::Tensor inv_chol_q_t, at::Tensor log_norm_q_t,
    at::Tensor alpha_q_t, at::Tensor log_wq_t) {
    auto y = y_t.to(at::kFloat).contiguous();
    int64_t n_vox = y.size(0);
    TORCH_CHECK(y.size(1) <= 16, "CUDA Cholesky quadrature supports up to 16 channels");
    auto log_prob_out = at::empty({n_vox}, y.options());
    auto alpha_out = at::empty({n_vox}, y.options());
    if (n_vox <= 0) return std::make_tuple(log_prob_out, alpha_out);

    auto ma = ma_t.to(at::kFloat).contiguous(), mb = mb_t.to(at::kFloat).contiguous();
    auto inv_chol_q = inv_chol_q_t.to(at::kFloat).contiguous();
    auto log_norm_q = log_norm_q_t.to(at::kFloat).contiguous();
    auto alpha_q = alpha_q_t.to(at::kFloat).contiguous(), log_wq = log_wq_t.to(at::kFloat).contiguous();
    socrates_quad_chol_cu_kern<<<static_cast<unsigned>((n_vox + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        y.data_ptr<float>(), ma.data_ptr<float>(), sp_ma, mb.data_ptr<float>(), sp_mb,
        inv_chol_q.data_ptr<float>(), log_norm_q.data_ptr<float>(),
        alpha_q.data_ptr<float>(), log_wq.data_ptr<float>(),
        log_prob_out.data_ptr<float>(), alpha_out.data_ptr<float>(),
        n_vox, static_cast<int>(y.size(1)), static_cast<int>(alpha_q.size(0)));
    return std::make_tuple(log_prob_out, alpha_out);
}

std::tuple<at::Tensor, at::Tensor> socrates_active_mrf_estep_cuda(
    at::Tensor q_vox, at::Tensor q_out_vox,
    at::Tensor pi_vox, at::Tensor log_ll_vox, at::Tensor log_tau,
    at::Tensor log_dist_vox_opt, at::Tensor plato_mask_u32_opt,
    at::Tensor act_map, at::Tensor act_pos, at::Tensor nb_steps,
    at::Tensor w_nb, at::Tensor inv_nb_denom, at::Tensor delta_mat,
    int64_t k_pure, bool use_mrf, double mrf_beta,
    double w_pr, double temp, double damp, int64_t iteration) {
    int64_t n_act = q_vox.size(0);
    int n_tot = static_cast<int>(q_vox.size(1));
    TORCH_CHECK(n_tot > 0 && n_tot <= 32, "socrates_active_mrf_estep_cuda supports 1..32 classes");
    int64_t n_blocks = std::max<int64_t>(1, (n_act + 255) / 256);
    auto block_max = at::empty({n_blocks}, q_vox.options());
    auto block_lnorm = at::empty({n_blocks}, q_vox.options());
    if (n_act <= 0) return std::make_tuple(block_max, block_lnorm);

    bool has_dist = log_dist_vox_opt.defined() && log_dist_vox_opt.numel() > 0;
    bool has_plato = plato_mask_u32_opt.defined() && plato_mask_u32_opt.numel() > 0;
    socrates_active_mrf_estep_cu_kern<<<static_cast<unsigned>(n_blocks), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        q_vox.data_ptr<float>(), q_out_vox.data_ptr<float>(),
        pi_vox.data_ptr<float>(), log_ll_vox.data_ptr<float>(), log_tau.data_ptr<float>(),
        has_dist ? log_dist_vox_opt.data_ptr<float>() : nullptr,
        has_plato ? plato_mask_u32_opt.data_ptr<int32_t>() : nullptr,
        use_mrf ? act_map.data_ptr<int32_t>() : nullptr,
        use_mrf ? act_pos.data_ptr<int32_t>() : nullptr,
        use_mrf ? nb_steps.data_ptr<int32_t>() : nullptr,
        use_mrf ? w_nb.data_ptr<float>() : nullptr,
        use_mrf ? inv_nb_denom.data_ptr<float>() : nullptr,
        use_mrf ? delta_mat.data_ptr<float>() : nullptr,
        block_max.data_ptr<float>(), block_lnorm.data_ptr<float>(),
        n_act, n_tot, static_cast<int>(k_pure), use_mrf ? static_cast<int>(nb_steps.numel()) : 0,
        use_mrf, has_dist, has_plato, static_cast<int>(iteration),
        static_cast<float>(mrf_beta), static_cast<float>(w_pr),
        1.0f / static_cast<float>(temp), static_cast<float>(damp));
    return std::make_tuple(block_max, block_lnorm);
}

}  // namespace antstorch

#endif  // ANTSTORCH_WITH_CUDA
