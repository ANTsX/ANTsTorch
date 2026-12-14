#if defined(ANTSTORCH_WITH_MPS)

#include "mps/mps_common.h"
#include "ops.h"

#include <ATen/ops/empty.h>

#include <algorithm>
#include <cmath>

namespace antstorch {

namespace {

constexpr const char* kSocrates3DMSL = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct QuadParams {
    int n_vox;
    int n_chan;
    int n_quad;
    int sp_ma;
    int sp_mb;
    int sp_va;
    int sp_vb;
    float var_floor;
};

kernel void socrates_quad_diag_kern(
    const device float* y [[buffer(0)]],
    const device float* ma [[buffer(1)]],
    const device float* mb [[buffer(2)]],
    const device float* va [[buffer(3)]],
    const device float* vb [[buffer(4)]],
    const device float* alpha_q [[buffer(5)]],
    const device float* log_wq [[buffer(6)]],
    device float* log_prob_out [[buffer(7)]],
    device float* alpha_out [[buffer(8)]],
    constant QuadParams& p [[buffer(9)]],
    uint tid [[thread_position_in_grid]]
) {
    if (int(tid) >= p.n_vox) return;
    long i = long(tid);
    const device float* yi = y + i * p.n_chan;
    const device float* mai = p.sp_ma ? (ma + i * p.n_chan) : ma;
    const device float* mbi = p.sp_mb ? (mb + i * p.n_chan) : mb;
    const device float* vai = p.sp_va ? (va + i * p.n_chan) : va;
    const device float* vbi = p.sp_vb ? (vb + i * p.n_chan) : vb;

    float m = -INFINITY;
    float s = 0.0f;
    float s_al = 0.0f;
    for (int q = 0; q < p.n_quad; ++q) {
        float aq = alpha_q[q];
        float oma = 1.0f - aq;
        float oma2 = oma * oma;
        float aq2 = aq * aq;
        float lnorm = 0.0f;
        float quad = 0.0f;
        for (int c = 0; c < p.n_chan; ++c) {
            float vc = max(oma2 * max(vai[c], p.var_floor) + aq2 * max(vbi[c], p.var_floor), p.var_floor);
            float mc = oma * mai[c] + aq * mbi[c];
            float d = yi[c] - mc;
            lnorm -= 0.5f * log(6.283185307179586f * vc);
            quad += (d * d) / vc;
        }
        float lj = log_wq[q] + lnorm - 0.5f * quad;
        if (lj > m) {
            float sc = isinf(m) ? 0.0f : exp(m - lj);
            s = s * sc + 1.0f;
            s_al = s_al * sc + aq;
            m = lj;
        } else {
            float w = exp(lj - m);
            s += w;
            s_al += w * aq;
        }
    }
    log_prob_out[i] = m + log(s);
    alpha_out[i] = clamp(s_al / s, 0.0f, 1.0f);
}

kernel void socrates_quad_chol_kern(
    const device float* y [[buffer(0)]],
    const device float* ma [[buffer(1)]],
    const device float* mb [[buffer(2)]],
    const device float* inv_chol_q [[buffer(3)]],
    const device float* log_norm_q [[buffer(4)]],
    const device float* alpha_q [[buffer(5)]],
    const device float* log_wq [[buffer(6)]],
    device float* log_prob_out [[buffer(7)]],
    device float* alpha_out [[buffer(8)]],
    constant QuadParams& p [[buffer(9)]],
    uint tid [[thread_position_in_grid]]
) {
    if (int(tid) >= p.n_vox) return;
    long i = long(tid);
    const device float* yi = y + i * p.n_chan;
    const device float* mai = p.sp_ma ? (ma + i * p.n_chan) : ma;
    const device float* mbi = p.sp_mb ? (mb + i * p.n_chan) : mb;

    float diff_buf[16];
    float m = -INFINITY;
    float s = 0.0f;
    float s_al = 0.0f;
    for (int q = 0; q < p.n_quad; ++q) {
        float aq = alpha_q[q];
        float oma = 1.0f - aq;
        for (int c = 0; c < p.n_chan; ++c) {
            diff_buf[c] = yi[c] - (oma * mai[c] + aq * mbi[c]);
        }
        const device float* lq = inv_chol_q + long(q) * p.n_chan * p.n_chan;
        float quad = 0.0f;
        for (int d = 0; d < p.n_chan; ++d) {
            float zd = 0.0f;
            const device float* lrow = lq + d * p.n_chan;
            for (int c = 0; c <= d; ++c) zd += lrow[c] * diff_buf[c];
            quad += zd * zd;
        }
        float lj = log_wq[q] + log_norm_q[q] - 0.5f * quad;
        if (lj > m) {
            float sc = isinf(m) ? 0.0f : exp(m - lj);
            s = s * sc + 1.0f;
            s_al = s_al * sc + aq;
            m = lj;
        } else {
            float w = exp(lj - m);
            s += w;
            s_al += w * aq;
        }
    }
    log_prob_out[i] = m + log(s);
    alpha_out[i] = clamp(s_al / s, 0.0f, 1.0f);
}

inline float reg_lse_msl(thread const float* v, int n) {
    float m = v[0];
    for (int i = 1; i < n; ++i) if (v[i] > m) m = v[i];
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += exp(v[i] - m);
    return m + log(s);
}

struct MrfEstepParams {
    int n_act;
    int n_tot;
    int k_pure;
    int m_nb;
    int use_mrf;
    int has_dist;
    int has_plato;
    int iteration;
    float mrf_beta;
    float w_pr;
    float inv_temp;
    float damp;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void socrates_active_mrf_estep_kern(
    const device float* q_vox [[buffer(0)]],
    device float* q_out [[buffer(1)]],
    const device float* pi_vox [[buffer(2)]],
    const device float* log_ll [[buffer(3)]],
    const device float* log_tau [[buffer(4)]],
    const device float* log_dist [[buffer(5)]],
    const device int* plato_mask [[buffer(6)]],
    const device int* act_map [[buffer(7)]],
    const device int* act_pos [[buffer(8)]],
    const device int* nb_steps [[buffer(9)]],
    const device float* w_nb [[buffer(10)]],
    const device float* inv_nb_den [[buffer(11)]],
    const device float* delta_mat [[buffer(12)]],
    device float* block_max [[buffer(13)]],
    device float* block_lnorm [[buffer(14)]],
    constant MrfEstepParams& p [[buffer(15)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]
) {
    threadgroup float s_max[256];
    threadgroup float s_sum[256];

    long a = long(gid) * 256 + long(lid);
    float local_max = 0.0f;
    float local_lnorm = 0.0f;

    if (a < long(p.n_act)) {
        long off = a * p.n_tot;
        float log_mrf[32];
        if (p.use_mrf) {
            float h_norm[32];
            for (int k = 0; k < p.n_tot; ++k) h_norm[k] = 0.0f;
            int pos = act_pos[a];
            for (int m = 0; m < p.m_nb; ++m) {
                int nbr = act_map[pos + nb_steps[m]];
                if (nbr >= 0) {
                    float wm = w_nb[m];
                    const device float* qn = q_vox + long(nbr) * p.n_tot;
                    for (int k = 0; k < p.n_tot; ++k) h_norm[k] += wm * qn[k];
                }
            }
            float inv_den = inv_nb_den[a];
            for (int k = 0; k < p.n_tot; ++k) h_norm[k] *= inv_den;
            for (int l = 0; l < p.n_tot; ++l) {
                float acc = 0.0f;
                const device float* drow = delta_mat + l * p.n_tot;
                for (int k = 0; k < p.n_tot; ++k) acc += drow[k] * h_norm[k];
                log_mrf[l] = -p.mrf_beta * acc;
            }
            float lse_m = reg_lse_msl(log_mrf, p.n_tot);
            for (int l = 0; l < p.n_tot; ++l) log_mrf[l] -= lse_m;
        } else {
            for (int l = 0; l < p.n_tot; ++l) log_mrf[l] = 0.0f;
        }

        float log_pi_mod[32];
        for (int l = 0; l < p.n_tot; ++l) {
            float pv = pi_vox[off + l];
            log_pi_mod[l] = (pv > 1e-4f ? log(max(pv, 1e-6f)) : -60.0f) + log_tau[l];
        }
        float lse_pi = reg_lse_msl(log_pi_mod, p.n_tot);

        float log_unnorm[32];
        uint pbits = p.has_plato ? uint(plato_mask[a]) : 0u;
        if (pbits != 0u) {
            for (int l = 0; l < p.n_tot; ++l) {
                log_unnorm[l] = (l < p.k_pure && ((pbits & (1u << uint(l))) != 0u)) ? 0.0f : -50.0f;
            }
        } else {
            float one_m_w = 1.0f - p.w_pr;
            for (int l = 0; l < p.n_tot; ++l) {
                float lp = log_pi_mod[l] - lse_pi;
                if (p.has_dist) lp += log_dist[off + l];
                log_unnorm[l] = (p.w_pr * lp + one_m_w * (log_ll[off + l] + log_mrf[l])) * p.inv_temp;
            }
        }

        float lse_u = reg_lse_msl(log_unnorm, p.n_tot);
        local_lnorm = lse_u;

        float q_u[32];
        float q_sum = 0.0f;
        float one_m_damp = 1.0f - p.damp;
        for (int l = 0; l < p.n_tot; ++l) {
            float q_new = exp(log_unnorm[l] - lse_u);
            float qu = (p.iteration > 0) ? (one_m_damp * q_vox[off + l] + p.damp * q_new) : q_new;
            q_u[l] = qu;
            q_sum += qu;
        }
        float inv_qs = 1.0f / max(q_sum, 1e-6f);
        for (int l = 0; l < p.n_tot; ++l) {
            float qf = q_u[l] * inv_qs;
            float diff = abs(qf - q_vox[off + l]);
            if (diff > local_max) local_max = diff;
            q_out[off + l] = qf;
        }
    }

    s_max[lid] = local_max;
    s_sum[lid] = local_lnorm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            if (s_max[lid + s] > s_max[lid]) s_max[lid] = s_max[lid + s];
            s_sum[lid] += s_sum[lid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) {
        block_max[gid] = s_max[0];
        block_lnorm[gid] = s_sum[0];
    }
}
)MSL";

struct QuadParams {
    int n_vox;
    int n_chan;
    int n_quad;
    int sp_ma;
    int sp_mb;
    int sp_va;
    int sp_vb;
    float var_floor;
};

struct MrfEstepParams {
    int n_act;
    int n_tot;
    int k_pure;
    int m_nb;
    int use_mrf;
    int has_dist;
    int has_plato;
    int iteration;
    float mrf_beta;
    float w_pr;
    float inv_temp;
    float damp;
};

}  // namespace

std::tuple<at::Tensor, at::Tensor> socrates_fused_quadrature_diag_mps(
    at::Tensor y_t, at::Tensor ma_t, bool sp_ma, at::Tensor mb_t, bool sp_mb,
    at::Tensor va_t, bool sp_va, at::Tensor vb_t, bool sp_vb,
    at::Tensor alpha_q_t, at::Tensor log_wq_t, double var_floor_d) {
    auto y = y_t.to(at::kFloat).contiguous();
    const int64_t n_vox = y.size(0);
    auto log_prob_out = at::empty({n_vox}, y.options());
    auto alpha_out = at::empty({n_vox}, y.options());
    if (n_vox <= 0) return std::make_tuple(log_prob_out, alpha_out);

    auto ma = ma_t.to(at::kFloat).contiguous();
    auto mb = mb_t.to(at::kFloat).contiguous();
    auto va = va_t.to(at::kFloat).contiguous();
    auto vb = vb_t.to(at::kFloat).contiguous();
    auto alpha_q = alpha_q_t.to(at::kFloat).contiguous();
    auto log_wq = log_wq_t.to(at::kFloat).contiguous();

    QuadParams p{
        static_cast<int>(n_vox), static_cast<int>(y.size(1)), static_cast<int>(alpha_q.size(0)),
        sp_ma ? 1 : 0, sp_mb ? 1 : 0, sp_va ? 1 : 0, sp_vb ? 1 : 0, static_cast<float>(var_floor_d)};
    id<MTLComputePipelineState> pso = mps::get_pso("socrates_3d", kSocrates3DMSL, "socrates_quad_diag_kern");
    at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();

    at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
        @autoreleasepool {
            id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
            mps::set_tensor(enc, y, 0);
            mps::set_tensor(enc, ma, 1);
            mps::set_tensor(enc, mb, 2);
            mps::set_tensor(enc, va, 3);
            mps::set_tensor(enc, vb, 4);
            mps::set_tensor(enc, alpha_q, 5);
            mps::set_tensor(enc, log_wq, 6);
            mps::set_tensor(enc, log_prob_out, 7);
            mps::set_tensor(enc, alpha_out, 8);
            mps::set_scalar(enc, p, 9);
            mps::dispatch_1d(enc, pso, static_cast<NSUInteger>(n_vox), 256);
        }
    });
    return std::make_tuple(log_prob_out, alpha_out);
}

std::tuple<at::Tensor, at::Tensor> socrates_fused_quadrature_chol_mps(
    at::Tensor y_t, at::Tensor ma_t, bool sp_ma, at::Tensor mb_t, bool sp_mb,
    at::Tensor inv_chol_q_t, at::Tensor log_norm_q_t,
    at::Tensor alpha_q_t, at::Tensor log_wq_t) {
    auto y = y_t.to(at::kFloat).contiguous();
    const int64_t n_vox = y.size(0);
    TORCH_CHECK(y.size(1) <= 16, "MPS Cholesky quadrature supports up to 16 channels");
    auto log_prob_out = at::empty({n_vox}, y.options());
    auto alpha_out = at::empty({n_vox}, y.options());
    if (n_vox <= 0) return std::make_tuple(log_prob_out, alpha_out);

    auto ma = ma_t.to(at::kFloat).contiguous();
    auto mb = mb_t.to(at::kFloat).contiguous();
    auto inv_chol_q = inv_chol_q_t.to(at::kFloat).contiguous();
    auto log_norm_q = log_norm_q_t.to(at::kFloat).contiguous();
    auto alpha_q = alpha_q_t.to(at::kFloat).contiguous();
    auto log_wq = log_wq_t.to(at::kFloat).contiguous();

    QuadParams p{
        static_cast<int>(n_vox), static_cast<int>(y.size(1)), static_cast<int>(alpha_q.size(0)),
        sp_ma ? 1 : 0, sp_mb ? 1 : 0, 0, 0, 0.0f};
    id<MTLComputePipelineState> pso = mps::get_pso("socrates_3d", kSocrates3DMSL, "socrates_quad_chol_kern");
    at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();

    at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
        @autoreleasepool {
            id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
            mps::set_tensor(enc, y, 0);
            mps::set_tensor(enc, ma, 1);
            mps::set_tensor(enc, mb, 2);
            mps::set_tensor(enc, inv_chol_q, 3);
            mps::set_tensor(enc, log_norm_q, 4);
            mps::set_tensor(enc, alpha_q, 5);
            mps::set_tensor(enc, log_wq, 6);
            mps::set_tensor(enc, log_prob_out, 7);
            mps::set_tensor(enc, alpha_out, 8);
            mps::set_scalar(enc, p, 9);
            mps::dispatch_1d(enc, pso, static_cast<NSUInteger>(n_vox), 256);
        }
    });
    return std::make_tuple(log_prob_out, alpha_out);
}

std::tuple<at::Tensor, at::Tensor> socrates_active_mrf_estep_mps(
    at::Tensor q_vox, at::Tensor q_out_vox,
    at::Tensor pi_vox, at::Tensor log_ll_vox, at::Tensor log_tau,
    at::Tensor log_dist_vox_opt, at::Tensor plato_mask_u32_opt,
    at::Tensor act_map, at::Tensor act_pos, at::Tensor nb_steps,
    at::Tensor w_nb, at::Tensor inv_nb_denom, at::Tensor delta_mat,
    int64_t k_pure, bool use_mrf, double mrf_beta,
    double w_pr, double temp, double damp, int64_t iteration) {
    const int64_t n_act = q_vox.size(0);
    const int n_tot = static_cast<int>(q_vox.size(1));
    TORCH_CHECK(n_tot > 0 && n_tot <= 32, "socrates_active_mrf_estep_mps supports 1..32 classes");
    const int64_t n_blocks = std::max<int64_t>(1, (n_act + 255) / 256);
    auto block_max = at::empty({n_blocks}, q_vox.options());
    auto block_lnorm = at::empty({n_blocks}, q_vox.options());
    if (n_act <= 0) return std::make_tuple(block_max, block_lnorm);

    const bool has_dist = log_dist_vox_opt.defined() && log_dist_vox_opt.numel() > 0;
    const bool has_plato = plato_mask_u32_opt.defined() && plato_mask_u32_opt.numel() > 0;
    MrfEstepParams p{
        static_cast<int>(n_act), n_tot, static_cast<int>(k_pure),
        use_mrf ? static_cast<int>(nb_steps.numel()) : 0,
        use_mrf ? 1 : 0, has_dist ? 1 : 0, has_plato ? 1 : 0, static_cast<int>(iteration),
        static_cast<float>(mrf_beta), static_cast<float>(w_pr),
        1.0f / static_cast<float>(temp), static_cast<float>(damp)};

    id<MTLComputePipelineState> pso = mps::get_pso("socrates_3d", kSocrates3DMSL, "socrates_active_mrf_estep_kern");
    at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();

    at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
        @autoreleasepool {
            id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
            mps::set_tensor(enc, q_vox, 0);
            mps::set_tensor(enc, q_out_vox, 1);
            mps::set_tensor(enc, pi_vox, 2);
            mps::set_tensor(enc, log_ll_vox, 3);
            mps::set_tensor(enc, log_tau, 4);
            mps::set_tensor(enc, log_dist_vox_opt, 5);
            mps::set_tensor(enc, plato_mask_u32_opt, 6);
            mps::set_tensor(enc, act_map, 7);
            mps::set_tensor(enc, act_pos, 8);
            mps::set_tensor(enc, nb_steps, 9);
            mps::set_tensor(enc, w_nb, 10);
            mps::set_tensor(enc, inv_nb_denom, 11);
            mps::set_tensor(enc, delta_mat, 12);
            mps::set_tensor(enc, block_max, 13);
            mps::set_tensor(enc, block_lnorm, 14);
            mps::set_scalar(enc, p, 15);
            mps::dispatch_groups_1d(enc, pso, static_cast<NSUInteger>(n_blocks), 256);
        }
    });
    return std::make_tuple(block_max, block_lnorm);
}

}  // namespace antstorch

#endif  // ANTSTORCH_WITH_MPS
