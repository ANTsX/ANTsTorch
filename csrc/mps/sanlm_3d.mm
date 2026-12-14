#if defined(ANTSTORCH_WITH_MPS)

#include "mps/mps_common.h"
#include "ops.h"

#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>

#include <algorithm>
#include <vector>

namespace antstorch {

namespace {

constexpr const char* kSanlm3DMSL = R"MSL(
#include <metal_stdlib>
using namespace metal;

inline float sanlm_inf_msl() {
    return as_type<float>(0x7f800000u);
}

inline float chbevl_msl(float x, thread const float* coeff, int len) {
    float b0 = coeff[0];
    float b1 = 0.0f;
    float b2 = 0.0f;
    for (int i = 1; i < len; ++i) {
        b2 = b1;
        b1 = b0;
        b0 = fma(x, b1, coeff[i] - b2);
    }
    return 0.5f * (b0 - b2);
}

inline float cephes_i0e_msl(float raw_x) {
    float x = abs(raw_x);
    if (x <= 8.0f) {
        const float coeff_a[18] = {
            -1.30002500998624804212e-8f, 6.04699502254191894932e-8f,
            -2.67079385394061173391e-7f, 1.11738753912010371815e-6f,
            -4.41673835845875056359e-6f, 1.64484480707288970893e-5f,
            -5.75419501008210370398e-5f, 1.88502885095841655729e-4f,
            -5.76375574538582365885e-4f, 1.63947561694133579842e-3f,
            -4.32430999505057594430e-3f, 1.05464603945949983183e-2f,
            -2.37374148058994688156e-2f, 4.93052842396707084878e-2f,
            -9.49010970480476444210e-2f, 1.71620901522208775349e-1f,
            -3.04682672343198398683e-1f, 6.76795274409476084995e-1f
        };
        return chbevl_msl(0.5f * x - 2.0f, coeff_a, 18);
    }
    const float coeff_b[7] = {
        3.39623202570838634515e-9f, 2.26666899049817806459e-8f,
        2.04891858946906374183e-7f, 2.89137052083475648297e-6f,
        6.88975834691682398426e-5f, 3.36911647825569408990e-3f,
        8.04490411014108831608e-1f
    };
    return chbevl_msl(32.0f / x - 2.0f, coeff_b, 7) / sqrt(x);
}

inline float cephes_i1e_msl(float raw_x) {
    float x = abs(raw_x);
    float out = 0.0f;
    if (x <= 8.0f) {
        const float coeff_a[17] = {
            9.38153738649577178388e-9f, -4.44505912879632808065e-8f,
            2.00329475355213526229e-7f, -8.56872026469545474066e-7f,
            3.47025130813767847674e-6f, -1.32731636560394358279e-5f,
            4.78156510755005422638e-5f, -1.61760815825896745588e-4f,
            5.12285956168575772895e-4f, -1.51357245063125314899e-3f,
            4.15642294431288815669e-3f, -1.05640848946261981558e-2f,
            2.47264490306265168283e-2f, -5.29459812080949914269e-2f,
            1.02643658689847095384e-1f, -1.76416518357834055153e-1f,
            2.52587186443633654823e-1f
        };
        out = chbevl_msl(0.5f * x - 2.0f, coeff_a, 17) * x;
    } else {
        const float coeff_b[7] = {
            -3.83538038596423702205e-9f, -2.63146884688951950684e-8f,
            -2.51223623787020892529e-7f, -3.88256480887769039346e-6f,
            -1.10588938762623716291e-4f, -9.76109749136146840777e-3f,
            7.78576235018280120474e-1f
        };
        out = chbevl_msl(32.0f / x - 2.0f, coeff_b, 7) / sqrt(x);
    }
    return raw_x < 0.0f ? -out : out;
}

kernel void cephes_i0e_kern(
    const device float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant long& n [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (long(tid) < n) out[tid] = cephes_i0e_msl(x[tid]);
}

kernel void cephes_i1e_kern(
    const device float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant long& n [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (long(tid) < n) out[tid] = cephes_i1e_msl(x[tid]);
}

kernel void sanlm_rician_cf_kern(
    const device float* snr [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant long& n [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (long(tid) >= n) return;
    float s = snr[tid];
    float z = s * s;
    float zq = 0.25f * z;
    float i0 = cephes_i0e_msl(zq);
    float i1 = cephes_i1e_msl(zq);
    float part = (2.0f + z) * i0 + z * i1;
    float val = 2.0f + z - 0.39269908169872415481f * (part * part);
    out[tid] = (val >= 0.001f && val <= 10.0f) ? val : 1.0f;
}

struct SanlmParams {
    int B;
    int nz;
    int ny;
    int nx;
    int pz;
    int py;
    int px;
    int rz;
    int ry;
    int rx;
    int cz0;
    int cz_slab_len;
    int oz0;
    int oz_slab_len;
    int num_search;
    int use_mask128;
    float eps;
    float mean_th;
    float mean_inv;
    float var_th;
    float var_inv;
};

kernel void sanlm_min_dist_mask_3d(
    const device float* tensor [[buffer(0)]],
    const device float* mean_t [[buffer(1)]],
    const device float* var_t [[buffer(2)]],
    const device float* local_noise_var [[buffer(3)]],
    const device float* max_val [[buffer(4)]],
    const device int* search_offs [[buffer(5)]],
    device float* min_dist_out [[buffer(6)]],
    device uint4* match_mask_out [[buffer(7)]],
    constant SanlmParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    long plane = long(p.ny) * long(p.nx);
    long vol = long(p.nz) * plane;
    long total = long(p.B) * vol;
    long tid = long(gid);
    if (tid >= total) return;

    float c_var = var_t[tid];
    if (!(c_var > p.eps * p.var_th)) {
        min_dist_out[tid] = sanlm_inf_msl();
        if (p.use_mask128) match_mask_out[tid] = uint4(0u, 0u, 0u, 0u);
        return;
    }

    int b = int(tid / vol);
    long rem = tid - long(b) * vol;
    int cz = int(rem / plane);
    long rem2 = rem - long(cz) * plane;
    int cy = int(rem2 / long(p.nx));
    int cx = int(rem2 - long(cy) * long(p.nx));
    long b_off = long(b) * vol;

    float c_mean = mean_t[tid];
    float mval = max_val[b];
    float c_inv_diff = mval - c_mean;
    float best = sanlm_inf_msl();
    uint m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;

    for (int m = 0; m < p.num_search; ++m) {
        int sz = cz + search_offs[3 * m];
        int sy = cy + search_offs[3 * m + 1];
        int sx = cx + search_offs[3 * m + 2];
        if (sz < 0 || sz >= p.nz || sy < 0 || sy >= p.ny || sx < 0 || sx >= p.nx) continue;
        long s_idx = b_off + long(sz) * plane + long(sy) * long(p.nx) + long(sx);
        float s_in = tensor[s_idx];
        float s_mean = mean_t[s_idx];
        float s_var = var_t[s_idx];
        if (!(s_in > 0.0f && s_mean > p.eps && s_var > p.eps)) continue;

        float vr = c_var / s_var;
        if (!(vr > p.var_th && vr < p.var_inv)) continue;
        float mr = c_mean / s_mean;
        float mri = c_inv_diff / (mval - s_mean);
        if (!((mr > p.mean_th && mr < p.mean_inv) || (mri > p.mean_th && mri < p.mean_inv))) continue;

        if (p.use_mask128) {
            int limb = m >> 5;
            uint bit = 1u << uint(m & 31);
            if (limb == 0) m0 |= bit;
            else if (limb == 1) m1 |= bit;
            else if (limb == 2) m2 |= bit;
            else m3 |= bit;
        }
        float cand = local_noise_var[s_idx];
        if (cand < best) best = cand;
    }
    if (best == 0.0f) best = 1.0f;
    min_dist_out[tid] = best;
    if (p.use_mask128) match_mask_out[tid] = uint4(m0, m1, m2, m3);
}

// Threadgroup halo-tiled (4 x 4 x 16 = 256 threads, max halo brick 10 x 10 x 22 = 2200 floats x 2 = 17.6 KB)
[[max_total_threads_per_threadgroup(256)]]
kernel void sanlm_center_est_tiled_3d(
    const device float* res [[buffer(0)]],
    const device float* val_img [[buffer(1)]],
    const device float* min_dist [[buffer(2)]],
    const device uint4* match_mask [[buffer(3)]],
    const device uchar* c_valid_u8 [[buffer(4)]],
    const device int* search_offs [[buffer(5)]],
    device float* est_slab [[buffer(6)]],
    device float* sw_mask_slab [[buffer(7)]],
    constant SanlmParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]
) {
    threadgroup float s_res[2200];
    threadgroup float s_val[2200];

    const int hr_z = p.rz + p.pz;
    const int hr_y = p.ry + p.py;
    const int hr_x = p.rx + p.px;
    const int hz = 4 + 2 * hr_z;
    const int hy = 4 + 2 * hr_y;
    const int hx = 16 + 2 * hr_x;
    const int h_plane = hy * hx;
    const int h_vol = hz * h_plane;

    const int tiles_z = (p.cz_slab_len + 3) / 4;
    const int b = int(tgid.z) / tiles_z;
    const int tz = int(tgid.z) % tiles_z;
    if (b >= p.B) return;

    const int tile_cz0 = p.cz0 + tz * 4;
    const int tile_cy0 = int(tgid.y) * 4;
    const int tile_cx0 = int(tgid.x) * 16;

    const long plane = long(p.ny) * long(p.nx);
    const long vol = long(p.nz) * plane;
    const long b_off = long(b) * vol;

    for (int idx = int(lid); idx < h_vol; idx += 256) {
        int lhx = idx % hx;
        int tmp = idx / hx;
        int lhy = tmp % hy;
        int lhz = tmp / hy;
        int gz = tile_cz0 - hr_z + lhz;
        int gy = tile_cy0 - hr_y + lhy;
        int gx = tile_cx0 - hr_x + lhx;
        if (gz >= 0 && gz < p.nz && gy >= 0 && gy < p.ny && gx >= 0 && gx < p.nx) {
            long g_idx = b_off + long(gz) * plane + long(gy) * long(p.nx) + long(gx);
            s_res[idx] = res[g_idx];
            s_val[idx] = val_img[g_idx];
        } else {
            s_res[idx] = 0.0f;
            s_val[idx] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int lx = int(lid & 15u);
    const int ly = int((lid >> 4u) & 3u);
    const int lz = int(lid >> 6u);
    const int cz = tile_cz0 + lz;
    const int cy = tile_cy0 + ly;
    const int cx = tile_cx0 + lx;
    const int local_cz = cz - p.cz0;
    if (local_cz >= p.cz_slab_len || cz >= p.nz || cy >= p.ny || cx >= p.nx) return;

    const long c_idx = b_off + long(cz) * plane + long(cy) * long(p.nx) + long(cx);
    const int pz_sz = 2 * p.pz + 1;
    const int py_sz = 2 * p.py + 1;
    const int px_sz = 2 * p.px + 1;
    const int num_patch = pz_sz * py_sz * px_sz;

    float est[27];
    for (int k = 0; k < num_patch; ++k) est[k] = 0.0f;

    float md = min_dist[c_idx];
    float sum_w = 0.0f;
    float max_w = 0.0f;
    const int c_hz = lz + hr_z;
    const int c_hy = ly + hr_y;
    const int c_hx = lx + hr_x;

    if (isfinite(md)) {
        uint4 mask4 = match_mask[c_idx];
        uint limbs[4] = {mask4.x, mask4.y, mask4.z, mask4.w};
        for (int limb_i = 0; limb_i < 4; ++limb_i) {
            uint bits = limbs[limb_i];
            while (bits != 0u) {
                int bit = ctz(bits);
                bits &= (bits - 1u);
                int m = (limb_i << 5) + bit;
                int dz = search_offs[3 * m];
                int dy = search_offs[3 * m + 1];
                int dx = search_offs[3 * m + 2];

                int oz_lo = max(-p.pz, (dz < 0 ? -dz : 0) - cz);
                int oz_hi = min(p.pz, min(p.nz, p.nz - dz) - 1 - cz);
                int oy_lo = max(-p.py, (dy < 0 ? -dy : 0) - cy);
                int oy_hi = min(p.py, min(p.ny, p.ny - dy) - 1 - cy);
                int ox_lo = max(-p.px, (dx < 0 ? -dx : 0) - cx);
                int ox_hi = min(p.px, min(p.nx, p.nx - dx) - 1 - cx);
                int cnt_diff = (oz_hi - oz_lo + 1) * (oy_hi - oy_lo + 1) * (ox_hi - ox_lo + 1);

                float sum_diff = 0.0f;
                for (int poz = oz_lo; poz <= oz_hi; ++poz) {
                    int cz_s = (c_hz + poz) * h_plane;
                    int sz_s = (c_hz + dz + poz) * h_plane;
                    for (int poy = oy_lo; poy <= oy_hi; ++poy) {
                        int cy_s = cz_s + (c_hy + poy) * hx + c_hx;
                        int sy_s = sz_s + (c_hy + dy + poy) * hx + (c_hx + dx);
                        for (int pox = ox_lo; pox <= ox_hi; ++pox) {
                            float d = s_res[sy_s + pox] - s_res[cy_s + pox];
                            sum_diff += d * d;
                        }
                    }
                }

                float avg_dist = sum_diff / float(cnt_diff);
                if (avg_dist <= 3.0f * md) {
                    float w = exp(-avg_dist / md);
                    if (w > max_w) max_w = w;
                    sum_w += w;
                    for (int poz = oz_lo; poz <= oz_hi; ++poz) {
                        int sz_s = (c_hz + dz + poz) * h_plane;
                        int nz_i = (poz + p.pz) * py_sz;
                        for (int poy = oy_lo; poy <= oy_hi; ++poy) {
                            int sy_s = sz_s + (c_hy + dy + poy) * hx + (c_hx + dx);
                            int nxy_i = (nz_i + (poy + p.py)) * px_sz + p.px;
                            for (int pox = ox_lo; pox <= ox_hi; ++pox) {
                                est[nxy_i + pox] += w * s_val[sy_s + pox];
                            }
                        }
                    }
                }
            }
        }
    }

    bool c_v = (c_valid_u8[c_idx] != 0);
    float mw = (!c_v || max_w == 0.0f) ? 1.0f : max_w;
    sum_w += mw;
    int czp_lo = max(-p.pz, -cz), czp_hi = min(p.pz, p.nz - 1 - cz);
    int cyp_lo = max(-p.py, -cy), cyp_hi = min(p.py, p.ny - 1 - cy);
    int cxp_lo = max(-p.px, -cx), cxp_hi = min(p.px, p.nx - 1 - cx);
    for (int poz = czp_lo; poz <= czp_hi; ++poz) {
        int cz_s = (c_hz + poz) * h_plane;
        int nz_i = (poz + p.pz) * py_sz;
        for (int poy = cyp_lo; poy <= cyp_hi; ++poy) {
            int cy_s = cz_s + (c_hy + poy) * hx + c_hx;
            int nxy_i = (nz_i + (poy + p.py)) * px_sz + p.px;
            for (int pox = cxp_lo; pox <= cxp_hi; ++pox) {
                est[nxy_i + pox] += mw * s_val[cy_s + pox];
            }
        }
    }

    long slab_vol = long(p.cz_slab_len) * plane;
    long slab_sp = long(local_cz) * plane + long(cy) * long(p.nx) + long(cx);
    if (sum_w > 0.0f) {
        float inv_sw = 1.0f / max(sum_w, 1e-12f);
        sw_mask_slab[long(b) * slab_vol + slab_sp] = 1.0f;
        for (int k = 0; k < num_patch; ++k) {
            est_slab[(long(b) * long(num_patch) + long(k)) * slab_vol + slab_sp] = est[k] * inv_sw;
        }
    } else {
        sw_mask_slab[long(b) * slab_vol + slab_sp] = 0.0f;
        for (int k = 0; k < num_patch; ++k) {
            est_slab[(long(b) * long(num_patch) + long(k)) * slab_vol + slab_sp] = 0.0f;
        }
    }
}

kernel void sanlm_gather_output_slab_3d(
    const device float* est_slab [[buffer(0)]],
    const device float* sw_mask_slab [[buffer(1)]],
    device float* output_out [[buffer(2)]],
    device float* count_out [[buffer(3)]],
    constant SanlmParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    long plane = long(p.ny) * long(p.nx);
    long out_slab_vol = long(p.oz_slab_len) * plane;
    long total = long(p.B) * out_slab_vol;
    long tid = long(gid);
    if (tid >= total) return;

    int b = int(tid / out_slab_vol);
    long rem = tid - long(b) * out_slab_vol;
    int local_oz = int(rem / plane);
    int oz = p.oz0 + local_oz;
    long rem2 = rem - long(local_oz) * plane;
    int oy = int(rem2 / long(p.nx));
    int ox = int(rem2 - long(oy) * long(p.nx));

    int pz_sz = 2 * p.pz + 1;
    int py_sz = 2 * p.py + 1;
    int px_sz = 2 * p.px + 1;
    int num_patch = pz_sz * py_sz * px_sz;
    long cz_slab_vol = long(p.cz_slab_len) * plane;

    float acc_out = 0.0f;
    float acc_cnt = 0.0f;
    for (int poz = -p.pz; poz <= p.pz; ++poz) {
        int cz = oz - poz;
        if (cz < 0 || cz >= p.nz) continue;
        long z_off = long(cz - p.cz0) * plane;
        int nz_i = (poz + p.pz) * py_sz;
        for (int poy = -p.py; poy <= p.py; ++poy) {
            int cy = oy - poy;
            if (cy < 0 || cy >= p.ny) continue;
            long yz_off = z_off + long(cy) * long(p.nx);
            int nxy_i = (nz_i + (poy + p.py)) * px_sz;
            for (int pox = -p.px; pox <= p.px; ++pox) {
                int cx = ox - pox;
                if (cx < 0 || cx >= p.nx) continue;
                long c_sp = yz_off + long(cx);
                int k = nxy_i + (pox + p.px);
                acc_out += est_slab[(long(b) * long(num_patch) + long(k)) * cz_slab_vol + c_sp];
                acc_cnt += sw_mask_slab[long(b) * cz_slab_vol + c_sp];
            }
        }
    }
    long out_idx = (long(b) * long(p.nz) + long(oz)) * plane + long(oy) * long(p.nx) + long(ox);
    output_out[out_idx] = acc_out;
    count_out[out_idx] = acc_cnt;
}
)MSL";

struct SanlmParams {
    int B;
    int nz;
    int ny;
    int nx;
    int pz;
    int py;
    int px;
    int rz;
    int ry;
    int rx;
    int cz0;
    int cz_slab_len;
    int oz0;
    int oz_slab_len;
    int num_search;
    int use_mask128;
    float eps;
    float mean_th;
    float mean_inv;
    float var_th;
    float var_inv;
};

at::Tensor launch_unary_f32_mps(at::Tensor x_in, const char* kernel_name) {
    auto x = x_in.to(at::kFloat).contiguous();
    auto out = at::empty_like(x);
    const int64_t n = x.numel();
    if (n <= 0) return out;
    id<MTLComputePipelineState> pso = mps::get_pso("sanlm_3d", kSanlm3DMSL, kernel_name);
    at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
    at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
        @autoreleasepool {
            id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
            mps::set_tensor(enc, x, 0);
            mps::set_tensor(enc, out, 1);
            mps::set_scalar(enc, n, 2);
            mps::dispatch_1d(enc, pso, static_cast<NSUInteger>(n), 256);
        }
    });
    return out;
}

}  // namespace

at::Tensor cephes_i0e_mps(at::Tensor x) {
    return launch_unary_f32_mps(x, "cephes_i0e_kern");
}

at::Tensor cephes_i1e_mps(at::Tensor x) {
    return launch_unary_f32_mps(x, "cephes_i1e_kern");
}

at::Tensor sanlm_rician_cf_mps(at::Tensor snr) {
    return launch_unary_f32_mps(snr, "sanlm_rician_cf_kern");
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> sanlm_denoise_core_3d_mps(
    at::Tensor tensor_t, at::Tensor mean_t_in, at::Tensor var_t_in, at::Tensor res_in,
    at::Tensor local_noise_var_in, at::Tensor val_img_in, at::Tensor c_valid_u8_in, at::Tensor max_val_in,
    int64_t pz_i, int64_t py_i, int64_t px_i, int64_t rz_i, int64_t ry_i, int64_t rx_i,
    double epsilon_d, double mean_thresh_d, double var_thresh_d) {
    auto tensor = tensor_t.contiguous();
    auto mean_t = mean_t_in.contiguous();
    auto var_t = var_t_in.contiguous();
    auto res_t = res_in.contiguous();
    auto lnv_t = local_noise_var_in.contiguous();
    auto val_t = val_img_in.contiguous();
    auto cv_t = (c_valid_u8_in.scalar_type() == at::kByte)
                    ? c_valid_u8_in.contiguous()
                    : c_valid_u8_in.to(at::kByte).contiguous();
    auto mv_t = max_val_in.reshape({tensor.size(0)}).to(at::kFloat).contiguous();

    const int B = static_cast<int>(tensor.size(0));
    const int nz = static_cast<int>(tensor.size(2));
    const int ny = static_cast<int>(tensor.size(3));
    const int nx = static_cast<int>(tensor.size(4));
    const int pz = static_cast<int>(pz_i), py = static_cast<int>(py_i), px = static_cast<int>(px_i);
    const int rz = static_cast<int>(rz_i), ry = static_cast<int>(ry_i), rx = static_cast<int>(rx_i);
    TORCH_CHECK(pz <= 1 && py <= 1 && px <= 1 && rz <= 2 && ry <= 2 && rx <= 2,
                "Tiled MPS SANLM requires p_rad <= 1 and r_rad <= 2");

    std::vector<int32_t> offs;
    for (int dz = -rz; dz <= rz; ++dz) {
        for (int dy = -ry; dy <= ry; ++dy) {
            for (int dx = -rx; dx <= rx; ++dx) {
                if (dz == 0 && dy == 0 && dx == 0) continue;
                offs.push_back(dz);
                offs.push_back(dy);
                offs.push_back(dx);
            }
        }
    }
    const int num_search = static_cast<int>(offs.size() / 3);
    auto offs_cpu = at::empty({static_cast<int64_t>(offs.size())}, at::TensorOptions().dtype(at::kInt));
    std::memcpy(offs_cpu.data_ptr<int32_t>(), offs.data(), offs.size() * sizeof(int32_t));
    auto offs_mps = offs_cpu.to(tensor.device()).contiguous();

    auto output = at::empty_like(tensor);
    auto count = at::empty_like(tensor);
    auto min_dist = at::empty_like(tensor);
    const int64_t total = tensor.numel();
    if (total <= 0) return std::make_tuple(output, count, min_dist);

    auto match_mask_u32 = at::empty({total, 4}, tensor.options().dtype(at::kInt));
    const int num_patch = (2 * pz + 1) * (2 * py + 1) * (2 * px + 1);
    const int oz_step = 16;
    const int max_cz_len = std::min(nz, oz_step + 2 * pz);
    auto est_slab = at::empty({B, num_patch, max_cz_len, ny, nx}, tensor.options());
    auto sw_slab = at::empty({B, max_cz_len, ny, nx}, tensor.options());

    SanlmParams base_p{
        B, nz, ny, nx, pz, py, px, rz, ry, rx,
        0, 0, 0, 0, num_search, 1,
        static_cast<float>(epsilon_d),
        static_cast<float>(mean_thresh_d),
        1.0f / static_cast<float>(mean_thresh_d),
        static_cast<float>(var_thresh_d),
        1.0f / static_cast<float>(var_thresh_d)};

    id<MTLComputePipelineState> pso_md = mps::get_pso("sanlm_3d", kSanlm3DMSL, "sanlm_min_dist_mask_3d");
    id<MTLComputePipelineState> pso_ce = mps::get_pso("sanlm_3d", kSanlm3DMSL, "sanlm_center_est_tiled_3d");
    id<MTLComputePipelineState> pso_go = mps::get_pso("sanlm_3d", kSanlm3DMSL, "sanlm_gather_output_slab_3d");
    at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();

    at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
        @autoreleasepool {
            id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
            mps::set_tensor(enc, tensor, 0);
            mps::set_tensor(enc, mean_t, 1);
            mps::set_tensor(enc, var_t, 2);
            mps::set_tensor(enc, lnv_t, 3);
            mps::set_tensor(enc, mv_t, 4);
            mps::set_tensor(enc, offs_mps, 5);
            mps::set_tensor(enc, min_dist, 6);
            mps::set_tensor(enc, match_mask_u32, 7);
            mps::set_scalar(enc, base_p, 8);
            mps::dispatch_1d(enc, pso_md, static_cast<NSUInteger>(total), 256);

            const NSUInteger tiles_x = static_cast<NSUInteger>((nx + 15) / 16);
            const NSUInteger tiles_y = static_cast<NSUInteger>((ny + 3) / 4);

            for (int oz0 = 0; oz0 < nz; oz0 += oz_step) {
                const int oz_len = std::min(oz_step, nz - oz0);
                const int cz0 = std::max(0, oz0 - pz);
                const int cz1 = std::min(nz, oz0 + oz_len + pz);
                const int cz_len = cz1 - cz0;

                SanlmParams sp = base_p;
                sp.cz0 = cz0;
                sp.cz_slab_len = cz_len;
                sp.oz0 = oz0;
                sp.oz_slab_len = oz_len;

                const NSUInteger tiles_z = static_cast<NSUInteger>((cz_len + 3) / 4);
                [enc setComputePipelineState:pso_ce];
                mps::set_tensor(enc, res_t, 0);
                mps::set_tensor(enc, val_t, 1);
                mps::set_tensor(enc, min_dist, 2);
                mps::set_tensor(enc, match_mask_u32, 3);
                mps::set_tensor(enc, cv_t, 4);
                mps::set_tensor(enc, offs_mps, 5);
                mps::set_tensor(enc, est_slab, 6);
                mps::set_tensor(enc, sw_slab, 7);
                mps::set_scalar(enc, sp, 8);
                [enc dispatchThreadgroups:MTLSizeMake(tiles_x, tiles_y, static_cast<NSUInteger>(B) * tiles_z)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                const NSUInteger out_threads =
                    static_cast<NSUInteger>(B) * static_cast<NSUInteger>(oz_len) *
                    static_cast<NSUInteger>(ny) * static_cast<NSUInteger>(nx);
                mps::set_tensor(enc, est_slab, 0);
                mps::set_tensor(enc, sw_slab, 1);
                mps::set_tensor(enc, output, 2);
                mps::set_tensor(enc, count, 3);
                mps::set_scalar(enc, sp, 4);
                mps::dispatch_1d(enc, pso_go, out_threads, 256);
            }
        }
    });

    return std::make_tuple(output, count, min_dist);
}

}  // namespace antstorch

#endif  // ANTSTORCH_WITH_MPS
