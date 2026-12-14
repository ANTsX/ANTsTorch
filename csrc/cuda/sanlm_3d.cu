#if defined(ANTSTORCH_WITH_CUDA)

#include "bessel_cephes.h"
#include "ops.h"

#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace antstorch {

namespace {

__device__ __forceinline__ float sanlm_inf_cu() {
    return __int_as_float(0x7f800000);
}

__global__ void cephes_i0e_cu_kern(const float* __restrict__ x, float* __restrict__ out, int64_t n) {
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < n) out[tid] = cephes_i0e_f32(x[tid]);
}

__global__ void cephes_i1e_cu_kern(const float* __restrict__ x, float* __restrict__ out, int64_t n) {
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < n) out[tid] = cephes_i1e_f32(x[tid]);
}

__global__ void sanlm_rician_cf_cu_kern(const float* __restrict__ snr, float* __restrict__ out, int64_t n) {
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < n) out[tid] = rician_correction_factor_f32(snr[tid]);
}

__global__ void sanlm_min_dist_mask_cu_kern(
    const float* __restrict__ tensor,
    const float* __restrict__ mean_t,
    const float* __restrict__ var_t,
    const float* __restrict__ local_noise_var,
    const float* __restrict__ max_val,
    const int32_t* __restrict__ search_offs,
    float* __restrict__ min_dist_out,
    uint4* __restrict__ match_mask_out,
    int B, int nz, int ny, int nx, int num_search,
    float eps, float mean_th, float mean_inv, float var_th, float var_inv) {
    int64_t plane = static_cast<int64_t>(ny) * nx;
    int64_t vol = static_cast<int64_t>(nz) * plane;
    int64_t total = static_cast<int64_t>(B) * vol;
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;

    float c_var = var_t[tid];
    if (!(c_var > eps * var_th)) {
        min_dist_out[tid] = sanlm_inf_cu();
        match_mask_out[tid] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }

    int b = static_cast<int>(tid / vol);
    int64_t rem = tid - static_cast<int64_t>(b) * vol;
    int cz = static_cast<int>(rem / plane);
    int64_t rem2 = rem - static_cast<int64_t>(cz) * plane;
    int cy = static_cast<int>(rem2 / nx);
    int cx = static_cast<int>(rem2 - static_cast<int64_t>(cy) * nx);
    int64_t b_off = static_cast<int64_t>(b) * vol;

    float c_mean = mean_t[tid];
    float mval = max_val[b];
    float c_inv_diff = mval - c_mean;
    float best = sanlm_inf_cu();
    uint32_t m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;

    for (int m = 0; m < num_search; ++m) {
        int sz = cz + search_offs[3 * m];
        int sy = cy + search_offs[3 * m + 1];
        int sx = cx + search_offs[3 * m + 2];
        if (sz < 0 || sz >= nz || sy < 0 || sy >= ny || sx < 0 || sx >= nx) continue;
        int64_t s_idx = b_off + static_cast<int64_t>(sz) * plane + static_cast<int64_t>(sy) * nx + sx;
        float s_in = tensor[s_idx], s_mean = mean_t[s_idx], s_var = var_t[s_idx];
        if (!(s_in > 0.0f && s_mean > eps && s_var > eps)) continue;
        float vr = c_var / s_var;
        if (!(vr > var_th && vr < var_inv)) continue;
        float mr = c_mean / s_mean;
        float mri = c_inv_diff / (mval - s_mean);
        if (!((mr > mean_th && mr < mean_inv) || (mri > mean_th && mri < mean_inv))) continue;

        int limb = m >> 5;
        uint32_t bit = 1u << (m & 31);
        if (limb == 0) m0 |= bit;
        else if (limb == 1) m1 |= bit;
        else if (limb == 2) m2 |= bit;
        else m3 |= bit;

        float cand = local_noise_var[s_idx];
        if (cand < best) best = cand;
    }
    if (best == 0.0f) best = 1.0f;
    min_dist_out[tid] = best;
    match_mask_out[tid] = make_uint4(m0, m1, m2, m3);
}

__global__ void sanlm_center_est_tiled_cu_kern(
    const float* __restrict__ res,
    const float* __restrict__ val_img,
    const float* __restrict__ min_dist,
    const uint4* __restrict__ match_mask,
    const uint8_t* __restrict__ c_valid_u8,
    const int32_t* __restrict__ search_offs,
    float* __restrict__ est_slab,
    float* __restrict__ sw_mask_slab,
    int B, int nz, int ny, int nx,
    int pz, int py, int px, int rz, int ry, int rx,
    int cz0, int cz_slab_len) {
    __shared__ float s_res[2200];
    __shared__ float s_val[2200];

    const int hr_z = rz + pz, hr_y = ry + py, hr_x = rx + px;
    const int hz = 4 + 2 * hr_z, hy = 4 + 2 * hr_y, hx = 16 + 2 * hr_x;
    const int h_plane = hy * hx, h_vol = hz * h_plane;

    const int tiles_z = (cz_slab_len + 3) / 4;
    const int b = static_cast<int>(blockIdx.z) / tiles_z;
    const int tz = static_cast<int>(blockIdx.z) % tiles_z;
    if (b >= B) return;

    const int tile_cz0 = cz0 + tz * 4;
    const int tile_cy0 = static_cast<int>(blockIdx.y) * 4;
    const int tile_cx0 = static_cast<int>(blockIdx.x) * 16;
    const int64_t plane = static_cast<int64_t>(ny) * nx;
    const int64_t vol = static_cast<int64_t>(nz) * plane;
    const int64_t b_off = static_cast<int64_t>(b) * vol;

    const int lid = threadIdx.x;
    for (int idx = lid; idx < h_vol; idx += 256) {
        int lhx = idx % hx;
        int tmp = idx / hx;
        int lhy = tmp % hy;
        int lhz = tmp / hy;
        int gz = tile_cz0 - hr_z + lhz;
        int gy = tile_cy0 - hr_y + lhy;
        int gx = tile_cx0 - hr_x + lhx;
        if (gz >= 0 && gz < nz && gy >= 0 && gy < ny && gx >= 0 && gx < nx) {
            int64_t g_idx = b_off + static_cast<int64_t>(gz) * plane + static_cast<int64_t>(gy) * nx + gx;
            s_res[idx] = res[g_idx];
            s_val[idx] = val_img[g_idx];
        } else {
            s_res[idx] = 0.0f;
            s_val[idx] = 0.0f;
        }
    }
    __syncthreads();

    const int lx = lid & 15, ly = (lid >> 4) & 3, lz = lid >> 6;
    const int cz = tile_cz0 + lz, cy = tile_cy0 + ly, cx = tile_cx0 + lx;
    const int local_cz = cz - cz0;
    if (local_cz >= cz_slab_len || cz >= nz || cy >= ny || cx >= nx) return;

    const int64_t c_idx = b_off + static_cast<int64_t>(cz) * plane + static_cast<int64_t>(cy) * nx + cx;
    const int pz_sz = 2 * pz + 1, py_sz = 2 * py + 1, px_sz = 2 * px + 1;
    const int num_patch = pz_sz * py_sz * px_sz;

    float est[27];
    for (int k = 0; k < num_patch; ++k) est[k] = 0.0f;

    float md = min_dist[c_idx];
    float sum_w = 0.0f, max_w = 0.0f;
    const int c_hz = lz + hr_z, c_hy = ly + hr_y, c_hx = lx + hr_x;

    if (isfinite(md)) {
        uint4 mask4 = match_mask[c_idx];
        uint32_t limbs[4] = {mask4.x, mask4.y, mask4.z, mask4.w};
        for (int limb_i = 0; limb_i < 4; ++limb_i) {
            uint32_t bits = limbs[limb_i];
            while (bits != 0u) {
                int bit = __ffs(bits) - 1;
                bits &= (bits - 1u);
                int m = (limb_i << 5) + bit;
                int dz = search_offs[3 * m], dy = search_offs[3 * m + 1], dx = search_offs[3 * m + 2];

                int oz_lo = max(-pz, (dz < 0 ? -dz : 0) - cz);
                int oz_hi = min(pz, min(nz, nz - dz) - 1 - cz);
                int oy_lo = max(-py, (dy < 0 ? -dy : 0) - cy);
                int oy_hi = min(py, min(ny, ny - dy) - 1 - cy);
                int ox_lo = max(-px, (dx < 0 ? -dx : 0) - cx);
                int ox_hi = min(px, min(nx, nx - dx) - 1 - cx);
                int cnt_diff = (oz_hi - oz_lo + 1) * (oy_hi - oy_lo + 1) * (ox_hi - ox_lo + 1);

                float sum_diff = 0.0f;
                for (int poz = oz_lo; poz <= oz_hi; ++poz) {
                    int cz_s = (c_hz + poz) * h_plane, sz_s = (c_hz + dz + poz) * h_plane;
                    for (int poy = oy_lo; poy <= oy_hi; ++poy) {
                        int cy_s = cz_s + (c_hy + poy) * hx + c_hx;
                        int sy_s = sz_s + (c_hy + dy + poy) * hx + (c_hx + dx);
                        for (int pox = ox_lo; pox <= ox_hi; ++pox) {
                            float d = s_res[sy_s + pox] - s_res[cy_s + pox];
                            sum_diff += d * d;
                        }
                    }
                }
                float avg_dist = sum_diff / static_cast<float>(cnt_diff);
                if (avg_dist <= 3.0f * md) {
                    float w = expf(-avg_dist / md);
                    if (w > max_w) max_w = w;
                    sum_w += w;
                    for (int poz = oz_lo; poz <= oz_hi; ++poz) {
                        int sz_s = (c_hz + dz + poz) * h_plane;
                        int nz_i = (poz + pz) * py_sz;
                        for (int poy = oy_lo; poy <= oy_hi; ++poy) {
                            int sy_s = sz_s + (c_hy + dy + poy) * hx + (c_hx + dx);
                            int nxy_i = (nz_i + (poy + py)) * px_sz + px;
                            for (int pox = ox_lo; pox <= ox_hi; ++pox) {
                                est[nxy_i + pox] += w * s_val[sy_s + pox];
                            }
                        }
                    }
                }
            }
        }
    }

    float mw = (c_valid_u8[c_idx] == 0 || max_w == 0.0f) ? 1.0f : max_w;
    sum_w += mw;
    for (int poz = max(-pz, -cz); poz <= min(pz, nz - 1 - cz); ++poz) {
        int cz_s = (c_hz + poz) * h_plane;
        int nz_i = (poz + pz) * py_sz;
        for (int poy = max(-py, -cy); poy <= min(py, ny - 1 - cy); ++poy) {
            int cy_s = cz_s + (c_hy + poy) * hx + c_hx;
            int nxy_i = (nz_i + (poy + py)) * px_sz + px;
            for (int pox = max(-px, -cx); pox <= min(px, nx - 1 - cx); ++pox) {
                est[nxy_i + pox] += mw * s_val[cy_s + pox];
            }
        }
    }

    int64_t slab_vol = static_cast<int64_t>(cz_slab_len) * plane;
    int64_t slab_sp = static_cast<int64_t>(local_cz) * plane + static_cast<int64_t>(cy) * nx + cx;
    if (sum_w > 0.0f) {
        float inv_sw = 1.0f / fmaxf(sum_w, 1e-12f);
        sw_mask_slab[static_cast<int64_t>(b) * slab_vol + slab_sp] = 1.0f;
        for (int k = 0; k < num_patch; ++k) {
            est_slab[(static_cast<int64_t>(b) * num_patch + k) * slab_vol + slab_sp] = est[k] * inv_sw;
        }
    } else {
        sw_mask_slab[static_cast<int64_t>(b) * slab_vol + slab_sp] = 0.0f;
        for (int k = 0; k < num_patch; ++k) {
            est_slab[(static_cast<int64_t>(b) * num_patch + k) * slab_vol + slab_sp] = 0.0f;
        }
    }
}

__global__ void sanlm_gather_output_slab_cu_kern(
    const float* __restrict__ est_slab,
    const float* __restrict__ sw_mask_slab,
    float* __restrict__ output_out,
    float* __restrict__ count_out,
    int B, int nz, int ny, int nx,
    int cz0, int cz_slab_len, int oz0, int oz_slab_len,
    int pz, int py, int px) {
    int64_t plane = static_cast<int64_t>(ny) * nx;
    int64_t out_slab_vol = static_cast<int64_t>(oz_slab_len) * plane;
    int64_t total = static_cast<int64_t>(B) * out_slab_vol;
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;

    int b = static_cast<int>(tid / out_slab_vol);
    int64_t rem = tid - static_cast<int64_t>(b) * out_slab_vol;
    int local_oz = static_cast<int>(rem / plane);
    int oz = oz0 + local_oz;
    int64_t rem2 = rem - static_cast<int64_t>(local_oz) * plane;
    int oy = static_cast<int>(rem2 / nx);
    int ox = static_cast<int>(rem2 - static_cast<int64_t>(oy) * nx);

    int pz_sz = 2 * pz + 1, py_sz = 2 * py + 1, px_sz = 2 * px + 1;
    int num_patch = pz_sz * py_sz * px_sz;
    int64_t cz_slab_vol = static_cast<int64_t>(cz_slab_len) * plane;

    float acc_out = 0.0f, acc_cnt = 0.0f;
    for (int poz = -pz; poz <= pz; ++poz) {
        int cz = oz - poz;
        if (cz < 0 || cz >= nz) continue;
        int64_t z_off = static_cast<int64_t>(cz - cz0) * plane;
        int nz_i = (poz + pz) * py_sz;
        for (int poy = -py; poy <= py; ++poy) {
            int cy = oy - poy;
            if (cy < 0 || cy >= ny) continue;
            int64_t yz_off = z_off + static_cast<int64_t>(cy) * nx;
            int nxy_i = (nz_i + (poy + py)) * px_sz;
            for (int pox = -px; pox <= px; ++pox) {
                int cx = ox - pox;
                if (cx < 0 || cx >= nx) continue;
                int64_t c_sp = yz_off + cx;
                int k = nxy_i + (pox + px);
                acc_out += est_slab[(static_cast<int64_t>(b) * num_patch + k) * cz_slab_vol + c_sp];
                acc_cnt += sw_mask_slab[static_cast<int64_t>(b) * cz_slab_vol + c_sp];
            }
        }
    }
    int64_t out_idx = (static_cast<int64_t>(b) * nz + oz) * plane + static_cast<int64_t>(oy) * nx + ox;
    output_out[out_idx] = acc_out;
    count_out[out_idx] = acc_cnt;
}

}  // namespace

at::Tensor cephes_i0e_cuda(at::Tensor x_in) {
    auto x = x_in.to(at::kFloat).contiguous();
    auto out = at::empty_like(x);
    int64_t n = x.numel();
    if (n > 0) {
        cephes_i0e_cu_kern<<<static_cast<unsigned>((n + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
            x.data_ptr<float>(), out.data_ptr<float>(), n);
    }
    return out;
}

at::Tensor cephes_i1e_cuda(at::Tensor x_in) {
    auto x = x_in.to(at::kFloat).contiguous();
    auto out = at::empty_like(x);
    int64_t n = x.numel();
    if (n > 0) {
        cephes_i1e_cu_kern<<<static_cast<unsigned>((n + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
            x.data_ptr<float>(), out.data_ptr<float>(), n);
    }
    return out;
}

at::Tensor sanlm_rician_cf_cuda(at::Tensor snr_in) {
    auto snr = snr_in.to(at::kFloat).contiguous();
    auto out = at::empty_like(snr);
    int64_t n = snr.numel();
    if (n > 0) {
        sanlm_rician_cf_cu_kern<<<static_cast<unsigned>((n + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
            snr.data_ptr<float>(), out.data_ptr<float>(), n);
    }
    return out;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> sanlm_denoise_core_3d_cuda(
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

    int B = static_cast<int>(tensor.size(0));
    int nz = static_cast<int>(tensor.size(2)), ny = static_cast<int>(tensor.size(3)), nx = static_cast<int>(tensor.size(4));
    int pz = static_cast<int>(pz_i), py = static_cast<int>(py_i), px = static_cast<int>(px_i);
    int rz = static_cast<int>(rz_i), ry = static_cast<int>(ry_i), rx = static_cast<int>(rx_i);
    TORCH_CHECK(pz <= 1 && py <= 1 && px <= 1 && rz <= 2 && ry <= 2 && rx <= 2,
                "Tiled CUDA SANLM requires p_rad <= 1 and r_rad <= 2");

    std::vector<int32_t> offs;
    for (int dz = -rz; dz <= rz; ++dz)
        for (int dy = -ry; dy <= ry; ++dy)
            for (int dx = -rx; dx <= rx; ++dx) {
                if (dz == 0 && dy == 0 && dx == 0) continue;
                offs.push_back(dz); offs.push_back(dy); offs.push_back(dx);
            }
    int num_search = static_cast<int>(offs.size() / 3);
    auto offs_cpu = at::empty({static_cast<int64_t>(offs.size())}, at::TensorOptions().dtype(at::kInt));
    std::memcpy(offs_cpu.data_ptr<int32_t>(), offs.data(), offs.size() * sizeof(int32_t));
    auto offs_dev = offs_cpu.to(tensor.device()).contiguous();

    auto output = at::empty_like(tensor);
    auto count = at::empty_like(tensor);
    auto min_dist = at::empty_like(tensor);
    int64_t total = tensor.numel();
    if (total <= 0) return std::make_tuple(output, count, min_dist);

    auto match_mask = at::empty({total, 4}, tensor.options().dtype(at::kInt));
    int num_patch = (2 * pz + 1) * (2 * py + 1) * (2 * px + 1);
    int oz_step = 16;
    int max_cz_len = std::min(nz, oz_step + 2 * pz);
    auto est_slab = at::empty({B, num_patch, max_cz_len, ny, nx}, tensor.options());
    auto sw_slab = at::empty({B, max_cz_len, ny, nx}, tensor.options());

    auto stream = at::cuda::getCurrentCUDAStream();
    sanlm_min_dist_mask_cu_kern<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
        tensor.data_ptr<float>(), mean_t.data_ptr<float>(), var_t.data_ptr<float>(),
        lnv_t.data_ptr<float>(), mv_t.data_ptr<float>(), offs_dev.data_ptr<int32_t>(),
        min_dist.data_ptr<float>(), reinterpret_cast<uint4*>(match_mask.data_ptr<int32_t>()),
        B, nz, ny, nx, num_search,
        static_cast<float>(epsilon_d), static_cast<float>(mean_thresh_d),
        1.0f / static_cast<float>(mean_thresh_d),
        static_cast<float>(var_thresh_d), 1.0f / static_cast<float>(var_thresh_d));

    unsigned tiles_x = static_cast<unsigned>((nx + 15) / 16);
    unsigned tiles_y = static_cast<unsigned>((ny + 3) / 4);
    for (int oz0 = 0; oz0 < nz; oz0 += oz_step) {
        int oz_len = std::min(oz_step, nz - oz0);
        int cz0 = std::max(0, oz0 - pz);
        int cz1 = std::min(nz, oz0 + oz_len + pz);
        int cz_len = cz1 - cz0;
        unsigned tiles_z = static_cast<unsigned>((cz_len + 3) / 4);
        dim3 grid_ce(tiles_x, tiles_y, static_cast<unsigned>(B) * tiles_z);
        sanlm_center_est_tiled_cu_kern<<<grid_ce, 256, 0, stream>>>(
            res_t.data_ptr<float>(), val_t.data_ptr<float>(), min_dist.data_ptr<float>(),
            reinterpret_cast<const uint4*>(match_mask.data_ptr<int32_t>()),
            cv_t.data_ptr<uint8_t>(), offs_dev.data_ptr<int32_t>(),
            est_slab.data_ptr<float>(), sw_slab.data_ptr<float>(),
            B, nz, ny, nx, pz, py, px, rz, ry, rx, cz0, cz_len);

        int64_t out_tot = static_cast<int64_t>(B) * oz_len * ny * nx;
        sanlm_gather_output_slab_cu_kern<<<static_cast<unsigned>((out_tot + 255) / 256), 256, 0, stream>>>(
            est_slab.data_ptr<float>(), sw_slab.data_ptr<float>(),
            output.data_ptr<float>(), count.data_ptr<float>(),
            B, nz, ny, nx, cz0, cz_len, oz0, oz_len, pz, py, px);
    }
    return std::make_tuple(output, count, min_dist);
}

}  // namespace antstorch

#endif  // ANTSTORCH_WITH_CUDA
