#include "bessel_cephes.h"
#include "ops.h"

#include <ATen/Parallel.h>
#include <ATen/cpu/vec/vec.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <torch/csrc/utils/pybind.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace antstorch {

namespace {

inline int ctz64_portable(uint64_t v) {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward64(&idx, v);
    return static_cast<int>(idx);
#else
    return __builtin_ctzll(v);
#endif
}

template <bool ReplicatePad>
void box_sum_1d_3d_cpu(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int64_t batch,
    int nz,
    int ny,
    int nx,
    int r,
    int axis) {
    const int64_t plane = static_cast<int64_t>(ny) * nx;
    const int64_t vol = static_cast<int64_t>(nz) * plane;
    const int64_t n_rows = batch * nz * ny;
    const int64_t grain = std::max<int64_t>(1, 4096 / std::max<int>(1, nx));

    at::parallel_for(0, n_rows, grain, [&](int64_t rb, int64_t re) {
        for (int64_t row = rb; row < re; ++row) {
            const int iy = static_cast<int>(row % ny);
            const int64_t bz = row / ny;
            const int iz = static_cast<int>(bz % nz);
            const int64_t b = bz / nz;
            float* __restrict__ d_row = dst + row * nx;

            if (r == 0) {
                const float* __restrict__ s_row = src + row * nx;
                for (int ix = 0; ix < nx; ++ix) d_row[ix] = s_row[ix];
                continue;
            }

            if (axis == 2) {
                const float* __restrict__ s_row = src + row * nx;
                for (int ix = 0; ix < nx; ++ix) {
                    float acc = 0.0f;
                    for (int k = -r; k <= r; ++k) {
                        int cx = ix + k;
                        if constexpr (ReplicatePad) {
                            cx = cx < 0 ? 0 : (cx >= nx ? nx - 1 : cx);
                            acc += s_row[cx];
                        } else if (cx >= 0 && cx < nx) {
                            acc += s_row[cx];
                        }
                    }
                    d_row[ix] = acc;
                }
            } else if (axis == 1) {
                const float* __restrict__ s_plane = src + bz * plane;
                for (int x0 = 0; x0 < nx; x0 += 64) {
                    const int xlen = (x0 + 64 <= nx) ? 64 : (nx - x0);
                    float acc[64];
                    for (int i = 0; i < xlen; ++i) acc[i] = 0.0f;
                    for (int k = -r; k <= r; ++k) {
                        int cy = iy + k;
                        if constexpr (ReplicatePad) {
                            cy = cy < 0 ? 0 : (cy >= ny ? ny - 1 : cy);
                        } else if (cy < 0 || cy >= ny) {
                            continue;
                        }
                        const float* __restrict__ sp = s_plane + static_cast<int64_t>(cy) * nx + x0;
                        for (int i = 0; i < xlen; ++i) acc[i] += sp[i];
                    }
                    for (int i = 0; i < xlen; ++i) d_row[x0 + i] = acc[i];
                }
            } else {
                const float* __restrict__ s_vol_y = src + b * vol + static_cast<int64_t>(iy) * nx;
                for (int x0 = 0; x0 < nx; x0 += 64) {
                    const int xlen = (x0 + 64 <= nx) ? 64 : (nx - x0);
                    float acc[64];
                    for (int i = 0; i < xlen; ++i) acc[i] = 0.0f;
                    for (int k = -r; k <= r; ++k) {
                        int cz = iz + k;
                        if constexpr (ReplicatePad) {
                            cz = cz < 0 ? 0 : (cz >= nz ? nz - 1 : cz);
                        } else if (cz < 0 || cz >= nz) {
                            continue;
                        }
                        const float* __restrict__ sp = s_vol_y + static_cast<int64_t>(cz) * plane + x0;
                        for (int i = 0; i < xlen; ++i) acc[i] += sp[i];
                    }
                    for (int i = 0; i < xlen; ++i) d_row[x0 + i] = acc[i];
                }
            }
        }
    });
}

}  // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
sanlm_prefilter_3d_cpu(
    at::Tensor tensor_t,
    at::Tensor mask_opt_t,
    int64_t pz_i,
    int64_t py_i,
    int64_t px_i,
    double epsilon_d) {
    auto tensor = tensor_t.contiguous();
    const int64_t batch = tensor.size(0);
    const int nz = static_cast<int>(tensor.size(2));
    const int ny = static_cast<int>(tensor.size(3));
    const int nx = static_cast<int>(tensor.size(4));
    const int pz = static_cast<int>(pz_i);
    const int py = static_cast<int>(py_i);
    const int px = static_cast<int>(px_i);
    const float eps = static_cast<float>(epsilon_d);

    auto mean_t = at::empty_like(tensor);
    auto var_t = at::empty_like(tensor);
    auto res_t = at::empty_like(tensor);
    auto lnv_t = at::empty_like(tensor);
    auto c_valid_t = at::empty(tensor.sizes(), tensor.options().dtype(at::kByte));
    auto max_val_t = at::empty({batch, 1, 1, 1, 1}, tensor.options());

    auto scratch1 = at::empty_like(tensor);
    auto scratch2 = at::empty_like(tensor);

    const bool has_mask = mask_opt_t.defined() && mask_opt_t.numel() > 0;
    at::Tensor mask_u8;
    bool mask_bcast = false;
    if (has_mask) {
        mask_u8 = (mask_opt_t > 0).to(at::kByte).contiguous();
        mask_bcast = (mask_u8.size(0) == 1 && batch > 1);
    }

    const float* __restrict__ in_p = tensor.data_ptr<float>();
    float* __restrict__ mean_p = mean_t.data_ptr<float>();
    float* __restrict__ var_p = var_t.data_ptr<float>();
    float* __restrict__ res_p = res_t.data_ptr<float>();
    float* __restrict__ lnv_p = lnv_t.data_ptr<float>();
    uint8_t* __restrict__ cv_p = c_valid_t.data_ptr<uint8_t>();
    float* __restrict__ mv_p = max_val_t.data_ptr<float>();
    float* __restrict__ sc1 = scratch1.data_ptr<float>();
    float* __restrict__ sc2 = scratch2.data_ptr<float>();
    const uint8_t* __restrict__ m_p = has_mask ? mask_u8.data_ptr<uint8_t>() : nullptr;

    const int64_t plane = static_cast<int64_t>(ny) * nx;
    const int64_t vol = static_cast<int64_t>(nz) * plane;
    const int64_t n_rows = batch * nz * ny;
    const int64_t total = n_rows * nx;

    if (total <= 0) {
        return std::make_tuple(mean_t, var_t, res_t, lnv_t, c_valid_t, max_val_t);
    }

    std::vector<float> row_max(static_cast<size_t>(n_rows), -std::numeric_limits<float>::infinity());

    pybind11::gil_scoped_release no_gil;
    const int64_t grain = std::max<int64_t>(1, 4096 / std::max<int>(1, nx));

    // 1. Separable 3x3x3 replicate-padded box sum of tensor -> mean_p (temporarily sum_val)
    box_sum_1d_3d_cpu<true>(in_p, sc1, batch, nz, ny, nx, 1, 0);
    box_sum_1d_3d_cpu<true>(sc1, sc2, batch, nz, ny, nx, 1, 1);
    box_sum_1d_3d_cpu<true>(sc2, mean_p, batch, nz, ny, nx, 1, 2);

    // Compute tensor^2 into var_p + row_max for max_val
    at::parallel_for(0, n_rows, grain, [&](int64_t rb, int64_t re) {
        for (int64_t row = rb; row < re; ++row) {
            const float* __restrict__ sr = in_p + row * nx;
            float* __restrict__ sq = var_p + row * nx;
            float rmax = -std::numeric_limits<float>::infinity();
            for (int ix = 0; ix < nx; ++ix) {
                const float v = sr[ix];
                sq[ix] = v * v;
                if (v > rmax) rmax = v;
            }
            row_max[static_cast<size_t>(row)] = rmax;
        }
    });
    for (int64_t b = 0; b < batch; ++b) {
        float bm = -std::numeric_limits<float>::infinity();
        const int64_t r0 = b * nz * ny;
        for (int64_t r = 0; r < nz * ny; ++r) {
            const float rm = row_max[static_cast<size_t>(r0 + r)];
            if (rm > bm) bm = rm;
        }
        mv_p[b] = bm;
    }

    // 2. Separable 3x3x3 replicate-padded box sum of tensor^2 -> lnv_p (temporarily sum_sq)
    box_sum_1d_3d_cpu<true>(var_p, sc1, batch, nz, ny, nx, 1, 0);
    box_sum_1d_3d_cpu<true>(sc1, sc2, batch, nz, ny, nx, 1, 1);
    box_sum_1d_3d_cpu<true>(sc2, lnv_p, batch, nz, ny, nx, 1, 2);

    // 3. Finalize mean_t, var_t, res, res^2 (into sc1), and c_valid_u8
    at::parallel_for(0, n_rows, grain, [&](int64_t rb, int64_t re) {
        for (int64_t row = rb; row < re; ++row) {
            const int64_t b = row / (nz * ny);
            const int64_t local_row = row % (nz * ny);
            const int64_t off = row * nx;
            const uint8_t* __restrict__ mr =
                has_mask ? (m_p + (mask_bcast ? 0 : b * vol) + local_row * nx) : nullptr;
            for (int ix = 0; ix < nx; ++ix) {
                const int64_t idx = off + ix;
                const float sv = mean_p[idx];
                const float ssq = lnv_p[idx];
                const float m = sv / 27.0f;
                const float v = (ssq - (sv * sv) / 27.0f) / 26.0f;
                const float tv = in_p[idx];
                const float r = tv - m;
                mean_p[idx] = m;
                var_p[idx] = v;
                res_p[idx] = r;
                sc1[idx] = r * r;
                bool valid = (tv > 0.0f) && (m > eps) && (v > eps);
                if (mr != nullptr) valid = valid && (mr[ix] != 0);
                cv_p[idx] = valid ? 1 : 0;
            }
        }
    });

    // 4. Separable zero-padded box sum of res^2 (in sc1) with radius (pz, py, px) -> lnv_p
    box_sum_1d_3d_cpu<false>(sc1, sc2, batch, nz, ny, nx, pz, 0);
    box_sum_1d_3d_cpu<false>(sc2, sc1, batch, nz, ny, nx, py, 1);
    box_sum_1d_3d_cpu<false>(sc1, lnv_p, batch, nz, ny, nx, px, 2);

    // Divide by separable clipped 1D patch counts
    std::vector<float> cx_cnt(static_cast<size_t>(nx));
    for (int ix = 0; ix < nx; ++ix) {
        int c = std::min(ix + px, nx - 1) - std::max(ix - px, 0) + 1;
        cx_cnt[static_cast<size_t>(ix)] = static_cast<float>(c);
    }
    at::parallel_for(0, n_rows, grain, [&](int64_t rb, int64_t re) {
        for (int64_t row = rb; row < re; ++row) {
            const int iy = static_cast<int>(row % ny);
            const int iz = static_cast<int>((row / ny) % nz);
            const int cy_cnt = std::min(iy + py, ny - 1) - std::max(iy - py, 0) + 1;
            const int cz_cnt = std::min(iz + pz, nz - 1) - std::max(iz - pz, 0) + 1;
            const float yz_cnt = static_cast<float>(cy_cnt * cz_cnt);
            float* __restrict__ lr = lnv_p + row * nx;
            for (int ix = 0; ix < nx; ++ix) {
                lr[ix] /= (yz_cnt * cx_cnt[static_cast<size_t>(ix)]);
            }
        }
    });

    return std::make_tuple(mean_t, var_t, res_t, lnv_t, c_valid_t, max_val_t);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor>
sanlm_denoise_core_3d_cpu(
    at::Tensor tensor_t,
    at::Tensor mean_t_in,
    at::Tensor var_t_in,
    at::Tensor res_in,
    at::Tensor local_noise_var_in,
    at::Tensor val_img_in,
    at::Tensor c_valid_u8_in,
    at::Tensor max_val_in,
    int64_t pz_i,
    int64_t py_i,
    int64_t px_i,
    int64_t rz_i,
    int64_t ry_i,
    int64_t rx_i,
    double epsilon_d,
    double mean_thresh_d,
    double var_thresh_d) {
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

    const int64_t batch = tensor.size(0);
    const int nz = static_cast<int>(tensor.size(2));
    const int ny = static_cast<int>(tensor.size(3));
    const int nx = static_cast<int>(tensor.size(4));
    const int pz = static_cast<int>(pz_i);
    const int py = static_cast<int>(py_i);
    const int px = static_cast<int>(px_i);
    const int rz = static_cast<int>(rz_i);
    const int ry = static_cast<int>(ry_i);
    const int rx = static_cast<int>(rx_i);

    const float eps = static_cast<float>(epsilon_d);
    const float mean_th = static_cast<float>(mean_thresh_d);
    const float mean_inv = 1.0f / mean_th;
    const float var_th = static_cast<float>(var_thresh_d);
    const float var_inv = 1.0f / var_th;
    const float c_var_prune_floor = eps * var_th;

    auto output = at::empty_like(tensor);
    auto count = at::empty_like(tensor);
    auto min_dist = at::empty_like(tensor);

    const int64_t plane = static_cast<int64_t>(ny) * nx;
    const int64_t vol = static_cast<int64_t>(nz) * plane;
    const int64_t total = batch * vol;
    const int pz_sz = 2 * pz + 1;
    const int py_sz = 2 * py + 1;
    const int px_sz = 2 * px + 1;
    const int num_patch = pz_sz * py_sz * px_sz;
    TORCH_CHECK(num_patch <= 27, "sanlm_denoise_core_3d_cpu requires patch elements <= 27");
    if (total <= 0) {
        return std::make_tuple(output, count, min_dist);
    }

    // Build non-zero search offset list
    std::vector<int> off_dz, off_dy, off_dx;
    off_dz.reserve((2 * rz + 1) * (2 * ry + 1) * (2 * rx + 1));
    off_dy.reserve(off_dz.capacity());
    off_dx.reserve(off_dz.capacity());
    for (int dz = -rz; dz <= rz; ++dz) {
        for (int dy = -ry; dy <= ry; ++dy) {
            for (int dx = -rx; dx <= rx; ++dx) {
                if (dz == 0 && dy == 0 && dx == 0) continue;
                off_dz.push_back(dz);
                off_dy.push_back(dy);
                off_dx.push_back(dx);
            }
        }
    }
    const int num_search = static_cast<int>(off_dz.size());

    const float* __restrict__ in_p = tensor.data_ptr<float>();
    const float* __restrict__ mean_p = mean_t.data_ptr<float>();
    const float* __restrict__ var_p = var_t.data_ptr<float>();
    const float* __restrict__ res_p = res_t.data_ptr<float>();
    const float* __restrict__ lnv_p = lnv_t.data_ptr<float>();
    const float* __restrict__ val_p = val_t.data_ptr<float>();
    const uint8_t* __restrict__ cv_p = cv_t.data_ptr<uint8_t>();
    const float* __restrict__ mv_p = mv_t.data_ptr<float>();
    float* __restrict__ out_p = output.data_ptr<float>();
    float* __restrict__ cnt_p = count.data_ptr<float>();
    float* __restrict__ md_p = min_dist.data_ptr<float>();

    // Dynamic slab work-stealing across (batch * n_slabs) strictly disjoint output Z-slabs:
    // zero output atomics, 0.0 multi-thread variance (each slab writes exclusively to [oz0, oz1)),
    // ~9 MB/thread (< 38 MB total on 4 threads), and 100% load balance between brain equator and poles.
    const int oz_step = std::max(8, std::min(24, (nz + 3) / 4));
    const int n_slabs = (nz + oz_step - 1) / oz_step;
    const int max_cz_len = std::min(nz, oz_step + 2 * pz);
    const int max_qz_len = std::min(nz, max_cz_len + 2 * pz);
    const int x_words = (nx + 63) / 64;
    const int64_t m_slab_stride = static_cast<int64_t>(max_cz_len) * ny * x_words;
    const int64_t total_tasks = batch * n_slabs;
    const int64_t n_workers = std::max<int64_t>(1, std::min<int64_t>(total_tasks, at::get_num_threads()));

    const int* __restrict__ dz_arr = off_dz.data();
    const int* __restrict__ dy_arr = off_dy.data();
    const int* __restrict__ dx_arr = off_dx.data();

    std::atomic<int64_t> next_task{0};
    pybind11::gil_scoped_release no_gil;

    at::parallel_for(0, n_workers, 1, [&](int64_t wb, int64_t we) {
        using Vec = at::vec::Vectorized<float>;
        constexpr int kV = Vec::size();

        for (int64_t w_slot = wb; w_slot < we; ++w_slot) {
            // Thread-local L2/L3-resident workspace allocated ONCE per worker thread (~9 MB at 128^3)
            std::vector<float> est_slab_vec(
                static_cast<size_t>(num_patch) * static_cast<size_t>(max_cz_len) * static_cast<size_t>(plane), 0.0f);
            std::vector<float> sw_slab_vec(static_cast<size_t>(max_cz_len) * static_cast<size_t>(plane), 0.0f);
            std::vector<float> mw_slab_vec(static_cast<size_t>(max_cz_len) * static_cast<size_t>(plane), 0.0f);
            std::vector<float> md_slab_vec(static_cast<size_t>(max_cz_len) * static_cast<size_t>(plane), 0.0f);
            std::vector<float> d2x_slab_vec(static_cast<size_t>(max_qz_len) * static_cast<size_t>(plane), 0.0f);
            std::vector<float> xy_slab_vec(static_cast<size_t>(max_qz_len) * static_cast<size_t>(plane), 0.0f);
            std::vector<uint64_t> match_m_vec(
                static_cast<size_t>(num_search) * static_cast<size_t>(m_slab_stride), 0ULL);

            std::vector<float> cnt_x_vec(static_cast<size_t>(nx));
            std::vector<float> cnt_y_vec(static_cast<size_t>(ny));
            std::vector<float> cnt_z_vec(static_cast<size_t>(nz));
            std::vector<float> d2_buf(static_cast<size_t>(nx), 0.0f);
            std::vector<float> sd_buf(static_cast<size_t>(nx), 0.0f);
            std::vector<float> w_buf(static_cast<size_t>(nx), 0.0f);
            std::vector<int> m_cx_buf(static_cast<size_t>(nx), 0);
            std::vector<float> neg_r_buf(static_cast<size_t>(nx + kV), 0.0f);
            std::vector<float> exp_r_buf(static_cast<size_t>(nx + kV), 0.0f);

            float* __restrict__ est_slab = est_slab_vec.data();
            float* __restrict__ sw_slab = sw_slab_vec.data();
            float* __restrict__ mw_slab = mw_slab_vec.data();
            float* __restrict__ md_slab = md_slab_vec.data();
            float* __restrict__ d2x_slab = d2x_slab_vec.data();
            float* __restrict__ xy_slab = xy_slab_vec.data();
            uint64_t* __restrict__ match_m_slab = match_m_vec.data();
            float* __restrict__ cnt_x = cnt_x_vec.data();
            float* __restrict__ cnt_y = cnt_y_vec.data();
            float* __restrict__ cnt_z = cnt_z_vec.data();
            float* __restrict__ d2 = d2_buf.data();
            float* __restrict__ sd = sd_buf.data();
            float* __restrict__ w_row = w_buf.data();
            int* __restrict__ m_cx = m_cx_buf.data();
            float* __restrict__ neg_r = neg_r_buf.data();
            float* __restrict__ exp_r = exp_r_buf.data();

            while (true) {
                const int64_t task = next_task.fetch_add(1, std::memory_order_relaxed);
                if (task >= total_tasks) break;
            const int64_t b = task / n_slabs;
            const int slab_idx = static_cast<int>(task % n_slabs);
            const int oz0 = slab_idx * oz_step;
            const int oz_len = std::min(oz_step, nz - oz0);
            const int oz1 = oz0 + oz_len;
            const int cz0 = std::max(0, oz0 - pz);
            const int cz1 = std::min(nz, oz1 + pz);
            const int cz_len = cz1 - cz0;
            const int64_t cz_slab_vol = static_cast<int64_t>(cz_len) * plane;
            const int64_t b_off = b * vol;
            const float mval = mv_p[b];

            std::memset(sw_slab, 0, static_cast<size_t>(cz_slab_vol) * sizeof(float));
            std::memset(mw_slab, 0, static_cast<size_t>(cz_slab_vol) * sizeof(float));
            std::memset(
                est_slab, 0, static_cast<size_t>(num_patch) * static_cast<size_t>(cz_slab_vol) * sizeof(float));
            std::memset(
                match_m_slab,
                0,
                static_cast<size_t>(num_search) * static_cast<size_t>(m_slab_stride) * sizeof(uint64_t));

            // Pass 1 (unit-stride cx streaming over m): min_dist + per-offset 64-voxel row bitmasks
            const float inf_v = std::numeric_limits<float>::infinity();
            for (int64_t i = 0; i < cz_slab_vol; ++i) {
                md_slab[i] = inf_v;
            }
            for (int m = 0; m < num_search; ++m) {
                const int dz = dz_arr[m];
                const int dy = dy_arr[m];
                const int dx = dx_arr[m];

                const int cz_lo = std::max(cz0, -dz);
                const int cz_hi = std::min(cz1, nz - dz);
                const int cy_lo = std::max(0, -dy);
                const int cy_hi = std::min(ny, ny - dy);
                const int cx_lo = std::max(0, -dx);
                const int cx_hi = std::min(nx, nx - dx);
                if (cz_lo >= cz_hi || cy_lo >= cy_hi || cx_lo >= cx_hi) continue;

                uint64_t* __restrict__ m_plane = match_m_slab + m * m_slab_stride;
                for (int cz = cz_lo; cz < cz_hi; ++cz) {
                    const int local_cz = cz - cz0;
                    const int sz = cz + dz;
                    for (int cy = cy_lo; cy < cy_hi; ++cy) {
                        const int sy = cy + dy;
                        const int64_t c_row = b_off + static_cast<int64_t>(cz) * plane + static_cast<int64_t>(cy) * nx;
                        const int64_t s_row =
                            b_off + static_cast<int64_t>(sz) * plane + static_cast<int64_t>(sy) * nx + dx;
                        const int64_t slab_row = static_cast<int64_t>(local_cz) * plane + static_cast<int64_t>(cy) * nx;
                        uint64_t* __restrict__ mwords =
                            m_plane + (static_cast<int64_t>(local_cz) * ny + cy) * x_words;

                        const float* __restrict__ c_var_r = var_p + c_row;
                        const float* __restrict__ c_mean_r = mean_p + c_row;
                        const float* __restrict__ s_in_r = in_p + s_row;
                        const float* __restrict__ s_mean_r = mean_p + s_row;
                        const float* __restrict__ s_var_r = var_p + s_row;
                        const float* __restrict__ s_lnv_r = lnv_p + s_row;
                        float* __restrict__ md_r = md_slab + slab_row;

                        for (int cx = cx_lo; cx < cx_hi; ++cx) {
                            const float cv = c_var_r[cx];
                            const float sv = s_var_r[cx];
                            const float si = s_in_r[cx];
                            const float sm = s_mean_r[cx];
                            if (!(cv > c_var_prune_floor && si > 0.0f && sm > eps && sv > eps)) continue;
                            if (!(cv > sv * var_th && cv < sv * var_inv)) continue;
                            const float cm = c_mean_r[cx];
                            bool ok_m = (cm > sm * mean_th && cm < sm * mean_inv);
                            if (!ok_m) {
                                const float d_ms = mval - sm;
                                const float d_mc = mval - cm;
                                ok_m = (d_ms > 0.0f) && (d_mc > d_ms * mean_th && d_mc < d_ms * mean_inv);
                            }
                            if (!ok_m) continue;
                            mwords[cx >> 6] |= (1ULL << (cx & 63));
                            const float cand = s_lnv_r[cx];
                            if (cand < md_r[cx]) md_r[cx] = cand;
                        }
                    }
                }
            }
            for (int local_cz = 0; local_cz < cz_len; ++local_cz) {
                const int cz = cz0 + local_cz;
                const bool own_oz = (cz >= oz0 && cz < oz1);
                for (int cy = 0; cy < ny; ++cy) {
                    const int64_t slab_row = static_cast<int64_t>(local_cz) * plane + static_cast<int64_t>(cy) * nx;
                    float* __restrict__ md_r = md_slab + slab_row;
                    for (int cx = 0; cx < nx; ++cx) {
                        if (md_r[cx] == 0.0f) md_r[cx] = 1.0f;
                    }
                    if (own_oz) {
                        const int64_t row_off =
                            b_off + static_cast<int64_t>(cz) * plane + static_cast<int64_t>(cy) * nx;
                        std::memcpy(md_p + row_off, md_r, static_cast<size_t>(nx) * sizeof(float));
                    }
                    for (int cx = 0; cx < nx; ++cx) {
                        const float mv = md_r[cx];
                        md_r[cx] = std::isfinite(mv) ? (1.0f / mv) : 0.0f;
                    }
                }
            }

            // Pass 2 (slab-local, L2-resident): separable X/Y/Z box-sum + SIMD Vec::exp + SIMD patch FMA
            for (int m = 0; m < num_search; ++m) {
                const int dz = dz_arr[m];
                const int dy = dy_arr[m];
                const int dx = dx_arr[m];

                const int cz_v0 = std::max(0, -dz);
                const int cz_v1 = std::min(nz, nz - dz);
                const int cy_v0 = std::max(0, -dy);
                const int cy_v1 = std::min(ny, ny - dy);
                const int cx_v0 = std::max(0, -dx);
                const int cx_v1 = std::min(nx, nx - dx);

                const int slab_cz_lo = std::max(cz0, cz_v0);
                const int slab_cz_hi = std::min(cz1, cz_v1);
                const int cy_vlen = cy_v1 - cy_v0;
                const int cx_vlen = cx_v1 - cx_v0;
                if (slab_cz_lo >= slab_cz_hi || cy_vlen <= 0 || cx_vlen <= 0) {
                    continue;
                }

                const uint64_t* __restrict__ m_plane = match_m_slab + m * m_slab_stride;
                uint64_t slab_any_bits = 0ULL;
                for (int cz = slab_cz_lo; cz < slab_cz_hi && slab_any_bits == 0ULL; ++cz) {
                    const int64_t z_wbase = static_cast<int64_t>(cz - cz0) * ny * x_words;
                    for (int cy = cy_v0; cy < cy_v1; ++cy) {
                        const uint64_t* __restrict__ mw = m_plane + z_wbase + cy * x_words;
                        for (int xw = 0; xw < x_words; ++xw) slab_any_bits |= mw[xw];
                    }
                }
                if (slab_any_bits == 0ULL) {
                    continue;
                }

                for (int cx = cx_v0; cx < cx_v1; ++cx) {
                    const int c = std::min(cx + px, cx_v1 - 1) - std::max(cx - px, cx_v0) + 1;
                    cnt_x[cx] = 1.0f / static_cast<float>(c);
                }
                for (int cy = cy_v0; cy < cy_v1; ++cy) {
                    const int c = std::min(cy + py, cy_v1 - 1) - std::max(cy - py, cy_v0) + 1;
                    cnt_y[cy] = 1.0f / static_cast<float>(c);
                }
                for (int cz = slab_cz_lo; cz < slab_cz_hi; ++cz) {
                    const int c = std::min(cz + pz, cz_v1 - 1) - std::max(cz - pz, cz_v0) + 1;
                    cnt_z[cz] = 1.0f / static_cast<float>(c);
                }

                const int qz0 = std::max(cz_v0, slab_cz_lo - pz);
                const int qz1 = std::min(cz_v1, slab_cz_hi + pz);
                const int qz_len = qz1 - qz0;

                // 2A & 2B per halo slice lqz (512 KB total -> 100% L2 cache hit)
                for (int lqz = 0; lqz < qz_len; ++lqz) {
                    const int qz = qz0 + lqz;
                    float* __restrict__ dx_plane = d2x_slab + static_cast<int64_t>(lqz) * plane;
                    for (int cy = cy_v0; cy < cy_v1; ++cy) {
                        const float* __restrict__ cr =
                            res_p + b_off + static_cast<int64_t>(qz) * plane + static_cast<int64_t>(cy) * nx;
                        const float* __restrict__ sr =
                            res_p + b_off + static_cast<int64_t>(qz + dz) * plane +
                            static_cast<int64_t>(cy + dy) * nx + dx;
                        float* __restrict__ dx_out = dx_plane + static_cast<int64_t>(cy) * nx;

                        for (int cx = cx_v0; cx < cx_v1; ++cx) {
                            const float diff = sr[cx] - cr[cx];
                            d2[cx] = diff * diff;
                        }
                        if (px == 1 && cx_vlen >= 3) {
                            dx_out[cx_v0] = d2[cx_v0] + d2[cx_v0 + 1];
                            for (int cx = cx_v0 + 1; cx < cx_v1 - 1; ++cx) {
                                dx_out[cx] = d2[cx - 1] + d2[cx] + d2[cx + 1];
                            }
                            dx_out[cx_v1 - 1] = d2[cx_v1 - 2] + d2[cx_v1 - 1];
                        } else {
                            for (int cx = cx_v0; cx < cx_v1; ++cx) {
                                const int kx0 = std::max(cx_v0, cx - px);
                                const int kx1 = std::min(cx_v1 - 1, cx + px);
                                float acc = 0.0f;
                                for (int kx = kx0; kx <= kx1; ++kx) acc += d2[kx];
                                dx_out[cx] = acc;
                            }
                        }
                    }

                    float* __restrict__ xy_plane = xy_slab + static_cast<int64_t>(lqz) * plane;
                    for (int cy = cy_v0; cy < cy_v1; ++cy) {
                        float* __restrict__ xy_out = xy_plane + static_cast<int64_t>(cy) * nx;
                        const int ky0 = std::max(cy_v0, cy - py);
                        const int ky1 = std::min(cy_v1 - 1, cy + py);
                        const float* __restrict__ r0 = dx_plane + static_cast<int64_t>(ky0) * nx;
                        for (int cx = cx_v0; cx < cx_v1; ++cx) xy_out[cx] = r0[cx];
                        for (int ky = ky0 + 1; ky <= ky1; ++ky) {
                            const float* __restrict__ rk = dx_plane + static_cast<int64_t>(ky) * nx;
                            for (int cx = cx_v0; cx < cx_v1; ++cx) xy_out[cx] += rk[cx];
                        }
                    }
                }

                // 2C. Z-box sum + SIMD Vec::exp + SIMD row patch FMA
                for (int cz = slab_cz_lo; cz < slab_cz_hi; ++cz) {
                    const int local_cz = cz - cz0;
                    const int sz = cz + dz;
                    const int kz0 = std::max(qz0, cz - pz) - qz0;
                    const int kz1 = std::min(qz1 - 1, cz + pz) - qz0;
                    const int poz_lo = std::max(-pz, std::max(-cz, -sz));
                    const int poz_hi = std::min(pz, std::min(nz - 1 - cz, nz - 1 - sz));

                    for (int cy = cy_v0; cy < cy_v1; ++cy) {
                        const int64_t row_wslot = (static_cast<int64_t>(local_cz) * ny + cy) * x_words;
                        const uint64_t* __restrict__ mwords = m_plane + row_wslot;
                        uint64_t any_bits = 0ULL;
                        for (int xw = 0; xw < x_words; ++xw) any_bits |= mwords[xw];
                        if (any_bits == 0ULL) continue;

                        const int64_t slab_row = static_cast<int64_t>(local_cz) * plane + static_cast<int64_t>(cy) * nx;
                        const float* __restrict__ z0_row =
                            xy_slab + static_cast<int64_t>(kz0) * plane + static_cast<int64_t>(cy) * nx;
                        for (int cx = cx_v0; cx < cx_v1; ++cx) sd[cx] = z0_row[cx];
                        for (int kz = kz0 + 1; kz <= kz1; ++kz) {
                            const float* __restrict__ zk_row =
                                xy_slab + static_cast<int64_t>(kz) * plane + static_cast<int64_t>(cy) * nx;
                            for (int cx = cx_v0; cx < cx_v1; ++cx) sd[cx] += zk_row[cx];
                        }

                        const float inv_cnt_yz = cnt_z[cz] * cnt_y[cy];
                        const float* __restrict__ inv_md_row = md_slab + slab_row;
                        int n_acc = 0;
                        for (int xw = 0; xw < x_words; ++xw) {
                            uint64_t word = mwords[xw];
                            const int base_cx = xw * 64;
                            while (word != 0ULL) {
                                const int cx = base_cx + ctz64_portable(word);
                                word &= (word - 1ULL);
                                const float ratio = sd[cx] * (inv_cnt_yz * cnt_x[cx]) * inv_md_row[cx];
                                if (ratio <= 3.0f) {
                                    m_cx[n_acc] = cx;
                                    neg_r[n_acc] = -ratio;
                                    ++n_acc;
                                }
                            }
                        }
                        if (n_acc == 0) continue;

                        for (int pad = n_acc; pad < ((n_acc + kV - 1) / kV) * kV; ++pad) neg_r[pad] = 0.0f;
                        for (int j = 0; j < n_acc; j += kV) {
                            Vec::loadu(neg_r + j).exp().store(exp_r + j);
                        }

                        float* __restrict__ sw_row = sw_slab + slab_row;
                        float* __restrict__ mw_row = mw_slab + slab_row;
                        const int w_xlo = m_cx[0];
                        const int w_xhi = m_cx[n_acc - 1];
                        const int sy = cy + dy;
                        const int poy_lo = std::max(-py, std::max(-cy, -sy));
                        const int poy_hi = std::min(py, std::min(ny - 1 - cy, ny - 1 - sy));
                        const int span_len = w_xhi - w_xlo + 1;
                        float* __restrict__ est_row_base = est_slab + slab_row * num_patch;

                        if (n_acc * 3 < span_len) {
                            for (int j = 0; j < n_acc; ++j) {
                                const int cx = m_cx[j];
                                const float w = exp_r[j];
                                sw_row[cx] += w;
                                if (w > mw_row[cx]) mw_row[cx] = w;
                            }
                            for (int poz = poz_lo; poz <= poz_hi; ++poz) {
                                const int64_t szq = b_off + static_cast<int64_t>(sz + poz) * plane;
                                const int nz_i = (poz + pz) * py_sz;
                                for (int poy = poy_lo; poy <= poy_hi; ++poy) {
                                    const float* __restrict__ vr_base =
                                        val_p + szq + static_cast<int64_t>(sy + poy) * nx + dx;
                                    const int nxy_i = (nz_i + (poy + py)) * px_sz + px;
                                    for (int pox = -px; pox <= px; ++pox) {
                                        const int x_min = std::max(-pox, -(dx + pox));
                                        const int x_max_e = std::min(nx - pox, nx - (dx + pox));
                                        float* __restrict__ ek = est_row_base + static_cast<int64_t>(nxy_i + pox) * nx;
                                        const float* __restrict__ vr = vr_base + pox;
                                        for (int j = 0; j < n_acc; ++j) {
                                            const int cx = m_cx[j];
                                            if (cx >= x_min && cx < x_max_e) {
                                                ek[cx] += exp_r[j] * vr[cx];
                                            }
                                        }
                                    }
                                }
                            }
                        } else {
                            for (int j = 0; j < n_acc; ++j) {
                                const int cx = m_cx[j];
                                const float w = exp_r[j];
                                w_row[cx] = w;
                                sw_row[cx] += w;
                                if (w > mw_row[cx]) mw_row[cx] = w;
                            }
                            if (px == 1 && py == 1 && poy_lo == -1 && poy_hi == 1) {
                                const int i0 = std::max(w_xlo, std::max(1, 1 - dx));
                                const int i1 = std::min(w_xhi + 1, std::min(nx - 1, nx - 1 - dx));
                                for (int poz = poz_lo; poz <= poz_hi; ++poz) {
                                    const int64_t szq = b_off + static_cast<int64_t>(sz + poz) * plane;
                                    const int k_base = (poz + pz) * 9;
                                    float* __restrict__ e0 = est_row_base + static_cast<int64_t>(k_base + 0) * nx;
                                    float* __restrict__ e1 = est_row_base + static_cast<int64_t>(k_base + 1) * nx;
                                    float* __restrict__ e2 = est_row_base + static_cast<int64_t>(k_base + 2) * nx;
                                    float* __restrict__ e3 = est_row_base + static_cast<int64_t>(k_base + 3) * nx;
                                    float* __restrict__ e4 = est_row_base + static_cast<int64_t>(k_base + 4) * nx;
                                    float* __restrict__ e5 = est_row_base + static_cast<int64_t>(k_base + 5) * nx;
                                    float* __restrict__ e6 = est_row_base + static_cast<int64_t>(k_base + 6) * nx;
                                    float* __restrict__ e7 = est_row_base + static_cast<int64_t>(k_base + 7) * nx;
                                    float* __restrict__ e8 = est_row_base + static_cast<int64_t>(k_base + 8) * nx;

                                    const float* __restrict__ r_ym = val_p + szq + static_cast<int64_t>(sy - 1) * nx + dx;
                                    const float* __restrict__ r_y0 = val_p + szq + static_cast<int64_t>(sy) * nx + dx;
                                    const float* __restrict__ r_yp = val_p + szq + static_cast<int64_t>(sy + 1) * nx + dx;

                                    if (i0 < i1) {
                                        for (int cx = i0; cx < i1; ++cx) {
                                            const float w = w_row[cx];
                                            e0[cx] += w * r_ym[cx - 1];
                                            e1[cx] += w * r_ym[cx];
                                            e2[cx] += w * r_ym[cx + 1];
                                            e3[cx] += w * r_y0[cx - 1];
                                            e4[cx] += w * r_y0[cx];
                                            e5[cx] += w * r_y0[cx + 1];
                                            e6[cx] += w * r_yp[cx - 1];
                                            e7[cx] += w * r_yp[cx];
                                            e8[cx] += w * r_yp[cx + 1];
                                        }
                                    }
                                    for (int poy = -1; poy <= 1; ++poy) {
                                        const float* __restrict__ vr_base =
                                            val_p + szq + static_cast<int64_t>(sy + poy) * nx + dx;
                                        const int nxy_i = k_base + (poy + 1) * 3 + 1;
                                        for (int pox = -1; pox <= 1; ++pox) {
                                            const int x0 = std::max(w_xlo, std::max(-pox, -(dx + pox)));
                                            const int x1 = std::min(w_xhi + 1, std::min(nx - pox, nx - (dx + pox)));
                                            float* __restrict__ ek =
                                                est_row_base + static_cast<int64_t>(nxy_i + pox) * nx;
                                            const float* __restrict__ vr = vr_base + pox;
                                            const int left_hi = std::min(x1, i0);
                                            for (int cx = x0; cx < left_hi; ++cx) ek[cx] += w_row[cx] * vr[cx];
                                            const int right_lo = std::max(x0, i1);
                                            for (int cx = right_lo; cx < x1; ++cx) ek[cx] += w_row[cx] * vr[cx];
                                        }
                                    }
                                }
                            } else {
                                for (int poz = poz_lo; poz <= poz_hi; ++poz) {
                                    const int64_t szq = b_off + static_cast<int64_t>(sz + poz) * plane;
                                    const int nz_i = (poz + pz) * py_sz;
                                    for (int poy = poy_lo; poy <= poy_hi; ++poy) {
                                        const float* __restrict__ vr_base =
                                            val_p + szq + static_cast<int64_t>(sy + poy) * nx + dx;
                                        const int nxy_i = (nz_i + (poy + py)) * px_sz + px;
                                        for (int pox = -px; pox <= px; ++pox) {
                                            const int x0 = std::max(w_xlo, std::max(-pox, -(dx + pox)));
                                            const int x1 = std::min(w_xhi + 1, std::min(nx - pox, nx - (dx + pox)));
                                            if (x0 >= x1) continue;
                                            float* __restrict__ ek =
                                                est_row_base + static_cast<int64_t>(nxy_i + pox) * nx;
                                            const float* __restrict__ vr = vr_base + pox;
                                            for (int cx = x0; cx < x1; ++cx) {
                                                ek[cx] += w_row[cx] * vr[cx];
                                            }
                                        }
                                    }
                                }
                            }
                            std::memset(w_row + w_xlo, 0, static_cast<size_t>(span_len) * sizeof(float));
                        }
                    }
                }
            }

            // Center patch contribution & normalization
            for (int local_cz = 0; local_cz < cz_len; ++local_cz) {
                const int cz = cz0 + local_cz;
                const int czp_lo = std::max(-pz, -cz);
                const int czp_hi = std::min(pz, nz - 1 - cz);
                for (int cy = 0; cy < ny; ++cy) {
                    const int64_t row_off = b_off + static_cast<int64_t>(cz) * plane + static_cast<int64_t>(cy) * nx;
                    const int64_t slab_row = static_cast<int64_t>(local_cz) * plane + static_cast<int64_t>(cy) * nx;
                    float* __restrict__ sw_row = sw_slab + slab_row;
                    float* __restrict__ mw_row = mw_slab + slab_row;
                    float* __restrict__ est_row_base = est_slab + slab_row * num_patch;

                    for (int cx = 0; cx < nx; ++cx) {
                        const float mw = (cv_p[row_off + cx] == 0 || mw_row[cx] == 0.0f) ? 1.0f : mw_row[cx];
                        mw_row[cx] = mw;
                        sw_row[cx] += mw;
                    }

                    const int cyp_lo = std::max(-py, -cy);
                    const int cyp_hi = std::min(py, ny - 1 - cy);
                    for (int poz = czp_lo; poz <= czp_hi; ++poz) {
                        const int64_t czq = b_off + static_cast<int64_t>(cz + poz) * plane;
                        const int nz_i = (poz + pz) * py_sz;
                        for (int poy = cyp_lo; poy <= cyp_hi; ++poy) {
                            const float* __restrict__ cvr_base = val_p + czq + static_cast<int64_t>(cy + poy) * nx;
                            const int nxy_i = (nz_i + (poy + py)) * px_sz + px;
                            for (int pox = -px; pox <= px; ++pox) {
                                const int x0 = std::max(0, -pox);
                                const int x1 = std::min(nx, nx - pox);
                                float* __restrict__ ek = est_row_base + static_cast<int64_t>(nxy_i + pox) * nx;
                                const float* __restrict__ cvr = cvr_base + pox;
                                for (int cx = x0; cx < x1; ++cx) {
                                    ek[cx] += mw_row[cx] * cvr[cx];
                                }
                            }
                        }
                    }

                    for (int k = 0; k < num_patch; ++k) {
                        float* __restrict__ ek = est_row_base + static_cast<int64_t>(k) * nx;
                        for (int cx = 0; cx < nx; ++cx) {
                            const float sw = sw_row[cx];
                            ek[cx] = (sw > 0.0f) ? (ek[cx] / (sw > 1e-12f ? sw : 1e-12f)) : 0.0f;
                        }
                    }
                    for (int cx = 0; cx < nx; ++cx) {
                        sw_row[cx] = (sw_row[cx] > 0.0f) ? 1.0f : 0.0f;
                    }
                }
            }

            // Pass 3: Disjoint output gather for oz in [oz0, oz1)
            for (int local_oz = 0; local_oz < oz_len; ++local_oz) {
                const int oz = oz0 + local_oz;
                for (int oy = 0; oy < ny; ++oy) {
                    const int64_t out_row_off = (b * nz + oz) * plane + static_cast<int64_t>(oy) * nx;
                    float* __restrict__ out_row = out_p + out_row_off;
                    float* __restrict__ cnt_row = cnt_p + out_row_off;
                    std::memset(out_row, 0, static_cast<size_t>(nx) * sizeof(float));
                    std::memset(cnt_row, 0, static_cast<size_t>(nx) * sizeof(float));

                    for (int poz = -pz; poz <= pz; ++poz) {
                        const int cz = oz - poz;
                        if (cz < 0 || cz >= nz) continue;
                        const int64_t z_off = static_cast<int64_t>(cz - cz0) * plane;
                        const int nz_i = (poz + pz) * py_sz;
                        for (int poy = -py; poy <= py; ++poy) {
                            const int cy = oy - poy;
                            if (cy < 0 || cy >= ny) continue;
                            const int64_t yz_off = z_off + static_cast<int64_t>(cy) * nx;
                            const int nxy_i = (nz_i + (poy + py)) * px_sz;
                            const float* __restrict__ sw_src = sw_slab + yz_off;
                            const float* __restrict__ est_c_base = est_slab + yz_off * num_patch;
                            for (int pox = -px; pox <= px; ++pox) {
                                const int ox0 = std::max(0, pox);
                                const int ox1 = std::min(nx, nx + pox);
                                const int k = nxy_i + (pox + px);
                                const float* __restrict__ ek_src = est_c_base + static_cast<int64_t>(k) * nx - pox;
                                const float* __restrict__ sw_sh = sw_src - pox;
                                for (int ox = ox0; ox < ox1; ++ox) {
                                    out_row[ox] += ek_src[ox];
                                    cnt_row[ox] += sw_sh[ox];
                                }
                            }
                        }
                    }
                }
            }
            }
        }
    });

    return std::make_tuple(output, count, min_dist);
}

at::Tensor cephes_i0e_cpu(at::Tensor x_t) {
    auto x = x_t.to(at::kFloat).contiguous();
    auto out = at::empty_like(x);
    const float* __restrict__ xp = x.data_ptr<float>();
    float* __restrict__ op = out.data_ptr<float>();
    const int64_t n = x.numel();
    pybind11::gil_scoped_release no_gil;
    at::parallel_for(0, n, 16384, [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i) op[i] = cephes_i0e_f32(xp[i]);
    });
    return out;
}

at::Tensor cephes_i1e_cpu(at::Tensor x_t) {
    auto x = x_t.to(at::kFloat).contiguous();
    auto out = at::empty_like(x);
    const float* __restrict__ xp = x.data_ptr<float>();
    float* __restrict__ op = out.data_ptr<float>();
    const int64_t n = x.numel();
    pybind11::gil_scoped_release no_gil;
    at::parallel_for(0, n, 16384, [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i) op[i] = cephes_i1e_f32(xp[i]);
    });
    return out;
}

at::Tensor sanlm_rician_cf_cpu(at::Tensor snr_t) {
    auto snr = snr_t.to(at::kFloat).contiguous();
    auto out = at::empty_like(snr);
    const float* __restrict__ sp = snr.data_ptr<float>();
    float* __restrict__ op = out.data_ptr<float>();
    const int64_t n = snr.numel();
    pybind11::gil_scoped_release no_gil;
    at::parallel_for(0, n, 16384, [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i) op[i] = rician_correction_factor_f32(sp[i]);
    });
    return out;
}

}  // namespace antstorch
