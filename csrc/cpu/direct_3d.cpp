#include "ops.h"

#include <ATen/Parallel.h>
#include <torch/csrc/utils/pybind.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace antstorch {

namespace {

inline float sanitize_nan_inf_cpu(float x) {
    if (std::isnan(x)) return 0.0f;
    if (std::isinf(x)) return x > 0.0f ? 3.402823466e+38f : -3.402823466e+38f;
    return x;
}

inline float abs_f32_cpu(float x) {
    return x < 0.0f ? -x : x;
}

inline float clamp_coord_border_cpu(float g, int n) {
    if (std::isnan(g)) return 0.0f;
    float hi = static_cast<float>(n - 1);
    return g < 0.0f ? 0.0f : (g > hi ? hi : g);
}

inline float sample_border_1ch_strided_cpu(
    const float* __restrict__ img,
    float gx, float gy, float gz,
    int nz, int ny, int nx,
    int64_t plane_s, int64_t row_s) {
    float cx = clamp_coord_border_cpu(gx, nx);
    float cy = clamp_coord_border_cpu(gy, ny);
    float cz = clamp_coord_border_cpu(gz, nz);
    int ix0 = static_cast<int>(std::floor(cx));
    int iy0 = static_cast<int>(std::floor(cy));
    int iz0 = static_cast<int>(std::floor(cz));
    float fx = cx - static_cast<float>(ix0);
    float fy = cy - static_cast<float>(iy0);
    float fz = cz - static_cast<float>(iz0);
    int ix1 = ix0 + 1 < nx ? ix0 + 1 : nx - 1;
    int iy1 = iy0 + 1 < ny ? iy0 + 1 : ny - 1;
    int iz1 = iz0 + 1 < nz ? iz0 + 1 : nz - 1;
    int64_t z0 = static_cast<int64_t>(iz0) * plane_s;
    int64_t z1 = static_cast<int64_t>(iz1) * plane_s;
    int64_t y0 = static_cast<int64_t>(iy0) * row_s;
    int64_t y1 = static_cast<int64_t>(iy1) * row_s;
    float wx0 = 1.0f - fx;
    float wy0 = 1.0f - fy;
    float wz0 = 1.0f - fz;
    float c00 = img[z0 + y0 + ix0] * wx0 + img[z0 + y0 + ix1] * fx;
    float c01 = img[z0 + y1 + ix0] * wx0 + img[z0 + y1 + ix1] * fx;
    float c10 = img[z1 + y0 + ix0] * wx0 + img[z1 + y0 + ix1] * fx;
    float c11 = img[z1 + y1 + ix0] * wx0 + img[z1 + y1 + ix1] * fx;
    return (c00 * wy0 + c01 * fy) * wz0 + (c10 * wy0 + c11 * fy) * fz;
}

inline void sample_border_3ch_strided_cpu(
    const float* __restrict__ fld,
    float gx, float gy, float gz,
    int nz, int ny, int nx,
    int64_t vol_s, int64_t plane_s, int64_t row_s,
    float* ox, float* oy, float* oz) {
    float cx = clamp_coord_border_cpu(gx, nx);
    float cy = clamp_coord_border_cpu(gy, ny);
    float cz = clamp_coord_border_cpu(gz, nz);
    int ix0 = static_cast<int>(std::floor(cx));
    int iy0 = static_cast<int>(std::floor(cy));
    int iz0 = static_cast<int>(std::floor(cz));
    float fx = cx - static_cast<float>(ix0);
    float fy = cy - static_cast<float>(iy0);
    float fz = cz - static_cast<float>(iz0);
    int ix1 = ix0 + 1 < nx ? ix0 + 1 : nx - 1;
    int iy1 = iy0 + 1 < ny ? iy0 + 1 : ny - 1;
    int iz1 = iz0 + 1 < nz ? iz0 + 1 : nz - 1;
    int64_t z0 = static_cast<int64_t>(iz0) * plane_s;
    int64_t z1 = static_cast<int64_t>(iz1) * plane_s;
    int64_t y0 = static_cast<int64_t>(iy0) * row_s;
    int64_t y1 = static_cast<int64_t>(iy1) * row_s;
    int64_t i000 = z0 + y0 + ix0;
    int64_t i001 = z0 + y0 + ix1;
    int64_t i010 = z0 + y1 + ix0;
    int64_t i011 = z0 + y1 + ix1;
    int64_t i100 = z1 + y0 + ix0;
    int64_t i101 = z1 + y0 + ix1;
    int64_t i110 = z1 + y1 + ix0;
    int64_t i111 = z1 + y1 + ix1;
    float wx0 = 1.0f - fx;
    float wy0 = 1.0f - fy;
    float wz0 = 1.0f - fz;

    const float* p0 = fld;
    float c00 = p0[i000] * wx0 + p0[i001] * fx;
    float c01 = p0[i010] * wx0 + p0[i011] * fx;
    float c10 = p0[i100] * wx0 + p0[i101] * fx;
    float c11 = p0[i110] * wx0 + p0[i111] * fx;
    *ox = (c00 * wy0 + c01 * fy) * wz0 + (c10 * wy0 + c11 * fy) * fz;

    const float* p1 = fld + vol_s;
    c00 = p1[i000] * wx0 + p1[i001] * fx;
    c01 = p1[i010] * wx0 + p1[i011] * fx;
    c10 = p1[i100] * wx0 + p1[i101] * fx;
    c11 = p1[i110] * wx0 + p1[i111] * fx;
    *oy = (c00 * wy0 + c01 * fy) * wz0 + (c10 * wy0 + c11 * fy) * fz;

    const float* p2 = fld + 2 * vol_s;
    c00 = p2[i000] * wx0 + p2[i001] * fx;
    c01 = p2[i010] * wx0 + p2[i011] * fx;
    c10 = p2[i100] * wx0 + p2[i101] * fx;
    c11 = p2[i110] * wx0 + p2[i111] * fx;
    *oz = (c00 * wy0 + c01 * fy) * wz0 + (c10 * wy0 + c11 * fy) * fz;
}

inline void sample_zeros_2ch_strided_cpu(
    const float* __restrict__ ch0,
    const float* __restrict__ ch1,
    float gx, float gy, float gz,
    int nz, int ny, int nx,
    int64_t plane_s, int64_t row_s,
    float* o0, float* o1) {
    if (!std::isfinite(gx) || !std::isfinite(gy) || !std::isfinite(gz) ||
        gx <= -1.0f || gx >= static_cast<float>(nx) ||
        gy <= -1.0f || gy >= static_cast<float>(ny) ||
        gz <= -1.0f || gz >= static_cast<float>(nz)) {
        *o0 = 0.0f;
        *o1 = 0.0f;
        return;
    }
    int ix0 = static_cast<int>(std::floor(gx));
    int iy0 = static_cast<int>(std::floor(gy));
    int iz0 = static_cast<int>(std::floor(gz));
    float fx = gx - static_cast<float>(ix0);
    float fy = gy - static_cast<float>(iy0);
    float fz = gz - static_cast<float>(iz0);
    float s0 = 0.0f;
    float s1 = 0.0f;
    for (int dz = 0; dz < 2; ++dz) {
        int iz = iz0 + dz;
        if (iz < 0 || iz >= nz) continue;
        float wz = dz ? fz : (1.0f - fz);
        int64_t zb = static_cast<int64_t>(iz) * plane_s;
        for (int dy = 0; dy < 2; ++dy) {
            int iy = iy0 + dy;
            if (iy < 0 || iy >= ny) continue;
            float wyz = wz * (dy ? fy : (1.0f - fy));
            int64_t yb = zb + static_cast<int64_t>(iy) * row_s;
            for (int dx = 0; dx < 2; ++dx) {
                int ix = ix0 + dx;
                if (ix < 0 || ix >= nx) continue;
                float w = wyz * (dx ? fx : (1.0f - fx));
                int64_t idx = yb + ix;
                s0 += ch0[idx] * w;
                s1 += ch1[idx] * w;
            }
        }
    }
    *o0 = s0;
    *o1 = s1;
}

template <bool ReplicatePad>
void conv1d_3d_cf_impl_cpu(
    at::Tensor src_t,
    at::Tensor weights_t,
    at::Tensor dst_t,
    int64_t bc,
    int64_t nz,
    int64_t ny,
    int64_t nx,
    int64_t radius,
    int64_t axis) {
    const float* __restrict__ src = src_t.data_ptr<float>();
    const float* __restrict__ weights = weights_t.data_ptr<float>();
    float* __restrict__ dst = dst_t.data_ptr<float>();
    const int n_z = static_cast<int>(nz);
    const int n_y = static_cast<int>(ny);
    const int n_x = static_cast<int>(nx);
    const int r = static_cast<int>(radius);
    const int64_t plane = ny * nx;
    const int64_t vol = nz * plane;
    const int64_t n_rows = bc * nz * ny;
    if (n_rows <= 0 || n_x <= 0) return;

    pybind11::gil_scoped_release no_gil;
    const int64_t grain = std::max<int64_t>(1, 1024 / std::max<int64_t>(1, nx));

    if (axis == 2) {
        at::parallel_for(0, n_rows, grain, [&](int64_t rb, int64_t re) {
            for (int64_t row = rb; row < re; ++row) {
                const float* __restrict__ s_row = src + row * nx;
                float* __restrict__ d_row = dst + row * nx;
                const int left_end = std::min(r, n_x);
                for (int ix = 0; ix < left_end; ++ix) {
                    float acc = 0.0f;
                    for (int k = -r; k <= r; ++k) {
                        int cx = ix + k;
                        if constexpr (ReplicatePad) {
                            cx = cx < 0 ? 0 : (cx >= n_x ? n_x - 1 : cx);
                            acc += weights[k + r] * s_row[cx];
                        } else if (cx >= 0 && cx < n_x) {
                            acc += weights[k + r] * s_row[cx];
                        }
                    }
                    d_row[ix] = acc;
                }
                const int mid_end = std::max(left_end, n_x - r);
                for (int x0 = left_end; x0 < mid_end; x0 += 64) {
                    const int xlen = (x0 + 64 <= mid_end) ? 64 : (mid_end - x0);
                    float acc[64];
                    for (int i = 0; i < xlen; ++i) acc[i] = 0.0f;
                    for (int k = -r; k <= r; ++k) {
                        const float wk = weights[k + r];
                        const float* __restrict__ sp = s_row + x0 + k;
                        for (int i = 0; i < xlen; ++i) {
                            acc[i] += wk * sp[i];
                        }
                    }
                    for (int i = 0; i < xlen; ++i) d_row[x0 + i] = acc[i];
                }
                for (int ix = mid_end; ix < n_x; ++ix) {
                    float acc = 0.0f;
                    for (int k = -r; k <= r; ++k) {
                        int cx = ix + k;
                        if constexpr (ReplicatePad) {
                            cx = cx < 0 ? 0 : (cx >= n_x ? n_x - 1 : cx);
                            acc += weights[k + r] * s_row[cx];
                        } else if (cx >= 0 && cx < n_x) {
                            acc += weights[k + r] * s_row[cx];
                        }
                    }
                    d_row[ix] = acc;
                }
            }
        });
    } else if (axis == 1) {
        at::parallel_for(0, n_rows, grain, [&](int64_t rb, int64_t re) {
            for (int64_t row = rb; row < re; ++row) {
                const int iy = static_cast<int>(row % ny);
                const int64_t bz = row / ny;
                const float* __restrict__ s_plane = src + bz * plane;
                float* __restrict__ d_row = dst + row * nx;
                for (int x0 = 0; x0 < n_x; x0 += 64) {
                    const int xlen = (x0 + 64 <= n_x) ? 64 : (n_x - x0);
                    float acc[64];
                    for (int i = 0; i < xlen; ++i) acc[i] = 0.0f;
                    for (int k = -r; k <= r; ++k) {
                        int cy = iy + k;
                        if constexpr (ReplicatePad) {
                            cy = cy < 0 ? 0 : (cy >= n_y ? n_y - 1 : cy);
                        } else if (cy < 0 || cy >= n_y) {
                            continue;
                        }
                        const float wk = weights[k + r];
                        const float* __restrict__ sp = s_plane + static_cast<int64_t>(cy) * nx + x0;
                        for (int i = 0; i < xlen; ++i) {
                            acc[i] += wk * sp[i];
                        }
                    }
                    for (int i = 0; i < xlen; ++i) d_row[x0 + i] = acc[i];
                }
            }
        });
    } else {
        at::parallel_for(0, n_rows, grain, [&](int64_t rb, int64_t re) {
            for (int64_t row = rb; row < re; ++row) {
                const int iy = static_cast<int>(row % ny);
                const int64_t bz = row / ny;
                const int iz = static_cast<int>(bz % nz);
                const int64_t b = bz / nz;
                const float* __restrict__ s_vol_y = src + b * vol + static_cast<int64_t>(iy) * nx;
                float* __restrict__ d_row = dst + row * nx;
                for (int x0 = 0; x0 < n_x; x0 += 64) {
                    const int xlen = (x0 + 64 <= n_x) ? 64 : (n_x - x0);
                    float acc[64];
                    for (int i = 0; i < xlen; ++i) acc[i] = 0.0f;
                    for (int k = -r; k <= r; ++k) {
                        int cz = iz + k;
                        if constexpr (ReplicatePad) {
                            cz = cz < 0 ? 0 : (cz >= n_z ? n_z - 1 : cz);
                        } else if (cz < 0 || cz >= n_z) {
                            continue;
                        }
                        const float wk = weights[k + r];
                        const float* __restrict__ sp = s_vol_y + static_cast<int64_t>(cz) * plane + x0;
                        for (int i = 0; i < xlen; ++i) {
                            acc[i] += wk * sp[i];
                        }
                    }
                    for (int i = 0; i < xlen; ++i) d_row[x0 + i] = acc[i];
                }
            }
        });
    }
}

}  // namespace

void conv1d_3d_cf_cpu(
    at::Tensor src_t,
    at::Tensor weights_t,
    at::Tensor dst_t,
    int64_t bc,
    int64_t nz,
    int64_t ny,
    int64_t nx,
    int64_t radius,
    int64_t axis) {
    conv1d_3d_cf_impl_cpu<true>(src_t, weights_t, dst_t, bc, nz, ny, nx, radius, axis);
}

void conv1d_zero_3d_cf_cpu(
    at::Tensor src_t,
    at::Tensor weights_t,
    at::Tensor dst_t,
    int64_t bc,
    int64_t nz,
    int64_t ny,
    int64_t nx,
    int64_t radius,
    int64_t axis) {
    conv1d_3d_cf_impl_cpu<false>(src_t, weights_t, dst_t, bc, nz, ny, nx, radius, axis);
}

void conv1d_3d_cl_cpu(
    at::Tensor src_t,
    at::Tensor weights_t,
    at::Tensor dst_t,
    int64_t batch,
    int64_t nz,
    int64_t ny,
    int64_t nx,
    int64_t channels,
    int64_t radius,
    int64_t axis) {
    const float* __restrict__ src = src_t.data_ptr<float>();
    const float* __restrict__ weights = weights_t.data_ptr<float>();
    float* __restrict__ dst = dst_t.data_ptr<float>();
    const int n_z = static_cast<int>(nz);
    const int n_y = static_cast<int>(ny);
    const int n_x = static_cast<int>(nx);
    const int n_c = static_cast<int>(channels);
    const int r = static_cast<int>(radius);
    const int64_t row_s = nx * channels;
    const int64_t plane_s = ny * row_s;
    const int64_t vol_s = nz * plane_s;
    const int64_t n_rows = batch * nz * ny;
    if (n_rows <= 0 || row_s <= 0) return;

    pybind11::gil_scoped_release no_gil;
    const int64_t grain = std::max<int64_t>(1, 1024 / std::max<int64_t>(1, row_s));

    if (axis == 2) {
        at::parallel_for(0, n_rows, grain, [&](int64_t rb, int64_t re) {
            for (int64_t row = rb; row < re; ++row) {
                const float* __restrict__ s_row = src + row * row_s;
                float* __restrict__ d_row = dst + row * row_s;
                for (int ix = 0; ix < n_x; ++ix) {
                    for (int c0 = 0; c0 < n_c; c0 += 16) {
                        const int clen = (c0 + 16 <= n_c) ? 16 : (n_c - c0);
                        float acc[16];
                        for (int c = 0; c < clen; ++c) acc[c] = 0.0f;
                        for (int k = -r; k <= r; ++k) {
                            int cx = ix + k;
                            cx = cx < 0 ? 0 : (cx >= n_x ? n_x - 1 : cx);
                            const float wk = weights[k + r];
                            const float* __restrict__ sp = s_row + static_cast<int64_t>(cx) * channels + c0;
                            for (int c = 0; c < clen; ++c) {
                                acc[c] += wk * sp[c];
                            }
                        }
                        float* __restrict__ dp = d_row + static_cast<int64_t>(ix) * channels + c0;
                        for (int c = 0; c < clen; ++c) dp[c] = acc[c];
                    }
                }
            }
        });
    } else if (axis == 1) {
        at::parallel_for(0, n_rows, grain, [&](int64_t rb, int64_t re) {
            for (int64_t row = rb; row < re; ++row) {
                const int iy = static_cast<int>(row % ny);
                const int64_t bz = row / ny;
                const float* __restrict__ s_plane = src + bz * plane_s;
                float* __restrict__ d_row = dst + row * row_s;
                const int row_len = static_cast<int>(row_s);
                for (int x0 = 0; x0 < row_len; x0 += 64) {
                    const int xlen = (x0 + 64 <= row_len) ? 64 : (row_len - x0);
                    float acc[64];
                    for (int i = 0; i < xlen; ++i) acc[i] = 0.0f;
                    for (int k = -r; k <= r; ++k) {
                        int cy = iy + k;
                        cy = cy < 0 ? 0 : (cy >= n_y ? n_y - 1 : cy);
                        const float wk = weights[k + r];
                        const float* __restrict__ sp = s_plane + static_cast<int64_t>(cy) * row_s + x0;
                        for (int i = 0; i < xlen; ++i) {
                            acc[i] += wk * sp[i];
                        }
                    }
                    for (int i = 0; i < xlen; ++i) d_row[x0 + i] = acc[i];
                }
            }
        });
    } else {
        at::parallel_for(0, n_rows, grain, [&](int64_t rb, int64_t re) {
            for (int64_t row = rb; row < re; ++row) {
                const int iy = static_cast<int>(row % ny);
                const int64_t bz = row / ny;
                const int iz = static_cast<int>(bz % nz);
                const int64_t b = bz / nz;
                const float* __restrict__ s_vol_y = src + b * vol_s + static_cast<int64_t>(iy) * row_s;
                float* __restrict__ d_row = dst + row * row_s;
                const int row_len = static_cast<int>(row_s);
                for (int x0 = 0; x0 < row_len; x0 += 64) {
                    const int xlen = (x0 + 64 <= row_len) ? 64 : (row_len - x0);
                    float acc[64];
                    for (int i = 0; i < xlen; ++i) acc[i] = 0.0f;
                    for (int k = -r; k <= r; ++k) {
                        int cz = iz + k;
                        cz = cz < 0 ? 0 : (cz >= n_z ? n_z - 1 : cz);
                        const float wk = weights[k + r];
                        const float* __restrict__ sp = s_vol_y + static_cast<int64_t>(cz) * plane_s + x0;
                        for (int i = 0; i < xlen; ++i) {
                            acc[i] += wk * sp[i];
                        }
                    }
                    for (int i = 0; i < xlen; ++i) d_row[x0 + i] = acc[i];
                }
            }
        });
    }
}

void direct_invert_loop_3d_cpu(
    at::Tensor field_t,
    at::Tensor v_t,
    at::Tensor m_vox_t,
    at::Tensor err_t,
    at::Tensor snorm_t,
    int64_t nz,
    int64_t ny,
    int64_t nx,
    int64_t iterations,
    double max_thresh_d,
    double mean_thresh_d,
    double mean_denom_d) {
    const float* __restrict__ field = field_t.data_ptr<float>();
    float* __restrict__ v = v_t.data_ptr<float>();
    const float* __restrict__ m_vox = m_vox_t.data_ptr<float>();
    float* __restrict__ err_out = err_t.data_ptr<float>();
    float* __restrict__ snorm_out = snorm_t.data_ptr<float>();

    const int n_z = static_cast<int>(nz);
    const int n_y = static_cast<int>(ny);
    const int n_x = static_cast<int>(nx);
    const int64_t plane = ny * nx;
    const int64_t n_rows = nz * ny;
    const int64_t n_vox = n_rows * nx;
    if (n_vox <= 0 || iterations <= 0) return;

    thread_local std::vector<float> row_max_vec;
    thread_local std::vector<double> row_sum_vec;
    thread_local std::vector<int> row_xlo_vec;
    thread_local std::vector<int> row_xhi_vec;
    thread_local std::vector<int64_t> active_rows_vec;
    const size_t n_rows_sz = static_cast<size_t>(n_rows);
    if (row_max_vec.size() < n_rows_sz) {
        row_max_vec.resize(n_rows_sz);
        row_sum_vec.resize(n_rows_sz);
        row_xlo_vec.resize(n_rows_sz);
        row_xhi_vec.resize(n_rows_sz);
        active_rows_vec.resize(n_rows_sz);
    }

    float* __restrict__ row_max = row_max_vec.data();
    double* __restrict__ row_sum = row_sum_vec.data();
    int* __restrict__ row_xlo = row_xlo_vec.data();
    int* __restrict__ row_xhi = row_xhi_vec.data();
    int64_t* __restrict__ active_rows = active_rows_vec.data();

    const float max_thresh = static_cast<float>(max_thresh_d);
    const float mean_thresh = static_cast<float>(mean_thresh_d);
    const double mean_denom = mean_denom_d;
    const float m0 = m_vox[0], m1 = m_vox[1], m2 = m_vox[2];
    const float m3 = m_vox[3], m4 = m_vox[4], m5 = m_vox[5];
    const float m6 = m_vox[6], m7 = m_vox[7], m8 = m_vox[8];
    const float isx = m_vox[9], isy = m_vox[10], isz = m_vox[11];

    pybind11::gil_scoped_release no_gil;
    const int64_t grain0 = std::max<int64_t>(1, 1024 / std::max<int64_t>(1, nx));

    at::parallel_for(0, n_rows, grain0, [&](int64_t rb, int64_t re) {
        for (int64_t row = rb; row < re; ++row) {
            const int iy = static_cast<int>(row % ny);
            const int iz = static_cast<int>(row / ny);
            const bool interior_yz = (iz > 0 && iz < n_z - 1 && iy > 0 && iy < n_y - 1);
            const float fiy = static_cast<float>(iy);
            const float fiz = static_cast<float>(iz);
            const int64_t row_base = row * nx;

            float r_max = 0.0f;
            double r_sum = 0.0;
            int xlo = n_x;
            int xhi = -1;

            for (int ix = 0; ix < n_x; ++ix) {
                const int64_t tid = row_base + ix;
                const float vx = v[tid];
                const float vy = v[n_vox + tid];
                const float vz = v[2 * n_vox + tid];
                const float fx_c = field[tid];
                const float fy_c = field[n_vox + tid];
                const float fz_c = field[2 * n_vox + tid];
                const bool field_zero = (fx_c == 0.0f && fy_c == 0.0f && fz_c == 0.0f);

                if (vx == 0.0f && vy == 0.0f && vz == 0.0f && field_zero) {
                    snorm_out[tid] = 0.0f;
                    continue;
                }

                const bool is_interior = interior_yz && (ix > 0 && ix < n_x - 1);
                if (is_interior || !field_zero) {
                    if (ix < xlo) xlo = ix;
                    if (ix > xhi) xhi = ix;
                }

                const float gx = static_cast<float>(ix) + m0 * vx + m1 * vy + m2 * vz;
                const float gy = fiy + m3 * vx + m4 * vy + m5 * vz;
                const float gz = fiz + m6 * vx + m7 * vy + m8 * vz;

                float fx_v, fy_v, fz_v;
                sample_border_3ch_strided_cpu(
                    field, gx, gy, gz, n_z, n_y, n_x, n_vox, plane, nx, &fx_v, &fy_v, &fz_v);

                const float ex = vx + fx_v;
                const float ey = vy + fy_v;
                const float ez = vz + fz_v;

                err_out[tid] = ex;
                err_out[n_vox + tid] = ey;
                err_out[2 * n_vox + tid] = ez;

                const float dx = ex * isx;
                const float dy = ey * isy;
                const float dz = ez * isz;
                const float sn = std::sqrt(dx * dx + dy * dy + dz * dz);
                snorm_out[tid] = sn;
                r_max = (std::isnan(sn) || sn > r_max) ? sn : r_max;
                r_sum += static_cast<double>(sn);
            }

            row_max[row] = r_max;
            row_sum[row] = r_sum;
            row_xlo[row] = xlo;
            row_xhi[row] = xhi;
        }
    });

    float g_max0 = 0.0f;
    double g_sum0 = 0.0;
    int64_t n_active = 0;
    int64_t active_span_sum = 0;
    for (int64_t row = 0; row < n_rows; ++row) {
        const float rm = row_max[row];
        g_max0 = (std::isnan(rm) || rm > g_max0) ? rm : g_max0;
        g_sum0 += row_sum[row];
        const int xlo = row_xlo[row];
        const int xhi = row_xhi[row];
        if (xlo <= xhi) {
            active_rows[n_active++] = row;
            active_span_sum += static_cast<int64_t>(xhi - xlo + 1);
        }
    }

    float max_err = g_max0;
    float mean_err = static_cast<float>(g_sum0 / mean_denom);
    const float eps0 = 0.75f;
    const float clip0 = eps0 * max_err;

    at::parallel_for(0, n_rows, grain0, [&](int64_t rb, int64_t re) {
        for (int64_t row = rb; row < re; ++row) {
            const int iy = static_cast<int>(row % ny);
            const int iz = static_cast<int>(row / ny);
            const int64_t row_base = row * nx;

            if (iz == 0 || iz == n_z - 1 || iy == 0 || iy == n_y - 1 || n_x <= 2) {
                for (int ix = 0; ix < n_x; ++ix) {
                    const int64_t tid = row_base + ix;
                    v[tid] = 0.0f;
                    v[n_vox + tid] = 0.0f;
                    v[2 * n_vox + tid] = 0.0f;
                }
                continue;
            }

            v[row_base] = 0.0f;
            v[n_vox + row_base] = 0.0f;
            v[2 * n_vox + row_base] = 0.0f;
            const int64_t last_tid = row_base + (n_x - 1);
            v[last_tid] = 0.0f;
            v[n_vox + last_tid] = 0.0f;
            v[2 * n_vox + last_tid] = 0.0f;

            const int ix_start = std::max(1, row_xlo[row]);
            const int ix_end = std::min(n_x - 2, row_xhi[row]);
            for (int ix = ix_start; ix <= ix_end; ++ix) {
                const int64_t tid = row_base + ix;
                const float sn = snorm_out[tid];
                if (sn == 0.0f) continue;
                const float denom = sn < 1e-10f ? 1e-10f : sn;
                const float clip_scale = (sn > clip0) ? (clip0 / denom) : 1.0f;
                const float factor = eps0 * clip_scale;
                v[tid] -= factor * err_out[tid];
                v[n_vox + tid] -= factor * err_out[n_vox + tid];
                v[2 * n_vox + tid] -= factor * err_out[2 * n_vox + tid];
            }
        }
    });

    if (iterations <= 1 || n_active == 0) {
        return;
    }

    const int64_t grain_act = std::max<int64_t>(
        1, (512 * n_active) / std::max<int64_t>(1, active_span_sum));

    for (int64_t iteration = 1; iteration < iterations; ++iteration) {
        if (max_err <= max_thresh || mean_err <= mean_thresh) {
            break;
        }

        at::parallel_for(0, n_active, grain_act, [&](int64_t ab, int64_t ae) {
            for (int64_t ai = ab; ai < ae; ++ai) {
                const int64_t row = active_rows[ai];
                const int iy = static_cast<int>(row % ny);
                const int iz = static_cast<int>(row / ny);
                const float fiy = static_cast<float>(iy);
                const float fiz = static_cast<float>(iz);
                const int64_t row_base = row * nx;
                const int xlo = row_xlo[row];
                const int xhi = row_xhi[row];

                float r_max = 0.0f;
                double r_sum = 0.0;

                for (int ix = xlo; ix <= xhi; ++ix) {
                    const int64_t tid = row_base + ix;
                    const float vx = v[tid];
                    const float vy = v[n_vox + tid];
                    const float vz = v[2 * n_vox + tid];

                    if (vx == 0.0f && vy == 0.0f && vz == 0.0f &&
                        field[tid] == 0.0f && field[n_vox + tid] == 0.0f && field[2 * n_vox + tid] == 0.0f) {
                        snorm_out[tid] = 0.0f;
                        continue;
                    }

                    const float gx = static_cast<float>(ix) + m0 * vx + m1 * vy + m2 * vz;
                    const float gy = fiy + m3 * vx + m4 * vy + m5 * vz;
                    const float gz = fiz + m6 * vx + m7 * vy + m8 * vz;

                    float fx_v, fy_v, fz_v;
                    sample_border_3ch_strided_cpu(
                        field, gx, gy, gz, n_z, n_y, n_x, n_vox, plane, nx, &fx_v, &fy_v, &fz_v);

                    const float ex = vx + fx_v;
                    const float ey = vy + fy_v;
                    const float ez = vz + fz_v;

                    err_out[tid] = ex;
                    err_out[n_vox + tid] = ey;
                    err_out[2 * n_vox + tid] = ez;

                    const float dx = ex * isx;
                    const float dy = ey * isy;
                    const float dz = ez * isz;
                    const float sn = std::sqrt(dx * dx + dy * dy + dz * dz);
                    snorm_out[tid] = sn;
                    r_max = (std::isnan(sn) || sn > r_max) ? sn : r_max;
                    r_sum += static_cast<double>(sn);
                }

                row_max[ai] = r_max;
                row_sum[ai] = r_sum;
            }
        });

        float g_max = 0.0f;
        double g_sum = 0.0;
        for (int64_t ai = 0; ai < n_active; ++ai) {
            const float rm = row_max[ai];
            g_max = (std::isnan(rm) || rm > g_max) ? rm : g_max;
            g_sum += row_sum[ai];
        }
        max_err = g_max;
        mean_err = static_cast<float>(g_sum / mean_denom);

        const float eps = 0.5f;
        const float clip_threshold = eps * max_err;

        at::parallel_for(0, n_active, grain_act, [&](int64_t ab, int64_t ae) {
            for (int64_t ai = ab; ai < ae; ++ai) {
                const int64_t row = active_rows[ai];
                const int iy = static_cast<int>(row % ny);
                const int iz = static_cast<int>(row / ny);
                if (iz == 0 || iz == n_z - 1 || iy == 0 || iy == n_y - 1 || n_x <= 2) {
                    continue;
                }
                const int64_t row_base = row * nx;
                const int ix_start = std::max(1, row_xlo[row]);
                const int ix_end = std::min(n_x - 2, row_xhi[row]);
                for (int ix = ix_start; ix <= ix_end; ++ix) {
                    const int64_t tid = row_base + ix;
                    const float sn = snorm_out[tid];
                    if (sn == 0.0f) continue;
                    const float denom = sn < 1e-10f ? 1e-10f : sn;
                    const float clip_scale = (sn > clip_threshold) ? (clip_threshold / denom) : 1.0f;
                    const float factor = eps * clip_scale;
                    v[tid] -= factor * err_out[tid];
                    v[n_vox + tid] -= factor * err_out[n_vox + tid];
                    v[2 * n_vox + tid] -= factor * err_out[2 * n_vox + tid];
                }
            }
        });
    }
}

void direct_advect_3d_cpu(
    at::Tensor inv_field_t,
    at::Tensor inv_inc_t,
    at::Tensor white_prob_t,
    at::Tensor white_contour_t,
    at::Tensor gray_mask_t,
    at::Tensor active_t,
    at::Tensor m_vox_t,
    at::Tensor integrated_t,
    at::Tensor velocity_t,
    at::Tensor thickness_t,
    at::Tensor hit_t,
    at::Tensor total_t,
    at::Tensor warped_white_out_t,
    int64_t nz,
    int64_t ny,
    int64_t nx,
    int64_t point) {
    float* __restrict__ inv_field = inv_field_t.data_ptr<float>();
    const float* __restrict__ inv_inc = inv_inc_t.data_ptr<float>();
    const float* __restrict__ white_prob = white_prob_t.data_ptr<float>();
    const float* __restrict__ white_contour = white_contour_t.data_ptr<float>();
    const float* __restrict__ gray_mask = gray_mask_t.data_ptr<float>();
    const float* __restrict__ active = active_t.data_ptr<float>();
    const float* __restrict__ m_vox = m_vox_t.data_ptr<float>();
    float* __restrict__ integrated = integrated_t.data_ptr<float>();
    float* __restrict__ velocity = velocity_t.data_ptr<float>();
    float* __restrict__ thickness = thickness_t.data_ptr<float>();
    float* __restrict__ hit = hit_t.data_ptr<float>();
    float* __restrict__ total = total_t.data_ptr<float>();
    float* __restrict__ warped_white_out = warped_white_out_t.data_ptr<float>();

    const int n_z = static_cast<int>(nz);
    const int n_y = static_cast<int>(ny);
    const int n_x = static_cast<int>(nx);
    const int pt = static_cast<int>(point);
    const int64_t plane = ny * nx;
    const int64_t n_rows = nz * ny;
    const int64_t n_vox = n_rows * nx;
    if (n_vox <= 0) return;

    const float m0 = m_vox[0], m1 = m_vox[1], m2 = m_vox[2];
    const float m3 = m_vox[3], m4 = m_vox[4], m5 = m_vox[5];
    const float m6 = m_vox[6], m7 = m_vox[7], m8 = m_vox[8];

    pybind11::gil_scoped_release no_gil;
    const int64_t grain = std::max<int64_t>(1, 1024 / std::max<int64_t>(1, nx));

    at::parallel_for(0, n_rows, grain, [&](int64_t rb, int64_t re) {
        for (int64_t row = rb; row < re; ++row) {
            const int iy = static_cast<int>(row % ny);
            const int iz = static_cast<int>(row / ny);
            const float fiy = static_cast<float>(iy);
            const float fiz = static_cast<float>(iz);
            const int64_t row_base = row * nx;

            for (int ix = 0; ix < n_x; ++ix) {
                const int64_t tid = row_base + ix;
                const float act = active[tid];
                const float ivx = inv_field[tid];
                const float ivy = inv_field[n_vox + tid];
                const float ivz = inv_field[2 * n_vox + tid];

                const bool zero_adv =
                    (act == 0.0f) && (ivx == 0.0f) && (ivy == 0.0f) && (ivz == 0.0f) &&
                    (inv_inc[tid] == 0.0f) && (inv_inc[n_vox + tid] == 0.0f) && (inv_inc[2 * n_vox + tid] == 0.0f);
                if (zero_adv) {
                    warped_white_out[tid] = white_prob[tid];
                    if (pt == 0) {
                        hit[tid] = 0.0f;
                        thickness[tid] = 0.0f;
                        total[tid] = 0.0f;
                        integrated[tid] = 0.0f;
                        integrated[n_vox + tid] = 0.0f;
                        integrated[2 * n_vox + tid] = 0.0f;
                        velocity[tid] = 0.0f;
                        velocity[n_vox + tid] = 0.0f;
                        velocity[2 * n_vox + tid] = 0.0f;
                    }
                    continue;
                }

                const float fix = static_cast<float>(ix);
                const float cgx = fix + m0 * ivx + m1 * ivy + m2 * ivz;
                const float cgy = fiy + m3 * ivx + m4 * ivy + m5 * ivz;
                const float cgz = fiz + m6 * ivx + m7 * ivy + m8 * ivz;

                float sdx, sdy, sdz;
                sample_border_3ch_strided_cpu(
                    inv_inc, cgx, cgy, cgz, n_z, n_y, n_x, n_vox, plane, nx, &sdx, &sdy, &sdz);

                const float nvx = ivx + sdx;
                const float nvy = ivy + sdy;
                const float nvz = ivz + sdz;

                const float igx = fix + m0 * nvx + m1 * nvy + m2 * nvz;
                const float igy = fiy + m3 * nvx + m4 * nvy + m5 * nvz;
                const float igz = fiz + m6 * nvx + m7 * nvy + m8 * nvz;

                warped_white_out[tid] = sample_border_1ch_strided_cpu(
                    white_prob, igx, igy, igz, n_z, n_y, n_x, plane, nx);

                if (pt == 0) {
                    const float ux = integrated[tid];
                    const float uy = integrated[n_vox + tid];
                    const float uz = integrated[2 * n_vox + tid];
                    const float norm = std::sqrt(ux * ux + uy * uy + uz * uz);
                    const float wc = white_contour[tid];
                    const float th = norm * wc;
                    hit[tid] = wc;
                    thickness[tid] = th;
                    total[tid] = th;
                    integrated[tid] = 0.0f;
                    integrated[n_vox + tid] = 0.0f;
                    integrated[2 * n_vox + tid] = 0.0f;
                    velocity[tid] *= act;
                    velocity[n_vox + tid] *= act;
                    velocity[2 * n_vox + tid] *= act;
                } else {
                    const float gm = gray_mask[tid];
                    if (gm != 0.0f) {
                        float wc_s, th_s;
                        sample_zeros_2ch_strided_cpu(
                            white_contour, thickness, igx, igy, igz, n_z, n_y, n_x, plane, nx, &wc_s, &th_s);
                        hit[tid] += wc_s * gm;
                        total[tid] += th_s * gm;
                    }
                    integrated[tid] *= act;
                    integrated[n_vox + tid] *= act;
                    integrated[2 * n_vox + tid] *= act;
                }

                inv_field[tid] = nvx * act;
                inv_field[n_vox + tid] = nvy * act;
                inv_field[2 * n_vox + tid] = nvz * act;
            }
        }
    });
}

void direct_grad_force_3d_cpu(
    at::Tensor smoothed_white_t,
    at::Tensor warped_white_t,
    at::Tensor gray_prob_t,
    at::Tensor gray_mask_t,
    at::Tensor m_vox_t,
    at::Tensor fwd_inc_t,
    at::Tensor energy_t,
    int64_t nz,
    int64_t ny,
    int64_t nx,
    double grad_step_d) {
    const float* __restrict__ smoothed_white = smoothed_white_t.data_ptr<float>();
    const float* __restrict__ warped_white = warped_white_t.data_ptr<float>();
    const float* __restrict__ gray_prob = gray_prob_t.data_ptr<float>();
    const float* __restrict__ gray_mask = gray_mask_t.data_ptr<float>();
    const float* __restrict__ m_vox = m_vox_t.data_ptr<float>();
    float* __restrict__ fwd_inc = fwd_inc_t.data_ptr<float>();
    float* __restrict__ energy_ptr = energy_t.data_ptr<float>();

    const int n_z = static_cast<int>(nz);
    const int n_y = static_cast<int>(ny);
    const int n_x = static_cast<int>(nx);
    const int64_t plane = ny * nx;
    const int64_t n_rows = nz * ny;
    const int64_t n_vox = n_rows * nx;
    if (n_vox <= 0) return;

    thread_local std::vector<double> row_energy_vec;
    if (row_energy_vec.size() < static_cast<size_t>(n_rows)) {
        row_energy_vec.resize(static_cast<size_t>(n_rows));
    }
    double* __restrict__ row_energy = row_energy_vec.data();

    const float inv_sx = m_vox[9];
    const float inv_sy = m_vox[10];
    const float inv_sz = m_vox[11];
    const float grad_step = static_cast<float>(grad_step_d);

    pybind11::gil_scoped_release no_gil;
    const int64_t grain = std::max<int64_t>(1, 1024 / std::max<int64_t>(1, nx));

    at::parallel_for(0, n_rows, grain, [&](int64_t rb, int64_t re) {
        for (int64_t row = rb; row < re; ++row) {
            const int iy = static_cast<int>(row % ny);
            const int iz = static_cast<int>(row / ny);
            const int64_t row_base = row * nx;
            double r_e = 0.0;

            for (int ix = 0; ix < n_x; ++ix) {
                const int64_t tid = row_base + ix;
                const float gm = gray_mask[tid];
                const float ww = warped_white[tid];
                const float gp = gray_prob[tid];
                const float delta = ww - gp;

                if (gm != 0.0f) {
                    r_e += static_cast<double>(abs_f32_cpu(delta) * gm);

                    float gx = 0.0f;
                    if (n_x > 1) {
                        if (ix == 0) gx = (smoothed_white[tid + 1] - smoothed_white[tid]) * inv_sx;
                        else if (ix == n_x - 1) gx = (smoothed_white[tid] - smoothed_white[tid - 1]) * inv_sx;
                        else gx = (smoothed_white[tid + 1] - smoothed_white[tid - 1]) * (0.5f * inv_sx);
                    }

                    float gy = 0.0f;
                    if (n_y > 1) {
                        if (iy == 0) gy = (smoothed_white[tid + nx] - smoothed_white[tid]) * inv_sy;
                        else if (iy == n_y - 1) gy = (smoothed_white[tid] - smoothed_white[tid - nx]) * inv_sy;
                        else gy = (smoothed_white[tid + nx] - smoothed_white[tid - nx]) * (0.5f * inv_sy);
                    }

                    float gz = 0.0f;
                    if (n_z > 1) {
                        if (iz == 0) gz = (smoothed_white[tid + plane] - smoothed_white[tid]) * inv_sz;
                        else if (iz == n_z - 1) gz = (smoothed_white[tid] - smoothed_white[tid - plane]) * inv_sz;
                        else gz = (smoothed_white[tid + plane] - smoothed_white[tid - plane]) * (0.5f * inv_sz);
                    }

                    const float norm = std::sqrt(gx * gx + gy * gy + gz * gz);
                    if (norm > 1e-3f) {
                        const float inv_n = 1.0f / norm;
                        gx *= inv_n;
                        gy *= inv_n;
                        gz *= inv_n;
                    } else {
                        gx = 0.0f;
                        gy = 0.0f;
                        gz = 0.0f;
                    }

                    const float speed = -delta * gp * gm * grad_step;
                    fwd_inc[tid] += sanitize_nan_inf_cpu(gx * speed);
                    fwd_inc[n_vox + tid] += sanitize_nan_inf_cpu(gy * speed);
                    fwd_inc[2 * n_vox + tid] += sanitize_nan_inf_cpu(gz * speed);
                } else if (!std::isfinite(delta)) {
                    r_e += static_cast<double>(abs_f32_cpu(delta) * gm);
                }
            }

            row_energy[row] = r_e;
        }
    });

    double total_e = 0.0;
    for (int64_t row = 0; row < n_rows; ++row) {
        total_e += row_energy[row];
    }
    *energy_ptr += static_cast<float>(total_e);
}

// ============================================================================
// Independent-Batch 4D (B, C, Z_max, Y_max, X_max) Per-Item Bounded Kernels
// ============================================================================

void conv1d_batch_3d_cf_cpu(
    at::Tensor src_t,
    at::Tensor weights_2d_t,
    at::Tensor radii_t,
    at::Tensor dims_t,
    at::Tensor dst_t,
    int64_t batch,
    int64_t channels,
    int64_t z_max,
    int64_t y_max,
    int64_t x_max,
    int64_t axis) {
    const float* __restrict__ src = src_t.data_ptr<float>();
    const float* __restrict__ weights_2d = weights_2d_t.data_ptr<float>();
    const int32_t* __restrict__ radii = radii_t.data_ptr<int32_t>();
    const int32_t* __restrict__ dims = dims_t.data_ptr<int32_t>();
    float* __restrict__ dst = dst_t.data_ptr<float>();

    const int64_t w_stride = weights_2d_t.size(1);
    const int64_t plane_max = y_max * x_max;
    const int64_t vol_max = z_max * plane_max;
    const int64_t bc = batch * channels;
    const int64_t n_rows = bc * z_max * y_max;
    if (n_rows <= 0 || x_max <= 0) return;

    pybind11::gil_scoped_release no_gil;
    const int64_t grain = std::max<int64_t>(1, 1024 / std::max<int64_t>(1, x_max));

    at::parallel_for(0, n_rows, grain, [&](int64_t rb, int64_t re) {
        for (int64_t row = rb; row < re; ++row) {
            const int iy = static_cast<int>(row % y_max);
            const int64_t tmp = row / y_max;
            const int iz = static_cast<int>(tmp % z_max);
            const int64_t bc_idx = tmp / z_max;
            const int64_t b = bc_idx / channels;

            const int nz_b = dims[3 * b];
            const int ny_b = dims[3 * b + 1];
            const int nx_b = dims[3 * b + 2];
            float* __restrict__ d_row = dst + row * x_max;

            if (iz >= nz_b || iy >= ny_b || nx_b <= 0) {
                for (int ix = 0; ix < static_cast<int>(x_max); ++ix) d_row[ix] = 0.0f;
                continue;
            }

            const int r = radii[b];
            const float* __restrict__ w = weights_2d + b * w_stride;
            if (r <= 0) {
                const float* __restrict__ s_row = src + row * x_max;
                for (int ix = 0; ix < nx_b; ++ix) d_row[ix] = s_row[ix];
                for (int ix = nx_b; ix < static_cast<int>(x_max); ++ix) d_row[ix] = 0.0f;
                continue;
            }

            if (axis == 2) {
                const float* __restrict__ s_row = src + row * x_max;
                const int left_end = std::min(r, nx_b);
                for (int ix = 0; ix < left_end; ++ix) {
                    float acc = 0.0f;
                    for (int k = -r; k <= r; ++k) {
                        int cx = ix + k;
                        cx = cx < 0 ? 0 : (cx >= nx_b ? nx_b - 1 : cx);
                        acc += w[k + r] * s_row[cx];
                    }
                    d_row[ix] = acc;
                }
                const int mid_end = std::max(left_end, nx_b - r);
                for (int x0 = left_end; x0 < mid_end; x0 += 64) {
                    const int xlen = (x0 + 64 <= mid_end) ? 64 : (mid_end - x0);
                    float acc[64];
                    for (int i = 0; i < xlen; ++i) acc[i] = 0.0f;
                    for (int k = -r; k <= r; ++k) {
                        const float wk = w[k + r];
                        const float* __restrict__ sp = s_row + x0 + k;
                        for (int i = 0; i < xlen; ++i) {
                            acc[i] += wk * sp[i];
                        }
                    }
                    for (int i = 0; i < xlen; ++i) d_row[x0 + i] = acc[i];
                }
                for (int ix = mid_end; ix < nx_b; ++ix) {
                    float acc = 0.0f;
                    for (int k = -r; k <= r; ++k) {
                        int cx = ix + k;
                        cx = cx < 0 ? 0 : (cx >= nx_b ? nx_b - 1 : cx);
                        acc += w[k + r] * s_row[cx];
                    }
                    d_row[ix] = acc;
                }
            } else if (axis == 1) {
                const float* __restrict__ s_plane = src + (bc_idx * z_max + iz) * plane_max;
                for (int x0 = 0; x0 < nx_b; x0 += 64) {
                    const int xlen = (x0 + 64 <= nx_b) ? 64 : (nx_b - x0);
                    float acc[64];
                    for (int i = 0; i < xlen; ++i) acc[i] = 0.0f;
                    for (int k = -r; k <= r; ++k) {
                        int cy = iy + k;
                        cy = cy < 0 ? 0 : (cy >= ny_b ? ny_b - 1 : cy);
                        const float wk = w[k + r];
                        const float* __restrict__ sp = s_plane + static_cast<int64_t>(cy) * x_max + x0;
                        for (int i = 0; i < xlen; ++i) acc[i] += wk * sp[i];
                    }
                    for (int i = 0; i < xlen; ++i) d_row[x0 + i] = acc[i];
                }
            } else {
                const float* __restrict__ s_vol_y = src + bc_idx * vol_max + static_cast<int64_t>(iy) * x_max;
                for (int x0 = 0; x0 < nx_b; x0 += 64) {
                    const int xlen = (x0 + 64 <= nx_b) ? 64 : (nx_b - x0);
                    float acc[64];
                    for (int i = 0; i < xlen; ++i) acc[i] = 0.0f;
                    for (int k = -r; k <= r; ++k) {
                        int cz = iz + k;
                        cz = cz < 0 ? 0 : (cz >= nz_b ? nz_b - 1 : cz);
                        const float wk = w[k + r];
                        const float* __restrict__ sp = s_vol_y + static_cast<int64_t>(cz) * plane_max + x0;
                        for (int i = 0; i < xlen; ++i) acc[i] += wk * sp[i];
                    }
                    for (int i = 0; i < xlen; ++i) d_row[x0 + i] = acc[i];
                }
            }
            for (int ix = nx_b; ix < static_cast<int>(x_max); ++ix) d_row[ix] = 0.0f;
        }
    });
}

void direct_binary_contour_batch_3d_cpu(
    at::Tensor mask_t,
    at::Tensor dims_t,
    at::Tensor contour_out_t) {
    const float* __restrict__ mask = mask_t.data_ptr<float>();
    const int32_t* __restrict__ dims = dims_t.data_ptr<int32_t>();
    float* __restrict__ out = contour_out_t.data_ptr<float>();

    const int64_t batch = mask_t.size(0);
    const int64_t z_max = mask_t.size(2);
    const int64_t y_max = mask_t.size(3);
    const int64_t x_max = mask_t.size(4);
    const int64_t plane_max = y_max * x_max;
    const int64_t vol_max = z_max * plane_max;
    const int64_t n_rows = batch * z_max * y_max;
    if (n_rows <= 0 || x_max <= 0) return;

    pybind11::gil_scoped_release no_gil;
    const int64_t grain = std::max<int64_t>(1, 1024 / std::max<int64_t>(1, x_max));

    at::parallel_for(0, n_rows, grain, [&](int64_t rb, int64_t re) {
        for (int64_t row = rb; row < re; ++row) {
            const int iy = static_cast<int>(row % y_max);
            const int64_t tmp = row / y_max;
            const int iz = static_cast<int>(tmp % z_max);
            const int64_t b = tmp / z_max;
            const int nz_b = dims[3 * b];
            const int ny_b = dims[3 * b + 1];
            const int nx_b = dims[3 * b + 2];
            float* __restrict__ d_row = out + row * x_max;

            if (iz >= nz_b || iy >= ny_b || nx_b <= 0) {
                for (int ix = 0; ix < static_cast<int>(x_max); ++ix) d_row[ix] = 0.0f;
                continue;
            }

            const float* __restrict__ m_vol = mask + b * vol_max;
            const int zlo = std::max(0, iz - 1);
            const int zhi = std::min(nz_b - 1, iz + 1);
            const int ylo = std::max(0, iy - 1);
            const int yhi = std::min(ny_b - 1, iy + 1);

            for (int ix = 0; ix < nx_b; ++ix) {
                if (!(m_vol[iz * plane_max + iy * x_max + ix] > 0.0f)) {
                    d_row[ix] = 0.0f;
                    continue;
                }
                const int xlo = std::max(0, ix - 1);
                const int xhi = std::min(nx_b - 1, ix + 1);
                bool all_pos = true;
                for (int cz = zlo; cz <= zhi && all_pos; ++cz) {
                    for (int cy = ylo; cy <= yhi && all_pos; ++cy) {
                        const float* __restrict__ mr = m_vol + cz * plane_max + cy * x_max;
                        for (int cx = xlo; cx <= xhi; ++cx) {
                            if (!(mr[cx] > 0.0f)) {
                                all_pos = false;
                                break;
                            }
                        }
                    }
                }
                d_row[ix] = all_pos ? 0.0f : 1.0f;
            }
            for (int ix = nx_b; ix < static_cast<int>(x_max); ++ix) d_row[ix] = 0.0f;
        }
    });
}

void direct_invert_batch_3d_cpu(
    at::Tensor field_t,
    at::Tensor v_t,
    at::Tensor m_vox_batch_t,
    at::Tensor dims_t,
    at::Tensor mean_denoms_t,
    at::Tensor err_t,
    at::Tensor snorm_t,
    int64_t iterations,
    double max_thresh_d,
    double mean_thresh_d) {
    const float* __restrict__ field = field_t.data_ptr<float>();
    float* __restrict__ v = v_t.data_ptr<float>();
    const float* __restrict__ m_vox_batch = m_vox_batch_t.data_ptr<float>();
    const int32_t* __restrict__ dims = dims_t.data_ptr<int32_t>();
    const float* __restrict__ mean_denoms = mean_denoms_t.data_ptr<float>();
    float* __restrict__ err_out = err_t.data_ptr<float>();
    float* __restrict__ snorm_out = snorm_t.data_ptr<float>();

    const int64_t batch = field_t.size(0);
    const int64_t z_max = field_t.size(2);
    const int64_t y_max = field_t.size(3);
    const int64_t x_max = field_t.size(4);
    const int64_t plane_max = y_max * x_max;
    const int64_t vol_max = z_max * plane_max;
    const int64_t b_stride_3 = 3 * vol_max;
    const int64_t rows_per_b = z_max * y_max;
    const int64_t n_rows = batch * rows_per_b;
    if (n_rows <= 0 || x_max <= 0 || iterations <= 0) return;

    const float max_thresh = static_cast<float>(max_thresh_d);
    const float mean_thresh = static_cast<float>(mean_thresh_d);

    thread_local std::vector<float> row_max_vec;
    thread_local std::vector<double> row_sum_vec;
    thread_local std::vector<int> row_xlo_vec;
    thread_local std::vector<int> row_xhi_vec;
    thread_local std::vector<int64_t> active_rows_vec;
    thread_local std::vector<uint8_t> item_active_vec;
    thread_local std::vector<uint8_t> next_active_vec;
    thread_local std::vector<float> item_clip_vec;
    thread_local std::vector<float> item_max_vec;
    thread_local std::vector<double> item_sum_vec;

    const size_t n_rows_sz = static_cast<size_t>(n_rows);
    const size_t batch_sz = static_cast<size_t>(batch);
    if (row_max_vec.size() < n_rows_sz) {
        row_max_vec.resize(n_rows_sz);
        row_sum_vec.resize(n_rows_sz);
        row_xlo_vec.resize(n_rows_sz);
        row_xhi_vec.resize(n_rows_sz);
        active_rows_vec.resize(n_rows_sz);
    }
    if (item_active_vec.size() < batch_sz) {
        item_active_vec.resize(batch_sz);
        next_active_vec.resize(batch_sz);
        item_clip_vec.resize(batch_sz);
        item_max_vec.resize(batch_sz);
        item_sum_vec.resize(batch_sz);
    }
    float* __restrict__ row_max = row_max_vec.data();
    double* __restrict__ row_sum = row_sum_vec.data();
    int* __restrict__ row_xlo = row_xlo_vec.data();
    int* __restrict__ row_xhi = row_xhi_vec.data();
    int64_t* __restrict__ active_rows = active_rows_vec.data();
    uint8_t* __restrict__ item_active = item_active_vec.data();
    uint8_t* __restrict__ next_active = next_active_vec.data();
    float* __restrict__ item_clip = item_clip_vec.data();
    float* __restrict__ item_max = item_max_vec.data();
    double* __restrict__ item_sum = item_sum_vec.data();

    std::fill_n(item_active, batch_sz, static_cast<uint8_t>(1));
    std::fill_n(item_clip, batch_sz, 0.0f);

    pybind11::gil_scoped_release no_gil;
    const int64_t grain0 = std::max<int64_t>(1, 1024 / std::max<int64_t>(1, x_max));

    // Iteration 0: full scan + discover active rows & [xlo, xhi] spans per row
    at::parallel_for(0, n_rows, grain0, [&](int64_t rb, int64_t re) {
        for (int64_t row = rb; row < re; ++row) {
            const int iy = static_cast<int>(row % y_max);
            const int64_t tmp = row / y_max;
            const int iz = static_cast<int>(tmp % z_max);
            const int64_t b = tmp / z_max;
            const int nz_b = dims[3 * b];
            const int ny_b = dims[3 * b + 1];
            const int nx_b = dims[3 * b + 2];
            if (iz >= nz_b || iy >= ny_b || nx_b <= 0) {
                row_max[static_cast<size_t>(row)] = 0.0f;
                row_sum[static_cast<size_t>(row)] = 0.0;
                row_xlo[static_cast<size_t>(row)] = nx_b;
                row_xhi[static_cast<size_t>(row)] = -1;
                continue;
            }

            const bool interior_yz = (iz > 0 && iz < nz_b - 1 && iy > 0 && iy < ny_b - 1);
            const float* __restrict__ mv = m_vox_batch + 12 * b;
            const float* __restrict__ fld_b = field + b * b_stride_3;
            const float* __restrict__ v_b = v + b * b_stride_3;
            float* __restrict__ err_b = err_out + b * b_stride_3;
            float* __restrict__ sn_b = snorm_out + b * vol_max;

            const int64_t local_row = static_cast<int64_t>(iz) * plane_max + static_cast<int64_t>(iy) * x_max;
            const float fiy = static_cast<float>(iy);
            const float fiz = static_cast<float>(iz);
            float r_max = 0.0f;
            double r_sum = 0.0;
            int xlo = nx_b;
            int xhi = -1;

            for (int ix = 0; ix < nx_b; ++ix) {
                const int64_t tid = local_row + ix;
                const float vx = v_b[tid];
                const float vy = v_b[vol_max + tid];
                const float vz = v_b[2 * vol_max + tid];
                const bool field_zero =
                    (fld_b[tid] == 0.0f && fld_b[vol_max + tid] == 0.0f && fld_b[2 * vol_max + tid] == 0.0f);
                if (vx == 0.0f && vy == 0.0f && vz == 0.0f && field_zero) {
                    sn_b[tid] = 0.0f;
                    continue;
                }
                const bool is_interior = interior_yz && (ix > 0 && ix < nx_b - 1);
                if (is_interior || !field_zero) {
                    if (ix < xlo) xlo = ix;
                    if (ix > xhi) xhi = ix;
                }

                const float gx = static_cast<float>(ix) + mv[0] * vx + mv[1] * vy + mv[2] * vz;
                const float gy = fiy + mv[3] * vx + mv[4] * vy + mv[5] * vz;
                const float gz = fiz + mv[6] * vx + mv[7] * vy + mv[8] * vz;

                float fx_v, fy_v, fz_v;
                sample_border_3ch_strided_cpu(
                    fld_b, gx, gy, gz, nz_b, ny_b, nx_b, vol_max, plane_max, x_max, &fx_v, &fy_v, &fz_v);

                const float ex = vx + fx_v;
                const float ey = vy + fy_v;
                const float ez = vz + fz_v;
                err_b[tid] = ex;
                err_b[vol_max + tid] = ey;
                err_b[2 * vol_max + tid] = ez;

                const float dx = ex * mv[9];
                const float dy = ey * mv[10];
                const float dz = ez * mv[11];
                const float sn = std::sqrt(dx * dx + dy * dy + dz * dz);
                sn_b[tid] = sn;
                r_max = (std::isnan(sn) || sn > r_max) ? sn : r_max;
                r_sum += static_cast<double>(sn);
            }
            row_max[static_cast<size_t>(row)] = r_max;
            row_sum[static_cast<size_t>(row)] = r_sum;
            row_xlo[static_cast<size_t>(row)] = xlo;
            row_xhi[static_cast<size_t>(row)] = xhi;
        }
    });

    constexpr float eps0 = 0.75f;
    int64_t n_active_rows = 0;
    int64_t active_span_sum = 0;
    bool any_next0 = false;
    for (int64_t b = 0; b < batch; ++b) {
        float g_max = 0.0f;
        double g_sum = 0.0;
        const int64_t r0 = b * rows_per_b;
        const int nz_b = dims[3 * b];
        const int ny_b = dims[3 * b + 1];
        for (int iz = 0; iz < nz_b; ++iz) {
            for (int iy = 0; iy < ny_b; ++iy) {
                const int64_t row = r0 + iz * y_max + iy;
                const size_t ridx = static_cast<size_t>(row);
                const float rm = row_max[ridx];
                g_max = (std::isnan(rm) || rm > g_max) ? rm : g_max;
                g_sum += row_sum[ridx];
                const int xlo = row_xlo[ridx];
                const int xhi = row_xhi[ridx];
                if (xlo <= xhi) {
                    active_rows[static_cast<size_t>(n_active_rows++)] = row;
                    active_span_sum += static_cast<int64_t>(xhi - xlo + 1);
                }
            }
        }
        const float mean_err = static_cast<float>(g_sum / static_cast<double>(mean_denoms[b]));
        item_clip[static_cast<size_t>(b)] = eps0 * g_max;
        if (g_max <= max_thresh || mean_err <= mean_thresh) {
            item_active[static_cast<size_t>(b)] = 0;
        } else {
            any_next0 = true;
        }
    }

    at::parallel_for(0, n_rows, grain0, [&](int64_t rb, int64_t re) {
        for (int64_t row = rb; row < re; ++row) {
            const int iy = static_cast<int>(row % y_max);
            const int64_t tmp = row / y_max;
            const int iz = static_cast<int>(tmp % z_max);
            const int64_t b = tmp / z_max;
            const int nz_b = dims[3 * b];
            const int ny_b = dims[3 * b + 1];
            const int nx_b = dims[3 * b + 2];
            if (iz >= nz_b || iy >= ny_b || nx_b <= 0) continue;

            float* __restrict__ v_b = v + b * b_stride_3;
            const float* __restrict__ err_b = err_out + b * b_stride_3;
            const float* __restrict__ sn_b = snorm_out + b * vol_max;
            const int64_t local_row = static_cast<int64_t>(iz) * plane_max + static_cast<int64_t>(iy) * x_max;

            if (iz == 0 || iz == nz_b - 1 || iy == 0 || iy == ny_b - 1 || nx_b <= 2) {
                for (int ix = 0; ix < nx_b; ++ix) {
                    const int64_t tid = local_row + ix;
                    v_b[tid] = 0.0f;
                    v_b[vol_max + tid] = 0.0f;
                    v_b[2 * vol_max + tid] = 0.0f;
                }
                continue;
            }

            v_b[local_row] = 0.0f;
            v_b[vol_max + local_row] = 0.0f;
            v_b[2 * vol_max + local_row] = 0.0f;
            const int64_t last_tid = local_row + (nx_b - 1);
            v_b[last_tid] = 0.0f;
            v_b[vol_max + last_tid] = 0.0f;
            v_b[2 * vol_max + last_tid] = 0.0f;

            const float clip_th = item_clip[static_cast<size_t>(b)];
            const int ix_start = std::max(1, row_xlo[static_cast<size_t>(row)]);
            const int ix_end = std::min(nx_b - 2, row_xhi[static_cast<size_t>(row)]);
            for (int ix = ix_start; ix <= ix_end; ++ix) {
                const int64_t tid = local_row + ix;
                const float sn = sn_b[tid];
                if (sn == 0.0f) continue;
                const float denom = sn < 1e-10f ? 1e-10f : sn;
                const float clip_scale = (sn > clip_th) ? (clip_th / denom) : 1.0f;
                const float factor = eps0 * clip_scale;
                v_b[tid] -= factor * err_b[tid];
                v_b[vol_max + tid] -= factor * err_b[vol_max + tid];
                v_b[2 * vol_max + tid] -= factor * err_b[2 * vol_max + tid];
            }
        }
    });

    if (iterations <= 1 || n_active_rows == 0 || !any_next0) {
        return;
    }

    const int64_t grain_act = std::max<int64_t>(
        1, (512 * n_active_rows) / std::max<int64_t>(1, active_span_sum));

    for (int64_t iteration = 1; iteration < iterations; ++iteration) {
        constexpr float eps = 0.5f;

        at::parallel_for(0, n_active_rows, grain_act, [&](int64_t ab, int64_t ae) {
            for (int64_t ai = ab; ai < ae; ++ai) {
                const int64_t row = active_rows[static_cast<size_t>(ai)];
                const int iy = static_cast<int>(row % y_max);
                const int64_t tmp = row / y_max;
                const int iz = static_cast<int>(tmp % z_max);
                const int64_t b = tmp / z_max;
                if (!item_active[static_cast<size_t>(b)]) {
                    row_max[static_cast<size_t>(ai)] = 0.0f;
                    row_sum[static_cast<size_t>(ai)] = 0.0;
                    continue;
                }

                const int nz_b = dims[3 * b];
                const int ny_b = dims[3 * b + 1];
                const int nx_b = dims[3 * b + 2];
                const float* __restrict__ mv = m_vox_batch + 12 * b;
                const float* __restrict__ fld_b = field + b * b_stride_3;
                const float* __restrict__ v_b = v + b * b_stride_3;
                float* __restrict__ err_b = err_out + b * b_stride_3;
                float* __restrict__ sn_b = snorm_out + b * vol_max;

                const int64_t local_row = static_cast<int64_t>(iz) * plane_max + static_cast<int64_t>(iy) * x_max;
                const float fiy = static_cast<float>(iy);
                const float fiz = static_cast<float>(iz);
                const int xlo = row_xlo[static_cast<size_t>(row)];
                const int xhi = row_xhi[static_cast<size_t>(row)];

                float r_max = 0.0f;
                double r_sum = 0.0;
                for (int ix = xlo; ix <= xhi; ++ix) {
                    const int64_t tid = local_row + ix;
                    const float vx = v_b[tid];
                    const float vy = v_b[vol_max + tid];
                    const float vz = v_b[2 * vol_max + tid];
                    if (vx == 0.0f && vy == 0.0f && vz == 0.0f &&
                        fld_b[tid] == 0.0f && fld_b[vol_max + tid] == 0.0f && fld_b[2 * vol_max + tid] == 0.0f) {
                        sn_b[tid] = 0.0f;
                        continue;
                    }
                    const float gx = static_cast<float>(ix) + mv[0] * vx + mv[1] * vy + mv[2] * vz;
                    const float gy = fiy + mv[3] * vx + mv[4] * vy + mv[5] * vz;
                    const float gz = fiz + mv[6] * vx + mv[7] * vy + mv[8] * vz;

                    float fx_v, fy_v, fz_v;
                    sample_border_3ch_strided_cpu(
                        fld_b, gx, gy, gz, nz_b, ny_b, nx_b, vol_max, plane_max, x_max, &fx_v, &fy_v, &fz_v);

                    const float ex = vx + fx_v;
                    const float ey = vy + fy_v;
                    const float ez = vz + fz_v;
                    err_b[tid] = ex;
                    err_b[vol_max + tid] = ey;
                    err_b[2 * vol_max + tid] = ez;

                    const float dx = ex * mv[9];
                    const float dy = ey * mv[10];
                    const float dz = ez * mv[11];
                    const float sn = std::sqrt(dx * dx + dy * dy + dz * dz);
                    sn_b[tid] = sn;
                    r_max = (std::isnan(sn) || sn > r_max) ? sn : r_max;
                    r_sum += static_cast<double>(sn);
                }
                row_max[static_cast<size_t>(ai)] = r_max;
                row_sum[static_cast<size_t>(ai)] = r_sum;
            }
        });

        std::fill_n(item_max, batch_sz, 0.0f);
        std::fill_n(item_sum, batch_sz, 0.0);
        for (int64_t ai = 0; ai < n_active_rows; ++ai) {
            const int64_t row = active_rows[static_cast<size_t>(ai)];
            const size_t b = static_cast<size_t>(row / rows_per_b);
            if (!item_active[b]) continue;
            const float rm = row_max[static_cast<size_t>(ai)];
            item_max[b] = (std::isnan(rm) || rm > item_max[b]) ? rm : item_max[b];
            item_sum[b] += row_sum[static_cast<size_t>(ai)];
        }

        std::copy_n(item_active, batch_sz, next_active);
        for (int64_t b = 0; b < batch; ++b) {
            const size_t bz = static_cast<size_t>(b);
            if (!item_active[bz]) continue;
            const float g_max = item_max[bz];
            const float mean_err = static_cast<float>(item_sum[bz] / static_cast<double>(mean_denoms[b]));
            item_clip[bz] = eps * g_max;
            if (g_max <= max_thresh || mean_err <= mean_thresh) {
                next_active[bz] = 0;
            }
        }

        at::parallel_for(0, n_active_rows, grain_act, [&](int64_t ab, int64_t ae) {
            for (int64_t ai = ab; ai < ae; ++ai) {
                const int64_t row = active_rows[static_cast<size_t>(ai)];
                const int iy = static_cast<int>(row % y_max);
                const int64_t tmp = row / y_max;
                const int iz = static_cast<int>(tmp % z_max);
                const int64_t b = tmp / z_max;
                if (!item_active[static_cast<size_t>(b)]) continue;

                const int nz_b = dims[3 * b];
                const int ny_b = dims[3 * b + 1];
                const int nx_b = dims[3 * b + 2];
                if (iz == 0 || iz == nz_b - 1 || iy == 0 || iy == ny_b - 1 || nx_b <= 2) continue;

                float* __restrict__ v_b = v + b * b_stride_3;
                const float* __restrict__ err_b = err_out + b * b_stride_3;
                const float* __restrict__ sn_b = snorm_out + b * vol_max;
                const int64_t local_row = static_cast<int64_t>(iz) * plane_max + static_cast<int64_t>(iy) * x_max;

                const float clip_th = item_clip[static_cast<size_t>(b)];
                const int ix_start = std::max(1, row_xlo[static_cast<size_t>(row)]);
                const int ix_end = std::min(nx_b - 2, row_xhi[static_cast<size_t>(row)]);
                for (int ix = ix_start; ix <= ix_end; ++ix) {
                    const int64_t tid = local_row + ix;
                    const float sn = sn_b[tid];
                    if (sn == 0.0f) continue;
                    const float denom = sn < 1e-10f ? 1e-10f : sn;
                    const float clip_scale = (sn > clip_th) ? (clip_th / denom) : 1.0f;
                    const float factor = eps * clip_scale;
                    v_b[tid] -= factor * err_b[tid];
                    v_b[vol_max + tid] -= factor * err_b[vol_max + tid];
                    v_b[2 * vol_max + tid] -= factor * err_b[2 * vol_max + tid];
                }
            }
        });

        std::swap(item_active, next_active);
        bool any_next = false;
        for (int64_t b = 0; b < batch; ++b) {
            if (item_active[static_cast<size_t>(b)]) {
                any_next = true;
                break;
            }
        }
        if (!any_next) {
            break;
        }
    }
}

void direct_advect_batch_3d_cpu(
    at::Tensor inv_field_t,
    at::Tensor inv_inc_t,
    at::Tensor white_prob_t,
    at::Tensor white_contour_t,
    at::Tensor gray_mask_t,
    at::Tensor active_t,
    at::Tensor m_vox_batch_t,
    at::Tensor dims_t,
    at::Tensor integrated_t,
    at::Tensor velocity_t,
    at::Tensor thickness_t,
    at::Tensor hit_t,
    at::Tensor total_t,
    at::Tensor warped_white_out_t,
    int64_t point) {
    float* __restrict__ inv_field = inv_field_t.data_ptr<float>();
    const float* __restrict__ inv_inc = inv_inc_t.data_ptr<float>();
    const float* __restrict__ white_prob = white_prob_t.data_ptr<float>();
    const float* __restrict__ white_contour = white_contour_t.data_ptr<float>();
    const float* __restrict__ gray_mask = gray_mask_t.data_ptr<float>();
    const float* __restrict__ active = active_t.data_ptr<float>();
    const float* __restrict__ m_vox_batch = m_vox_batch_t.data_ptr<float>();
    const int32_t* __restrict__ dims = dims_t.data_ptr<int32_t>();
    float* __restrict__ integrated = integrated_t.data_ptr<float>();
    float* __restrict__ velocity = velocity_t.data_ptr<float>();
    float* __restrict__ thickness = thickness_t.data_ptr<float>();
    float* __restrict__ hit = hit_t.data_ptr<float>();
    float* __restrict__ total = total_t.data_ptr<float>();
    float* __restrict__ warped_white_out = warped_white_out_t.data_ptr<float>();

    const int64_t batch = inv_field_t.size(0);
    const int64_t z_max = inv_field_t.size(2);
    const int64_t y_max = inv_field_t.size(3);
    const int64_t x_max = inv_field_t.size(4);
    const int64_t plane_max = y_max * x_max;
    const int64_t vol_max = z_max * plane_max;
    const int64_t b_stride_3 = 3 * vol_max;
    const int64_t n_rows = batch * z_max * y_max;
    const int pt = static_cast<int>(point);
    if (n_rows <= 0 || x_max <= 0) return;

    pybind11::gil_scoped_release no_gil;
    const int64_t grain = std::max<int64_t>(1, 1024 / std::max<int64_t>(1, x_max));

    at::parallel_for(0, n_rows, grain, [&](int64_t rb, int64_t re) {
        for (int64_t row = rb; row < re; ++row) {
            const int iy = static_cast<int>(row % y_max);
            const int64_t tmp = row / y_max;
            const int iz = static_cast<int>(tmp % z_max);
            const int64_t b = tmp / z_max;
            const int nz_b = dims[3 * b];
            const int ny_b = dims[3 * b + 1];
            const int nx_b = dims[3 * b + 2];
            if (iz >= nz_b || iy >= ny_b || nx_b <= 0) continue;

            const float* __restrict__ mv = m_vox_batch + 12 * b;
            float* __restrict__ inv_f_b = inv_field + b * b_stride_3;
            const float* __restrict__ inc_b = inv_inc + b * b_stride_3;
            float* __restrict__ int_b = integrated + b * b_stride_3;
            float* __restrict__ vel_b = velocity + b * b_stride_3;
            const float* __restrict__ wp_b = white_prob + b * vol_max;
            const float* __restrict__ wc_b = white_contour + b * vol_max;
            const float* __restrict__ gm_b = gray_mask + b * vol_max;
            const float* __restrict__ act_b = active + b * vol_max;
            float* __restrict__ th_b = thickness + b * vol_max;
            float* __restrict__ hit_b = hit + b * vol_max;
            float* __restrict__ tot_b = total + b * vol_max;
            float* __restrict__ ww_b = warped_white_out + b * vol_max;

            const float fiy = static_cast<float>(iy);
            const float fiz = static_cast<float>(iz);
            const int64_t local_row = static_cast<int64_t>(iz) * plane_max + static_cast<int64_t>(iy) * x_max;

            for (int ix = 0; ix < nx_b; ++ix) {
                const int64_t tid = local_row + ix;
                const float act = act_b[tid];
                const float ivx = inv_f_b[tid];
                const float ivy = inv_f_b[vol_max + tid];
                const float ivz = inv_f_b[2 * vol_max + tid];

                const bool zero_adv =
                    (act == 0.0f) && (ivx == 0.0f) && (ivy == 0.0f) && (ivz == 0.0f) &&
                    (inc_b[tid] == 0.0f) && (inc_b[vol_max + tid] == 0.0f) && (inc_b[2 * vol_max + tid] == 0.0f);
                if (zero_adv) {
                    ww_b[tid] = wp_b[tid];
                    if (pt == 0) {
                        hit_b[tid] = 0.0f;
                        th_b[tid] = 0.0f;
                        tot_b[tid] = 0.0f;
                        int_b[tid] = 0.0f;
                        int_b[vol_max + tid] = 0.0f;
                        int_b[2 * vol_max + tid] = 0.0f;
                        vel_b[tid] = 0.0f;
                        vel_b[vol_max + tid] = 0.0f;
                        vel_b[2 * vol_max + tid] = 0.0f;
                    }
                    continue;
                }

                const float fix = static_cast<float>(ix);
                const float cgx = fix + mv[0] * ivx + mv[1] * ivy + mv[2] * ivz;
                const float cgy = fiy + mv[3] * ivx + mv[4] * ivy + mv[5] * ivz;
                const float cgz = fiz + mv[6] * ivx + mv[7] * ivy + mv[8] * ivz;

                float sdx, sdy, sdz;
                sample_border_3ch_strided_cpu(
                    inc_b, cgx, cgy, cgz, nz_b, ny_b, nx_b, vol_max, plane_max, x_max, &sdx, &sdy, &sdz);

                const float nvx = ivx + sdx;
                const float nvy = ivy + sdy;
                const float nvz = ivz + sdz;

                const float igx = fix + mv[0] * nvx + mv[1] * nvy + mv[2] * nvz;
                const float igy = fiy + mv[3] * nvx + mv[4] * nvy + mv[5] * nvz;
                const float igz = fiz + mv[6] * nvx + mv[7] * nvy + mv[8] * nvz;

                ww_b[tid] = sample_border_1ch_strided_cpu(
                    wp_b, igx, igy, igz, nz_b, ny_b, nx_b, plane_max, x_max);

                if (pt == 0) {
                    const float ux = int_b[tid];
                    const float uy = int_b[vol_max + tid];
                    const float uz = int_b[2 * vol_max + tid];
                    const float norm = std::sqrt(ux * ux + uy * uy + uz * uz);
                    const float wc = wc_b[tid];
                    const float th = norm * wc;
                    hit_b[tid] = wc;
                    th_b[tid] = th;
                    tot_b[tid] = th;
                    int_b[tid] = 0.0f;
                    int_b[vol_max + tid] = 0.0f;
                    int_b[2 * vol_max + tid] = 0.0f;
                    vel_b[tid] *= act;
                    vel_b[vol_max + tid] *= act;
                    vel_b[2 * vol_max + tid] *= act;
                } else {
                    const float gm = gm_b[tid];
                    if (gm != 0.0f) {
                        float wc_s, th_s;
                        sample_zeros_2ch_strided_cpu(
                            wc_b, th_b, igx, igy, igz, nz_b, ny_b, nx_b, plane_max, x_max, &wc_s, &th_s);
                        hit_b[tid] += wc_s * gm;
                        tot_b[tid] += th_s * gm;
                    }
                    int_b[tid] *= act;
                    int_b[vol_max + tid] *= act;
                    int_b[2 * vol_max + tid] *= act;
                }

                inv_f_b[tid] = nvx * act;
                inv_f_b[vol_max + tid] = nvy * act;
                inv_f_b[2 * vol_max + tid] = nvz * act;
            }
        }
    });
}

void direct_grad_force_batch_3d_cpu(
    at::Tensor smoothed_white_t,
    at::Tensor warped_white_t,
    at::Tensor gray_prob_t,
    at::Tensor gray_mask_t,
    at::Tensor m_vox_batch_t,
    at::Tensor dims_t,
    at::Tensor fwd_inc_t,
    at::Tensor energy_batch_t,
    double grad_step_d) {
    const float* __restrict__ smoothed_white = smoothed_white_t.data_ptr<float>();
    const float* __restrict__ warped_white = warped_white_t.data_ptr<float>();
    const float* __restrict__ gray_prob = gray_prob_t.data_ptr<float>();
    const float* __restrict__ gray_mask = gray_mask_t.data_ptr<float>();
    const float* __restrict__ m_vox_batch = m_vox_batch_t.data_ptr<float>();
    const int32_t* __restrict__ dims = dims_t.data_ptr<int32_t>();
    float* __restrict__ fwd_inc = fwd_inc_t.data_ptr<float>();
    float* __restrict__ energy_batch = energy_batch_t.data_ptr<float>();

    const int64_t batch = warped_white_t.size(0);
    const int64_t z_max = warped_white_t.size(2);
    const int64_t y_max = warped_white_t.size(3);
    const int64_t x_max = warped_white_t.size(4);
    const int64_t plane_max = y_max * x_max;
    const int64_t vol_max = z_max * plane_max;
    const int64_t b_stride_3 = 3 * vol_max;
    const int64_t rows_per_b = z_max * y_max;
    const int64_t n_rows = batch * rows_per_b;
    const float grad_step = static_cast<float>(grad_step_d);
    if (n_rows <= 0 || x_max <= 0) return;

    thread_local std::vector<double> row_energy_vec;
    if (row_energy_vec.size() < static_cast<size_t>(n_rows)) {
        row_energy_vec.resize(static_cast<size_t>(n_rows));
    }
    double* __restrict__ row_energy = row_energy_vec.data();

    pybind11::gil_scoped_release no_gil;
    const int64_t grain = std::max<int64_t>(1, 1024 / std::max<int64_t>(1, x_max));

    at::parallel_for(0, n_rows, grain, [&](int64_t rb, int64_t re) {
        for (int64_t row = rb; row < re; ++row) {
            const int iy = static_cast<int>(row % y_max);
            const int64_t tmp = row / y_max;
            const int iz = static_cast<int>(tmp % z_max);
            const int64_t b = tmp / z_max;
            const int nz_b = dims[3 * b];
            const int ny_b = dims[3 * b + 1];
            const int nx_b = dims[3 * b + 2];
            if (iz >= nz_b || iy >= ny_b || nx_b <= 0) {
                row_energy[static_cast<size_t>(row)] = 0.0;
                continue;
            }

            const float* __restrict__ mv = m_vox_batch + 12 * b;
            const float inv_sx = mv[9];
            const float inv_sy = mv[10];
            const float inv_sz = mv[11];

            const float* __restrict__ sw_b = smoothed_white + b * vol_max;
            const float* __restrict__ ww_b = warped_white + b * vol_max;
            const float* __restrict__ gp_b = gray_prob + b * vol_max;
            const float* __restrict__ gm_b = gray_mask + b * vol_max;
            float* __restrict__ fwd_b = fwd_inc + b * b_stride_3;

            const int64_t local_row = static_cast<int64_t>(iz) * plane_max + static_cast<int64_t>(iy) * x_max;
            double r_e = 0.0;

            for (int ix = 0; ix < nx_b; ++ix) {
                const int64_t tid = local_row + ix;
                const float gm = gm_b[tid];
                const float ww = ww_b[tid];
                const float gp = gp_b[tid];
                const float delta = ww - gp;

                if (gm != 0.0f) {
                    r_e += static_cast<double>(abs_f32_cpu(delta) * gm);
                    float gx = 0.0f;
                    if (nx_b > 1) {
                        if (ix == 0) gx = (sw_b[tid + 1] - sw_b[tid]) * inv_sx;
                        else if (ix == nx_b - 1) gx = (sw_b[tid] - sw_b[tid - 1]) * inv_sx;
                        else gx = (sw_b[tid + 1] - sw_b[tid - 1]) * (0.5f * inv_sx);
                    }
                    float gy = 0.0f;
                    if (ny_b > 1) {
                        if (iy == 0) gy = (sw_b[tid + x_max] - sw_b[tid]) * inv_sy;
                        else if (iy == ny_b - 1) gy = (sw_b[tid] - sw_b[tid - x_max]) * inv_sy;
                        else gy = (sw_b[tid + x_max] - sw_b[tid - x_max]) * (0.5f * inv_sy);
                    }
                    float gz = 0.0f;
                    if (nz_b > 1) {
                        if (iz == 0) gz = (sw_b[tid + plane_max] - sw_b[tid]) * inv_sz;
                        else if (iz == nz_b - 1) gz = (sw_b[tid] - sw_b[tid - plane_max]) * inv_sz;
                        else gz = (sw_b[tid + plane_max] - sw_b[tid - plane_max]) * (0.5f * inv_sz);
                    }
                    const float norm = std::sqrt(gx * gx + gy * gy + gz * gz);
                    if (norm > 1e-3f) {
                        const float inv_n = 1.0f / norm;
                        gx *= inv_n;
                        gy *= inv_n;
                        gz *= inv_n;
                    } else {
                        gx = 0.0f;
                        gy = 0.0f;
                        gz = 0.0f;
                    }
                    const float speed = -delta * gp * gm * grad_step;
                    fwd_b[tid] += sanitize_nan_inf_cpu(gx * speed);
                    fwd_b[vol_max + tid] += sanitize_nan_inf_cpu(gy * speed);
                    fwd_b[2 * vol_max + tid] += sanitize_nan_inf_cpu(gz * speed);
                } else if (!std::isfinite(delta)) {
                    r_e += static_cast<double>(abs_f32_cpu(delta) * gm);
                }
            }
            row_energy[static_cast<size_t>(row)] = r_e;
        }
    });

    for (int64_t b = 0; b < batch; ++b) {
        double e_b = 0.0;
        const int64_t r0 = b * rows_per_b;
        const int nz_b = dims[3 * b];
        const int ny_b = dims[3 * b + 1];
        for (int iz = 0; iz < nz_b; ++iz) {
            for (int iy = 0; iy < ny_b; ++iy) {
                e_b += row_energy[static_cast<size_t>(r0 + iz * y_max + iy)];
            }
        }
        energy_batch[b] += static_cast<float>(e_b);
    }
}

void direct_post_update_batch_3d_cpu(
    at::Tensor smooth_hit_t,
    at::Tensor smooth_total_t,
    at::Tensor gray_mask_t,
    at::Tensor fwd_inc_t,
    at::Tensor dims_t,
    at::Tensor thickness_t,
    at::Tensor velocity_t,
    double thickness_prior_d) {
    const float* __restrict__ smooth_hit = smooth_hit_t.data_ptr<float>();
    const float* __restrict__ smooth_total = smooth_total_t.data_ptr<float>();
    const float* __restrict__ gray_mask = gray_mask_t.data_ptr<float>();
    const float* __restrict__ fwd_inc = fwd_inc_t.data_ptr<float>();
    const int32_t* __restrict__ dims = dims_t.data_ptr<int32_t>();
    float* __restrict__ thickness = thickness_t.data_ptr<float>();
    float* __restrict__ velocity = velocity_t.data_ptr<float>();

    const int64_t batch = gray_mask_t.size(0);
    const int64_t z_max = gray_mask_t.size(2);
    const int64_t y_max = gray_mask_t.size(3);
    const int64_t x_max = gray_mask_t.size(4);
    const int64_t plane_max = y_max * x_max;
    const int64_t vol_max = z_max * plane_max;
    const int64_t b_stride_3 = 3 * vol_max;
    const int64_t hit_b_stride = smooth_hit_t.stride(0);
    const int64_t tot_b_stride = smooth_total_t.stride(0);
    const int64_t n_rows = batch * z_max * y_max;
    const float prior = static_cast<float>(thickness_prior_d);
    if (n_rows <= 0 || x_max <= 0) return;

    pybind11::gil_scoped_release no_gil;
    const int64_t grain = std::max<int64_t>(1, 1024 / std::max<int64_t>(1, x_max));

    at::parallel_for(0, n_rows, grain, [&](int64_t rb, int64_t re) {
        for (int64_t row = rb; row < re; ++row) {
            const int iy = static_cast<int>(row % y_max);
            const int64_t tmp = row / y_max;
            const int iz = static_cast<int>(tmp % z_max);
            const int64_t b = tmp / z_max;
            const int nz_b = dims[3 * b];
            const int ny_b = dims[3 * b + 1];
            const int nx_b = dims[3 * b + 2];

            const int64_t local_row = static_cast<int64_t>(iz) * plane_max + static_cast<int64_t>(iy) * x_max;
            float* __restrict__ th_b = thickness + b * vol_max;
            float* __restrict__ vel_b = velocity + b * b_stride_3;
            if (iz >= nz_b || iy >= ny_b || nx_b <= 0) {
                for (int ix = 0; ix < static_cast<int>(x_max); ++ix) {
                    const int64_t tid = local_row + ix;
                    th_b[tid] = 0.0f;
                    vel_b[tid] = 0.0f;
                    vel_b[vol_max + tid] = 0.0f;
                    vel_b[2 * vol_max + tid] = 0.0f;
                }
                continue;
            }

            const float* __restrict__ sh_b = smooth_hit + b * hit_b_stride;
            const float* __restrict__ st_b = smooth_total + b * tot_b_stride;
            const float* __restrict__ gm_b = gray_mask + b * vol_max;
            const float* __restrict__ fwd_b = fwd_inc + b * b_stride_3;

            for (int ix = 0; ix < nx_b; ++ix) {
                const int64_t tid = local_row + ix;
                const float sh = sh_b[tid];
                const float gm = gm_b[tid];
                float est = 0.0f;
                if (sh > 0.001f) {
                    const float ratio = st_b[tid] / (sh > 0.001f ? sh : 0.001f);
                    est = (ratio > 0.0f ? ratio : 0.0f) * gm;
                }
                th_b[tid] = est;

                float vx = vel_b[tid] + fwd_b[tid];
                float vy = vel_b[vol_max + tid] + fwd_b[vol_max + tid];
                float vz = vel_b[2 * vol_max + tid] + fwd_b[2 * vol_max + tid];
                if (prior > 0.0f && gm > 0.0f) {
                    const float denom = est > 1e-6f ? est : 1e-6f;
                    float frac = prior / denom;
                    if (frac > 1.0f) frac = 1.0f;
                    const float scale = frac * frac;
                    vx *= scale;
                    vy *= scale;
                    vz *= scale;
                }
                vel_b[tid] = vx;
                vel_b[vol_max + tid] = vy;
                vel_b[2 * vol_max + tid] = vz;
            }
            for (int ix = nx_b; ix < static_cast<int>(x_max); ++ix) {
                const int64_t tid = local_row + ix;
                th_b[tid] = 0.0f;
                vel_b[tid] = 0.0f;
                vel_b[vol_max + tid] = 0.0f;
                vel_b[2 * vol_max + tid] = 0.0f;
            }
        }
    });
}

void direct_zero_boundary_batch_3d_cpu(at::Tensor field_t, at::Tensor dims_t) {
    float* __restrict__ field = field_t.data_ptr<float>();
    const int32_t* __restrict__ dims = dims_t.data_ptr<int32_t>();

    const int64_t batch = field_t.size(0);
    const int64_t channels = field_t.size(1);
    const int64_t z_max = field_t.size(2);
    const int64_t y_max = field_t.size(3);
    const int64_t x_max = field_t.size(4);
    const int64_t n_rows = batch * channels * z_max * y_max;
    if (n_rows <= 0 || x_max <= 0) return;

    pybind11::gil_scoped_release no_gil;
    const int64_t grain = std::max<int64_t>(1, 1024 / std::max<int64_t>(1, x_max));

    at::parallel_for(0, n_rows, grain, [&](int64_t rb, int64_t re) {
        for (int64_t row = rb; row < re; ++row) {
            const int iy = static_cast<int>(row % y_max);
            const int64_t tmp = row / y_max;
            const int iz = static_cast<int>(tmp % z_max);
            const int64_t bc_idx = tmp / z_max;
            const int64_t b = bc_idx / channels;

            const int nz_b = dims[3 * b];
            const int ny_b = dims[3 * b + 1];
            const int nx_b = dims[3 * b + 2];
            float* __restrict__ f_row = field + row * x_max;

            if (iz == 0 || iz >= nz_b - 1 || iy == 0 || iy >= ny_b - 1 || nx_b <= 2) {
                for (int ix = 0; ix < static_cast<int>(x_max); ++ix) f_row[ix] = 0.0f;
                continue;
            }
            f_row[0] = 0.0f;
            for (int ix = nx_b - 1; ix < static_cast<int>(x_max); ++ix) f_row[ix] = 0.0f;
        }
    });
}

}  // namespace antstorch
