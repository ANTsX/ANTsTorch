#include "ops.h"

#include <ATen/Parallel.h>
#include <ATen/ops/empty.h>
#include <torch/csrc/utils/pybind.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace antstorch {

namespace {

constexpr int kStripWidth = 64;

void bspline_prefilter_axis_inplace_or_copy_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int64_t outer,
    int64_t length,
    int64_t inner) {
    const float pole = static_cast<float>(std::sqrt(3.0) - 2.0);
    const float tail_scale = -pole / (1.0f - pole);

    const int k_max = static_cast<int>(std::min<int64_t>(28, 2 * length));
    int64_t refl[28];
    float powers_x6[28];
    for (int k = 1; k <= k_max; ++k) {
        int64_t r = static_cast<int64_t>(k - 1) % (2 * length);
        if (r >= length) {
            r = 2 * length - 1 - r;
        }
        refl[k - 1] = r;
        powers_x6[k - 1] = std::pow(pole, static_cast<float>(k)) * 6.0f;
    }

    if (inner == 1) {
        const int64_t grain = std::max<int64_t>(1, 16384 / std::max<int64_t>(1, length));
        at::parallel_for(0, outer, grain, [&](int64_t begin, int64_t end) {
            std::vector<float> c_plus(static_cast<size_t>(length));
            float* __restrict__ cp = c_plus.data();
            for (int64_t o = begin; o < end; ++o) {
                const float* __restrict__ in_line = src + o * length;
                float* __restrict__ out_line = dst + o * length;

                float c0 = in_line[0] * 6.0f;
                for (int k = 0; k < k_max; ++k) {
                    c0 += powers_x6[k] * in_line[refl[k]];
                }
                cp[0] = c0;
                for (int64_t i = 1; i < length; ++i) {
                    cp[i] = in_line[i] * 6.0f + pole * cp[i - 1];
                }

                float cm = tail_scale * cp[length - 1];
                out_line[length - 1] = cm;
                for (int64_t i = length - 2; i >= 0; --i) {
                    cm = pole * (cm - cp[i]);
                    out_line[i] = cm;
                }
            }
        });
        return;
    }

    const int64_t num_strips = (inner + kStripWidth - 1) / kStripWidth;
    const int64_t total_tiles = outer * num_strips;
    at::parallel_for(0, total_tiles, 1, [&](int64_t begin, int64_t end) {
        std::vector<float> c_plus(static_cast<size_t>(length * kStripWidth));
        float* __restrict__ cp_base = c_plus.data();
        alignas(64) float cm[kStripWidth];

        for (int64_t tile = begin; tile < end; ++tile) {
            const int64_t o = tile / num_strips;
            const int64_t strip = tile % num_strips;
            const int64_t j0 = strip * kStripWidth;
            const int w = static_cast<int>(std::min<int64_t>(kStripWidth, inner - j0));

            const float* __restrict__ in_base = src + o * length * inner + j0;
            float* __restrict__ out_base = dst + o * length * inner + j0;

            float* __restrict__ cp0 = cp_base;
            for (int jj = 0; jj < w; ++jj) {
                cp0[jj] = in_base[jj] * 6.0f;
            }
            for (int k = 0; k < k_max; ++k) {
                const float pk = powers_x6[k];
                const float* __restrict__ r_row = in_base + refl[k] * inner;
                for (int jj = 0; jj < w; ++jj) {
                    cp0[jj] += pk * r_row[jj];
                }
            }

            for (int64_t i = 1; i < length; ++i) {
                const float* __restrict__ cp_prev = cp_base + (i - 1) * kStripWidth;
                float* __restrict__ cp_curr = cp_base + i * kStripWidth;
                const float* __restrict__ in_row = in_base + i * inner;
                for (int jj = 0; jj < w; ++jj) {
                    cp_curr[jj] = in_row[jj] * 6.0f + pole * cp_prev[jj];
                }
            }

            const float* __restrict__ cp_last = cp_base + (length - 1) * kStripWidth;
            float* __restrict__ out_last = out_base + (length - 1) * inner;
            for (int jj = 0; jj < w; ++jj) {
                cm[jj] = tail_scale * cp_last[jj];
                out_last[jj] = cm[jj];
            }
            for (int64_t i = length - 2; i >= 0; --i) {
                const float* __restrict__ cp_row = cp_base + i * kStripWidth;
                float* __restrict__ out_row = out_base + i * inner;
                for (int jj = 0; jj < w; ++jj) {
                    cm[jj] = pole * (cm[jj] - cp_row[jj]);
                    out_row[jj] = cm[jj];
                }
            }
        }
    });
}

void resolve_axis_dims(const at::Tensor& t, int64_t raw_axis, int64_t* outer, int64_t* length, int64_t* inner) {
    const int64_t ndim = t.dim();
    TORCH_CHECK(ndim >= 1, "siam_bspline_prefilter expects at least a 1D tensor");
    int64_t axis = raw_axis < 0 ? raw_axis + ndim : raw_axis;
    TORCH_CHECK(axis >= 0 && axis < ndim, "siam_bspline_prefilter axis out of bounds: ", raw_axis);

    int64_t out_n = 1;
    for (int64_t d = 0; d < axis; ++d) {
        out_n *= t.size(d);
    }
    int64_t in_n = 1;
    for (int64_t d = axis + 1; d < ndim; ++d) {
        in_n *= t.size(d);
    }
    *outer = out_n;
    *length = t.size(axis);
    *inner = in_n;
}

}  // namespace

at::Tensor siam_bspline_prefilter_axis_cpu(at::Tensor tensor, int64_t axis) {
    TORCH_CHECK(tensor.device().is_cpu(), "siam_bspline_prefilter_axis_cpu requires a CPU tensor");
    at::Tensor src = tensor.scalar_type() == at::kFloat ? tensor.contiguous() : tensor.to(at::kFloat).contiguous();

    int64_t outer = 1;
    int64_t length = 1;
    int64_t inner = 1;
    resolve_axis_dims(src, axis, &outer, &length, &inner);

    if (src.numel() == 0 || length <= 1) {
        return src.clone();
    }

    at::Tensor dst = at::empty_like(src);
    bspline_prefilter_axis_inplace_or_copy_f32(
        src.data_ptr<float>(),
        dst.data_ptr<float>(),
        outer,
        length,
        inner);
    return dst;
}

at::Tensor siam_bspline_prefilter_3d_cpu(at::Tensor tensor, std::vector<int64_t> axes) {
    TORCH_CHECK(tensor.device().is_cpu(), "siam_bspline_prefilter_3d_cpu requires a CPU tensor");
    at::Tensor buf = (tensor.scalar_type() == at::kFloat && tensor.is_contiguous())
        ? tensor.clone()
        : tensor.to(at::kFloat).contiguous();

    if (buf.numel() == 0 || axes.empty()) {
        return buf;
    }

    float* ptr = buf.data_ptr<float>();
    for (int64_t raw_axis : axes) {
        int64_t outer = 1;
        int64_t length = 1;
        int64_t inner = 1;
        resolve_axis_dims(buf, raw_axis, &outer, &length, &inner);
        if (length > 1) {
            bspline_prefilter_axis_inplace_or_copy_f32(ptr, ptr, outer, length, inner);
        }
    }
    return buf;
}

}  // namespace antstorch
