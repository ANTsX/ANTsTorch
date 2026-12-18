#if defined(ANTSTORCH_WITH_MPS)

#include "mps/mps_common.h"
#include "ops.h"

#include <ATen/ops/empty.h>
#include <ATen/ops/zeros.h>
#include <ATen/ops/zeros_like.h>

namespace antstorch {

namespace {

constexpr const char* kGridSample3DMSL = R"MSL(
#include <metal_stdlib>
using namespace metal;

inline float coordinate(float u, int size, int align, int padding, thread float& grad) {
    if (isnan(u)) u = -1.0f;
    grad = align ? (size - 1) * 0.5f : size * 0.5f;
    float x = align ? (u + 1.0f) * (size - 1) * 0.5f : ((u + 1.0f) * size - 1.0f) * 0.5f;
    if (padding == 2) {
        float lo = align ? 0.0f : -0.5f;
        float span = align ? float(size - 1) : float(size);
        if (span == 0.0f) {
            x = 0.0f;
            grad = 0.0f;
        } else {
            float shifted = x - lo;
            float dist = abs(shifted);
            float turns = floor(dist / span);
            float rem = fmod(dist, span);
            bool reverse = fmod(turns, 2.0f) != 0.0f;
            x = lo + (reverse ? (span - rem) : rem);
            grad *= (shifted < 0.0f ? -1.0f : 1.0f) * (reverse ? -1.0f : 1.0f);
        }
    }
    if (padding != 0) {
        if (x <= 0.0f) {
            x = 0.0f;
            grad = 0.0f;
        } else if (x >= float(size - 1)) {
            x = float(size - 1);
            grad = 0.0f;
        }
    }
    return x;
}

inline bool valid(int x, int y, int z, constant int* p) {
    return x >= 0 && x < p[4] && y >= 0 && y < p[3] && z >= 0 && z < p[2];
}

inline uint voxel_offset(int n, int c, int x, int y, int z, constant int* p) {
    return (((uint(n) * uint(p[1]) + uint(c)) * uint(p[2]) + uint(z)) * uint(p[3]) + uint(y)) * uint(p[4]) + uint(x);
}

inline void add_float(device atomic_uint* ptr, float v) {
    uint old = atomic_load_explicit(ptr, memory_order_relaxed);
    while (!atomic_compare_exchange_weak_explicit(
        ptr, &old, as_type<uint>(as_type<float>(old) + v),
        memory_order_relaxed, memory_order_relaxed)) {}
}

kernel void sample_forward(
    const device float* image [[buffer(0)]],
    const device float* grid [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant int* p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= uint(p[0] * p[1] * p[5])) return;
    int point = int(tid) % p[5];
    int c = (int(tid) / p[5]) % p[1];
    int n = int(tid) / (p[5] * p[1]);
    uint gi = uint((n * p[5] + point) * 3);
    float unused = 0.0f;
    float x = coordinate(grid[gi], p[4], p[6], p[7], unused);
    float y = coordinate(grid[gi + 1], p[3], p[6], p[7], unused);
    float z = coordinate(grid[gi + 2], p[2], p[6], p[7], unused);
    if (!isfinite(x) || !isfinite(y) || !isfinite(z) ||
        x < -1.0f || x > float(p[4]) ||
        y < -1.0f || y > float(p[3]) ||
        z < -1.0f || z > float(p[2])) {
        output[tid] = 0.0f;
        return;
    }
    if (p[8]) {
        int ix = int(rint(x));
        int iy = int(rint(y));
        int iz = int(rint(z));
        output[tid] = valid(ix, iy, iz, p) ? image[voxel_offset(n, c, ix, iy, iz, p)] : 0.0f;
        return;
    }
    int ix = int(floor(x));
    int iy = int(floor(y));
    int iz = int(floor(z));
    float fx = x - float(ix);
    float fy = y - float(iy);
    float fz = z - float(iz);
    float sum = 0.0f;
    for (int dz = 0; dz < 2; ++dz) {
        for (int dy = 0; dy < 2; ++dy) {
            for (int dx = 0; dx < 2; ++dx) {
                if (valid(ix + dx, iy + dy, iz + dz, p)) {
                    sum += image[voxel_offset(n, c, ix + dx, iy + dy, iz + dz, p)] *
                           (dx ? fx : (1.0f - fx)) *
                           (dy ? fy : (1.0f - fy)) *
                           (dz ? fz : (1.0f - fz));
                }
            }
        }
    }
    output[tid] = sum;
}

kernel void sample_backward(
    const device float* image [[buffer(0)]],
    const device float* grid [[buffer(1)]],
    const device float* gout [[buffer(2)]],
    device atomic_uint* gimage [[buffer(3)]],
    device float* ggrid [[buffer(4)]],
    constant int* p [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= uint(p[0] * p[5])) return;
    int point = int(tid) % p[5];
    int n = int(tid) / p[5];
    uint gi = tid * 3u;
    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
    float x = coordinate(grid[gi], p[4], p[6], p[7], sx);
    float y = coordinate(grid[gi + 1], p[3], p[6], p[7], sy);
    float z = coordinate(grid[gi + 2], p[2], p[6], p[7], sz);
    if (!isfinite(x) || !isfinite(y) || !isfinite(z) ||
        x < -1.0f || x > float(p[4]) ||
        y < -1.0f || y > float(p[3]) ||
        z < -1.0f || z > float(p[2])) {
        return;
    }
    if (p[8]) {
        int ix = int(rint(x));
        int iy = int(rint(y));
        int iz = int(rint(z));
        if (p[9] && valid(ix, iy, iz, p)) {
            for (int c = 0; c < p[1]; ++c) {
                add_float(
                    gimage + voxel_offset(n, c, ix, iy, iz, p),
                    gout[(n * p[1] + c) * p[5] + point]);
            }
        }
        return;
    }
    int ix = int(floor(x));
    int iy = int(floor(y));
    int iz = int(floor(z));
    float fx = x - float(ix);
    float fy = y - float(iy);
    float fz = z - float(iz);
    float gx = 0.0f, gy = 0.0f, gz = 0.0f;
    for (int c = 0; c < p[1]; ++c) {
        float g = gout[(n * p[1] + c) * p[5] + point];
        for (int dz = 0; dz < 2; ++dz) {
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    if (!valid(ix + dx, iy + dy, iz + dz, p)) continue;
                    uint idx = voxel_offset(n, c, ix + dx, iy + dy, iz + dz, p);
                    float wx = dx ? fx : (1.0f - fx);
                    float wy = dy ? fy : (1.0f - fy);
                    float wz = dz ? fz : (1.0f - fz);
                    if (p[9]) add_float(gimage + idx, g * wx * wy * wz);
                    if (p[10]) {
                        float v = image[idx] * g;
                        gx += v * (dx ? 1.0f : -1.0f) * wy * wz;
                        gy += v * wx * (dy ? 1.0f : -1.0f) * wz;
                        gz += v * wx * wy * (dz ? 1.0f : -1.0f);
                    }
                }
            }
        }
    }
    if (p[10]) {
        ggrid[gi] = gx * sx;
        ggrid[gi + 1] = gy * sy;
        ggrid[gi + 2] = gz * sz;
    }
}
)MSL";

}  // namespace

at::Tensor grid_sample_3d_forward_mps(
    at::Tensor image,
    at::Tensor grid,
    bool align_corners,
    int64_t padding_mode,
    bool is_nearest) {
    TORCH_CHECK(image.device().is_mps() && grid.device().is_mps(), "grid_sample_3d_forward_mps requires MPS tensors");
    TORCH_CHECK(image.scalar_type() == at::kFloat && grid.scalar_type() == at::kFloat, "float32 required");
    auto img_c = image.contiguous();
    auto grd_c = grid.contiguous();

    const int n = static_cast<int>(img_c.size(0));
    const int c = static_cast<int>(img_c.size(1));
    const int d = static_cast<int>(img_c.size(2));
    const int h = static_cast<int>(img_c.size(3));
    const int w = static_cast<int>(img_c.size(4));
    const int od = static_cast<int>(grd_c.size(1));
    const int oh = static_cast<int>(grd_c.size(2));
    const int ow = static_cast<int>(grd_c.size(3));
    const int points = od * oh * ow;

    auto output = at::empty({n, c, od, oh, ow}, img_c.options());
    if (output.numel() == 0) {
        return output;
    }

    std::array<int, 11> params = {
        n, c, d, h, w, points,
        align_corners ? 1 : 0,
        static_cast<int>(padding_mode),
        is_nearest ? 1 : 0,
        0, 0
    };

    id<MTLComputePipelineState> pso = mps::get_pso("grid_sample_3d", kGridSample3DMSL, "sample_forward");
    at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
    const NSUInteger total = static_cast<NSUInteger>(output.numel());

    at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
        @autoreleasepool {
            id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
            mps::set_tensor(encoder, img_c, 0);
            mps::set_tensor(encoder, grd_c, 1);
            mps::set_tensor(encoder, output, 2);
            [encoder setBytes:params.data() length:(params.size() * sizeof(int)) atIndex:3];
            mps::dispatch_1d(encoder, pso, total, 256);
        }
    });
    return output;
}

std::tuple<at::Tensor, at::Tensor> grid_sample_3d_backward_mps(
    at::Tensor image,
    at::Tensor grid,
    at::Tensor grad_out,
    bool align_corners,
    int64_t padding_mode,
    bool is_nearest,
    bool need_input_grad,
    bool need_grid_grad) {
    auto img_c = image.contiguous();
    auto grd_c = grid.contiguous();
    auto gout_c = grad_out.contiguous();

    const int n = static_cast<int>(img_c.size(0));
    const int c = static_cast<int>(img_c.size(1));
    const int d = static_cast<int>(img_c.size(2));
    const int h = static_cast<int>(img_c.size(3));
    const int w = static_cast<int>(img_c.size(4));
    const int od = static_cast<int>(grd_c.size(1));
    const int oh = static_cast<int>(grd_c.size(2));
    const int ow = static_cast<int>(grd_c.size(3));
    const int points = od * oh * ow;

    auto gi = need_input_grad ? at::zeros_like(img_c) : at::zeros({1}, img_c.options());
    auto gg = need_grid_grad ? at::zeros_like(grd_c) : at::zeros({1}, grd_c.options());

    if (points > 0 && (need_input_grad || need_grid_grad)) {
        std::array<int, 11> params = {
            n, c, d, h, w, points,
            align_corners ? 1 : 0,
            static_cast<int>(padding_mode),
            is_nearest ? 1 : 0,
            need_input_grad ? 1 : 0,
            need_grid_grad ? 1 : 0
        };
        id<MTLComputePipelineState> pso = mps::get_pso("grid_sample_3d", kGridSample3DMSL, "sample_backward");
        at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
        const NSUInteger total = static_cast<NSUInteger>(n) * static_cast<NSUInteger>(points);

        at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
            @autoreleasepool {
                id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
                mps::set_tensor(encoder, img_c, 0);
                mps::set_tensor(encoder, grd_c, 1);
                mps::set_tensor(encoder, gout_c, 2);
                mps::set_tensor(encoder, gi, 3);
                mps::set_tensor(encoder, gg, 4);
                [encoder setBytes:params.data() length:(params.size() * sizeof(int)) atIndex:5];
                mps::dispatch_1d(encoder, pso, total, 256);
            }
        });
    }
    return std::make_tuple(gi, gg);
}

}  // namespace antstorch

#endif  // ANTSTORCH_WITH_MPS
