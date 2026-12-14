// Shared Objective-C++ helpers for zero-sync encoding onto at::mps::getCurrentMPSStream()->commandEncoder().

#pragma once

#if defined(ANTSTORCH_WITH_MPS)

#include <ATen/core/Tensor.h>
#include <ATen/mps/MPSDevice.h>
#include <ATen/mps/MPSStream.h>
#include <Foundation/Foundation.h>
#include <Metal/Metal.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>

namespace antstorch::mps {

inline id<MTLBuffer> get_mtl_buffer(const at::Tensor& tensor) {
    return __builtin_bit_cast(id<MTLBuffer>, tensor.storage().data());
}

inline NSUInteger get_mtl_offset(const at::Tensor& tensor) {
    return static_cast<NSUInteger>(tensor.storage_offset()) *
           static_cast<NSUInteger>(tensor.element_size());
}

inline void set_tensor(id<MTLComputeCommandEncoder> encoder, const at::Tensor& t, NSUInteger index) {
    if (!t.defined() || t.numel() == 0) {
        [encoder setBuffer:nil offset:0 atIndex:index];
        return;
    }
    TORCH_CHECK(t.device().is_mps(), "Expected MPS tensor at buffer index ", index);
    [encoder setBuffer:get_mtl_buffer(t) offset:get_mtl_offset(t) atIndex:index];
}

template <typename T>
inline void set_scalar(id<MTLComputeCommandEncoder> encoder, const T& val, NSUInteger index) {
    [encoder setBytes:&val length:sizeof(T) atIndex:index];
}

id<MTLComputePipelineState> get_pso(
    const char* library_tag,
    const char* msl_source,
    const char* kernel_name);

inline void dispatch_1d(
    id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> pso,
    NSUInteger total_threads,
    NSUInteger preferred_tg = 256) {
    if (total_threads == 0) return;
    [encoder setComputePipelineState:pso];
    NSUInteger max_tg = [pso maxTotalThreadsPerThreadgroup];
    NSUInteger tg = std::min<NSUInteger>({preferred_tg, max_tg, total_threads});
    tg = std::max<NSUInteger>(tg, 1);
    [encoder dispatchThreads:MTLSizeMake(total_threads, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

inline void dispatch_groups_1d(
    id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> pso,
    NSUInteger num_groups,
    NSUInteger group_size = 256) {
    if (num_groups == 0) return;
    [encoder setComputePipelineState:pso];
    [encoder dispatchThreadgroups:MTLSizeMake(num_groups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(group_size, 1, 1)];
}

inline void dispatch_groups_indirect_1d(
    id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> pso,
    const at::Tensor& indirect_buf,
    NSUInteger byte_offset = 0,
    NSUInteger group_size = 256) {
    [encoder setComputePipelineState:pso];
    [encoder dispatchThreadgroupsWithIndirectBuffer:get_mtl_buffer(indirect_buf)
                               indirectBufferOffset:get_mtl_offset(indirect_buf) + byte_offset
                              threadsPerThreadgroup:MTLSizeMake(group_size, 1, 1)];
}

}  // namespace antstorch::mps

#endif  // ANTSTORCH_WITH_MPS
