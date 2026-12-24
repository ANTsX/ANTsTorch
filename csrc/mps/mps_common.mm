#if defined(ANTSTORCH_WITH_MPS)

#include "mps/mps_common.h"

#include <mutex>
#include <unordered_map>

namespace antstorch::mps {

namespace {

std::mutex g_mps_cache_mutex;
std::unordered_map<std::string, id<MTLLibrary>> g_library_cache;
std::unordered_map<std::string, id<MTLComputePipelineState>> g_pso_cache;

}  // namespace

id<MTLComputePipelineState> get_pso(
    const char* library_tag,
    const char* msl_source,
    const char* kernel_name) {
    const std::string lib_key(library_tag);
    const std::string pso_key = lib_key + "::" + kernel_name;

    std::lock_guard<std::mutex> lock(g_mps_cache_mutex);
    auto pso_it = g_pso_cache.find(pso_key);
    if (pso_it != g_pso_cache.end()) {
        return pso_it->second;
    }

    id<MTLDevice> device = at::mps::MPSDevice::getInstance()->device();
    TORCH_CHECK(device != nil, "MPS Metal device is unavailable");

    id<MTLLibrary> library = nil;
    auto lib_it = g_library_cache.find(lib_key);
    if (lib_it != g_library_cache.end()) {
        library = lib_it->second;
    } else {
        @autoreleasepool {
            NSError* err = nil;
            NSString* src_ns = [NSString stringWithUTF8String:msl_source];
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            opts.fastMathEnabled = YES;
#if defined(__MAC_13_0)
            if (@available(macOS 13.0, *)) {
                opts.languageVersion = MTLLanguageVersion3_0;
            }
#endif
            library = [device newLibraryWithSource:src_ns options:opts error:&err];
            TORCH_CHECK(
                library != nil,
                "Failed to compile Metal shader library '",
                library_tag,
                "': ",
                err ? [[err localizedDescription] UTF8String] : "unknown error");
            g_library_cache.emplace(lib_key, library);
        }
    }

    id<MTLComputePipelineState> pso = nil;
    @autoreleasepool {
        NSError* err = nil;
        NSString* fn_ns = [NSString stringWithUTF8String:kernel_name];
        id<MTLFunction> fn = [library newFunctionWithName:fn_ns];
        TORCH_CHECK(fn != nil, "Metal kernel function not found: ", kernel_name);
        pso = [device newComputePipelineStateWithFunction:fn error:&err];
        TORCH_CHECK(
            pso != nil,
            "Failed to create Metal pipeline state for '",
            kernel_name,
            "': ",
            err ? [[err localizedDescription] UTF8String] : "unknown error");
        g_pso_cache.emplace(pso_key, pso);
    }
    return pso;
}

}  // namespace antstorch::mps

#endif  // ANTSTORCH_WITH_MPS
