"""CPU-compiled C++ verification of fused 3-D CUDA & Metal DiReCT/Gaussian kernels and in-memory transforms."""

from __future__ import annotations

import ctypes
import math
import os
import re
import shutil
import subprocess
from pathlib import Path

import ants
import numpy as np
import pytest
import torch

from antstorch.bspline_flows import ImageDomain
from antstorch.direct import _kernels
from antstorch.direct.bridge import kelly_kapowski
from antstorch.direct.core import _DirectGridContext, _invert_with_ctx, direct_cortical_thickness
from antstorch.direct.forces import (
    direct_force,
    gaussian_scalar,
    gaussian_scalar_fast,
    normalized_probability_gradient,
)
from antstorch.greedy import greedy_registration
from antstorch.syn.core.smoothing import separable_gaussian_filter
from antstorch.utilities._resample_ops import (
    apply_transforms_single,
    batch_apply_transforms_channels,
    fast_write_nifti_gz,
)
from antstorch.utilities.backend_ops import run_registration


_CUDA_HOST_SHIM_PREAMBLE = r"""
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

struct dim3 {
    int x;
    int y;
    int z;
};

namespace {

class BlockPool256 {
public:
    static BlockPool256& instance() {
        static BlockPool256 pool;
        return pool;
    }

    void arrive_and_wait() {
        std::unique_lock<std::mutex> lk(bar_mu_);
        int gen = bar_gen_;
        if (++bar_count_ == 256) {
            bar_count_ = 0;
            ++bar_gen_;
            bar_cv_.notify_all();
        } else {
            bar_cv_.wait(lk, [&] { return bar_gen_ != gen; });
        }
    }

    void run_blocks(int n_blocks, const std::function<void(int, int)>& fn) {
        {
            std::lock_guard<std::mutex> lk(work_mu_);
            n_blocks_ = n_blocks;
            work_fn_ = &fn;
            done_workers_ = 0;
            ++job_id_;
        }
        work_cv_.notify_all();
        std::unique_lock<std::mutex> lk(work_mu_);
        done_cv_.wait(lk, [&] { return done_workers_ == 256; });
    }

    ~BlockPool256() {
        {
            std::lock_guard<std::mutex> lk(work_mu_);
            stop_ = true;
            ++job_id_;
        }
        work_cv_.notify_all();
        for (auto& t : threads_) {
            if (t.joinable()) t.join();
        }
    }

private:
    BlockPool256() {
        threads_.reserve(256);
        for (int tid = 0; tid < 256; ++tid) {
            threads_.emplace_back([this, tid] { worker_loop(tid); });
        }
    }

    void worker_loop(int tid) {
        int seen_job = 0;
        while (true) {
            const std::function<void(int, int)>* fn = nullptr;
            int nb = 0;
            {
                std::unique_lock<std::mutex> lk(work_mu_);
                work_cv_.wait(lk, [&] { return job_id_ != seen_job; });
                seen_job = job_id_;
                if (stop_) return;
                fn = work_fn_;
                nb = n_blocks_;
            }
            for (int b = 0; b < nb; ++b) {
                (*fn)(b, tid);
                arrive_and_wait();
            }
            {
                std::lock_guard<std::mutex> lk(work_mu_);
                if (++done_workers_ == 256) {
                    done_cv_.notify_one();
                }
            }
        }
    }

    std::vector<std::thread> threads_;
    std::mutex bar_mu_;
    std::condition_variable bar_cv_;
    int bar_count_ = 0;
    int bar_gen_ = 0;

    std::mutex work_mu_;
    std::condition_variable work_cv_;
    std::condition_variable done_cv_;
    int job_id_ = 0;
    int n_blocks_ = 0;
    int done_workers_ = 0;
    bool stop_ = false;
    const std::function<void(int, int)>* work_fn_ = nullptr;
};

static thread_local dim3 blockIdx = {0, 0, 0};
static thread_local dim3 blockDim = {256, 1, 1};
static thread_local dim3 threadIdx = {0, 0, 0};

inline void __syncthreads() {
    BlockPool256::instance().arrive_and_wait();
}

}  // namespace

using std::isnan;
using std::isinf;
using std::isfinite;

#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__ static
"""

_CUDA_HOST_SHIM_WRAPPERS = r"""
extern "C" {

void host_conv1d_3d_cf(
    int n_blocks, const float* src, const float* w, float* dst,
    int bc, int nz, int ny, int nx, int radius, int axis
) {
    blockDim = {256, 1, 1};
    for (int b = 0; b < n_blocks; ++b) {
        blockIdx = {b, 0, 0};
        for (int t = 0; t < 256; ++t) {
            threadIdx = {t, 0, 0};
            conv1d_3d_cf(src, w, dst, bc, nz, ny, nx, radius, axis);
        }
    }
}

void host_conv1d_3d_cf_tiled_x(
    int n_blocks, const float* src, const float* w, float* dst,
    int bc, int nz, int ny, int nx, int radius
) {
    BlockPool256::instance().run_blocks(n_blocks, [&](int b, int t) {
        blockDim = {256, 1, 1};
        blockIdx = {b, 0, 0};
        threadIdx = {t, 0, 0};
        conv1d_3d_cf_tiled_x(src, w, dst, bc, nz, ny, nx, radius);
    });
}

void host_conv1d_3d_cf_tiled_yz(
    int n_blocks, const float* src, const float* w, float* dst,
    int bc, int nz, int ny, int nx, int radius, int axis
) {
    BlockPool256::instance().run_blocks(n_blocks, [&](int b, int t) {
        blockDim = {256, 1, 1};
        blockIdx = {b, 0, 0};
        threadIdx = {t, 0, 0};
        conv1d_3d_cf_tiled_yz(src, w, dst, bc, nz, ny, nx, radius, axis);
    });
}

void host_conv1d_3d_cl(
    int n_blocks, const float* src, const float* w, float* dst,
    int batch, int nz, int ny, int nx, int channels, int radius, int axis
) {
    blockDim = {256, 1, 1};
    for (int b = 0; b < n_blocks; ++b) {
        blockIdx = {b, 0, 0};
        for (int t = 0; t < 256; ++t) {
            threadIdx = {t, 0, 0};
            conv1d_3d_cl(src, w, dst, batch, nz, ny, nx, channels, radius, axis);
        }
    }
}

void host_direct_invert_residual_3d(
    int n_blocks, const float* field, const float* v, const float* m_vox,
    float* err_out, float* snorm_out, float* stats_out, int nz, int ny, int nx
) {
    BlockPool256::instance().run_blocks(n_blocks, [&](int b, int t) {
        blockDim = {256, 1, 1};
        blockIdx = {b, 0, 0};
        threadIdx = {t, 0, 0};
        direct_invert_residual_3d(field, v, m_vox, err_out, snorm_out, stats_out, nz, ny, nx);
    });
}

void host_direct_invert_update_3d(
    int n_blocks, float* v, const float* err, const float* snorm,
    int nz, int ny, int nx, double eps_d, double clip_d
) {
    blockDim = {256, 1, 1};
    for (int b = 0; b < n_blocks; ++b) {
        blockIdx = {b, 0, 0};
        for (int t = 0; t < 256; ++t) {
            threadIdx = {t, 0, 0};
            direct_invert_update_3d(v, err, snorm, nz, ny, nx, eps_d, clip_d);
        }
    }
}

void host_direct_invert_residual_guarded_3d(
    int n_blocks, const float* field, const float* v, const float* m_vox,
    const float* state, float* err_out, float* snorm_out, float* stats_out,
    int nz, int ny, int nx, int iteration
) {
    BlockPool256::instance().run_blocks(n_blocks, [&](int b, int t) {
        blockDim = {256, 1, 1};
        blockIdx = {b, 0, 0};
        threadIdx = {t, 0, 0};
        direct_invert_residual_guarded_3d(
            field, v, m_vox, state, err_out, snorm_out, stats_out, nz, ny, nx, iteration
        );
    });
}

void host_direct_invert_reduce_state_3d(
    int n_blocks, const float* block_stats, float* state,
    int n_stat_blocks, double mean_denom_d, double max_thresh_d, double mean_thresh_d, int iteration
) {
    BlockPool256::instance().run_blocks(n_blocks, [&](int b, int t) {
        blockDim = {256, 1, 1};
        blockIdx = {b, 0, 0};
        threadIdx = {t, 0, 0};
        direct_invert_reduce_state_3d(
            block_stats, state, n_stat_blocks, mean_denom_d, max_thresh_d, mean_thresh_d, iteration
        );
    });
}

void host_direct_invert_update_state_3d(
    int n_blocks, float* v, const float* err, const float* snorm,
    const float* state, int nz, int ny, int nx, double eps_d
) {
    blockDim = {256, 1, 1};
    for (int b = 0; b < n_blocks; ++b) {
        blockIdx = {b, 0, 0};
        for (int t = 0; t < 256; ++t) {
            threadIdx = {t, 0, 0};
            direct_invert_update_state_3d(v, err, snorm, state, nz, ny, nx, eps_d);
        }
    }
}

void host_direct_advect_3d(
    int n_blocks, float* inv_field, const float* inv_inc, const float* white_prob,
    const float* white_contour, const float* gray_mask, const float* active,
    const float* m_vox, float* integrated, float* velocity, float* thickness,
    float* hit, float* total, float* warped_white_out, int nz, int ny, int nx, int point
) {
    blockDim = {256, 1, 1};
    for (int b = 0; b < n_blocks; ++b) {
        blockIdx = {b, 0, 0};
        for (int t = 0; t < 256; ++t) {
            threadIdx = {t, 0, 0};
            direct_advect_3d(
                inv_field, inv_inc, white_prob, white_contour, gray_mask, active,
                m_vox, integrated, velocity, thickness, hit, total, warped_white_out,
                nz, ny, nx, point
            );
        }
    }
}

void host_direct_grad_force_3d(
    int n_blocks, const float* smoothed_white, const float* warped_white,
    const float* gray_prob, const float* gray_mask, const float* m_vox,
    float* fwd_inc, float* energy_blocks_out, int nz, int ny, int nx, double grad_step_d
) {
    BlockPool256::instance().run_blocks(n_blocks, [&](int b, int t) {
        blockDim = {256, 1, 1};
        blockIdx = {b, 0, 0};
        threadIdx = {t, 0, 0};
        direct_grad_force_3d(
            smoothed_white, warped_white, gray_prob, gray_mask, m_vox,
            fwd_inc, energy_blocks_out, nz, ny, nx, grad_step_d
        );
    });
}

}  // extern "C"
"""


def _translate_msl_for_host_cpp(msl_src: str) -> str:
    """Adapt Metal Shading Language qualifiers/attributes so clang++ compiles _MSL_SOURCE on CPU."""
    cleaned = msl_src.replace("#include <metal_stdlib>", "").replace("using namespace metal;", "")
    cleaned = re.sub(r"\[\[[^\]]+\]\]", "", cleaned)
    header = r"""
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

using uint = unsigned int;
using std::isnan;
using std::isinf;
using std::isfinite;
using std::floor;
using std::sqrt;

enum class mem_flags { mem_threadgroup };

namespace msl_shim {
class BlockPool256 {
public:
    static BlockPool256& instance() {
        static BlockPool256 p;
        return p;
    }
    void arrive_and_wait() {
        std::unique_lock<std::mutex> lk(mu_);
        int g = gen_;
        if (++cnt_ == 256) { cnt_ = 0; ++gen_; cv_.notify_all(); }
        else { cv_.wait(lk, [&] { return gen_ != g; }); }
    }
    void run_blocks(int nb, const std::function<void(int, int)>& fn) {
        { std::lock_guard<std::mutex> lk(wmu_); nb_ = nb; fn_ = &fn; done_ = 0; ++jid_; }
        wcv_.notify_all();
        std::unique_lock<std::mutex> lk(wmu_);
        dcv_.wait(lk, [&] { return done_ == 256; });
    }
    ~BlockPool256() {
        { std::lock_guard<std::mutex> lk(wmu_); stop_ = true; ++jid_; }
        wcv_.notify_all();
        for (auto& t : threads_) if (t.joinable()) t.join();
    }
private:
    BlockPool256() {
        for (int i = 0; i < 256; ++i) threads_.emplace_back([this, i] {
            int seen = 0;
            while (true) {
                const std::function<void(int, int)>* f = nullptr; int nb = 0;
                { std::unique_lock<std::mutex> lk(wmu_); wcv_.wait(lk, [&]{ return jid_ != seen; }); seen = jid_; if (stop_) return; f = fn_; nb = nb_; }
                for (int b = 0; b < nb; ++b) { (*f)(b, i); arrive_and_wait(); }
                { std::lock_guard<std::mutex> lk(wmu_); if (++done_ == 256) dcv_.notify_one(); }
            }
        });
    }
    std::vector<std::thread> threads_;
    std::mutex mu_, wmu_;
    std::condition_variable cv_, wcv_, dcv_;
    int cnt_ = 0, gen_ = 0, jid_ = 0, nb_ = 0, done_ = 0;
    bool stop_ = false;
    const std::function<void(int, int)>* fn_ = nullptr;
};
}  // namespace msl_shim

inline void threadgroup_barrier(mem_flags) { msl_shim::BlockPool256::instance().arrive_and_wait(); }

#define kernel
#define device
#define constant const
#define thread
#define threadgroup static
"""
    footer = r"""
extern "C" {
void msl_conv1d_3d_cf(int n_blocks, const float* src, const float* w, float* dst, long bc, long nz, long ny, long nx, long radius, long axis) {
    for (uint t = 0; t < uint(n_blocks * 256); ++t) conv1d_3d_cf(src, w, dst, bc, nz, ny, nx, radius, axis, t);
}
void msl_direct_invert_residual_3d(int n_blocks, const float* field, const float* v, const float* m_vox, float* err_out, float* snorm_out, float* stats_out, long nz, long ny, long nx) {
    msl_shim::BlockPool256::instance().run_blocks(n_blocks, [&](int b, int l) {
        direct_invert_residual_3d(field, v, m_vox, err_out, snorm_out, stats_out, nz, ny, nx, uint(b * 256 + l), uint(l));
    });
}
void msl_direct_invert_update_3d(int n_blocks, float* v, const float* err, const float* snorm, long nz, long ny, long nx, float eps, float clip_t) {
    for (uint t = 0; t < uint(n_blocks * 256); ++t) direct_invert_update_3d(v, err, snorm, nz, ny, nx, eps, clip_t, t);
}
void msl_direct_advect_3d(int n_blocks, float* inv_f, const float* inv_inc, const float* wp, const float* wc, const float* gm, const float* act, const float* mv, float* integ, float* vel, float* th, float* hit, float* tot, float* ww, long nz, long ny, long nx, long pt) {
    for (uint t = 0; t < uint(n_blocks * 256); ++t) direct_advect_3d(inv_f, inv_inc, wp, wc, gm, act, mv, integ, vel, th, hit, tot, ww, nz, ny, nx, pt, t);
}
void msl_direct_grad_force_3d(int n_blocks, const float* sw, const float* ww, const float* gp, const float* gm, const float* mv, float* fi, float* eb, long nz, long ny, long nx, float gs) {
    msl_shim::BlockPool256::instance().run_blocks(n_blocks, [&](int b, int l) {
        direct_grad_force_3d(sw, ww, gp, gm, mv, fi, eb, nz, ny, nx, gs, uint(b * 256 + l), uint(l));
    });
}
}
"""
    return header + cleaned + footer


@pytest.fixture(scope="module")
def compiled_cuda_shim(tmp_path_factory):
    clang = shutil.which("clang++") or shutil.which("g++")
    if clang is None:
        pytest.skip("C++17 host compiler unavailable")
    build_dir: Path = tmp_path_factory.mktemp("direct_cuda_shim")
    cpp_path = build_dir / "cuda_kernels_shim.cpp"
    so_path = build_dir / "cuda_kernels_shim.so"
    cpp_path.write_text(_CUDA_HOST_SHIM_PREAMBLE + _kernels._CUDA_SOURCE + _CUDA_HOST_SHIM_WRAPPERS)
    subprocess.run(
        [clang, "-O2", "-std=c++17", "-shared", "-fPIC", "-pthread", str(cpp_path), "-o", str(so_path)],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))

    f_ptr = ctypes.c_void_p
    c_i = ctypes.c_int
    c_d = ctypes.c_double

    lib.host_conv1d_3d_cf.argtypes = [c_i, f_ptr, f_ptr, f_ptr, c_i, c_i, c_i, c_i, c_i, c_i]
    lib.host_conv1d_3d_cl.argtypes = [c_i, f_ptr, f_ptr, f_ptr, c_i, c_i, c_i, c_i, c_i, c_i, c_i]
    lib.host_conv1d_3d_cf_tiled_x.argtypes = [c_i, f_ptr, f_ptr, f_ptr, c_i, c_i, c_i, c_i, c_i]
    lib.host_conv1d_3d_cf_tiled_yz.argtypes = [c_i, f_ptr, f_ptr, f_ptr, c_i, c_i, c_i, c_i, c_i, c_i]
    lib.host_direct_invert_residual_3d.argtypes = [c_i, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, c_i, c_i, c_i]
    lib.host_direct_invert_update_3d.argtypes = [c_i, f_ptr, f_ptr, f_ptr, c_i, c_i, c_i, c_d, c_d]
    lib.host_direct_invert_residual_guarded_3d.argtypes = [
        c_i, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, c_i, c_i, c_i, c_i,
    ]
    lib.host_direct_invert_reduce_state_3d.argtypes = [c_i, f_ptr, f_ptr, c_i, c_d, c_d, c_d, c_i]
    lib.host_direct_invert_update_state_3d.argtypes = [c_i, f_ptr, f_ptr, f_ptr, f_ptr, c_i, c_i, c_i, c_d]
    lib.host_direct_advect_3d.argtypes = [
        c_i, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr,
        f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, c_i, c_i, c_i, c_i,
    ]
    lib.host_direct_grad_force_3d.argtypes = [
        c_i, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, c_i, c_i, c_i, c_d,
    ]
    return lib


@pytest.fixture(scope="module")
def compiled_msl_shim(tmp_path_factory):
    clang = shutil.which("clang++") or shutil.which("g++")
    if clang is None:
        pytest.skip("C++17 host compiler unavailable")
    build_dir: Path = tmp_path_factory.mktemp("direct_msl_shim")
    cpp_path = build_dir / "msl_kernels_shim.cpp"
    so_path = build_dir / "msl_kernels_shim.so"
    cpp_path.write_text(_translate_msl_for_host_cpp(_kernels._MSL_SOURCE))
    subprocess.run(
        [clang, "-O2", "-std=c++17", "-shared", "-fPIC", "-pthread", str(cpp_path), "-o", str(so_path)],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))
    f_ptr = ctypes.c_void_p
    c_i = ctypes.c_int
    c_l = ctypes.c_long
    c_f = ctypes.c_float
    lib.msl_conv1d_3d_cf.argtypes = [c_i, f_ptr, f_ptr, f_ptr, c_l, c_l, c_l, c_l, c_l, c_l]
    lib.msl_direct_invert_residual_3d.argtypes = [c_i, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, c_l, c_l, c_l]
    lib.msl_direct_invert_update_3d.argtypes = [c_i, f_ptr, f_ptr, f_ptr, c_l, c_l, c_l, c_f, c_f]
    lib.msl_direct_advect_3d.argtypes = [
        c_i, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr,
        f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, c_l, c_l, c_l, c_l,
    ]
    lib.msl_direct_grad_force_3d.argtypes = [
        c_i, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, c_l, c_l, c_l, c_f,
    ]
    return lib


def _install_cpu_cuda_shim_dispatch(monkeypatch, cuda_lib):
    """Route _kernels CUDA dispatch on CPU float32 tensors into the clang++-compiled C++ CUDA kernels."""

    def fake_can_use(*tensors):
        if not _kernels.custom_kernels_enabled() or not tensors:
            return False
        grad_on = torch.is_grad_enabled()
        for t in tensors:
            if t.device.type != "cpu" or t.dtype != torch.float32:
                return False
            if grad_on and t.requires_grad:
                return False
            if t.numel() <= 0:
                return False
        return True

    def make_launcher(kernel_name: str):
        fn = getattr(cuda_lib, f"host_{kernel_name}")

        def launch(*, grid, block, args):
            n_blocks = int(grid[0])
            c_args = [n_blocks]
            for a in args:
                if isinstance(a, torch.Tensor):
                    assert a.is_contiguous() and a.device.type == "cpu" and a.dtype == torch.float32
                    c_args.append(ctypes.c_void_p(a.data_ptr()))
                elif isinstance(a, int):
                    c_args.append(int(a))
                elif isinstance(a, float):
                    c_args.append(float(a))
                else:
                    raise TypeError(f"Unexpected arg {type(a)}")
            fn(*c_args)

        return launch

    monkeypatch.setattr(_kernels, "_can_use_3d_f32_kernel", fake_can_use)
    monkeypatch.setattr(_kernels, "_get_cpu_extension", lambda: None)
    monkeypatch.setattr(_kernels, "_get_cuda_kernel", lambda dev, name: make_launcher(name))


def _make_domain(oblique: bool, size=(13, 15, 17)):
    spacing = (0.85, 1.15, 1.35)
    origin = (-12.0, 14.5, -8.5)
    if not oblique:
        direction = (
            (1.0, 0.0, 0.0),
            (0.0, -1.0, 0.0),
            (0.0, 0.0, 1.0),
        )
    else:
        th1, th2 = 0.33, -0.24
        rz = np.array(
            [[math.cos(th1), -math.sin(th1), 0.0], [math.sin(th1), math.cos(th1), 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        rx = np.array(
            [[1.0, 0.0, 0.0], [0.0, math.cos(th2), -math.sin(th2)], [0.0, math.sin(th2), math.cos(th2)]],
            dtype=np.float64,
        )
        dmat = rz @ rx
        direction = tuple(tuple(float(v) for v in row) for row in dmat)
    return ImageDomain(size, spacing, origin, direction)


@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize("sigma_spec", [1.25, (0.0, 1.4, 0.8), "physical"])
def test_fused_separable_gaussian_cf_and_cl_parity_under_1e6(monkeypatch, compiled_cuda_shim, channels, sigma_spec):
    rng = torch.Generator().manual_seed(101 + channels)
    cf = torch.randn((2, channels, 11, 13, 15), generator=rng, dtype=torch.float32)
    cl = cf.movedim(1, -1).contiguous()
    spacing = (0.8, 1.1, 1.4)
    sig = 1.1 if sigma_spec == "physical" else sigma_spec
    smode = "physical" if sigma_spec == "physical" else "voxel"

    monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "1")
    ref_cl = separable_gaussian_filter(cl, sigma=sig, spacing=spacing, sigma_mode=smode, maximum_error=0.005)
    ref_cf = ref_cl.movedim(-1, 1).contiguous()

    monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "0")
    _install_cpu_cuda_shim_dispatch(monkeypatch, compiled_cuda_shim)

    got_cf = _kernels.fused_separable_gaussian_cf_3d(
        cf, sigma=sig, spacing=spacing, sigma_mode=smode, maximum_error=0.005
    )
    assert got_cf is not None
    assert float((got_cf - ref_cf).abs().max().item()) < 1e-6

    got_cl = _kernels.fused_separable_gaussian_cl_3d(
        cl, sigma=sig, spacing=spacing, sigma_mode=smode, maximum_error=0.005
    )
    assert got_cl is not None
    assert float((got_cl - ref_cl).abs().max().item()) < 1e-6

    # Also verify gaussian_scalar_fast directly on (1, 1, Z, Y, X)
    if channels == 1:
        gs_fast = gaussian_scalar_fast(cf[:1], sigma=sig, spacing=spacing, sigma_mode=smode, maximum_error=0.005)
        gs_std = gaussian_scalar(cf[:1], sigma=sig, spacing=spacing, sigma_mode=smode, maximum_error=0.005)
        assert float((gs_fast - ref_cf[:1]).abs().max().item()) < 1e-6
        assert float((gs_std - ref_cf[:1]).abs().max().item()) < 1e-6


@pytest.mark.parametrize("oblique", [False, True])
def test_cuda_and_msl_kernels_unit_parity_anisotropic_and_oblique(
    monkeypatch, compiled_cuda_shim, compiled_msl_shim, oblique
):
    domain = _make_domain(oblique=oblique, size=(13, 15, 17))
    nz, ny, nx = domain.torch_size
    n_vox = nz * ny * nx
    n_blocks = (n_vox + 255) // 256
    g = torch.Generator().manual_seed(2026 + int(oblique))

    # Smooth synthetic displacement fields so trilinear interpolation is well-conditioned
    field = (gaussian_scalar_fast(torch.randn((1, 3, nz, ny, nx), generator=g), sigma=1.2) * 0.45).contiguous()
    v_init = (gaussian_scalar_fast(torch.randn((1, 3, nz, ny, nx), generator=g), sigma=1.2) * 0.25).contiguous()

    # 1. Reference PyTorch fixed-point inversion (custom kernels disabled)
    monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "1")
    ctx_ref = _DirectGridContext(domain, torch.float32, torch.device("cpu"))
    v_ref = _invert_with_ctx(field, v_init, ctx_ref, iterations=8)
    assert ctx_ref._base_grid is not None  # fallback path allocated base_grid

    # 2. Fused CUDA C++ kernel fixed-point inversion + lazy base_grid verification
    monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "0")
    _install_cpu_cuda_shim_dispatch(monkeypatch, compiled_cuda_shim)
    ctx_fused = _DirectGridContext(domain, torch.float32, torch.device("cpu"))
    v_cuda = _invert_with_ctx(field, v_init, ctx_fused, iterations=8)
    assert ctx_fused._base_grid is None, "Fused 3-D path must not allocate base_grid"
    assert float((v_cuda - v_ref).abs().max().item()) < 1e-5

    # 3. Also verify MSL C++ kernel parity on residual + update
    v_msl = v_init.clone().contiguous()
    err_msl = torch.empty_like(v_msl)
    sn_msl = torch.empty((1, 1, nz, ny, nx), dtype=torch.float32)
    st_msl = torch.empty((n_blocks, 2), dtype=torch.float32)
    compiled_msl_shim.msl_direct_invert_residual_3d(
        n_blocks,
        ctypes.c_void_p(field.data_ptr()),
        ctypes.c_void_p(v_msl.data_ptr()),
        ctypes.c_void_p(ctx_fused._m_vox_inv_sp_buf.data_ptr()),
        ctypes.c_void_p(err_msl.data_ptr()),
        ctypes.c_void_p(sn_msl.data_ptr()),
        ctypes.c_void_p(st_msl.data_ptr()),
        nz, ny, nx,
    )
    max_e = float(st_msl[:, 0].amax().item())
    compiled_msl_shim.msl_direct_invert_update_3d(
        n_blocks,
        ctypes.c_void_p(v_msl.data_ptr()),
        ctypes.c_void_p(err_msl.data_ptr()),
        ctypes.c_void_p(sn_msl.data_ptr()),
        nz, ny, nx,
        ctypes.c_float(0.75),
        ctypes.c_float(0.75 * max_e),
    )
    monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "1")
    v_ref_1 = _invert_with_ctx(field, v_init, ctx_ref, iterations=1)
    assert float((v_msl - v_ref_1).abs().max().item()) < 1e-5

    # 4. Verify fused_direct_advect_3d (point=0 AND point=1) + fused_direct_grad_force_3d vs reference
    white_prob = torch.rand((1, 1, nz, ny, nx), generator=g, dtype=torch.float32)
    gray_prob = torch.rand((1, 1, nz, ny, nx), generator=g, dtype=torch.float32)
    gray_mask = (torch.rand((1, 1, nz, ny, nx), generator=g) > 0.6).float().contiguous()
    white_contour = (torch.rand((1, 1, nz, ny, nx), generator=g) > 0.75).float().contiguous()
    active = ((gray_mask > 0) | (white_contour > 0)).float().contiguous()

    for pt in (0, 1):
        inv_f_ref = (v_init * 0.5).clone().contiguous()
        inv_inc = (field * 0.2).mul(active).contiguous()
        integ_ref = (field * 0.3).clone().contiguous()
        vel_ref = (field * 0.4).clone().contiguous()
        th_ref = (torch.rand((1, 1, nz, ny, nx), generator=g) * white_contour).contiguous()
        hit_ref = torch.rand((1, 1, nz, ny, nx), generator=g).contiguous()
        tot_ref = torch.rand((1, 1, nz, ny, nx), generator=g).contiguous()
        fwd_inc_ref = torch.zeros((1, 3, nz, ny, nx), dtype=torch.float32)
        energy_ref = torch.zeros((), dtype=torch.float32)

        inv_f_cu = inv_f_ref.clone()
        integ_cu = integ_ref.clone()
        vel_cu = vel_ref.clone()
        th_cu = th_ref.clone()
        hit_cu = hit_ref.clone()
        tot_cu = tot_ref.clone()
        ww_cu = torch.empty_like(white_prob)
        fwd_inc_cu = fwd_inc_ref.clone()
        energy_cu = energy_ref.clone()

        # Reference PyTorch sequence from core.py
        monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "1")
        comp_grid = ctx_ref.sampling_grid(inv_f_ref)
        step_disp = torch.nn.functional.grid_sample(
            inv_inc, comp_grid, mode="bilinear", padding_mode="border", align_corners=True
        )
        inv_f_ref.add_(step_disp)
        inv_grid = ctx_ref.sampling_grid(inv_f_ref)
        ww_ref = torch.nn.functional.grid_sample(
            white_prob, inv_grid, mode="bilinear", padding_mode="border", align_corners=True
        )
        if pt > 0:
            ct_buf = torch.cat([white_contour, th_ref], dim=1)
            w_ct = torch.nn.functional.grid_sample(
                ct_buf, inv_grid, mode="bilinear", padding_mode="zeros", align_corners=True
            )
        grad_ref = normalized_probability_gradient(ww_ref, sigma=1.0, spacing=domain.spacing)
        force_ref = direct_force(ww_ref, gray_prob, gray_mask, grad_ref, 0.025)
        fwd_inc_ref.add_(force_ref)
        energy_ref.add_(((ww_ref - gray_prob).abs() * gray_mask).sum())
        if pt == 0:
            hit_ref.copy_(white_contour)
            nrm = torch.linalg.vector_norm(integ_ref, dim=1, keepdim=True)
            th_ref.copy_(nrm * white_contour)
            tot_ref.copy_(th_ref)
            integ_ref.zero_()
            vel_ref.mul_(active)
        else:
            hit_ref.add_(w_ct[:, 0:1] * gray_mask)
            tot_ref.add_(w_ct[:, 1:2] * gray_mask)
        inv_f_ref.mul_(active)
        integ_ref.mul_(active)

        # Fused CUDA C++ shim execution
        monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "0")
        _install_cpu_cuda_shim_dispatch(monkeypatch, compiled_cuda_shim)
        ok_adv = _kernels.fused_direct_advect_3d(
            inv_f_cu, inv_inc, white_prob, white_contour, gray_mask, active,
            integ_cu, vel_cu, th_cu, hit_cu, tot_cu, ww_cu, ctx_fused, pt,
        )
        assert ok_adv
        ok_gf = _kernels.fused_direct_grad_force_3d(
            ww_cu, gray_prob, gray_mask, fwd_inc_cu, energy_cu, ctx_fused,
            smoothing_sigma=1.0, gradient_step=0.025,
        )
        assert ok_gf

        for name, a, b in (
            ("warped_white", ww_cu, ww_ref),
            ("inv_field", inv_f_cu, inv_f_ref),
            ("integrated", integ_cu, integ_ref),
            ("velocity", vel_cu, vel_ref),
            ("thickness", th_cu, th_ref),
            ("hit", hit_cu, hit_ref),
            ("total", tot_cu, tot_ref),
            ("fwd_inc", fwd_inc_cu, fwd_inc_ref),
        ):
            diff = float((a - b).abs().max().item())
            assert diff < 1e-5, f"pt={pt} {name} max_diff={diff}"
        assert abs(float(energy_cu.item()) - float(energy_ref.item())) < 1e-4


@pytest.mark.parametrize("oblique", [False, True])
@pytest.mark.parametrize("optimizer", ["direct", "reg_adam"])
def test_end_to_end_direct_and_kelly_kapowski_fused_vs_disabled_parity(
    monkeypatch, compiled_cuda_shim, oblique, optimizer
):
    domain = _make_domain(oblique=oblique, size=(12, 13, 14))
    nz, ny, nx = domain.torch_size
    zz, yy, xx = torch.meshgrid(
        torch.arange(nz, dtype=torch.float32) - (nz - 1) * 0.5,
        torch.arange(ny, dtype=torch.float32) - (ny - 1) * 0.5,
        torch.arange(nx, dtype=torch.float32) - (nx - 1) * 0.5,
        indexing="ij",
    )
    rad = torch.sqrt(xx**2 + yy**2 + zz**2)
    wm = rad < 2.5
    gm = (rad >= 2.5) & (rad < 4.5)
    seg = torch.zeros((1, 1, nz, ny, nx), dtype=torch.float32)
    seg[0, 0][gm] = 2.0
    seg[0, 0][wm] = 3.0
    wm_p = (wm.float() * 0.9)[None, None].contiguous()
    gm_p = (gm.float() * 0.9)[None, None].contiguous()

    # Reference run with custom kernels disabled (iterations >= 3 required for DiReCT thickness > 0)
    monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "1")
    ref_res = direct_cortical_thickness(
        seg, gm_p, wm_p, domain,
        iterations=3, integration_points=2, inverse_iterations=2, optimizer=optimizer,
    )
    assert int(torch.count_nonzero(ref_res.thickness).item()) > 0

    # Fused C++ kernel run
    monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "0")
    _install_cpu_cuda_shim_dispatch(monkeypatch, compiled_cuda_shim)
    fused_res = direct_cortical_thickness(
        seg, gm_p, wm_p, domain,
        iterations=3, integration_points=2, inverse_iterations=2, optimizer=optimizer,
    )

    ref_t = ref_res.thickness.numpy().ravel()
    fus_t = fused_res.thickness.numpy().ravel()
    corr = float(np.corrcoef(ref_t, fus_t)[0, 1])
    mae = float(np.mean(np.abs(ref_t - fus_t)))
    max_diff = float(np.max(np.abs(ref_t - fus_t)))
    assert corr > 0.99999, f"Expected r > 0.99999, got {corr}"
    if optimizer == "direct":
        assert mae < 1e-4, f"Expected MAE < 1e-4, got {mae}"
        assert max_diff < 1e-5, f"Expected max_diff < 1e-5, got {max_diff}"
    else:
        assert mae < 5e-4, f"Expected MAE < 5e-4 for reg_adam, got {mae}"

    # Also verify full kelly_kapowski ANTsImage bridge (with foreground cropping enabled)
    if optimizer == "direct":
        def to_ants(t: torch.Tensor) -> ants.ANTsImage:
            arr_xyz = np.ascontiguousarray(t[0, 0].numpy().transpose(2, 1, 0))
            return ants.from_numpy(
                arr_xyz,
                origin=domain.origin,
                spacing=domain.spacing,
                direction=np.asarray(domain.direction, dtype=np.float64),
            )

        seg_i, gm_i, wm_i = to_ants(seg), to_ants(gm_p), to_ants(wm_p)
        monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "1")
        kk_ref = kelly_kapowski(seg_i, gm_i, wm_i, iterations=3, integration_points=2, device="cpu").numpy().ravel()

        monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "0")
        _install_cpu_cuda_shim_dispatch(monkeypatch, compiled_cuda_shim)
        kk_fus = kelly_kapowski(seg_i, gm_i, wm_i, iterations=3, integration_points=2, device="cpu").numpy().ravel()

        kk_corr = float(np.corrcoef(kk_ref, kk_fus)[0, 1])
        kk_mae = float(np.mean(np.abs(kk_ref - kk_fus)))
        assert kk_corr > 0.99999
        assert kk_mae < 1e-4


def test_in_memory_transforms_and_fast_nifti_write_parity(tmp_path):
    rng = np.random.RandomState(777)
    zz, yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, 20, dtype=np.float32),
        np.linspace(-1.0, 1.0, 22, dtype=np.float32),
        np.linspace(-1.0, 1.0, 24, dtype=np.float32),
        indexing="ij",
    )
    fixed_arr = np.exp(-2.0 * (xx**2 + yy**2 + zz**2)).transpose(2, 1, 0).copy()
    moving_arr = np.exp(-2.0 * ((xx - 0.12) ** 2 + (yy + 0.08) ** 2 + zz**2)).transpose(2, 1, 0).copy()

    th = 0.21
    direction = np.array(
        [[math.cos(th), -math.sin(th), 0.0], [math.sin(th), math.cos(th), 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    fixed = ants.from_numpy(fixed_arr, origin=(-10.0, 12.0, -8.0), spacing=(1.1, 0.95, 1.2), direction=direction)
    moving = ants.from_numpy(moving_arr, origin=(-10.0, 12.0, -8.0), spacing=(1.1, 0.95, 1.2), direction=direction)

    reg_disk = greedy_registration(
        fixed, moving, reg_iterations=[6, 4], initial_transform=False,
        return_inverse=True, in_memory_transforms=False, device="cpu",
    )
    reg_mem = greedy_registration(
        fixed, moving, reg_iterations=[6, 4], initial_transform=False,
        return_inverse=True, in_memory_transforms=True, device="cpu",
    )

    assert isinstance(reg_disk["fwdtransforms"][0], str) and os.path.exists(reg_disk["fwdtransforms"][0])
    assert isinstance(reg_mem["fwdtransforms"][0], ants.ANTsImage)
    assert isinstance(reg_mem["invtransforms"][0], ants.ANTsImage)

    assert float(np.max(np.abs(reg_mem["warpedmovout"].numpy() - reg_disk["warpedmovout"].numpy()))) < 1e-4
    assert float(np.max(np.abs(reg_mem["warpedfixout"].numpy() - reg_disk["warpedfixout"].numpy()))) < 1e-4

    # Verify batch_apply_transforms_channels & apply_transforms_single (linear, nearestNeighbor, genericLabel)
    channels = rng.uniform(0.0, 1.0, size=(5, *moving.shape)).astype(np.float32)
    tx_aff = ants.new_ants_transform(precision="float", dimension=3, transform_type="AffineTransform")
    tx_aff.set_parameters(np.concatenate([(np.eye(3) + 0.02 * rng.randn(3, 3)).ravel(), [0.4, -0.3, 0.2]]))
    tx_aff.set_fixed_parameters([0.5, -0.5, 0.25])
    aff_path = str(tmp_path / "aff.mat")
    ants.write_transform(tx_aff, aff_path)

    b_disk = batch_apply_transforms_channels(
        fixed, moving, channels, [aff_path, reg_disk["invtransforms"][0]], device="cpu"
    )
    b_mem = batch_apply_transforms_channels(
        fixed, moving, channels, [aff_path, reg_mem["invtransforms"][0]], device="cpu"
    )
    np.testing.assert_allclose(b_mem, b_disk, atol=1e-5, rtol=1e-5)

    # Default whichtoinvert=[True, False] resolution when [aff_path, inv_warp_ants_image] is passed
    b_disk_def = batch_apply_transforms_channels(
        fixed, moving, channels, [aff_path, reg_disk["invtransforms"][0]], whichtoinvert=None, device="cpu"
    )
    b_mem_def = batch_apply_transforms_channels(
        fixed, moving, channels, [aff_path, reg_mem["invtransforms"][0]], whichtoinvert=None, device="cpu"
    )
    np.testing.assert_allclose(b_mem_def, b_disk_def, atol=1e-5, rtol=1e-5)

    label_arr = rng.choice([0, 3, 4, 10, 19, 32], size=moving.shape).astype(np.float32)
    label_img = ants.from_numpy(label_arr, origin=moving.origin, spacing=moving.spacing, direction=moving.direction)
    for interp in ("nearestNeighbor", "genericLabel"):
        ref_lbl = ants.apply_transforms(
            fixed=fixed,
            moving=label_img,
            transformlist=[aff_path, reg_disk["invtransforms"][0]],
            whichtoinvert=[True, False],
            interpolator=interp,
            singleprecision=True,
        ).numpy()
        mem_lbl = apply_transforms_single(
            fixed=fixed,
            moving=label_img,
            transformlist=[aff_path, reg_mem["invtransforms"][0]],
            whichtoinvert=[True, False],
            interpolator=interp,
            device="cpu",
        ).numpy()
        assert float(np.mean(ref_lbl == mem_lbl)) > 0.999, f"{interp} mismatch"

    # Verify run_registration(..., write_transforms_to_disk=False) alias & fast_write_nifti_gz roundtrip
    reg_alias = run_registration(
        fixed, moving, "SyN", backend="antstorch", device="cpu", write_transforms_to_disk=False
    )
    assert isinstance(reg_alias["fwdtransforms"][0], ants.ANTsImage)
    assert isinstance(reg_alias["invtransforms"][1], ants.ANTsImage)

    gz_out = str(tmp_path / "fast_warp.nii.gz")
    fast_write_nifti_gz(reg_mem["fwdtransforms"][0], gz_out)
    reloaded = ants.image_read(gz_out)
    np.testing.assert_array_equal(reloaded.numpy(), reg_mem["fwdtransforms"][0].numpy())


def test_cit168_in_memory_vs_return_transforms_parity(monkeypatch):
    from importlib import import_module
    import torch.nn as nn
    import antstorch
    import antstorch.utilities as u_pkg
    from antstorch.utilities import _cache

    rng = np.random.RandomState(321)
    tpl_s = ants.from_numpy(
        rng.uniform(0.1, 1.0, size=(20, 20, 16)).astype(np.float32),
        origin=(-20.0, -20.0, -16.0),
        spacing=(2.0, 2.0, 2.0),
    )
    tpl_l = ants.from_numpy(
        rng.uniform(0.1, 1.0, size=(168, 168, 120)).astype(np.float32),
        origin=(-21.0, -21.0, -15.0),
        spacing=(0.25, 0.25, 0.25),
    )
    seg_arr = np.zeros((20, 20, 16), dtype=np.float32)
    seg_arr[6:14, 6:14, 4:12] = 3.0   # unmodeled NAC_Left label filled via genericLabel
    seg_arr[8:12, 8:12, 6:10] = 7.0   # modeled label
    tpl_seg = ants.from_numpy(seg_arr, origin=(-20.0, -20.0, -16.0), spacing=(2.0, 2.0, 2.0))

    t1 = ants.from_numpy(
        rng.uniform(10.0, 100.0, size=(20, 20, 16)).astype(np.float32),
        origin=(-20.0, -20.0, -16.0),
        spacing=(2.0, 2.0, 2.0),
    )
    bmask = ants.from_numpy(
        np.ones(t1.shape, dtype=np.float32),
        origin=t1.origin,
        spacing=t1.spacing,
    )

    class _DummyCIT(nn.Module):
        def __init__(self, seed: int):
            super().__init__()
            self.seed = seed

        def forward(self, x):
            g = torch.Generator().manual_seed(self.seed)
            n, _, dx, dy, dz = x.shape
            out1 = torch.softmax(torch.randn((n, 9, dx, dy, dz), generator=g), dim=1)
            out0 = torch.full((n, 1, dx, dy, dz), 0.8, dtype=torch.float32)
            return out1, out0

    gpn_mod = import_module("antstorch.utilities.get_pretrained_network")
    monkeypatch.setattr(gpn_mod, "get_pretrained_network", lambda name: "dummy.pt")
    monkeypatch.setattr(u_pkg, "get_pretrained_network", lambda name: "dummy.pt")

    seen_in_mem = []
    real_greedy = greedy_registration

    def fast_greedy(fx, mv, **kw):
        seen_in_mem.append(bool(kw.get("in_memory_transforms", False)))
        kw["reg_iterations"] = [3, 2]
        kw["initial_transform"] = None
        return real_greedy(fx, mv, **kw)

    monkeypatch.setattr(import_module("antstorch.greedy"), "greedy_registration", fast_greedy)

    _cache.clear_utility_caches()
    try:
        _cache._DATA_CACHE[("cit168_templates_v1",)] = (tpl_s, tpl_l, tpl_seg)
        _cache._MODEL_CACHE[("cit168_net", True, "cpu")] = _DummyCIT(11)
        _cache._MODEL_CACHE[("cit168_net", False, "cpu")] = _DummyCIT(22)

        seg_mem = antstorch.cit168_labeling(
            t1, brain_mask=bmask, do_preprocessing=False, return_transforms=False, device="cpu"
        )
        res_disk = antstorch.cit168_labeling(
            t1, brain_mask=bmask, do_preprocessing=False, return_transforms=True, device="cpu"
        )
        assert seen_in_mem == [True, False]
        assert isinstance(res_disk["template_transforms"]["fwdtransforms"][0], str)
        assert os.path.exists(res_disk["template_transforms"]["fwdtransforms"][0])
        agree = float(np.mean(seg_mem.numpy() == res_disk["segmentation_image"].numpy()))
        assert agree > 0.999, f"Expected >0.999 agreement, got {agree}"
    finally:
        _cache.clear_utility_caches()


def test_cerebellum_morphology_in_memory_transforms_pipeline(tmp_path, monkeypatch):
    from importlib import import_module
    import torch.nn as nn
    import antstorch
    from antstorch.utilities import _cache

    rng = np.random.RandomState(555)
    tpl = ants.from_numpy(
        rng.uniform(0.1, 1.0, size=(18, 18, 18)).astype(np.float32),
        origin=(-18.0, -18.0, -18.0),
        spacing=(2.0, 2.0, 2.0),
    )
    cer_tpl = ants.from_numpy(
        rng.uniform(0.1, 1.0, size=(20, 16, 16)).astype(np.float32),
        origin=(-20.0, -16.0, -16.0),
        spacing=(2.0, 2.0, 2.0),
    )
    tx_id = ants.new_ants_transform(precision="float", dimension=3, transform_type="AffineTransform")
    tx_id.set_parameters(np.concatenate([np.eye(3).ravel(), np.zeros(3)]))
    tx_id.set_fixed_parameters(np.zeros(3))
    cer_xfrm = str(tmp_path / "cer_x_tpl.mat")
    ants.write_transform(tx_id, cer_xfrm)

    image_size = (240, 144, 144)
    cropped_tpl_np = np.full(image_size, 0.5, dtype=np.float32)
    zero_prior = np.zeros(image_size, dtype=np.float32)
    cropped_priors_np = [zero_prior for _ in range(28)]
    dst_sl = (slice(0, 20), slice(0, 16), slice(0, 16))
    src_sl = (slice(0, 20), slice(0, 16), slice(0, 16))

    class _DummyCereb(nn.Module):
        def __init__(self, n_out: int):
            super().__init__()
            self.n_out = n_out

        def forward(self, x):
            n, _, dx, dy, dz = x.shape
            out = torch.full((n, self.n_out, dx, dy, dz), 0.1 / max(1, self.n_out - 1), dtype=torch.float32)
            out[:, 1] = 0.85
            return out

    gpn_mod = import_module("antstorch.utilities.get_pretrained_network")
    monkeypatch.setattr(gpn_mod, "get_pretrained_network", lambda name: "dummy.pt")

    seen_in_mem = []
    real_greedy = greedy_registration

    def fast_greedy(fx, mv, **kw):
        seen_in_mem.append(bool(kw.get("in_memory_transforms", False)))
        kw["reg_iterations"] = [3, 2]
        kw["initial_transform"] = cer_xfrm
        return real_greedy(fx, mv, **kw)

    monkeypatch.setattr(import_module("antstorch.greedy"), "greedy_registration", fast_greedy)

    t1 = ants.from_numpy(
        rng.uniform(10.0, 100.0, size=(18, 18, 18)).astype(np.float32),
        origin=(-18.0, -18.0, -18.0),
        spacing=(2.0, 2.0, 2.0),
    )
    bmask = ants.from_numpy(np.ones(t1.shape, dtype=np.float32), origin=t1.origin, spacing=t1.spacing)

    _cache.clear_utility_caches()
    try:
        _cache._DATA_CACHE[("cerebellum_morphology_maget_static_v2", image_size)] = (
            tpl, tpl, cer_tpl, cer_xfrm, cropped_tpl_np, cropped_priors_np, dst_sl, src_sl
        )
        _cache._MODEL_CACHE[("cerebellum_morphology", "cerebellumWhole_pytorch", "cpu")] = _DummyCereb(2)
        _cache._MODEL_CACHE[("cerebellum_morphology", "cerebellumTissue_pytorch", "cpu")] = _DummyCereb(4)
        _cache._MODEL_CACHE[("cerebellum_morphology", "cerebellumLabels_pytorch", "cpu")] = _DummyCereb(25)

        out = antstorch.cerebellum_morphology(
            t1, brain_mask=bmask, do_preprocessing=False, compute_thickness_image=False, device="cpu"
        )
        assert seen_in_mem == [True]
        assert out["parcellation_segmentation_image"].shape == t1.shape
        assert out["tissue_segmentation_image"].shape == t1.shape
        assert len(out["tissue_probability_images"]) == 4
        assert len(out["parcellation_probability_images"]) == 25
    finally:
        _cache.clear_utility_caches()


def test_greedy_forwards_seed_and_cudnn_determinism(monkeypatch):
    import antstorch.greedy as gmod

    seen_seeds = []
    real_ra = gmod.robust_affine

    def _spy_ra(*args, **kwargs):
        seen_seeds.append(kwargs.get("seed"))
        return real_ra(*args, **kwargs)

    monkeypatch.setattr(gmod, "robust_affine", _spy_ra)
    rng = np.random.default_rng(5)
    fi = ants.from_numpy(rng.uniform(0.0, 1.0, size=(20, 20, 20)).astype(np.float32), spacing=(2.0, 2.0, 2.0))
    mi = ants.from_numpy(rng.uniform(0.0, 1.0, size=(20, 20, 20)).astype(np.float32), spacing=(2.0, 2.0, 2.0))

    r1 = gmod.greedy(fi, mi, reg_iterations=(4, 2), seed=777, device="cpu", in_memory_transforms=True)
    r2 = gmod.greedy(fi, mi, reg_iterations=(4, 2), seed=777, device="cpu", in_memory_transforms=True)
    assert seen_seeds == [777, 777]
    assert np.max(np.abs(r1["warpedmovout"].numpy() - r2["warpedmovout"].numpy())) == 0.0
    if hasattr(torch.backends, "cudnn"):
        assert torch.backends.cudnn.benchmark is False
        assert torch.backends.cudnn.deterministic is True


@pytest.mark.parametrize("oblique", [False, True])
@pytest.mark.parametrize("crop_foreground", [True, False])
def test_native_cpu_cpp_extension_oblique_anisotropic_kelly_kapowski_parity(
    monkeypatch, oblique, crop_foreground
):
    """Verify native multithreaded ATen C++ CPU kernels match unfused PyTorch reference on 3-D DiReCT."""
    monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "0")
    cpu_ext = _kernels._get_cpu_extension()
    assert cpu_ext is not None, "Expected native CPU C++ DiReCT extension to compile and load"

    probe = torch.zeros((1, 1, 8, 9, 10), dtype=torch.float32, device="cpu")
    assert _kernels._can_use_3d_f32_kernel(probe) is True

    # 1. Separable 3-D Gaussian channel-first & channel-last parity (< 1e-6)
    g = torch.Generator().manual_seed(4242 + int(oblique))
    cf = torch.randn((1, 3, 13, 15, 17), generator=g, dtype=torch.float32)
    cl = cf.movedim(1, -1).contiguous()
    spacing = (0.75, 1.05, 1.35)

    monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "1")
    ref_cl = separable_gaussian_filter(cl, sigma=1.15, spacing=spacing, sigma_mode="physical", maximum_error=0.005)
    ref_cf = ref_cl.movedim(-1, 1).contiguous()

    monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "0")
    got_cf = _kernels.fused_separable_gaussian_cf_3d(
        cf, sigma=1.15, spacing=spacing, sigma_mode="physical", maximum_error=0.005
    )
    got_cl = _kernels.fused_separable_gaussian_cl_3d(
        cl, sigma=1.15, spacing=spacing, sigma_mode="physical", maximum_error=0.005
    )
    assert got_cf is not None and got_cl is not None
    assert float((got_cf - ref_cf).abs().max().item()) < 1e-6
    assert float((got_cl - ref_cl).abs().max().item()) < 1e-6

    # 2. Multi-iteration C++ fixed-point inversion parity & lazy base_grid check
    domain = _make_domain(oblique=oblique, size=(32, 34, 36))
    nz, ny, nx = domain.torch_size
    field = (gaussian_scalar_fast(torch.randn((1, 3, nz, ny, nx), generator=g), sigma=1.3) * 0.45).contiguous()
    v_init = (gaussian_scalar_fast(torch.randn((1, 3, nz, ny, nx), generator=g), sigma=1.3) * 0.25).contiguous()

    monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "1")
    ctx_ref = _DirectGridContext(domain, torch.float32, torch.device("cpu"))
    v_ref = _invert_with_ctx(field, v_init, ctx_ref, iterations=12)
    assert ctx_ref._base_grid is not None

    monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "0")
    ctx_cpu = _DirectGridContext(domain, torch.float32, torch.device("cpu"))
    v_cpu = _invert_with_ctx(field, v_init, ctx_cpu, iterations=12)
    assert ctx_cpu._base_grid is None, "Native CPU fused path must skip base_grid allocation"
    assert float((v_cpu - v_ref).abs().max().item()) < 1e-5

    # 3. End-to-end oblique anisotropic 3-D kelly_kapowski parity (r > 0.99999, MAE < 1e-4)
    zz, yy, xx = np.meshgrid(
        np.arange(nz, dtype=np.float32) - (nz - 1) * 0.5,
        np.arange(ny, dtype=np.float32) - (ny - 1) * 0.5,
        np.arange(nx, dtype=np.float32) - (nx - 1) * 0.5,
        indexing="ij",
    )
    rad = np.sqrt((xx * 0.85) ** 2 + (yy * 1.05) ** 2 + (zz * 1.15) ** 2)
    wm_zyx = rad < 3.2
    gm_zyx = (rad >= 3.2) & (rad < 5.8)
    seg_zyx = np.zeros((nz, ny, nx), dtype=np.float32)
    seg_zyx[gm_zyx] = 2.0
    seg_zyx[wm_zyx] = 3.0
    gm_prob_zyx = gm_zyx.astype(np.float32) * 0.9
    wm_prob_zyx = wm_zyx.astype(np.float32) * 0.9

    def make_ants_img(arr_zyx: np.ndarray) -> ants.ANTsImage:
        return ants.from_numpy(
            np.ascontiguousarray(arr_zyx.transpose(2, 1, 0)),
            origin=domain.origin,
            spacing=domain.spacing,
            direction=np.asarray(domain.direction, dtype=np.float64),
        )

    seg_img = make_ants_img(seg_zyx)
    gm_img = make_ants_img(gm_prob_zyx)
    wm_img = make_ants_img(wm_prob_zyx)

    monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "1")
    kk_unfused = kelly_kapowski(
        seg_img,
        gm_img,
        wm_img,
        iterations=6,
        integration_points=4,
        thickness_prior=6.0,
        crop_foreground=crop_foreground,
        device="cpu",
    ).numpy().ravel()
    assert int(np.count_nonzero(kk_unfused)) > 0

    monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "0")
    kk_fused = kelly_kapowski(
        seg_img,
        gm_img,
        wm_img,
        iterations=6,
        integration_points=4,
        thickness_prior=6.0,
        crop_foreground=crop_foreground,
        device="cpu",
    ).numpy().ravel()

    corr = float(np.corrcoef(kk_unfused, kk_fused)[0, 1])
    mean_abs_diff = float(np.mean(np.abs(kk_unfused - kk_fused)))
    max_abs_diff = float(np.max(np.abs(kk_unfused - kk_fused)))
    assert corr > 0.99999, f"Expected r > 0.99999, got {corr}"
    assert mean_abs_diff < 1e-4, f"Expected mean_abs_diff < 1e-4, got {mean_abs_diff}"
    assert max_abs_diff < 1e-4, f"Expected max_abs_diff < 1e-4, got {max_abs_diff}"


def test_native_cpu_cpp_extension_thread_determinism_and_unavailable_fallback(monkeypatch):
    """Verify bit-identical single- vs multi-thread CPU execution and clean fallback if unavailable."""
    monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "0")
    assert _kernels._get_cpu_extension() is not None

    domain = _make_domain(oblique=True, size=(14, 15, 16))
    nz, ny, nx = domain.torch_size
    zz, yy, xx = torch.meshgrid(
        torch.arange(nz, dtype=torch.float32) - (nz - 1) * 0.5,
        torch.arange(ny, dtype=torch.float32) - (ny - 1) * 0.5,
        torch.arange(nx, dtype=torch.float32) - (nx - 1) * 0.5,
        indexing="ij",
    )
    rad = torch.sqrt(xx**2 + yy**2 + zz**2)
    wm = rad < 2.6
    gm = (rad >= 2.6) & (rad < 4.8)
    seg = torch.zeros((1, 1, nz, ny, nx), dtype=torch.float32)
    seg[0, 0][gm] = 2.0
    seg[0, 0][wm] = 3.0
    gm_p = (gm.float() * 0.9)[None, None].contiguous()
    wm_p = (wm.float() * 0.9)[None, None].contiguous()

    prev_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        res_1 = direct_cortical_thickness(
            seg, gm_p, wm_p, domain, iterations=4, integration_points=3, inverse_iterations=6
        ).thickness
        torch.set_num_threads(max(2, prev_threads))
        res_mt = direct_cortical_thickness(
            seg, gm_p, wm_p, domain, iterations=4, integration_points=3, inverse_iterations=6
        ).thickness
    finally:
        torch.set_num_threads(prev_threads)

    assert float((res_1 - res_mt).abs().max().item()) == 0.0

    # Clean fallback when C++ extension is unavailable on host
    monkeypatch.setattr(_kernels, "_get_cpu_extension", lambda: None)
    assert _kernels._can_use_3d_f32_kernel(seg) is False
    res_fb = direct_cortical_thickness(
        seg, gm_p, wm_p, domain, iterations=4, integration_points=3, inverse_iterations=6
    ).thickness
    fb_corr = float(np.corrcoef(res_mt.numpy().ravel(), res_fb.numpy().ravel())[0, 1])
    assert fb_corr > 0.99999


def test_aot_extension_instant_load_and_kelly_kapowski_batch_zero_crosstalk(monkeypatch):
    """Verify antstorch._C loads in <10 ms and kelly_kapowski_batch has <1e-6 zero crosstalk across 1.5..5.0 mm."""
    import time
    import antstorch
    from antstorch.direct import kelly_kapowski_batch

    t0 = time.perf_counter()
    import antstorch._C as aot_c

    load_ms = (time.perf_counter() - t0) * 1e3
    assert aot_c is not None
    assert load_ms < 10.0, f"Expected pre-compiled antstorch._C import < 10 ms, got {load_ms:.3f} ms"
    assert _kernels._get_cpu_extension() is aot_c

    def _make_sheet_triple(
        shape_xyz: tuple[int, int, int],
        spacing: tuple[float, float, float],
        gm_thickness_mm: float,
        oblique: bool,
        seed: int,
    ):
        rng = np.random.default_rng(seed)
        nx_i, ny_i, nz_i = shape_xyz
        xx = (np.arange(nx_i, dtype=np.float32) * float(spacing[0]))[:, None, None]
        wm_hi = 6.0 * float(spacing[0])
        gm_hi = wm_hi + float(gm_thickness_mm)

        seg_arr = np.zeros(shape_xyz, dtype=np.float32)
        in_y = slice(4, ny_i - 4)
        in_z = slice(4, nz_i - 4)
        wm_m = (xx >= 3.0 * float(spacing[0])) & (xx < wm_hi)
        gm_m = (xx >= wm_hi) & (xx < gm_hi)
        seg_sub = np.zeros_like(seg_arr)
        seg_sub[np.broadcast_to(wm_m, shape_xyz)] = 3.0
        seg_sub[np.broadcast_to(gm_m, shape_xyz)] = 2.0
        seg_arr[:, in_y, in_z] = seg_sub[:, in_y, in_z]

        jitter = rng.uniform(-0.02, 0.02, size=shape_xyz).astype(np.float32)
        gm_arr = np.clip((seg_arr == 2.0).astype(np.float32) * 0.92 + jitter * (seg_arr > 0), 0.0, 1.0)
        wm_arr = np.clip((seg_arr == 3.0).astype(np.float32) * 0.92 - jitter * (seg_arr > 0), 0.0, 1.0)

        dom = _make_domain(oblique=oblique, size=shape_xyz)
        dir_np = np.asarray(dom.direction, dtype=np.float64)
        origin = (-15.0 + seed, 10.0 - seed, 4.0)
        return (
            ants.from_numpy(seg_arr, origin=origin, spacing=spacing, direction=dir_np),
            ants.from_numpy(gm_arr, origin=origin, spacing=spacing, direction=dir_np),
            ants.from_numpy(wm_arr, origin=origin, spacing=spacing, direction=dir_np),
        )

    # Item 0: thin 1.5 mm cortical sheet (tight crop inside padded 40x24x24 box, oblique)
    item0 = _make_sheet_triple((40, 24, 24), (0.75, 0.85, 0.90), gm_thickness_mm=1.5, oblique=True, seed=1)
    # Item 1: thick 4.5 mm sheet (different domain dimensions & isotropic 1.0 mm spacing)
    item1 = _make_sheet_triple((26, 20, 22), (1.0, 1.0, 1.0), gm_thickness_mm=4.5, oblique=False, seed=2)
    # Item 2: very thick 5.0 mm sheet (anisotropic spacing, oblique)
    item2 = _make_sheet_triple((28, 22, 20), (1.05, 0.95, 1.15), gm_thickness_mm=5.0, oblique=True, seed=3)

    monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "0")
    kw = dict(
        iterations=45,
        gradient_step=0.05,
        integration_points=10,
        thickness_prior=8.0,
        crop_foreground=True,
        device="cpu",
    )

    solo = [kelly_kapowski(*it, **kw).numpy() for it in (item0, item1, item2)]

    prev_t = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        batched_t1 = [im.numpy() for im in kelly_kapowski_batch([item0, item1, item2], **kw)]
        torch.set_num_threads(4)
        batched_t4 = [im.numpy() for im in kelly_kapowski_batch([item0, item1, item2], **kw)]
    finally:
        torch.set_num_threads(prev_t)

    # Verify thin vs thick physiological separation AND strict < 1e-6 zero-crosstalk parity + 0.0 thread variance
    mean_th0 = float(batched_t4[0][item0[0].numpy() == 2.0].mean())
    mean_th2 = float(batched_t4[2][item2[0].numpy() == 2.0].mean())
    assert mean_th2 > mean_th0 + 1.5

    for idx in range(3):
        assert float(np.max(np.abs(batched_t1[idx] - batched_t4[idx]))) == 0.0
        max_diff = float(np.max(np.abs(batched_t4[idx] - solo[idx])))
        corr = float(np.corrcoef(batched_t4[idx].ravel(), solo[idx].ravel())[0, 1])
        assert max_diff < 1e-6, f"Item {idx} max_abs_diff={max_diff} >= 1e-6"
        assert corr > 0.999999, f"Item {idx} r={corr} <= 0.999999"
    _ = antstorch






