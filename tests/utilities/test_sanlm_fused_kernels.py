"""Dual-backend (CUDA NVRTC host-compiled C++ twin + live MPS) tests for 3-D SANLM kernels."""

from __future__ import annotations

import ctypes
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import ants
import numpy as np
import pytest
import torch

from antstorch.utilities import _sanlm_kernels as SK
from antstorch.utilities.denoise_image import _run_denoise_spatial_batch, denoise_image

_CUDA_HOST_SHIM_HEADER = r"""
#include <cmath>
#include <cstdint>
#include <cstring>

struct dim3 {
    int x;
    int y;
    int z;
};

static thread_local dim3 gridDim = {1, 1, 1};
static thread_local dim3 blockIdx = {0, 0, 0};
static thread_local dim3 blockDim = {256, 1, 1};
static thread_local dim3 threadIdx = {0, 0, 0};

using std::expf;
using std::isfinite;

#define __global__
#define __device__
#define __forceinline__ inline
#define __restrict__
"""


def _parse_cuda_kernels(src: str) -> dict[str, list[tuple[str, str]]]:
    pat = re.compile(r'extern\s+"C"\s+__global__\s+void\s+(\w+)\s*\((.*?)\)\s*\{', re.DOTALL)
    out: dict[str, list[tuple[str, str]]] = {}
    for m in pat.finditer(src):
        name = m.group(1)
        params_raw = m.group(2)
        params: list[tuple[str, str]] = []
        for p in params_raw.split(","):
            p = p.strip()
            if not p:
                continue
            p_clean = p.replace("__restrict__", "").strip()
            toks = p_clean.split()
            pname = toks[-1]
            ptype = " ".join(toks[:-1])
            params.append((ptype, pname))
        out[name] = params
    return out


def _ctypes_for_param(ptype: str):
    if "*" in ptype:
        return ctypes.c_void_p
    t = ptype.replace("const", "").strip()
    if t == "double":
        return ctypes.c_double
    if t == "float":
        return ctypes.c_float
    if t in ("int", "int32_t"):
        return ctypes.c_int32
    if t in ("long long", "int64_t"):
        return ctypes.c_int64
    raise TypeError(f"Unsupported CUDA host shim param type: {ptype!r}")


def _make_host_cuda_compiler():
    cxx = shutil.which("clang++") or shutil.which("g++")
    if cxx is None:
        pytest.skip("C++ compiler unavailable for CUDA host twin compilation")
    tmpdir = Path(tempfile.mkdtemp(prefix="antstorch_sanlm_twin_"))
    lib_cache: dict[int, tuple[ctypes.CDLL, dict[str, list[tuple[str, str]]]]] = {}

    def _compile(src: str, kernel_name: str):
        key = hash(src)
        if key not in lib_cache:
            kmap = _parse_cuda_kernels(src)
            wrappers = ['extern "C" {']
            for kname, params in kmap.items():
                decl_args = ", ".join(f"{pt} {pn}" for pt, pn in params)
                call_args = ", ".join(pn for _, pn in params)
                prefix = "int gx, int gy, int gz, int bx, int by, int bz"
                full_decl = f"{prefix}, {decl_args}" if decl_args else prefix
                wrappers.append(
                    f"""
void host_{kname}({full_decl}) {{
    gridDim = {{gx, gy, gz}};
    blockDim = {{bx, by, bz}};
    for (int bz_i = 0; bz_i < gz; ++bz_i)
      for (int by_i = 0; by_i < gy; ++by_i)
        for (int bx_i = 0; bx_i < gx; ++bx_i) {{
            blockIdx = {{bx_i, by_i, bz_i}};
            for (int tz_i = 0; tz_i < bz; ++tz_i)
              for (int ty_i = 0; ty_i < by; ++ty_i)
                for (int tx_i = 0; tx_i < bx; ++tx_i) {{
                    threadIdx = {{tx_i, ty_i, tz_i}};
                    {kname}({call_args});
                }}
        }}
}}
"""
                )
            wrappers.append("} // extern C")
            cu_cpp = tmpdir / f"kern_{len(lib_cache)}.cpp"
            so_path = tmpdir / f"kern_{len(lib_cache)}.so"
            cu_cpp.write_text(_CUDA_HOST_SHIM_HEADER + "\n" + src + "\n" + "\n".join(wrappers))
            subprocess.run(
                [cxx, "-std=c++17", "-O2", "-shared", "-fPIC", str(cu_cpp), "-o", str(so_path)],
                check=True,
                capture_output=True,
                text=True,
            )
            lib = ctypes.CDLL(str(so_path))
            for kname, params in kmap.items():
                fn = getattr(lib, f"host_{kname}")
                fn.argtypes = [ctypes.c_int32] * 6 + [_ctypes_for_param(pt) for pt, _ in params]
                fn.restype = None
            lib_cache[key] = (lib, kmap)

        lib, kmap = lib_cache[key]
        params = kmap[kernel_name]
        cfn = getattr(lib, f"host_{kernel_name}")

        def _launch(*, grid=(1, 1, 1), block=(256, 1, 1), args=()):
            conv_args = []
            for (pt, _), a in zip(params, args):
                if isinstance(a, torch.Tensor):
                    conv_args.append(ctypes.c_void_p(a.data_ptr()))
                elif isinstance(a, (float, np.floating)):
                    conv_args.append(ctypes.c_double(float(a)))
                else:
                    conv_args.append(ctypes.c_int32(int(a)))
            cfn(int(grid[0]), int(grid[1]), int(grid[2]), int(block[0]), int(block[1]), int(block[2]), *conv_args)

        return _launch

    return _compile


@pytest.mark.parametrize("noise_model", ["Gaussian", "Rician"])
@pytest.mark.parametrize("r", [1, 2])
@pytest.mark.parametrize("use_mask", [False, True])
def test_sanlm_3d_cuda_mps_twin_parity(monkeypatch, noise_model: str, r: int, use_mask: bool):
    """Fused 3-D SANLM kernels (CUDA C++ host twin & live MPS) match PyTorch reference within 1e-4."""
    rng = np.random.default_rng(100 + r * 10 + int(use_mask) + int(noise_model == "Rician"))
    shape = (2, 1, 14, 18, 16)
    base = np.linspace(15.0, 110.0, int(np.prod(shape)), dtype=np.float32).reshape(shape)
    vol_np = np.clip(base + rng.normal(0.0, 8.0, size=shape).astype(np.float32), 0.0, None)
    # Force an edge zero patch inside FOV to exercise c_valid / min_dist=+inf boundary branch
    vol_np[:, :, :2, :2, :2] = 0.0
    spacing = (1.2, 1.5, 2.0)

    mask_np = None
    if use_mask:
        mask_np = np.ones(shape, dtype=np.float32)
        mask_np[:, :, :, :3, :] = 0.0
        mask_t_cpu = torch.from_numpy(mask_np)
    else:
        mask_t_cpu = None

    vol_cpu = torch.from_numpy(vol_np.copy())

    # Reference pure-PyTorch CPU pass with custom kernels explicitly disabled
    with monkeypatch.context() as mp:
        mp.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "1")
        ref_cpu = _run_denoise_spatial_batch(
            vol_cpu,
            mask_t_cpu,
            p_rad=(1, 1, 1),
            r_rad=(r, r, r),
            noise_model=noise_model,
            spacing=spacing,
        )

    # 1. Host-compiled CUDA C++ twin verification
    with monkeypatch.context() as mp:
        mp.delenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", raising=False)
        mp.setattr(SK, "_CUDA_CACHE", {})
        mp.setattr(SK, "has_mps_shader_backend", lambda dev: False)
        mp.setattr(SK, "has_cuda_nvrtc_backend", lambda dev: SK.custom_kernels_enabled())
        mp.setattr(torch.cuda, "_compile_kernel", _make_host_cuda_compiler(), raising=False)

        cuda1 = _run_denoise_spatial_batch(
            vol_cpu,
            mask_t_cpu,
            p_rad=(1, 1, 1),
            r_rad=(r, r, r),
            noise_model=noise_model,
            spacing=spacing,
        )
        cuda2 = _run_denoise_spatial_batch(
            vol_cpu,
            mask_t_cpu,
            p_rad=(1, 1, 1),
            r_rad=(r, r, r),
            noise_model=noise_model,
            spacing=spacing,
        )
        assert (0, "sanlm_min_dist_3d") in SK._CUDA_CACHE
        assert (0, "sanlm_center_est_slab_3d") in SK._CUDA_CACHE
        assert (0, "sanlm_gather_output_slab_3d") in SK._CUDA_CACHE
        assert torch.equal(cuda1, cuda2)
        assert float((cuda1 - ref_cpu).abs().max().item()) < 1e-4

    # 2. Live Metal MPS parity & determinism
    if torch.backends.mps.is_available():
        vol_mps = vol_cpu.to("mps")
        mask_mps = mask_t_cpu.to("mps") if mask_t_cpu is not None else None
        mps1 = _run_denoise_spatial_batch(
            vol_mps,
            mask_mps,
            p_rad=(1, 1, 1),
            r_rad=(r, r, r),
            noise_model=noise_model,
            spacing=spacing,
        ).cpu()
        mps2 = _run_denoise_spatial_batch(
            vol_mps,
            mask_mps,
            p_rad=(1, 1, 1),
            r_rad=(r, r, r),
            noise_model=noise_model,
            spacing=spacing,
        ).cpu()
        assert torch.equal(mps1, mps2)
        assert float((mps1 - ref_cpu).abs().max().item()) < 1e-4


def test_denoise_4d_ants_image_zero_copy_oblique_parity(monkeypatch):
    """4-D ANTsImage zero-copy view().T path preserves oblique headers & matches reference denoiser."""
    rng = np.random.default_rng(4242)
    shape4 = (14, 16, 12, 5)
    vol4 = np.clip(50.0 + rng.normal(0.0, 6.0, size=shape4).astype(np.float32), 0.0, None)
    theta = 0.23
    dir4 = np.eye(4, dtype=np.float64)
    dir4[:3, :3] = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.05],
            [np.sin(theta), np.cos(theta), -0.04],
            [-0.04, 0.06, 0.99],
        ],
        dtype=np.float64,
    )
    q3, _ = np.linalg.qr(dir4[:3, :3])
    dir4[:3, :3] = q3
    origin4 = (-11.0, 7.5, -4.0, 0.0)
    spacing4 = (1.5, 2.0, 2.5, 1.0)
    img4 = ants.from_numpy(vol4, origin=origin4, spacing=spacing4, direction=dir4)

    mask3_arr = np.ones(shape4[:3], dtype=np.float32)
    mask3_arr[:2, :, :] = 0.0
    mask3 = ants.from_numpy(mask3_arr, origin=origin4[:3], spacing=spacing4[:3], direction=dir4[:3, :3])

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    with monkeypatch.context() as mp:
        mp.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "1")
        ref_out = denoise_image(img4, mask=mask3, p=(1, 1, 1), r=(2, 1, 1), noise_model="Rician", device="cpu")

    fast_out = denoise_image(img4, mask=mask3, p=(1, 1, 1), r=(2, 1, 1), noise_model="Rician", device=dev)
    assert fast_out.shape == shape4
    assert np.allclose(fast_out.origin, img4.origin)
    assert np.allclose(fast_out.spacing, img4.spacing)
    assert np.allclose(fast_out.direction, img4.direction)
    max_diff = float(np.max(np.abs(fast_out.numpy() - ref_out.numpy())))
    assert max_diff < 1e-4


def test_aot_cephes_bessel_rel_err_and_3d_sanlm_zero_thread_variance(monkeypatch):
    """Verify float32 Cephes i0e/i1e rel_err < 1e-7 and AOT CPU 3D SANLM parity + 0.0 thread variance."""
    import math

    x_grid = torch.cat(
        [
            torch.linspace(0.0, 8.0, 2049, dtype=torch.float32),
            torch.logspace(math.log10(8.0), 3.0, 2048, dtype=torch.float32),
        ]
    )
    ref_i0_f64 = torch.special.i0e(x_grid.to(torch.float64))
    ref_i1_f64 = torch.special.i1e(x_grid.to(torch.float64))

    monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "0")
    got_i0 = SK.cephes_i0e(x_grid)
    got_i1 = SK.cephes_i1e(x_grid)

    rel_i0 = float(((got_i0.to(torch.float64) - ref_i0_f64).abs() / ref_i0_f64.clamp_min(1e-30)).max().item())
    rel_i1 = float(
        ((got_i1[1:].to(torch.float64) - ref_i1_f64[1:]).abs() / ref_i1_f64[1:].clamp_min(1e-30)).max().item()
    )
    assert float(got_i1[0].item()) == 0.0
    assert rel_i0 < 1e-7, f"Expected cephes_i0e rel_err < 1e-7, got {rel_i0}"
    assert rel_i1 < 1e-7, f"Expected cephes_i1e rel_err < 1e-7, got {rel_i1}"

    rng = np.random.default_rng(909)
    shape = (20, 22, 18)
    base = np.linspace(25.0, 120.0, int(np.prod(shape)), dtype=np.float32).reshape(shape)
    vol = np.clip(base + 7.5 * rng.normal(size=shape).astype(np.float32), 0.0, None)
    img = ants.from_numpy(vol, spacing=(0.9, 1.1, 1.3))

    for model in ("Gaussian", "Rician"):
        monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "1")
        ref = denoise_image(img, p=1, r=2, noise_model=model, device="cpu").numpy()

        monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "0")
        prev_t = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            out_t1 = denoise_image(img, p=1, r=2, noise_model=model, device="cpu").numpy()
            torch.set_num_threads(4)
            out_t4 = denoise_image(img, p=1, r=2, noise_model=model, device="cpu").numpy()
        finally:
            torch.set_num_threads(prev_t)

        assert float(np.max(np.abs(out_t1 - out_t4))) == 0.0
        assert float(np.max(np.abs(out_t4 - ref))) < 1e-4

