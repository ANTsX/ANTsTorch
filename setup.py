"""Setuptools AOT native extension builder for antstorch._C (CPU + macOS Metal MPS + Linux/Windows CUDA)."""

from __future__ import annotations

import os
import shutil
import sys

from setuptools import setup


def _extensions_disabled() -> bool:
    val = os.environ.get("ANTSTORCH_NO_EXTENSIONS", "0").strip().lower()
    return val in ("1", "true", "yes", "on")


def _build_ext_modules():
    if _extensions_disabled():
        return [], {}

    import torch
    from torch.utils.cpp_extension import BuildExtension, CUDA_HOME, CUDAExtension, CppExtension

    use_ninja = bool(shutil.which("ninja"))

    class _AntsTorchBuildExtension(BuildExtension.with_options(use_ninja=use_ninja)):
        def build_extensions(self) -> None:
            if hasattr(self.compiler, "src_extensions") and ".mm" not in self.compiler.src_extensions:
                self.compiler.src_extensions.append(".mm")
            super().build_extensions()

    sources = [
        "csrc/bindings.cpp",
        "csrc/cpu/direct_3d.cpp",
        "csrc/cpu/sanlm_3d.cpp",
        "csrc/cpu/weingarten_3d.cpp",
        "csrc/cpu/socrates_3d.cpp",
        "csrc/cpu/dd_bspline_n4.cpp",
    ]
    include_dirs = [os.path.abspath("csrc")]
    define_macros: list[tuple[str, str | None]] = []
    cxx_flags: list[str] = []
    extra_link_args: list[str] = []

    if sys.platform == "win32":
        cxx_flags.extend(["/O2", "/std:c++17", "/EHsc"])
    else:
        cxx_flags.extend(["-O3", "-std=c++17", "-Wno-deprecated-declarations", "-Wno-c++20-extensions"])

    use_cuda = False
    if sys.platform == "darwin":
        define_macros.append(("ANTSTORCH_WITH_MPS", "1"))
        cxx_flags.append("-Wno-unguarded-availability-new")
        sources.extend(
            [
                "csrc/mps/mps_common.mm",
                "csrc/mps/grid_sample_3d.mm",
                "csrc/mps/direct_3d.mm",
                "csrc/mps/sanlm_3d.mm",
                "csrc/mps/weingarten_3d.mm",
                "csrc/mps/socrates_3d.mm",
                "csrc/mps/dd_bspline_n4.mm",
            ]
        )
        extra_link_args.extend(
            [
                "-framework",
                "Metal",
                "-framework",
                "Foundation",
                "-framework",
                "MetalPerformanceShaders",
            ]
        )
    else:
        has_nvcc = CUDA_HOME is not None and (
            shutil.which("nvcc") is not None
            or os.path.exists(os.path.join(CUDA_HOME, "bin", "nvcc"))
        )
        force_cuda = os.environ.get("FORCE_CUDA", "0").strip().lower() in ("1", "true", "yes")
        if has_nvcc and (torch.cuda.is_available() or force_cuda or CUDA_HOME is not None):
            use_cuda = True
            define_macros.append(("ANTSTORCH_WITH_CUDA", "1"))
            sources.extend(
                [
                    "csrc/cuda/direct_3d.cu",
                    "csrc/cuda/sanlm_3d.cu",
                    "csrc/cuda/weingarten_3d.cu",
                    "csrc/cuda/socrates_3d.cu",
                    "csrc/cuda/dd_bspline_n4.cu",
                ]
            )

    if use_cuda:
        ext = CUDAExtension(
            name="antstorch._C",
            sources=sources,
            include_dirs=include_dirs,
            define_macros=define_macros,
            extra_compile_args={
                "cxx": cxx_flags,
                "nvcc": ["-O3", "-std=c++17", "--expt-relaxed-constexpr"],
            },
            extra_link_args=extra_link_args,
        )
    else:
        ext = CppExtension(
            name="antstorch._C",
            sources=sources,
            include_dirs=include_dirs,
            define_macros=define_macros,
            extra_compile_args={"cxx": cxx_flags},
            extra_link_args=extra_link_args,
        )

    return [ext], {"build_ext": _AntsTorchBuildExtension}


ext_modules, cmdclass = _build_ext_modules()
setup(ext_modules=ext_modules, cmdclass=cmdclass)
