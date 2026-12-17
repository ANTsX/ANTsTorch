"""Setuptools AOT native extension builder for antstorch._C (CPU + macOS Metal MPS + Linux/Windows CUDA)."""
# antsx-smoke-exempt: setuptools extension builder

from __future__ import annotations

import os
import shutil
import subprocess
import sys

from setuptools import setup


def _extensions_disabled() -> bool:
    val = os.environ.get("ANTSTORCH_NO_EXTENSIONS", "0").strip().lower()
    return val in ("1", "true", "yes", "on")


def _build_ext_modules():
    if _extensions_disabled():
        return [], {}

    try:
        import torch
        from torch.utils.cpp_extension import BuildExtension, CUDA_HOME, CUDAExtension, CppExtension
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Building the native antstorch._C extension requires torch to be installed in the "
            "build environment. Install torch first and run `pip install --no-build-isolation -e .`, "
            "or set `ANTSTORCH_NO_EXTENSIONS=1` to install without native extensions."
        ) from exc

    use_ninja = bool(shutil.which("ninja"))

    class _AntsTorchBuildExtension(BuildExtension.with_options(use_ninja=use_ninja)):
        def build_extensions(self) -> None:
            if hasattr(self.compiler, "src_extensions") and ".mm" not in self.compiler.src_extensions:
                self.compiler.src_extensions.append(".mm")
            if sys.platform == "darwin" and hasattr(self.compiler, "_compile"):
                orig_compile = self.compiler._compile

                def _compile_filtered(obj, src, ext, cc_args, extra_postargs, pp_opts):
                    if str(src).endswith(".mm") and extra_postargs:
                        filtered: list[str] = []
                        skip_next = False
                        for idx, arg in enumerate(extra_postargs):
                            if skip_next:
                                skip_next = False
                                continue
                            if arg == "-Xpreprocessor" and idx + 1 < len(extra_postargs) and extra_postargs[idx + 1] == "-fopenmp":
                                skip_next = True
                                continue
                            if arg == "-fopenmp":
                                continue
                            filtered.append(arg)
                        extra_postargs = filtered
                    return orig_compile(obj, src, ext, cc_args, extra_postargs, pp_opts)

                self.compiler._compile = _compile_filtered
            super().build_extensions()
            if sys.platform == "darwin" and shutil.which("install_name_tool"):
                for ext in self.extensions:
                    ext_path = self.get_ext_fullpath(ext.name)
                    if os.path.isfile(ext_path):
                        subprocess.run(
                            [
                                "install_name_tool",
                                "-change",
                                "/opt/llvm-openmp/lib/libomp.dylib",
                                "@rpath/libomp.dylib",
                                ext_path,
                            ],
                            check=False,
                        )

    sources = [
        "csrc/bindings.cpp",
        "csrc/cpu/direct_3d.cpp",
        "csrc/cpu/sanlm_3d.cpp",
        "csrc/cpu/weingarten_3d.cpp",
        "csrc/cpu/socrates_3d.cpp",
        "csrc/cpu/dd_bspline_n4.cpp",
        "csrc/cpu/siam_bspline.cpp",
    ]
    include_dirs = [os.path.abspath("csrc")]
    define_macros: list[tuple[str, str | None]] = []
    cxx_flags: list[str] = []
    extra_link_args: list[str] = []

    if sys.platform == "win32":
        cxx_flags.extend(["/O2", "/std:c++17", "/EHsc", "/openmp"])
    elif sys.platform == "darwin":
        cxx_flags.extend(["-O3", "-std=c++20", "-Wno-deprecated-declarations", "-Wno-c++20-extensions"])
        torch_root = os.path.dirname(os.path.abspath(torch.__file__))
        omp_inc_candidates = [
            os.path.join(torch_root, "include"),
            os.path.join(sys.prefix, "include"),
        ]
        omp_lib_candidates = [
            os.path.join(torch_root, "lib"),
            os.path.join(sys.prefix, "lib"),
        ]
        omp_inc = next((d for d in omp_inc_candidates if os.path.isfile(os.path.join(d, "omp.h"))), None)
        omp_lib = next((d for d in omp_lib_candidates if os.path.isfile(os.path.join(d, "libomp.dylib"))), None)
        if omp_inc is not None and omp_lib is not None:
            if omp_inc not in include_dirs:
                include_dirs.append(omp_inc)
            cxx_flags.extend(["-Xpreprocessor", "-fopenmp"])
            extra_link_args.extend([f"-L{omp_lib}", "-lomp", f"-Wl,-rpath,{omp_lib}"])
    else:
        cxx_flags.extend(["-O3", "-std=c++20", "-Wno-deprecated-declarations", "-Wno-c++20-extensions", "-fopenmp"])
        extra_link_args.append("-fopenmp")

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
                "nvcc": ["-O3", "-std=c++20", "--expt-relaxed-constexpr"],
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
