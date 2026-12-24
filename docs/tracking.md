# Tracking: `antstorch`

- **Current Phase**: `v0.9.4` — Explicit Metal 3.0 Shader Language Version (`MTLLanguageVersion3_0`) for Older-SDK Python Binaries
- **Latest Release**: `v0.9.4`
- **Blockers**: None
- **Last Updated**: 2026-12-24

## Session Log

### 2026-12-24 — Release `v0.9.4` (Explicit Metal 3.0 `MTLLanguageVersion3_0` in `mps_common.mm`)
1. **Apple Metal MPS Shader Compilation Fix (`csrc/mps/mps_common.mm`)**:
   - Explicitly set `opts.languageVersion = MTLLanguageVersion3_0` under `#if defined(__MAC_13_0)` / `if (@available(macOS 13.0, *))` in `antstorch::mps::get_pso`.
   - Prevents `unknown type name 'atomic_float'` runtime compilation failures in `kDirectBatchFastMSL` (`direct_batch_3d_fast`) when running inside conda/miniconda Python binaries linked against older macOS SDKs (e.g., `sdk 11.1`), where Metal otherwise defaults to MSL 2.3 even on macOS 13+ hosts.
2. **Verification**:
   - Rebuilt `antstorch._C` natively on Apple Silicon (`macOS 26.5.2`, conda Python 3.13 `sdk 11.1`); verified `python3 -m antsxqc.lint antstorch` (`0 finding(s)`), CPU `pytest tests/direct/test_direct.py`, and live MPS recovery on `ds003097`.

### 2026-12-23 — Release `v0.9.3` (Apple Metal MPS Fast Batched DiReCT: `13.4x` End-to-End Speedup)
1. **Metal MPS Batched DiReCT Kernels (`csrc/mps/direct_3d.mm`)**:
   - Added `kDirectBatchFastMSL` (`"direct_batch_3d_fast"`) alongside `kDirectBatchMSL`: replaced 1-D `long` division/modulo indexing across all 7 batch kernels with 3-D Metal grids and 32-bit `uint` local indexing (`4.8x–18.2x` per-call speedup), added `simd_prefix_exclusive_sum` active-voxel compaction (`ushort4`) + indirect active-threadgroup dispatch in `direct_invert_batch_3d_mps` (`34.1x` per-call speedup), and eliminated atomic reduction false-sharing via threadgroup reduction + 128-byte cache-line padding (`stride=32`) + native Metal 3 `atomic_float` (`69x` faster per compacted inverse iteration).
   - Real `B = 32` `ds003823` caudates (`0.5 mm`, `iters=45`, `conv=0.0015`, Apple M2 Max): end-to-end `shape_split_thickness_batch` dropped from `157.5 s` (`4.92 s/mask`) to `11.792 s` median (`0.369 s/mask`, `13.4x` vs. old MPS, `3.7x–6.3x` faster than CPU) with CPU-vs-MPS per-mask mean `|diff| = 0.00662 mm` (max `0.02237 mm`).
2. **Tests & Verification (`tests/direct/test_direct.py`)**:
   - Added `test_mps_batch_fast_kernels_exact_cpu_parity` covering sparse, dense, nonzero boundary `v`, all-zero, and frozen items plus end-to-end `direct_cortical_thickness_batch`; verified `antsxqc.lint antstorch` (`0 finding(s)`) and `tests/direct` (`47 passed`, `tests/direct/test_direct.py` `26 passed`).

### 2026-12-15 — Release `v0.9.2` (Apple Metal MPS `channels_last_3d` Guard for Native SIAM & C++20 PyTorch 2.14 Build)
1. **Apple Metal MPS Fix (`antstorch/siam/predictor.py`, `antstorch/siam/distill.py`)**:
   - Disabled `torch.channels_last_3d` memory format when `device.type == "mps"` (preserving `channels_last_3d` on CUDA and CPU) to prevent Apple Metal's `MPSNDArrayDescriptor sliceDimension:withSubrange:` assertion during 3D native SIAM inference and student distillation.
2. **Upstream C++20 Build Compatibility (`setup.py`, `af37413`)**:
   - Integrated `-std=c++20` native extension compile flag for PyTorch 2.14+ header compatibility.
3. **Verification**:
   - `python3 -m antsxqc.lint antstorch` -> `0 finding(s)`; CPU `pytest` (`tests/siam`, `tests/utilities/test_siam_labeling.py`, `tests/pipelines/test_siam_labeling.py`) -> `60 passed, 3 skipped, 0 failed`; live `antstorch.siam_brain_and_priors(..., fast=True, device="mps")` verified (`4.28 s` synthetic, `16.9 s` real `0.80 mm` whole-head brain).

### 2026-12-14 — Release `v0.9.0` (Native Fast PyTorch SIAM Engine, C++/OpenMP B-Spline Prefilter & `siam_brain_and_priors` Socrates Bridge)
1. **Native Fast PyTorch SIAM Inference Engine (`antstorch/siam/`, `antstorch/utilities/siam_labeling.py`, `csrc/cpu/siam_bspline.cpp`)**:
   - Replaced external `nnunetv2`/`nibabel`/`filelock` dependency with a pure-PyTorch native SIAM engine (`antstorch.siam`) with persistent on-device model/window LRU caching (`clear_siam_cache`), polar-decomposition RAS canonicalization, and `fast=True` preset.
   - Landed 4 code-only optimizations: (a) dynamic `(64, 64, 32)` U-Net stride-aligned tile shrinking (`dynamic_tile_size=True`), (b) `channels_last_3d` + CPU `bf16` (`_DtypeSafeAvgPool3d`/`2d`) + cached `fp16` fold weights, (c) in-place residual/activation ops + skipped identity `[0, 1, 2]` transposes + selective `probability_labels` slabbed softmax decoding, and (d) AOT C++/OpenMP cubic B-spline causal + anticausal IIR prefilter (`siam_bspline_prefilter_axis_cpu`, `siam_bspline_prefilter_3d_cpu`).
   - Added `antstorch.siam.distill_siam_student` training utility and custom `model_folder=...` loading for future GPU-distilled student checkpoints.
2. **Dura/Vessel-Stripped Socrates Bridge (`antstorch/siam/bridge.py`, exported at `antstorch.siam_brain_and_priors`)**:
   - Strips `Dura (13)`, `Vessels (14)`, `Skull (15)`, and `Head (16)` from the intracranial `brain_mask` (with 3-D hole filling for internal ventricles/lesions) and routes `Anomalies/WMH (17)` into inner-WM support (`priors[2]`) alongside normalized 6-tissue spatial priors `[CSF, GM, WM, DeepGM, BrainStem, CerebellarGM]` ready for `antstorch.atropos_socrates`.
3. **Verification**:
   - Verified `0` `antsxqc.lint` findings (zero `.antsxqc-allow`), full CPU `pytest` suite (`tests/siam`, `tests/utilities/test_siam_labeling.py`, `tests/pipelines/test_siam_labeling.py`, `tests/socrates`), and real-image pure-CPU `siam_labeling(..., fast=True)` + `siam_brain_and_priors` parity check.

### 2026-12-14 — Release `v0.8.1` (Per-Item Batched DiReCT Convergence, Active-BBox Cropping, Inner-Inversion Early Exit & macOS OpenMP)
1. **Opt-In Automatic DiReCT Convergence & Zero-Crosstalk Per-Item Freezing (`antstorch/direct/{core,bridge}.py`, `tests/direct/test_direct.py`)**:
   - Added opt-in `convergence_threshold: float | None = None`, `convergence_window: int = 5`, and `min_iterations: int = 10` to `kelly_kapowski`, `kelly_kapowski_batch`, `direct_cortical_thickness`, and `direct_cortical_thickness_batch`, leaving all cortical thickness defaults (`iterations=45, convergence_threshold=None`) 100% untouched (`0.000e+00` bitwise cortical parity).
   - Added tight active-foreground bounding-box cropping inside `kelly_kapowski_batch`, reducing batched subcortical DiReCT voxel volume by `~2.35x` with `0.000e+00` mathematical drift, and independent per-item convergence freezing (`0.000e+00` batch-vs-single crosstalk).
2. **Native C++/OpenMP, Metal MPS, and CUDA Kernel Speedups (`setup.py`, `csrc/{cpu,mps,cuda}/direct_3d.*`)**:
   - Linked macOS `libomp.dylib` (`-Xpreprocessor -fopenmp -lomp`, filtered off Objective-C++ `.mm` compilation units) and lowered `at::parallel_for` grain size with `thread_local` row workspaces in `csrc/cpu/direct_3d.cpp`.
   - Added inner fixed-point `invert_displacement_field` early-exit and indirect active-slot Metal MPS dispatch in `csrc/mps/direct_3d.mm`.
3. **Verification**:
   - `python3 -m antsxqc.lint antstorch tests/socrates tests/direct` -> `0 finding(s)` (zero `.antsxqc-allow`); CPU `pytest tests/direct/` -> **`46 passed, 0 failed`**.

### 2026-12-14 — Release `v0.8.0` (`antstorch.socrates` & AOT Pre-Compiled Native Extension `antstorch._C`)
1. **Domain-Agnostic `antstorch.socrates` (`antstorch/socrates/`, `tests/socrates/test_socrates.py`)**:
   - Implemented exact 16-node Gauss–Legendre & Gauss–Jacobi $\operatorname{Beta}(a, b)$ partial-volume EM-MRF (`atropos_socrates`, `socrates_partial_volume_em`) with spatially varying tissue fields $\mu_k(\mathbf{x})$, optional `"full"` $C \times C$ pre-factored Cholesky covariance, Sato 3D valley-crease sulcal geometry modulation, and safe explicit `interior_clamp_labels=None` default.
2. **AOT Pre-Compiled Triple-Backend Native Extension (`setup.py`, `csrc/{cpu,mps,cuda}/`, `antstorch/_aot.py`)**:
   - Pre-compiled `antstorch._C` (`< 6 ms` load latency, 73 entry points, zero runtime `load_inline` compiler spawn) across CPU C++17 (`at::parallel_for` + SIMD), Apple Metal `MPSStream` (`SyncType::NONE`), and NVIDIA CUDA:
     - `direct_3d` & `grid_sample_3d`: AOT CPU DiReCT (`30.0x` speedup, `3.30x` faster than C++ `ants.kelly_kapowski`) and tight-bucketed zero-crosstalk independent-batch `kelly_kapowski_batch` / `direct_cortical_thickness_batch` (`0.00e+00` crosstalk).
     - `socrates_3d`: single-pass fused quadrature (`diag` & `chol`) + active-voxel 26-neighbor physical MRF (`< 130 MB/iter`, `3.58e-7` Metal MPS parity, `0.0` multi-thread drift).
     - `weingarten_3d`: fused 27-point Weingarten curvature (`3.62x` CPU, general sheared `direction`) + analytical `3x3` Cardano Sato Hessian.
     - `sanlm_3d` & `bessel_cephes.h`: Z-slab tiled 3D Gaussian/Rician SANLM (`< 75 MB` scratch, Chebyshev `i0e`/`i1e` `< 1e-7`, `3.34e-6` Metal MPS parity, `0.0` thread drift).
     - `dd_bspline_n4`: deterministic Q64 scatter-add, dual-FD Jacobian, 23-bit single-limb threadgroup 200-bin N4 histogram sharpening (`r = 1.00000000` Metal MPS parity), and 64-tap cubic B-spline synthesis/adjoint/fit.
3. **Verification**:
   - `python3 -m antsxqc.lint antstorch tests/socrates tests/direct` -> `0 finding(s)` (zero `.antsxqc-allow`); CPU `pytest` -> **`445 passed, 0 failed`**.
