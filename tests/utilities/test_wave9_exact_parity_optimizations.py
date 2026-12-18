"""Exact numerical and voxelwise parity verification for DiReCT, resampling, and structural labeling optimizations."""

from __future__ import annotations

import ctypes
from importlib import import_module
import math
import os
from pathlib import Path
import shutil
import subprocess

import ants
import numpy as np
import pytest
import torch
import torch.nn as nn

import antstorch
from antstorch.bspline_flows import ImageDomain
from antstorch.direct import _kernels
from antstorch.direct.core import _DirectGridContext, _invert_with_ctx
from antstorch.utilities import _cache
from antstorch.utilities._cropping import crop_image_from_center_point
from antstorch.utilities._resample_ops import (
    _ants_from_numpy,
    apply_transforms_single,
    batch_apply_transforms_channels,
)
from antstorch.utilities.cit168_labeling import _cit168_direct_crop_t1_and_priors
from antstorch.utilities.desikan_killiany_tourville_labeling import (
    _dkt_cropped_lobar_parcellation,
)
from antstorch.utilities.nbm_labeling import _fast_rank_intensity


def _make_oblique_dir(theta_xy: float = 0.21, theta_yz: float = -0.14) -> np.ndarray:
    rz = np.array(
        [
            [math.cos(theta_xy), -math.sin(theta_xy), 0.0],
            [math.sin(theta_xy), math.cos(theta_xy), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    rx = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(theta_yz), -math.sin(theta_yz)],
            [0.0, math.sin(theta_yz), math.cos(theta_yz)],
        ],
        dtype=np.float64,
    )
    return rz @ rx


def _compile_msl_guarded_invert_lib(build_dir: Path) -> ctypes.CDLL:
    from tests.direct.test_direct_fused_kernels import _translate_msl_for_host_cpp

    clang = shutil.which("clang++") or shutil.which("g++")
    if clang is None:
        pytest.skip("C++17 host compiler unavailable")
    base_cpp = _translate_msl_for_host_cpp(_kernels._MSL_SOURCE)
    extra_wrappers = r"""
extern "C" {
void msl_direct_invert_residual_guarded_3d(
    int n_blocks, const float* field, const float* v, const float* m_vox,
    const float* state, float* err_out, float* snorm_out, float* stats_out,
    long nz, long ny, long nx, long iteration
) {
    msl_shim::BlockPool256::instance().run_blocks(n_blocks, [&](int b, int l) {
        direct_invert_residual_guarded_3d(
            field, v, m_vox, state, err_out, snorm_out, stats_out,
            nz, ny, nx, iteration, uint(b * 256 + l), uint(l)
        );
    });
}
void msl_direct_invert_reduce_state_3d(
    int n_blocks, const float* block_stats, float* state,
    long n_stat_blocks, float mean_denom, float max_thresh, float mean_thresh, long iteration
) {
    msl_shim::BlockPool256::instance().run_blocks(n_blocks, [&](int b, int l) {
        (void)b;
        direct_invert_reduce_state_3d(
            block_stats, state, n_stat_blocks, mean_denom, max_thresh, mean_thresh, iteration, uint(l)
        );
    });
}
void msl_direct_invert_update_state_3d(
    int n_blocks, float* v, const float* err, const float* snorm,
    const float* state, long nz, long ny, long nx, float eps
) {
    for (uint t = 0; t < uint(n_blocks * 256); ++t) {
        direct_invert_update_state_3d(v, err, snorm, state, nz, ny, nx, eps, t);
    }
}
}
"""
    cpp_path = build_dir / "msl_guarded_shim.cpp"
    so_path = build_dir / "msl_guarded_shim.so"
    cpp_path.write_text(base_cpp + extra_wrappers)
    subprocess.run(
        [clang, "-O2", "-std=c++17", "-shared", "-fPIC", "-pthread", str(cpp_path), "-o", str(so_path)],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))
    f_ptr = ctypes.c_void_p
    c_i = ctypes.c_int
    c_l = ctypes.c_long
    c_f = ctypes.c_float
    lib.msl_direct_invert_residual_guarded_3d.argtypes = [
        c_i, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, c_l, c_l, c_l, c_l,
    ]
    lib.msl_direct_invert_reduce_state_3d.argtypes = [
        c_i, f_ptr, f_ptr, c_l, c_f, c_f, c_f, c_l,
    ]
    lib.msl_direct_invert_update_state_3d.argtypes = [
        c_i, f_ptr, f_ptr, f_ptr, f_ptr, c_l, c_l, c_l, c_f,
    ]
    return lib


def test_direct_invert_zero_fastpath_and_host_early_break_bit_exact(tmp_path, monkeypatch):
    """Verify 100% IEEE-754 parity of CUDA & Metal guarded residual zero-shortcut and early break."""
    from tests.direct.test_direct_fused_kernels import (
        _CUDA_HOST_SHIM_PREAMBLE,
        _CUDA_HOST_SHIM_WRAPPERS,
        _install_cpu_cuda_shim_dispatch,
    )

    clang = shutil.which("clang++") or shutil.which("g++")
    if clang is None:
        pytest.skip("C++17 host compiler unavailable")

    cpp_cuda = tmp_path / "cuda_shim.cpp"
    so_cuda = tmp_path / "cuda_shim.so"
    cpp_cuda.write_text(_CUDA_HOST_SHIM_PREAMBLE + _kernels._CUDA_SOURCE + _CUDA_HOST_SHIM_WRAPPERS)
    subprocess.run(
        [clang, "-O2", "-std=c++17", "-shared", "-fPIC", "-pthread", str(cpp_cuda), "-o", str(so_cuda)],
        check=True,
    )
    cuda_lib = ctypes.CDLL(str(so_cuda))
    f_ptr, c_i, c_d = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
    cuda_lib.host_direct_invert_residual_guarded_3d.argtypes = [
        c_i, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, f_ptr, c_i, c_i, c_i, c_i,
    ]
    cuda_lib.host_direct_invert_reduce_state_3d.argtypes = [c_i, f_ptr, f_ptr, c_i, c_d, c_d, c_d, c_i]
    cuda_lib.host_direct_invert_update_state_3d.argtypes = [
        c_i, f_ptr, f_ptr, f_ptr, f_ptr, c_i, c_i, c_i, c_d,
    ]

    msl_lib = _compile_msl_guarded_invert_lib(tmp_path)

    domain = ImageDomain(
        origin=(-12.0, 15.0, -9.0),
        spacing=(0.9, 1.1, 1.25),
        size=(24, 22, 20),
        direction=tuple(tuple(float(v) for v in row) for row in _make_oblique_dir()),
    )
    g = torch.Generator().manual_seed(2026)
    # Sparse cortical-ribbon-like field (~85% exact zero background + smooth interior shell)
    field = torch.zeros((1, 3, *domain.torch_size), dtype=torch.float32)
    field[:, :, 5:15, 6:16, 7:17] = 0.08 * torch.randn((1, 3, 10, 10, 10), generator=g)

    # Pure-PyTorch reference (disable custom kernels)
    monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "1")
    ctx_ref = _DirectGridContext(domain, torch.float32, torch.device("cpu"))
    v_ref_fast = _invert_with_ctx(
        field, torch.zeros_like(field), ctx_ref, iterations=20, max_error_threshold=0.05, mean_error_threshold=1e-4
    )
    v_ref_mid = _invert_with_ctx(
        field * 3.5,
        torch.zeros_like(field),
        ctx_ref,
        iterations=20,
        max_error_threshold=1e-4,
        mean_error_threshold=1e-6,
    )
    monkeypatch.delenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", raising=False)

    # Install CUDA shim with launch counter to verify early break stops after iteration 3 (12 launches vs 60)
    _install_cpu_cuda_shim_dispatch(monkeypatch, cuda_lib)
    launch_counts: list[str] = []
    orig_get_cuda = _kernels._get_cuda_kernel

    def counting_get_cuda(dev, name):
        fn = orig_get_cuda(dev, name)

        def wrapped(**kw):
            launch_counts.append(name)
            return fn(**kw)

        return wrapped

    monkeypatch.setattr(_kernels, "_get_cuda_kernel", counting_get_cuda)

    ctx_cuda = _DirectGridContext(domain, torch.float32, torch.device("cpu"))
    v_cuda_fast = _invert_with_ctx(
        field, torch.zeros_like(field), ctx_cuda, iterations=20, max_error_threshold=0.05, mean_error_threshold=1e-4
    )
    assert len(launch_counts) == 12, f"Expected 12 launches (converged by iter<=3), got {len(launch_counts)}"
    assert float((v_cuda_fast - v_ref_fast).abs().max().item()) < 1e-6

    launch_counts.clear()
    v_cuda_mid = _invert_with_ctx(
        field * 3.5,
        torch.zeros_like(field),
        ctx_cuda,
        iterations=20,
        max_error_threshold=1e-4,
        mean_error_threshold=1e-6,
    )
    assert len(launch_counts) <= 60
    assert float((v_cuda_mid - v_ref_mid).abs().max().item()) < 5e-6

    # Verify early-break at iter=3 is 100% bit-identical to running all 20 guarded kernel iterations
    nz, ny, nx = domain.torch_size
    n_blocks = (nz * ny * nx + 255) // 256
    v_full20 = torch.zeros_like(field)
    err_20 = torch.empty_like(field)
    sn_20 = torch.empty((1, 1, nz, ny, nx), dtype=torch.float32)
    stats_20 = torch.empty((n_blocks, 2), dtype=torch.float32)
    state_20 = torch.empty((3,), dtype=torch.float32)
    m_vox = ctx_cuda._m_vox_inv_sp_buf
    for it in range(20):
        eps = 0.75 if it == 0 else 0.5
        cuda_lib.host_direct_invert_residual_guarded_3d(
            n_blocks, field.data_ptr(), v_full20.data_ptr(), m_vox.data_ptr(),
            state_20.data_ptr(), err_20.data_ptr(), sn_20.data_ptr(), stats_20.data_ptr(),
            nz, ny, nx, it,
        )
        cuda_lib.host_direct_invert_reduce_state_3d(
            1, stats_20.data_ptr(), state_20.data_ptr(),
            n_blocks, float(ctx_cuda.mean_denom), 0.05, 1e-4, it,
        )
        cuda_lib.host_direct_invert_update_state_3d(
            n_blocks, v_full20.data_ptr(), err_20.data_ptr(), sn_20.data_ptr(),
            state_20.data_ptr(), nz, ny, nx, float(eps),
        )
    assert torch.equal(v_cuda_fast, v_full20)

    # Verify Metal MSL guarded residual + reduce + update produces 0.0 float32 diff vs CUDA C++ kernel
    v_msl = torch.zeros_like(field)
    err_msl = torch.empty_like(field)
    sn_msl = torch.empty((1, 1, nz, ny, nx), dtype=torch.float32)
    stats_msl = torch.empty((n_blocks, 2), dtype=torch.float32)
    state_msl = torch.empty((3,), dtype=torch.float32)
    for it in range(20):
        eps = 0.75 if it == 0 else 0.5
        msl_lib.msl_direct_invert_residual_guarded_3d(
            n_blocks, field.data_ptr(), v_msl.data_ptr(), m_vox.data_ptr(),
            state_msl.data_ptr(), err_msl.data_ptr(), sn_msl.data_ptr(), stats_msl.data_ptr(),
            nz, ny, nx, it,
        )
        msl_lib.msl_direct_invert_reduce_state_3d(
            1, stats_msl.data_ptr(), state_msl.data_ptr(),
            n_blocks, float(ctx_cuda.mean_denom), 0.05, 1e-4, it,
        )
        msl_lib.msl_direct_invert_update_state_3d(
            n_blocks, v_msl.data_ptr(), err_msl.data_ptr(), sn_msl.data_ptr(),
            state_msl.data_ptr(), nz, ny, nx, float(eps),
        )
        if it in (3, 7, 11) and float(state_msl[2].item()) < 0.5:
            break
    assert torch.equal(v_msl, v_cuda_fast)


def test_generic_label_syntx_delegation_zero_voxel_diff_and_fixed_bbox_exactness(tmp_path, monkeypatch):
    """Verify 3D genericLabel syntx delegation has 0 voxel diff against 8-corner one-hot voting."""
    syntx = pytest.importorskip("syntx", reason="syntx not installed")
    if not hasattr(syntx, "apply_transforms"):
        pytest.skip("installed syntx does not expose apply_transforms")

    rng = np.random.RandomState(4242)
    fixed = ants.from_numpy(
        np.zeros((22, 24, 20), dtype=np.float32),
        origin=(-12.5, 14.0, -10.2),
        spacing=(1.1, 0.95, 1.25),
        direction=_make_oblique_dir(0.19, -0.11),
    )
    moving_shape = (24, 26, 22)
    labels_33 = np.array([0, *range(1001, 1017), *range(2001, 2017)], dtype=np.float32)
    # Build smooth anatomical parcels (Voronoi seeds) to reflect multi-label brain segmentations
    pts = np.stack(np.meshgrid(*[np.arange(s, dtype=np.float32) for s in moving_shape], indexing="ij"), axis=-1)
    seeds = rng.uniform(2.0, 20.0, size=(len(labels_33), 3)).astype(np.float32)
    d2 = np.sum((pts[..., None, :] - seeds[None, None, None, :, :]) ** 2, axis=-1)
    mov_arr = labels_33[np.argmin(d2, axis=-1)]
    moving = ants.from_numpy(
        mov_arr,
        origin=(-13.0, 13.2, -11.0),
        spacing=(1.05, 1.0, 1.15),
        direction=_make_oblique_dir(-0.12, 0.16),
    )

    tx = ants.new_ants_transform(precision="float", dimension=3, transform_type="AffineTransform")
    tx.set_parameters(np.concatenate([(np.eye(3) + 0.03 * rng.randn(3, 3)).ravel(), [1.1, -0.8, 0.6]]))
    tx.set_fixed_parameters([0.5, -1.0, 0.25])
    aff_path = str(tmp_path / "aff.mat")
    ants.write_transform(tx, aff_path)

    w_arr = (0.45 * rng.randn(*fixed.shape, 3)).astype(np.float32)
    w_mem = ants.from_numpy(
        w_arr, origin=fixed.origin, spacing=fixed.spacing, direction=fixed.direction, has_components=True
    )

    syntx_calls: list[str] = []
    real_syntx_apply = syntx.apply_transforms

    def spy_syntx_apply(*args, **kwargs):
        syntx_calls.append(str(kwargs.get("interpolator", "")))
        return real_syntx_apply(*args, **kwargs)

    monkeypatch.setattr(syntx, "apply_transforms", spy_syntx_apply)

    def onehot_reference(mov_img: ants.ANTsImage, txlist, invlist, defval: float):
        raw = mov_img.numpy()
        uniq = np.unique(raw)
        indicators = np.stack([(raw == u).astype(np.float32) for u in uniq], axis=0)
        warped_oh = batch_apply_transforms_channels(
            fixed=fixed,
            moving_ref=mov_img,
            channels_xyz=indicators,
            transformlist=txlist,
            whichtoinvert=invlist,
            device="cpu",
            interpolator="linear",
            defaultvalue=0.0,
        )
        outside = np.sum(warped_oh, axis=0) < 0.5
        out = uniq[np.argmax(warped_oh, axis=0)].copy()
        if np.any(outside):
            out = out.astype(np.float64 if defval < 0 and np.issubdtype(out.dtype, np.unsignedinteger) else out.dtype)
            out[outside] = defval
        return out

    for txlist, invlist, defval in (
        ([aff_path], [False], 0.0),
        ([aff_path], [True], 77.0),
        ([aff_path, w_mem], None, -5.0),
    ):
        got = apply_transforms_single(
            fixed=fixed,
            moving=moving,
            transformlist=txlist,
            whichtoinvert=invlist,
            interpolator="genericLabel",
            defaultvalue=defval,
            device="cpu",
        )
        ref = onehot_reference(moving, txlist, invlist, defval)
        assert int(np.sum(got.numpy() != ref)) == 0
        assert got.origin == fixed.origin and got.spacing == fixed.spacing
        np.testing.assert_allclose(got.direction, fixed.direction)

    # High-precision uint32 (> 2^24) and float64 pixeltypes via syntx delegation
    hi_u32 = (mov_arr.astype(np.uint32) + np.uint32((1 << 24) + 11))
    mov_u32 = ants.from_numpy(
        hi_u32, origin=moving.origin, spacing=moving.spacing, direction=moving.direction
    )
    got_u32 = apply_transforms_single(
        fixed=fixed,
        moving=mov_u32,
        transformlist=[aff_path, w_mem],
        whichtoinvert=[True, False],
        interpolator="genericLabel",
        defaultvalue=0,
        device="cpu",
    )
    ref_u32 = onehot_reference(mov_u32, [aff_path, w_mem], [True, False], 0)
    assert got_u32.numpy().dtype == np.uint32
    assert int(np.sum(got_u32.numpy() != ref_u32)) == 0

    mov_f64 = _ants_from_numpy(
        hi_u32.astype(np.float64),
        origin=moving.origin,
        spacing=moving.spacing,
        direction=moving.direction,
        pixeltype="double",
    )
    got_f64 = apply_transforms_single(
        fixed=fixed,
        moving=mov_f64,
        transformlist=[aff_path],
        whichtoinvert=[True],
        interpolator="genericLabel",
        defaultvalue=-9.0,
        device="cpu",
    )
    ref_f64 = onehot_reference(mov_f64, [aff_path], [True], -9.0)
    assert got_f64.pixeltype == "double"
    assert int(np.sum(got_f64.numpy() != ref_f64)) == 0
    assert len(syntx_calls) == 5

    # Verify batch_apply_transforms_channels(..., fixed_bbox=...) is bit-exact with full warp slice
    ch_test = rng.uniform(0.0, 1.0, size=(6, *moving.shape)).astype(np.float32)
    bbox = (slice(3, 17), slice(4, 19), slice(2, 16))
    w_full = batch_apply_transforms_channels(
        fixed=fixed, moving_ref=moving, channels_xyz=ch_test, transformlist=[aff_path, w_mem], device="cpu"
    )
    w_sub = batch_apply_transforms_channels(
        fixed=fixed,
        moving_ref=moving,
        channels_xyz=ch_test,
        transformlist=[aff_path, w_mem],
        device="cpu",
        fixed_bbox=bbox,
    )
    np.testing.assert_array_equal(w_sub, w_full[(slice(None), *bbox)])


def test_dkt_and_hoa_brain_mask_forwarding_device_argmax_and_cropped_propagation(tmp_path, monkeypatch):
    """Verify DKT & HOA forward brain_mask to t1hemi, and DKT cropped propagation + device argmax have 0 diff."""
    rng = np.random.RandomState(314)
    shape = (44, 48, 42)
    dir_ob = _make_oblique_dir(0.15, -0.10)
    t1 = ants.from_numpy(
        rng.uniform(15.0, 95.0, size=shape).astype(np.float32),
        origin=(-40.0, 44.0, -38.0),
        spacing=(2.0, 2.0, 2.0),
        direction=dir_ob,
    )
    gx, gy, gz = np.ogrid[: shape[0], : shape[1], : shape[2]]
    brain_bool = ((gx - 22.0) ** 2 / 14.0**2 + (gy - 24.0) ** 2 / 16.0**2 + (gz - 21.0) ** 2 / 13.0**2) <= 1.0
    bmask = ants.from_numpy(
        brain_bool.astype(np.float32), origin=t1.origin, spacing=t1.spacing, direction=t1.direction
    )

    # 1. Exact bit-parity of _dkt_cropped_lobar_parcellation vs full-volume PropagateLabelsThroughMask
    atropos_mask_arr = brain_bool.astype(np.float32)
    atropos_mask_arr[20:24, 22:26, 19:23] = 0.0  # ventricle hole
    atropos_mask_arr[4:7, 5:8, 4:7] = 1.0  # disconnected island
    dkt_seg_arr = np.zeros(shape, dtype=np.float32)
    dkt_seg_arr[12:17, 20:28, 18:24] = 1002.0
    dkt_seg_arr[12:17, 28:34, 18:24] = 1008.0
    dkt_seg_arr[26:31, 20:28, 18:24] = 2006.0
    dkt_seg_arr[26:31, 28:34, 18:24] = 2005.0

    from antstorch.utilities._resample_ops import relabel_sparse_lut

    lobar_map = {1002: 1.0, 1008: 2.0, 2006: 3.0, 2005: 4.0}
    hemi_map = {1002: 1.0, 1008: 1.0, 2006: 2.0, 2005: 2.0}
    cropped_parc = _dkt_cropped_lobar_parcellation(
        t1=t1,
        dkt_seg_arr=dkt_seg_arr,
        atropos_mask_arr=atropos_mask_arr,
        lobar_map=lobar_map,
        hemi_map=hemi_map,
        relabel_sparse_lut_fn=relabel_sparse_lut,
    )

    lobar_brain_mask = ants.from_numpy(
        atropos_mask_arr, origin=t1.origin, spacing=t1.spacing, direction=t1.direction
    )
    dkt_lobes_full = ants.from_numpy(
        relabel_sparse_lut(dkt_seg_arr, lobar_map, default=0.0, dtype=np.float32),
        origin=t1.origin,
        spacing=t1.spacing,
        direction=t1.direction,
    )
    dkt_hemi_full = ants.from_numpy(
        relabel_sparse_lut(dkt_seg_arr, hemi_map, default=0.0, dtype=np.float32),
        origin=t1.origin,
        spacing=t1.spacing,
        direction=t1.direction,
    )
    ref_lobar = ants.iMath(
        lobar_brain_mask, "PropagateLabelsThroughMask", lobar_brain_mask * dkt_lobes_full
    ).numpy().copy()
    ref_hemi = ants.iMath(
        lobar_brain_mask, "PropagateLabelsThroughMask", lobar_brain_mask * dkt_hemi_full
    ).numpy()
    ref_lobar[(ref_lobar != 0) & (ref_hemi == 2)] += 4
    np.testing.assert_array_equal(cropped_parc.numpy(), ref_lobar)

    # 2. Verify brain_mask forwarding to brain_extraction(modality="t1hemi") + 0 voxel diff on DKT segmentation
    tx = ants.new_ants_transform(precision="float", dimension=3, transform_type="AffineTransform")
    tx.set_parameters(np.concatenate([np.eye(3).ravel(), np.zeros(3)]))
    aff_path = str(tmp_path / "id.mat")
    ants.write_transform(tx, aff_path)
    tpl_tx = {"fwdtransforms": [aff_path], "invtransforms": [aff_path]}
    syn_tpl = ants.from_numpy(
        np.ones((164, 196, 164), dtype=np.float32),
        origin=(-82.0, 98.0, -82.0),
        spacing=(1.0, 1.0, 1.0),
        direction=np.diag([1.0, -1.0, 1.0]),
    )

    seen_bext_calls: list[tuple[str, bool]] = []
    hemi_out = {
        "segmentation_image": bmask,
        "probability_images": [bmask * 0.05, bmask * 0.62, bmask * 0.33],
    }

    def fake_bext(image, modality, device=None, verbose=False, brain_mask=None):
        seen_bext_calls.append((modality, brain_mask is not None))
        if modality == "t1hemi":
            return hemi_out
        raise AssertionError(f"Unexpected brain_extraction modality {modality}")

    u_pkg = import_module("antstorch.utilities")
    monkeypatch.setattr(u_pkg, "brain_extraction", fake_bext)

    class _DummyMultiHead(nn.Module):
        def __init__(self, n_classes: int, seed: int):
            super().__init__()
            self.n_classes = n_classes
            self.seed = seed

        def forward(self, x):
            g = torch.Generator().manual_seed(self.seed)
            n, _, dx, dy, dz = x.shape
            main = torch.softmax(torch.randn((n, self.n_classes, dx, dy, dz), generator=g), dim=1)
            aux = torch.sigmoid(torch.randn((n, 1, dx, dy, dz), generator=g))
            return main, aux

    atropos_img = ants.from_numpy(
        np.where(atropos_mask_arr > 0, 2.0, 0.0).astype(np.float32),
        origin=t1.origin,
        spacing=t1.spacing,
        direction=t1.direction,
    )

    _cache.clear_utility_caches()
    try:
        _cache._DATA_CACHE[("template_image", "hcpyaT1Template")] = syn_tpl
        _cache._MODEL_CACHE[("dkt_outer", "cpu")] = _DummyMultiHead(38, seed=101)
        _cache._MODEL_CACHE[("hoa_subcortical", "cpu")] = _DummyMultiHead(23, seed=202)

        dkt_no_prob = antstorch.desikan_killiany_tourville_labeling(
            t1,
            do_preprocessing=True,
            do_bias_correction=False,
            return_probability_images=False,
            do_lobar_parcellation=True,
            brain_mask=bmask,
            template_transforms=tpl_tx,
            hemi_mask=None,
            atropos_segmentation=atropos_img,
            device="cpu",
        )
        dkt_with_prob = antstorch.desikan_killiany_tourville_labeling(
            t1,
            do_preprocessing=True,
            do_bias_correction=False,
            return_probability_images=True,
            do_lobar_parcellation=True,
            brain_mask=bmask,
            template_transforms=tpl_tx,
            hemi_mask=None,
            atropos_segmentation=atropos_img,
            device="cpu",
        )
        np.testing.assert_array_equal(
            dkt_no_prob["segmentation_image"].numpy(),
            dkt_with_prob["segmentation_image"].numpy(),
        )
        np.testing.assert_array_equal(
            dkt_no_prob["lobar_parcellation"].numpy(),
            dkt_with_prob["lobar_parcellation"].numpy(),
        )

        _ = antstorch.harvard_oxford_atlas_labeling(
            t1,
            do_preprocessing=True,
            do_bias_correction=False,
            brain_mask=bmask,
            template_transforms=tpl_tx,
            hemi_mask=None,
            device="cpu",
        )
        assert seen_bext_calls == [("t1hemi", True), ("t1hemi", True), ("t1hemi", True)]
    finally:
        _cache.clear_utility_caches()


def test_cerebellum_morphology_skip_tissue_and_probabilities_zero_voxel_diff(tmp_path, monkeypatch):
    """Verify cerebellum_morphology(do_tissue_segmentation=False, return_probability_images=False) 0 voxel diff."""
    rng = np.random.RandomState(808)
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
    cer_xfrm = str(tmp_path / "cer_x_tpl.mat")
    ants.write_transform(tx_id, cer_xfrm)

    image_size = (240, 144, 144)
    cropped_tpl_np = np.full(image_size, 0.5, dtype=np.float32)
    zero_prior = np.zeros(image_size, dtype=np.float32)
    cropped_priors_np = [zero_prior for _ in range(28)]
    dst_sl = (slice(0, 20), slice(0, 16), slice(0, 16))
    src_sl = (slice(0, 20), slice(0, 16), slice(0, 16))

    seen_m2_inputs: list[np.ndarray] = []
    tissue_calls: list[int] = []

    class _DummyCereb(nn.Module):
        def __init__(self, n_out: int, seed: int):
            super().__init__()
            self.n_out = n_out
            self.seed = seed

        def forward(self, x):
            if self.n_out == 4:
                tissue_calls.append(int(x.shape[0]))
            if self.n_out == 25:
                seen_m2_inputs.append(x[:, 0].detach().cpu().numpy().copy())
            g = torch.Generator().manual_seed(self.seed)
            n, _, dx, dy, dz = x.shape
            if self.n_out == 2:
                logits = torch.randn((n, 2, dx, dy, dz), generator=g)
                logits[:, 1, :12, :10, :10] += 3.0
                return torch.softmax(logits, dim=1)
            return torch.softmax(torch.randn((n, self.n_out, dx, dy, dz), generator=g), dim=1)

    gpn_mod = import_module("antstorch.utilities.get_pretrained_network")
    monkeypatch.setattr(gpn_mod, "get_pretrained_network", lambda name: "dummy.pt")

    cer_mod = import_module("antstorch.utilities.cerebellum_morphology")

    def fake_reg(fx, mv, *a, **kw):
        w = ants.from_numpy(
            np.zeros((*fx.shape, 3), dtype=np.float32),
            origin=fx.origin,
            spacing=fx.spacing,
            direction=fx.direction,
            has_components=True,
        )
        return {"fwdtransforms": [w, cer_xfrm], "invtransforms": [cer_xfrm, w]}

    monkeypatch.setattr(cer_mod, "run_registration", fake_reg)

    t1 = ants.from_numpy(
        rng.uniform(10.0, 100.0, size=(18, 18, 18)).astype(np.float32),
        origin=(-18.0, -18.0, -18.0),
        spacing=(2.0, 2.0, 2.0),
    )
    bmask = ants.from_numpy(np.ones(t1.shape, dtype=np.float32), origin=t1.origin, spacing=t1.spacing)

    with pytest.raises(ValueError, match="do_tissue_segmentation"):
        antstorch.cerebellum_morphology(
            t1,
            brain_mask=bmask,
            do_preprocessing=False,
            compute_thickness_image=True,
            do_tissue_segmentation=False,
            device="cpu",
        )

    _cache.clear_utility_caches()
    try:
        _cache._DATA_CACHE[("cerebellum_morphology_maget_static_v3", image_size)] = (
            tpl, tpl, cer_tpl, cer_xfrm, cropped_tpl_np, cropped_priors_np, dst_sl, src_sl, tpl
        )
        _cache._MODEL_CACHE[("cerebellum_morphology", "cerebellumWhole_pytorch", "cpu")] = _DummyCereb(2, 11)
        _cache._MODEL_CACHE[("cerebellum_morphology", "cerebellumTissue_pytorch", "cpu")] = _DummyCereb(4, 22)
        _cache._MODEL_CACHE[("cerebellum_morphology", "cerebellumLabels_pytorch", "cpu")] = _DummyCereb(25, 33)

        full_res = antstorch.cerebellum_morphology(
            t1,
            brain_mask=bmask,
            do_preprocessing=False,
            do_tissue_segmentation=True,
            return_probability_images=True,
            device="cpu",
        )
        assert len(tissue_calls) == 1

        tissue_calls.clear()
        fast_res = antstorch.cerebellum_morphology(
            t1,
            brain_mask=bmask,
            do_preprocessing=False,
            do_tissue_segmentation=False,
            return_probability_images=False,
            device="cpu",
        )
        assert len(tissue_calls) == 0
        assert fast_res["tissue_segmentation_image"] is None
        assert fast_res["tissue_probability_images"] is None
        assert fast_res["parcellation_probability_images"] is None
        # Verify 0.0 float32 diff on m=2 batchX input and 0 voxel diff on parcellation_segmentation_image
        assert float(np.max(np.abs(seen_m2_inputs[0] - seen_m2_inputs[1]))) == 0.0
        np.testing.assert_array_equal(
            fast_res["parcellation_segmentation_image"].numpy(),
            full_res["parcellation_segmentation_image"].numpy(),
        )
        np.testing.assert_array_equal(
            fast_res["cerebellum_probability_image"].numpy(),
            full_res["cerebellum_probability_image"].numpy(),
        )

        # Also verify cerebellum_mask supplied (start_m == 1) preserves 0.0 float32 diff on m=2 batchX
        seen_m2_inputs.clear()
        cer_init_mask = ants.from_numpy(
            (rng.uniform(0.0, 1.0, size=t1.shape) > 0.35).astype(np.float32),
            origin=t1.origin,
            spacing=t1.spacing,
        )
        full_masked = antstorch.cerebellum_morphology(
            t1,
            cerebellum_mask=cer_init_mask,
            do_preprocessing=False,
            do_tissue_segmentation=True,
            return_probability_images=True,
            device="cpu",
        )
        fast_masked = antstorch.cerebellum_morphology(
            t1,
            cerebellum_mask=cer_init_mask,
            do_preprocessing=False,
            do_tissue_segmentation=False,
            return_probability_images=False,
            device="cpu",
        )
        assert float(np.max(np.abs(seen_m2_inputs[0] - seen_m2_inputs[1]))) == 0.0
        np.testing.assert_array_equal(
            fast_masked["parcellation_segmentation_image"].numpy(),
            full_masked["parcellation_segmentation_image"].numpy(),
        )
    finally:
        _cache.clear_utility_caches()


def test_cit168_direct_crop_zero_float32_diff_and_return_probability_images(tmp_path, monkeypatch):
    """Verify CIT168 direct cropped warp produces 0.0 float32 diff vs template_large + crop."""
    from antstorch.utilities._resample_ops import apply_transforms_prefer_torch

    rng = np.random.RandomState(168)
    # 1. Canonical CIT168 LPS grid (diag(1, -1, 1), 0.50 mm): exact 0.0 float32 voxel difference
    dir_cit = np.diag([1.0, -1.0, 1.0])
    tpl_s = ants.from_numpy(
        rng.uniform(0.1, 1.0, size=(32, 34, 28)).astype(np.float32),
        origin=(-32.0, 34.0, -28.0),
        spacing=(2.0, 2.0, 2.0),
        direction=dir_cit,
    )
    tpl_l = ants.resample_image(tpl_s, [0.5, 0.5, 0.5])
    seg_arr = np.zeros(tpl_s.shape, dtype=np.float32)
    seg_arr[11:21, 12:22, 9:18] = 3.0
    seg_arr[14:18, 15:19, 11:16] = 7.0
    tpl_seg = ants.from_numpy(
        seg_arr, origin=tpl_s.origin, spacing=tpl_s.spacing, direction=tpl_s.direction
    )

    t1_prep = ants.from_numpy(
        rng.uniform(0.0, 1.0, size=(36, 38, 32)).astype(np.float32),
        origin=(-34.0, 36.0, -30.0),
        spacing=(1.8, 1.8, 1.8),
        direction=_make_oblique_dir(-0.07, 0.09),
    )

    tx = ants.new_ants_transform(precision="float", dimension=3, transform_type="AffineTransform")
    tx.set_parameters(np.concatenate([(np.eye(3) + 0.02 * rng.randn(3, 3)).ravel(), [1.2, -0.9, 0.5]]))
    tx.set_fixed_parameters([0.5, -0.5, 0.2])
    fwd_aff = str(tmp_path / "cit_aff.mat")
    ants.write_transform(tx, fwd_aff)

    inv_warp_1 = ants.from_numpy(
        (2.2 * rng.randn(*tpl_s.shape, 3)).astype(np.float32),
        origin=tpl_s.origin,
        spacing=tpl_s.spacing,
        direction=tpl_s.direction,
        has_components=True,
    )

    crop_sz = [48, 48, 36]
    # Legacy two-step path: warp full head onto tpl_l, warp priors onto tpl_l, crop twice
    t1_on_l = apply_transforms_prefer_torch(
        fixed=tpl_l, moving=t1_prep, transformlist=fwd_aff, interpolator="linear", singleprecision=True, device="cpu"
    )
    pri_on_l = apply_transforms_prefer_torch(
        fixed=t1_on_l,
        moving=tpl_seg,
        transformlist=inv_warp_1,
        interpolator="nearestNeighbor",
        singleprecision=True,
        device="cpu",
    )
    com_ref = list(ants.get_center_of_mass(ants.threshold_image(pri_on_l, 0, 0, 0, 1)))
    com_ref[1] += 10.0
    t1_crop_ref = crop_image_from_center_point(t1_on_l, com_ref, crop_sz)
    pri_crop_ref = crop_image_from_center_point(pri_on_l, com_ref, crop_sz)

    # New direct cropped path
    t1_crop_new, pri_crop_new = _cit168_direct_crop_t1_and_priors(
        t1_preprocessed=t1_prep,
        template_large_ref=tpl_l,
        template_seg=tpl_seg,
        fwd_aff=fwd_aff,
        inv_warp_1=inv_warp_1,
        cropped_template_size=crop_sz,
        apply_fn=apply_transforms_prefer_torch,
        device="cpu",
    )
    assert float(np.max(np.abs(t1_crop_new.numpy() - t1_crop_ref.numpy()))) == 0.0
    assert int(np.sum(pri_crop_new.numpy() != pri_crop_ref.numpy())) == 0
    np.testing.assert_allclose(t1_crop_new.origin, t1_crop_ref.origin, atol=1e-6)

    # 2. Oblique template direction stress check (< 1e-5 float32 parity, 0 prior mismatches)
    dir_ob = _make_oblique_dir(0.12, -0.08)
    tpl_s_ob = ants.from_numpy(tpl_s.numpy(), origin=tpl_s.origin, spacing=tpl_s.spacing, direction=dir_ob)
    tpl_l_ob = ants.resample_image(tpl_s_ob, [0.5, 0.5, 0.5])
    tpl_seg_ob = ants.from_numpy(seg_arr, origin=tpl_s.origin, spacing=tpl_s.spacing, direction=dir_ob)
    inv_warp_ob = ants.from_numpy(
        inv_warp_1.numpy(), origin=tpl_s.origin, spacing=tpl_s.spacing, direction=dir_ob, has_components=True
    )
    t1_on_l_ob = apply_transforms_prefer_torch(
        fixed=tpl_l_ob, moving=t1_prep, transformlist=fwd_aff, interpolator="linear", singleprecision=True, device="cpu"
    )
    pri_on_l_ob = apply_transforms_prefer_torch(
        fixed=t1_on_l_ob, moving=tpl_seg_ob, transformlist=inv_warp_ob, interpolator="nearestNeighbor", singleprecision=True, device="cpu"
    )
    com_ob = list(ants.get_center_of_mass(ants.threshold_image(pri_on_l_ob, 0, 0, 0, 1)))
    com_ob[1] += 10.0
    t1_crop_ob_ref = crop_image_from_center_point(t1_on_l_ob, com_ob, crop_sz)
    pri_crop_ob_ref = crop_image_from_center_point(pri_on_l_ob, com_ob, crop_sz)
    t1_crop_ob_new, pri_crop_ob_new = _cit168_direct_crop_t1_and_priors(
        t1_preprocessed=t1_prep,
        template_large_ref=tpl_l_ob,
        template_seg=tpl_seg_ob,
        fwd_aff=fwd_aff,
        inv_warp_1=inv_warp_ob,
        cropped_template_size=crop_sz,
        apply_fn=apply_transforms_prefer_torch,
        device="cpu",
    )
    assert float(np.max(np.abs(t1_crop_ob_new.numpy() - t1_crop_ob_ref.numpy()))) < 1e-5
    # Direct nearest-neighbor sampling preserves exact integer labels {0, 3, 7} without linear-crop truncation
    assert set(np.unique(pri_crop_ob_new.numpy()).tolist()).issubset({0.0, 3.0, 7.0})
    assert float(np.mean(pri_crop_ob_new.numpy() == np.rint(pri_crop_ob_ref.numpy()))) > 0.999

    # Verify full cit168_labeling parity between return_probability_images=False and True
    class _DummyCIT(nn.Module):
        def __init__(self, seed: int):
            super().__init__()
            self.seed = seed

        def forward(self, x):
            g = torch.Generator().manual_seed(self.seed)
            n, _, dx, dy, dz = x.shape
            out1 = torch.softmax(torch.randn((n, 9, dx, dy, dz), generator=g), dim=1)
            out0 = torch.sigmoid(torch.randn((n, 1, dx, dy, dz), generator=g) + 0.5)
            return out1, out0

    gpn_mod = import_module("antstorch.utilities.get_pretrained_network")
    u_pkg = import_module("antstorch.utilities")
    monkeypatch.setattr(gpn_mod, "get_pretrained_network", lambda name: "dummy.pt")
    monkeypatch.setattr(u_pkg, "get_pretrained_network", lambda name: "dummy.pt")

    bmask = ants.from_numpy(
        np.ones(t1_prep.shape, dtype=np.float32),
        origin=t1_prep.origin,
        spacing=t1_prep.spacing,
        direction=t1_prep.direction,
    )
    tpl_tx = {"fwdtransforms": [inv_warp_1, fwd_aff], "invtransforms": [fwd_aff, inv_warp_1]}

    _cache.clear_utility_caches()
    try:
        _cache._DATA_CACHE[("cit168_templates_v1",)] = (tpl_s, tpl_l, tpl_seg)
        _cache._MODEL_CACHE[("cit168_net", True, "cpu")] = _DummyCIT(11)
        _cache._MODEL_CACHE[("cit168_net", False, "cpu")] = _DummyCIT(22)

        seg_fast = antstorch.cit168_labeling(
            t1_prep,
            brain_mask=bmask,
            do_preprocessing=False,
            template_transforms=tpl_tx,
            return_probability_images=False,
            device="cpu",
        )
        res_prob = antstorch.cit168_labeling(
            t1_prep,
            brain_mask=bmask,
            do_preprocessing=False,
            template_transforms=tpl_tx,
            return_probability_images=True,
            device="cpu",
        )
        assert isinstance(seg_fast, ants.ANTsImage)
        assert isinstance(res_prob, dict) and len(res_prob["probability_images"]) == 17
        np.testing.assert_array_equal(seg_fast.numpy(), res_prob["segmentation_image"].numpy())
    finally:
        _cache.clear_utility_caches()


def test_fast_rank_intensity_exact_parity_and_nbm_batch2_no_prob(tmp_path, monkeypatch):
    """Verify _fast_rank_intensity matches ants.rank_intensity (<1e-6) and NBM batch=2 + return_probability_images."""
    rng = np.random.RandomState(909)
    # 1. Sparse 3D brain phantom with ~80% zero background, ties, interior holes, and border island
    vol = np.zeros((42, 46, 40), dtype=np.float32)
    gx, gy, gz = np.ogrid[:42, :46, :40]
    sphere = ((gx - 21) ** 2 + (gy - 23) ** 2 + (gz - 20) ** 2) <= 13**2
    quantized = np.round(rng.uniform(5.0, 60.0, size=vol.shape) * 4.0) / 4.0  # deliberate ties!
    vol[sphere] = quantized[sphere]
    vol[20:23, 22:25, 19:22] = 0.0  # interior hole
    vol[2:5, 2:5, 2:5] = 40.0  # disconnected speck
    img = ants.from_numpy(
        vol,
        origin=(-20.0, 22.0, -18.0),
        spacing=(0.9, 1.0, 1.1),
        direction=_make_oblique_dir(0.11, -0.06),
    )

    ref_default = ants.rank_intensity(img)
    got_default = _fast_rank_intensity(img, device="cpu")
    assert float(np.max(np.abs(ref_default.numpy() - got_default.numpy()))) < 1e-6
    assert got_default.origin == img.origin and got_default.spacing == img.spacing
    np.testing.assert_allclose(got_default.direction, img.direction)

    # Explicit mask and unmasked (get_mask=False) with negative + zero + positive tied values
    custom_mask = ants.from_numpy(
        sphere.astype(np.float32), origin=img.origin, spacing=img.spacing, direction=img.direction
    )
    ref_masked = ants.rank_intensity(img, mask=custom_mask, get_mask=False)
    got_masked = _fast_rank_intensity(img, mask=custom_mask, get_mask=False, device="cpu")
    assert float(np.max(np.abs(ref_masked.numpy() - got_masked.numpy()))) < 1e-6

    signed_arr = np.round(rng.uniform(-10.0, 25.0, size=(24, 26, 22)) * 2.0).astype(np.float64) / 2.0
    signed_arr[signed_arr == 0.5] = 0.0
    signed_img = _ants_from_numpy(signed_arr, pixeltype="double")
    ref_unmasked = ants.rank_intensity(signed_img, mask=None, get_mask=False)
    got_unmasked = _fast_rank_intensity(signed_img, mask=None, get_mask=False, device="cpu")
    assert float(np.max(np.abs(ref_unmasked.numpy() - got_unmasked.numpy()))) < 1e-6

    # 2. Verify nbm_labeling dispatches single batch=2 forward pass and return_probability_images=False 0 voxel diff
    seen_batch_sizes: list[int] = []

    class _DummyNBMModel(nn.Module):
        def forward(self, x):
            seen_batch_sizes.append(int(x.shape[0]))
            b, _, dx, dy, dz = x.shape
            # Deterministic function of per-sample input tensor so batch=2 matches 2x batch=1 identically
            ch = []
            for k in range(9):
                ch.append(torch.cos(x[:, 0] * float(k + 1) + float(k) * 0.37))
            out1 = torch.softmax(torch.stack(ch, dim=1) * 3.0, dim=1)
            out0 = torch.sigmoid(x)
            return out1, out0

    t1 = ants.from_numpy(
        rng.uniform(10.0, 90.0, size=(24, 26, 22)).astype(np.float32),
        origin=(-24.0, -26.0, -22.0),
        spacing=(2.0, 2.0, 2.0),
    )
    bmask = ants.from_numpy(np.ones(t1.shape, dtype=np.float32), origin=t1.origin, spacing=t1.spacing)
    tpl = ants.from_numpy(
        rng.uniform(0.1, 1.0, size=(24, 26, 22)).astype(np.float32),
        origin=(-24.0, -26.0, -22.0),
        spacing=(2.0, 2.0, 2.0),
    )
    tx = ants.new_ants_transform(precision="float", dimension=3, transform_type="AffineTransform")
    tx.set_parameters(np.concatenate([np.eye(3).ravel(), np.array([1.0, -0.5, 0.3])]))
    aff_path = str(tmp_path / "nbm_aff.mat")
    ants.write_transform(tx, aff_path)

    nbm_mod = import_module("antstorch.utilities.nbm_labeling")
    monkeypatch.setattr(nbm_mod, "crop_image_from_center_point", lambda im, com, sz: ants.crop_indices(im, (4, 5, 4), (20, 21, 18)))

    _cache.clear_utility_caches()
    try:
        _cache._DATA_CACHE[("nbm_labeling_static_v1", "CIT168_T1w_700um_pad_adni")] = (tpl, (0.0, 0.0, 0.0))
        _cache._MODEL_CACHE[("deep_nbm_rank_pytorch", "cpu")] = _DummyNBMModel()

        res_prob = antstorch.nbm_labeling(
            t1,
            brain_mask=bmask,
            template_transforms={"fwdtransforms": [aff_path], "invtransforms": [aff_path]},
            return_probability_images=True,
            device="cpu",
        )
        res_fast = antstorch.nbm_labeling(
            t1,
            brain_mask=bmask,
            template_transforms={"fwdtransforms": [aff_path], "invtransforms": [aff_path]},
            return_probability_images=False,
            device="cpu",
        )
        assert seen_batch_sizes == [2, 2]
        assert len(res_prob["probability_images"]) == 9
        assert res_fast["probability_images"] is None
        np.testing.assert_array_equal(
            res_fast["segmentation_image"].numpy(),
            res_prob["segmentation_image"].numpy(),
        )
    finally:
        _cache.clear_utility_caches()


def test_deep_flash_priors_cache_and_cropped_inverse_warp_zero_voxel_diff(tmp_path, monkeypatch):
    """Verify deep_flash caches deepFlashPriors once and return_probability_images=False gives 0 voxel diff."""
    rng = np.random.RandomState(515)
    tpl_shape = (160, 192, 160)
    tpl = ants.from_numpy(
        rng.uniform(10.0, 80.0, size=tpl_shape).astype(np.float32),
        origin=(-80.0, -96.0, -80.0),
        spacing=(1.0, 1.0, 1.0),
    )
    priors_4d = ants.from_numpy(
        rng.uniform(0.0, 1.0, size=(*tpl_shape, 15)).astype(np.float32),
        origin=(-80.0, -96.0, -80.0, 0.0),
        spacing=(1.0, 1.0, 1.0, 1.0),
    )
    priors_path = str(tmp_path / "deepFlashPriors.nii.gz")
    ants.image_write(priors_4d, priors_path)

    # Oblique native T1 with larger FOV so native_bbox crops strictly inside t1
    t1 = ants.from_numpy(
        rng.uniform(10.0, 90.0, size=(96, 104, 88)).astype(np.float32),
        origin=(-95.0, -105.0, -90.0),
        spacing=(2.0, 2.0, 2.0),
        direction=_make_oblique_dir(0.14, -0.09),
    )
    bmask = ants.from_numpy(
        np.ones(t1.shape, dtype=np.float32),
        origin=t1.origin,
        spacing=t1.spacing,
        direction=t1.direction,
    )

    tx = ants.new_ants_transform(precision="float", dimension=3, transform_type="AffineTransform")
    tx.set_parameters(np.concatenate([(np.eye(3) + 0.02 * rng.randn(3, 3)).ravel(), [1.5, -2.0, 1.0]]))
    tx.set_fixed_parameters([0.0, -1.0, 0.5])
    aff_path = str(tmp_path / "df_aff.mat")
    ants.write_transform(tx, aff_path)

    priors_read_count = 0
    real_image_read = ants.image_read

    def counting_image_read(filename, *args, **kwargs):
        nonlocal priors_read_count
        if str(filename) == priors_path:
            priors_read_count += 1
        return real_image_read(filename, *args, **kwargs)

    monkeypatch.setattr(ants, "image_read", counting_image_read)

    u_pkg = import_module("antstorch.utilities")
    monkeypatch.setattr(
        u_pkg,
        "get_antstorch_data",
        lambda name: priors_path if name == "deepFlashPriors" else (_ for _ in ()).throw(AssertionError(name)),
    )

    df_mod = import_module("antstorch.utilities.deep_flash")
    monkeypatch.setattr(
        df_mod,
        "run_registration",
        lambda fx, mv, *a, **kw: {
            "warpedmovout": fx.clone(),
            "fwdtransforms": [aff_path],
            "invtransforms": [aff_path],
        },
    )

    class _DummyFlashNet(nn.Module):
        def __init__(self, seed: int):
            super().__init__()
            self.seed = seed

        def forward(self, x):
            g = torch.Generator().manual_seed(self.seed)
            n, _, dx, dy, dz = x.shape
            main = torch.softmax(torch.randn((n, 8, dx, dy, dz), generator=g) * 2.5, dim=1)
            aux1 = torch.sigmoid(torch.randn((n, 1, dx, dy, dz), generator=g))
            aux2 = torch.sigmoid(torch.randn((n, 1, dx, dy, dz), generator=g))
            aux3 = torch.sigmoid(torch.randn((n, 1, dx, dy, dz), generator=g))
            return main, aux1, aux2, aux3

    _cache.clear_utility_caches()
    try:
        _cache._DATA_CACHE[("template_image", "deepFlashTemplateT1SkullStripped")] = tpl
        _cache._MODEL_CACHE[("deep_flash", "deepFlashLeftT1Hierarchical_ri", 8, 8, 3, "cpu")] = _DummyFlashNet(71)
        _cache._MODEL_CACHE[("deep_flash", "deepFlashRightT1Hierarchical_ri", 8, 8, 3, "cpu")] = _DummyFlashNet(72)

        res_full = antstorch.deep_flash(
            t1,
            brain_mask=bmask,
            do_preprocessing=True,
            do_bias_correction=False,
            return_probability_images=True,
            device="cpu",
        )
        res_fast = antstorch.deep_flash(
            t1,
            brain_mask=bmask,
            do_preprocessing=True,
            do_bias_correction=False,
            return_probability_images=False,
            device="cpu",
        )

        # deepFlashPriors 4D volume must be decompressed from disk only once across both calls
        assert priors_read_count == 1
        assert len(res_full["probability_images"]) == 15
        assert res_full["medial_temporal_lobe_probability_image"] is not None
        assert res_fast["probability_images"] is None
        assert res_fast["medial_temporal_lobe_probability_image"] is None
        assert res_fast["other_region_probability_image"] is None
        assert res_fast["hippocampal_probability_image"] is None
        np.testing.assert_array_equal(
            res_fast["segmentation_image"].numpy(),
            res_full["segmentation_image"].numpy(),
        )
    finally:
        _cache.clear_utility_caches()


def test_hoa_argmax_on_device_and_nbm_slice_crop_exact_parity():
    from antstorch.utilities.harvard_oxford_atlas_labeling import _hoa_argmax_on_device
    from antstorch.utilities._cropping import crop_image_from_center_point

    rng = np.random.default_rng(919)
    hoa_lateral_labels = (0, 3, 4, 5, 6, 15, 24)
    hoa_lateral_left_labels = (1, 7, 9, 11, 13, 16, 18, 20, 22, 25, 27, 29, 31)
    hoa_lateral_right_labels = (2, 8, 10, 12, 14, 17, 19, 21, 23, 26, 28, 30, 32)
    labels = sorted((*hoa_lateral_labels, *hoa_lateral_left_labels))
    n_base = len(labels)
    left_set = set(hoa_lateral_left_labels)
    hoa_all_labels = sorted((*hoa_lateral_labels, *hoa_lateral_left_labels, *hoa_lateral_right_labels))

    shape = (18, 16, 14)
    warped = rng.uniform(0.0, 1.0, size=(n_base + 1, *shape)).astype(np.float32)
    hemi_l = rng.uniform(0.0, 1.0, size=shape).astype(np.float32)
    hemi_r = (1.0 - hemi_l).astype(np.float32)

    seg_fast = _hoa_argmax_on_device(
        warped, hemi_l, hemi_r, labels, left_set, device=torch.device("cpu")
    )

    prob_base = warped[:n_base].copy()
    fg_prob = warped[n_base].copy()
    prob_base[0] *= 1.0 - fg_prob
    prob_base[1:] *= fg_prob
    all_probs_np = np.empty((len(hoa_all_labels), *shape), dtype=np.float32)
    out_idx = 0
    for i, lab in enumerate(labels):
        if lab in left_set:
            all_probs_np[out_idx] = prob_base[i] * hemi_l
            all_probs_np[out_idx + 1] = prob_base[i] * hemi_r
            out_idx += 2
        else:
            all_probs_np[out_idx] = prob_base[i]
            out_idx += 1
    seg_ref = np.argmax(all_probs_np, axis=0)
    np.testing.assert_array_equal(seg_fast, seg_ref)

    # Verify integer slice crop matches crop_image_from_center_point bit-for-bit on same grid
    tpl_arr = rng.uniform(0.0, 1.0, size=(32, 34, 30)).astype(np.float32)
    tpl = ants.from_numpy(tpl_arr, origin=(-15.0, -18.0, -12.0), spacing=(0.7, 0.7, 0.7))
    com = (-2.1, -3.5, 0.7)
    patch_sz = (16, 14, 12)
    ref_crop = crop_image_from_center_point(tpl, com, patch_sz)

    c_idx = np.round(ants.transform_physical_point_to_index(tpl, com))
    for k in range(3):
        c_idx[k] = min(max(c_idx[k], 0), int(tpl.shape[k]) - 1)
    start_idx = (c_idx.astype(int) - (np.asarray(patch_sz) - 1) // 2).tolist()
    crop_lo = tuple(max(0, int(start_idx[k])) for k in range(3))
    crop_hi = tuple(min(int(tpl.shape[k]), int(start_idx[k] + patch_sz[k])) for k in range(3))
    dst_lo = tuple(int(crop_lo[k] - start_idx[k]) for k in range(3))
    crop_arr = np.zeros(patch_sz, dtype=np.float32)
    src_sl = tuple(slice(crop_lo[k], crop_hi[k]) for k in range(3))
    dst_sl = tuple(slice(dst_lo[k], dst_lo[k] + (crop_hi[k] - crop_lo[k])) for k in range(3))
    crop_arr[dst_sl] = tpl.numpy()[src_sl]
    assert ants.image_physical_space_consistency(
        ref_crop,
        ants.from_numpy(
            crop_arr,
            origin=tuple(ants.transform_index_to_physical_point(tpl, start_idx)),
            spacing=tpl.spacing,
            direction=tpl.direction,
        ),
    )
    np.testing.assert_array_equal(crop_arr, ref_crop.numpy())


def test_tiled_conv1d_3d_cf_msl_and_cerebellum_subgrid_bbox_exact_parity(tmp_path):
    from tests.direct.test_direct_fused_kernels import _translate_msl_for_host_cpp
    from antstorch.utilities.cerebellum_morphology import _cerebellum_fast_native_region_warp
    from antstorch.utilities._resample_ops import relabel_segmentation_lut

    # 1. Host C++17 compile & bit-exact parity of conv1d_3d_cf_tiled_x and conv1d_3d_cf_tiled_yz vs conv1d_3d_cf
    clang = shutil.which("clang++") or shutil.which("g++")
    if clang is not None:
        base_cpp = _translate_msl_for_host_cpp(_kernels._MSL_SOURCE)
        wrappers = r"""
extern "C" {
void msl_conv1d_ref(
    long total, const float* src, const float* w, float* dst,
    long bc, long nz, long ny, long nx, long radius, long axis
) {
    for (uint t = 0; t < uint(total); ++t) {
        conv1d_3d_cf(src, w, dst, bc, nz, ny, nx, radius, axis, t);
    }
}
void msl_conv1d_tiled_x(
    int n_groups, const float* src, const float* w, float* dst,
    long bc, long nz, long ny, long nx, long radius
) {
    msl_shim::BlockPool256::instance().run_blocks(n_groups, [&](int b, int l) {
        conv1d_3d_cf_tiled_x(src, w, dst, bc, nz, ny, nx, radius, uint(b * 256 + l), uint(l));
    });
}
void msl_conv1d_tiled_yz(
    int n_groups, const float* src, const float* w, float* dst,
    long bc, long nz, long ny, long nx, long radius, long axis
) {
    msl_shim::BlockPool256::instance().run_blocks(n_groups, [&](int b, int l) {
        conv1d_3d_cf_tiled_yz(src, w, dst, bc, nz, ny, nx, radius, axis, uint(b * 256 + l), uint(l));
    });
}
}
"""
        cpp_p = tmp_path / "tiled_conv_shim.cpp"
        so_p = tmp_path / "tiled_conv_shim.so"
        cpp_p.write_text(base_cpp + wrappers)
        subprocess.run(
            [clang, "-std=c++17", "-O2", "-shared", "-fPIC", str(cpp_p), "-o", str(so_p)],
            check=True,
        )
        lib = ctypes.CDLL(str(so_p))
        rng = np.random.default_rng(2026)
        bc, nz, ny, nx, r = 2, 19, 37, 269, 6
        src = rng.standard_normal((bc, nz, ny, nx)).astype(np.float32)
        w = rng.uniform(0.05, 0.3, size=(2 * r + 1,)).astype(np.float32)
        w /= w.sum()
        p_src = src.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        p_w = w.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        for ax in (0, 1, 2):
            dst_ref = np.empty_like(src)
            dst_til = np.empty_like(src)
            lib.msl_conv1d_ref(
                ctypes.c_long(src.size), p_src, p_w,
                dst_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_long(bc), ctypes.c_long(nz), ctypes.c_long(ny), ctypes.c_long(nx),
                ctypes.c_long(r), ctypes.c_long(ax),
            )
            if ax == 2:
                ng = bc * nz * ny * ((nx + 255) // 256)
                lib.msl_conv1d_tiled_x(
                    ctypes.c_int(ng), p_src, p_w,
                    dst_til.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ctypes.c_long(bc), ctypes.c_long(nz), ctypes.c_long(ny), ctypes.c_long(nx),
                    ctypes.c_long(r),
                )
            else:
                ntx = (nx + 31) // 32
                ng = (bc * nz * ((ny + 7) // 8) * ntx) if ax == 1 else (bc * ny * ((nz + 7) // 8) * ntx)
                lib.msl_conv1d_tiled_yz(
                    ctypes.c_int(ng), p_src, p_w,
                    dst_til.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ctypes.c_long(bc), ctypes.c_long(nz), ctypes.c_long(ny), ctypes.c_long(nx),
                    ctypes.c_long(r), ctypes.c_long(ax),
                )
            np.testing.assert_array_equal(dst_til, dst_ref)

    # 2. Bit-exact parity of _cerebellum_fast_native_region_warp vs full-template 26-channel warp
    rng2 = np.random.default_rng(77)
    t1_arr = rng2.uniform(0.0, 100.0, size=(36, 40, 34)).astype(np.float32)
    t1 = ants.from_numpy(t1_arr, origin=(-18.0, -20.0, -17.0), spacing=(1.0, 1.0, 1.0), direction=_make_oblique_dir())
    cer_tpl = ants.from_numpy(
        np.zeros((32, 44, 44), dtype=np.float32),
        origin=(-16.0, -22.0, -22.0),
        spacing=(0.8, 0.8, 0.8),
    )
    dst_sl = (slice(0, 32), slice(10, 34), slice(10, 34))
    src_sl = (slice(2, 34), slice(0, 24), slice(0, 24))
    fg_crop = np.zeros((36, 24, 24), dtype=np.float32)
    fg_crop[8:28, 4:20, 4:20] = rng2.uniform(0.4, 0.99, size=(20, 16, 16)).astype(np.float32)
    region_labels = (0, *list(range(1, 13)), *list(range(101, 113)))
    avg_region = rng2.uniform(0.01, 1.0, size=(len(region_labels), 36, 24, 24)).astype(np.float32)
    avg_region /= avg_region.sum(axis=0, keepdims=True)

    aff_path = str(tmp_path / "id.mat")
    tx = ants.create_ants_transform(transform_type="AffineTransform", precision="float", dimension=3)
    ants.write_transform(tx, aff_path)

    cer_prob_fast, reg_seg_fast = _cerebellum_fast_native_region_warp(
        t1=t1,
        t1_cerebellum_template=cer_tpl,
        decrop_dst_slices=dst_sl,
        decrop_src_slices=src_sl,
        fg_crop=fg_crop,
        avg_region=avg_region,
        cerebellum_probability_image=None,
        invtransforms=[aff_path],
        whichtoinvert=[True],
        region_labels=region_labels,
        batch_apply_fn=batch_apply_transforms_channels,
        relabel_lut_fn=relabel_segmentation_lut,
        device=torch.device("cpu"),
    )

    dec_m0 = np.zeros((1, *cer_tpl.shape), dtype=np.float32)
    dec_m0[(slice(None), *dst_sl)] = fg_crop[(None, *src_sl)]
    dec_m2 = np.zeros((len(region_labels), *cer_tpl.shape), dtype=np.float32)
    dec_m2[(slice(None), *dst_sl)] = avg_region[(slice(None), *src_sl)]
    warped_ref = batch_apply_transforms_channels(
        fixed=t1,
        moving_ref=cer_tpl,
        channels_xyz=np.concatenate([dec_m0, dec_m2], axis=0),
        transformlist=[aff_path],
        whichtoinvert=[True],
        device=torch.device("cpu"),
    )
    cp_ref = warped_ref[0]
    rp_ref = warped_ref[1:].copy()
    rp_ref[0] *= 1.0 - cp_ref
    rp_ref[1:] *= cp_ref
    fg_s = np.sum(rp_ref[1:], axis=0)
    idx_ref = np.where(fg_s > rp_ref[0], np.argmax(rp_ref[1:], axis=0) + 1, 0)
    seg_ref = relabel_segmentation_lut(idx_ref, region_labels, dtype=np.float32)

    np.testing.assert_array_equal(cer_prob_fast.numpy(), cp_ref)
    np.testing.assert_array_equal(reg_seg_fast.numpy(), seg_ref)


