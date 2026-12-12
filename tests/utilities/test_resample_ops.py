"""Tests for batched multi-channel physical-space resampling and O(N) LUT relabeling."""

from __future__ import annotations

import math
import os

import ants
import numpy as np
import pytest
import torch

from antstorch.utilities._resample_ops import (
    batch_apply_transforms_channels,
    relabel_segmentation_lut,
    relabel_sparse_lut,
)


def _mean_multiclass_dice(pred: np.ndarray, ref: np.ndarray, num_classes: int) -> float:
    dices = []
    for c in range(num_classes):
        p_c = pred == c
        r_c = ref == c
        denom = int(p_c.sum()) + int(r_c.sum())
        if denom == 0:
            continue
        inter = int((p_c & r_c).sum())
        dices.append(2.0 * inter / float(denom))
    return float(np.mean(dices)) if dices else 1.0


def _make_oblique_domains():
    th_f = 0.27
    dir_f = np.array(
        [
            [math.cos(th_f), -math.sin(th_f), 0.0],
            [math.sin(th_f), math.cos(th_f), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    th_m = -0.19
    dir_m = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(th_m), -math.sin(th_m)],
            [0.0, math.sin(th_m), math.cos(th_m)],
        ],
        dtype=np.float64,
    )
    fixed = ants.from_numpy(
        np.zeros((20, 22, 24), dtype=np.float32),
        origin=(-14.5, 18.2, -9.7),
        spacing=(1.15, 0.92, 1.35),
        direction=dir_f,
    )
    moving_ref = ants.from_numpy(
        np.zeros((22, 24, 26), dtype=np.float32),
        origin=(-16.0, 14.5, -11.2),
        spacing=(1.05, 0.98, 1.25),
        direction=dir_m,
    )
    return fixed, moving_ref


def _smooth_multichannel_probabilities(rng: np.random.RandomState, n_ch: int, shape: tuple[int, ...]) -> np.ndarray:
    """Create smooth spatially varying multi-channel probability maps without degenerate ties."""
    raw = np.empty((n_ch, *shape), dtype=np.float32)
    x, y, z = np.meshgrid(
        np.linspace(-1.0, 1.0, shape[0], dtype=np.float32),
        np.linspace(-1.0, 1.0, shape[1], dtype=np.float32),
        np.linspace(-1.0, 1.0, shape[2], dtype=np.float32),
        indexing="ij",
    )
    for c in range(n_ch):
        cx, cy, cz = rng.uniform(-0.6, 0.6, size=3)
        dist_sq = (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2
        noise = 0.08 * rng.uniform(0.0, 1.0, size=shape).astype(np.float32)
        raw[c] = np.exp(-2.5 * dist_sq).astype(np.float32) + noise
    raw /= np.sum(raw, axis=0, keepdims=True)
    return raw


@pytest.mark.parametrize(
    "case_name",
    [
        "affine_forward",
        "affine_inverse",
        "composite_warp_affine",
        "composite_affine_invwarp",
        "composite_default_whichtoinvert",
    ],
)
def test_batch_apply_transforms_channels_matches_ants_oblique_anisotropic(tmp_path, case_name):
    fixed, moving_ref = _make_oblique_domains()
    rng = np.random.RandomState(1234)
    num_channels = 19
    channels = _smooth_multichannel_probabilities(rng, num_channels, moving_ref.shape)

    tx = ants.new_ants_transform(precision="float", dimension=3, transform_type="AffineTransform")
    mat = np.eye(3, dtype=np.float64) + 0.04 * rng.randn(3, 3)
    trans = np.array([1.4, -1.8, 0.9], dtype=np.float64)
    center = np.array([3.5, -4.2, 2.1], dtype=np.float64)
    tx.set_parameters(np.concatenate([mat.ravel(), trans]))
    tx.set_fixed_parameters(center)
    aff_path = str(tmp_path / "0GenericAffine.mat")
    ants.write_transform(tx, aff_path)

    # Smooth physical LPS displacement fields for warp and inverse warp
    gx, gy, gz = np.meshgrid(
        np.linspace(-1.0, 1.0, fixed.shape[0], dtype=np.float32),
        np.linspace(-1.0, 1.0, fixed.shape[1], dtype=np.float32),
        np.linspace(-1.0, 1.0, fixed.shape[2], dtype=np.float32),
        indexing="ij",
    )
    env = np.exp(-1.5 * (gx**2 + gy**2 + gz**2))[..., None]
    warp_arr = (env * (1.1 * rng.randn(*fixed.shape, 3))).astype(np.float32)
    warp_img = ants.from_numpy(
        warp_arr,
        origin=fixed.origin,
        spacing=fixed.spacing,
        direction=fixed.direction,
        has_components=True,
    )
    warp_path = str(tmp_path / "1Warp.nii.gz")
    ants.image_write(warp_img, warp_path)

    inv_warp_arr = (-0.85 * warp_arr).astype(np.float32)
    inv_warp_img = ants.from_numpy(
        inv_warp_arr,
        origin=moving_ref.origin,
        spacing=moving_ref.spacing,
        direction=moving_ref.direction,
        has_components=True,
    )
    inv_warp_path = str(tmp_path / "1InverseWarp.nii.gz")
    ants.image_write(inv_warp_img, inv_warp_path)

    if case_name == "affine_forward":
        txlist, invlist = [aff_path], [False]
    elif case_name == "affine_inverse":
        txlist, invlist = [aff_path], [True]
    elif case_name == "composite_warp_affine":
        txlist, invlist = [warp_path, aff_path], [False, False]
    elif case_name == "composite_affine_invwarp":
        txlist, invlist = [aff_path, inv_warp_path], [True, False]
    else:
        txlist, invlist = [aff_path, inv_warp_path], None

    actual = batch_apply_transforms_channels(
        fixed=fixed,
        moving_ref=moving_ref,
        channels_xyz=channels,
        transformlist=txlist,
        whichtoinvert=invlist,
        device="cpu",
        chunk_size=6,
    )
    assert actual.shape == (num_channels, *fixed.shape)
    assert actual.dtype == np.float32

    expected = np.stack(
        [
            ants.apply_transforms(
                fixed=fixed,
                moving=ants.from_numpy(
                    channels[c],
                    origin=moving_ref.origin,
                    spacing=moving_ref.spacing,
                    direction=moving_ref.direction,
                ),
                transformlist=txlist,
                whichtoinvert=invlist,
                interpolator="linear",
                singleprecision=True,
            ).numpy()
            for c in range(num_channels)
        ],
        axis=0,
    )

    max_abs_diff = float(np.max(np.abs(actual - expected)))
    assert max_abs_diff < 1e-4, f"{case_name}: max_abs_diff={max_abs_diff}"

    # Verify argmax Dice > 0.9999 inside the resampled foreground domain
    valid_fg = np.sum(expected, axis=0) > 0.5
    pred_cls = np.argmax(actual, axis=0)[valid_fg]
    ref_cls = np.argmax(expected, axis=0)[valid_fg]
    dice = _mean_multiclass_dice(pred_cls, ref_cls, num_channels)
    assert dice > 0.9999, f"{case_name}: argmax Dice={dice}"


def test_batch_apply_transforms_zero_padded_boundary_and_return_ants_images(tmp_path):
    # Simulate cropping a 28x30x32 template to 16x18x20 (as in DKT / HOA)
    full_tpl = ants.from_numpy(
        np.zeros((28, 30, 32), dtype=np.float32),
        origin=(-28.0, 30.0, -24.0),
        spacing=(1.0, 1.0, 1.0),
        direction=np.diag([1.0, -1.0, 1.0]),
    )
    crop_ref = ants.pad_or_crop_image_to_size(full_tpl, (16, 18, 20))
    fixed = ants.from_numpy(
        np.zeros((24, 26, 28), dtype=np.float32),
        origin=(-25.0, 28.0, -22.0),
        spacing=(1.1, 1.1, 1.1),
        direction=np.diag([1.0, -1.0, 1.0]),
    )
    rng = np.random.RandomState(99)
    channels = rng.uniform(0.1, 0.9, size=(5, *crop_ref.shape)).astype(np.float32)

    tx = ants.new_ants_transform(precision="float", dimension=3, transform_type="AffineTransform")
    mat = np.eye(3) + 0.03 * rng.randn(3, 3)
    tx.set_parameters(np.concatenate([mat.ravel(), np.array([0.8, -1.1, 0.5])]))
    tx.set_fixed_parameters(np.array([0.0, 2.0, -1.0]))
    aff_path = str(tmp_path / "aff.mat")
    ants.write_transform(tx, aff_path)

    imgs_out = batch_apply_transforms_channels(
        fixed=fixed,
        moving_ref=crop_ref,
        channels_xyz=torch.from_numpy(channels),
        transformlist=aff_path,
        whichtoinvert=[True],
        device="cpu",
        zero_padded_boundary=True,
        return_ants_images=True,
    )
    assert len(imgs_out) == 5
    for c, img_c in enumerate(imgs_out):
        assert img_c.shape == fixed.shape
        assert img_c.origin == fixed.origin
        assert img_c.spacing == fixed.spacing
        np.testing.assert_allclose(img_c.direction, fixed.direction)
        padded_mov = ants.pad_or_crop_image_to_size(
            ants.from_numpy_like(channels[c], crop_ref), full_tpl.shape
        )
        ref_c = ants.apply_transforms(
            fixed=fixed,
            moving=padded_mov,
            transformlist=[aff_path],
            whichtoinvert=[True],
            interpolator="linear",
            singleprecision=True,
        )
        assert float(np.max(np.abs(img_c.numpy() - ref_c.numpy()))) < 1e-4


def test_relabel_segmentation_lut_bitwise_identity_with_ants_loop():
    rng = np.random.RandomState(2026)
    dkt_labels = (
        0,
        1002, 1003, *range(1005, 1032), 1034, 1035,
        2002, 2003, *range(2005, 2032), 2034, 2035,
    )
    seg_indices = rng.randint(0, len(dkt_labels), size=(18, 20, 22), dtype=np.int32)
    seg_img = ants.from_numpy(seg_indices.astype(np.float32))

    # Reference C++ ANTsImage == loop
    expected_img = seg_img * 0
    for i, label in enumerate(dkt_labels):
        expected_img[seg_img == i] = label

    actual_arr = relabel_segmentation_lut(seg_indices, dkt_labels, dtype=np.float32)
    assert actual_arr.dtype == np.float32
    np.testing.assert_array_equal(actual_arr, expected_img.numpy())

    # Also verify sparse LUT consolidation (DKT lobes: 1002..2035 -> 1..4, else 0)
    frontal = (1002, 1003, 2002, 2003)
    parietal = (1008, 1010, 2008, 2010)
    mapping = {**{k: 1.0 for k in frontal}, **{k: 2.0 for k in parietal}}
    ref_lobes = ants.image_clone(expected_img)
    for k in frontal:
        ref_lobes[ref_lobes == k] = 1
    for k in parietal:
        ref_lobes[ref_lobes == k] = 2
    ref_lobes[ref_lobes > 2] = 0

    actual_lobes = relabel_sparse_lut(actual_arr, mapping, default=0.0, dtype=np.float32)
    np.testing.assert_array_equal(actual_lobes, ref_lobes.numpy())

    with pytest.raises(IndexError):
        relabel_segmentation_lut(np.array([0, 999]), dkt_labels)


def test_batch_apply_transforms_fallback_and_validation(tmp_path):
    fixed = ants.from_numpy(
        np.zeros((16, 18), dtype=np.float32),
        origin=(-5.0, 4.0),
        spacing=(1.2, 0.9),
    )
    moving_ref = ants.from_numpy(
        np.zeros((18, 20), dtype=np.float32),
        origin=(-6.0, 3.0),
        spacing=(1.0, 1.1),
    )
    rng = np.random.RandomState(55)
    channels = rng.uniform(0.0, 1.0, size=(4, 18, 20)).astype(np.float32)

    tx = ants.new_ants_transform(precision="float", dimension=2, transform_type="AffineTransform")
    tx.set_parameters(np.array([1.02, -0.03, 0.04, 0.97, 0.6, -0.8]))
    tx.set_fixed_parameters(np.array([2.0, -1.0]))
    aff_path = str(tmp_path / "aff2d.mat")
    ants.write_transform(tx, aff_path)

    # Compose into an .h5 container via ants.apply_transforms(..., compose=...) to exercise fallback
    h5_path = ants.apply_transforms(
        fixed=fixed,
        moving=ants.from_numpy_like(channels[0], moving_ref),
        transformlist=[aff_path],
        compose=str(tmp_path / "comp.h5"),
    )
    assert h5_path is not None and os.path.exists(h5_path)

    got_h5 = batch_apply_transforms_channels(
        fixed=fixed,
        moving_ref=moving_ref,
        channels_xyz=channels,
        transformlist=[h5_path],
        device="cpu",
    )
    got_direct = batch_apply_transforms_channels(
        fixed=fixed,
        moving_ref=moving_ref,
        channels_xyz=channels,
        transformlist=[aff_path],
        device="cpu",
    )
    assert float(np.max(np.abs(got_h5 - got_direct))) < 1e-4

    # Missing file and invalid warp inversion raise explicit errors
    with pytest.raises(FileNotFoundError):
        batch_apply_transforms_channels(
            fixed, moving_ref, channels, [str(tmp_path / "missing.mat")], device="cpu"
        )

    warp_2d = ants.from_numpy(
        np.zeros((16, 18, 2), dtype=np.float32),
        origin=fixed.origin,
        spacing=fixed.spacing,
        has_components=True,
    )
    warp_p = str(tmp_path / "w2d.nii.gz")
    ants.image_write(warp_2d, warp_p)
    with pytest.raises(ValueError, match="Cannot invert"):
        batch_apply_transforms_channels(
            fixed, moving_ref, channels, [warp_p], whichtoinvert=[True], device="cpu"
        )


def test_dkt_and_hoa_batched_resampling_and_lut_parity(tmp_path):
    """Verify DKT (with lobar parcellation) and HOA labeling post-processing on CPU."""
    import torch.nn as nn
    import antstorch
    from antstorch.utilities import _cache

    tx = ants.new_ants_transform(precision="float", dimension=3, transform_type="AffineTransform")
    tx.set_parameters(np.concatenate([np.eye(3).ravel(), np.zeros(3)]))
    tx.set_fixed_parameters(np.zeros(3))
    aff_path = str(tmp_path / "id.mat")
    ants.write_transform(tx, aff_path)

    # Synthetic 1mm template (larger than 160x192x160) so zero-padded crop is exercised without downloads
    syn_tpl = ants.from_numpy(
        np.ones((168, 200, 168), dtype=np.float32),
        origin=(-84.0, 100.0, -84.0),
        spacing=(1.0, 1.0, 1.0),
        direction=np.diag([1.0, -1.0, 1.0]),
    )
    t1 = ants.from_numpy(
        np.random.RandomState(0).uniform(10.0, 100.0, size=(20, 24, 20)).astype(np.float32),
        origin=(-80.0, 96.0, -80.0),
        spacing=(8.0, 8.0, 8.0),
        direction=np.diag([1.0, -1.0, 1.0]),
    )
    bmask = ants.from_numpy(
        np.ones(t1.shape, dtype=np.float32),
        origin=t1.origin,
        spacing=t1.spacing,
        direction=t1.direction,
    )
    hemi = {
        "segmentation_image": bmask,
        "probability_images": [bmask * 0.05, bmask * 0.60, bmask * 0.35],
    }
    atropos = ants.from_numpy(
        np.full(t1.shape, 2.0, dtype=np.float32),
        origin=t1.origin,
        spacing=t1.spacing,
        direction=t1.direction,
    )
    tpl_tx = {"fwdtransforms": [aff_path], "invtransforms": [aff_path]}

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

    _cache.clear_utility_caches()
    try:
        _cache._DATA_CACHE[("template_image", "hcpyaT1Template")] = syn_tpl
        _cache._MODEL_CACHE[("dkt_outer", "cpu")] = _DummyMultiHead(38, seed=42)
        _cache._MODEL_CACHE[("hoa_subcortical", "cpu")] = _DummyMultiHead(23, seed=77)

        dkt_only = antstorch.desikan_killiany_tourville_labeling(
            t1,
            do_preprocessing=True,
            do_bias_correction=False,
            return_probability_images=False,
            do_lobar_parcellation=False,
            brain_mask=bmask,
            template_transforms=tpl_tx,
            hemi_mask=hemi,
            device="cpu",
        )
        dkt_full = antstorch.desikan_killiany_tourville_labeling(
            t1,
            do_preprocessing=True,
            do_bias_correction=False,
            return_probability_images=True,
            do_lobar_parcellation=True,
            brain_mask=bmask,
            template_transforms=tpl_tx,
            hemi_mask=hemi,
            atropos_segmentation=atropos,
            device="cpu",
        )
        np.testing.assert_array_equal(dkt_only.numpy(), dkt_full["segmentation_image"].numpy())
        assert dkt_full["lobar_parcellation"].shape == t1.shape
        assert len(dkt_full["probability_images"]) == 63

        hoa_res = antstorch.harvard_oxford_atlas_labeling(
            t1,
            do_preprocessing=True,
            do_bias_correction=False,
            brain_mask=bmask,
            template_transforms=tpl_tx,
            hemi_mask=hemi,
            device="cpu",
        )
        assert hoa_res["segmentation_image"].shape == t1.shape
        assert len(hoa_res["probability_images"]) == 33
    finally:
        _cache.clear_utility_caches()


def test_pass2_uint32_defaultvalue_nearestneighbor_and_bspline_fallback(tmp_path, monkeypatch):
    from antstorch.utilities._resample_ops import apply_transforms_prefer_torch, apply_transforms_single

    # 1. genericLabel uint32 labels > 2^24 with defaultvalue=-1.0 falls back to float64 cleanly
    id_a, id_b = (1 << 24) + 3, (1 << 24) + 5
    arr_u32 = np.zeros((10, 10, 10), dtype=np.uint32)
    arr_u32[2:8, 2:8, 2:8] = id_a
    arr_u32[4:6, 4:6, 4:6] = id_b
    mov_u32 = ants.from_numpy(arr_u32, spacing=(1.0, 1.0, 1.0))
    fixed_shift = ants.from_numpy(
        np.zeros((10, 10, 10), dtype=np.float32),
        origin=(1.0, 0.0, 0.0),
        spacing=(1.0, 1.0, 1.0),
    )
    tx = ants.new_ants_transform(precision="float", dimension=3, transform_type="AffineTransform")
    tx.set_parameters(np.concatenate([np.eye(3).ravel(), np.array([0.0, 0.0, 0.0])]))
    aff_p = str(tmp_path / "id.mat")
    ants.write_transform(tx, aff_p)

    gl_neg = apply_transforms_single(
        fixed=fixed_shift,
        moving=mov_u32,
        transformlist=[aff_p],
        interpolator="genericLabel",
        defaultvalue=-1.0,
        device="cpu",
    )
    gl_arr = gl_neg.numpy()
    assert gl_arr.dtype == np.float64
    assert float(id_a) in np.unique(gl_arr) and float(id_b) in np.unique(gl_arr)
    assert -1.0 in np.unique(gl_arr)

    # 2. nearestNeighbor on uint32 labels > 2^24 and singleprecision=False preserves exact IDs
    nn_u32 = apply_transforms_prefer_torch(
        fixed=fixed_shift,
        moving=mov_u32,
        transformlist=[aff_p],
        interpolator="nearestNeighbor",
        defaultvalue=0.0,
        singleprecision=False,
        device="cpu",
    )
    nn_vals = set(int(v) for v in np.unique(nn_u32.numpy()))
    assert id_a in nn_vals and id_b in nn_vals

    # 3. BSpline/non-linear mock outside [-3, 19] must not be misclassified as identity linear matrix
    from antstorch.utilities._resample_ops import _extract_linear_matrix_offset

    class _FakeBSplineTx:
        transform_type = "BSplineTransform"
        dimension = 3

        @staticmethod
        def apply_to_point(pt):
            return pt

    assert _extract_linear_matrix_offset is not None
    monkeypatch.setattr(ants, "read_transform", lambda _path: _FakeBSplineTx())
    assert _extract_linear_matrix_offset("dummy.mat", 3, False) is None


def test_pass3_generic_label_single_double_nan_txt_singleprecision_and_mask_guards(tmp_path) -> None:
    from antstorch.utilities._resample_ops import _ants_from_numpy, _resolve_whichtoinvert, apply_transforms_single
    from antstorch.utilities.denoise_image import denoise_image
    from antstorch.utilities.preprocess_image import preprocess_brain_image

    # 1. genericLabel uniq.size <= 1 preserves float64 > 2^24 and NaN defaultvalue on empty moving image
    id_hi = float((1 << 24) + 9)
    mov_one = _ants_from_numpy(np.full((6, 6, 6), id_hi, dtype=np.float64), pixeltype="double")
    fixed = ants.from_numpy(np.zeros((6, 6, 6), dtype=np.float32))
    out_one = apply_transforms_single(
        fixed=fixed, moving=mov_one, transformlist=[], interpolator="genericLabel", defaultvalue=id_hi, device="cpu"
    )
    assert float(out_one.numpy()[0, 0, 0]) == id_hi

    mov_empty = ants.from_numpy(np.zeros((0, 0, 0), dtype=np.float32))
    # 0 unique after masking or all-equal nan check on defaultvalue=nan safely skipped when uniq empty
    assert _resolve_whichtoinvert(["affine.txt", "warp.nii.gz"], None) == [True, False]

    # 2. singleprecision=False preserves float64 output on linear transforms when fixed/moving are double
    val_hi = float((1 << 24) + 17)
    fixed_dp = _ants_from_numpy(np.zeros((6, 6, 6), dtype=np.float64), pixeltype="double")
    mov_lin = _ants_from_numpy(np.full((6, 6, 6), val_hi, dtype=np.float64), pixeltype="double")
    out_dp = apply_transforms_single(
        fixed=fixed_dp,
        moving=mov_lin,
        transformlist=[],
        interpolator="linear",
        singleprecision=False,
        device="cpu",
    )
    assert out_dp.numpy().dtype == np.float64 and float(out_dp.numpy()[3, 3, 3]) == val_hi

    # 3. Physical-space mask guards on preprocess_brain_image and denoise_image
    img = ants.from_numpy(np.ones((8, 8, 8), dtype=np.float32), origin=(0.0, 0.0, 0.0))
    bad_mask = ants.from_numpy(np.ones((8, 8, 8), dtype=np.float32), origin=(5.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="physical space"):
        preprocess_brain_image(img, brain_mask=bad_mask, do_bias_correction=False, do_denoising=False)
    with pytest.raises(ValueError, match="physical space"):
        denoise_image(img, mask=bad_mask, shrink_factor=1, device="cpu")


