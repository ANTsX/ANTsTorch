"""Comprehensive verification of native PyTorch SIAM architecture, geometry, cropping, cache, and distillation."""

from __future__ import annotations

import builtins
import importlib.util
import itertools
import json
from pathlib import Path
import time

import ants
import numpy as np
import pytest
from skimage.transform import resize as skimage_resize
import torch

from antstorch.siam import (
    PlainConvUNet,
    ResidualEncoderUNet,
    build_siam_network_from_plans,
    build_slim_siam_student,
    canonical_zyx_to_native_image,
    clear_siam_cache,
    compute_head_foreground_bbox,
    distill_siam_student,
    get_siam_cache_stats,
    image_to_canonical_zyx,
    load_siam_checkpoint_weights,
    predict_siam_canonical_zyx,
    resample_data_on_device,
    resolve_siam_precision,
)
from antstorch.utilities.siam_labeling import siam_labeling


def _make_plans(
    arch_type: str = "PlainConvUNet",
    features_per_stage: list[int] | None = None,
    patch_size: list[int] | None = None,
    spacing: list[float] | None = None,
) -> tuple[dict, dict]:
    feats = features_per_stage or [8, 16, 32]
    n_stages = len(feats)
    strides = [[1, 1, 1]] + [[2, 2, 2]] * (n_stages - 1)
    if arch_type == "PlainConvUNet":
        net_cls = "dynamic_network_architectures.architectures.unet.PlainConvUNet"
        stage_kw = {"n_conv_per_stage": [2] * n_stages}
    else:
        net_cls = "dynamic_network_architectures.architectures.unet.ResidualEncoderUNet"
        stage_kw = {"n_blocks_per_stage": [1] + [2] * (n_stages - 1)}

    configuration = {
        "data_identifier": "nnUNetPlans_3d_fullres",
        "preprocessor_name": "DefaultPreprocessor",
        "batch_size": 1,
        "patch_size": patch_size or [16, 16, 16],
        "spacing": spacing or [0.75, 0.75, 0.75],
        "normalization_schemes": ["ZScoreNormalization"],
        "use_mask_for_norm": [False],
        "resampling_fn_data": "resample_data_or_seg_to_shape",
        "resampling_fn_seg": "resample_data_or_seg_to_shape",
        "resampling_fn_probabilities": "resample_data_or_seg_to_shape",
        "resampling_fn_data_kwargs": {
            "is_seg": False,
            "order": 3,
            "order_z": 0,
            "force_separate_z": None,
        },
        "resampling_fn_seg_kwargs": {
            "is_seg": True,
            "order": 1,
            "order_z": 0,
            "force_separate_z": None,
        },
        "resampling_fn_probabilities_kwargs": {
            "is_seg": False,
            "order": 1,
            "order_z": 0,
            "force_separate_z": None,
        },
        "architecture": {
            "network_class_name": net_cls,
            "arch_kwargs": {
                "n_stages": n_stages,
                "features_per_stage": feats,
                "conv_op": "torch.nn.modules.conv.Conv3d",
                "kernel_sizes": [[3, 3, 3]] * n_stages,
                "strides": strides,
                "n_conv_per_stage_decoder": [1] * (n_stages - 1),
                "conv_bias": True,
                "norm_op": "torch.nn.modules.instancenorm.InstanceNorm3d",
                "norm_op_kwargs": {"eps": 1e-5, "affine": True},
                "dropout_op": None,
                "dropout_op_kwargs": None,
                "nonlin": "torch.nn.LeakyReLU",
                "nonlin_kwargs": {"inplace": True},
                **stage_kw,
            },
        },
    }
    plans = {
        "dataset_name": "Dataset108_SIAM",
        "plans_name": "nnUNetPlans",
        "image_reader_writer": "SimpleITKIO",
        "transpose_forward": [0, 1, 2],
        "transpose_backward": [0, 1, 2],
        "configurations": {"3d_fullres": configuration},
        "foreground_intensity_properties_per_channel": {"0": {}},
    }
    labels = {
        "background": 0,
        "GM": 1,
        "WM": 2,
        "CSF": 3,
        "CSFv": 4,
        "cerGM": 5,
        "Thal": 6,
        "Pal": 7,
        "Put": 8,
        "Caud": 9,
        "Accu": 10,
        "Amyg": 11,
        "Hippo": 12,
        "Dura": 13,
        "vascular": 14,
        "Skull": 15,
        "Head": 16,
        "Anomalies": 17,
    }
    dataset_json = {"channel_names": {"0": "T1"}, "labels": labels, "file_ending": ".nii.gz"}
    return plans, dataset_json


def _write_bundle(folder: Path, plans: dict, dataset_json: dict, folds=(0, 1)) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "plans.json").write_text(json.dumps(plans))
    (folder / "dataset.json").write_text(json.dumps(dataset_json))
    for fold in folds:
        with torch.random.fork_rng():
            torch.manual_seed(500 + fold)
            net = build_siam_network_from_plans(plans, dataset_json=dataset_json)
        fold_dir = folder / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "trainer_name": "nnUNetTrainerNoDA",
                "init_args": {"configuration": "3d_fullres"},
                "inference_allowed_mirroring_axes": None,
                "network_weights": net.state_dict(),
            },
            fold_dir / "checkpoint_final.pth",
        )
    (folder / "antstorch_model.json").write_text(
        json.dumps({"archive_md5": "synthetic", "folds": list(folds)})
    )
    return folder


def test_plain_conv_unet_and_resenc_unet_state_dict_keys_and_strict_loading():
    for arch_type, cls in [("PlainConvUNet", PlainConvUNet), ("ResidualEncoderUNet", ResidualEncoderUNet)]:
        plans, dataset_json = _make_plans(
            arch_type=arch_type,
            features_per_stage=[8, 16, 32, 64],
            patch_size=[16, 16, 16],
        )
        net = build_siam_network_from_plans(plans, dataset_json=dataset_json)
        assert isinstance(net, cls)
        keys = set(net.state_dict().keys())

        if arch_type == "PlainConvUNet":
            assert "encoder.stages.0.0.convs.0.conv.weight" in keys
            assert "encoder.stages.0.0.convs.0.all_modules.0.weight" in keys
            assert "encoder.stages.0.0.convs.0.norm.weight" in keys
            assert "encoder.stages.0.0.convs.0.all_modules.1.weight" in keys
        else:
            assert "encoder.stem.convs.0.conv.weight" in keys
            assert "encoder.stages.0.blocks.0.conv1.conv.weight" in keys
            assert "encoder.stages.1.blocks.0.skip.1.conv.weight" in keys

        assert "decoder.encoder.stages.0.0.convs.0.conv.weight" in keys or "decoder.encoder.stem.convs.0.conv.weight" in keys
        assert "decoder.stages.0.convs.0.conv.weight" in keys
        assert "decoder.transpconvs.0.weight" in keys
        assert "decoder.seg_layers.0.weight" in keys
        assert "decoder.seg_layers.2.weight" in keys

        # Exact round-trip strict loading
        clone = build_siam_network_from_plans(plans, dataset_json=dataset_json)
        load_siam_checkpoint_weights(clone, {"network_weights": net.state_dict()})

        x = torch.randn(1, 1, 16, 16, 16)
        net.eval()
        clone.eval()
        with torch.no_grad():
            np.testing.assert_allclose(net(x).numpy(), clone(x).numpy(), atol=0.0, rtol=0.0)

        # Stripped checkpoint without decoder.encoder.* aliases or intermediate seg_layers still loads strictly
        stripped = {
            k: v
            for k, v in net.state_dict().items()
            if not k.startswith("decoder.encoder.")
            and not k.startswith(("decoder.seg_layers.0.", "decoder.seg_layers.1."))
        }
        clone2 = build_siam_network_from_plans(plans, dataset_json=dataset_json)
        load_siam_checkpoint_weights(clone2, stripped)
        clone2.eval()
        with torch.no_grad():
            np.testing.assert_allclose(net(x).numpy(), clone2(x).numpy(), atol=0.0, rtol=0.0)

        # Missing an encoder or final seg_layer key MUST fail strict loading (no silent drops!)
        corrupted = dict(stripped)
        del corrupted["decoder.seg_layers.2.weight"]
        with pytest.raises(RuntimeError):
            load_siam_checkpoint_weights(
                build_siam_network_from_plans(plans, dataset_json=dataset_json), corrupted
            )


def test_runtime_never_imports_nibabel_or_nnunetv2(monkeypatch, tmp_path):
    clear_siam_cache()
    plans, dataset_json = _make_plans(features_per_stage=[4, 8, 16], patch_size=[8, 8, 8])
    bundle = _write_bundle(tmp_path / "model", plans, dataset_json, folds=(0,))

    original_import = builtins.__import__

    def forbid_legacy_deps(name, *args, **kwargs):
        if name == "nibabel" or name.startswith("nibabel.") or name == "nnunetv2" or name.startswith("nnunetv2."):
            raise AssertionError(f"Forbidden runtime dependency imported: {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", forbid_legacy_deps)
    arr = np.random.default_rng(3).normal(size=(8, 9, 10)).astype(np.float32)
    img = ants.from_numpy(arr, spacing=(0.8, 0.9, 1.0))
    out = siam_labeling(img, model_folder=bundle, device="cpu")
    assert ants.image_physical_space_consistency(out["segmentation_image"], img)
    clear_siam_cache()


def test_bitwise_canonical_ras_geometry_parity_against_nibabel():
    nib = pytest.importorskip("nibabel")
    rng = np.random.default_rng(2026)

    directions: list[np.ndarray] = [np.eye(3)]
    # All 48 signed 3x3 axis permutation matrices
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            mat = np.zeros((3, 3), dtype=np.float64)
            for col, (row, sgn) in enumerate(zip(perm, signs)):
                mat[row, col] = sgn
            directions.append(mat)

    # Random orthogonal rotations and oblique/sheared matrices
    for _ in range(20):
        q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q_mat) < 0:
            q_mat[:, 0] *= -1.0
        directions.append(q_mat)
        shear = np.eye(3) + rng.uniform(-0.18, 0.18, size=(3, 3))
        sheared = q_mat @ shear
        sheared /= np.linalg.norm(sheared, axis=0, keepdims=True)
        directions.append(sheared)

    raw = np.arange(5 * 6 * 7, dtype=np.float32).reshape(5, 6, 7) + 1.5
    lps_to_ras = np.diag([-1.0, -1.0, 1.0, 1.0])

    for idx, direction in enumerate(directions):
        spacing = tuple(float(v) for v in rng.uniform(0.5, 2.5, size=3))
        origin = tuple(float(v) for v in rng.uniform(-50.0, 50.0, size=3))
        image = ants.from_numpy(raw, origin=origin, spacing=spacing, direction=direction)

        # Reference nibabel pipeline from legacy siam_labeling.py
        affine = np.eye(4, dtype=np.float64)
        affine[:3, :3] = image.direction @ np.diag(image.spacing)
        affine[:3, 3] = image.origin
        native_nib = nib.Nifti1Image(raw, lps_to_ras @ affine)
        canonical_nib = nib.as_closest_canonical(native_nib)
        undo_ornt = nib.orientations.ornt_transform(
            nib.orientations.io_orientation(canonical_nib.affine),
            nib.orientations.io_orientation(native_nib.affine),
        )
        ref_data = np.ascontiguousarray(np.asarray(canonical_nib.dataobj).transpose(2, 1, 0)[None])
        ref_spacing = tuple(float(v) for v in nib.affines.voxel_sizes(canonical_nib.affine)[::-1])

        # Native pure-NumPy geometry
        our_data, tx = image_to_canonical_zyx(image)

        assert np.max(np.abs(our_data - ref_data)) == 0.0, f"Forward mismatch at matrix {idx}"
        np.testing.assert_allclose(tx.canonical_zyx_spacing, ref_spacing, rtol=0.0, atol=1e-13)

        # Non-symmetric synthetic output in canonical (Z, Y, X) to test inverse restoration
        pred_zyx = np.arange(our_data.size, dtype=np.float32).reshape(our_data.shape[1:])
        ref_back = np.ascontiguousarray(
            nib.orientations.apply_orientation(pred_zyx.transpose(2, 1, 0), undo_ornt)
        )
        our_back_img = canonical_zyx_to_native_image(pred_zyx, image, tx)
        assert np.max(np.abs(our_back_img.numpy() - ref_back)) == 0.0, f"Inverse mismatch at matrix {idx}"
        assert ants.image_physical_space_consistency(our_back_img, image)


@pytest.mark.parametrize(
    "old_spacing, new_spacing, order",
    [
        ((1.1, 0.9, 1.2), (0.75, 0.75, 0.75), 3),
        ((0.75, 0.75, 0.75), (1.1, 0.9, 1.2), 1),
        ((3.5, 0.8, 0.8), (0.75, 0.75, 0.75), 3),
        ((0.8, 3.6, 0.8), (0.75, 0.75, 0.75), 1),
        ((0.8, 0.8, 4.0), (0.75, 0.75, 0.75), 3),
    ],
)
def test_on_device_resampling_matches_nnunet_isotropic_and_anisotropic(
    old_spacing, new_spacing, order
):
    rng = np.random.default_rng(99)
    arr = rng.normal(size=(2, 12, 14, 15)).astype(np.float32)
    new_shape = tuple(
        int(round(os_i / ns_i * sh_i))
        for os_i, ns_i, sh_i in zip(old_spacing, new_spacing, arr.shape[1:])
    )

    ours = resample_data_on_device(
        torch.from_numpy(arr),
        new_shape=new_shape,  # type: ignore[arg-type]
        current_spacing=old_spacing,
        new_spacing=new_spacing,
        order=order,
        order_z=0,
    ).numpy()

    aniso = (max(old_spacing) / min(old_spacing)) > 3.0
    if not aniso:
        ref = np.stack(
            [
                skimage_resize(arr[c], new_shape, order=order, mode="edge", anti_aliasing=False)
                for c in range(arr.shape[0])
            ]
        )
        np.testing.assert_allclose(ours, ref, atol=3e-5, rtol=1e-4)
    else:
        low_ax = int(np.argmax(old_spacing))
        inplane_axes = [ax for ax in range(3) if ax != low_ax]
        inplane_shape = [new_shape[ax] for ax in inplane_axes]
        ref = np.zeros((arr.shape[0], *new_shape), dtype=np.float32)
        for c in range(arr.shape[0]):
            tmp_shape = list(new_shape)
            tmp_shape[low_ax] = arr.shape[1 + low_ax]
            tmp = np.zeros(tmp_shape, dtype=np.float32)
            for sl in range(arr.shape[1 + low_ax]):
                if low_ax == 0:
                    tmp[sl] = skimage_resize(arr[c, sl], inplane_shape, order=order, mode="edge", anti_aliasing=False)
                elif low_ax == 1:
                    tmp[:, sl] = skimage_resize(arr[c, :, sl], inplane_shape, order=order, mode="edge", anti_aliasing=False)
                else:
                    tmp[:, :, sl] = skimage_resize(arr[c, :, :, sl], inplane_shape, order=order, mode="edge", anti_aliasing=False)
            scale = float(tmp.shape[low_ax]) / float(new_shape[low_ax])
            coords = scale * (np.arange(new_shape[low_ax]) + 0.5) - 0.5
            indices = np.clip(np.floor(coords + 0.5).astype(np.intp), 0, tmp.shape[low_ax] - 1)
            ref[c] = tmp.take(indices, axis=low_ax)
        np.testing.assert_allclose(ours, ref, atol=3e-5, rtol=1e-4)


def test_foreground_head_bbox_cropping_preserves_head_labels_and_cuts_tiles_over_3x(tmp_path):
    clear_siam_cache()
    # Configure a translation-invariant network (BatchNorm3d in eval mode uses fixed running stats)
    # that classifies Skull (class 15), WM (class 2), GM (class 1), and noisy Air (class 0).
    plans, dataset_json = _make_plans(
        features_per_stage=[4, 8, 16],
        patch_size=[32, 32, 32],
        spacing=[1.0, 1.0, 1.0],
    )
    plans["configurations"]["3d_fullres"]["architecture"]["arch_kwargs"]["norm_op"] = (
        "torch.nn.BatchNorm3d"
    )
    plans["configurations"]["3d_fullres"]["architecture"]["arch_kwargs"]["norm_op_kwargs"] = {
        "eps": 1e-5,
        "affine": True,
    }
    bundle = _write_bundle(tmp_path / "crop_bundle", plans, dataset_json, folds=(0,))

    ckpt_path = bundle / "fold_0" / "checkpoint_final.pth"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    net = build_siam_network_from_plans(plans, dataset_json=dataset_json)
    load_siam_checkpoint_weights(net, ckpt)
    with torch.no_grad():
        for mod in net.modules():
            if isinstance(mod, (torch.nn.Conv3d, torch.nn.ConvTranspose3d)):
                mod.weight.zero_()
                if mod.bias is not None:
                    mod.bias.zero_()
            elif isinstance(mod, torch.nn.BatchNorm3d):
                mod.running_mean.zero_()
                mod.running_var.fill_(1.0)
                mod.weight.fill_(1.0)
                mod.bias.zero_()
        # In global Z-score units: Air ~ -0.09, GM ~ +4.8, WM ~ +8.5, Skull ~ +12.9
        net.encoder.stages[0][0].convs[0].conv.weight[:, 0, 1, 1, 1] = torch.tensor([1.0, -1.0, 1.0, 1.0])
        net.encoder.stages[0][0].convs[0].norm.bias[:] = torch.tensor([-2.0, 0.0, -6.5, -10.5])
        net.encoder.stages[0][0].convs[1].conv.weight[:, :, 1, 1, 1] = torch.eye(4)
        net.decoder.stages[-1].convs[0].conv.weight[:, 4:8, 1, 1, 1] = torch.eye(4)
        net.decoder.seg_layers[-1].bias.fill_(-20.0)
        net.decoder.seg_layers[-1].bias[0] = 1.0    # Air -> class 0
        net.decoder.seg_layers[-1].weight[1, 0, 0, 0, 0] = 2.0   # GM (z > 2.0) -> class 1
        net.decoder.seg_layers[-1].bias[1] = 0.0
        net.decoder.seg_layers[-1].weight[2, 2, 0, 0, 0] = 8.0   # WM (z > 6.5) -> class 2
        net.decoder.seg_layers[-1].bias[2] = 0.0
        net.decoder.seg_layers[-1].weight[15, 3, 0, 0, 0] = 20.0  # Skull (z > 10.5) -> class 15
        net.decoder.seg_layers[-1].bias[15] = 0.0
    ckpt["network_weights"] = net.state_dict()
    torch.save(ckpt, ckpt_path)

    # Build a realistic (96, 96, 96) 1 mm FOV with a centered r=12 mm head surrounded by Rician air noise (> 0)
    rng = np.random.default_rng(1234)
    shape = (96, 96, 96)
    air_noise = np.abs(rng.normal(2.0, 0.4, size=shape)).astype(np.float32) + 0.5
    zz, yy, xx = np.ogrid[:96, :96, :96]
    dist2 = (zz - 48) ** 2 + (yy - 48) ** 2 + (xx - 48) ** 2
    head_mask = dist2 <= 12**2
    gm_mask = (dist2 <= 10**2) & (dist2 > 6**2)
    wm_mask = dist2 <= 6**2
    skull_mask = head_mask & (~(dist2 <= 10**2))
    vol = air_noise.copy()
    vol[gm_mask] = 160.0
    vol[wm_mask] = 280.0
    vol[skull_mask] = 420.0

    data_czyx = vol[None]
    t0 = time.perf_counter()
    bbox = compute_head_foreground_bbox(data_czyx, spacing_zyx=(1.0, 1.0, 1.0), margin_mm=8.0)
    crop_ms = (time.perf_counter() - t0) * 1000.0
    assert crop_ms < 25.0  # typically < 2 ms on (96, 96, 96)
    assert all((b[1] - b[0]) <= 52 for b in bbox)

    uncropped = predict_siam_canonical_zyx(
        data_czyx=data_czyx,
        spacing_zyx=(1.0, 1.0, 1.0),
        model_folder=bundle,
        folds=(0,),
        device=torch.device("cpu"),
        return_probabilities=True,
        tile_step_size=0.5,
        crop_foreground=False,
    )
    cropped = predict_siam_canonical_zyx(
        data_czyx=data_czyx,
        spacing_zyx=(1.0, 1.0, 1.0),
        model_folder=bundle,
        folds=(0,),
        device=torch.device("cpu"),
        return_probabilities=True,
        tile_step_size=0.5,
        crop_foreground=True,
        crop_margin_mm=8.0,
    )

    # Tile count reduced from 125 (5^3 on 96^3 with 32^3 patch, step 0.5) to <= 27 (>= 4.6x reduction!)
    assert uncropped["num_tiles"] >= 3 * cropped["num_tiles"]
    # Foreground labels exist and match 100% across the entire volume
    assert (uncropped["segmentation"][head_mask] > 0).all()
    np.testing.assert_array_equal(
        cropped["segmentation"][head_mask], uncropped["segmentation"][head_mask]
    )
    np.testing.assert_array_equal(cropped["segmentation"], uncropped["segmentation"])

    # Outside active_bbox, background class 0 has label 0 and probability 1.0 (0.0 for classes 1..17)
    bz, by, bx = cropped["active_bbox"]
    outside = np.ones(shape, dtype=bool)
    outside[bz[0] : bz[1], by[0] : by[1], bx[0] : bx[1]] = False
    assert outside.any()
    assert (cropped["segmentation"][outside] == 0).all()
    assert np.all(cropped["probabilities"][0][outside] == 1.0)
    assert np.all(cropped["probabilities"][1:, outside] == 0.0)
    clear_siam_cache()


def test_cache_reuse_zero_reloads_clear_cache_and_precision_dispatch(tmp_path):
    clear_siam_cache()
    base_stats = get_siam_cache_stats()

    plans, dataset_json = _make_plans(features_per_stage=[4, 8, 16], patch_size=[8, 8, 8])
    bundle = _write_bundle(tmp_path / "cache_bundle", plans, dataset_json, folds=(0, 1))

    arr = np.random.default_rng(77).normal(size=(8, 8, 8)).astype(np.float32)
    img = ants.from_numpy(arr, spacing=(0.75, 0.75, 0.75))

    out1 = siam_labeling(img, model_folder=bundle, device="cpu")
    after_first = get_siam_cache_stats()
    assert after_first["model_loads"] == base_stats["model_loads"] + 1
    assert after_first["cached_bundles"] == 1

    out2 = siam_labeling(img, model_folder=bundle, device="cpu")
    after_second = get_siam_cache_stats()
    # Zero disk reloads on 2nd call!
    assert after_second["model_loads"] == after_first["model_loads"]
    assert after_second["cache_hits"] == after_first["cache_hits"] + 1
    np.testing.assert_array_equal(
        out1["segmentation_image"].numpy(), out2["segmentation_image"].numpy()
    )

    clear_siam_cache()
    cleared = get_siam_cache_stats()
    assert cleared["cached_bundles"] == 0
    assert cleared["cached_gaussians"] == 0

    # Unit-test precision dispatch rules safely without executing on MPS/CUDA
    assert resolve_siam_precision(torch.device("cpu"), "auto") == (False, torch.float32, torch.float32)
    assert resolve_siam_precision(torch.device("cuda"), "auto") == (True, torch.float16, torch.float16)
    assert resolve_siam_precision(torch.device("mps"), "auto") == (True, torch.float16, torch.float16)
    assert resolve_siam_precision(torch.device("cuda"), "fp32") == (False, torch.float32, torch.float32)
    assert resolve_siam_precision(torch.device("cpu"), "fp16") == (False, torch.float32, torch.float16)
    assert resolve_siam_precision(torch.device("mps"), "bf16") == (True, torch.bfloat16, torch.bfloat16)


def test_distill_siam_student_two_step_smoke_and_roundtrip_inference(tmp_path):
    clear_siam_cache()
    plans, dataset_json = _make_plans(
        features_per_stage=[8, 16, 32],
        patch_size=[16, 16, 16],
        spacing=[1.0, 1.0, 1.0],
    )
    teacher_dir = _write_bundle(tmp_path / "teacher", plans, dataset_json, folds=(0, 1))

    slim = build_slim_siam_student(plans, width_multiplier=0.75, dataset_json=dataset_json)
    full = build_siam_network_from_plans(plans, dataset_json=dataset_json)
    assert sum(p.numel() for p in slim.parameters()) < sum(p.numel() for p in full.parameters())

    rng = np.random.default_rng(55)
    train_images = [
        ants.from_numpy(rng.normal(100.0, 25.0, size=(18, 18, 18)).astype(np.float32), spacing=(1.0, 1.0, 1.0))
        for _ in range(2)
    ]

    student_dir = tmp_path / "slim_student"
    summary = distill_siam_student(
        images=train_images,
        output_model_folder=student_dir,
        teacher_model_folder=teacher_dir,
        teacher_folds=(0, 1),
        width_multiplier=0.75,
        patch_size=(16, 16, 16),
        steps=2,
        batch_size=1,
        learning_rate=1e-3,
        device="cpu",
        seed=7,
    )
    assert len(summary["losses"]) == 2
    assert all(np.isfinite(loss_val) for loss_val in summary["losses"])
    assert summary["student_parameters"] < summary["teacher_parameters_per_fold"]
    assert (student_dir / "plans.json").is_file()
    assert (student_dir / "dataset.json").is_file()
    assert (student_dir / "fold_0" / "checkpoint_final.pth").is_file()

    # Round-trip inference via public siam_labeling(..., model_folder=student_dir)
    test_img = train_images[0]
    pred = siam_labeling(
        test_img,
        return_probability_images=True,
        model_folder=student_dir,
        device="cpu",
    )
    assert ants.image_physical_space_consistency(pred["segmentation_image"], test_img)
    assert len(pred["probability_images"]) == 18
    probs = np.stack([p.numpy() for p in pred["probability_images"]])
    np.testing.assert_allclose(probs.sum(axis=0), 1.0, atol=1e-5)
    clear_siam_cache()


@pytest.mark.skipif(
    importlib.util.find_spec("nnunetv2") is None
    or importlib.util.find_spec("dynamic_network_architectures") is None,
    reason="Optional nnunetv2 parity check runs when nnunetv2 is installed.",
)
@pytest.mark.parametrize(
    "direction, spacing, voxel_size",
    [
        (np.eye(3), (0.9, 1.1, 1.2), None),
        (np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]), (0.8, 0.9, 1.0), 0.75),
        (np.array([[0.8, -0.55, 0.05], [0.6, 0.82, -0.04], [0.0, 0.06, 0.99]]), (0.9, 0.9, 3.6), None),
    ],
)
def test_exact_forward_logit_and_segmentation_parity_against_nnunetv2(
    tmp_path, direction, spacing, voxel_size
):
    from dynamic_network_architectures.architectures.unet import PlainConvUNet as UpstreamPlainConvUNet
    from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    clear_siam_cache()
    plans, dataset_json = _make_plans(
        features_per_stage=[4, 8, 16], patch_size=[16, 16, 16], spacing=[1.0, 1.0, 1.0]
    )
    kwargs = dict(plans["configurations"]["3d_fullres"]["architecture"]["arch_kwargs"])
    kwargs.update(
        conv_op=torch.nn.Conv3d,
        norm_op=torch.nn.InstanceNorm3d,
        nonlin=torch.nn.LeakyReLU,
    )
    with torch.random.fork_rng():
        torch.manual_seed(17)
        upstream_net = UpstreamPlainConvUNet(
            input_channels=1, num_classes=18, deep_supervision=False, **kwargs
        )
    our_net = build_siam_network_from_plans(plans, dataset_json=dataset_json)
    load_siam_checkpoint_weights(our_net, upstream_net.state_dict())

    upstream_net.eval()
    our_net.eval()
    probe = torch.randn(1, 1, 16, 16, 16)
    with torch.no_grad():
        max_diff = float((upstream_net(probe) - our_net(probe)).abs().max().item())
    assert max_diff < 1e-5

    bundle = tmp_path / "nnunet_parity"
    bundle.mkdir()
    (bundle / "plans.json").write_text(json.dumps(plans))
    (bundle / "dataset.json").write_text(json.dumps(dataset_json))
    (bundle / "fold_0").mkdir()
    torch.save(
        {
            "trainer_name": "nnUNetTrainer",
            "init_args": {"configuration": "3d_fullres"},
            "inference_allowed_mirroring_axes": None,
            "network_weights": upstream_net.state_dict(),
        },
        bundle / "fold_0" / "checkpoint_final.pth",
    )

    arr = np.random.default_rng(33).normal(size=(10, 11, 12)).astype(np.float32)
    norm_dir = direction / np.linalg.norm(direction, axis=0, keepdims=True)
    image = ants.from_numpy(arr, origin=(5.0, -10.0, 15.0), spacing=spacing, direction=norm_dir)

    our_res = siam_labeling(
        image,
        return_probability_images=True,
        voxel_size=voxel_size,
        model_folder=bundle,
        device="cpu",
    )

    nii_path = tmp_path / "case.nii.gz"
    ants.image_write(image, str(nii_path))
    data, props = SimpleITKIO().read_images([str(nii_path)])
    if voxel_size is not None:
        props = dict(props, spacing=(float(voxel_size),) * 3)
    ref_pred = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=False,
        perform_everything_on_device=False,
        device=torch.device("cpu"),
        allow_tqdm=False,
    )
    ref_pred.initialize_from_trained_model_folder(str(bundle), use_folds=(0,))
    ref_seg, ref_prob = ref_pred.predict_single_npy_array(
        data, props, save_or_return_probabilities=True
    )
    _, tx = image_to_canonical_zyx(image)
    ref_seg_native = canonical_zyx_to_native_image(ref_seg, image, tx).numpy()
    np.testing.assert_array_equal(our_res["segmentation_image"].numpy(), ref_seg_native)
    our_probs = np.stack([p.numpy() for p in our_res["probability_images"]])
    ref_probs_native = np.stack(
        [canonical_zyx_to_native_image(ref_prob[c], image, tx).numpy() for c in range(18)]
    )
    np.testing.assert_allclose(our_probs, ref_probs_native, atol=2e-5)
    clear_siam_cache()
