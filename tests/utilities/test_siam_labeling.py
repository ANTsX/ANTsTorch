"""SIAM geometry, fast-preset, lock-fallback, and model-cache contracts without downloading weights."""

import builtins
import hashlib
import importlib
import io
import json
import tarfile
from unittest.mock import Mock

import ants
import numpy as np
import pytest
import torch


siam = importlib.import_module("antstorch.utilities.siam_labeling")
siam_pkg = importlib.import_module("antstorch.siam")


def _write_tiny_siam_bundle(folder, folds=(0, 1, 2, 3, 4), patch_size=(8, 8, 8), spacing=(1.0, 1.0, 1.0)):
    configuration = {
        "data_identifier": "test",
        "preprocessor_name": "DefaultPreprocessor",
        "batch_size": 1,
        "patch_size": list(patch_size),
        "spacing": list(spacing),
        "normalization_schemes": ["ZScoreNormalization"],
        "use_mask_for_norm": [False],
        "resampling_fn_data": "resample_data_or_seg_to_shape",
        "resampling_fn_seg": "resample_data_or_seg_to_shape",
        "resampling_fn_probabilities": "resample_data_or_seg_to_shape",
        "resampling_fn_data_kwargs": {"is_seg": False, "order": 3, "order_z": 0, "force_separate_z": None},
        "resampling_fn_seg_kwargs": {"is_seg": True, "order": 1, "order_z": 0, "force_separate_z": None},
        "resampling_fn_probabilities_kwargs": {
            "is_seg": False,
            "order": 1,
            "order_z": 0,
            "force_separate_z": None,
        },
        "architecture": {
            "network_class_name": "dynamic_network_architectures.architectures.unet.PlainConvUNet",
            "arch_kwargs": {
                "n_stages": 3,
                "features_per_stage": [4, 8, 16],
                "conv_op": "torch.nn.Conv3d",
                "kernel_sizes": [[3, 3, 3]] * 3,
                "strides": [[1, 1, 1], [2, 2, 2], [2, 2, 2]],
                "n_conv_per_stage": [1, 1, 1],
                "n_conv_per_stage_decoder": [1, 1],
                "conv_bias": True,
                "norm_op": "torch.nn.InstanceNorm3d",
                "norm_op_kwargs": {"eps": 1e-5, "affine": True},
                "dropout_op": None,
                "dropout_op_kwargs": None,
                "nonlin": "torch.nn.LeakyReLU",
                "nonlin_kwargs": {"inplace": True},
            },
        },
    }
    plans = {
        "dataset_name": "test",
        "plans_name": "test",
        "image_reader_writer": "SimpleITKIO",
        "transpose_forward": [0, 1, 2],
        "transpose_backward": [0, 1, 2],
        "configurations": {"3d_fullres": configuration},
        "foreground_intensity_properties_per_channel": {"0": {}},
    }
    labels = {"background": 0, **{f"label_{i}": i for i in range(1, 17)}, "Anomalies": 17}
    dataset_json = {"channel_names": {"0": "T1"}, "labels": labels, "file_ending": ".nii.gz"}
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "plans.json").write_text(json.dumps(plans))
    (folder / "dataset.json").write_text(json.dumps(dataset_json))

    for fold in folds:
        with torch.random.fork_rng():
            torch.manual_seed(100 + fold)
            net = siam_pkg.build_siam_network_from_plans(plans, dataset_json=dataset_json)
        fold_dir = folder / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "trainer_name": "nnUNetTrainer",
                "init_args": {"configuration": "3d_fullres"},
                "inference_allowed_mirroring_axes": None,
                "network_weights": net.state_dict(),
            },
            fold_dir / "checkpoint_final.pth",
        )
    (folder / "antstorch_model.json").write_text(
        json.dumps({"archive_md5": siam._MODEL_MD5, "folds": list(folds)})
    )
    return folder


@pytest.mark.parametrize(
    "direction",
    [
        np.eye(3),
        np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]),
        np.array([[0.8, -0.6, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]]),
    ],
)
@pytest.mark.parametrize("return_probability_images", [True, False])
def test_native_geometry_and_probability_order(
    monkeypatch, tmp_path, direction, return_probability_images
):
    array = (np.arange(4 * 5 * 6).reshape(4, 5, 6) % 18).astype(np.float32)
    image = ants.from_numpy(
        array, origin=(10.0, -20.0, 30.0), spacing=(0.8, 1.3, 2.1), direction=direction
    )
    captured = {}

    def fake_predict(
        data_czyx,
        spacing_zyx,
        model_folder,
        folds,
        device,
        return_probabilities=False,
        probability_labels=None,
        tile_step_size=0.5,
        crop_foreground=False,
        crop_margin_mm=16.0,
        dynamic_tile_size=False,
        precision="auto",
        verbose=False,
    ):
        captured["data"] = data_czyx
        captured["spacing"] = spacing_zyx
        captured["folds"] = folds
        captured["device"] = device
        captured["tile_step_size"] = tile_step_size
        captured["crop_foreground"] = crop_foreground
        seg = data_czyx[0].astype(np.uint8)
        probs = (
            np.stack([seg == label for label in range(18)]).astype(np.float32)
            if return_probabilities
            else None
        )
        return {
            "segmentation": seg,
            "probabilities": probs,
            "labels": {"background": 0, "Anomalies": 17},
            "num_tiles": 1,
            "active_bbox": [[0, seg.shape[0]], [0, seg.shape[1]], [0, seg.shape[2]]],
        }

    monkeypatch.setattr(siam, "predict_siam_canonical_zyx", fake_predict)
    monkeypatch.setattr(siam, "_get_siam_model", lambda verbose: (tmp_path, (0, 1, 2, 3, 4)))
    monkeypatch.setattr(siam, "get_default_device", lambda: torch.device("cpu"))

    result = siam.siam_labeling(
        image, return_probability_images=return_probability_images, device="cpu"
    )
    assert captured["device"] == torch.device("cpu")
    assert captured["folds"] == (0, 1, 2, 3, 4)
    assert captured["tile_step_size"] == 0.5
    assert captured["crop_foreground"] is False
    assert captured["data"].dtype == np.float32
    if np.array_equal(direction, np.eye(3)):
        np.testing.assert_array_equal(
            captured["data"][0], array[::-1, ::-1, :].transpose(2, 1, 0)
        )
        np.testing.assert_allclose(captured["spacing"], (2.1, 1.3, 0.8))

    np.testing.assert_array_equal(result["segmentation_image"].numpy(), array)
    assert ("probability_images" in result) is return_probability_images
    for label, probability in enumerate(result.get("probability_images", [])):
        np.testing.assert_array_equal(probability.numpy(), array == label)
        assert ants.image_physical_space_consistency(probability, image)
    assert ants.image_physical_space_consistency(result["segmentation_image"], image)
    np.testing.assert_array_equal(image.numpy(), array)


@pytest.mark.parametrize(
    "array",
    [np.ones((4, 4)), np.ones((4, 4, 4)), np.full((4, 4, 4), np.nan)],
)
def test_reject_invalid_images_before_resolving_model(monkeypatch, array):
    get_model = Mock(side_effect=AssertionError("No model resolution or downloads expected"))
    monkeypatch.setattr(siam, "_get_siam_model", get_model)
    with pytest.raises(ValueError):
        siam.siam_labeling(ants.from_numpy(array.astype(np.float32)), device="cpu")
    get_model.assert_not_called()


def test_zero_external_dependency_fcntl_lock_fallback(monkeypatch, tmp_path):
    original_import = builtins.__import__

    def missing_extras(name, *args, **kwargs):
        if name.startswith(("nnunetv2", "nibabel", "filelock")):
            raise ModuleNotFoundError(name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing_extras)
    data = model_archive()
    monkeypatch.setattr(siam, "_ARCHIVE_MD5", hashlib.md5(data).hexdigest())
    mock_download(monkeypatch, tmp_path, data)
    folder, folds = siam._get_siam_model()
    assert folds == (0,)
    assert (folder / "fold_0/checkpoint_final.pth").read_bytes() == b"checkpoint"


def model_archive(extra_members=()):
    output = io.BytesIO()
    files = {
        "dataset.json": b'{"labels": {"background": 0}}',
        "plans.json": b"{}",
        "fold_0/checkpoint_final.pth": b"checkpoint",
    }
    with tarfile.open(fileobj=output, mode="w:gz") as archive:
        for name, content in files.items():
            member = tarfile.TarInfo(siam._MODEL_NAME + "/" + name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
        for member in extra_members:
            archive.addfile(member, io.BytesIO(b"bad"))
    return output.getvalue()


def mock_download(monkeypatch, tmp_path, data):
    archive = tmp_path / "siamV03.tar.gz"
    archive.write_bytes(data)
    download = Mock(return_value=str(archive))
    monkeypatch.setattr(siam, "get_antstorch_data", download)
    monkeypatch.setattr(siam, "get_antstorch_cache_directory", lambda: str(tmp_path))
    return download


def test_download_checksum_extraction_and_cache_reuse(monkeypatch, tmp_path):
    data = model_archive()
    monkeypatch.setattr(siam, "_ARCHIVE_MD5", hashlib.md5(data).hexdigest())
    download = mock_download(monkeypatch, tmp_path, data)
    folder, folds = siam._get_siam_model()
    assert folds == (0,)
    assert (folder / "fold_0/checkpoint_final.pth").read_bytes() == b"checkpoint"
    assert siam._get_siam_model() == (folder, folds)
    download.assert_called_once_with("siamV03", show_progress=False)
    assert (tmp_path / "siamV03.tar.gz").is_file()
    assert not list(folder.parent.glob(".install-*"))
    assert not list(folder.parent.rglob("*.tar.gz"))


def test_bad_checksum_never_installs_model(monkeypatch, tmp_path):
    mock_download(monkeypatch, tmp_path, model_archive())
    with pytest.raises(ValueError, match="checksum"):
        siam._get_siam_model()
    cache = tmp_path / "siam/v0.3"
    assert not (cache / siam._MODEL_NAME).exists()
    assert not list(cache.glob(".install-*"))


def test_extract_ignores_paths_outside_model(tmp_path):
    traversal = tarfile.TarInfo(siam._MODEL_NAME + "/../../escaped")
    traversal.size = 3
    archive_path = tmp_path / "model.tar.gz"
    archive_path.write_bytes(model_archive([traversal]))
    extracted = tmp_path / "extracted"
    siam._extract_model(archive_path, extracted)
    assert not (tmp_path / "escaped").exists()
    assert siam._model_folds(extracted) == (0,)


def test_extract_rejects_linked_checkpoints(tmp_path):
    link = tarfile.TarInfo(siam._MODEL_NAME + "/fold_1/checkpoint_final.pth")
    link.type = tarfile.SYMTYPE
    link.linkname = "/elsewhere"
    archive_path = tmp_path / "model.tar.gz"
    archive_path.write_bytes(model_archive([link]))
    with pytest.raises(ValueError, match="non-regular"):
        siam._extract_model(archive_path, tmp_path / "extracted")


def test_incomplete_cache_is_not_accepted(tmp_path):
    (tmp_path / "antstorch_model.json").write_text(
        json.dumps({"archive_md5": siam._MODEL_MD5, "folds": [0]})
    )
    assert siam._model_folds(tmp_path) is None


def mock_predictor(monkeypatch, tmp_path, folds=(0, 1, 2, 3, 4)):
    calls = {}

    def fake_predict(
        data_czyx,
        spacing_zyx,
        model_folder,
        folds,
        device,
        return_probabilities=False,
        probability_labels=None,
        tile_step_size=0.5,
        crop_foreground=False,
        crop_margin_mm=16.0,
        dynamic_tile_size=False,
        precision="auto",
        verbose=False,
    ):
        calls["use_folds"] = folds
        calls["spacing"] = spacing_zyx
        calls["tile_step_size"] = tile_step_size
        calls["crop_foreground"] = crop_foreground
        calls["dynamic_tile_size"] = dynamic_tile_size
        seg = data_czyx[0].astype(np.uint8)
        return {
            "segmentation": seg,
            "probabilities": None,
            "labels": {"background": 0, "Anomalies": 17},
            "num_tiles": 1,
            "active_bbox": [[0, seg.shape[0]], [0, seg.shape[1]], [0, seg.shape[2]]],
        }

    monkeypatch.setattr(siam, "predict_siam_canonical_zyx", fake_predict)
    monkeypatch.setattr(siam, "_get_siam_model", lambda verbose: (tmp_path, folds))
    monkeypatch.setattr(siam, "get_default_device", lambda: torch.device("cpu"))
    return calls


@pytest.mark.parametrize("voxel_size, expected", [(None, (2.1, 1.3, 0.8)), (0.75, (0.75,) * 3)])
def test_voxel_size_changes_only_model_spacing(monkeypatch, tmp_path, voxel_size, expected):
    calls = mock_predictor(monkeypatch, tmp_path)
    array = (np.arange(4 * 5 * 6).reshape(4, 5, 6) % 18).astype(np.float32)
    direction = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    image = ants.from_numpy(
        array, origin=(10.0, -20.0, 30.0), spacing=(0.8, 1.3, 2.1), direction=direction
    )
    result = siam.siam_labeling(image, voxel_size=voxel_size, device="cpu")
    np.testing.assert_allclose(sorted(calls["spacing"]), sorted(expected))
    if voxel_size is not None:
        assert calls["spacing"] == expected
    np.testing.assert_array_equal(result["segmentation_image"].numpy(), array)
    assert ants.image_physical_space_consistency(result["segmentation_image"], image)


@pytest.mark.parametrize(
    "number_of_folds, expected",
    [(None, (0, 1, 2, 3, 4)), (1, (0,)), (3, (0, 1, 2))],
)
def test_number_of_folds_selects_first_folds(monkeypatch, tmp_path, number_of_folds, expected):
    calls = mock_predictor(monkeypatch, tmp_path)
    image = ants.from_numpy((np.arange(64).reshape(4, 4, 4) % 18).astype(np.float32))
    siam.siam_labeling(image, number_of_folds=number_of_folds, device="cpu")
    assert tuple(calls["use_folds"]) == expected


def test_fast_preset_defaults_and_near_isotropic_auto_voxel_size(monkeypatch, tmp_path):
    calls = mock_predictor(monkeypatch, tmp_path)
    near_iso = ants.from_numpy(
        (np.arange(64).reshape(4, 4, 4) % 18).astype(np.float32),
        spacing=(0.9, 1.0, 0.85),
    )
    siam.siam_labeling(near_iso, fast=True, device="cpu")
    assert calls["use_folds"] == (0,)
    assert calls["tile_step_size"] == 0.75
    assert calls["crop_foreground"] is True
    assert calls["spacing"] == (0.75, 0.75, 0.75)

    anisotropic = ants.from_numpy(
        (np.arange(64).reshape(4, 4, 4) % 18).astype(np.float32),
        spacing=(0.9, 1.0, 2.5),
    )
    siam.siam_labeling(anisotropic, fast=True, number_of_folds=2, device="cpu")
    assert calls["use_folds"] == (0, 1)
    assert calls["spacing"] != (0.75, 0.75, 0.75)


def test_custom_model_folder_runs_end_to_end_without_download(monkeypatch, tmp_path):
    siam.clear_siam_cache()
    bundle_dir = _write_tiny_siam_bundle(tmp_path / "bundle", folds=(0,))
    download = Mock(side_effect=AssertionError("No download expected for custom model_folder"))
    monkeypatch.setattr(siam, "_get_siam_model", download)

    array = np.random.default_rng(11).normal(size=(9, 10, 11)).astype(np.float32)
    image = ants.from_numpy(array, spacing=(1.0, 1.0, 1.0))
    out = siam.siam_labeling(
        image, return_probability_images=True, model_folder=bundle_dir, device="cpu"
    )
    download.assert_not_called()
    assert ants.image_physical_space_consistency(out["segmentation_image"], image)
    assert len(out["probability_images"]) == 18
    siam.clear_siam_cache()


def test_too_many_folds(monkeypatch, tmp_path):
    mock_predictor(monkeypatch, tmp_path, folds=(0, 1))
    image = ants.from_numpy((np.arange(64).reshape(4, 4, 4) % 18).astype(np.float32))
    with pytest.raises(ValueError, match="at most 2"):
        siam.siam_labeling(image, number_of_folds=3, device="cpu")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"voxel_size": 0},
        {"voxel_size": -0.75},
        {"voxel_size": float("nan")},
        {"voxel_size": True},
        {"number_of_folds": 0},
        {"number_of_folds": 1.5},
        {"number_of_folds": True},
        {"tile_step_size": 0.0},
        {"tile_step_size": 1.2},
        {"tile_step_size": True},
        {"crop_margin_mm": -1.0},
        {"crop_foreground": "yes"},
        {"fast": 1},
        {"precision": "int8"},
        {"model": "v9.9"},
        {"model": "fast_student"},
        {"model": 123},
        {"probability_labels": "GM"},
        {"probability_labels": (-1,)},
    ],
)
def test_reject_invalid_options_before_resolving_model(monkeypatch, kwargs):
    get_model = Mock(side_effect=AssertionError("No model resolution or downloads expected"))
    monkeypatch.setattr(siam, "_get_siam_model", get_model)
    image = ants.from_numpy((np.arange(64).reshape(4, 4, 4) % 18).astype(np.float32))
    with pytest.raises(ValueError):
        siam.siam_labeling(image, device="cpu", **kwargs)
    get_model.assert_not_called()


def test_fast_mode_defaults_dynamic_tile_size_and_overrides(monkeypatch, tmp_path):
    calls = mock_predictor(monkeypatch, tmp_path, folds=(0, 1, 2, 3, 4))

    near_iso = ants.from_numpy(
        (np.arange(64).reshape(4, 4, 4) % 18).astype(np.float32),
        spacing=(0.95, 1.0, 0.9),
    )
    siam.siam_labeling(near_iso, fast=True, device="cpu")
    assert calls["use_folds"] == (0,)
    assert calls["tile_step_size"] == 0.75
    assert calls["crop_foreground"] is True
    assert calls["dynamic_tile_size"] is True
    assert calls["spacing"] == (0.75, 0.75, 0.75)

    # Explicit overrides on fast=True are respected
    siam.siam_labeling(
        near_iso,
        fast=True,
        crop_foreground=False,
        tile_step_size=0.5,
        voxel_size=1.0,
        device="cpu",
    )
    assert calls["tile_step_size"] == 0.5
    assert calls["crop_foreground"] is False
    assert calls["spacing"] == (1.0, 1.0, 1.0)
