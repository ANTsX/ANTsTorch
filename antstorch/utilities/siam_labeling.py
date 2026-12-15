"""Native pure-PyTorch ANTsImage interface to the SIAM v0.3 whole-head model.

SIAM: Valabregue et al., https://arxiv.org/abs/2605.02737.
Model source: https://github.com/romainVala/SIAM (Apache-2.0).
Published weights: https://zenodo.org/records/17733431 (CC BY 4.0).
"""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import tempfile

import numpy as np
import torch

from ..siam.geometry import canonical_zyx_to_native_image, image_to_canonical_zyx
from ..siam.predictor import (
    _validate_probability_labels,
    atomic_file_lock,
    clear_siam_cache,
    predict_siam_canonical_zyx,
    resolve_siam_precision,
)
from .device_manager import get_default_device
from .get_antstorch_data import get_antstorch_cache_directory, get_antstorch_data


_VALID_SIAM_MODELS = ("v0.3",)

_MODEL_NAME = "pred_DS108_LcsfP_Ano"
# Keep the source-model identity so existing, equivalent Zenodo caches work.
_MODEL_MD5 = "0c3ca6d0730a3dcb924e079af04474c3"
_ARCHIVE_MD5 = "a5845a9dc617346dcc1cb17f520315a6"


def _model_folds(
    folder: Path,
    require_official_md5: bool = True,
    expected_md5: str = _MODEL_MD5,
) -> tuple[int, ...] | None:
    """Return the folds in a complete, atomically installed model bundle."""
    marker = folder / "antstorch_model.json"
    if not marker.is_file():
        return None
    try:
        manifest = json.loads(marker.read_text())
        folds = manifest["folds"]
        md5_ok = (manifest.get("archive_md5") == expected_md5) if require_official_md5 else True
        if (
            not md5_ok
            or not folds
            or not all(isinstance(fold, int) and not isinstance(fold, bool) and fold >= 0 for fold in folds)
        ):
            return None
        files = [folder / "plans.json", folder / "dataset.json"]
        files += [folder / f"fold_{fold}" / "checkpoint_final.pth" for fold in folds]
        if all(path.is_file() and path.stat().st_size > 0 for path in files):
            return tuple(folds)
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return None


def _resolve_custom_model_folder(model_folder: str | Path) -> tuple[Path, tuple[int, ...]]:
    """Validate an explicit SIAM or distilled student model bundle directory."""
    folder = Path(model_folder)
    if not folder.is_dir():
        raise ValueError(f"SIAM model_folder does not exist: {folder}")
    for required in ("plans.json", "dataset.json"):
        target = folder / required
        if not target.is_file() or target.stat().st_size == 0:
            raise ValueError(f"SIAM model_folder is missing non-empty {required}: {folder}")

    manifest_folds = _model_folds(folder, require_official_md5=False)
    if manifest_folds is not None:
        return folder, manifest_folds

    folds = sorted(
        int(path.parent.name[5:])
        for path in folder.glob("fold_*/checkpoint_final.pth")
        if path.parent.name[5:].isdigit() and path.is_file() and path.stat().st_size > 0
    )
    if not folds:
        raise ValueError(f"SIAM model_folder contains no fold_*/checkpoint_final.pth checkpoints: {folder}")
    return folder, tuple(folds)


def _extract_model(
    archive_path: Path,
    destination: Path,
    model_name: str = _MODEL_NAME,
    model_md5: str = _MODEL_MD5,
) -> None:
    """Extract only the inference files, never archive paths or links."""
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive:
            parts = PurePosixPath(member.name).parts
            if not parts or parts[0] != model_name:
                continue
            relative = "/".join(parts[1:])
            wanted = relative in ("plans.json", "dataset.json") or re.fullmatch(
                r"fold_\d+/checkpoint_final\.pth", relative
            )
            if not wanted:
                continue
            if not member.isfile():
                raise ValueError("SIAM archive contains a non-regular inference file.")
            target = destination.joinpath(*parts[1:])
            target.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(member)
            if source is None:
                raise ValueError("SIAM archive member could not be opened.")
            with source, target.open("wb") as output:
                shutil.copyfileobj(source, output, length=8 * 1024 * 1024)

    for filename in ("plans.json", "dataset.json"):
        with (destination / filename).open() as stream:
            json.load(stream)
    folds = sorted(
        int(path.parent.name[5:])
        for path in destination.glob("fold_*/checkpoint_final.pth")
        if path.stat().st_size
    )
    if not folds:
        raise ValueError("SIAM archive contains no model checkpoints.")
    (destination / "antstorch_model.json").write_text(
        json.dumps({"archive_md5": model_md5, "folds": folds})
    )


def _install_cached_siam_bundle(
    cache_subdir: Path,
    file_id: str,
    model_name: str,
    expected_archive_md5: str,
    expected_model_md5: str,
    verbose: bool = False,
) -> tuple[Path, tuple[int, ...]]:
    cache_subdir.mkdir(parents=True, exist_ok=True)
    model_folder = cache_subdir / model_name
    with atomic_file_lock(cache_subdir / "download.lock"):
        folds = _model_folds(model_folder, require_official_md5=True, expected_md5=expected_model_md5)
        if folds is not None:
            return model_folder, folds
        archive_path = Path(get_antstorch_data(file_id, show_progress=verbose))
        checksum = hashlib.md5()
        with archive_path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                checksum.update(chunk)
        if checksum.hexdigest() != expected_archive_md5:
            raise ValueError(f"SIAM archive checksum does not match the {file_id} package.")
        # Extraction stays private until the model structure passes validation.
        with tempfile.TemporaryDirectory(prefix=".install-", dir=cache_subdir) as temporary:
            temporary_path = Path(temporary)
            extracted = temporary_path / "model"
            extracted.mkdir()
            _extract_model(archive_path, extracted, model_name=model_name, model_md5=expected_model_md5)
            if model_folder.exists():
                shutil.rmtree(model_folder)
            extracted.rename(model_folder)
        installed_folds = _model_folds(model_folder, require_official_md5=True, expected_md5=expected_model_md5)
        if installed_folds is None:
            raise RuntimeError(f"SIAM {file_id} archive installation failed validation.")
        return model_folder, installed_folds


def _get_siam_model(verbose: bool = False) -> tuple[Path, tuple[int, ...]]:
    cache = Path(get_antstorch_cache_directory()) / "siam" / "v0.3"
    return _install_cached_siam_bundle(
        cache_subdir=cache,
        file_id="siamV03",
        model_name=_MODEL_NAME,
        expected_archive_md5=_ARCHIVE_MD5,
        expected_model_md5=_MODEL_MD5,
        verbose=verbose,
    )


def siam_labeling(
    image,
    return_probability_images: bool = False,
    voxel_size: float | None = None,
    number_of_folds: int | None = None,
    device: str | torch.device | None = None,
    verbose: bool = False,
    tile_step_size: float | None = None,
    crop_foreground: bool | None = None,
    crop_margin_mm: float = 16.0,
    precision: str = "auto",
    fast: bool = False,
    model: str = "v0.3",
    probability_labels: Sequence[int] | None = None,
    model_folder: str | Path | None = None,
):
    """Segment a whole-head 3-D image with the native PyTorch SIAM engine.

    By default (``model="v0.3"``), runs SIAM's pretrained 5-fold U-Net ensemble
    natively in PyTorch with persistent on-device model and Gaussian-window caching,
    ``channels_last_3d`` layout, ``fp16`` weights/autocast on CUDA/MPS (``fp32`` on CPU),
    0.75 mm resampling, Z-score normalization, ``0.5`` sliding-window step, and no
    test-time mirroring. Pass ``fast=True`` for high-speed 1-fold cropped inference
    with dynamic ``(64, 64, 32)`` stride-aligned tile shrinking, or ``model_folder``
    to load a custom distilled student bundle exported by ``distill_siam_student``.

    Parameters
    ----------
    image : ANTsImage
        Scalar 3-D head image (e.g., T1, T2, FLAIR or CT). Physical geometry
        must be correct. Canonical RAS orientation is applied internally.
    return_probability_images : bool
        Also return per-class probability maps in the input geometry (all 18 classes
        when ``probability_labels is None``, or ordered by ``probability_labels``).
    voxel_size : float or None
        If given, overrides the effective isotropic spacing (mm) passed to the
        model without resampling the grid when equal to ``0.75``, matching
        ``siam-pred -voxelsize``. ``None`` uses the true spacing (unless
        ``fast=True`` auto-enables ``0.75`` for near-isotropic ``0.65-1.05 mm``
        inputs).
    number_of_folds : int or None
        Ensemble only the first ``number_of_folds`` checkpoints. ``None`` uses all
        folds (or ``1`` when ``fast=True``).
    device : str, torch.device or None
        Inference device. ``None`` uses the ANTsTorch session default.
    verbose : bool
        Show download and inference progress.
    tile_step_size : float or None
        Sliding-window step fraction in ``(0, 1]`` (defaults to ``0.75`` under
        ``fast=True``, else ``0.5``).
    crop_foreground : bool or None
        Trim background air around the head with a ``crop_margin_mm`` physical
        halo before resampling and tiling (defaults to ``True`` under ``fast=True``,
        else ``False``). Global nonzero Z-score statistics are preserved.
    crop_margin_mm : float
        Safety halo in millimetres around the detected foreground head box when
        ``crop_foreground=True``.
    precision : str
        ``"auto"`` (``fp16`` on CUDA/MPS, ``fp32`` on CPU), ``"fp32"``, ``"fp16"``,
        or ``"bf16"``.
    fast : bool
        High-speed inference preset: defaults ``number_of_folds=1``,
        ``tile_step_size=0.75``, ``crop_foreground=True``, dynamic ``(64, 64, 32)``
        stride-aligned tile shrinking, and ``voxel_size=0.75`` when all three native
        spacings lie in ``[0.65, 1.05] mm``.
    model : {"v0.3"}
        Pretrained SIAM model bundle when ``model_folder is None``. ``"v0.3"`` selects
        the official 5-fold SIAM v0.3 ensemble.
    probability_labels : sequence of int or None
        Optional subset of class indices ``0..17`` for which normalized posterior
        probability maps are allocated and returned in ``selected_probability_images``
        (and ``probability_images`` when ``return_probability_images=True``).
    model_folder : str, Path or None
        Custom SIAM or distilled student model bundle directory containing
        ``plans.json``, ``dataset.json``, and ``fold_*/checkpoint_final.pth``.

    Returns
    -------
    dict
        ``segmentation_image`` in the input geometry and ``labels`` mapping
        names to label values; optional ``probability_images`` and
        ``selected_probability_images``.
    """
    if image.dimension != 3 or image.has_components:
        raise ValueError("SIAM requires a scalar 3-D image.")
    array = image.numpy().astype(np.float32)
    if not np.isfinite(array).all() or np.ptp(array) == 0:
        raise ValueError("SIAM requires finite, non-constant image intensities.")

    if not isinstance(fast, bool):
        raise ValueError("fast must be a boolean.")
    if not isinstance(model, str) or model.strip() not in _VALID_SIAM_MODELS:
        raise ValueError(f"model must be one of {_VALID_SIAM_MODELS}, got {model!r}.")
    model_key = model.strip()

    if crop_foreground is not None and not isinstance(crop_foreground, bool):
        raise ValueError("crop_foreground must be a boolean.")
    if isinstance(crop_margin_mm, bool) or not isinstance(crop_margin_mm, (int, float, np.number)):
        raise ValueError("crop_margin_mm must be a non-negative number of millimetres.")
    crop_margin_mm = float(crop_margin_mm)
    if not np.isfinite(crop_margin_mm) or crop_margin_mm < 0.0:
        raise ValueError("crop_margin_mm must be a non-negative finite number of millimetres.")

    if tile_step_size is not None:
        if isinstance(tile_step_size, bool) or not isinstance(tile_step_size, (int, float, np.number)):
            raise ValueError("tile_step_size must be a float in (0, 1].")
        tile_step_size = float(tile_step_size)
        if not np.isfinite(tile_step_size) or tile_step_size <= 0.0 or tile_step_size > 1.0:
            raise ValueError("tile_step_size must be in (0, 1].")

    if voxel_size is not None:
        if isinstance(voxel_size, bool) or not isinstance(voxel_size, (int, float, np.number)):
            raise ValueError("voxel_size must be a positive number of millimetres.")
        voxel_size = float(voxel_size)
        if not np.isfinite(voxel_size) or voxel_size <= 0.0:
            raise ValueError("voxel_size must be a positive number of millimetres.")

    if number_of_folds is not None and (
        isinstance(number_of_folds, bool)
        or not isinstance(number_of_folds, (int, np.integer))
        or number_of_folds < 1
    ):
        raise ValueError("number_of_folds must be a positive integer.")

    validated_prob_labels = _validate_probability_labels(probability_labels)

    effective_fast = bool(fast)
    resolved_device = get_default_device() if device is None else torch.device(device)
    resolve_siam_precision(resolved_device, precision, fast=effective_fast)

    if model_folder is not None:
        resolved_folder, folds = _resolve_custom_model_folder(model_folder)
    else:
        resolved_folder, folds = _get_siam_model(verbose)

    effective_num_folds = number_of_folds
    if effective_num_folds is None and effective_fast:
        effective_num_folds = 1
    effective_step = (0.75 if effective_fast else 0.5) if tile_step_size is None else float(tile_step_size)
    effective_crop = bool(effective_fast) if crop_foreground is None else bool(crop_foreground)

    if effective_num_folds is not None:
        if effective_num_folds > len(folds):
            raise ValueError(f"number_of_folds must be at most {len(folds)}.")
        folds = tuple(folds[: int(effective_num_folds)])

    data_czyx, canonical_tx = image_to_canonical_zyx(image, array=array)
    spacing_zyx = canonical_tx.canonical_zyx_spacing

    effective_voxel_size = voxel_size
    if effective_fast and effective_voxel_size is None and all(0.65 <= s <= 1.05 for s in spacing_zyx):
        effective_voxel_size = 0.75
    if effective_voxel_size is not None:
        spacing_zyx = (float(effective_voxel_size), float(effective_voxel_size), float(effective_voxel_size))

    pred_kwargs = {
        "data_czyx": data_czyx,
        "spacing_zyx": spacing_zyx,
        "model_folder": resolved_folder,
        "folds": folds,
        "device": resolved_device,
        "return_probabilities": bool(return_probability_images),
        "tile_step_size": effective_step,
        "crop_foreground": effective_crop,
        "crop_margin_mm": crop_margin_mm,
        "precision": precision,
        "verbose": bool(verbose),
    }
    if validated_prob_labels is not None:
        pred_kwargs["probability_labels"] = validated_prob_labels
    if effective_fast:
        pred_kwargs["dynamic_tile_size"] = True

    prediction = predict_siam_canonical_zyx(**pred_kwargs)

    result = {
        "segmentation_image": canonical_zyx_to_native_image(
            prediction["segmentation"], image, canonical_tx
        ),
        "labels": prediction["labels"],
    }
    if "selected_probabilities" in prediction and prediction["selected_probabilities"] is not None:
        unique_imgs = {
            int(lbl): canonical_zyx_to_native_image(arr, image, canonical_tx)
            for lbl, arr in prediction["selected_probabilities"].items()
        }
        assert validated_prob_labels is not None
        result["selected_probability_images"] = {int(lbl): unique_imgs[int(lbl)] for lbl in validated_prob_labels}
        if return_probability_images:
            result["probability_images"] = [unique_imgs[int(lbl)] for lbl in validated_prob_labels]
    elif return_probability_images and prediction["probabilities"] is not None:
        result["probability_images"] = [
            canonical_zyx_to_native_image(prob, image, canonical_tx)
            for prob in prediction["probabilities"]
        ]
    return result


__all__ = ["clear_siam_cache", "siam_labeling"]
