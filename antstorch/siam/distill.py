"""Stage 3/4: K-fold SIAM teacher-ensemble to single/slim student distillation.

Trains a single-pass ``1.0x`` or slim ``0.75x``-width pure-PyTorch SIAM student
against a frozen multi-fold SIAM teacher ensemble using temperature-scaled KL
divergence + soft multi-class Dice loss with 3D intensity/contrast domain
randomization, and exports a standard SIAM ``plans.json`` + ``dataset.json`` +
``fold_0/checkpoint_final.pth`` bundle loadable directly by ``siam_labeling``.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Sequence

import ants
import numpy as np
import torch
import torch.nn.functional as F

from ..utilities.device_manager import get_default_device
from .geometry import image_to_canonical_zyx
from .network import build_siam_network_from_plans
from .predictor import _pad_to_min_shape_on_device, get_cached_siam_bundle, resample_data_on_device


def _scale_stage_channels(ch: int, width_multiplier: float, min_channels: int = 4) -> int:
    if abs(width_multiplier - 1.0) <= 1e-8:
        return int(ch)
    divisor = 4 if ch >= 32 else 2
    scaled = int(round((float(ch) * float(width_multiplier)) / divisor)) * divisor
    return max(int(min_channels), scaled)


def make_slim_siam_plans(
    plans: dict[str, Any],
    width_multiplier: float = 0.75,
    min_channels: int = 4,
    configuration: str = "3d_fullres",
) -> dict[str, Any]:
    """Return a copy of ``plans`` with ``features_per_stage`` scaled by ``width_multiplier``."""
    mult = float(width_multiplier)
    if not np.isfinite(mult) or mult <= 0.0:
        raise ValueError(f"width_multiplier must be a positive finite float, got {width_multiplier!r}.")

    slim_plans = copy.deepcopy(plans)
    configs = slim_plans.get("configurations")
    if not isinstance(configs, dict) or configuration not in configs:
        raise ValueError(f"plans.json does not contain configuration {configuration!r}.")
    arch_kwargs = configs[configuration]["architecture"]["arch_kwargs"]
    orig_features = arch_kwargs["features_per_stage"]
    if isinstance(orig_features, int):
        arch_kwargs["features_per_stage"] = _scale_stage_channels(orig_features, mult, min_channels=min_channels)
    else:
        arch_kwargs["features_per_stage"] = [
            _scale_stage_channels(int(c), mult, min_channels=min_channels) for c in orig_features
        ]
    if arch_kwargs.get("stem_channels") is not None:
        arch_kwargs["stem_channels"] = _scale_stage_channels(
            int(arch_kwargs["stem_channels"]), mult, min_channels=min_channels
        )
    return slim_plans


def build_slim_siam_student(
    plans: dict[str, Any],
    width_multiplier: float = 0.75,
    dataset_json: dict[str, Any] | None = None,
    configuration: str = "3d_fullres",
) -> torch.nn.Module:
    """Build a slimmed pure-PyTorch SIAM student network from ``plans``."""
    student_plans = make_slim_siam_plans(
        plans,
        width_multiplier=width_multiplier,
        configuration=configuration,
    )
    student = build_siam_network_from_plans(
        student_plans,
        dataset_json=dataset_json,
        configuration=configuration,
        deep_supervision=False,
    )
    student.siam_plans = student_plans  # type: ignore[attr-defined]
    student.width_multiplier = float(width_multiplier)  # type: ignore[attr-defined]
    return student


def augment_domain_randomized_patch(
    patch_5d: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Apply contrast-agnostic 3D intensity domain randomization and re-Z-score per channel."""
    bsz, channels, depth, height, width = patch_5d.shape
    device = patch_5d.device
    out = patch_5d.clone().to(torch.float32)

    p_min = out.amin(dim=(2, 3, 4), keepdim=True)
    p_max = out.amax(dim=(2, 3, 4), keepdim=True)
    span = torch.clamp(p_max - p_min, min=1e-6)
    unit = (out - p_min) / span

    # Random contrast gamma in [0.65, 1.55]
    rand_gamma = torch.empty((bsz, channels, 1, 1, 1), device="cpu").uniform_(0.65, 1.55, generator=generator).to(device)
    unit = torch.pow(torch.clamp(unit, 0.0, 1.0) + 1e-6, rand_gamma)

    # Random contrast inversion (p = 0.25) to promote MRI/CT contrast invariance
    invert_mask = (
        torch.empty((bsz, channels, 1, 1, 1), device="cpu").uniform_(0.0, 1.0, generator=generator).to(device) < 0.25
    )
    unit = torch.where(invert_mask, 1.0 - unit, unit)

    # Smooth low-frequency 3D multiplicative bias field
    coarse_bias = torch.empty((bsz, channels, 3, 3, 3), device="cpu").normal_(0.0, 0.18, generator=generator).to(device)
    bias_field = torch.exp(
        F.interpolate(coarse_bias, size=(depth, height, width), mode="trilinear", align_corners=False)
    )
    perturbed = unit * bias_field

    # Additive Gaussian noise
    noise_sigma = torch.empty((bsz, channels, 1, 1, 1), device="cpu").uniform_(0.0, 0.06, generator=generator).to(device)
    noise = torch.empty(out.shape, device="cpu").normal_(0.0, 1.0, generator=generator).to(device) * noise_sigma
    perturbed = perturbed + noise

    mean = perturbed.mean(dim=(2, 3, 4), keepdim=True)
    std = torch.clamp(perturbed.std(dim=(2, 3, 4), keepdim=True, unbiased=False), min=1e-6)
    return (perturbed - mean) / std


def siam_distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 2.0,
    kl_weight: float = 0.7,
    dice_weight: float = 0.3,
) -> torch.Tensor:
    """Compute temperature-scaled KL divergence + multi-class soft Dice distillation loss."""
    temp = float(temperature)
    if temp <= 0.0:
        raise ValueError("temperature must be positive.")

    s_fp32 = student_logits.to(torch.float32)
    t_fp32 = teacher_logits.detach().to(torch.float32)

    teacher_probs_t = F.softmax(t_fp32 / temp, dim=1)
    student_log_probs_t = F.log_softmax(s_fp32 / temp, dim=1)
    # Sum over classes, average over batch and 3D voxels, scaled by T^2.
    kl_per_voxel = F.kl_div(student_log_probs_t, teacher_probs_t, reduction="none").sum(dim=1)
    loss_kl = (temp * temp) * kl_per_voxel.mean()

    student_probs = F.softmax(s_fp32, dim=1)
    teacher_probs = F.softmax(t_fp32, dim=1)
    spatial_dims = tuple(range(2, s_fp32.ndim))
    intersection = (student_probs * teacher_probs).sum(dim=spatial_dims)
    denominator = student_probs.sum(dim=spatial_dims) + teacher_probs.sum(dim=spatial_dims)
    soft_dice = (2.0 * intersection + 1e-5) / (denominator + 1e-5)
    loss_dice = 1.0 - soft_dice.mean()

    return float(kl_weight) * loss_kl + float(dice_weight) * loss_dice


def export_siam_student_bundle(
    student: torch.nn.Module,
    plans: dict[str, Any],
    dataset_json: dict[str, Any],
    output_model_folder: str | Path,
    configuration: str = "3d_fullres",
    width_multiplier: float = 1.0,
) -> Path:
    """Export ``student`` in standard SIAM ``plans.json`` + ``fold_0/checkpoint_final.pth`` layout."""
    out_dir = Path(output_model_folder)
    fold_dir = out_dir / "fold_0"
    fold_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "plans.json").write_text(json.dumps(plans, indent=2))
    (out_dir / "dataset.json").write_text(json.dumps(dataset_json, indent=2))

    cpu_weights = {k: v.detach().cpu() for k, v in student.state_dict().items()}
    checkpoint = {
        "trainer_name": "antstorch.siam.distill",
        "init_args": {"configuration": configuration},
        "inference_allowed_mirroring_axes": None,
        "network_weights": cpu_weights,
    }
    torch.save(checkpoint, fold_dir / "checkpoint_final.pth")
    (out_dir / "antstorch_model.json").write_text(
        json.dumps(
            {
                "archive_md5": "antstorch_siam_student",
                "folds": [0],
                "width_multiplier": float(width_multiplier),
            },
            indent=2,
        )
    )
    return out_dir


def _prepare_training_volume_on_device(
    item: ants.ANTsImage | np.ndarray | torch.Tensor,
    target_spacing: list[float],
    min_patch_size: tuple[int, int, int],
    device: torch.device,
) -> torch.Tensor:
    """Convert an ``ANTsImage`` or array into a Z-scored, target-spaced ``(C, Z, Y, X)`` tensor."""
    if isinstance(item, ants.ANTsImage):
        if item.dimension != 3 or item.has_components:
            raise ValueError("Distillation requires scalar 3-D ANTsImage volumes.")
        czyx, transform = image_to_canonical_zyx(item)
        spacing = list(transform.canonical_zyx_spacing)
    elif isinstance(item, torch.Tensor):
        arr = item.detach().cpu().numpy().astype(np.float32, copy=False)
        czyx = arr[None] if arr.ndim == 3 else arr
        spacing = list(target_spacing)
    else:
        arr = np.asarray(item, dtype=np.float32)
        czyx = arr[None] if arr.ndim == 3 else arr
        spacing = list(target_spacing)

    if czyx.ndim != 4:
        raise ValueError(f"Expected 3-D or 4-D training volume, got shape {czyx.shape}.")

    vol = torch.from_numpy(np.ascontiguousarray(czyx, dtype=np.float32)).to(device=device)
    for ch in range(vol.shape[0]):
        mean = vol[ch].mean()
        std = torch.clamp(vol[ch].std(unbiased=False), min=1e-6)
        vol[ch] = (vol[ch] - mean) / std

    new_shape = tuple(
        max(1, int(round(float(os_i) / float(ns_i) * int(sh_i))))
        for os_i, ns_i, sh_i in zip(spacing, target_spacing, vol.shape[1:])
    )
    vol = resample_data_on_device(
        vol,
        new_shape=new_shape,  # type: ignore[arg-type]
        current_spacing=spacing,
        new_spacing=target_spacing,
        order=3,
        order_z=0,
    )
    padded, _ = _pad_to_min_shape_on_device(vol, min_patch_size)
    return padded


def distill_siam_student(
    images: Sequence[ants.ANTsImage | np.ndarray | torch.Tensor],
    output_model_folder: str | Path,
    teacher_model_folder: str | Path | None = None,
    teacher_folds: Sequence[int] | None = None,
    width_multiplier: float = 0.75,
    patch_size: tuple[int, int, int] | None = None,
    steps: int = 100,
    batch_size: int = 1,
    learning_rate: float = 1e-3,
    temperature: float = 2.0,
    kl_weight: float = 0.7,
    dice_weight: float = 0.3,
    domain_randomization: bool = True,
    configuration: str = "3d_fullres",
    device: str | torch.device | None = None,
    seed: int = 42,
    verbose: bool = False,
) -> dict[str, Any]:
    """Distill a multi-fold SIAM teacher ensemble into a single-pass or slim student bundle.

    Parameters
    ----------
    images : sequence of ANTsImage, ndarray or Tensor
        Unlabeled 3-D head images used to sample distillation patches.
    output_model_folder : str or Path
        Destination directory for the exported ``plans.json`` + ``dataset.json`` +
        ``fold_0/checkpoint_final.pth`` bundle.
    teacher_model_folder : str, Path or None
        Folder containing teacher ``plans.json``, ``dataset.json``, and ``fold_*``
        checkpoints. If ``None``, resolves the default cached SIAM v0.3 bundle.
    teacher_folds : sequence of int or None
        Teacher folds to ensemble. ``None`` uses all discovered teacher folds.
    width_multiplier : float
        Channel width multiplier for the student (``1.0`` for full-width single-pass
        distillation, ``0.75`` for slim ``~1.8x``-faster student).

    Returns
    -------
    dict
        Summary containing ``model_folder``, ``losses``, ``width_multiplier``,
        ``student_parameters``, and ``teacher_parameters_per_fold``.
    """
    if not images:
        raise ValueError("images must contain at least one 3-D volume.")
    if steps < 1 or batch_size < 1:
        raise ValueError("steps and batch_size must be positive integers.")

    resolved_device = get_default_device() if device is None else torch.device(device)

    if teacher_model_folder is None:
        from ..utilities.siam_labeling import _get_siam_model

        resolved_teacher_folder, default_folds = _get_siam_model(verbose=verbose)
        folds_tuple = tuple(int(f) for f in (default_folds if teacher_folds is None else teacher_folds))
    else:
        resolved_teacher_folder = Path(teacher_model_folder)
        if teacher_folds is None:
            discovered = sorted(
                int(p.parent.name[5:])
                for p in resolved_teacher_folder.glob("fold_*/checkpoint_final.pth")
                if p.parent.name[5:].isdigit() and p.stat().st_size > 0
            )
            if not discovered:
                raise ValueError(f"No fold_*/checkpoint_final.pth found in {resolved_teacher_folder}.")
            folds_tuple = tuple(discovered)
        else:
            folds_tuple = tuple(int(f) for f in teacher_folds)

    teacher_plans, dataset_json, teacher_models = get_cached_siam_bundle(
        resolved_teacher_folder,
        folds=folds_tuple,
        device=resolved_device,
        configuration=configuration,
    )
    cfg = teacher_plans["configurations"][configuration]
    target_spacing = [float(s) for s in cfg["spacing"]]
    effective_patch = (
        tuple(int(p) for p in cfg["patch_size"])
        if patch_size is None
        else (int(patch_size[0]), int(patch_size[1]), int(patch_size[2]))
    )

    rng = torch.Generator(device="cpu")
    rng.manual_seed(int(seed))

    with torch.random.fork_rng():
        torch.manual_seed(int(seed))
        student = build_slim_siam_student(
            teacher_plans,
            width_multiplier=width_multiplier,
            dataset_json=dataset_json,
            configuration=configuration,
        )
    student_plans: dict[str, Any] = student.siam_plans  # type: ignore[attr-defined]
    student.to(resolved_device)
    student.train()

    prepared_volumes = [
        _prepare_training_volume_on_device(
            img,
            target_spacing=target_spacing,
            min_patch_size=effective_patch,  # type: ignore[arg-type]
            device=resolved_device,
        )
        for img in images
    ]

    optimizer = torch.optim.AdamW(student.parameters(), lr=float(learning_rate), weight_decay=1e-4)
    losses: list[float] = []
    pz, py, px = effective_patch

    for step_idx in range(int(steps)):
        clean_patches: list[torch.Tensor] = []
        for _ in range(int(batch_size)):
            vol_idx = int(torch.randint(0, len(prepared_volumes), (1,), generator=rng).item())
            vol = prepared_volumes[vol_idx]
            _, vz, vy, vx = vol.shape
            z0 = int(torch.randint(0, vz - pz + 1, (1,), generator=rng).item()) if vz > pz else 0
            y0 = int(torch.randint(0, vy - py + 1, (1,), generator=rng).item()) if vy > py else 0
            x0 = int(torch.randint(0, vx - px + 1, (1,), generator=rng).item()) if vx > px else 0
            clean_patches.append(vol[:, z0 : z0 + pz, y0 : y0 + py, x0 : x0 + px])

        teacher_batch = torch.stack(clean_patches, dim=0)
        with torch.no_grad():
            teacher_logits = teacher_models[0](teacher_batch).to(torch.float32)
            for t_model in teacher_models[1:]:
                teacher_logits.add_(t_model(teacher_batch).to(torch.float32))
            if len(teacher_models) > 1:
                teacher_logits.div_(float(len(teacher_models)))

        student_batch = (
            augment_domain_randomized_patch(teacher_batch, generator=rng)
            if domain_randomization
            else teacher_batch
        )

        optimizer.zero_grad(set_to_none=True)
        student_logits = student(student_batch)
        loss = siam_distillation_loss(
            student_logits,
            teacher_logits,
            temperature=temperature,
            kl_weight=kl_weight,
            dice_weight=dice_weight,
        )
        if not bool(torch.isfinite(loss).item()):
            raise RuntimeError(f"Non-finite SIAM distillation loss encountered at step {step_idx}: {loss.item()}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=5.0)
        optimizer.step()

        loss_val = float(loss.detach().cpu().item())
        losses.append(loss_val)
        if verbose:
            print(f"SIAM distillation step {step_idx + 1}/{steps}: loss={loss_val:.5f}")

    student.eval()
    out_dir = export_siam_student_bundle(
        student,
        plans=student_plans,
        dataset_json=dataset_json,
        output_model_folder=output_model_folder,
        configuration=configuration,
        width_multiplier=width_multiplier,
    )
    student_params = sum(p.numel() for p in student.parameters())
    teacher_params = sum(p.numel() for p in teacher_models[0].parameters())
    return {
        "model_folder": out_dir,
        "losses": losses,
        "width_multiplier": float(width_multiplier),
        "student_parameters": int(student_params),
        "teacher_parameters_per_fold": int(teacher_params),
    }
