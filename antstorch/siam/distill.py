"""Stage 3/4: K-fold SIAM teacher-ensemble to single/slim student distillation.

Trains a single-pass ``1.0x`` or slim ``0.75x``-width pure-PyTorch SIAM student
against a frozen multi-fold SIAM teacher ensemble using structured top-k teacher
channel initialization, temperature-scaled KL divergence + soft multi-class Dice
loss, cosine learning-rate annealing, optional precomputed teacher-patch caching,
and 3D intensity/contrast domain randomization, exporting a standard SIAM
``plans.json`` + ``dataset.json`` + ``fold_0/checkpoint_final.pth`` bundle.
"""

from __future__ import annotations

from collections.abc import Sequence
import copy
import json
import math
from pathlib import Path
from typing import Any

import ants
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from ..utilities.device_manager import get_default_device
from .geometry import compute_head_foreground_bbox, get_nonzero_bbox, image_to_canonical_zyx
from .network import (
    BasicBlockD,
    ConvDropoutNormReLU,
    PlainConvUNet,
    ResidualEncoderUNet,
    build_siam_network_from_plans,
)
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


def _topk_channel_indices(scores: torch.Tensor, k: int) -> torch.Tensor:
    k_eff = min(int(k), int(scores.numel()))
    if k_eff == int(scores.numel()):
        return torch.arange(k_eff, device=scores.device, dtype=torch.long)
    _, top_idx = torch.topk(scores, k=k_eff, largest=True, sorted=False)
    return torch.sort(top_idx).values


def _cdnr_out_importance(blk: ConvDropoutNormReLU) -> torch.Tensor:
    w = blk.conv.weight.detach().float()
    reduce_dims = tuple(range(1, w.ndim))
    imp = torch.linalg.vector_norm(w, ord=2, dim=reduce_dims)
    norm_mod = getattr(blk, "norm", None)
    if norm_mod is not None and getattr(norm_mod, "weight", None) is not None:
        imp = imp * (norm_mod.weight.detach().float().abs() + 1e-4)
    return imp


def _copy_sliced_cdnr(
    s_blk: ConvDropoutNormReLU,
    t_blk: ConvDropoutNormReLU,
    out_idx: torch.Tensor,
    in_idx: torch.Tensor,
) -> None:
    fan_scale = math.sqrt(float(t_blk.conv.in_channels) / float(max(1, int(in_idx.numel()))))
    t_w = t_blk.conv.weight.detach().float()
    sliced_w = t_w.index_select(0, out_idx).index_select(1, in_idx) * fan_scale
    s_blk.conv.weight.data.copy_(sliced_w.to(dtype=s_blk.conv.weight.dtype, device=s_blk.conv.weight.device))
    if s_blk.conv.bias is not None and t_blk.conv.bias is not None:
        sliced_b = t_blk.conv.bias.detach().float().index_select(0, out_idx)
        s_blk.conv.bias.data.copy_(sliced_b.to(dtype=s_blk.conv.bias.dtype, device=s_blk.conv.bias.device))

    s_norm = getattr(s_blk, "norm", None)
    t_norm = getattr(t_blk, "norm", None)
    if s_norm is not None and t_norm is not None:
        for attr in ("weight", "bias", "running_mean", "running_var"):
            s_t = getattr(s_norm, attr, None)
            t_t = getattr(t_norm, attr, None)
            if isinstance(s_t, torch.Tensor) and isinstance(t_t, torch.Tensor) and s_t.ndim == 1:
                s_t.data.copy_(t_t.detach().float().index_select(0, out_idx).to(dtype=s_t.dtype, device=s_t.device))


def _project_unet_decoder(
    s_dec: nn.Module,
    t_dec: nn.Module,
    stage_indices: list[torch.Tensor],
    teacher_stage_channels: list[int],
) -> None:
    cur_below_idx = stage_indices[-1]
    num_dec_stages = len(s_dec.stages)  # type: ignore[arg-type]
    for d in range(num_dec_stages):
        skip_pos = -(d + 2)
        skip_idx = stage_indices[skip_pos]
        t_skip_ch = int(teacher_stage_channels[skip_pos])

        s_tc = s_dec.transpconvs[d]  # type: ignore[index]
        t_tc = t_dec.transpconvs[d]  # type: ignore[index]
        t_tc_w = t_tc.weight.detach().float().index_select(0, cur_below_idx)
        tc_reduce = (0, *range(2, t_tc_w.ndim))
        tc_scores = torch.linalg.vector_norm(t_tc_w, ord=2, dim=tc_reduce)
        tc_out_idx = _topk_channel_indices(tc_scores, int(s_tc.out_channels))

        tc_scale = math.sqrt(float(t_tc.in_channels) / float(max(1, int(cur_below_idx.numel()))))
        s_tc.weight.data.copy_(
            (t_tc_w.index_select(1, tc_out_idx) * tc_scale).to(dtype=s_tc.weight.dtype, device=s_tc.weight.device)
        )
        if s_tc.bias is not None and t_tc.bias is not None:
            s_tc.bias.data.copy_(
                t_tc.bias.detach().float().index_select(0, tc_out_idx).to(
                    dtype=s_tc.bias.dtype, device=s_tc.bias.device
                )
            )

        cur_in_idx = torch.cat([tc_out_idx, skip_idx + t_skip_ch], dim=0)
        s_convs = s_dec.stages[d].convs  # type: ignore[index]
        t_convs = t_dec.stages[d].convs  # type: ignore[index]
        for c_i in range(len(s_convs)):
            s_cblk: ConvDropoutNormReLU = s_convs[c_i]
            t_cblk: ConvDropoutNormReLU = t_convs[c_i]
            scores = _cdnr_out_importance(t_cblk)
            if c_i == len(s_convs) - 1:
                t_seg_w = t_dec.seg_layers[d].weight.detach().float()  # type: ignore[index]
                head_imp = torch.linalg.vector_norm(t_seg_w, ord=2, dim=(0, *range(2, t_seg_w.ndim)))
                scores = scores * (head_imp + 1e-4)
            out_idx = _topk_channel_indices(scores, int(s_cblk.output_channels))
            _copy_sliced_cdnr(s_cblk, t_cblk, out_idx, cur_in_idx)
            cur_in_idx = out_idx

        cur_below_idx = cur_in_idx
        s_seg = s_dec.seg_layers[d]  # type: ignore[index]
        t_seg = t_dec.seg_layers[d]  # type: ignore[index]
        seg_scale = math.sqrt(float(t_seg.in_channels) / float(max(1, int(cur_below_idx.numel()))))
        s_seg.weight.data.copy_(
            (t_seg.weight.detach().float().index_select(1, cur_below_idx) * seg_scale).to(
                dtype=s_seg.weight.dtype, device=s_seg.weight.device
            )
        )
        if s_seg.bias is not None and t_seg.bias is not None:
            s_seg.bias.data.copy_(t_seg.bias.detach().float().to(dtype=s_seg.bias.dtype, device=s_seg.bias.device))


def initialize_slim_student_from_teacher(
    student: torch.nn.Module,
    teacher: torch.nn.Module,
) -> bool:
    """Warm-initialize a slimmed or full-width SIAM student from ``teacher`` via structured top-k L2 projection."""
    with torch.no_grad():
        if isinstance(student, ResidualEncoderUNet) and isinstance(teacher, ResidualEncoderUNet):
            s_enc, t_enc = student.encoder, teacher.encoder
            if len(s_enc.stages) != len(t_enc.stages):
                return False
            # Verify BasicBlockD stages
            if not all(
                isinstance(b, BasicBlockD)
                for stage in t_enc.stages
                for b in getattr(stage, "blocks", ())
            ):
                return False

            dev = next(teacher.parameters()).device
            stage_indices: list[torch.Tensor] = []
            for s_idx in range(len(s_enc.stages)):
                t_blocks = t_enc.stages[s_idx].blocks
                imp = torch.zeros(int(t_enc.output_channels[s_idx]), device=dev, dtype=torch.float32)
                if s_idx == 0 and t_enc.stem is not None and t_enc.stem.output_channels == t_enc.output_channels[0]:
                    imp = imp + _cdnr_out_importance(t_enc.stem.convs[-1])
                for blk in t_blocks:
                    imp = imp + _cdnr_out_importance(blk.conv2)
                    if blk.skip is not None:
                        for mod in blk.skip:
                            if isinstance(mod, ConvDropoutNormReLU):
                                imp = imp + _cdnr_out_importance(mod)
                stage_indices.append(_topk_channel_indices(imp, int(s_enc.output_channels[s_idx])))

            first_in_ch = (
                int(s_enc.stem.convs[0].input_channels)
                if s_enc.stem is not None
                else int(s_enc.stages[0].blocks[0].input_channels)
            )
            in_idx_0 = torch.arange(first_in_ch, device=dev, dtype=torch.long)

            if s_enc.stem is not None and t_enc.stem is not None:
                if int(s_enc.stem.output_channels) == int(s_enc.output_channels[0]) and int(
                    t_enc.stem.output_channels
                ) == int(t_enc.output_channels[0]):
                    stem_idx = stage_indices[0]
                else:
                    stem_idx = _topk_channel_indices(
                        _cdnr_out_importance(t_enc.stem.convs[-1]),
                        int(s_enc.stem.output_channels),
                    )
                _copy_sliced_cdnr(s_enc.stem.convs[0], t_enc.stem.convs[0], stem_idx, in_idx_0)
                prev_stage_idx = stem_idx
            else:
                prev_stage_idx = in_idx_0

            for s_idx in range(len(s_enc.stages)):
                s_blocks = s_enc.stages[s_idx].blocks
                t_blocks = t_enc.stages[s_idx].blocks
                out_s = stage_indices[s_idx]
                for b_idx in range(len(s_blocks)):
                    s_blk: BasicBlockD = s_blocks[b_idx]
                    t_blk: BasicBlockD = t_blocks[b_idx]
                    blk_in = prev_stage_idx if b_idx == 0 else out_s

                    t_c2_w = t_blk.conv2.conv.weight.detach().float().index_select(0, out_s)
                    downstream = torch.linalg.vector_norm(t_c2_w, ord=2, dim=(0, *range(2, t_c2_w.ndim)))
                    mid_scores = _cdnr_out_importance(t_blk.conv1) * (downstream + 1e-4)
                    mid_idx = _topk_channel_indices(mid_scores, int(s_blk.conv1.output_channels))

                    _copy_sliced_cdnr(s_blk.conv1, t_blk.conv1, mid_idx, blk_in)
                    _copy_sliced_cdnr(s_blk.conv2, t_blk.conv2, out_s, mid_idx)
                    if s_blk.skip is not None and t_blk.skip is not None:
                        s_projs = [m for m in s_blk.skip if isinstance(m, ConvDropoutNormReLU)]
                        t_projs = [m for m in t_blk.skip if isinstance(m, ConvDropoutNormReLU)]
                        if s_projs and t_projs:
                            _copy_sliced_cdnr(s_projs[0], t_projs[0], out_s, blk_in)
                prev_stage_idx = out_s

            _project_unet_decoder(
                student.decoder,
                teacher.decoder,
                stage_indices=stage_indices,
                teacher_stage_channels=[int(c) for c in t_enc.output_channels],
            )
            return True

        if isinstance(student, PlainConvUNet) and isinstance(teacher, PlainConvUNet):
            s_enc_p, t_enc_p = student.encoder, teacher.encoder
            if len(s_enc_p.stages) != len(t_enc_p.stages):
                return False
            dev = next(teacher.parameters()).device
            stage_indices = []
            first_scb = s_enc_p.stages[0][-1]
            cur_in = torch.arange(int(first_scb.convs[0].input_channels), device=dev, dtype=torch.long)
            for s_idx in range(len(s_enc_p.stages)):
                s_scb = s_enc_p.stages[s_idx][-1]
                t_scb = t_enc_p.stages[s_idx][-1]
                for c_i in range(len(s_scb.convs)):
                    s_cblk = s_scb.convs[c_i]
                    t_cblk = t_scb.convs[c_i]
                    out_idx = _topk_channel_indices(_cdnr_out_importance(t_cblk), int(s_cblk.output_channels))
                    _copy_sliced_cdnr(s_cblk, t_cblk, out_idx, cur_in)
                    cur_in = out_idx
                stage_indices.append(cur_in)

            _project_unet_decoder(
                student.decoder,
                teacher.decoder,
                stage_indices=stage_indices,
                teacher_stage_channels=[int(c) for c in t_enc_p.output_channels],
            )
            return True

    return False


def augment_domain_randomized_patch(
    patch_5d: torch.Tensor,
    generator: torch.Generator | None = None,
    allow_inversion: bool = True,
) -> torch.Tensor:
    """Apply contrast-agnostic 3D intensity domain randomization and re-Z-score per channel."""
    bsz, channels, depth, height, width = patch_5d.shape
    device = patch_5d.device
    out = patch_5d.clone().to(torch.float32)

    p_min = out.amin(dim=(2, 3, 4), keepdim=True)
    p_max = out.amax(dim=(2, 3, 4), keepdim=True)
    span = torch.clamp(p_max - p_min, min=1e-6)
    unit = (out - p_min) / span

    # Random contrast gamma in [0.70, 1.45]
    rand_gamma = torch.empty((bsz, channels, 1, 1, 1), device="cpu").uniform_(0.70, 1.45, generator=generator).to(device)
    unit = torch.pow(torch.clamp(unit, 0.0, 1.0) + 1e-6, rand_gamma)

    if allow_inversion:
        invert_mask = (
            torch.empty((bsz, channels, 1, 1, 1), device="cpu").uniform_(0.0, 1.0, generator=generator).to(device) < 0.20
        )
        unit = torch.where(invert_mask, 1.0 - unit, unit)

    # Smooth low-frequency 3D multiplicative bias field
    coarse_bias = torch.empty((bsz, channels, 3, 3, 3), device="cpu").normal_(0.0, 0.14, generator=generator).to(device)
    bias_field = torch.exp(
        F.interpolate(coarse_bias, size=(depth, height, width), mode="trilinear", align_corners=False)
    )
    perturbed = unit * bias_field

    # Additive Gaussian noise
    noise_sigma = torch.empty((bsz, channels, 1, 1, 1), device="cpu").uniform_(0.0, 0.04, generator=generator).to(device)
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
    # Average soft Dice across classes actually present in the teacher patch so absent classes do not dilute gradients.
    active_class = teacher_probs.amax(dim=spatial_dims) > 1e-3
    soft_dice = (2.0 * intersection + 1e-5) / (denominator + 1e-5)
    if bool(active_class.any()):
        loss_dice = 1.0 - soft_dice[active_class].mean()
    else:
        loss_dice = 1.0 - soft_dice.mean()

    return float(kl_weight) * loss_kl + float(dice_weight) * loss_dice


def export_siam_student_bundle(
    student: torch.nn.Module,
    plans: dict[str, Any],
    dataset_json: dict[str, Any],
    output_model_folder: str | Path,
    configuration: str = "3d_fullres",
    width_multiplier: float = 1.0,
    archive_md5: str = "antstorch_siam_student",
) -> Path:
    """Export ``student`` in standard SIAM ``plans.json`` + ``fold_0/checkpoint_final.pth`` layout."""
    out_dir = Path(output_model_folder)
    fold_dir = out_dir / "fold_0"
    fold_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "plans.json").write_text(json.dumps(plans, indent=2))
    (out_dir / "dataset.json").write_text(json.dumps(dataset_json, indent=2))

    seen_tensors: dict[tuple[int, tuple[int, ...], torch.dtype], torch.Tensor] = {}
    cpu_weights: dict[str, torch.Tensor] = {}
    for key, val in student.state_dict().items():
        sig = (int(val.data_ptr()), tuple(int(s) for s in val.shape), val.dtype)
        shared = seen_tensors.get(sig)
        if shared is None:
            shared = val.detach().cpu().contiguous()
            seen_tensors[sig] = shared
        cpu_weights[key] = shared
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
                "archive_md5": str(archive_md5),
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
    crop_foreground: bool = True,
) -> torch.Tensor:
    """Convert an ``ANTsImage`` or array into a Z-scored, head-cropped, target-spaced ``(C, Z, Y, X)`` tensor."""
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

    # Match inference global Z-score statistics on the nonzero bounding box, then crop foreground air.
    nz_bbox = get_nonzero_bbox(czyx)
    nz_data = czyx[
        :,
        nz_bbox[0][0] : nz_bbox[0][1],
        nz_bbox[1][0] : nz_bbox[1][1],
        nz_bbox[2][0] : nz_bbox[2][1],
    ]
    ch_means = [float(nz_data[c].mean(dtype=np.float64)) for c in range(nz_data.shape[0])]
    ch_stds = [max(float(nz_data[c].std(dtype=np.float64)), 1e-6) for c in range(nz_data.shape[0])]

    if crop_foreground and min(nz_data.shape[1:]) >= 16:
        rel_bbox = compute_head_foreground_bbox(
            nz_data,
            spacing_zyx=(float(spacing[0]), float(spacing[1]), float(spacing[2])),
            margin_mm=16.0,
        )
        cropped = nz_data[
            :,
            rel_bbox[0][0] : rel_bbox[0][1],
            rel_bbox[1][0] : rel_bbox[1][1],
            rel_bbox[2][0] : rel_bbox[2][1],
        ]
    else:
        cropped = nz_data

    vol = torch.from_numpy(np.ascontiguousarray(cropped, dtype=np.float32)).to(device=device)
    for ch in range(vol.shape[0]):
        vol[ch].sub_(ch_means[ch]).div_(ch_stds[ch])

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
    domain_randomization_prob: float = 0.5,
    allow_contrast_inversion: bool = True,
    init_from_teacher: bool = True,
    num_cached_patches: int | None = None,
    subpatch_size: tuple[int, int, int] | None = None,
    configuration: str = "3d_fullres",
    device: str | torch.device | None = None,
    seed: int = 42,
    verbose: bool = False,
) -> dict[str, Any]:
    """Distill a multi-fold SIAM teacher ensemble into a single-pass or slim student bundle."""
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
    warm_initialized = False
    if init_from_teacher:
        warm_initialized = initialize_slim_student_from_teacher(student, teacher_models[0])
    student.to(resolved_device)
    is_3d = any(isinstance(m, torch.nn.Conv3d) for m in student.modules())
    use_cl_3d = bool(is_3d and resolved_device.type != "mps")
    if use_cl_3d:
        student = student.to(memory_format=torch.channels_last_3d)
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

    pz, py, px = effective_patch
    sub_patch = (
        None
        if subpatch_size is None
        else (
            min(pz, int(subpatch_size[0])),
            min(py, int(subpatch_size[1])),
            min(px, int(subpatch_size[2])),
        )
    )

    def _sample_clean_patch(vol_override: int | None = None) -> torch.Tensor:
        v_idx = (
            int(torch.randint(0, len(prepared_volumes), (1,), generator=rng).item())
            if vol_override is None
            else int(vol_override) % len(prepared_volumes)
        )
        vol = prepared_volumes[v_idx]
        _, vz, vy, vx = vol.shape
        if vol_override is not None and (vz > pz or vy > py or vx > px):
            # Stratify cached teacher patches across central (deep nuclei/ventricles/WMH),
            # superior (vertex cortex/dura/sinuses/skull), and inferior (cerebellum/skull base/head).
            zone = (int(vol_override) // max(1, len(prepared_volumes))) % 3
            if zone == 0:
                cz = (vz - pz) // 2
            elif zone == 1:
                cz = int(round(0.82 * (vz - pz)))
            else:
                cz = int(round(0.18 * (vz - pz)))
            cy = (vy - py) // 2
            cx = (vx - px) // 2
            jz = int(torch.randint(-max(1, (vz - pz) // 6), max(2, (vz - pz) // 6 + 1), (1,), generator=rng).item()) if vz > pz else 0
            jy = int(torch.randint(-max(1, (vy - py) // 4), max(2, (vy - py) // 4 + 1), (1,), generator=rng).item()) if vy > py else 0
            jx = int(torch.randint(-max(1, (vx - px) // 4), max(2, (vx - px) // 4 + 1), (1,), generator=rng).item()) if vx > px else 0
            z0 = max(0, min(vz - pz, cz + jz)) if vz > pz else 0
            y0 = max(0, min(vy - py, cy + jy)) if vy > py else 0
            x0 = max(0, min(vx - px, cx + jx)) if vx > px else 0
        else:
            z0 = int(torch.randint(0, vz - pz + 1, (1,), generator=rng).item()) if vz > pz else 0
            y0 = int(torch.randint(0, vy - py + 1, (1,), generator=rng).item()) if vy > py else 0
            x0 = int(torch.randint(0, vx - px + 1, (1,), generator=rng).item()) if vx > px else 0
        return vol[:, z0 : z0 + pz, y0 : y0 + py, x0 : x0 + px]

    def _eval_teacher_batch(batch_5d: torch.Tensor) -> torch.Tensor:
        inp = batch_5d.contiguous(memory_format=torch.channels_last_3d) if use_cl_3d else batch_5d
        with torch.no_grad():
            t_out = teacher_models[0](inp).to(torch.float32)
            for t_model in teacher_models[1:]:
                t_out.add_(t_model(inp).to(torch.float32))
            if len(teacher_models) > 1:
                t_out.div_(float(len(teacher_models)))
        return t_out

    cached_pairs: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    if num_cached_patches is not None and int(num_cached_patches) > 0:
        n_cache = int(num_cached_patches)
        cached_pairs = []
        for idx_c in range(n_cache):
            patch_c = _sample_clean_patch(vol_override=idx_c)
            logits_c = _eval_teacher_batch(patch_c[None])[0].to(dtype=torch.float16, device="cpu")
            cached_pairs.append((patch_c.detach().cpu(), logits_c))
            if verbose and ((idx_c + 1) % 4 == 0 or idx_c + 1 == n_cache):
                print(f"Precomputed SIAM teacher patch {idx_c + 1}/{n_cache}", flush=True)

    base_lr = float(learning_rate)
    total_steps = max(1, int(steps))
    warmup_steps = min(12, max(1, total_steps // 12)) if warm_initialized and total_steps >= 6 else 0
    optimizer = torch.optim.AdamW(student.parameters(), lr=base_lr, weight_decay=1e-4)
    losses: list[float] = []
    dr_prob = float(np.clip(domain_randomization_prob, 0.0, 1.0)) if domain_randomization else 0.0

    full_fov_start = int(round(0.88 * total_steps)) if sub_patch is not None else 0

    for step_idx in range(total_steps):
        if warmup_steps > 0 and step_idx < warmup_steps:
            cur_lr_val = base_lr * (0.15 + 0.85 * float(step_idx + 1) / float(warmup_steps))
        else:
            progress = float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps))
            cur_lr_val = base_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr_val
        use_sub = sub_patch is not None and step_idx < full_fov_start
        eff_bs = int(batch_size) if use_sub or sub_patch is None else 1
        if cached_pairs is not None:
            p_list: list[torch.Tensor] = []
            l_list: list[torch.Tensor] = []
            for _ in range(eff_bs):
                c_idx = int(torch.randint(0, len(cached_pairs), (1,), generator=rng).item())
                cp_img, cp_log = cached_pairs[c_idx]
                if use_sub and sub_patch is not None:
                    spz, spy, spx = sub_patch
                    _, cz_len, cy_len, cx_len = cp_img.shape
                    sz0 = int(torch.randint(0, cz_len - spz + 1, (1,), generator=rng).item()) if cz_len > spz else 0
                    sy0 = int(torch.randint(0, cy_len - spy + 1, (1,), generator=rng).item()) if cy_len > spy else 0
                    sx0 = int(torch.randint(0, cx_len - spx + 1, (1,), generator=rng).item()) if cx_len > spx else 0
                    cp_img = cp_img[:, sz0 : sz0 + spz, sy0 : sy0 + spy, sx0 : sx0 + spx]
                    cp_log = cp_log[:, sz0 : sz0 + spz, sy0 : sy0 + spy, sx0 : sx0 + spx]
                p_cur = cp_img.to(device=resolved_device, dtype=torch.float32)
                l_cur = cp_log.to(device=resolved_device, dtype=torch.float32)
                if bool(torch.rand((1,), generator=rng).item() < 0.5):
                    p_cur = torch.flip(p_cur, dims=(-1,))
                    l_cur = torch.flip(l_cur, dims=(-1,))
                p_list.append(p_cur)
                l_list.append(l_cur)
            teacher_batch = torch.stack(p_list, dim=0)
            teacher_logits = torch.stack(l_list, dim=0)
        else:
            clean_patches = [_sample_clean_patch() for _ in range(eff_bs)]
            teacher_batch = torch.stack(clean_patches, dim=0)
            teacher_logits = _eval_teacher_batch(teacher_batch)

        use_dr = domain_randomization and (
            step_idx < max(1, int(0.85 * int(steps)))
            and float(torch.rand((1,), generator=rng).item()) < dr_prob
        )
        student_batch = (
            augment_domain_randomized_patch(
                teacher_batch,
                generator=rng,
                allow_inversion=allow_contrast_inversion,
            )
            if use_dr
            else teacher_batch
        )
        if use_cl_3d:
            student_batch = student_batch.contiguous(memory_format=torch.channels_last_3d)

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
        if verbose and ((step_idx + 1) % 10 == 0 or step_idx == 0 or step_idx + 1 == int(steps)):
            cur_lr = optimizer.param_groups[0]["lr"]
            print(
                f"SIAM distillation step {step_idx + 1}/{steps}: loss={loss_val:.5f} lr={cur_lr:.2e}",
                flush=True,
            )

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
        "warm_initialized": bool(warm_initialized),
        "student_parameters": int(student_params),
        "teacher_parameters_per_fold": int(teacher_params),
    }
