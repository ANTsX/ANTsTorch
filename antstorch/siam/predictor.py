"""High-speed pure-PyTorch SIAM predictor with persistent on-device caching.

Implements:
- Stage 1: LRU on-device fold-model & 3D Gaussian window caches, ``fp16``/``bf16``
  autocast & logit accumulation, 100% on-device Z-score normalization, cubic
  B-spline / anisotropic ``separate_z`` input resampling, tile-outer fold
  ensembling, and Z-slabbed trilinear logit resampling + argmax/softmax.
- Stage 2: Fast (< 5 ms) foreground head bounding-box cropping preserving exact
  global nonzero Z-score statistics and restoring background labels/probabilities
  outside the cropped halo.
- Zero external extras: optional ``filelock`` with atomic POSIX ``fcntl`` fallback.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from contextlib import contextmanager, nullcontext
from functools import reduce
import gc
import json
import math
import os
from pathlib import Path
import threading
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch
import torch.nn.functional as F

from .._aot import get_aot_ext
from .geometry import compute_head_foreground_bbox, get_nonzero_bbox
from .network import build_siam_network_from_plans, load_siam_checkpoint_weights


_ANISO_THRESHOLD = 3.0
_VALID_PRECISIONS = ("auto", "fp32", "fp16", "bf16")
_MAX_CACHED_BUNDLES = 4
_MAX_CACHED_GAUSSIANS = 8

_CACHE_LOCK = threading.RLock()
_MODEL_BUNDLE_CACHE: OrderedDict[
    tuple[str, tuple[int, ...], str, str, bool],
    tuple[dict[str, Any], dict[str, Any], tuple[torch.nn.Module, ...]],
] = OrderedDict()
_GAUSSIAN_CACHE: OrderedDict[tuple[tuple[int, ...], str, str], torch.Tensor] = OrderedDict()
_CACHE_STATS: dict[str, int] = {"model_loads": 0, "cache_hits": 0}

_PROCESS_LOCK_GUARD = threading.Lock()
_PROCESS_PATH_LOCKS: dict[str, threading.RLock] = {}


def _get_process_path_lock(resolved_path: str) -> threading.RLock:
    with _PROCESS_LOCK_GUARD:
        lock = _PROCESS_PATH_LOCKS.get(resolved_path)
        if lock is None:
            lock = threading.RLock()
            _PROCESS_PATH_LOCKS[resolved_path] = lock
        return lock


@contextmanager
def _stdlib_file_lock(lock_path: str | Path):
    """Atomic intra-process + cross-process stdlib file lock using ``fcntl`` (or ``msvcrt``)."""
    target = Path(lock_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    resolved = str(target.resolve())
    thread_lock = _get_process_path_lock(resolved)
    with thread_lock:
        fd = os.open(resolved, os.O_CREAT | os.O_RDWR, 0o666)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
                try:
                    yield
                finally:
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


@contextmanager
def atomic_file_lock(lock_path: str | Path, prefer_filelock: bool = True):
    """Acquire an exclusive lock on ``lock_path``, falling back cleanly to stdlib ``fcntl``."""
    if prefer_filelock:
        try:
            from filelock import FileLock
        except ImportError:
            FileLock = None
        if FileLock is not None:
            with FileLock(str(lock_path)):
                yield
            return
    with _stdlib_file_lock(lock_path):
        yield


def clear_siam_cache() -> None:
    """Release all cached SIAM fold networks and 3D Gaussian importance tensors."""
    with _CACHE_LOCK:
        _MODEL_BUNDLE_CACHE.clear()
        _GAUSSIAN_CACHE.clear()
    gc.collect()
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def get_siam_cache_stats() -> dict[str, int]:
    """Return SIAM cache hit/load counters and current entry counts."""
    with _CACHE_LOCK:
        return {
            "model_loads": int(_CACHE_STATS["model_loads"]),
            "cache_hits": int(_CACHE_STATS["cache_hits"]),
            "cached_bundles": len(_MODEL_BUNDLE_CACHE),
            "cached_gaussians": len(_GAUSSIAN_CACHE),
        }


def resolve_siam_precision(
    device: torch.device,
    precision: str = "auto",
    fast: bool = False,
) -> tuple[bool, torch.dtype, torch.dtype]:
    """Return ``(use_autocast, amp_dtype, accum_dtype)`` for ``device`` and ``precision``.

    On CUDA and MPS, ``"auto"`` and ``"fp16"`` select ``(True, torch.float16, torch.float16)``.
    On CPU, ``"bf16"`` enables ``(True, torch.bfloat16, torch.bfloat16)``, while ``"auto"``
    (including ``fast=True`` on Apple Silicon arm64 where Accelerate ``fp32`` SGEMM is
    substantially faster than unaccelerated CPU ``bf16`` 3D convolutions) uses ``fp32``.
    """
    _ = fast
    if not isinstance(precision, str):
        raise ValueError(f"precision must be one of {_VALID_PRECISIONS}, got {precision!r}.")
    mode = precision.strip().lower()
    if mode not in _VALID_PRECISIONS:
        raise ValueError(f"precision must be one of {_VALID_PRECISIONS}, got {precision!r}.")

    if mode == "auto":
        if device.type in ("cuda", "mps"):
            return True, torch.float16, torch.float16
        return False, torch.float32, torch.float32
    if mode == "fp32":
        return False, torch.float32, torch.float32
    if mode == "fp16":
        if device.type in ("cuda", "mps"):
            return True, torch.float16, torch.float16
        return False, torch.float32, torch.float16
    # mode == "bf16"
    if device.type in ("cuda", "mps", "cpu"):
        return True, torch.bfloat16, torch.bfloat16
    return False, torch.float32, torch.bfloat16


def compute_unet_stride_divisors(
    plans: dict[str, Any],
    configuration: str = "3d_fullres",
) -> tuple[int, ...]:
    """Compute per-axis spatial stride product required for exact U-Net skip alignment."""
    cfg = plans["configurations"][configuration]
    raw_patch = cfg["patch_size"]
    ndim = len(raw_patch)
    strides = cfg["architecture"]["arch_kwargs"]["strides"]
    divisors = [1] * ndim
    for st in strides:
        st_list = [int(st)] * ndim if isinstance(st, int) else [int(v) for v in st]
        for d in range(min(ndim, len(st_list))):
            divisors[d] *= max(1, st_list[d])
    if ndim == 2:
        return (1, divisors[0], divisors[1])
    return tuple(divisors)


def compute_effective_tile_size(
    patch_size: tuple[int, int, int],
    resampled_shape: tuple[int, int, int],
    stride_divisors: tuple[int, ...],
    dynamic_tile_size: bool = False,
) -> tuple[int, int, int]:
    """Shrink ``patch_size`` down to tight ``stride_divisors`` multiples when ``resampled_shape < patch_size``."""
    if not dynamic_tile_size:
        return (int(patch_size[0]), int(patch_size[1]), int(patch_size[2]))
    divs = [max(1, int(stride_divisors[d])) if d < len(stride_divisors) else 1 for d in range(3)]
    shrunk: list[int] = []
    for d in range(3):
        p_d = int(patch_size[d])
        r_d = int(resampled_shape[d])
        div_d = divs[d]
        if r_d < p_d:
            aligned = max(div_d, int(math.ceil(r_d / float(div_d))) * div_d)
            shrunk.append(min(p_d, aligned))
        else:
            shrunk.append(p_d)
    # InstanceNorm3d requires > 1 spatial element at the deepest encoder bottleneck.
    if (shrunk[0] // divs[0]) * (shrunk[1] // divs[1]) * (shrunk[2] // divs[2]) <= 1:
        best_ax = min(
            (d for d in range(3) if int(patch_size[d]) >= 2 * divs[d]),
            key=lambda d: divs[d],
            default=None,
        )
        if best_ax is not None:
            shrunk[best_ax] = 2 * divs[best_ax]
    return (shrunk[0], shrunk[1], shrunk[2])


def get_cached_gaussian(
    tile_size: tuple[int, ...] | list[int],
    device: torch.device,
    dtype: torch.dtype,
    sigma_scale: float = 1.0 / 8.0,
) -> torch.Tensor:
    """Compute or fetch a cached 3D Gaussian importance window matching nnU-Net bit-for-bit."""
    key_shape = tuple(int(s) for s in tile_size)
    cache_key = (key_shape, str(device), str(dtype))
    with _CACHE_LOCK:
        cached = _GAUSSIAN_CACHE.get(cache_key)
        if cached is not None:
            _GAUSSIAN_CACHE.move_to_end(cache_key)
            return cached

    responses = []
    for size in key_shape:
        delta = np.zeros(size, dtype=np.float64)
        delta[size // 2] = 1.0
        sigma = size * sigma_scale
        resp = gaussian_filter1d(delta, sigma, order=0, mode="constant", cval=0.0) if sigma > 1e-15 else delta
        responses.append(resp)
    gaussian_np = reduce(np.multiply.outer, responses)
    gaussian_np /= np.max(gaussian_np)
    gaussian = torch.from_numpy(gaussian_np).to(device=device, dtype=dtype)
    zero_mask = gaussian == 0
    if bool(zero_mask.any()):
        gaussian[zero_mask] = torch.min(gaussian[~zero_mask])

    with _CACHE_LOCK:
        _GAUSSIAN_CACHE[cache_key] = gaussian
        _GAUSSIAN_CACHE.move_to_end(cache_key)
        while len(_GAUSSIAN_CACHE) > _MAX_CACHED_GAUSSIANS:
            _GAUSSIAN_CACHE.popitem(last=False)
    return gaussian


def compute_steps_for_sliding_window(
    image_size: tuple[int, ...],
    tile_size: tuple[int, ...],
    tile_step_size: float,
) -> list[list[int]]:
    """Compute sliding-window start indices matching ``nnunetv2``."""
    if any(img_s < tile_s for img_s, tile_s in zip(image_size, tile_size)):
        raise ValueError(f"Padded image_size {image_size} must be >= tile_size {tile_size}.")
    if not (0.0 < tile_step_size <= 1.0):
        raise ValueError(f"tile_step_size must be in (0, 1], got {tile_step_size}.")

    target_steps = [ts * tile_step_size for ts in tile_size]
    num_steps = [int(np.ceil((im - ts) / st)) + 1 for im, st, ts in zip(image_size, target_steps, tile_size)]
    steps: list[list[int]] = []
    for dim in range(len(tile_size)):
        max_step = image_size[dim] - tile_size[dim]
        actual_step = max_step / (num_steps[dim] - 1) if num_steps[dim] > 1 else 0.0
        steps.append([int(np.round(actual_step * idx)) for idx in range(num_steps[dim])])
    return steps


def compute_new_shape(
    old_shape: tuple[int, ...] | list[int],
    old_spacing: tuple[float, ...] | list[float],
    new_spacing: tuple[float, ...] | list[float],
) -> tuple[int, int, int]:
    """Compute target voxel grid dimensions matching ``nnunetv2``."""
    return tuple(int(round(float(os_i) / float(ns_i) * int(sh_i))) for os_i, ns_i, sh_i in zip(old_spacing, new_spacing, old_shape))  # type: ignore[return-value]


def determine_do_sep_z_and_axis(
    force_separate_z: bool | None,
    current_spacing: tuple[float, ...] | list[float],
    new_spacing: tuple[float, ...] | list[float],
    anisotropy_threshold: float = _ANISO_THRESHOLD,
) -> tuple[bool, int | None]:
    """Determine anisotropic ``separate_z`` flag and out-of-plane axis matching ``nnunetv2``."""
    cur_arr = np.asarray(current_spacing, dtype=np.float64)
    new_arr = np.asarray(new_spacing, dtype=np.float64)

    def _is_aniso(spc: np.ndarray) -> bool:
        return bool((np.max(spc) / np.min(spc)) > anisotropy_threshold)

    def _lowres_axes(spc: np.ndarray) -> np.ndarray:
        return np.where((np.max(spc) / spc) == 1.0)[0]

    if force_separate_z is not None:
        do_sep = bool(force_separate_z)
        axes = _lowres_axes(cur_arr) if do_sep else None
    elif _is_aniso(cur_arr):
        do_sep = True
        axes = _lowres_axes(cur_arr)
    elif _is_aniso(new_arr):
        do_sep = True
        axes = _lowres_axes(new_arr)
    else:
        do_sep = False
        axes = None

    if axes is not None:
        if len(axes) != 1:
            return False, None
        return do_sep, int(axes[0])
    return False, None


def _bspline_prefilter_axis_torch(tensor: torch.Tensor, axis: int) -> torch.Tensor:
    """Pure-PyTorch float32 causal + anticausal cubic B-spline IIR prefilter along ``axis``."""
    length = tensor.shape[axis]
    if length <= 1:
        return tensor
    moved = tensor.movedim(axis, 0).contiguous()
    tail_shape = moved.shape[1:]
    work = moved.reshape(length, -1).to(torch.float32) * 6.0
    pole = float(np.sqrt(3.0) - 2.0)

    k_max = min(28, 2 * length)
    ks = torch.arange(1, k_max + 1, device=tensor.device)
    refl = (ks - 1) % (2 * length)
    refl = torch.where(refl >= length, 2 * length - 1 - refl, refl)
    powers = pole ** ks.to(torch.float32)

    c_plus = torch.empty_like(work)
    c_plus[0] = work[0] + (powers[:, None] * work[refl]).sum(dim=0)
    for idx in range(1, length):
        c_plus[idx] = work[idx] + pole * c_plus[idx - 1]

    c_minus = torch.empty_like(work)
    c_minus[-1] = (-pole / (1.0 - pole)) * c_plus[-1]
    for idx in range(length - 2, -1, -1):
        c_minus[idx] = pole * (c_minus[idx + 1] - c_plus[idx])

    return c_minus.reshape(length, *tail_shape).movedim(0, axis)


def _bspline_prefilter_axis(tensor: torch.Tensor, axis: int) -> torch.Tensor:
    """Exact float32 causal + anticausal cubic B-spline IIR prefilter along ``axis`` on device."""
    length = tensor.shape[axis]
    if length <= 1:
        return tensor
    if tensor.device.type == "cpu":
        ext = get_aot_ext()
        fn = getattr(ext, "siam_bspline_prefilter_axis_cpu", None) if ext is not None else None
        if fn is not None:
            return fn(tensor, int(axis))
    return _bspline_prefilter_axis_torch(tensor, axis)


def _bspline_eval_axis(
    coeffs: torch.Tensor,
    orig_len: int,
    new_len: int,
    npad: int,
    axis: int,
) -> torch.Tensor:
    """Evaluate 4-tap cubic B-spline coefficients along ``axis`` at pixel-centered coordinates."""
    moved = coeffs.movedim(axis, 0).contiguous()
    tail_shape = moved.shape[1:]
    work = moved.reshape(moved.shape[0], -1)
    coords = (
        (torch.arange(new_len, device=coeffs.device, dtype=torch.float32) + 0.5)
        * (float(orig_len) / float(new_len))
        - 0.5
        + float(npad)
    )
    i0 = torch.floor(coords).to(torch.long)
    frac = coords - i0.to(torch.float32)
    w_m1 = ((1.0 - frac) ** 3) / 6.0
    w_0 = (3.0 * frac**3 - 6.0 * frac**2 + 4.0) / 6.0
    w_1 = (-3.0 * frac**3 + 3.0 * frac**2 + 3.0 * frac + 1.0) / 6.0
    w_2 = (frac**3) / 6.0

    out = (
        w_m1[:, None] * work[i0 - 1]
        + w_0[:, None] * work[i0]
        + w_1[:, None] * work[i0 + 1]
        + w_2[:, None] * work[i0 + 2]
    )
    return out.reshape(new_len, *tail_shape).movedim(0, axis)


def _cubic_resize_nd_on_device(
    data_4d: torch.Tensor,
    new_shape: tuple[int, int, int],
    active_spatial_axes: tuple[int, ...],
) -> torch.Tensor:
    """Pure-PyTorch on-device cubic B-spline resize matching ``skimage.transform.resize(order=3, mode='edge')``."""
    npad = 16
    work = data_4d.to(torch.float32)
    orig_shape = data_4d.shape[1:]

    # Track range for overshoot clipping matching skimage._clip_warp_output.
    reduce_dims = tuple(ax + 1 for ax in active_spatial_axes)
    ch_min = work.amin(dim=reduce_dims, keepdim=True)
    ch_max = work.amax(dim=reduce_dims, keepdim=True)

    for sp_ax in active_spatial_axes:
        t_ax = sp_ax + 1
        length = work.shape[t_ax]
        pad_idx = torch.clamp(
            torch.arange(-npad, length + npad, device=work.device, dtype=torch.long),
            0,
            length - 1,
        )
        work = work.index_select(t_ax, pad_idx)

    if work.device.type == "cpu":
        ext = get_aot_ext()
        fn_3d = getattr(ext, "siam_bspline_prefilter_3d_cpu", None) if ext is not None else None
        if fn_3d is not None:
            work = fn_3d(work, [int(sp_ax + 1) for sp_ax in active_spatial_axes])
        else:
            for sp_ax in active_spatial_axes:
                work = _bspline_prefilter_axis(work, sp_ax + 1)
    else:
        for sp_ax in active_spatial_axes:
            work = _bspline_prefilter_axis(work, sp_ax + 1)

    for sp_ax in active_spatial_axes:
        work = _bspline_eval_axis(work, orig_shape[sp_ax], new_shape[sp_ax], npad, sp_ax + 1)

    work = torch.minimum(torch.maximum(work, ch_min), ch_max)
    return work.to(data_4d.dtype)


def _nearest_gather_axis_on_device(data_4d: torch.Tensor, new_len: int, sp_ax: int) -> torch.Tensor:
    """Exact ``map_coordinates(order=0)`` nearest-neighbor gather along spatial axis ``sp_ax``."""
    old_len = data_4d.shape[sp_ax + 1]
    if old_len == new_len:
        return data_4d
    scale = float(old_len) / float(new_len)
    coords = scale * (torch.arange(new_len, device=data_4d.device, dtype=torch.float32) + 0.5) - 0.5
    indices = torch.clamp(torch.floor(coords + 0.5).to(torch.long), 0, old_len - 1)
    return data_4d.index_select(sp_ax + 1, indices)


def _linear_axis_on_device(data_4d: torch.Tensor, new_len: int, sp_ax: int) -> torch.Tensor:
    """Exact 1D linear interpolation along spatial axis ``sp_ax`` on device."""
    old_len = data_4d.shape[sp_ax + 1]
    if old_len == new_len:
        return data_4d
    u = (torch.arange(new_len, device=data_4d.device, dtype=torch.float32) + 0.5) * (float(old_len) / float(new_len)) - 0.5
    u = torch.clamp(u, 0.0, float(old_len - 1))
    i0 = torch.floor(u).to(torch.long)
    i1 = torch.clamp(i0 + 1, max=old_len - 1)
    w_shape = [1, 1, 1, 1]
    w_shape[sp_ax + 1] = new_len
    w = (u - i0.to(torch.float32)).reshape(w_shape)
    left = data_4d.index_select(sp_ax + 1, i0).to(torch.float32)
    right = data_4d.index_select(sp_ax + 1, i1).to(torch.float32)
    return (left * (1.0 - w) + right * w).to(data_4d.dtype)


def resample_data_on_device(
    data_4d: torch.Tensor,
    new_shape: tuple[int, int, int],
    current_spacing: tuple[float, ...] | list[float],
    new_spacing: tuple[float, ...] | list[float],
    order: int = 3,
    order_z: int = 0,
    force_separate_z: bool | None = None,
    anisotropy_threshold: float = _ANISO_THRESHOLD,
) -> torch.Tensor:
    """Resample a ``(C, Z, Y, X)`` tensor 100% on ``data_4d.device`` matching nnU-Net semantics."""
    old_shape = tuple(int(s) for s in data_4d.shape[1:])
    target_shape = (int(new_shape[0]), int(new_shape[1]), int(new_shape[2]))
    if old_shape == target_shape:
        return data_4d

    do_sep, sep_axis = determine_do_sep_z_and_axis(
        force_separate_z, current_spacing, new_spacing, anisotropy_threshold
    )
    if do_sep and sep_axis is not None:
        inplane_axes = tuple(ax for ax in (0, 1, 2) if ax != sep_axis)
        inplane_changed = any(old_shape[ax] != target_shape[ax] for ax in inplane_axes)
        out = data_4d
        if inplane_changed:
            if order == 3:
                interm_shape = list(old_shape)
                for ax in inplane_axes:
                    interm_shape[ax] = target_shape[ax]
                out = _cubic_resize_nd_on_device(out, tuple(interm_shape), inplane_axes)  # type: ignore[arg-type]
            else:
                for ax in inplane_axes:
                    out = _linear_axis_on_device(out, target_shape[ax], ax)
        if old_shape[sep_axis] != target_shape[sep_axis]:
            if order_z == 0:
                out = _nearest_gather_axis_on_device(out, target_shape[sep_axis], sep_axis)
            elif order_z == 1:
                out = _linear_axis_on_device(out, target_shape[sep_axis], sep_axis)
            else:
                out = _cubic_resize_nd_on_device(out, target_shape, (sep_axis,))
        return out

    if order == 3:
        return _cubic_resize_nd_on_device(data_4d, target_shape, (0, 1, 2))
    if order == 1:
        return F.interpolate(
            data_4d[None].to(torch.float32),
            size=target_shape,
            mode="trilinear",
            align_corners=False,
        )[0].to(data_4d.dtype)
    if order == 0:
        out = data_4d
        for ax in (0, 1, 2):
            out = _nearest_gather_axis_on_device(out, target_shape[ax], ax)
        return out
    raise ValueError(f"Unsupported resampling order {order}.")


def _pad_to_min_shape_on_device(
    data_4d: torch.Tensor,
    min_shape: tuple[int, int, int],
) -> tuple[torch.Tensor, tuple[slice, slice, slice]]:
    """Symmetric constant-zero padding on device matching ``acvl_utils.pad_nd_image``."""
    old_shape = data_4d.shape[1:]
    pads_torch: list[int] = []
    unpad_slices: list[slice] = []
    needs_pad = False
    for dim_len, min_len in zip(old_shape, min_shape):
        diff = max(0, int(min_len) - int(dim_len))
        before = diff // 2
        after = diff - before
        if diff > 0:
            needs_pad = True
        unpad_slices.append(slice(before, before + int(dim_len)))
        pads_torch.append((before, after))  # type: ignore[arg-type]

    slicer = (unpad_slices[0], unpad_slices[1], unpad_slices[2])
    if not needs_pad:
        return data_4d, slicer

    # F.pad expects pads from last dim (X) to first spatial dim (Z).
    flat_pad = [
        pads_torch[2][0],  # type: ignore[index]
        pads_torch[2][1],  # type: ignore[index]
        pads_torch[1][0],  # type: ignore[index]
        pads_torch[1][1],  # type: ignore[index]
        pads_torch[0][0],  # type: ignore[index]
        pads_torch[0][1],  # type: ignore[index]
    ]
    return F.pad(data_4d, flat_pad, mode="constant", value=0.0), slicer


def get_cached_siam_bundle(
    model_folder: str | Path,
    folds: tuple[int, ...],
    device: torch.device,
    configuration: str = "3d_fullres",
    model_dtype: torch.dtype = torch.float32,
    channels_last: bool = True,
) -> tuple[dict[str, Any], dict[str, Any], tuple[torch.nn.Module, ...]]:
    """Load or return cached SIAM ``(plans, dataset_json, eval_models)`` on ``device``."""
    folder = Path(model_folder).resolve()
    fold_tuple = tuple(int(f) for f in folds)
    # Apple Metal MPS hits an internal MPSNDArray sliceDimension assertion under channels_last_3d.
    eff_channels_last = bool(channels_last and device.type != "mps")
    cache_key = (str(folder), fold_tuple, str(device), str(model_dtype), eff_channels_last)

    with _CACHE_LOCK:
        cached = _MODEL_BUNDLE_CACHE.get(cache_key)
        if cached is not None:
            _MODEL_BUNDLE_CACHE.move_to_end(cache_key)
            _CACHE_STATS["cache_hits"] += 1
            return cached

    plans = json.loads((folder / "plans.json").read_text())
    dataset_json = json.loads((folder / "dataset.json").read_text())

    models: list[torch.nn.Module] = []
    for fold in fold_tuple:
        ckpt_path = folder / f"fold_{fold}" / "checkpoint_final.pth"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing SIAM fold checkpoint: {ckpt_path}")
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ckpt_config = (
            checkpoint.get("init_args", {}).get("configuration", configuration)
            if isinstance(checkpoint, dict)
            else configuration
        )
        net = build_siam_network_from_plans(
            plans,
            dataset_json=dataset_json,
            configuration=ckpt_config,
            deep_supervision=False,
        )
        load_siam_checkpoint_weights(net, checkpoint)
        net.eval()
        for param in net.parameters():
            param.requires_grad_(False)
        is_3d = any(isinstance(mod, torch.nn.Conv3d) for mod in net.modules())
        if model_dtype != torch.float32:
            net = net.to(dtype=model_dtype)
        if eff_channels_last and is_3d:
            net = net.to(memory_format=torch.channels_last_3d)
        net = net.to(device)
        models.append(net)

    bundle = (plans, dataset_json, tuple(models))
    with _CACHE_LOCK:
        _MODEL_BUNDLE_CACHE[cache_key] = bundle
        _MODEL_BUNDLE_CACHE.move_to_end(cache_key)
        _CACHE_STATS["model_loads"] += 1
        while len(_MODEL_BUNDLE_CACHE) > _MAX_CACHED_BUNDLES:
            _MODEL_BUNDLE_CACHE.popitem(last=False)
    return bundle


def _validate_probability_labels(
    probability_labels: Sequence[int] | None,
    num_classes: int | None = None,
) -> tuple[int, ...] | None:
    """Validate and normalize ``probability_labels`` preserving caller order."""
    if probability_labels is None:
        return None
    if isinstance(probability_labels, (str, bytes)) or not isinstance(probability_labels, Sequence):
        raise ValueError("probability_labels must be a sequence of integer label indices or None.")
    cleaned: list[int] = []
    for raw in probability_labels:
        if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)):
            raise ValueError(f"probability_labels entries must be integers, got {raw!r}.")
        lbl = int(raw)
        if lbl < 0:
            raise ValueError(f"probability_labels entry must be >= 0, got {lbl}.")
        if num_classes is not None and lbl >= num_classes:
            raise ValueError(f"probability_labels entry {lbl} out of range [0, {num_classes}).")
        cleaned.append(lbl)
    return tuple(cleaned)


def _resample_logits_and_decode_slabs(
    logits_4d: torch.Tensor,
    crop_shape: tuple[int, int, int],
    full_shape: tuple[int, int, int],
    active_bbox: list[list[int]],
    current_spacing: list[float],
    target_spacing: list[float],
    prob_kwargs: dict[str, Any],
    return_probabilities: bool,
    probability_labels: tuple[int, ...] | None = None,
    slab_size: int = 32,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Z-slabbed on-device trilinear/anisotropic logit resampling + argmax (+ optional softmax).

    Avoids allocating 18 full-resolution ``fp32`` logit volumes simultaneously when
    ``return_probabilities=False`` and allocates only ``len(probability_labels)``
    output channels when ``probability_labels`` is specified while still computing
    exact normalized softmax posteriors across all ``num_classes``.
    """
    num_classes, old_z, old_y, old_x = logits_4d.shape
    new_z, new_y, new_x = (int(crop_shape[0]), int(crop_shape[1]), int(crop_shape[2]))
    device = logits_4d.device

    order = int(prob_kwargs.get("order", 1))
    order_z = int(prob_kwargs.get("order_z", 0))
    force_sep = prob_kwargs.get("force_separate_z", None)
    aniso_thresh = float(prob_kwargs.get("separate_z_anisotropy_threshold", _ANISO_THRESHOLD))
    do_sep, sep_axis = determine_do_sep_z_and_axis(force_sep, current_spacing, target_spacing, aniso_thresh)

    seg_dtype = np.uint8 if num_classes <= 255 else np.uint16
    seg_full = np.zeros(full_shape, dtype=seg_dtype)
    probs_full: np.ndarray | None = None
    sel_idx_tensor: torch.Tensor | None = None
    if probability_labels is not None:
        probs_full = np.zeros((len(probability_labels), *full_shape), dtype=np.float32)
        for ch_idx, lbl in enumerate(probability_labels):
            if lbl == 0:
                probs_full[ch_idx] = 1.0
        if len(probability_labels) > 0:
            sel_idx_tensor = torch.tensor(probability_labels, device=device, dtype=torch.long)
    elif return_probabilities:
        probs_full = np.zeros((num_classes, *full_shape), dtype=np.float32)
        probs_full[0] = 1.0

    bz0, _ = active_bbox[0]
    by0, by1 = active_bbox[1]
    bx0, bx1 = active_bbox[2]

    no_resample = (old_z, old_y, old_x) == (new_z, new_y, new_x)
    z_is_nearest = (do_sep and sep_axis == 0 and order_z == 0) or (not do_sep and order == 0)

    for z0 in range(0, new_z, slab_size):
        z1 = min(z0 + slab_size, new_z)
        if no_resample:
            # (S, C, new_y, new_x)
            slab_yx = logits_4d[:, z0:z1].permute(1, 0, 2, 3).to(torch.float32)
        else:
            uz = (
                (torch.arange(z0, z1, device=device, dtype=torch.float32) + 0.5)
                * (float(old_z) / float(new_z))
                - 0.5
            )
            if z_is_nearest:
                iz = torch.clamp(torch.floor(uz + 0.5).to(torch.long), 0, old_z - 1)
                slab_z = logits_4d.index_select(1, iz).to(torch.float32)
            else:
                uz_c = torch.clamp(uz, 0.0, float(old_z - 1))
                iz0 = torch.floor(uz_c).to(torch.long)
                iz1 = torch.clamp(iz0 + 1, max=old_z - 1)
                wz = (uz_c - iz0.to(torch.float32))[None, :, None, None]
                slab_z = logits_4d.index_select(1, iz0).to(torch.float32) * (1.0 - wz) + logits_4d.index_select(
                    1, iz1
                ).to(torch.float32) * wz

            # slab_z has shape (C, S, old_y, old_x) -> permute to (S, C, old_y, old_x)
            slab_sc = slab_z.permute(1, 0, 2, 3)
            if (old_y, old_x) == (new_y, new_x):
                slab_yx = slab_sc
            elif do_sep and sep_axis == 1 and order_z == 0:
                if old_x != new_x:
                    slab_sc = F.interpolate(slab_sc, size=(old_y, new_x), mode="bilinear", align_corners=False)
                uy = (torch.arange(new_y, device=device, dtype=torch.float32) + 0.5) * (float(old_y) / float(new_y)) - 0.5
                iy = torch.clamp(torch.floor(uy + 0.5).to(torch.long), 0, old_y - 1)
                slab_yx = slab_sc.index_select(2, iy)
            elif do_sep and sep_axis == 2 and order_z == 0:
                if old_y != new_y:
                    slab_sc = F.interpolate(slab_sc, size=(new_y, old_x), mode="bilinear", align_corners=False)
                ux = (torch.arange(new_x, device=device, dtype=torch.float32) + 0.5) * (float(old_x) / float(new_x)) - 0.5
                ix = torch.clamp(torch.floor(ux + 0.5).to(torch.long), 0, old_x - 1)
                slab_yx = slab_sc.index_select(3, ix)
            else:
                mode_2d = "nearest" if order == 0 else "bilinear"
                slab_yx = F.interpolate(
                    slab_sc,
                    size=(new_y, new_x),
                    mode=mode_2d,
                    align_corners=False if mode_2d == "bilinear" else None,
                )

        if probs_full is not None:
            slab_probs = torch.softmax(slab_yx, dim=1)
            slab_seg = slab_probs.argmax(dim=1)
            if probability_labels is not None:
                if sel_idx_tensor is not None:
                    sel_slab = slab_probs.index_select(1, sel_idx_tensor)
                    probs_full[:, bz0 + z0 : bz0 + z1, by0:by1, bx0:bx1] = (
                        sel_slab.permute(1, 0, 2, 3).cpu().numpy()
                    )
            else:
                probs_full[:, bz0 + z0 : bz0 + z1, by0:by1, bx0:bx1] = (
                    slab_probs.permute(1, 0, 2, 3).cpu().numpy()
                )
        else:
            slab_seg = slab_yx.argmax(dim=1)

        seg_full[bz0 + z0 : bz0 + z1, by0:by1, bx0:bx1] = slab_seg.cpu().numpy().astype(seg_dtype, copy=False)

    return seg_full, probs_full


def predict_siam_canonical_zyx(
    data_czyx: np.ndarray,
    spacing_zyx: tuple[float, float, float],
    model_folder: str | Path,
    folds: tuple[int, ...],
    device: torch.device,
    return_probabilities: bool = False,
    probability_labels: Sequence[int] | None = None,
    tile_step_size: float = 0.5,
    crop_foreground: bool = False,
    crop_margin_mm: float = 16.0,
    dynamic_tile_size: bool = False,
    channels_last: bool = True,
    precision: str = "auto",
    configuration: str = "3d_fullres",
    verbose: bool = False,
) -> dict[str, Any]:
    """Run native SIAM preprocessing, sliding-window inference, and postprocessing on ``device``.

    Parameters
    ----------
    data_czyx : np.ndarray
        Canonical RAS input array in SimpleITK ``(C, Z, Y, X)`` layout, ``float32``.
    spacing_zyx : tuple of 3 floats
        Effective ``(sz, sy, sx)`` voxel spacing in mm.

    Returns
    -------
    dict
        ``segmentation`` (``(Z, Y, X)`` uint8/uint16), ``probabilities`` (optional
        ``(num_classes_or_selected, Z, Y, X)`` float32), ``selected_probabilities``
        (optional ``dict[int, np.ndarray]`` when ``probability_labels`` is set),
        ``labels`` (sorted label dict), ``num_tiles``, ``tile_size``, and ``active_bbox``.
    """
    raw_prob_labels = _validate_probability_labels(probability_labels)
    use_autocast, amp_dtype, accum_dtype = resolve_siam_precision(
        device, precision, fast=bool(dynamic_tile_size)
    )
    model_dtype = amp_dtype if amp_dtype in (torch.float16, torch.bfloat16) else torch.float32
    eff_channels_last = bool(channels_last and device.type != "mps")
    plans, dataset_json, models = get_cached_siam_bundle(
        model_folder,
        folds,
        device=device,
        configuration=configuration,
        model_dtype=model_dtype,
        channels_last=eff_channels_last,
    )
    num_classes = len(dataset_json["labels"])
    validated_prob_labels = _validate_probability_labels(raw_prob_labels, num_classes=num_classes)
    unique_prob_labels = (
        tuple(dict.fromkeys(validated_prob_labels)) if validated_prob_labels is not None else None
    )

    config = plans["configurations"][configuration]
    transpose_forward = [int(i) for i in plans.get("transpose_forward", [0, 1, 2])]
    transpose_backward = [int(i) for i in plans.get("transpose_backward", [0, 1, 2])]

    if transpose_forward == [0, 1, 2]:
        data_tf = np.ascontiguousarray(data_czyx, dtype=np.float32)
    else:
        data_tf = np.ascontiguousarray(
            data_czyx.transpose([0, *[i + 1 for i in transpose_forward]]),
            dtype=np.float32,
        )
    orig_spacing = [float(spacing_zyx[i]) for i in transpose_forward]
    shape_before_cropping = (int(data_tf.shape[1]), int(data_tf.shape[2]), int(data_tf.shape[3]))

    # Step 1: Standard nnU-Net nonzero bounding box and global Z-score statistics.
    nz_bbox = get_nonzero_bbox(data_tf)
    nz_slices = (
        slice(None),
        slice(nz_bbox[0][0], nz_bbox[0][1]),
        slice(nz_bbox[1][0], nz_bbox[1][1]),
        slice(nz_bbox[2][0], nz_bbox[2][1]),
    )
    nz_data = data_tf[nz_slices]

    use_mask_list = config.get("use_mask_for_norm") or [False] * data_tf.shape[0]
    ch_means: list[float] = []
    ch_stds: list[float] = []
    for ch in range(nz_data.shape[0]):
        ch_view = nz_data[ch]
        if bool(use_mask_list[min(ch, len(use_mask_list) - 1)]):
            nz_vals = ch_view[ch_view != 0]
            if nz_vals.size > 0:
                ch_means.append(float(nz_vals.mean(dtype=np.float64)))
                ch_stds.append(max(float(nz_vals.std(dtype=np.float64)), 1e-8))
            else:
                ch_means.append(0.0)
                ch_stds.append(1.0)
        else:
            ch_means.append(float(ch_view.mean(dtype=np.float64)))
            ch_stds.append(max(float(ch_view.std(dtype=np.float64)), 1e-8))

    # Step 2: Optional smart foreground head bounding-box crop inside nz_bbox.
    if crop_foreground:
        rel_bbox = compute_head_foreground_bbox(
            nz_data,
            spacing_zyx=(orig_spacing[0], orig_spacing[1], orig_spacing[2]),
            margin_mm=crop_margin_mm,
        )
        active_bbox = [
            [nz_bbox[d][0] + rel_bbox[d][0], nz_bbox[d][0] + rel_bbox[d][1]]
            for d in range(3)
        ]
        cropped_np = np.ascontiguousarray(
            nz_data[
                :,
                rel_bbox[0][0] : rel_bbox[0][1],
                rel_bbox[1][0] : rel_bbox[1][1],
                rel_bbox[2][0] : rel_bbox[2][1],
            ]
        )
    else:
        active_bbox = nz_bbox
        cropped_np = np.ascontiguousarray(nz_data)

    crop_shape = (int(cropped_np.shape[1]), int(cropped_np.shape[2]), int(cropped_np.shape[3]))

    # Step 3: Move active crop directly to target device for Z-score + 3D resampling + tiling.
    with torch.inference_mode():
        crop_tensor = torch.from_numpy(cropped_np).to(device=device, dtype=torch.float32)
        for ch in range(crop_tensor.shape[0]):
            crop_tensor[ch].sub_(ch_means[ch]).div_(ch_stds[ch])

        raw_target_spacing = config["spacing"]
        if len(raw_target_spacing) < 3:
            target_spacing = [orig_spacing[0], *[float(s) for s in raw_target_spacing]]
        else:
            target_spacing = [
                orig_spacing[d] if s is None else float(s) for d, s in enumerate(raw_target_spacing)
            ]

        resampled_shape = compute_new_shape(crop_shape, orig_spacing, target_spacing)
        data_res_kwargs = config.get("resampling_fn_data_kwargs") or {}
        resampled = resample_data_on_device(
            crop_tensor,
            resampled_shape,
            orig_spacing,
            target_spacing,
            order=int(data_res_kwargs.get("order", 3)),
            order_z=int(data_res_kwargs.get("order_z", 0)),
            force_separate_z=data_res_kwargs.get("force_separate_z", None),
            anisotropy_threshold=float(
                data_res_kwargs.get("separate_z_anisotropy_threshold", _ANISO_THRESHOLD)
            ),
        )
        del crop_tensor

        raw_patch = [int(p) for p in config["patch_size"]]
        if len(raw_patch) == 3:
            patch_size = (raw_patch[0], raw_patch[1], raw_patch[2])
        else:
            patch_size = (1, raw_patch[0], raw_patch[1])

        stride_divisors = compute_unet_stride_divisors(plans, configuration=configuration)
        tile_size = compute_effective_tile_size(
            patch_size=patch_size,
            resampled_shape=resampled_shape,
            stride_divisors=stride_divisors,
            dynamic_tile_size=bool(dynamic_tile_size),
        )

        padded, unpad_slices = _pad_to_min_shape_on_device(resampled, tile_size)
        del resampled
        if model_dtype != torch.float32:
            padded = padded.to(dtype=model_dtype)
        padded_shape = (int(padded.shape[1]), int(padded.shape[2]), int(padded.shape[3]))

        steps = compute_steps_for_sliding_window(padded_shape, tile_size, tile_step_size)
        slicers = [
            (
                slice(None),
                slice(sz, sz + tile_size[0]),
                slice(sy, sy + tile_size[1]),
                slice(sx, sx + tile_size[2]),
            )
            for sz in steps[0]
            for sy in steps[1]
            for sx in steps[2]
        ]
        num_tiles = len(slicers)
        if verbose:
            print(
                f"SIAM native inference: crop={crop_shape} -> grid={resampled_shape} "
                f"(padded={padded_shape}, tile={tile_size}), tiles={num_tiles}, folds={len(models)}, "
                f"device={device}, model_dtype={model_dtype}, accum_dtype={accum_dtype}"
            )

        gaussian = get_cached_gaussian(tile_size, device=device, dtype=accum_dtype)
        accum_logits = torch.zeros((num_classes, *padded_shape), device=device, dtype=accum_dtype)
        weight_sum = torch.zeros(padded_shape, device=device, dtype=accum_dtype)

        amp_ctx = (
            torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
            if use_autocast
            else nullcontext()
        )
        is_3d_model = any(isinstance(mod, torch.nn.Conv3d) for mod in models[0].modules())
        use_cl_input = bool(eff_channels_last and is_3d_model)
        num_models = len(models)
        with amp_ctx:
            for sl in slicers:
                patch = padded[sl][None]
                if use_cl_input:
                    patch = patch.contiguous(memory_format=torch.channels_last_3d)
                tile_pred = models[0](patch)[0]
                if num_models > 1:
                    tile_sum = tile_pred.to(torch.float32)
                    for model in models[1:]:
                        tile_sum.add_(model(patch)[0].to(torch.float32))
                    tile_weighted = tile_sum.to(accum_dtype) * gaussian
                else:
                    tile_weighted = tile_pred.to(accum_dtype) * gaussian
                accum_logits[sl].add_(tile_weighted)
                weight_sum[sl[1:]].add_(gaussian)

        del padded
        if num_models > 1:
            weight_sum.mul_(float(num_models))
        accum_logits.div_(weight_sum[None])
        del weight_sum

        unpadded_logits = accum_logits[
            :, unpad_slices[0], unpad_slices[1], unpad_slices[2]
        ]

        prob_res_kwargs = config.get("resampling_fn_probabilities_kwargs") or {
            "order": 1,
            "order_z": 0,
            "force_separate_z": None,
        }
        seg_tf, probs_tf = _resample_logits_and_decode_slabs(
            unpadded_logits,
            crop_shape=crop_shape,
            full_shape=shape_before_cropping,
            active_bbox=active_bbox,
            current_spacing=target_spacing,
            target_spacing=orig_spacing,
            prob_kwargs=prob_res_kwargs,
            return_probabilities=bool(return_probabilities),
            probability_labels=unique_prob_labels,
        )
        del unpadded_logits, accum_logits

    if transpose_backward == [0, 1, 2]:
        seg_zyx = np.ascontiguousarray(seg_tf)
    else:
        seg_zyx = np.ascontiguousarray(seg_tf.transpose(transpose_backward))

    probs_zyx: np.ndarray | None = None
    selected_probabilities: dict[int, np.ndarray] | None = None
    if probs_tf is not None:
        if transpose_backward == [0, 1, 2]:
            probs_oriented = np.ascontiguousarray(probs_tf)
        else:
            probs_oriented = np.ascontiguousarray(
                probs_tf.transpose([0, *[i + 1 for i in transpose_backward]])
            )
        if unique_prob_labels is not None and validated_prob_labels is not None:
            unique_map = {lbl: probs_oriented[idx] for idx, lbl in enumerate(unique_prob_labels)}
            selected_probabilities = {lbl: unique_map[lbl] for lbl in validated_prob_labels}
            if return_probabilities:
                if len(validated_prob_labels) > 0:
                    probs_zyx = np.stack([unique_map[lbl] for lbl in validated_prob_labels], axis=0)
                else:
                    probs_zyx = np.zeros((0, *seg_zyx.shape), dtype=np.float32)
        elif return_probabilities:
            probs_zyx = probs_oriented

    labels = dataset_json["labels"]
    sorted_labels = dict(sorted(labels.items(), key=lambda item: item[1]))
    out_dict: dict[str, Any] = {
        "segmentation": seg_zyx,
        "probabilities": probs_zyx,
        "labels": sorted_labels,
        "num_tiles": num_tiles,
        "tile_size": tile_size,
        "active_bbox": active_bbox,
    }
    if selected_probabilities is not None:
        out_dict["selected_probabilities"] = selected_probabilities
    return out_dict
