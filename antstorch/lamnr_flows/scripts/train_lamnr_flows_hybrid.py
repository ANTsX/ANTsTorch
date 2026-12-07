"""Hybrid LAMNr trainer for tabular, 1D-signal, 2D-image, and 3D-image views.

The trainer consumes one row-aligned CSV manifest plus a JSON view
configuration. Each view owns its normalizing-flow architecture and its
alignment projector. Missing views are supported: likelihood terms use only
observed rows and alignment losses use each view pair's observed intersection.

Example configuration::

    {
      "subject_column": "SubjectID",
      "views": [
        {"name": "T1", "type": "image3d", "path_column": "T1File",
         "shape": [40, 40, 64]},
        {"name": "tau", "type": "tabular",
         "columns": ["Braak1_2", "Braak3_4", "Braak5_6"]}
      ]
    }

``signal1d`` views hold multichannel sequences of shape ``(channels, length)``
(e.g. 17 2D keypoints over a gait cycle -> ``"shape": [34, 64]``) stored as
``.npy``, ``.pt``/``.pth`` or ``.csv`` files and modeled with ``ConvFlow1d``::

    {"name": "keypoints", "type": "signal1d", "path_column": "KeypointFile",
     "shape": [34, 64], "layout": "LC", "resample": "periodic",
     "normalization": "0mean",
     "model": {"K": 16, "hidden": 64, "use_glow_blocks": true,
               "padding_mode": "circular", "alignment_pool_size": 16}}

``layout`` is the on-disk axis order ("CL", "LC", or "auto", which infers it
from ``channels`` and refuses ambiguous square arrays). ``resample`` maps the
stored length to ``length`` ("linear", "cubic", or "periodic" for a cyclic
periodic cubic spline). ``normalization`` ("0mean", "01", "none") is a
per-channel scaler fit on the training split and saved in the checkpoint.
The coupling ``scale_cap`` defaults to ``--scale-cap`` like the other flow
views; set ``model.scale_cap`` to override it. ``model.alignment_pool_size``
(default ``min(16, length)``) sets the number of temporal bins kept by
``--alignment-latents all-pooled``.

Image views accept ``"intensity"``: ``"to01"`` (default; per-sample min-max
to [0, 1], the historical behavior), ``"0mean"`` (per-channel z-score fit on
the training split and saved in the checkpoint) or ``"none"``. Use ``"0mean"``
for signed, multichannel fields such as decoded optical flow ``(u, v)``,
where a per-sample min-max would destroy the sign and the u/v ratio::

    {"name": "flow", "type": "image2d", "path_column": "FlowFile",
     "channels": 2, "shape": [64, 64], "intensity": "0mean",
     "augmentation": {"enabled": false}}

Spatial augmentation moves pixels without rotating vectors (and a horizontal
flip does not negate u), so disable it for vector-field views as above.

Image views with ``"intensity": "none"`` whose values lie on a grid
``{0, 1/K, ..., 1}`` (e.g. area fractions of a K-pixel block, or 8-bit
intensities with K = 255) accept ``"dequantize": K``: each value n/K becomes
``(n + u) / (K + 1)``, with ``u ~ U(0, 1)`` resampled at every training draw
and ``u = 0.5`` for validation/export. Without it, exact zeros make the
continuous density degenerate (negative bits/dim that keep decreasing)::

    {"name": "seg", "type": "image2d", "path_column": "seg", "channels": 6,
     "shape": [64, 64], "intensity": "none", "dequantize": 49,
     "augmentation": {"enabled": false}}

Signal views have their own training augmentation, off by default and
independent of the image augmentation CLI (``--disable-augmentation`` still
turns it off)::

    "augmentation": {"max_roll": 2, "roll_prob": 1.0, "noise_std": 0.005,
                     "schedules": "noise_std:cos:0.005->0.0@50k"}

``max_roll`` is a circular phase shift of up to +/- ``max_roll`` time steps
(keep it small for heel-strike-normalized cycles so the template stays
phase-aligned), applied with probability ``roll_prob``; ``noise_std`` is
Gaussian noise added after normalization (standardized units). Signal views
sharing an ``augmentation_group`` share the phase shift (e.g. two modalities
of the same clip); otherwise each view draws its own. ``schedules`` accepts
``max_roll``, ``roll_prob`` and ``noise_std``.

Run with::

    python -m antstorch.lamnr_flows.scripts.train_lamnr_flows_hybrid \
        --manifest manifest.csv --config views.json --align vicreg \
        --alignment-latents all-pooled --out-dir runs_hybrid
"""

from __future__ import annotations

import argparse
import copy
import gc
import glob
import json
import math
import os
import platform
import shutil
from dataclasses import dataclass, field
from multiprocessing import Value
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DataParallel, DistributedDataParallel
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from tqdm.auto import tqdm

import antstorch

from antstorch.lamnr_flows.misc.channel_normalizer import ChannelNormalizer
from antstorch.lamnr_flows.architectures.create_normalizing_flow_model import (
    create_glow_normalizing_flow_model_2d,
    create_glow_normalizing_flow_model_3d,
    create_real_nvp_normalizing_flow_model,
    create_normalizing_flow_model_1d,
)
from antstorch.lamnr_flows.core.train_lamnr_glow_base import (
    LRCoordinator,
    make_warmup,
    n_params,
    set_deterministic,
    to01,
)
from antstorch.lamnr_flows.misc.pcf_terms import add_pcf_args, pcf_penalty_bpd, pcf_ramp, pcf_started
from antstorch.lamnr_flows.misc.latent_alignment import (
    LatentAlignmentLossManager,
    Projector,
    flatten_latents,
)
from antstorch.lamnr_flows.scripts.train_lamnr_flows_tabular import (
    TabularNormalizer,
    _build_base_distribution,
    _extract_whitened,
    _inverse_with_guard,
)


VIEW_TYPES = {"tabular", "image2d", "image3d", "signal1d"}
SIGNAL_LAYOUTS = {"auto", "CL", "LC"}
SIGNAL_RESAMPLE_MODES = {"linear", "cubic", "periodic"}
SIGNAL_DEFAULT_POOL_SIZE = 16
IMAGE_INTENSITY_MODES = {"to01", "0mean", "none"}
SIGNAL_AUGMENTATION_DEFAULTS = {"max_roll": 0, "roll_prob": 1.0, "noise_std": 0.0}
SIGNAL_AUGMENTATION_KEYS = set(SIGNAL_AUGMENTATION_DEFAULTS) | {"schedules"}


class HybridViewStep(nn.Module):
    """DDP-safe forward wrapper for one heterogeneous flow view."""

    def __init__(
        self,
        flow: nn.Module,
        kind: str,
        alignment_latents: str,
        alignment_pool_size: int,
    ) -> None:
        super().__init__()
        self.flow = flow
        self.kind = kind
        self.alignment_latents = alignment_latents
        self.alignment_pool_size = alignment_pool_size

    def forward(self, x: torch.Tensor):
        logp = self.flow.log_prob(x)
        if self.kind == "tabular":
            z, _ = _inverse_with_guard(self.flow, x)
            flat = z.flatten(1)
        else:
            z, _ = self.flow.inverse_and_log_det(x)
            flat = flatten_latents(
                z,
                strategy=self.alignment_latents,
                target_pool_size=self.alignment_pool_size,
            )
        return logp, flat


@dataclass
class HybridViewSpec:
    """Validated description of one heterogeneous observation view."""

    name: str
    kind: str
    path_column: Optional[str] = None
    columns: List[str] = field(default_factory=list)
    shape: Tuple[int, ...] = field(default_factory=tuple)
    channels: int = 1
    normalization: str = "0mean"
    slice_axis: int = 2
    slice_index: Optional[int] = None
    augmentation_group: Optional[str] = None
    augmentation: Dict[str, Any] = field(default_factory=dict)
    model: Dict[str, Any] = field(default_factory=dict)
    glob: List[str] = field(default_factory=list)
    key_regex: Optional[str] = None
    csv: Optional[str] = None
    key_column: Optional[str] = None
    layout: str = "auto"
    resample: str = "linear"
    intensity: str = "to01"
    dequantize: int = 0
    pcf: Optional[bool] = None
    pcf_alpha: Optional[float] = None
    pcf_dims: Optional[int] = None

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "HybridViewSpec":
        kind = str(raw.get("type", raw.get("kind", ""))).lower()
        if kind not in VIEW_TYPES:
            raise ValueError(f"View type must be one of {sorted(VIEW_TYPES)}; got {kind!r}.")
        name = str(raw.get("name", "")).strip()
        if not name:
            raise ValueError("Every hybrid view requires a non-empty 'name'.")

        spec = cls(
            name=name,
            kind=kind,
            path_column=raw.get("path_column"),
            columns=list(raw.get("columns", [])),
            shape=tuple(int(x) for x in raw.get("shape", [])),
            channels=int(raw.get("channels", 1)),
            normalization=str(raw.get("normalization", "0mean")),
            slice_axis=int(raw.get("slice_axis", 2)),
            slice_index=(
                None if raw.get("slice_index") is None else int(raw["slice_index"])
            ),
            augmentation_group=raw.get("augmentation_group"),
            augmentation=dict(raw.get("augmentation", {})),
            model=dict(raw.get("model", {})),
            glob=(
                [str(raw["glob"])] if isinstance(raw.get("glob"), str)
                else [str(x) for x in raw.get("glob", [])]
            ),
            key_regex=raw.get("key_regex"),
            csv=raw.get("csv"),
            key_column=raw.get("key_column"),
            layout=str(raw.get("layout", "auto")),
            resample=str(raw.get("resample", "linear")),
            intensity=str(raw.get("intensity", "to01")).lower(),
            dequantize=int(raw.get("dequantize", 0) or 0),
            pcf=(None if raw.get("pcf") is None else bool(raw["pcf"])),
            pcf_alpha=_optional_float(raw.get("pcf_alpha")),
            pcf_dims=(None if raw.get("pcf_dims") is None else int(raw["pcf_dims"])),
        )
        if spec.pcf_alpha is not None and spec.pcf_alpha < 0.0:
            raise ValueError(f"View {name!r}: pcf_alpha must be >= 0; got {spec.pcf_alpha}.")
        if spec.pcf_dims is not None and spec.pcf_dims < 1:
            raise ValueError(f"View {name!r}: pcf_dims must be >= 1; got {spec.pcf_dims}.")
        if "pcf_alpha" in spec.model and spec.model["pcf_alpha"] is not None:
            if float(spec.model["pcf_alpha"]) < 0.0:
                raise ValueError(
                    f"View {name!r}: model.pcf_alpha must be >= 0; got {spec.model['pcf_alpha']}."
                )
        if "pcf_dims" in spec.model and spec.model["pcf_dims"] is not None:
            if int(spec.model["pcf_dims"]) < 1:
                raise ValueError(
                    f"View {name!r}: model.pcf_dims must be >= 1; got {spec.model['pcf_dims']}."
                )
        if spec.dequantize:
            if kind not in ("image2d", "image3d") or spec.intensity != "none":
                raise ValueError(
                    f"View {name!r}: 'dequantize' requires an image view with "
                    "\"intensity\": \"none\" (values on a [0, 1] grid)."
                )
            if spec.dequantize < 1:
                raise ValueError(f"View {name!r}: dequantize must be a positive number of levels.")
        if "intensity" in raw and kind not in ("image2d", "image3d"):
            raise ValueError(
                f"View {name!r}: 'intensity' only applies to image views; use "
                "'normalization' for tabular and signal1d views."
            )
        if spec.intensity not in IMAGE_INTENSITY_MODES:
            raise ValueError(
                f"View {name!r}: intensity must be one of {sorted(IMAGE_INTENSITY_MODES)}; "
                f"got {spec.intensity!r}."
            )
        if kind == "tabular":
            if not spec.columns:
                raise ValueError(f"Tabular view {name!r} requires a non-empty 'columns' list.")
            if len(spec.columns) < 2:
                raise ValueError(
                    f"Tabular RealNVP view {name!r} needs at least two columns; "
                    "a one-dimensional affine-coupling flow is degenerate."
                )
        elif kind == "signal1d":
            if not spec.path_column:
                raise ValueError(f"Signal view {name!r} requires 'path_column'.")
            if len(spec.shape) not in (1, 2) or any(x <= 0 for x in spec.shape):
                raise ValueError(
                    f"Signal view {name!r} requires a positive shape of length 1 (length) or 2 (channels, length)."
                )
            if len(spec.shape) == 2:
                spec.channels = spec.shape[0]
                spec.shape = (spec.shape[1],)
            if spec.channels <= 0:
                raise ValueError("channels must be positive.")
            spec.layout = spec.layout.upper() if spec.layout.lower() != "auto" else "auto"
            if spec.layout not in SIGNAL_LAYOUTS:
                raise ValueError(
                    f"Signal view {name!r}: layout must be one of {sorted(SIGNAL_LAYOUTS)}; "
                    f"got {spec.layout!r}."
                )
            spec.resample = spec.resample.lower()
            if spec.resample not in SIGNAL_RESAMPLE_MODES:
                raise ValueError(
                    f"Signal view {name!r}: resample must be one of "
                    f"{sorted(SIGNAL_RESAMPLE_MODES)}; got {spec.resample!r}."
                )
            if spec.normalization.lower() not in ("0mean", "01", "none"):
                raise ValueError(
                    f"Signal view {name!r}: normalization must be '0mean', '01' or 'none'."
                )
            unknown = sorted(set(spec.augmentation) - SIGNAL_AUGMENTATION_KEYS)
            if unknown:
                raise ValueError(
                    f"Signal view {name!r}: unknown augmentation keys {unknown}; "
                    f"expected a subset of {sorted(SIGNAL_AUGMENTATION_KEYS)}."
                )
            aug = {**SIGNAL_AUGMENTATION_DEFAULTS, **spec.augmentation}
            if not 0 <= int(aug["max_roll"]) < spec.shape[0]:
                raise ValueError(
                    f"Signal view {name!r}: max_roll must be in [0, length); got {aug['max_roll']}."
                )
            if not 0.0 <= float(aug["roll_prob"]) <= 1.0:
                raise ValueError(f"Signal view {name!r}: roll_prob must be in [0, 1].")
            if float(aug["noise_std"]) < 0.0:
                raise ValueError(f"Signal view {name!r}: noise_std must be >= 0.")
        else:
            expected = 2 if kind == "image2d" else 3
            if not spec.path_column:
                raise ValueError(f"Image view {name!r} requires 'path_column'.")
            if len(spec.shape) != expected or any(x <= 0 for x in spec.shape):
                raise ValueError(
                    f"{kind} view {name!r} requires a positive shape of length {expected}."
                )
            if spec.channels <= 0:
                raise ValueError("channels must be positive.")
        return spec


def load_hybrid_config(path: str | Path) -> Tuple[List[HybridViewSpec], Dict[str, Any]]:
    with open(path) as stream:
        config = json.load(stream)
    views = [HybridViewSpec.from_dict(v) for v in config.get("views", [])]
    if len(views) < 2:
        raise ValueError("Hybrid LAMNr training requires at least two configured views.")
    names = [v.name for v in views]
    if len(set(names)) != len(names):
        raise ValueError(f"View names must be unique; got {names}.")
    return views, config


def build_manifest_from_config(
    views: Sequence[HybridViewSpec], config: Dict[str, Any]
) -> pd.DataFrame:
    """Build an outer-joined manifest from configured image globs/CSVs.

    Image keys are either the named/first group of ``key_regex`` or the file
    stem. Tabular sources require ``key_column``. This deliberately keeps
    unmatched keys: the resulting empty cells become ordinary missing views.
    """
    import re

    join_key = str(config.get("join_key", config.get("subject_column", "sample_id")))
    tables: List[pd.DataFrame] = []
    for view in views:
        if view.kind == "tabular":
            if not view.csv or not view.key_column:
                raise ValueError(
                    f"Tabular view {view.name!r} needs 'csv' and 'key_column' "
                    "when --manifest is omitted."
                )
            table = pd.read_csv(Path(view.csv).expanduser())
            needed = [view.key_column, *view.columns]
            missing = sorted(set(needed) - set(table.columns))
            if missing:
                raise ValueError(f"Source for {view.name!r} lacks columns {missing}.")
            table = table[needed].rename(columns={view.key_column: join_key})
        else:
            if not view.glob:
                raise ValueError(
                    f"Image view {view.name!r} needs 'glob' when --manifest is omitted."
                )
            paths = sorted({p for pattern in view.glob for p in glob.glob(
                str(Path(pattern).expanduser()), recursive=True
            )})
            if not paths:
                raise ValueError(f"No files matched globs for view {view.name!r}.")
            keys = []
            for path in paths:
                if view.key_regex:
                    match = re.search(view.key_regex, path)
                    if match is None:
                        raise ValueError(f"{path!r} does not match key_regex for {view.name!r}.")
                    keys.append(match.groupdict().get("key") or match.group(1))
                else:
                    name = Path(path).name
                    keys.append(name[:-7] if name.endswith(".nii.gz") else Path(path).stem)
            table = pd.DataFrame({join_key: keys, view.path_column: paths})
        if table[join_key].duplicated().any():
            raise ValueError(f"Duplicate join keys in source for view {view.name!r}.")
        tables.append(table)
    result = tables[0]
    for table in tables[1:]:
        result = result.merge(table, on=join_key, how="outer", validate="one_to_one")
    return result.sort_values(join_key).reset_index(drop=True)


def _upgrade_metrics_header(csv_path: Path, columns) -> None:
    """Add columns missing from an existing metrics.csv (older runs), as empty values."""
    try:
        frame = pd.read_csv(csv_path)
        if list(frame.columns) == list(columns):
            return
        for column in columns:
            if column not in frame:
                frame[column] = np.nan
        frame[list(columns)].to_csv(csv_path, index=False, float_format="%.8g")
    except Exception as error:
        print(f"[warn] could not upgrade {csv_path.name}: {error}")


def _save_hybrid_metric_plots(csv_path: Path, out_dir: Path) -> None:
    """Write global and per-view training/validation metric figures."""
    if not csv_path.exists():
        return
    try:
        import matplotlib.pyplot as plt

        frame = pd.read_csv(csv_path)
        if len(frame) < 2:
            return
        plot_groups = [
            ([c for c in ("loss", "align", "val_loss") if c in frame],
             "objective", "objectives.png"),
            ([c for c in frame if c.startswith("bpd_")],
             "bits per dimension", "bpd_by_view.png"),
            ([c for c in frame if c.startswith("val_bpd_")],
             "validation bits per dimension", "val_bpd_by_view.png"),
            ([c for c in ("grad_norm",) if c in frame and frame[c].notna().sum() >= 2],
             "gradient norm before clipping", "grad_norm.png"),
            ([c for c in frame if c.startswith("pcf_") and c != "pcf_weight" and frame[c].notna().sum() >= 2],
             "PCF penalty (bits per dimension)", "pcf_by_view.png"),
        ]
        for columns, ylabel, filename in plot_groups:
            if not columns:
                continue
            figure, axis = plt.subplots()
            for column in columns:
                valid = frame[column].notna()
                if valid.any():
                    axis.plot(frame.loc[valid, "iter"], frame.loc[valid, column], label=column)
            axis.set_xlabel("iteration")
            axis.set_ylabel(ylabel)
            axis.legend()
            figure.tight_layout()
            figure.savefig(out_dir / filename)
            plt.close(figure)
    except Exception as error:
        tqdm.write(f"[metrics] plot generation skipped: {error}")


def _optional_float(value: Any) -> Optional[float]:
    return None if value is None else float(value)


def _is_present(value: Any) -> bool:
    return pd.notna(value) and str(value).strip() != ""


def _view_availability(frame: pd.DataFrame, view: HybridViewSpec) -> pd.Series:
    if view.kind == "tabular":
        numeric = frame[view.columns].apply(pd.to_numeric, errors="coerce")
        return pd.Series(np.isfinite(numeric.to_numpy()).all(axis=1), index=frame.index)
    return frame[view.path_column].map(
        lambda value: _is_present(value) and Path(str(value)).expanduser().exists()
    )


def _as_channel_first(array: np.ndarray, channels: int, spatial_dims: int) -> torch.Tensor:
    t = torch.as_tensor(np.asarray(array), dtype=torch.float32)
    if t.ndim == spatial_dims:
        t = t.unsqueeze(0)
    elif t.ndim == spatial_dims + 1 and t.shape[0] != channels and t.shape[-1] == channels:
        order = [t.ndim - 1] + list(range(t.ndim - 1))
        t = t.permute(*order)
    if t.ndim != spatial_dims + 1:
        raise ValueError(
            f"Expected {spatial_dims}D data with an optional channel axis; got {tuple(t.shape)}."
        )
    if t.shape[0] != channels:
        if channels == 1:
            t = t[:1]
        else:
            raise ValueError(f"Expected {channels} channels; got {t.shape[0]}.")
    return t.contiguous()


def _load_image(path: str, spec: HybridViewSpec) -> torch.Tensor:
    p = Path(path).expanduser()
    if not p.exists():
        raise FileNotFoundError(p)

    lower = p.name.lower()
    if lower.endswith(".npy"):
        array = np.load(p)
    elif lower.endswith(".pt") or lower.endswith(".pth"):
        obj = torch.load(p, map_location="cpu", weights_only=False)
        array = obj.detach().cpu().numpy() if torch.is_tensor(obj) else np.asarray(obj)
    elif spec.kind == "image2d" and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
        from PIL import Image

        array = np.asarray(Image.open(p).convert("L" if spec.channels == 1 else "RGB"))
    else:
        import ants

        array = ants.image_read(str(p)).numpy()

    if spec.kind == "image2d" and np.asarray(array).ndim == 3 and spec.channels == 1:
        axis = spec.slice_axis % 3
        index = spec.slice_index
        if index is None:
            index = int(np.asarray(array).shape[axis] // 2)
        array = np.take(array, index, axis=axis)

    spatial_dims = 2 if spec.kind == "image2d" else 3
    tensor = _as_channel_first(array, spec.channels, spatial_dims)
    target = tuple(spec.shape)
    if tuple(tensor.shape[1:]) != target:
        mode = "bilinear" if spatial_dims == 2 else "trilinear"
        tensor = F.interpolate(
            tensor.unsqueeze(0), size=target, mode=mode, align_corners=False
        ).squeeze(0)
    return tensor


def _read_signal_array(p: Path) -> np.ndarray:
    lower = p.name.lower()
    if lower.endswith(".npy"):
        return np.load(p, allow_pickle=False)
    if lower.endswith(".pt") or lower.endswith(".pth"):
        obj = torch.load(p, map_location="cpu", weights_only=True)
        return obj.detach().cpu().numpy() if torch.is_tensor(obj) else np.asarray(obj)
    if lower.endswith(".csv"):
        # Read without assuming a header, then drop leading non-numeric rows
        # (a header line) so headerless files keep their first sample.
        frame = pd.read_csv(p, header=None).apply(pd.to_numeric, errors="coerce")
        array = frame.to_numpy(dtype=np.float64)
        first = 0
        while first < len(array) and not np.isfinite(array[first]).any():
            first += 1
        return array[first:]
    raise ValueError(f"Unsupported signal file format for {p}.")


def _resample_signal(tensor: torch.Tensor, length: int, mode: str) -> torch.Tensor:
    """Resample a ``(C, L_in)`` signal to ``(C, length)``."""
    length_in = int(tensor.shape[-1])
    if length_in == length:
        return tensor
    if mode == "linear":
        return F.interpolate(
            tensor.unsqueeze(0), size=(length,), mode="linear", align_corners=False
        ).squeeze(0)
    from scipy.interpolate import CubicSpline

    values = tensor.double().numpy()
    if mode == "cubic":
        # Endpoint-aligned (the first and last samples are kept).
        t_in = np.linspace(0.0, 1.0, length_in)
        t_out = np.linspace(0.0, 1.0, length)
        out = CubicSpline(t_in, values, axis=1)(t_out)
    elif mode == "periodic":
        # One period sampled at t = k / L_in (the endpoint t = 1 is the start
        # of the next cycle); a periodic spline keeps the cycle seamless.
        t_in = np.arange(length_in + 1) / length_in
        closed = np.concatenate([values, values[:, :1]], axis=1)
        t_out = np.arange(length) / length
        out = CubicSpline(t_in, closed, axis=1, bc_type="periodic")(t_out)
    else:
        raise ValueError(f"Unknown signal resample mode {mode!r}.")
    return torch.from_numpy(np.ascontiguousarray(out, dtype=np.float32))


def _load_signal(path: str, spec: HybridViewSpec) -> torch.Tensor:
    """Load one signal file as a raw (unnormalized) ``(channels, length)`` tensor."""
    p = Path(path).expanduser()
    if not p.exists():
        raise FileNotFoundError(p)

    array = np.asarray(_read_signal_array(p), dtype=np.float32)
    if array.ndim == 1:
        if spec.channels != 1:
            raise ValueError(
                f"{p}: 1D array but view {spec.name!r} expects {spec.channels} channels."
            )
        array = array[None, :]
    elif array.ndim != 2:
        raise ValueError(f"{p}: expected a 1D or 2D array; got shape {array.shape}.")
    else:
        layout = spec.layout
        if layout == "auto":
            rows_match = array.shape[0] == spec.channels
            cols_match = array.shape[1] == spec.channels
            if rows_match and cols_match:
                raise ValueError(
                    f"{p}: square array {array.shape} is ambiguous; set the view's "
                    "'layout' to 'CL' or 'LC'."
                )
            if rows_match:
                layout = "CL"
            elif cols_match:
                layout = "LC"
            else:
                raise ValueError(
                    f"{p}: shape {array.shape} has no axis of size {spec.channels} "
                    f"(channels of view {spec.name!r})."
                )
        if layout == "LC":
            array = array.T
        if array.shape[0] != spec.channels:
            raise ValueError(
                f"Expected {spec.channels} signal channels; got {array.shape[0]} from {p} "
                f"(layout={spec.layout})."
            )

    tensor = torch.from_numpy(np.ascontiguousarray(array))
    tensor = _resample_signal(tensor, spec.shape[0], spec.resample)
    return tensor.contiguous()


# Backward-compatible name (signal1d views, ANTsTorch PR #65).
SignalNormalizer = ChannelNormalizer


def _default_augmentation_config(args: argparse.Namespace) -> Dict[str, Any]:
    """Translate the specialized-trainer augmentation CLI into one config."""
    if args.augmentation_noise_model == "additivegaussian":
        noise_parameters: Any = [0.0, float(args.image_noise_std)]
    elif args.augmentation_noise_model == "saltandpepper":
        noise_parameters = [float(args.image_noise_std), 1.0, 0.0]
    else:
        noise_parameters = float(args.image_noise_std)
    return {
        "enabled": not bool(args.disable_augmentation),
        "transform_type": args.augmentation_transform_type,
        "sd_affine": float(args.augmentation_sd_affine),
        "sd_deformation": float(args.augmentation_sd_deformation),
        "noise_model": args.augmentation_noise_model,
        "noise_parameters": noise_parameters,
        "sd_simulated_bias_field": float(args.augmentation_sd_bias_field),
        "sd_histogram_warping": float(args.augmentation_sd_histogram_warping),
        "horizontal_flip_probability": float(args.horizontal_flip_probability),
        "schedules": "" if args.disable_aug_anneal else args.aug_schedules,
    }


def _merge_augmentation_config(
    base: Dict[str, Any], override: Optional[Dict[str, Any]]
) -> Dict[str, Any]:
    merged = dict(base)
    if override:
        merged.update(override)
    return merged


def _scheduled_augmentation_config(config: Dict[str, Any], step: int) -> Dict[str, Any]:
    current = dict(config)
    schedule_spec = str(current.get("schedules", "") or "").strip()
    if schedule_spec:
        scheduler = antstorch.MultiParamScheduler(antstorch.parse_schedules(schedule_spec))
        values = scheduler.step(int(step))
        for key in (
            "sd_affine",
            "sd_deformation",
            "sd_simulated_bias_field",
            "sd_histogram_warping",
            "horizontal_flip_probability",
            "tabular_noise_std",
        ):
            if key in values:
                current[key] = float(values[key])
        if "noise_std" in values:
            scheduled_noise = max(0.0, float(values["noise_std"]))
            if current.get("noise_model", "additivegaussian") == "additivegaussian":
                params = list(current.get("noise_parameters", [0.0, 0.0]))
                if len(params) < 2:
                    params = [0.0, float(params[0]) if params else 0.0]
                params[1] = scheduled_noise
                current["noise_parameters"] = params
            else:
                current["noise_parameters"] = scheduled_noise
    return current


def _augment_image_group(
    tensors: List[torch.Tensor],
    config: Dict[str, Any],
) -> List[torch.Tensor]:
    """Apply one shared spatial transform to a group of image views.

    Channels and views are passed as ANTs modalities in one simulation, which
    guarantees a common affine/deformation while allowing the ANTs intensity
    augmentations to operate on every modality.
    """
    if not tensors or not bool(config.get("enabled", True)):
        return tensors

    ndim = tensors[0].ndim - 1
    spatial_shape = tuple(tensors[0].shape[1:])
    if any(t.ndim - 1 != ndim or tuple(t.shape[1:]) != spatial_shape for t in tensors):
        raise ValueError(
            "All present image views in an augmentation_group must have the "
            "same dimensionality and spatial shape."
        )

    # Raster-style flip from the specialized 2D trainer. The draw is shared
    # across the entire group, preserving correspondence.
    flip_probability = float(config.get("horizontal_flip_probability", 0.0))
    if flip_probability > 0.0 and torch.rand(()).item() < flip_probability:
        tensors = [torch.flip(t, dims=(-1,)) for t in tensors]

    noise_parameters = config.get("noise_parameters", [0.0, 0.0])
    noise_values = (
        [float(noise_parameters)]
        if isinstance(noise_parameters, (int, float))
        else [float(x) for x in noise_parameters]
    )
    active = any(
        abs(float(config.get(key, 0.0))) > 0.0
        for key in (
            "sd_affine",
            "sd_deformation",
            "sd_simulated_bias_field",
            "sd_histogram_warping",
        )
    ) or any(abs(x) > 0.0 for x in noise_values)
    if not active:
        return tensors

    import ants

    modalities = []
    channel_counts = []
    for tensor in tensors:
        channel_counts.append(int(tensor.shape[0]))
        modalities.extend(
            ants.from_numpy(channel.detach().cpu().numpy().astype(np.float32))
            for channel in tensor
        )
    result, _ = antstorch.augment_image_modalities(
        modalities,
        modalities[0],
        transform_type=str(config.get("transform_type", "affineAndDeformation")),
        noise_model=config.get("noise_model", "additivegaussian"),
        noise_parameters=(
            float(noise_parameters)
            if isinstance(noise_parameters, (int, float))
            else tuple(noise_parameters)
        ),
        sd_simulated_bias_field=float(config.get("sd_simulated_bias_field", 0.0)),
        sd_histogram_warping=float(config.get("sd_histogram_warping", 0.0)),
        sd_affine=float(config.get("sd_affine", 0.0)),
        sd_deformation=float(config.get("sd_deformation", 0.0)),
    )

    augmented = []
    offset = 0
    for channels in channel_counts:
        arrays = [result[offset + c].numpy() for c in range(channels)]
        augmented.append(torch.from_numpy(np.stack(arrays).astype(np.float32)))
        offset += channels
    return augmented


def _signal_augmentation_config(spec: HybridViewSpec, step: int) -> Dict[str, Any]:
    """Resolve one signal view's augmentation parameters at a training step."""
    current = {**SIGNAL_AUGMENTATION_DEFAULTS, **spec.augmentation}
    schedule_spec = str(current.pop("schedules", "") or "").strip()
    if schedule_spec:
        scheduler = antstorch.MultiParamScheduler(antstorch.parse_schedules(schedule_spec))
        values = scheduler.step(int(step))
        for key in SIGNAL_AUGMENTATION_DEFAULTS:
            if key in values:
                current[key] = float(values[key])
    length = int(spec.shape[0])
    return {
        "max_roll": int(min(max(round(float(current["max_roll"])), 0), length - 1)),
        "roll_prob": float(min(max(float(current["roll_prob"]), 0.0), 1.0)),
        "noise_std": max(0.0, float(current["noise_std"])),
    }


def _augment_signal_group(
    tensors: List[torch.Tensor],
    configs: List[Dict[str, Any]],
) -> List[torch.Tensor]:
    """Circular phase shift (shared across the group) plus per-view noise.

    One uniform draw decides whether to shift and one decides the shift, so
    views with identical settings receive the identical shift ``k``.
    """
    if not tensors:
        return tensors
    apply_draw = float(torch.rand(()).item())
    shift_draw = float(torch.rand(()).item())
    augmented = []
    for tensor, config in zip(tensors, configs):
        max_roll = int(config["max_roll"])
        if max_roll > 0 and apply_draw < float(config["roll_prob"]):
            shift = min(int(shift_draw * (2 * max_roll + 1)), 2 * max_roll) - max_roll
            if shift:
                tensor = torch.roll(tensor, shifts=shift, dims=-1)
        noise_std = float(config["noise_std"])
        if noise_std > 0.0:
            tensor = tensor + noise_std * torch.randn_like(tensor)
        augmented.append(tensor)
    return augmented


class HybridManifestDataset(Dataset):
    """Lazy row-aligned heterogeneous dataset with explicit availability masks."""

    def __init__(
        self,
        frame: pd.DataFrame,
        views: Sequence[HybridViewSpec],
        normalizers: Dict[str, TabularNormalizer],
        image_noise_std: float = 0.0,
        tabular_noise_std: float = 0.0,
        augmentation_groups: Optional[Dict[str, Dict[str, Any]]] = None,
        do_augmentation: bool = False,
        number_of_samples: Optional[int] = None,
        stochastic_dequantization: bool = False,
    ) -> None:
        self.frame = frame.reset_index(drop=True)
        self.views = list(views)
        self.normalizers = normalizers
        self.image_noise_std = float(image_noise_std)
        self.tabular_noise_std = float(tabular_noise_std)
        self.augmentation_groups = augmentation_groups or {}
        self.do_augmentation = bool(do_augmentation)
        self.stochastic_dequantization = bool(stochastic_dequantization)
        self.number_of_samples = (
            len(self.frame) if number_of_samples is None else int(number_of_samples)
        )
        if self.number_of_samples <= 0:
            raise ValueError("number_of_samples must be positive.")
        self.global_step_ref = None

    def _global_step(self) -> int:
        return int(self.global_step_ref.value) if self.global_step_ref is not None else 0

    def __len__(self) -> int:
        return self.number_of_samples

    def __getitem__(self, index: int):
        index = int(index) % len(self.frame)
        row = self.frame.iloc[index]
        values: List[torch.Tensor] = []
        masks: List[bool] = []
        step = self._global_step()
        for spec in self.views:
            if spec.kind == "tabular":
                raw = pd.to_numeric(row[spec.columns], errors="coerce").to_numpy(dtype=np.float64)
                present = bool(np.isfinite(raw).all())
                if present:
                    noise_std = 0.0
                    if self.do_augmentation:
                        tab_config = _scheduled_augmentation_config(
                            _merge_augmentation_config(
                                {"tabular_noise_std": self.tabular_noise_std},
                                spec.augmentation,
                            ),
                            step,
                        )
                        noise_std = float(tab_config.get("tabular_noise_std", 0.0))
                    value = self.normalizers[spec.name].transform(
                        raw[None, :], noise_std=noise_std
                    ).squeeze(0)
                else:
                    value = torch.zeros(len(spec.columns), dtype=torch.float32)
            elif spec.kind == "signal1d":
                path_value = row[spec.path_column]
                present = _is_present(path_value) and Path(str(path_value)).expanduser().exists()
                if present:
                    value = _load_signal(str(path_value), spec)
                    normalizer = self.normalizers.get(spec.name)
                    if normalizer is not None:
                        value = normalizer.transform(value)
                else:
                    value = torch.zeros((spec.channels, *spec.shape), dtype=torch.float32)
            else:
                path_value = row[spec.path_column]
                present = _is_present(path_value) and Path(str(path_value)).expanduser().exists()
                if present:
                    value = _load_image(str(path_value), spec)
                else:
                    value = torch.zeros((spec.channels, *spec.shape), dtype=torch.float32)
            values.append(value.float())
            masks.append(present)

        if self.do_augmentation:
            grouped_indices: Dict[str, List[int]] = {}
            for vi, spec in enumerate(self.views):
                if spec.kind not in ("image2d", "image3d") or not masks[vi]:
                    continue
                group = spec.augmentation_group or f"__view__{spec.name}"
                grouped_indices.setdefault(group, []).append(vi)
            for group, indices in grouped_indices.items():
                config = _scheduled_augmentation_config(
                    self.augmentation_groups.get(group, {}), step
                )
                augmented = _augment_image_group([values[i] for i in indices], config)
                for vi, tensor in zip(indices, augmented):
                    values[vi] = tensor

            signal_groups: Dict[str, List[int]] = {}
            for vi, spec in enumerate(self.views):
                if spec.kind != "signal1d" or not masks[vi]:
                    continue
                group = spec.augmentation_group or f"__view__{spec.name}"
                signal_groups.setdefault(group, []).append(vi)
            for indices in signal_groups.values():
                configs = [
                    _signal_augmentation_config(self.views[i], step) for i in indices
                ]
                augmented = _augment_signal_group([values[i] for i in indices], configs)
                for vi, tensor in zip(indices, augmented):
                    values[vi] = tensor
        for vi, spec in enumerate(self.views):
            if spec.kind in ("image2d", "image3d") and masks[vi] and spec.intensity == "0mean":
                values[vi] = self.normalizers[spec.name].transform(values[vi])
            if spec.kind in ("image2d", "image3d") and masks[vi] and spec.dequantize:
                values[vi] = _dequantize(
                    values[vi], spec.dequantize, stochastic=self.stochastic_dequantization
                )
        return values, torch.tensor(masks, dtype=torch.bool)


def _dequantize(x: torch.Tensor, levels: int, stochastic: bool) -> torch.Tensor:
    """Map values on the grid {0, 1/K, ..., 1} to (n + u) / (K + 1)."""
    n = torch.clamp(torch.round(x.float() * levels), 0, levels)
    u = torch.rand_like(n) if stochastic else torch.full_like(n, 0.5)
    return (n + u) / (levels + 1)


def hybrid_collate(samples):
    n_views = len(samples[0][0])
    values = [torch.stack([sample[0][vi] for sample in samples]) for vi in range(n_views)]
    masks_matrix = torch.stack([sample[1] for sample in samples])
    masks = [masks_matrix[:, vi] for vi in range(n_views)]
    return values, masks


def _split_manifest(
    frame: pd.DataFrame,
    val_fraction: float,
    seed: int,
    subject_column: Optional[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    if subject_column:
        if subject_column not in frame:
            raise ValueError(f"subject_column {subject_column!r} is absent from the manifest.")
        units = frame[subject_column].drop_duplicates().to_numpy()
        rng.shuffle(units)
        n_val = min(max(0, int(round(val_fraction * len(units)))), max(len(units) - 1, 0))
        val_units = set(units[:n_val].tolist())
        is_val = frame[subject_column].isin(val_units)
    else:
        indices = np.arange(len(frame))
        rng.shuffle(indices)
        n_val = min(max(0, int(round(val_fraction * len(frame)))), max(len(frame) - 1, 0))
        val_rows = set(indices[:n_val].tolist())
        is_val = pd.Series([i in val_rows for i in range(len(frame))], index=frame.index)
    train = frame.loc[~is_val].reset_index(drop=True)
    val = frame.loc[is_val].reset_index(drop=True)
    return train, val if len(val) else train.copy()


class HybridLAMNrTrainer:
    """One training loop for heterogeneous LAMNr observation spaces."""

    def setup(self, args: argparse.Namespace) -> None:
        self.args = args
        set_deterministic(args.seed, getattr(args, "deterministic", True))
        # Optional: torch.autograd.set_detect_anomaly(True) pinpoints the
        # exact forward op behind a NaN/Inf gradient at the cost of a large
        # slowdown. Off by default; mirrors BaseLAMNrTrainer's --detect-anomaly.
        if bool(getattr(args, "detect_anomaly", False)):
            torch.autograd.set_detect_anomaly(True)
            tqdm.write(
                "[debug] torch.autograd.set_detect_anomaly(True) enabled — "
                "expect a large slowdown"
            )
        self.rank = int(os.environ.get("RANK", "0"))
        self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        self.world_size = int(os.environ.get("WORLD_SIZE", "1"))
        self.is_ddp = self.world_size > 1
        if self.is_ddp:
            if not torch.cuda.is_available():
                raise RuntimeError("Hybrid DDP currently requires CUDA/NCCL.")
            torch.cuda.set_device(self.local_rank)
            if not dist.is_initialized():
                device = torch.device(f"cuda:{self.local_rank}")
                try:
                    # Binding the process group to this rank's GPU (torch >= 2.3)
                    # also silences the barrier() "using the device under
                    # current context" warning.
                    dist.init_process_group(
                        backend="nccl", init_method="env://", device_id=device
                    )
                except TypeError:  # older torch without device_id
                    dist.init_process_group(backend="nccl", init_method="env://")
            self.dev = torch.device(f"cuda:{self.local_rank}")
        elif args.devices == "mps" and torch.backends.mps.is_available():
            self.dev = torch.device("mps")
        elif args.devices.startswith("cuda") and torch.cuda.is_available():
            self.dev = torch.device(args.devices.split(",")[0])
        else:
            self.dev = torch.device("cpu")

        self.run_dir = Path(args.out_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.run_dir / "training_state.pt"
        self.metrics_path = self.run_dir / "metrics.csv"

        self.views, config = load_hybrid_config(args.config)

        # Resolve the resume checkpoint (if any) *before* the manifest and
        # models are built, so --use-ckpt-config can steer view/architecture
        # construction instead of only being reconciled after models already
        # exist (which risks a confusing state_dict shape-mismatch error, or
        # worse, a silent load onto the wrong architecture).
        self._resume_path: Optional[Path] = None
        if args.resume:
            self._resume_path = Path(args.resume)
        elif args.auto_resume and self.state_path.exists():
            self._resume_path = self.state_path
        if self._resume_path is not None and self._resume_path.exists():
            self._reconcile_config_with_checkpoint(self._resume_path)

        frame = (
            pd.read_csv(args.manifest)
            if args.manifest
            else build_manifest_from_config(self.views, config)
        )
        self.full_frame = frame.reset_index(drop=True)
        required = []
        for view in self.views:
            required.extend(view.columns if view.kind == "tabular" else [view.path_column])
        missing_columns = sorted(set(required) - set(frame.columns))
        if missing_columns:
            raise ValueError(f"Manifest is missing columns: {missing_columns}")

        subject_column = config.get("subject_column", args.subject_column or None)
        if args.subject_limit > 0:
            if subject_column and subject_column in frame.columns:
                keep_ids = frame[subject_column].drop_duplicates().iloc[: args.subject_limit]
                frame = frame[frame[subject_column].isin(keep_ids)].reset_index(drop=True)
            else:
                frame = frame.iloc[: args.subject_limit].reset_index(drop=True)
            self.full_frame = frame.reset_index(drop=True)
        split_seed = (
            args.seed
            if getattr(args, "split_seed", None) is None
            else int(args.split_seed)
        )
        self.split_seed = split_seed
        train_frame, val_frame = _split_manifest(
            frame, args.val_fraction, split_seed, subject_column
        )
        self.normalizers: Dict[str, Any] = {}
        for view in self.views:
            available = _view_availability(train_frame, view)
            if not available.any():
                raise ValueError(f"View {view.name!r} has no available training observations.")
            if view.kind == "signal1d":
                paths = train_frame.loc[available, view.path_column]
                signals = [_load_signal(str(path), view) for path in paths]
                self.normalizers[view.name] = ChannelNormalizer(
                    view.normalization, kind="signal1d"
                ).fit(signals)
                continue
            if view.kind in ("image2d", "image3d") and view.intensity == "0mean":
                paths = train_frame.loc[available, view.path_column]
                self.normalizers[view.name] = ChannelNormalizer(
                    "0mean", kind=view.kind
                ).fit(_load_image(str(path), view) for path in paths)
                continue
            if view.kind != "tabular":
                continue
            matrix = train_frame[view.columns].apply(pd.to_numeric, errors="coerce").to_numpy()
            complete = matrix[np.isfinite(matrix).all(axis=1)]
            if len(complete) == 0:
                raise ValueError(f"Tabular view {view.name!r} has no complete training rows.")
            normalizer = TabularNormalizer(view.normalization)
            normalizer.fit(complete)
            self.normalizers[view.name] = normalizer

        default_augmentation = _default_augmentation_config(args)
        configured_groups = dict(config.get("augmentation_groups", {}))
        group_members: Dict[str, List[HybridViewSpec]] = {}
        for view in self.views:
            if view.kind in ("image2d", "image3d"):
                group = view.augmentation_group or f"__view__{view.name}"
                group_members.setdefault(group, []).append(view)
        self.augmentation_groups: Dict[str, Dict[str, Any]] = {}
        for group, members in group_members.items():
            geometries = {(v.kind, v.shape) for v in members}
            if len(geometries) != 1:
                raise ValueError(
                    f"augmentation_group {group!r} mixes incompatible image "
                    f"geometries: {sorted(geometries)}"
                )
            per_view_overrides = [v.augmentation for v in members if v.augmentation]
            if len(per_view_overrides) > 1 and any(
                override != per_view_overrides[0]
                for override in per_view_overrides[1:]
            ):
                raise ValueError(
                    f"Views in augmentation_group {group!r} specify conflicting "
                    "augmentation dictionaries; configure the group once under "
                    "'augmentation_groups'."
                )
            group_config = _merge_augmentation_config(
                default_augmentation, configured_groups.get(group)
            )
            if per_view_overrides:
                group_config = _merge_augmentation_config(
                    group_config, per_view_overrides[0]
                )
            self.augmentation_groups[group] = group_config

        self.train_dataset = HybridManifestDataset(
            train_frame, self.views, self.normalizers,
            image_noise_std=args.image_noise_std,
            tabular_noise_std=args.tabular_noise_std,
            augmentation_groups=self.augmentation_groups,
            do_augmentation=not args.disable_augmentation,
            number_of_samples=(args.train_samples or None),
            stochastic_dequantization=True,
        )
        self.val_dataset = HybridManifestDataset(
            val_frame, self.views, self.normalizers,
            augmentation_groups=self.augmentation_groups,
            do_augmentation=False,
            number_of_samples=(args.val_samples or None),
        )
        self.global_step = Value("i", 0)
        self.train_dataset.global_step_ref = self.global_step
        train_sampler = (
            DistributedSampler(
                self.train_dataset, num_replicas=self.world_size,
                rank=self.rank, shuffle=True, seed=args.seed,
            )
            if self.is_ddp else None
        )
        val_sampler = (
            DistributedSampler(
                self.val_dataset, num_replicas=self.world_size,
                rank=self.rank, shuffle=False,
            )
            if self.is_ddp else None
        )
        self.train_loader = DataLoader(
            self.train_dataset, batch_size=args.batch_size,
            shuffle=(train_sampler is None), sampler=train_sampler,
            num_workers=args.num_workers, collate_fn=hybrid_collate,
        )
        self.train_sampler = train_sampler
        self.val_loader = DataLoader(
            self.val_dataset, batch_size=args.batch_size, shuffle=False,
            sampler=val_sampler, num_workers=args.num_workers,
            collate_fn=hybrid_collate,
        )

        bare_models = nn.ModuleList([self._build_model(v) for v in self.views])
        self.models = nn.ModuleList([
            HybridViewStep(
                model, view.kind, args.alignment_latents,
                self._alignment_pool_size(view),
            ).to(self.dev)
            for model, view in zip(bare_models, self.views)
        ])
        # Prime data-dependent ActNorm and latent shapes with real observations
        # before DDP wraps/broadcasts rank-0 parameters and buffers.
        probe_batch = next(iter(self.train_loader))
        feature_dims = [
            self._probe_feature_dim(i, probe_batch) for i in range(len(self.views))
        ]
        self.projectors = None
        if args.align != "none":
            self.projectors = nn.ModuleList([
                Projector(d, args.proj_hidden, args.proj_dim).to(self.dev)
                for d in feature_dims
            ])
        if self.is_ddp:
            self.models = nn.ModuleList([
                DistributedDataParallel(
                    model, device_ids=[self.local_rank],
                    output_device=self.local_rank,
                    find_unused_parameters=args.ddp_find_unused,
                )
                for model in self.models
            ])
            if self.projectors is not None:
                self.projectors = nn.ModuleList([
                    DistributedDataParallel(
                        projector, device_ids=[self.local_rank],
                        output_device=self.local_rank,
                        find_unused_parameters=args.ddp_find_unused,
                    )
                    for projector in self.projectors
                ])
        elif self.dev.type == "cuda" and "," in args.devices:
            device_ids = [int(device.split(":")[-1]) for device in args.devices.split(",")]
            self.models = nn.ModuleList([
                DataParallel(model, device_ids=device_ids) for model in self.models
            ])
            if self.projectors is not None:
                self.projectors = nn.ModuleList([
                    DataParallel(projector, device_ids=device_ids)
                    for projector in self.projectors
                ])
        self.align_mgr = LatentAlignmentLossManager(args, self.projectors, self.dev)

        # Principal component flow penalty (antstorch/lamnr_flows/misc/pcf_terms.py): applied per
        # view using optional per-view "pcf", "pcf_alpha", and "pcf_dims" overrides in the view
        # config (top-level or inside "model"), falling back to --pcf-alpha and --pcf-dims.
        global_pcf_alpha = float(getattr(args, "pcf_alpha", 0.0))
        if global_pcf_alpha < 0.0:
            raise ValueError(f"--pcf-alpha must be >= 0; got {global_pcf_alpha}.")
        self.view_pcf_alphas = [self._view_pcf_alpha(view) for view in self.views]
        self.view_pcf_dims = [self._view_pcf_dims(view) for view in self.views]
        self.pcf_on = any(alpha > 0.0 for alpha in self.view_pcf_alphas)
        self.pcf_every = max(1, int(getattr(args, "pcf_every", 1)))
        self._last_pcf: Optional[float] = None
        self._last_pcf_by_view: List[float] = [float("nan")] * len(self.views)
        if global_pcf_alpha > 0.0 and not self.pcf_on:
            raise ValueError(
                "--pcf-alpha > 0 but every view disables PCF (\"pcf\": false or \"pcf_alpha\": 0)."
            )
        if self.pcf_on:
            if int(args.pcf_dims) < 1:
                raise ValueError("--pcf-dims must be >= 1.")
            if self.is_ddp:
                raise NotImplementedError(
                    "--pcf-alpha is not supported with torchrun/DDP in the hybrid trainer yet "
                    "(the penalty runs outside DDP's forward); use a single process."
                )

        self.s_nll = self.s_align = None
        parameters = list(self.models.parameters())
        if self.projectors is not None:
            parameters += list(self.projectors.parameters())
        if args.weighting == "kendall" and args.align != "none":
            self.s_nll = nn.Parameter(
                torch.tensor([args.init_logvar_nll], device=self.dev)
            )
            self.s_align = nn.Parameter(
                torch.tensor([args.init_logvar_align], device=self.dev)
            )
            parameters += [self.s_nll, self.s_align]
        self.opt = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)
        self.warm = make_warmup(
            self.opt, args.warmup_iters, args.lr_decay_gamma, args.lr_decay_steps
        )
        self.plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.opt, factor=args.plateau_factor,
            patience=args.plateau_patience,
            threshold=args.plateau_threshold,
            cooldown=args.plateau_cooldown,
            min_lr=args.min_lr,
        )
        self.lrc = LRCoordinator(
            self.opt, self.warm, self.plateau, args.warmup_iters, args.lr_decay_gamma,
            args.lr_decay_steps, min_lr=args.min_lr,
            recover_after=args.lr_recover_after, recover_factor=args.lr_recover_factor,
        )
        self.amp_enabled = args.precision == "mixed" and self.dev.type == "cuda"
        self.amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
        self.scaler = torch.amp.GradScaler(
            enabled=(self.amp_enabled and self.amp_dtype == torch.float16)
        )
        self.ema_models: Optional[nn.ModuleList] = None
        self.ema_projectors: Optional[nn.ModuleList] = None
        self.anomaly_streak = 0

        self.start_iter = 1
        if self._resume_path is not None:
            self.start_iter = self._load_checkpoint(self._resume_path)
        if args.extra_iters > 0:
            args.max_iter = (self.start_iter - 1) + args.extra_iters
        if self.rank == 0:
            columns = ["iter", "loss", "align", "sum_bpd", "val_loss", "lr"]
            columns.extend(f"bpd_{view.name}" for view in self.views)
            columns.extend(f"val_bpd_{view.name}" for view in self.views)
            columns.append("grad_norm")   # total gradient norm before clipping
            if self.pcf_on:
                columns.extend(["pcf", "pcf_weight"])
                columns.extend(f"pcf_{view.name}" for view in self.views)
            if not self.metrics_path.exists():
                self.metrics_path.write_text(",".join(columns) + "\n")
            else:
                _upgrade_metrics_header(self.metrics_path, columns)
        self.last_val_bpds = [float("nan")] * len(self.views)

        availability = {
            view.name: int(_view_availability(train_frame, view).sum())
            for view in self.views
        }
        if self.rank == 0:
            (self.run_dir / "run_config.json").write_text(json.dumps({
                "trainer": "hybrid",
                "world_size": self.world_size,
                "device": str(self.dev),
                "arguments": vars(args),
                "views": [view.__dict__ for view in self.views],
                "availability": availability,
                "projector_input_dimensions": feature_dims,
            }, indent=2, default=str))
            summary = self._format_run_summary(
                args=args,
                train_frame=train_frame,
                val_frame=val_frame,
                subject_column=subject_column,
                feature_dims=feature_dims,
                availability=availability,
            )
            print("\n" + summary)
            (self.run_dir / "run_config.txt").write_text(summary + "\n")

    def _format_run_summary(
        self,
        args: argparse.Namespace,
        train_frame: pd.DataFrame,
        val_frame: pd.DataFrame,
        subject_column: Optional[str],
        feature_dims: Sequence[int],
        availability: Dict[str, int],
    ) -> str:
        """Return the human-readable startup dump for a hybrid run."""
        from datetime import datetime

        rows = [
            f"[run] {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | "
            f"Py {platform.python_version()} | torch {torch.__version__} | "
            f"cuda={str(torch.cuda.is_available()).lower()} "
            f"(n={torch.cuda.device_count()})",
            "[note] hybrid heterogeneous-view trainer",
        ]

        def add(label: str, value: Any) -> None:
            rows.append(f"{label:>28}: {'None' if value is None else value}")

        effective_global_batch = (
            int(args.batch_size) * int(args.accum_steps) * int(self.world_size)
        )
        planned_steps = max(0, int(args.max_iter) - int(self.start_iter) + 1)
        val_mode = (
            "training subjects, clean/no augmentation"
            if float(args.val_fraction) == 0.0
            else "held-out subjects"
        )

        add("out_dir", args.out_dir)
        add("manifest / config", f"{args.manifest} / {args.config}")
        add("world_size / device", f"{self.world_size} / {self.dev}")
        add("views", len(self.views))
        add("precision / amp_dtype", f"{args.precision} / {args.amp_dtype}")
        add("num_workers / seed", f"{args.num_workers} / {args.seed}")
        add("split seed", self.split_seed)
        add("batch local per GPU", args.batch_size)
        add("grad_accum", args.accum_steps)
        add("effective global batch", effective_global_batch)
        add("max_iter / extra", f"{args.max_iter} / {args.extra_iters}")
        add("start / target iteration", f"{self.start_iter} / {args.max_iter}")
        add("planned steps this run", planned_steps)
        add("eval / preview interval", f"{args.eval_interval} / {args.preview_interval}")
        add("lr / warmup", f"{args.lr} / {args.warmup_iters}")
        add("grad_clip / weight_decay", f"{args.grad_clip} / {args.weight_decay}")
        add("ema / decay", f"{args.ema} / {args.ema_decay}")
        add("lr_decay gamma / steps", f"{args.lr_decay_gamma} / {args.lr_decay_steps}")
        add(
            "plateau fac/pat/thr/cd",
            f"{args.plateau_factor} / {args.plateau_patience} / "
            f"{args.plateau_threshold} / {args.plateau_cooldown}",
        )
        add("min_lr", args.min_lr)
        add("resume argument", args.resume or None)
        add(
            "resolved checkpoint",
            str(self._resume_path) if self._resume_path is not None else None,
        )
        add("auto_resume / ckpt config", f"{args.auto_resume} / {args.use_ckpt_config}")
        add("manifest rows", len(self.full_frame))
        add("subject column", subject_column)
        add("train / val rows", f"{len(train_frame)} / {len(val_frame)}")
        add("validation mode", val_mode)
        add("pcf alpha / dims / warmup",
            f"{getattr(args, 'pcf_alpha', 0.0)} / {getattr(args, 'pcf_dims', 1)} / {getattr(args, 'pcf_warmup', 0)}")
        add("pcf every / samples / levels",
            f"{getattr(args, 'pcf_every', 1)} / {getattr(args, 'pcf_samples', 0)} / {getattr(args, 'pcf_levels_per_step', 0)}")
        add("train / val virtual len", f"{len(self.train_dataset)} / {len(self.val_dataset)}")
        add("train / val samples", f"{args.train_samples} / {args.val_samples}")
        add("augmentation disabled", args.disable_augmentation)
        add("aug anneal disabled", args.disable_aug_anneal)
        add("augmentation groups", sorted(self.augmentation_groups))
        for group_name, group_config in sorted(self.augmentation_groups.items()):
            add(f"aug[{group_name}] schedules", group_config.get("schedules"))

        add("align / weighting", f"{args.align} / {args.weighting}")
        add("align weight / warmup", f"{args.align_weight} / {args.align_warmup}")
        add("alignment latents / pool", f"{args.alignment_latents} / {args.alignment_pool_size}")
        add("proj dim / hidden", f"{args.proj_dim} / {args.proj_hidden}")
        add(
            "vicreg inv/var/cov/gamma",
            f"{args.vicreg_inv} / {args.vicreg_var} / "
            f"{args.vicreg_cov} / {args.vicreg_gamma}",
        )
        add("screen / fraction", f"{args.screen} / {args.screen_frac}")
        add("screen warmup / refresh", f"{args.screen_warmup} / {args.screen_refresh}")
        add("cca ridge / prefilter", f"{args.cca_ridge} / {args.prefilter_frac}")
        add("sample mode / temp", f"{args.sample_mode} / {args.sample_temp}")
        add("preview samples / columns", f"{args.preview_samples} / {args.preview_columns}")
        add("grad checkpoint", args.grad_checkpoint)

        rows.append("-" * 72)
        for index, (view, feature_dim, model) in enumerate(
            zip(self.views, feature_dims, self.models)
        ):
            add(f"view[{index}] name / type", f"{view.name} / {view.kind}")
            add(f"view[{index}] observed train", availability[view.name])
            add(f"view[{index}] flow parameters", f"{n_params(self._unwrap(model)):,}")
            add(f"view[{index}] projector input", feature_dim)
            if view.kind == "tabular":
                add(f"view[{index}] columns", view.columns)
                add(f"view[{index}] normalization", view.normalization)
            else:
                add(f"view[{index}] shape / channels", f"{view.shape} / {view.channels}")
                add(f"view[{index}] augmentation group", view.augmentation_group)
                if view.kind in ("image2d", "image3d"):
                    add(f"view[{index}] intensity", view.intensity)
                    if view.dequantize:
                        add(f"view[{index}] dequantize (levels)", view.dequantize)
                if view.kind == "signal1d":
                    add(
                        f"view[{index}] signal augmentation",
                        {**SIGNAL_AUGMENTATION_DEFAULTS, **view.augmentation}
                        if not self.args.disable_augmentation else "disabled",
                    )
            if self.pcf_on:
                add(
                    f"view[{index}] pcf alpha / dims",
                    f"{self.view_pcf_alphas[index]} / {self.view_pcf_dims[index]}",
                )
            add(f"view[{index}] model", view.model)

        rows.append("-" * 72)
        return "\n".join(rows)

    def _cfg(self, view: HybridViewSpec, name: str, default: Any) -> Any:
        return view.model.get(name, default)

    def _view_pcf_alpha(self, view: HybridViewSpec) -> float:
        enabled = view.pcf if view.pcf is not None else bool(self._cfg(view, "pcf", True))
        if not enabled:
            return 0.0
        override = (
            view.pcf_alpha
            if view.pcf_alpha is not None
            else self._cfg(view, "pcf_alpha", None)
        )
        alpha = (
            float(getattr(self.args, "pcf_alpha", 0.0))
            if override is None
            else float(override)
        )
        if alpha < 0.0:
            raise ValueError(f"View {view.name!r}: pcf_alpha must be >= 0; got {alpha}.")
        return alpha

    def _view_pcf_dims(self, view: HybridViewSpec) -> int:
        override = (
            view.pcf_dims
            if view.pcf_dims is not None
            else self._cfg(view, "pcf_dims", None)
        )
        dims = (
            int(getattr(self.args, "pcf_dims", 1))
            if override is None
            else int(override)
        )
        if dims < 1:
            raise ValueError(f"View {view.name!r}: pcf_dims must be >= 1; got {dims}.")
        return dims

    def _alignment_pool_size(self, view: HybridViewSpec) -> int:
        """Per-view ``all-pooled`` size; 1D signals keep more temporal bins."""
        if view.kind == "signal1d":
            default = min(SIGNAL_DEFAULT_POOL_SIZE, view.shape[0])
        else:
            default = self.args.alignment_pool_size
        return int(self._cfg(view, "alignment_pool_size", default))

    def _build_model(self, view: HybridViewSpec) -> nn.Module:
        if view.kind == "tabular":
            dim = len(view.columns)
            base_name = self._cfg(view, "base_distribution", self.args.tabular_base)
            q0 = _build_base_distribution(
                D=dim,
                base=base_name,
                pca_latent_dim=min(int(self._cfg(view, "pca_latent_dimension", 4)), dim),
                base_min_log=float(self._cfg(view, "base_min_log", -5.0)),
                base_max_log=float(self._cfg(view, "base_max_log", 5.0)),
                base_sigma=float(self._cfg(view, "base_sigma", 0.1)),
            )
            model = create_real_nvp_normalizing_flow_model(
                latent_size=dim,
                K=int(self._cfg(view, "K", self.args.tabular_K)),
                q0=q0,
                mlp_width=self._cfg(view, "hidden", self.args.tabular_hidden),
                scale_cap=float(self._cfg(view, "scale_cap", self.args.scale_cap)),
                mask_mode=str(self._cfg(view, "mask_mode", "alternating")),
                leaky_relu_negative_slope=float(
                    self._cfg(view, "leaky_relu_negative_slope", 0.0)
                ),
                spectral_norm_scales=bool(self._cfg(view, "spectral_norm_scales", False)),
                additive_first_n=int(self._cfg(view, "additive_first_n", 0)),
                actnorm_every=int(self._cfg(view, "actnorm_every", 1)),
            )
        elif view.kind == "signal1d":
            channels = view.channels
            length = view.shape[0]
            model = create_normalizing_flow_model_1d(
                channels=channels,
                length=length,
                K=int(self._cfg(view, "K", 16)),
                hidden_channels=int(self._cfg(view, "hidden", 64)),
                kernel_size=int(self._cfg(view, "kernel_size", 3)),
                scale_cap=float(self._cfg(view, "scale_cap", self.args.scale_cap)),
                shift_cap=_optional_float(self._cfg(view, "shift_cap", None)),
                scale_map=str(self._cfg(view, "scale_map", "tanh")),
                split_mode_alternate=bool(self._cfg(view, "split_mode_alternate", True)),
                use_glow_blocks=bool(self._cfg(view, "use_glow_blocks", False)),
                actnorm=bool(self._cfg(view, "actnorm", False)),
                actnorm_s_cap=float(self._cfg(view, "actnorm_s_cap", 5.0)),
                conv_s_cap=_optional_float(self._cfg(view, "conv_s_cap", None)),
                leaky=float(self._cfg(view, "leaky", 0.1)),
                net_actnorm=bool(self._cfg(view, "net_actnorm", False)),
                padding_mode=str(self._cfg(view, "padding_mode", "zeros")),
            )
        else:
            input_shape = (view.channels, *view.shape)
            hidden = self._cfg(view, "hidden", self.args.image_hidden)
            hidden = (
                [int(value) for value in hidden]
                if isinstance(hidden, (list, tuple))
                else int(hidden)
            )
            base = str(self._cfg(view, "base", self.args.image_base)).lower()
            base = {"glowbase": "glow", "diaggaussian": "diag"}.get(base, base)
            if base not in {"glow", "diag"}:
                raise ValueError(f"Unsupported image base distribution {base!r}.")
            kwargs = dict(
                input_shape=input_shape,
                L=int(self._cfg(view, "L", self.args.image_L)),
                K=self._cfg(view, "K", self.args.image_K),
                hidden_channels=hidden,
                base=base,
                glowbase_logscale_factor=float(
                    self._cfg(view, "glowbase_logscale_factor", 1.0)
                ),
                glowbase_min_log=float(self._cfg(view, "glowbase_min_log", -5.0)),
                glowbase_max_log=float(self._cfg(view, "glowbase_max_log", 5.0)),
                split_mode="channel", scale=True,
                scale_map=str(self._cfg(view, "scale_map", "sigmoid")),
                leaky=0.0, net_actnorm=bool(self._cfg(view, "net_actnorm", False)),
                scale_cap=float(self._cfg(view, "scale_cap", self.args.scale_cap)),
                actnorm_scale_cap=self._cfg(view, "actnorm_scale_cap", None),
                legacy_conv_cap=self._cfg(view, "legacy_conv_cap", None),
                grad_checkpoint={"auto": None, "on": True, "off": False}[
                    str(self._cfg(view, "grad_checkpoint", self.args.grad_checkpoint))
                ],
            )
            factory = (
                create_glow_normalizing_flow_model_2d
                if view.kind == "image2d"
                else create_glow_normalizing_flow_model_3d
            )
            if view.kind == "image3d":
                kwargs.update(
                    shift_cap=self._cfg(view, "shift_cap", None),
                    gen_clamp=float(self._cfg(view, "gen_clamp", 1.0e4)),
                )
                # Factorized (2+1)D options (first spatial axis = time). Only forwarded when set in the
                # view's "model" block, so existing configs and older factories are unaffected.
                for key in ("squeeze_time", "kernel_size", "temporal_init"):
                    value = self._cfg(view, key, None)
                    if value is not None:
                        kwargs[key] = value
            model = factory(**kwargs)
        model = model.to(device=self.dev, dtype=torch.float32).train()
        if self.rank == 0:
            print(f"[init] {view.name} ({view.kind}): {n_params(model):,} parameters")
        return model

    @staticmethod
    def _unwrap(module: nn.Module) -> nn.Module:
        while isinstance(module, (DistributedDataParallel, DataParallel)):
            module = module.module
        return module

    def _flow(self, module: nn.Module) -> nn.Module:
        module = self._unwrap(module)
        return module.flow if isinstance(module, HybridViewStep) else module

    def _prepare(self, tensor: torch.Tensor, view: HybridViewSpec) -> torch.Tensor:
        tensor = tensor.to(device=self.dev, dtype=torch.float32)
        if view.kind in ("tabular", "signal1d") or view.intensity != "to01":
            return tensor
        return to01(tensor)

    def _encode(self, model: nn.Module, x: torch.Tensor, view: HybridViewSpec):
        if view.kind == "tabular":
            z, _ = _inverse_with_guard(model, x)
            return z, z.flatten(1)
        z, _ = model.inverse_and_log_det(x)
        flat = flatten_latents(
            z,
            strategy=self.args.alignment_latents,
            target_pool_size=self._alignment_pool_size(view),
        )
        return z, flat

    @torch.no_grad()
    def _probe_feature_dim(self, index: int, batch=None) -> int:
        view = self.views[index]
        x = None
        if batch is not None:
            values, masks = batch
            present = masks[index].bool()
            if present.any():
                x = self._prepare(values[index][present], view)
        if x is None:
            shape = (
                (2, len(view.columns))
                if view.kind == "tabular"
                else (2, view.channels, *view.shape)
            )
            x = torch.rand(shape, device=self.dev) * 0.9 + 0.05
        elif view.kind == "tabular" and len(x) == 1:
            # Flat ActNorm needs at least two non-identical samples.
            x = torch.cat([x, x + 1e-4 * torch.randn_like(x)], dim=0)
        _, flat = self.models[index](x)
        return int(flat.shape[1])

    def _batch_loss(
        self,
        batch,
        iteration: int,
        models: Optional[Sequence[nn.Module]] = None,
        projectors: Optional[Sequence[nn.Module]] = None,
        pcf_step: bool = False,
    ):
        values, masks = batch
        models = self.models if models is None else models
        L_nll = torch.tensor(0.0, device=self.dev)
        latents, device_masks, bpds = [], [], []
        observed_views = 0
        for value, mask, view, model in zip(values, masks, self.views, models):
            x = self._prepare(value, view)
            mask = mask.to(device=self.dev, dtype=torch.bool)
            device_masks.append(mask)
            logp, flat = model(x)
            if mask.any():
                dimensions = float(x[0].numel())
                bpd = (-logp[mask] / (math.log(2.0) * dimensions)).mean()
                L_nll = L_nll + bpd
                observed_views += 1
                bpds.append(float(bpd.detach().cpu()))
            else:
                bpds.append(float("nan"))
            latents.append(torch.nan_to_num(flat.float()))
        if observed_views == 0:
            raise RuntimeError("Batch contains no observed views.")
        # Preserve the ordinary all-view screening path for complete batches;
        # use pairwise masked alignment only when at least one view is absent.
        alignment_masks = (
            None if all(bool(mask.all().item()) for mask in device_masks) else device_masks
        )
        align_mgr = self.align_mgr
        if projectors is not None and projectors is not self.projectors:
            align_mgr = LatentAlignmentLossManager(self.args, projectors, self.dev)
        loss, align, _, _ = align_mgr.compute(
            latents, L_nll, iteration, self.s_nll, self.s_align,
            masks=alignment_masks,
        )
        self._last_pcf = None
        self._last_pcf_by_view = [float("nan")] * len(self.views)
        if pcf_step:
            args = self.args
            ramp_val = pcf_ramp(iteration, args)
            pcf_weighted = torch.zeros((), device=self.dev, dtype=torch.float32)
            pcf_unweighted_sum = 0.0
            for vi, (value, mask, view, model) in enumerate(
                zip(values, masks, self.views, models)
            ):
                alpha_v = self.view_pcf_alphas[vi]
                if alpha_v <= 0.0:
                    continue
                x = self._prepare(value, view)[mask.to(device=self.dev, dtype=torch.bool)]
                if int(args.pcf_samples) > 0:
                    x = x[: int(args.pcf_samples)]
                if len(x) == 0:
                    continue
                dims_v = self.view_pcf_dims[vi]
                # Float32 pass outside autocast; levels only apply to multiscale (image) flows.
                with torch.autocast(device_type=self.dev.type, enabled=False):
                    pen_v = pcf_penalty_bpd(
                        self._flow(model), x.detach().float(), dims_v,
                        int(x[0].numel()),
                        num_levels=0 if view.kind in ("tabular", "signal1d")
                        else int(args.pcf_levels_per_step),
                    )
                pcf_weighted = pcf_weighted + alpha_v * pen_v
                pen_scalar = float(pen_v.detach())
                self._last_pcf_by_view[vi] = pen_scalar
                pcf_unweighted_sum += pen_scalar
            # Lazy regularization: every pcf_every iterations, weight multiplied by pcf_every.
            loss = loss + self.pcf_every * ramp_val * pcf_weighted
            self._last_pcf = pcf_unweighted_sum
        return loss, align, bpds

    def _sync_bad(self, bad: bool) -> bool:
        if not self.is_ddp:
            return bad
        flag = torch.tensor(int(bad), device=self.dev)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        return bool(flag.item())

    def _sync_kendall_gradients(self) -> None:
        if not self.is_ddp:
            return
        for parameter in (self.s_nll, self.s_align):
            if parameter is not None and parameter.grad is not None:
                dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
                parameter.grad.div_(self.world_size)

    @torch.no_grad()
    def _init_or_update_ema(self) -> None:
        if not self.args.ema:
            return
        sources = [self._unwrap(m) for m in self.models]
        projector_sources = (
            [self._unwrap(p) for p in self.projectors]
            if self.projectors is not None else []
        )
        if self.ema_models is None:
            self.ema_models = nn.ModuleList([
                copy.deepcopy(m).eval().requires_grad_(False) for m in sources
            ])
            if projector_sources:
                self.ema_projectors = nn.ModuleList([
                    copy.deepcopy(p).eval().requires_grad_(False)
                    for p in projector_sources
                ])
            return
        decay = float(self.args.ema_decay)
        for target, source in zip(self.ema_models, sources):
            for p_target, p_source in zip(target.parameters(), source.parameters()):
                p_target.lerp_(p_source.detach(), 1.0 - decay)
            for b_target, b_source in zip(target.buffers(), source.buffers()):
                b_target.copy_(b_source)
        if self.ema_projectors is not None:
            for target, source in zip(self.ema_projectors, projector_sources):
                for p_target, p_source in zip(target.parameters(), source.parameters()):
                    p_target.lerp_(p_source.detach(), 1.0 - decay)
                for b_target, b_source in zip(target.buffers(), source.buffers()):
                    b_target.copy_(b_source)

    def _recover_after_anomaly(self, iteration: int, reason: str) -> None:
        self.anomaly_streak += 1
        # Back-off is a persistent scale (never raises an LR below min_lr, e.g. during warm-up) that
        # the warm-up/decay scheduler re-applies at every step instead of erasing it.
        backed_off_lr = self.lrc.backoff(self.args.nan_lr_backoff)
        pre_backoff_scale = self.lrc.backoff_scale
        if self.rank == 0:
            tqdm.write(
                f"[anomaly] iter={iteration}: {reason}; update rejected, "
                f"streak={self.anomaly_streak}, lr={self.opt.param_groups[0]['lr']:.3g}"
            )
        if self.anomaly_streak >= self.args.anomaly_reload_after and self.state_path.exists():
            self._load_checkpoint(self.state_path, load_iteration=False)
            # Loading restores the checkpoint optimizer LR; retain the safety
            # backoff that triggered this recovery.
            self.lrc.after_reload(pre_backoff_scale, backed_off_lr)
            self.anomaly_streak = 0
            if self.rank == 0:
                tqdm.write("[anomaly] restored the last validated checkpoint")

    def train(self) -> None:
        iterator = iter(self.train_loader)
        epoch = 0
        smooth_alpha = float(self.args.smooth_alpha)
        ema_loss_disp: Optional[float] = None
        ema_align_disp: Optional[float] = None
        pbar = tqdm(
            range(self.start_iter, self.args.max_iter + 1), desc="train-hybrid",
            disable=self.rank != 0,
            # Show the absolute/global iteration after resuming rather than
            # numbering only the work remaining in this invocation.
            initial=max(0, self.start_iter - 1),
            total=self.args.max_iter,
        )
        for iteration in pbar:
            self.opt.zero_grad(set_to_none=True)
            loss_sum = align_sum = pcf_sum = 0.0
            pcf_step = self.pcf_on and iteration % self.pcf_every == 0 and pcf_started(iteration, self.args)
            pcf_view_sum = np.zeros(len(self.views), dtype=np.float64)
            pcf_view_count = np.zeros(len(self.views), dtype=np.int64)
            bpd_sum = np.zeros(len(self.views), dtype=np.float64)
            bpd_count = np.zeros(len(self.views), dtype=np.int64)
            bad = False
            for _micro in range(self.args.accum_steps):
                try:
                    batch = next(iterator)
                except StopIteration:
                    epoch += 1
                    if self.train_sampler is not None:
                        self.train_sampler.set_epoch(epoch)
                    iterator = iter(self.train_loader)
                    batch = next(iterator)
                try:
                    with torch.amp.autocast(
                        device_type=self.dev.type,
                        dtype=self.amp_dtype,
                        enabled=self.amp_enabled,
                    ):
                        loss, align, bpds = self._batch_loss(batch, iteration, pcf_step=pcf_step)
                        scaled_loss = loss / self.args.accum_steps
                    if self._sync_bad(not bool(torch.isfinite(loss).item())):
                        bad = True
                        break
                    self.scaler.scale(scaled_loss).backward()
                    loss_sum += float(loss.detach())
                    align_sum += float(align.detach())
                    if self._last_pcf is not None:
                        pcf_sum += self._last_pcf
                        for vi, pval in enumerate(self._last_pcf_by_view):
                            if math.isfinite(pval):
                                pcf_view_sum[vi] += pval
                                pcf_view_count[vi] += 1
                    for vi, bpd in enumerate(bpds):
                        if math.isfinite(bpd):
                            bpd_sum[vi] += bpd
                            bpd_count[vi] += 1
                except (FloatingPointError, RuntimeError) as error:
                    if "out of memory" in str(error).lower() and self.dev.type == "cuda":
                        torch.cuda.empty_cache()
                    if self._sync_bad(True):
                        bad = True
                    if self.rank == 0:
                        tqdm.write(f"[anomaly] forward/backward error: {error}")
                    break

            if bad:
                self.opt.zero_grad(set_to_none=True)
                self._recover_after_anomaly(iteration, "non-finite loss or failed batch")
                continue
            self.scaler.unscale_(self.opt)
            self._sync_kendall_gradients()
            params = [p for group in self.opt.param_groups for p in group["params"]]
            grad_norm = torch.nn.utils.clip_grad_norm_(params, self.args.grad_clip)
            bad_grad = not bool(torch.isfinite(grad_norm).item())
            if self.args.exploding_grad_norm > 0:
                bad_grad = bad_grad or float(grad_norm) > self.args.exploding_grad_norm
            if self._sync_bad(bad_grad):
                self.opt.zero_grad(set_to_none=True)
                self._recover_after_anomaly(iteration, f"gradient norm={float(grad_norm):.4g}")
                continue
            parameter_snapshot = [p.detach().clone() for p in params]
            optimizer_snapshot = {
                parameter: {
                    key: (value.clone() if torch.is_tensor(value) else copy.deepcopy(value))
                    for key, value in self.opt.state[parameter].items()
                }
                for parameter in params if parameter in self.opt.state
            }
            self.scaler.step(self.opt)
            self.scaler.update()
            bad_params = any(
                not bool(torch.isfinite(p).all().item()) for p in params
            )
            update_norm = math.sqrt(sum(
                float(torch.sum((p.detach() - old) ** 2).item())
                for p, old in zip(params, parameter_snapshot)
            ))
            bad_update = bad_params or (
                self.args.max_update_norm > 0
                and (not math.isfinite(update_norm) or update_norm > self.args.max_update_norm)
            )
            if self._sync_bad(bad_update):
                with torch.no_grad():
                    for parameter, old in zip(params, parameter_snapshot):
                        parameter.copy_(old)
                    for parameter, state in optimizer_snapshot.items():
                        for key, old in state.items():
                            if torch.is_tensor(old):
                                self.opt.state[parameter][key].copy_(old)
                            else:
                                self.opt.state[parameter][key] = old
                self._recover_after_anomaly(
                    iteration,
                    "non-finite parameter after step" if bad_params
                    else f"parameter update norm={update_norm:.4g}",
                )
                continue
            self.anomaly_streak = 0
            self._init_or_update_ema()
            self.lrc.step(iteration)
            with self.global_step.get_lock():
                self.global_step.value = iteration

            denom = float(self.args.accum_steps)
            mean_loss, mean_align = loss_sum / denom, align_sum / denom
            bpds = [
                float(bpd_sum[i] / bpd_count[i]) if bpd_count[i] else float("nan")
                for i in range(len(self.views))
            ]
            sum_bpd = sum(x for x in bpds if math.isfinite(x))
            lr = self.opt.param_groups[0]["lr"]
            val_loss = float("nan")
            do_eval = iteration % self.args.eval_interval == 0 or iteration == self.args.max_iter
            if do_eval:
                val_loss = self.validate(iteration)
                self.lrc.plateau_step(val_loss)
            if self.rank == 0:
                if smooth_alpha > 0:
                    ema_loss_disp = (
                        mean_loss if ema_loss_disp is None
                        else (1.0 - smooth_alpha) * ema_loss_disp + smooth_alpha * mean_loss
                    )
                    ema_align_disp = (
                        mean_align if ema_align_disp is None
                        else (1.0 - smooth_alpha) * ema_align_disp + smooth_alpha * mean_align
                    )
                    disp_loss, disp_align = ema_loss_disp, ema_align_disp
                else:
                    disp_loss, disp_align = mean_loss, mean_align
                pbar.set_postfix(loss=f"{disp_loss:.4f}", align=f"{disp_align:.4f}")
                row = [
                    iteration, mean_loss, mean_align, sum_bpd, val_loss, lr,
                    *bpds, *self.last_val_bpds, float(grad_norm),
                ]
                if self.pcf_on:
                    base_alpha = (
                        float(self.args.pcf_alpha)
                        if float(self.args.pcf_alpha) > 0.0
                        else max(self.view_pcf_alphas)
                    )
                    pcf_weight = base_alpha * pcf_ramp(iteration, self.args)
                    # penalty (bits/dim, summed over active views) on the iterations where it is computed
                    pcf_value = pcf_sum / denom if pcf_step else float("nan")
                    pcf_views = [
                        float(pcf_view_sum[i] / pcf_view_count[i])
                        if pcf_step and pcf_view_count[i]
                        else float("nan")
                        for i in range(len(self.views))
                    ]
                    row += [pcf_value, pcf_weight, *pcf_views]
                    if pcf_step:
                        pbar.set_postfix(loss=f"{disp_loss:.4f}", align=f"{disp_align:.4f}",
                                         pcf=f"{pcf_value:.4f}")
                with open(self.metrics_path, "a") as stream:
                    stream.write(",".join(f"{x:.8g}" for x in row) + "\n")
                if do_eval:
                    self.save_checkpoint(iteration)
                    self._save_previews(iteration)
                    _save_hybrid_metric_plots(self.metrics_path, self.run_dir)
            if do_eval and self.is_ddp:
                dist.barrier()
            gc.collect()
        if self.rank == 0:
            self.export()
        if self.is_ddp:
            dist.barrier()
            dist.destroy_process_group()

    @torch.no_grad()
    def validate(self, iteration: int) -> float:
        models = self.ema_models if self.ema_models is not None else self.models
        projectors = (
            self.ema_projectors
            if self.ema_projectors is not None else self.projectors
        )
        for model in models:
            model.eval()
        acc_dtype = torch.float32 if self.dev.type == "mps" else torch.float64
        total = torch.zeros(2 + 2 * len(self.views), device=self.dev, dtype=acc_dtype)
        for batch_index, batch in enumerate(self.val_loader):
            with torch.amp.autocast(
                device_type=self.dev.type, dtype=self.amp_dtype,
                enabled=self.amp_enabled,
            ):
                loss, _, bpds = self._batch_loss(
                    batch, iteration, models=models, projectors=projectors
                )
            if torch.isfinite(loss):
                total[0] += loss.to(acc_dtype)
                total[1] += 1
            for vi, bpd in enumerate(bpds):
                if math.isfinite(bpd):
                    total[2 + 2 * vi] += bpd
                    total[3 + 2 * vi] += 1
            if batch_index + 1 >= self.args.val_batches:
                break
        if self.is_ddp:
            dist.all_reduce(total, op=dist.ReduceOp.SUM)
        for model in self.models:
            model.train()
        value = float((total[0] / total[1]).item()) if total[1] else float("nan")
        self.last_val_bpds = [
            float((total[2 + 2 * vi] / total[3 + 2 * vi]).item())
            if total[3 + 2 * vi] else float("nan")
            for vi in range(len(self.views))
        ]
        if self.rank == 0:
            details = ", ".join(
                f"{view.name}={bpd:.4g}"
                for view, bpd in zip(self.views, self.last_val_bpds)
            )
            tqdm.write(
                f"[val] iter={iteration} loss={value:.6g} "
                f"({'EMA' if self.ema_models else 'base'}; {details})"
            )
        return value

    def _checkpoint_blob(self, iteration: int) -> Dict[str, Any]:
        return {
            "iter": iteration + 1,
            "models": [self._unwrap(model).state_dict() for model in self.models],
            "ema_models": (
                [model.state_dict() for model in self.ema_models]
                if self.ema_models is not None else None
            ),
            "projectors": (
                [self._unwrap(p).state_dict() for p in self.projectors]
                if self.projectors is not None else None
            ),
            "ema_projectors": (
                [p.state_dict() for p in self.ema_projectors]
                if self.ema_projectors is not None else None
            ),
            "optimizer": self.opt.state_dict(),
            "warmup": self.warm.state_dict() if self.warm is not None else None,
            "plateau": self.plateau.state_dict(),
            "lr_coord": self.lrc.state_dict(),
            "scaler": self.scaler.state_dict(),
            "normalizers": {k: v.state_dict() for k, v in self.normalizers.items()},
            "views": [view.__dict__ for view in self.views],
            "augmentation_groups": self.augmentation_groups,
            "config": {**vars(self.args), "s_cap_wired_to_conv": True},
            "kendall": {
                "s_nll": None if self.s_nll is None else float(self.s_nll.detach().cpu()),
                "s_align": None if self.s_align is None else float(self.s_align.detach().cpu()),
            },
        }

    def save_checkpoint(self, iteration: int) -> None:
        blob = self._checkpoint_blob(iteration)
        torch.save(blob, self.state_path)
        milestone = self.run_dir / f"training_state_it{iteration:06d}.pt"
        torch.save(blob, milestone)
        self.cleanup_checkpoints()
        free_gb = shutil.disk_usage(self.run_dir).free / 2**30
        if free_gb < self.args.disk_warning_gb:
            tqdm.write(f"[disk warning] only {free_gb:.1f} GiB free in {self.run_dir}")

    def cleanup_checkpoints(self) -> None:
        files = sorted(self.run_dir.glob("training_state_it*.pt"))
        keep = set(files[-self.args.keep_last :]) if self.args.keep_last else set()
        for path in files:
            try:
                iteration = int(path.stem.rsplit("it", 1)[1])
            except (ValueError, IndexError):
                keep.add(path)
                continue
            if self.args.keep_every > 0 and iteration % self.args.keep_every == 0:
                keep.add(path)
        for path in files:
            if path not in keep:
                path.unlink()

    def _reconcile_config_with_checkpoint(self, resume_path: Path) -> None:
        """Compare the current --config views/architecture against a checkpoint.

        Without --use-ckpt-config, a resumed run whose --config drifted from
        the one used to produce the checkpoint (different shape, K, hidden
        width, base distribution, ...) would previously proceed silently and
        either crash deep inside `load_state_dict` with a confusing shape
        error, or -- if shapes happened to coincide -- load weights onto the
        wrong architecture without any warning. This fails fast instead, with
        --use-ckpt-config as the explicit opt-in to adopt the checkpoint's
        architecture (mirroring BaseLAMNrTrainer's --use-ckpt-config).
        """
        blob_cpu = torch.load(resume_path, map_location="cpu", weights_only=False)
        ckpt_views = blob_cpu.get("views")
        ckpt_cfg = blob_cpu.get("config", {})
        if not ckpt_views:
            return

        current_by_name = {v.name: v for v in self.views}
        view_mismatches: List[Tuple[str, str, Any, Any]] = []
        for raw in ckpt_views:
            name = raw.get("name")
            current = current_by_name.get(name)
            if current is None:
                view_mismatches.append((name, "<view>", "absent from --config", "present in checkpoint"))
                continue
            for field_name in ("kind", "shape", "channels", "columns", "model"):
                current_value = getattr(current, field_name)
                ckpt_value = raw.get(field_name)
                if field_name == "model":
                    # Non-architectural regularizer keys may be changed on resume
                    # (e.g. enabling or retuning PCF when fine-tuning an isotropic checkpoint).
                    ignored_keys = {"pcf", "pcf_alpha", "pcf_dims"}
                    # Export-only diagnostics may also tighten parameter-free numerical guards.
                    if self.args.export_only:
                        ignored_keys |= {"shift_cap", "gen_clamp"}
                    current_value = {
                        k: v for k, v in current_value.items()
                        if k not in ignored_keys
                    }
                    ckpt_value = {
                        k: v for k, v in (ckpt_value or {}).items()
                        if k not in ignored_keys
                    }
                if current_value != ckpt_value:
                    view_mismatches.append((name, field_name, current_value, ckpt_value))

        global_arch_keys = [
            "image_L", "image_K", "image_hidden", "image_base", "grad_checkpoint",
            "scale_cap", "tabular_K", "tabular_hidden", "tabular_base",
        ]
        arg_mismatches = [
            k for k in global_arch_keys
            if k in ckpt_cfg and getattr(self.args, k, None) != ckpt_cfg[k]
        ]

        if not view_mismatches and not arg_mismatches:
            return

        if self.args.use_ckpt_config:
            if view_mismatches:
                self.views = [HybridViewSpec.from_dict(raw) for raw in ckpt_views]
            for k in arg_mismatches:
                setattr(self.args, k, ckpt_cfg[k])
            if self.rank == 0:
                tqdm.write(
                    f"[resume] --use-ckpt-config: adopted the checkpoint's architecture "
                    f"({len(view_mismatches)} view field(s), {len(arg_mismatches)} "
                    f"global arg(s) overridden from {resume_path})."
                )
        else:
            details = "; ".join(
                f"view {name!r} field {field!r}: --config={current!r} vs checkpoint={ckpt!r}"
                for name, field, current, ckpt in view_mismatches
            )
            if arg_mismatches:
                arg_details = "; ".join(
                    f"{k}: --config={getattr(self.args, k)!r} vs checkpoint={ckpt_cfg[k]!r}"
                    for k in arg_mismatches
                )
                details = f"{details}; {arg_details}" if details else arg_details
            raise ValueError(
                "Resume architecture mismatch between --config and the checkpoint "
                f"at {resume_path}: {details}. Fix --config to match the checkpoint, "
                "or pass --use-ckpt-config to adopt the checkpoint's architecture."
            )

    def _load_checkpoint(self, path: Path, load_iteration: bool = True) -> int:
        blob = torch.load(path, map_location=self.dev, weights_only=False)
        for model, state in zip(self.models, blob["models"]):
            self._unwrap(model).load_state_dict(state)
        if self.projectors is not None and blob.get("projectors") is not None:
            for projector, state in zip(self.projectors, blob["projectors"]):
                self._unwrap(projector).load_state_dict(state)
        self.opt.load_state_dict(blob["optimizer"])
        if self.warm is not None and blob.get("warmup") is not None:
            self.warm.load_state_dict(blob["warmup"])
        if blob.get("plateau") is not None:
            self.plateau.load_state_dict(blob["plateau"])
        if blob.get("lr_coord") is not None:
            self.lrc.load_state_dict(blob["lr_coord"])
        else:  # checkpoint written before the coordinator existed
            self.lrc.resync()
        # A disabled GradScaler serializes to an empty dict.  Passing that
        # empty state back to load_state_dict raises, even though there is no
        # scaling state to restore (for example, a float32 checkpoint loaded
        # by an export-only diagnostic run).
        scaler_state = blob.get("scaler")
        if scaler_state:
            self.scaler.load_state_dict(scaler_state)
        if self.args.ema and blob.get("ema_models") is not None:
            self.ema_models = nn.ModuleList([
                copy.deepcopy(self._unwrap(m)).eval().requires_grad_(False)
                for m in self.models
            ])
            for model, state in zip(self.ema_models, blob["ema_models"]):
                model.load_state_dict(state)
            if self.projectors is not None and blob.get("ema_projectors") is not None:
                self.ema_projectors = nn.ModuleList([
                    copy.deepcopy(self._unwrap(p)).eval().requires_grad_(False)
                    for p in self.projectors
                ])
                for projector, state in zip(self.ema_projectors, blob["ema_projectors"]):
                    projector.load_state_dict(state)
        for name, state in blob.get("normalizers", {}).items():
            if name in self.normalizers:
                self.normalizers[name].load_state_dict(state)
        kendall = blob.get("kendall", {})
        if self.s_nll is not None and kendall.get("s_nll") is not None:
            self.s_nll.data.fill_(float(kendall["s_nll"]))
        if self.s_align is not None and kendall.get("s_align") is not None:
            self.s_align.data.fill_(float(kendall["s_align"]))
        return int(blob.get("iter", 1)) if load_iteration else self.start_iter

    def _reconstruct(self, model: nn.Module, x: torch.Tensor, view: HybridViewSpec):
        flow = self._flow(model)
        if view.kind == "tabular":
            z, _ = _inverse_with_guard(flow, x)
        else:
            z, _ = flow.inverse_and_log_det(x)
        reconstructed, _ = flow.forward_and_log_det(z)
        return z, reconstructed

    @staticmethod
    def _display_slice(tensor: torch.Tensor, mode: str = "clamp") -> np.ndarray:
        array = tensor.detach().float().cpu().numpy()
        if array.ndim == 4:  # C,H,W,D
            array = array[0, :, :, array.shape[-1] // 2]
        elif array.ndim == 3:  # C,H,W
            array = array[0]
        array = np.nan_to_num(array)

        def _minmax(a: np.ndarray) -> np.ndarray:
            lo, hi = float(a.min()), float(a.max())
            return np.clip((a - lo) / max(hi - lo, 1e-6), 0.0, 1.0)

        def _pclamp(a: np.ndarray) -> np.ndarray:
            lo, hi = np.percentile(a, [1, 99])
            return np.clip((a - lo) / max(hi - lo, 1e-6), 0.0, 1.0)

        # "clamp" (default) preserves the previous reconstruction-preview
        # behavior exactly. "to01"/"both" mirror --sample-grid-norm from the
        # 2D/3D trainers and are used for the *generated-samples* grid only.
        if mode == "to01":
            return _minmax(array)
        if mode == "both":
            return _minmax(_pclamp(array))
        return _pclamp(array)

    @staticmethod
    def _write_grid(images: Sequence[np.ndarray], path: Path, columns: int = 4) -> None:
        from PIL import Image, ImageDraw

        if not images:
            return
        tiles = [Image.fromarray((image * 255).astype(np.uint8), mode="L") for image in images]
        width, height = max(x.width for x in tiles), max(x.height for x in tiles)
        rows = math.ceil(len(tiles) / columns)
        canvas = Image.new("L", (columns * width, rows * height), color=0)
        draw = ImageDraw.Draw(canvas)
        for index, tile in enumerate(tiles):
            canvas.paste(tile, ((index % columns) * width, (index // columns) * height))
        path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(path)

    @torch.no_grad()
    def _save_previews(self, iteration: int) -> None:
        if self.args.preview_interval <= 0 or iteration % self.args.preview_interval:
            return
        models = self.ema_models if self.ema_models is not None else self.models
        try:
            batch = next(iter(self.val_loader))
        except StopIteration:
            return
        values, masks = batch
        preview_dir = self.run_dir / "previews"
        for value, mask, view, model in zip(values, masks, self.views, models):
            if view.kind == "tabular":
                continue
            x = self._prepare(value, view)
            present = mask.to(self.dev).bool()
            if not present.any():
                continue
            x = x[present][: self.args.preview_samples]
            z, recon = self._reconstruct(model, x, view)
            finite = torch.isfinite(recon)
            safe_recon = torch.nan_to_num(recon.float())
            error = (safe_recon - x.float()).abs()
            latent_levels = z if isinstance(z, (list, tuple)) else [z]
            latent_abs_max = max(
                float(torch.nan_to_num(level.detach().float()).abs().max().cpu())
                for level in latent_levels
            )
            tqdm.write(
                f"[recon] iter={iteration} view={view.name} "
                f"mae={float(error.mean().cpu()):.6g} "
                f"rmse={float(error.square().mean().sqrt().cpu()):.6g} "
                f"max={float(error.max().cpu()):.6g} "
                f"finite={float(finite.float().mean().cpu()):.6f} "
                f"x_range=[{float(x.min().cpu()):.6g},{float(x.max().cpu()):.6g}] "
                f"recon_range=[{float(safe_recon.min().cpu()):.6g},"
                f"{float(safe_recon.max().cpu()):.6g}] "
                f"latent_abs_max={latent_abs_max:.6g}"
            )
            panels = []
            for original, restored in zip(x, recon):
                panels.extend([self._display_slice(original), self._display_slice(restored)])
            self._write_grid(
                panels, preview_dir / f"{view.name}_recon_it{iteration:06d}.png",
                columns=2,
            )
            if self.args.sample_mode == "model":
                flow = self._flow(model)
                # Chunk generative sampling instead of drawing all
                # preview_samples in one shot, to bound the peak memory of
                # deep Glow flows at full resolution (mirrors
                # BaseLAMNrTrainer's --sample-chunk-size / _save_samples_grid).
                chunk_size = max(1, int(self.args.sample_chunk_size))
                remaining = int(self.args.preview_samples)
                sampled_chunks: List[torch.Tensor] = []
                while remaining > 0:
                    k = min(chunk_size, remaining)
                    chunk = flow.sample(k, temperature=self.args.sample_temp)
                    chunk = chunk[0] if isinstance(chunk, (tuple, list)) else chunk
                    sampled_chunks.append(chunk.detach().cpu())
                    remaining -= k
                    if self.dev.type == "cuda":
                        torch.cuda.empty_cache()
                sampled = torch.cat(sampled_chunks, dim=0)
                self._write_grid(
                    [
                        self._display_slice(item, mode=self.args.sample_grid_norm)
                        for item in sampled
                    ],
                    preview_dir / f"{view.name}_samples_it{iteration:06d}.png",
                    columns=self.args.preview_columns,
                )

    @torch.no_grad()
    def export(self) -> None:
        if not (self.args.save_z or self.args.save_whitened or self.args.save_recon):
            return
        models = self.ema_models if self.ema_models is not None else self.models
        dataset = HybridManifestDataset(
            self.full_frame, self.views, self.normalizers,
            augmentation_groups=self.augmentation_groups, do_augmentation=False,
        )
        loader = DataLoader(
            dataset, batch_size=self.args.batch_size, shuffle=False,
            num_workers=self.args.num_workers, collate_fn=hybrid_collate,
        )
        export_dir = self.run_dir / "export"
        export_dir.mkdir(parents=True, exist_ok=True)
        tabular = {
            view.name: {"z": [], "whitened": [], "recon": [], "row": []}
            for view in self.views if view.kind == "tabular"
        }
        image_records: Dict[str, List[Dict[str, Any]]] = {
            view.name: [] for view in self.views if view.kind != "tabular"
        }
        offset = 0
        for values, masks in loader:
            batch_size = len(masks[0])
            for value, mask, view, model in zip(values, masks, self.views, models):
                present_cpu = mask.bool()
                present = present_cpu.to(self.dev)
                if not present.any():
                    continue
                rows = np.flatnonzero(present_cpu.numpy()) + offset
                x = self._prepare(value, view)[present]
                z, recon = self._reconstruct(model, x, view)
                if view.kind == "tabular":
                    record = tabular[view.name]
                    record["row"].extend(rows.tolist())
                    if self.args.save_z:
                        record["z"].append(z.detach().float().cpu().numpy())
                    if self.args.save_whitened:
                        record["whitened"].append(
                            _extract_whitened(self._flow(model), z).detach().float().cpu().numpy()
                        )
                    if self.args.save_recon:
                        record["recon"].append(
                            self.normalizers[view.name].inverse_transform(
                                recon.detach().float().cpu()
                            ).numpy()
                        )
                elif self.args.save_recon:
                    view_dir = export_dir / view.name / "reconstructions"
                    view_dir.mkdir(parents=True, exist_ok=True)
                    remaining = max(0, self.args.export_max_samples - len(image_records[view.name]))
                    recon_cpu = recon.detach().float().cpu()
                    if view.name in self.normalizers:
                        # Export signals / normalized images in original units.
                        recon_cpu = torch.stack([
                            self.normalizers[view.name].inverse_transform(item)
                            for item in recon_cpu
                        ]) if len(recon_cpu) else recon_cpu
                    for row, image in list(zip(rows, recon_cpu))[:remaining]:
                        output = view_dir / f"row_{int(row):06d}.npy"
                        np.save(output, image.numpy())
                        image_records[view.name].append({"row": int(row), "path": str(output)})
            offset += batch_size
        for view in (v for v in self.views if v.kind == "tabular"):
            record = tabular[view.name]
            ids = pd.DataFrame({"row": record["row"]})
            if self.args.save_z and record["z"]:
                array = np.concatenate(record["z"])
                ids.join(pd.DataFrame(array, columns=[f"z{i}" for i in range(array.shape[1])])).to_csv(
                    export_dir / f"{view.name}_latents.csv", index=False
                )
            if self.args.save_whitened and record["whitened"]:
                array = np.concatenate(record["whitened"])
                ids.join(pd.DataFrame(array, columns=[f"epsilon{i}" for i in range(array.shape[1])])).to_csv(
                    export_dir / f"{view.name}_whitened.csv", index=False
                )
            if self.args.save_recon and record["recon"]:
                array = np.concatenate(record["recon"])
                ids.join(pd.DataFrame(array, columns=view.columns)).to_csv(
                    export_dir / f"{view.name}_reconstructions.csv", index=False
                )
        for name, records in image_records.items():
            if records:
                pd.DataFrame(records).to_csv(export_dir / f"{name}_reconstructions.csv", index=False)
        print(f"[export] wrote EMA-aware outputs to {export_dir}")


def _build_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser("Hybrid tabular/2D/3D LAMNr trainer")
    parser.add_argument(
        "--manifest", default="",
        help="Row-aligned CSV. If omitted, build it from each view's glob/CSV config.",
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--out-dir", default="runs_hybrid")
    parser.add_argument("--subject-column", default="")
    parser.add_argument("--devices", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--split-seed", type=int, default=None,
        help="Random seed for the internal train/val manifest split "
             "(defaults to --seed). Keep fixed across training-seed replicates "
             "or when resuming a checkpoint with a new --seed.",
    )
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True,
        help="cuDNN deterministic kernels (default). --no-deterministic enables cuDNN autotuning (faster, not bit-reproducible).")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--train-samples", type=int, default=0,
        help="Virtual epoch length; 0 uses the physical training-set length.")
    parser.add_argument("--val-samples", type=int, default=0,
        help="Virtual validation length; 0 uses the physical validation-set length.")
    parser.add_argument("--max-iter", type=int, default=10000)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--val-batches", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--warmup-iters", type=int, default=200)
    parser.add_argument("--lr-decay-gamma", type=float, default=1.0)
    parser.add_argument("--lr-decay-steps", type=int, default=0)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument(
        "--exploding-grad-norm", type=float, default=0.0,
        help=(
            "Optional pre-clipping gradient-norm rejection threshold; 0 disables it. "
            "Finite gradients are still clipped by --grad-clip."
        ),
    )
    parser.add_argument("--max-update-norm", type=float, default=1e3)
    parser.add_argument("--accum-steps", type=int, default=1)
    parser.add_argument(
        "--ddp-find-unused", action=argparse.BooleanOptionalAction, default=False,
        help="Enable DDP's unused-parameter graph traversal only for conditional models.",
    )
    parser.add_argument("--precision", default="mixed", choices=["float", "mixed"])
    parser.add_argument("--amp-dtype", default="fp16", choices=["fp16", "bf16"])
    parser.add_argument("--ema", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--plateau-factor", type=float, default=0.5)
    parser.add_argument("--plateau-patience", type=int, default=4)
    parser.add_argument("--plateau-threshold", type=float, default=1e-4)
    parser.add_argument("--plateau-cooldown", type=int, default=0)
    parser.add_argument("--min-lr", type=float, default=1e-7)
    parser.add_argument("--nan-lr-backoff", type=float, default=0.5)
    parser.add_argument("--lr-recover-after", type=int, default=0,
                        help="After this many consecutive accepted iterations the anomaly LR back-off "
                             "recovers by --lr-recover-factor (0 = back-off is permanent).")
    parser.add_argument("--lr-recover-factor", type=float, default=1.05)
    parser.add_argument("--anomaly-reload-after", type=int, default=5)
    parser.add_argument("--resume", default="")
    parser.add_argument("--auto-resume", action="store_true")
    parser.add_argument("--use-ckpt-config", action="store_true",
        help="On resume, adopt the checkpoint's view/architecture config "
             "instead of failing on a mismatch with the current --config.")
    parser.add_argument("--extra-iters", type=int, default=0,
        help="After resuming, run this many additional iterations past the "
             "checkpoint's iteration instead of stopping at --max-iter.")
    parser.add_argument("--subject-limit", type=int, default=0,
        help="Debug: cap the number of subjects/rows loaded from the "
             "manifest to this many; 0 disables the cap.")
    parser.add_argument("--detect-anomaly", action="store_true",
        help="Enable torch.autograd.set_detect_anomaly(True) to pinpoint the "
             "exact forward op behind a NaN/Inf gradient. Substantially slower.")
    parser.add_argument("--smooth-alpha", type=float, default=0.1,
        help="EMA smoothing factor for the loss/align values shown in the "
             "progress bar; does not affect the raw values logged to metrics.csv.")
    parser.add_argument("--image-noise-std", type=float, default=0.05)
    parser.add_argument("--tabular-noise-std", type=float, default=0.0)
    parser.add_argument("--disable-augmentation", action="store_true",
        help="Disable all training-data augmentation. Validation is always clean.")
    parser.add_argument("--augmentation-transform-type",
        default="affineAndDeformation",
        choices=["translation", "rigid", "scaleShear", "affine",
                 "deformation", "affineAndDeformation"])
    parser.add_argument("--augmentation-sd-affine", type=float, default=0.05)
    parser.add_argument("--augmentation-sd-deformation", type=float, default=10.0)
    parser.add_argument("--augmentation-noise-model", default="additivegaussian",
        choices=["additivegaussian", "saltandpepper", "shot", "speckle"])
    parser.add_argument("--augmentation-sd-bias-field", type=float, default=1e-8)
    parser.add_argument("--augmentation-sd-histogram-warping", type=float, default=0.025)
    parser.add_argument("--horizontal-flip-probability", type=float, default=0.0)
    parser.add_argument("--aug-schedules", default=(
        "noise_std:cos:0.05->0.00@150k,"
        "sd_affine:linear:0.05->0.00@80k,"
        "sd_deformation:cos:0.20->0.00@100k,"
        "sd_simulated_bias_field:cos:1.00->0.00@120k,"
        "sd_histogram_warping:exp:0.05->0.00@120k"
    ))
    parser.add_argument("--disable-aug-anneal", action="store_true")

    parser.add_argument("--image-L", type=int, default=3)
    parser.add_argument("--image-K", type=int, default=16)
    parser.add_argument("--image-hidden", type=int, default=128)
    parser.add_argument("--image-base", default="glow", choices=["glow", "diag"])
    parser.add_argument("--grad-checkpoint", default="auto", choices=["auto", "on", "off"])
    parser.add_argument("--scale-cap", type=float, default=3.0)
    parser.add_argument("--tabular-K", type=int, default=32)
    parser.add_argument("--tabular-hidden", type=int, default=None)
    parser.add_argument("--tabular-base", default="GaussianPCA",
                        choices=["DiagGaussian", "GaussianPCA"],
                        help="Matches the standalone tabular trainer's default "
                             "(GaussianPCA). Override per view via the config's "
                             '"model": {"base_distribution": ...}.')

    parser.add_argument("--align", default="vicreg",
        choices=["none", "infonce", "barlow", "vicreg", "hsic", "pearson", "mse"])
    parser.add_argument("--align-weight", type=float, default=0.05)
    parser.add_argument("--align-warmup", type=int, default=200)
    add_pcf_args(parser, axis=False)
    parser.add_argument("--proj-dim", type=int, default=64)
    parser.add_argument("--proj-hidden", type=int, default=128)
    parser.add_argument("--alignment-latents", default="all-pooled",
        choices=["all-pooled", "all-flat"])
    parser.add_argument("--alignment-pool-size", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--barlow-lambda", type=float, default=5e-3)
    parser.add_argument("--weighting", default="fixed", choices=["fixed", "kendall"])
    parser.add_argument("--init-logvar-nll", type=float, default=0.0,
        help="Initial value of the learnable NLL log-variance under --weighting kendall.")
    parser.add_argument("--init-logvar-align", type=float, default=0.0,
        help="Initial value of the learnable alignment log-variance under --weighting kendall.")
    parser.add_argument("--vicreg-inv", type=float, default=25.0)
    parser.add_argument("--vicreg-cov", type=float, default=1.0)
    parser.add_argument("--vicreg-var", type=float, nargs="+", default=[25.0])
    parser.add_argument("--vicreg-gamma", type=float, nargs="+", default=[1.0])
    parser.add_argument("--hsic-sigma", type=float, default=0.0)
    parser.add_argument("--screen", default="none", choices=["none", "cca", "hsic"])
    parser.add_argument("--screen-warmup", type=int, default=500)
    parser.add_argument("--screen-refresh", type=int, default=0)
    parser.add_argument("--screen-frac", type=float, default=0.5)
    parser.add_argument("--cca-ridge", type=float, default=1e-3)
    parser.add_argument("--prefilter-frac", type=float, default=0.5)
    parser.add_argument("--preview-interval", type=int, default=500)
    parser.add_argument("--preview-samples", type=int, default=8)
    parser.add_argument("--preview-columns", type=int, default=4,
        help="Number of columns in generated-sample preview grids.")
    parser.add_argument("--sample-mode", default="model", choices=["off", "model"])
    parser.add_argument("--sample-temp", type=float, default=1.0)
    parser.add_argument("--sample-grid-norm", default="to01",
        choices=["to01", "clamp", "both"],
        help="Display normalization for the generated-samples preview grid "
             "(reconstruction previews always use percentile clamping).")
    parser.add_argument("--sample-chunk-size", type=int, default=20,
        help="Max number of samples generated per flow.sample() call during "
             "preview grids, to bound the peak memory of generative sampling.")
    parser.add_argument("--keep-last", type=int, default=3)
    parser.add_argument("--keep-every", type=int, default=5000)
    parser.add_argument("--disk-warning-gb", type=float, default=10.0)
    parser.add_argument("--save-z", action="store_true")
    parser.add_argument("--save-whitened", action="store_true")
    parser.add_argument("--save-recon", action="store_true")
    parser.add_argument("--export-max-samples", type=int, default=100)
    parser.add_argument("--export-only", action="store_true",
        help="Load --resume/--auto-resume and run reconstruction/latent export only.")
    parser.add_argument("--diagnose-invertibility", action="store_true",
        help="Build/load the configured models, print image round-trip metrics, "
             "write reconstruction previews at iteration 0, and exit without training.")
    args = parser.parse_args(argv)
    if args.accum_steps < 1:
        parser.error("--accum-steps must be >= 1")
    if args.preview_samples < 1 or args.preview_columns < 1:
        parser.error("--preview-samples and --preview-columns must be >= 1")
    if args.keep_last < 0 or args.keep_every < 0:
        parser.error("checkpoint retention values must be non-negative")
    return args


def main(argv: Optional[Sequence[str]] = None) -> None:
    trainer = HybridLAMNrTrainer()
    args = _build_args(argv)
    trainer.setup(args)
    if args.diagnose_invertibility:
        trainer._save_previews(0)
        if trainer.is_ddp:
            dist.barrier()
            dist.destroy_process_group()
    elif args.export_only:
        if not (args.resume or args.auto_resume):
            raise ValueError("--export-only requires --resume or --auto-resume.")
        trainer.export()
        trainer._save_previews(max(0, trainer.start_iter - 1))
    else:
        trainer.train()


if __name__ == "__main__":
    main()
