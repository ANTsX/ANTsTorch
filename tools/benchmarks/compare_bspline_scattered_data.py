#!/usr/bin/env python3
"""Compare ANTs and differentiable ANTsTorch scattered-data B-spline fitting.

Compares ``antstorch.fit_bspline_object_to_scattered_data`` and
``antstorch.fit_bspline_displacement_field`` against their ANTsPy
counterparts (``ants.fit_bspline_object_to_scattered_data`` /
``ants.fit_bspline_displacement_field``), following the same repeated,
synchronized protocol as ``tools/benchmarks/compare_n4_bias_field_correction.py``.

By default, all three comparisons run at realistic 3-D volumetric scales
(128x128x128 domain, 4 fitting levels, float32, vectorized accumulation) so
that GPU acceleration on MPS and CUDA is exercised beyond kernel-launch
overhead:

1. ``fit_bspline_object_to_scattered_data`` on 3-D scalar scattered data
   (1,000,000 off-grid points on a 128x128x128 domain, base mesh 4x4x4; or an
   input ``--image`` pixel/voxel grid when supplied).
2. ``fit_bspline_displacement_field`` from scattered 3-D displacement vectors
   (500,000 off-grid points on a 128x128x128 domain, base mesh 2x2x2).
3. ``fit_bspline_displacement_field`` from a dense 3-D displacement field
   (128x128x128x3 voxels, base mesh 2x2x2; best-effort on ANTsPy builds that
   export the underlying dense-field symbol).

Both ANTsTorch functions return this package's ``(N, C, *reversed(size))``
tensor convention, which reverses every spatial axis relative to ANTsPy/ITK
order while keeping vector components in physical x-y-z order; this script
reorders before computing RMSE, MAE, and Pearson correlation.

Examples
--------
Default 3-D volumetric GPU benchmark (auto-selects CUDA -> MPS -> CPU)::

    ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=2 python tools/benchmarks/compare_bspline_scattered_data.py

Explicitly compare ANTs CPU, ANTsTorch CPU, and ANTsTorch MPS/CUDA::

    ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=2 python tools/benchmarks/compare_bspline_scattered_data.py \
        --device mps --also-torch-cpu --output-prefix ""

CUDA float64 precision audit::

    python tools/benchmarks/compare_bspline_scattered_data.py --device cuda --dtype float64

Legacy 2-D bundled ``r16`` image check::

    python tools/benchmarks/compare_bspline_scattered_data.py --image r16 --mesh-size 4 4
"""

import argparse
import os
from pathlib import Path

import ants
import numpy as np
import torch

import antstorch

from benchmark_timing import measure, write_timings


DEFAULT_SIZES = {
    2: (256, 256),
    3: (128, 128, 128),
}
DEFAULT_SCALAR_POINTS = {
    2: 100_000,
    3: 1_000_000,
}
DEFAULT_DISPLACEMENT_POINTS = {
    2: 50_000,
    3: 500_000,
}
DEFAULT_SCALAR_MESH = {
    2: (4, 4),
    3: (4, 4, 4),
}
DEFAULT_DISPLACEMENT_MESH = {
    2: (2, 2),
    3: (2, 2, 2),
}


def reverse_axes(array: np.ndarray) -> np.ndarray:
    """This package's ``(N, C, *reversed(size))`` convention <-> ANTsPy/ITK's
    direct ``(size_x, size_y[, size_z])`` array order: a full reversal of
    every spatial axis (``.T`` in 2-D; not a literal ``.T`` in 3-D). Only valid
    for a purely spatial (scalar) array -- use ``vector_to_ants_order`` for a
    ``(D, *spatial)`` vector field.
    """
    return np.ascontiguousarray(np.transpose(array, tuple(range(array.ndim - 1, -1, -1))))


def vector_to_ants_order(array: np.ndarray) -> np.ndarray:
    """``(D, *torch_reversed_spatial)`` -> ``(*ants_direct_spatial, D)``:
    reverse only the spatial axes (leave axis 0, the vector component axis,
    in place) then move it to the end, matching
    ``ants.from_numpy(..., has_components=True)``'s array order.
    """
    spatial_axes_reversed = (0,) + tuple(range(array.ndim - 1, 0, -1))
    reordered = np.transpose(array, spatial_axes_reversed)
    return np.ascontiguousarray(np.moveaxis(reordered, 0, -1))


def resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    """Resolve requested working dtype; MPS supports float32 only."""
    if dtype_name == "float64":
        if device.type == "mps":
            print("NOTE: MPS does not support float64; falling back to float32 on MPS.")
            return torch.float32
        return torch.float64
    return torch.float32


def synchronize(device: torch.device) -> None:
    """Wait for asynchronous accelerator work before timing boundaries."""
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def reset_cuda_peak_memory(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    try:
        with torch.cuda.device(device):
            torch.cuda.reset_peak_memory_stats()
        return True
    except (RuntimeError, TypeError):
        return False


def read_cuda_peak_mib(device: torch.device):
    if device.type != "cuda":
        return None
    try:
        with torch.cuda.device(device):
            return torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    except (RuntimeError, TypeError):
        return None


def report(label: str, ants_array: np.ndarray, torch_array: np.ndarray) -> None:
    """Print RMSE/MAE/correlation between an ANTsPy array (direct order)
    and this package's dense output (already reordered to match).
    """
    difference = torch_array - ants_array
    rmse = np.sqrt(np.mean(difference**2))
    mae = np.mean(np.abs(difference))
    correlation = np.corrcoef(ants_array.ravel(), torch_array.ravel())[0, 1]
    print(f"  {label}: RMSE={rmse:.6g}  MAE={mae:.6g}  correlation={correlation:.8f}")


def load_image_or_none(name: str):
    if name is None:
        return None
    path = Path(name)
    if not path.exists() and name in ("r16", "r27", "r62", "r64", "r85"):
        name = ants.get_ants_data(name)
    return ants.image_read(str(name)).clone("double")


def grid_parametric_points(size):
    """Every index of a ``size``-shaped (ITK order) grid, as ``(P, dim)``
    points -- ``indexing="ij"`` keeps flatten order consistent with a
    ``size``-shaped NumPy array's own ``.ravel()`` order.
    """
    axes = [np.arange(s) for s in size]
    mesh = np.meshgrid(*axes, indexing="ij")
    return np.column_stack([m.ravel() for m in mesh]).astype(np.float64)


def evaluate_smooth_scalar(points: np.ndarray, size: tuple[int, ...]) -> np.ndarray:
    """Smooth analytic 2-D/3-D test function evaluated at arbitrary coordinates."""
    scaled = np.empty_like(points, dtype=np.float64)
    for d, s in enumerate(size):
        scaled[:, d] = 2.0 * (points[:, d] / float(max(s - 1, 1))) - 1.0
    values = np.sin(2.0 * scaled[:, 0]) * np.cos(2.0 * scaled[:, 1])
    if points.shape[1] == 3:
        values = values * np.cos(1.5 * scaled[:, 2])
    return values[:, None]


def target_devices(args, primary: torch.device) -> list[torch.device]:
    devices = []
    if args.also_torch_cpu and primary.type != "cpu":
        devices.append(torch.device("cpu"))
    devices.append(primary)
    return devices


def resolve_mesh_size(requested, dimension: int, defaults: dict[int, tuple[int, ...]]) -> list[int]:
    if not requested:
        return list(defaults[dimension])
    if len(requested) == 1:
        return [requested[0]] * dimension
    if len(requested) < dimension:
        raise ValueError(f"--mesh-size expected 1 or {dimension} values for {dimension}-D, got {requested}")
    return list(requested[:dimension])


def resolve_size(requested, dimension: int) -> tuple[int, ...]:
    if not requested:
        return DEFAULT_SIZES[dimension]
    if len(requested) == 1:
        return (requested[0],) * dimension
    if len(requested) < dimension:
        raise ValueError(f"--size expected 1 or {dimension} values for {dimension}-D, got {requested}")
    return tuple(requested[:dimension])


def compare_object_to_scattered_data(args, rng: np.random.Generator, device: torch.device) -> None:
    print("\n=== fit_bspline_object_to_scattered_data (scalar) ===")
    image = load_image_or_none(args.image)
    if image is not None:
        size = tuple(int(v) for v in image.shape)
        dimension = len(size)
        values = image.numpy().astype(np.float64)
        origin = tuple(float(v) for v in image.origin)
        spacing = tuple(float(v) for v in image.spacing)
        scattered_full = values.reshape(-1, 1)
        if args.num_points and args.num_points < scattered_full.shape[0]:
            points = rng.uniform(0.0, np.array(size, dtype=np.float64) - 1.0, size=(args.num_points, dimension))
            indices = np.rint(points).astype(np.int64)
            for d in range(dimension):
                indices[:, d] = np.clip(indices[:, d], 0, size[d] - 1)
            flat_indices = np.ravel_multi_index(indices.T, size)
            scattered_data = scattered_full[flat_indices]
            parametric_data = points
        else:
            scattered_data = scattered_full
            parametric_data = grid_parametric_points(size)
    else:
        dimension = args.dimension
        size = resolve_size(args.size, dimension)
        origin = (0.0,) * dimension
        spacing = (1.0,) * dimension
        point_count = args.num_points if args.num_points is not None else DEFAULT_SCALAR_POINTS[dimension]
        parametric_data = rng.uniform(0.0, np.array(size, dtype=np.float64) - 1.0, size=(point_count, dimension))
        scattered_data = evaluate_smooth_scalar(parametric_data, size)

    weights = rng.uniform(0.5, 1.5, size=scattered_data.shape[0]) if args.random_weights else None
    mesh_size = resolve_mesh_size(args.mesh_size, dimension, DEFAULT_SCALAR_MESH)

    kwargs = dict(
        parametric_domain_origin=list(origin),
        parametric_domain_spacing=list(spacing),
        parametric_domain_size=list(size),
        number_of_fitting_levels=args.number_of_fitting_levels,
        mesh_size=mesh_size,
    )

    def run_ants():
        return ants.fit_bspline_object_to_scattered_data(
            scattered_data, parametric_data, data_weights=weights, **kwargs
        )

    ants_result, ants_seconds = measure(
        "ANTs compare_object_to_scattered_data", run_ants, args.repeats, args.timing_records, None
    )
    ants_array = ants_result.numpy().astype(np.float64)

    print(
        f"  points={scattered_data.shape[0]}, size={size}, mesh_size={mesh_size}, "
        f"levels={kwargs['number_of_fitting_levels']}, stable_accumulation={args.stable_accumulation}"
    )
    print(f"  ANTs runtime (CPU):           {ants_seconds:.3f} s")

    torch_cpu_seconds = None
    last_torch_array = None
    for torch_device in target_devices(args, device):
        dtype = resolve_dtype(args.dtype, torch_device)
        scattered_t = torch.as_tensor(scattered_data, dtype=dtype, device=torch_device)
        parametric_t = torch.as_tensor(parametric_data, dtype=dtype, device=torch_device)
        weights_t = None if weights is None else torch.as_tensor(weights, dtype=dtype, device=torch_device)
        synchronize(torch_device)
        has_cuda_mem = reset_cuda_peak_memory(torch_device)

        def run_antstorch():
            return antstorch.fit_bspline_object_to_scattered_data(
                scattered_t,
                parametric_t,
                data_weights=weights_t,
                device=torch_device,
                dtype=dtype,
                stable_accumulation=args.stable_accumulation,
                **kwargs,
            )

        label = f"ANTsTorch ({torch_device}) compare_object_to_scattered_data"
        torch_dense, torch_seconds = measure(label, run_antstorch, args.repeats, args.timing_records, torch_device)
        peak_mib = read_cuda_peak_mib(torch_device) if has_cuda_mem else None
        torch_array = reverse_axes(torch_dense[0, 0].detach().cpu().numpy().astype(np.float64))
        last_torch_array = torch_array
        if torch_device.type == "cpu":
            torch_cpu_seconds = torch_seconds

        ratio = ants_seconds / torch_seconds if torch_seconds > 0 else float("inf")
        speedup_parts = [f"{ratio:.2f}x vs ANTs CPU"]
        if torch_device.type != "cpu" and torch_cpu_seconds is not None and torch_seconds > 0:
            speedup_parts.append(f"{torch_cpu_seconds / torch_seconds:.2f}x vs ANTsTorch CPU")
        mem_note = f"  peak_CUDA={peak_mib:.1f} MiB" if peak_mib is not None else ""
        print(
            f"  ANTsTorch runtime ({torch_device}, {dtype}): {torch_seconds:.3f} s  "
            f"({', '.join(speedup_parts)}){mem_note}"
        )
        report(f"scattered fit [{torch_device}]", ants_array, torch_array)

    if args.output_prefix and last_torch_array is not None:
        prefix = Path(args.output_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        ants.image_write(ants_result, f"{prefix}_ants_scattered_fit.nii.gz")
        ants.image_write(
            ants.from_numpy(last_torch_array, origin=origin, spacing=spacing),
            f"{prefix}_antstorch_scattered_fit.nii.gz",
        )


def compare_displacement_field_from_points(args, rng: np.random.Generator, device: torch.device) -> None:
    print("\n=== fit_bspline_displacement_field (scattered points) ===")
    dimension = args.dimension
    size = resolve_size(args.size, dimension)
    point_count = args.num_points if args.num_points is not None else DEFAULT_DISPLACEMENT_POINTS[dimension]
    margin = 5.0
    lower = np.full(dimension, margin)
    upper = np.array(size, dtype=np.float64) - 1.0 - margin
    points = rng.uniform(lower, upper, size=(point_count, dimension))
    deltas = rng.normal(scale=3.0, size=(point_count, dimension))
    weights = rng.uniform(0.5, 1.5, size=point_count) if args.random_weights else None

    if args.enforce_stationary_boundary:
        print(
            "  NOTE: --enforce-stationary-boundary is on; boundary voxels receive "
            "high-weight zero observations during the fit."
        )

    mesh_size = resolve_mesh_size(args.mesh_size, dimension, DEFAULT_DISPLACEMENT_MESH)
    kwargs = dict(
        number_of_fitting_levels=args.number_of_fitting_levels,
        mesh_size=mesh_size,
        enforce_stationary_boundary=args.enforce_stationary_boundary,
    )

    def run_ants():
        return ants.fit_bspline_displacement_field(
            displacement_origins=points,
            displacements=deltas,
            displacement_weights=weights,
            origin=[0.0] * dimension,
            spacing=[1.0] * dimension,
            size=list(size),
            direction=np.eye(dimension),
            **kwargs,
        )

    ants_result, ants_seconds = measure(
        "ANTs compare_displacement_field_from_points", run_ants, args.repeats, args.timing_records, None
    )
    ants_array = ants_result.numpy().astype(np.float64)
    domain = antstorch.ImageDomain(size=size, spacing=(1.0,) * dimension, origin=(0.0,) * dimension)

    print(
        f"  points={point_count}, size={size}, mesh_size={mesh_size}, "
        f"levels={kwargs['number_of_fitting_levels']}, stable_accumulation={args.stable_accumulation}"
    )
    print(f"  ANTs runtime (CPU):           {ants_seconds:.3f} s")

    torch_cpu_seconds = None
    last_torch_array = None
    for torch_device in target_devices(args, device):
        dtype = resolve_dtype(args.dtype, torch_device)
        points_t = torch.as_tensor(points, dtype=dtype, device=torch_device)
        deltas_t = torch.as_tensor(deltas, dtype=dtype, device=torch_device)
        weights_t = None if weights is None else torch.as_tensor(weights, dtype=dtype, device=torch_device)
        synchronize(torch_device)
        has_cuda_mem = reset_cuda_peak_memory(torch_device)

        def run_antstorch():
            return antstorch.fit_bspline_displacement_field(
                displacement_origins=points_t,
                displacements=deltas_t,
                displacement_weights=weights_t,
                domain=domain,
                stable_accumulation=args.stable_accumulation,
                **kwargs,
            )

        label = f"ANTsTorch ({torch_device}) compare_displacement_field_from_points"
        torch_dense, torch_seconds = measure(label, run_antstorch, args.repeats, args.timing_records, torch_device)
        peak_mib = read_cuda_peak_mib(torch_device) if has_cuda_mem else None
        torch_array = vector_to_ants_order(torch_dense[0].detach().cpu().numpy().astype(np.float64))
        last_torch_array = torch_array
        if torch_device.type == "cpu":
            torch_cpu_seconds = torch_seconds

        ratio = ants_seconds / torch_seconds if torch_seconds > 0 else float("inf")
        speedup_parts = [f"{ratio:.2f}x vs ANTs CPU"]
        if torch_device.type != "cpu" and torch_cpu_seconds is not None and torch_seconds > 0:
            speedup_parts.append(f"{torch_cpu_seconds / torch_seconds:.2f}x vs ANTsTorch CPU")
        mem_note = f"  peak_CUDA={peak_mib:.1f} MiB" if peak_mib is not None else ""
        print(
            f"  ANTsTorch runtime ({torch_device}, {dtype}): {torch_seconds:.3f} s  "
            f"({', '.join(speedup_parts)}){mem_note}"
        )
        for component in range(dimension):
            report(f"component {component} [{torch_device}]", ants_array[..., component], torch_array[..., component])

    if args.output_prefix and last_torch_array is not None:
        prefix = Path(args.output_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        ants.image_write(ants_result, f"{prefix}_ants_displacement_points.nii.gz")
        ants.image_write(
            ants.from_numpy(last_torch_array, origin=[0.0] * dimension, spacing=[1.0] * dimension, has_components=True),
            f"{prefix}_antstorch_displacement_points.nii.gz",
        )


def compare_displacement_field_from_dense_field(args, rng: np.random.Generator, device: torch.device) -> None:
    print("\n=== fit_bspline_displacement_field (dense field) ===")
    dimension = args.dimension
    size = resolve_size(args.size, dimension)
    field = rng.normal(scale=0.1, size=size + (dimension,))

    mesh_size = resolve_mesh_size(args.mesh_size, dimension, DEFAULT_DISPLACEMENT_MESH)
    kwargs = dict(
        number_of_fitting_levels=args.number_of_fitting_levels,
        mesh_size=mesh_size,
        enforce_stationary_boundary=args.enforce_stationary_boundary,
    )

    try:
        ants_field_image = ants.from_numpy(field, spacing=(1.0,) * dimension, has_components=True)

        def run_ants_dense():
            return ants.fit_bspline_displacement_field(
                displacement_field=ants_field_image,
                origin=[0.0] * dimension,
                spacing=[1.0] * dimension,
                size=list(size),
                direction=np.eye(dimension),
                **kwargs,
            )

        ants_result, ants_seconds = measure(
            "ANTs compare_displacement_field_from_dense_field",
            run_ants_dense,
            args.repeats,
            args.timing_records,
        )
    except (RuntimeError, AttributeError) as error:
        print(f"  SKIPPED: this ANTsPy build could not run the dense-field path ({error}).")
        return
    ants_array = ants_result.numpy().astype(np.float64)

    component_first_reversed = np.ascontiguousarray(
        np.transpose(field, (field.ndim - 1,) + tuple(range(field.ndim - 2, -1, -1)))
    )
    domain = antstorch.ImageDomain(size=size, spacing=(1.0,) * dimension, origin=(0.0,) * dimension)

    print(
        f"  size={size} ({int(np.prod(size))} voxels), mesh_size={mesh_size}, "
        f"levels={kwargs['number_of_fitting_levels']}, stable_accumulation={args.stable_accumulation}"
    )
    print(f"  ANTs runtime (CPU):           {ants_seconds:.3f} s")

    torch_cpu_seconds = None
    for torch_device in target_devices(args, device):
        dtype = resolve_dtype(args.dtype, torch_device)
        field_torch = torch.as_tensor(component_first_reversed, dtype=dtype, device=torch_device).unsqueeze(0)
        synchronize(torch_device)
        has_cuda_mem = reset_cuda_peak_memory(torch_device)

        def run_antstorch():
            return antstorch.fit_bspline_displacement_field(
                displacement_field=field_torch,
                domain=domain,
                stable_accumulation=args.stable_accumulation,
                **kwargs,
            )

        label = f"ANTsTorch ({torch_device}) compare_displacement_field_from_dense_field"
        torch_dense, torch_seconds = measure(label, run_antstorch, args.repeats, args.timing_records, torch_device)
        peak_mib = read_cuda_peak_mib(torch_device) if has_cuda_mem else None
        torch_array = vector_to_ants_order(torch_dense[0].detach().cpu().numpy().astype(np.float64))
        if torch_device.type == "cpu":
            torch_cpu_seconds = torch_seconds

        ratio = ants_seconds / torch_seconds if torch_seconds > 0 else float("inf")
        speedup_parts = [f"{ratio:.2f}x vs ANTs CPU"]
        if torch_device.type != "cpu" and torch_cpu_seconds is not None and torch_seconds > 0:
            speedup_parts.append(f"{torch_cpu_seconds / torch_seconds:.2f}x vs ANTsTorch CPU")
        mem_note = f"  peak_CUDA={peak_mib:.1f} MiB" if peak_mib is not None else ""
        print(
            f"  ANTsTorch runtime ({torch_device}, {dtype}): {torch_seconds:.3f} s  "
            f"({', '.join(speedup_parts)}){mem_note}"
        )
        for component in range(dimension):
            report(f"component {component} [{torch_device}]", ants_array[..., component], torch_array[..., component])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeats", type=int, default=5, help="Timed runs per engine (default: 5; first sample cold).")
    parser.add_argument(
        "--image",
        default=None,
        help="Image path, or a bundled ANTsPy test image name (e.g. r16). Omit for synthetic 3-D/2-D data.",
    )
    parser.add_argument(
        "--dimension",
        type=int,
        default=None,
        choices=(2, 3),
        help="Dimension for synthetic data (default: image dimension if --image is given, else 3).",
    )
    parser.add_argument(
        "--size",
        type=int,
        nargs="+",
        default=None,
        help="Domain size for synthetic data, ITK order (default: 128 128 128 in 3-D, 256 256 in 2-D).",
    )
    parser.add_argument(
        "--num-points",
        type=int,
        default=None,
        help="Scattered point count (default in 3-D: 1,000,000 for scalar, 500,000 for displacement).",
    )
    parser.add_argument(
        "--mesh-size",
        type=int,
        nargs="+",
        default=None,
        help="Base B-spline mesh size, ITK order (default: 4 per axis for scalar, 2 per axis for displacement).",
    )
    parser.add_argument("--number-of-fitting-levels", type=int, default=4)
    parser.add_argument("--random-weights", action="store_true", help="Use random per-point weights instead of uniform.")
    parser.add_argument(
        "--device",
        default=None,
        help="PyTorch device, e.g. cpu, mps or cuda (default: antstorch.get_default_device()).",
    )
    parser.add_argument(
        "--also-torch-cpu",
        action="store_true",
        help="When --device is a GPU, also benchmark ANTsTorch on CPU for direct CPU-vs-GPU comparison.",
    )
    parser.add_argument(
        "--dtype",
        choices=("float32", "float64"),
        default="float32",
        help="Working dtype for ANTsTorch (default: float32; MPS always uses float32).",
    )
    parser.add_argument(
        "--stable-accumulation",
        dest="stable_accumulation",
        action="store_true",
        default=False,
        help="Use deterministic chunked one-hot accumulation instead of vectorized scatter_add_.",
    )
    parser.add_argument(
        "--no-stable-accumulation",
        dest="stable_accumulation",
        action="store_false",
        help="Use vectorized scatter_add_ accumulation (default; much faster on 3-D MPS).",
    )
    parser.add_argument("--enforce-stationary-boundary", dest="enforce_stationary_boundary", action="store_true", default=False)
    parser.add_argument("--no-enforce-stationary-boundary", dest="enforce_stationary_boundary", action="store_false")
    parser.add_argument("--skip-object-to-scattered-data", action="store_true")
    parser.add_argument("--skip-displacement-points", action="store_true")
    parser.add_argument("--skip-displacement-dense-field", action="store_true")
    parser.add_argument(
        "--output-prefix",
        default="bspline_scattered_comparison",
        help="Prefix for written .nii.gz outputs and timings JSON, or '' to skip writing files.",
    )
    parser.add_argument("--seed", type=int, default=1729)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.repeats < 1:
        raise ValueError("--repeats must be at least 1")
    args.timing_records = {}
    device = torch.device(args.device) if args.device else antstorch.get_default_device()
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is not available")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("--device mps was requested, but MPS is not available")
    rng = np.random.default_rng(args.seed)

    if args.dimension is None:
        if args.image is not None:
            image_probe = load_image_or_none(args.image)
            args.dimension = len(image_probe.shape)
        else:
            args.dimension = 3

    itk_threads = os.environ.get("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "default")
    print(
        f"B-spline scattered-data benchmark: device={device}, dtype={args.dtype}, "
        f"repeats={args.repeats}, ITK_threads={itk_threads}, stable_accumulation={args.stable_accumulation}"
    )

    if not args.skip_object_to_scattered_data:
        compare_object_to_scattered_data(args, rng, device)
    if not args.skip_displacement_points:
        compare_displacement_field_from_points(args, rng, device)
    if not args.skip_displacement_dense_field:
        compare_displacement_field_from_dense_field(args, rng, device)

    if args.output_prefix:
        prefix = Path(args.output_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        write_timings(f"{prefix}_timings.json", args.timing_records)


if __name__ == "__main__":
    main()
