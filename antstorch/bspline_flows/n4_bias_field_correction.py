"""Tensor-only N4-style bias-field correction.

This implementation follows ITK N4's log-domain histogram sharpening and
single-level scattered-data B-spline update. Metadata is ITK x-y-z order;
image tensors are ``(N, C, H, W)`` or ``(N, C, D, H, W)``. Bias fields are
scalar and dimensionless in log-intensity space.
"""

import contextlib
import warnings
from math import ceil, log as math_log, log2, pi as math_pi, sqrt as math_sqrt
from time import perf_counter
from typing import Optional, Union

import torch
from torch import Tensor, nn

from .._aot import get_aot_op
from .bspline_domain import ImageDomain, mesh_size_for_spline_distance
from .bspline_scattered_data import _get_separable_smoother
from .bspline_synthesis import (
    _MAX_SEPARABLE_LATTICE,
    _bspline_fit_context,
    _bspline_fit_geometry,
    _bspline_fit_solve,
    refine_bspline_coefficients,
    synthesize_bspline_velocity,
)

# Default physical B-spline knot spacing (ANTs' "spline distance") applied
# when ``spline_param`` is not given, per the user's explicit instruction
# (2026-08-26): 200 mm, matching real ANTs' own N4BiasFieldCorrection
# default. Replaces the previous literal 4-control-point mesh
# (``(4,) * dimension``, this package's own prior placeholder default, not
# an ANTs value) -- see project doc §23.
DEFAULT_N4_SPLINE_DISTANCE_MM = 200.0


def _synchronize_device(device: torch.device) -> None:
    """Synchronize accelerator work for accurate verbose timings."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _expand_like_image(value: Optional[Tensor], image: Tensor, name: str, default: float) -> Tensor:
    if value is None:
        return image.new_full((image.shape[0], 1) + image.shape[2:], default).expand_as(image)
    if value.device != image.device:
        raise ValueError(f"{name} and image must be on the same device")
    value = value.to(dtype=image.dtype)
    if value.ndim == image.ndim - 1:
        value = value.unsqueeze(1)
    if value.ndim != image.ndim or value.shape[0] != image.shape[0] or value.shape[2:] != image.shape[2:]:
        raise ValueError(f"{name} must match the image batch and spatial shape")
    if value.shape[1] not in (1, image.shape[1]):
        raise ValueError(f"{name} must have one channel or match the image channels")
    return value.expand_as(image)


def _masked_extrema(
    value: Tensor,
    included: Tensor,
    *,
    nonempty: Optional[Tensor] = None,
    pos_inf: Optional[Tensor] = None,
    neg_inf: Optional[Tensor] = None,
):
    axes = tuple(range(2, value.ndim))
    if pos_inf is None:
        pos_inf = value.new_tensor(float("inf"))
    if neg_inf is None:
        neg_inf = value.new_tensor(float("-inf"))
    minimum = torch.where(included, value, pos_inf).amin(axes, keepdim=True)
    maximum = torch.where(included, value, neg_inf).amax(axes, keepdim=True)
    if nonempty is None:
        nonempty = included.any(dim=axes, keepdim=True)
    zero = value.new_zeros(())
    minimum = torch.where(nonempty, minimum, zero)
    maximum = torch.where(nonempty, maximum, zero)
    return minimum, maximum


def _histogram_sharpen(
    log_image: Tensor,
    included: Tensor,
    *,
    number_of_histogram_bins: int,
    wiener_filter_noise: float,
    bias_field_fwhm: float,
    eps: float,
    stable_accumulation: bool,
    precomputed: Optional[dict] = None,
) -> Tensor:
    """PyTorch translation of ITK N4 ``SharpenImage``."""
    bins = number_of_histogram_bins
    if precomputed is not None:
        minimum, maximum = _masked_extrema(
            log_image,
            included,
            nonempty=precomputed["nonempty"],
            pos_inf=precomputed["pos_inf"],
            neg_inf=precomputed["neg_inf"],
        )
    else:
        minimum, maximum = _masked_extrema(log_image, included)
    histogram_range = maximum - minimum
    slope = (histogram_range / float(bins - 1)).clamp_min(eps)
    flat_shape = (log_image.shape[0] * log_image.shape[1], -1)

    grad_active = torch.is_grad_enabled() and log_image.requires_grad
    if precomputed is not None and not grad_active:
        aot_acc = precomputed["aot_acc"]
        aot_lkp = precomputed["aot_lkp"]
    else:
        aot_acc = (
            get_aot_op(log_image.device, "n4_histogram_accumulate")
            if (not grad_active and log_image.dtype == torch.float32 and bins <= 512)
            else None
        )
        aot_lkp = get_aot_op(log_image.device, "n4_histogram_lookup") if aot_acc is not None else None
    use_aot_hist = aot_acc is not None and aot_lkp is not None

    if use_aot_hist:
        bc_shape = (log_image.shape[0], log_image.shape[1]) + (1,) * (log_image.ndim - 2)
        if precomputed is not None and precomputed.get("included_u8") is not None:
            included_u8 = precomputed["included_u8"]
        else:
            included_u8 = included.expand_as(log_image).to(torch.uint8).contiguous()
        min_1d = minimum.expand(bc_shape).reshape(flat_shape[0]).contiguous()
        slope_1d = slope.expand(bc_shape).reshape(flat_shape[0]).contiguous()
        range_1d = histogram_range.expand(bc_shape).reshape(flat_shape[0]).contiguous()
        histogram = aot_acc(log_image, included_u8, min_1d, slope_1d, int(bins))
        lower = None
        upper = None
        fraction = None
    else:
        continuous = ((log_image - minimum) / slope).clamp(0.0, float(bins - 1))
        lower = torch.floor(continuous).to(torch.long)
        fraction = continuous - lower.to(continuous.dtype)
        upper = (lower + 1).clamp_max(bins - 1)
        valid_weight = (
            precomputed["selected"]
            if (precomputed is not None and precomputed.get("selected") is not None)
            else included.to(log_image.dtype)
        )

        histogram = log_image.new_zeros((flat_shape[0], bins))
        flat_lower = lower.reshape(flat_shape)
        flat_upper = upper.reshape(flat_shape)
        flat_fraction = fraction.reshape(flat_shape)
        flat_valid = valid_weight.reshape(flat_shape)
        if stable_accumulation:
            # MPS scatter reductions use unordered atomics. A chunked categorical
            # reduction costs more arithmetic but is repeatable and numerically
            # much closer to the ordered CPU implementation.
            bin_axis = (
                precomputed["bin_axis"]
                if (precomputed is not None and precomputed.get("bin_axis") is not None)
                else torch.arange(bins, device=log_image.device)
            )
            sample_chunk = max(1, 8_000_000 // bins)
            for begin in range(0, flat_lower.shape[1], sample_chunk):
                end = min(begin + sample_chunk, flat_lower.shape[1])
                lower_assignment = (flat_lower[:, begin:end, None] == bin_axis).to(log_image.dtype)
                upper_assignment = (flat_upper[:, begin:end, None] == bin_axis).to(log_image.dtype)
                fraction_chunk = flat_fraction[:, begin:end, None]
                valid_chunk = flat_valid[:, begin:end, None]
                histogram = histogram + (
                    ((1.0 - fraction_chunk) * lower_assignment + fraction_chunk * upper_assignment)
                    * valid_chunk
                ).sum(dim=1)
        else:
            histogram.scatter_add_(1, flat_lower, ((1.0 - flat_fraction) * flat_valid))
            histogram.scatter_add_(1, flat_upper, (flat_fraction * flat_valid))

    if precomputed is not None:
        padded_size = precomputed["padded_size"]
        offset = precomputed["offset"]
        frequency_index_offset = precomputed["frequency_index_offset"]
        distance_sq = precomputed["distance_sq"]
    else:
        padded_size = 2 ** (ceil(log2(bins)) + 1)
        offset = (padded_size - bins) // 2
        frequency_index = torch.arange(padded_size, dtype=log_image.dtype, device=log_image.device)
        frequency_index_offset = frequency_index[None] - offset
        distance_sq = torch.minimum(frequency_index, padded_size - frequency_index)[None].square()

    padded = log_image.new_zeros((flat_shape[0], padded_size))
    padded[:, offset : offset + bins] = histogram

    # PyTorch's MPS backend allocates torch.fft.{rfft,irfft}'s internal work
    # buffer with shape [] and resizes it in place on first use; that
    # resize itself is what triggers this UserWarning (see the "Triggered
    # internally at .../Resize.cpp" note), not anything this function
    # passes. Only MPS emits it, so avoid catch_warnings overhead on CPU/CUDA.
    warn_ctx = warnings.catch_warnings() if log_image.device.type == "mps" else contextlib.nullcontext()
    with warn_ctx:
        if log_image.device.type == "mps":
            warnings.filterwarnings(
                "ignore",
                message=r".*was resized since it had shape.*",
                category=UserWarning,
            )
        histogram_fft = torch.fft.rfft(padded)

        flat_slope = slope.reshape(flat_shape[0], 1)
        scaled_fwhm = (bias_field_fwhm / flat_slope).clamp_min(eps)
        exponent = (4.0 * math_log(2.0)) / scaled_fwhm.square()
        scale = (2.0 * math_sqrt(math_log(2.0) / math_pi)) / scaled_fwhm
        gaussian = scale * torch.exp(-distance_sq * exponent)
        gaussian_fft = torch.fft.rfft(gaussian)
        wiener = gaussian_fft.conj() / (gaussian_fft.abs().square() + wiener_filter_noise)
        deconvolved = torch.fft.irfft(histogram_fft * wiener.real, n=padded_size).clamp_min(0.0)

        bin_coordinates = minimum.reshape(flat_shape[0], 1) + frequency_index_offset * flat_slope
        numerator = torch.fft.irfft(torch.fft.rfft(bin_coordinates * deconvolved) * gaussian_fft, n=padded_size)
        denominator = torch.fft.irfft(torch.fft.rfft(deconvolved) * gaussian_fft, n=padded_size)
    mapping = torch.where(denominator.abs() > eps, numerator / denominator, torch.zeros_like(numerator))
    mapping = mapping[:, offset : offset + bins]

    if use_aot_hist:
        return aot_lkp(
            log_image,
            included_u8,
            min_1d,
            slope_1d,
            range_1d,
            mapping.contiguous(),
            int(bins),
            float(eps),
        )

    assert lower is not None and upper is not None and fraction is not None
    map_lower = mapping.gather(1, lower.reshape(flat_shape))
    map_upper = mapping.gather(1, upper.reshape(flat_shape))
    sharpened = map_lower + (map_upper - map_lower) * fraction.reshape(flat_shape)
    sharpened = sharpened.reshape_as(log_image)
    sharpened = torch.where(histogram_range <= eps, log_image, sharpened)
    return torch.where(included, sharpened, torch.zeros_like(sharpened))


def _shrink_slices(spatial_shape, shrink_factor: int):
    spatial_slices = []
    for dense_size in spatial_shape:
        shrunk_size = dense_size // shrink_factor
        center_offset = int(0.5 * (dense_size - 1 - shrink_factor * (shrunk_size - 1)) + 0.5)
        spatial_slices.append(
            slice(center_offset, center_offset + shrunk_size * shrink_factor, shrink_factor)
        )
    return tuple(spatial_slices)


def _shrunk_domain(domain: ImageDomain, shrink_factor: int) -> ImageDomain:
    """Geometry of the once-shrunk image, mirroring ``itk::ShrinkImageFilter``.

    Spacing scales by ``shrink_factor``, size floors to fit, and the shrunk
    grid's physical center is kept aligned with the full grid's physical
    center -- see ``itkShrinkImageFilter::GenerateOutputInformation``.

    This matters beyond metadata fidelity. ``synthesize_bspline_velocity``
    parametrizes a coefficient lattice purely from a domain's sample count:
    a domain's first and last samples are assumed to span the lattice's full
    parametric range (index 0 -> u=0, index size-1 -> u=spans). The B-spline
    scattered-data fit uses that same convention with the *shrunk* sample
    count. Running the whole iterative loop -- histogram sharpening, fit,
    and the per-iteration dense update via ``synthesize_bspline_velocity``
    -- against this one shrunk domain keeps that index-to-parametric mapping
    identical for fitting and synthesis. Previously the fit geometry used
    the shrunk sample count while the per-iteration dense update was
    synthesized over the *full-resolution* domain's sample count: two
    different mappings of the same physical mesh, increasingly mismatched at
    finer mesh levels. That was A root cause of divergence at N4's default
    4-level/50-iteration setting -- but NOT the only one. Measured directly
    against ANTsPy (see ``tools/benchmarks/compare_n4_bias_field_correction.py``),
    normalized log-bias MAE still grows with the number of fitting levels
    even after this fix, holding total iteration count roughly fixed
    (0.041 at 1 level -> 0.060 at 2 -> 0.105 at 3 -> 0.136 at 4, on ``r16``).
    A control experiment -- fitting directly at the finest level's control
    point count in a single level/pass, instead of ramping up through the
    coarser levels first -- gives a *smaller* MAE (0.039) than the 4-level
    ramp (0.136), at the same final resolution. So besides fine meshes
    being inherently more sensitive to small cross-implementation numeric
    differences (which alone explains part of the growth), the coarse-to-
    fine multi-level progression itself appears to add further drift beyond
    what fitting the fine mesh directly would produce. This is not yet
    isolated to a specific line of code -- see the project notes for
    2026-08-18 for the measurements above; a claim in an earlier revision
    of this docstring that lattice refinement was "mathematically
    unnecessary for correctness" was premature and is retracted pending
    that investigation.
    """
    shrunk_size = tuple(size // shrink_factor for size in domain.size)
    if any(size < 2 for size in shrunk_size):
        raise ValueError(
            "shrink_factor is too large for this image: a shrunk spatial "
            f"dimension has fewer than 2 samples {shrunk_size}; use a "
            "smaller shrink_factor."
        )
    shrunk_spacing = tuple(s * shrink_factor for s in domain.spacing)
    local_offset = tuple(
        domain.spacing[i] * (domain.size[i] - 1) / 2.0 - shrunk_spacing[i] * (shrunk_size[i] - 1) / 2.0
        for i in range(domain.dimension)
    )
    origin = tuple(
        domain.origin[i] + sum(domain.direction[i][j] * local_offset[j] for j in range(domain.dimension))
        for i in range(domain.dimension)
    )
    return ImageDomain(size=shrunk_size, spacing=shrunk_spacing, origin=origin, direction=domain.direction)


def _initial_lattice_size(domain: ImageDomain, spline_param) -> tuple:
    if spline_param is None:
        # Default: a physical spline distance of DEFAULT_N4_SPLINE_DISTANCE_MM
        # (200 mm, real ANTs' own N4BiasFieldCorrection default), not a
        # literal small mesh -- see the module-level constant's docstring.
        return tuple(size + 3 for size in mesh_size_for_spline_distance(domain, DEFAULT_N4_SPLINE_DISTANCE_MM))
    if isinstance(spline_param, (int, float)):
        # A scalar is a physical spline distance (knot spacing), matching
        # ANTs' own dispatch (a single value -> CalculateMeshSizeForSpecified
        # KnotSpacing / N4's array.size()==1 branch) -- see
        # mesh_size_for_spline_distance's docstring for the exact formula
        # and its provenance. mesh_size_for_spline_distance itself raises for
        # a non-positive value.
        return tuple(size + 3 for size in mesh_size_for_spline_distance(domain, float(spline_param)))
    values = tuple(spline_param)
    if len(values) == 1:
        return _initial_lattice_size(domain, float(values[0]))
    if len(values) != domain.dimension or any(float(value) < 1 for value in values):
        raise ValueError("vector spline_param must contain one positive mesh size per dimension")
    return tuple(int(value) + 3 for value in values)


def n4_bias_field_correction_tensor(
    image: Tensor,
    domain: Optional[ImageDomain] = None,
    mask: Optional[Tensor] = None,
    *,
    rescale_intensities: bool = False,
    shrink_factor: int = 4,
    convergence: dict = None,
    spline_param=None,
    return_bias_field: bool = False,
    weight_mask: Optional[Tensor] = None,
    number_of_histogram_bins: int = 200,
    wiener_filter_noise: float = 0.01,
    bias_field_fwhm: float = 0.15,
    eps: float = 1e-6,
    stable_accumulation: Optional[bool] = None,
    verbose: bool = False,
) -> Tensor:
    """Differentiable N4-style correction for batched 2-D/3-D scalar images.

    The call mirrors the principal ANTsPy options. Each channel is corrected
    independently. ``spline_param`` follows ANTs: a scalar is physical spline
    distance; a vector is the mesh size in ITK x-y-z order. Unlike the ANTs
    executable, scalar spacing does not pad the image domain. When
    ``spline_param`` is left as ``None`` (the default), a physical spline
    distance of ``DEFAULT_N4_SPLINE_DISTANCE_MM`` (200 mm) is used,
    matching real ANTs' own ``N4BiasFieldCorrection`` default.
    Set ``verbose=True`` to report the convergence measurement at every
    fitting iteration.
    """
    if image.ndim not in (4, 5) or not image.is_floating_point():
        raise ValueError("image must be a floating (N,C,H,W) or (N,C,D,H,W) tensor")
    dimension = image.ndim - 2
    domain = domain or ImageDomain(tuple(reversed(image.shape[2:])))
    if domain.dimension != dimension or tuple(image.shape[2:]) != domain.torch_size:
        raise ValueError("image shape does not match domain")
    if not isinstance(shrink_factor, int) or shrink_factor < 1:
        raise ValueError("shrink_factor must be a positive integer")
    if number_of_histogram_bins < 2:
        raise ValueError("number_of_histogram_bins must be at least 2")
    convergence = convergence or {"iters": [50, 50, 50, 50], "tol": 1e-7}
    iterations = tuple(int(value) for value in convergence["iters"])
    tolerance = float(convergence.get("tol", 1e-7))

    mask_value = _expand_like_image(mask, image, "mask", 1.0)
    confidence_raw = _expand_like_image(weight_mask, image, "weight_mask", 1.0)
    if stable_accumulation is None:
        stable_accumulation = image.device.type == "mps"

    # Shrink once, up front -- mirroring the real ANTs/ITK pipeline
    # (N4BiasFieldCorrection.cxx runs a single itk::ShrinkImageFilter pass
    # on the image, mask, and confidence weights, then hands the *shrunk*
    # image to N4BiasFieldCorrectionImageFilter; the filter itself contains
    # no shrink logic and never sees the full-resolution image). Every
    # iteration below -- histogram sharpening, the B-spline fit, and the
    # per-iteration dense update -- runs entirely on these small,
    # self-contained shrunk-resolution tensors and ``shrunk_domain``. Full
    # resolution is reconstructed exactly once, at the very end, from the
    # accumulated coefficient lattice -- exactly where the ANTs driver does
    # it (via a single BSplineControlPointImageFilter after
    # ``correcter->Update()`` returns).
    # Slice to shrunk resolution BEFORE .log() and fit-weight materialization
    # so full-resolution intermediates are never allocated.
    fit_slices = (slice(None), slice(None)) + _shrink_slices(image.shape[2:], shrink_factor)
    shrunk_domain = _shrunk_domain(domain, shrink_factor)
    shrunk_image = image[fit_slices]
    shrunk_mask = mask_value[fit_slices]
    shrunk_confidence = confidence_raw[fit_slices].clamp_min(0.0)
    included = (shrunk_mask != 0) & (shrunk_confidence > 0)
    selected = included.to(image.dtype).contiguous()
    fit_weights = (selected * shrunk_confidence).contiguous()
    # ITK's N4 filter takes the logarithm only for strictly positive
    # intensities; zero and negative pixels retain their original values.
    # In particular, mapping a zero-valued background to log(eps) would add
    # a large artificial mode to the histogram when that background is
    # included by the mask.
    log_input = torch.where(
        shrunk_image > 0, shrunk_image.clamp_min(eps).log(), shrunk_image
    ).contiguous()

    log_bias = torch.zeros_like(log_input)
    lattice_itk = _initial_lattice_size(domain, spline_param)

    # Hoist loop-invariant tensors and spectral tables out of the iterative loop.
    spatial_axes = tuple(range(2, image.ndim))
    batch_channels = image.shape[0] * image.shape[1]
    weight_flat = fit_weights.reshape(batch_channels, -1)
    count = selected.sum(dim=spatial_axes, keepdim=True).clamp_min(2.0)
    inv_count = 1.0 / count
    inv_count_m1 = 1.0 / (count - 1.0)
    nonempty = included.any(dim=spatial_axes, keepdim=True)
    padded_size = 2 ** (ceil(log2(number_of_histogram_bins)) + 1)
    offset = (padded_size - number_of_histogram_bins) // 2
    frequency_index = torch.arange(padded_size, dtype=image.dtype, device=image.device)
    grad_active = torch.is_grad_enabled() and image.requires_grad
    aot_acc = (
        get_aot_op(image.device, "n4_histogram_accumulate")
        if (not grad_active and image.dtype == torch.float32 and number_of_histogram_bins <= 512)
        else None
    )
    aot_lkp = get_aot_op(image.device, "n4_histogram_lookup") if aot_acc is not None else None
    hist_precomputed = {
        "nonempty": nonempty,
        "pos_inf": log_input.new_tensor(float("inf")),
        "neg_inf": log_input.new_tensor(float("-inf")),
        "selected": selected,
        "included_u8": (
            included.expand_as(log_input).to(torch.uint8).contiguous()
            if (aot_acc is not None and aot_lkp is not None)
            else None
        ),
        "bin_axis": (
            torch.arange(number_of_histogram_bins, device=image.device)
            if (stable_accumulation and (aot_acc is None or aot_lkp is None))
            else None
        ),
        "aot_acc": aot_acc,
        "aot_lkp": aot_lkp,
        "padded_size": padded_size,
        "offset": offset,
        "frequency_index_offset": frequency_index[None] - offset,
        "distance_sq": torch.minimum(frequency_index, padded_size - frequency_index)[None].square(),
    }

    # Running log-bias coefficient lattice at the shrunk resolution --
    # ITK's ``m_LogBiasFieldControlPointLattice``. Accumulating fitted
    # coefficients here (gated by ``active``, exactly mirroring the dense
    # ``active * update`` accumulation below) is, by linearity of B-spline
    # synthesis, mathematically identical at every step to reconstructing
    # from this lattice instead of tracking ``log_bias`` directly -- so it
    # costs nothing extra during iteration, and gives the final
    # full-resolution reconstruction step an exact coefficient lattice to
    # evaluate, refined across levels exactly as ITK refines its own.
    accumulated_coefficients = torch.zeros(
        (image.shape[0], image.shape[1]) + tuple(reversed(lattice_itk)),
        dtype=image.dtype,
        device=image.device,
    )

    for level, maximum_iterations in enumerate(iterations):
        next_lattice_itk = (
            lattice_itk
            if level == 0
            else tuple(2 * value - 3 for value in lattice_itk)
        )
        if verbose:
            accumulation_mode = "stable" if stable_accumulation else "fast"
            print(
                f"ANTsTorch N4 preparing level {level + 1}/{len(iterations)}: "
                f"lattice={next_lattice_itk}, accumulation={accumulation_mode}",
                flush=True,
            )
            _synchronize_device(image.device)
            preparation_start = perf_counter()
        if level > 0:
            accumulated_coefficients = refine_bspline_coefficients(
                accumulated_coefficients
            )
            lattice_itk = next_lattice_itk
        active = torch.ones(
            (image.shape[0], image.shape[1]) + (1,) * dimension,
            dtype=image.dtype,
            device=image.device,
        )
        # Prefer the cached Kronecker-separable smoother (zero atomics, zero
        # GPU->CPU syncs, 3 1-D SGEMMs for omega once per level and 3 1-D SGEMMs
        # per iteration for delta) whenever the shrunk grid and lattice qualify.
        use_separable_fit = (
            all(s >= 2 for s in shrunk_domain.size)
            and max(lattice_itk) <= _MAX_SEPARABLE_LATTICE
        )
        if use_separable_fit:
            smoother = _get_separable_smoother(
                shrunk_domain, lattice_itk, False, eps, image.dtype, image.device
            )
            omega = smoother._contract_cf(fit_weights, smoother.b2_T)
            inv_omega = torch.where(
                omega > eps, 1.0 / omega.clamp_min(eps), torch.zeros_like(omega)
            )
            fit_context = None
        else:
            smoother = None
            inv_omega = None
            geometry = _bspline_fit_geometry(
                shrunk_domain.torch_size, lattice_itk, image.dtype, image.device, eps, separable_only=True
            )
            fit_context = _bspline_fit_context(weight_flat, geometry, stable_accumulation)
        if verbose:
            _synchronize_device(image.device)
            print(
                f"ANTsTorch N4 prepared level {level + 1}/{len(iterations)} "
                f"in {perf_counter() - preparation_start:.3f} s",
                flush=True,
            )
        for iteration in range(maximum_iterations):
            uncorrected = log_input - log_bias
            sharpened = _histogram_sharpen(
                uncorrected,
                included,
                number_of_histogram_bins=number_of_histogram_bins,
                wiener_filter_noise=wiener_filter_noise,
                bias_field_fwhm=bias_field_fwhm,
                eps=eps,
                stable_accumulation=stable_accumulation,
                precomputed=hist_precomputed,
            )
            residual = uncorrected - sharpened
            if use_separable_fit:
                coefficients = smoother._contract_cf(residual * fit_weights, smoother.b3_fit_T) * inv_omega
            else:
                residual_flat = residual.reshape(batch_channels, -1)
                coefficients = _bspline_fit_solve(residual_flat, weight_flat, fit_context, eps).reshape(
                    (image.shape[0], image.shape[1]) + tuple(reversed(lattice_itk))
                )
            update = synthesize_bspline_velocity(coefficients, shrunk_domain)
            step_update = active * update
            log_bias = log_bias + step_update
            difference = torch.exp(step_update)
            mean = (difference * selected).sum(dim=spatial_axes, keepdim=True) * inv_count
            variance = ((difference - mean).square() * selected).sum(
                dim=spatial_axes, keepdim=True
            ) * inv_count_m1
            convergence_measurement = variance.sqrt() / mean.clamp_min(eps)
            if verbose:
                maximum_convergence = float(
                    convergence_measurement.detach().max().cpu()
                )
                print(
                    f"ANTsTorch N4 level {level + 1}/{len(iterations)}, "
                    f"iteration {iteration + 1}/{maximum_iterations}: "
                    f"convergence={maximum_convergence:.6g}"
                )
            accumulated_coefficients = accumulated_coefficients + active * coefficients
            # Tensor gating honors convergence independently for every batch
            # item/channel without a device-to-host synchronization.
            active = active * (convergence_measurement > tolerance).to(image.dtype)
            if (iteration + 1) % 10 == 0 and (iteration + 1) < maximum_iterations:
                if not bool((active > 0).any().item()):
                    break
    full_log_bias = synthesize_bspline_velocity(accumulated_coefficients, domain)
    bias = torch.exp(full_log_bias)
    corrected = image / bias.clamp_min(eps)
    corrected = torch.where(mask_value != 0, corrected, image)
    if rescale_intensities:
        included_full = (mask_value != 0) & (confidence_raw.clamp_min(0.0) > 0)
        original_min, original_max = _masked_extrema(image, included_full)
        corrected_min, corrected_max = _masked_extrema(corrected, included_full)
        corrected = (corrected - corrected_min) * (original_max - original_min) / (
            corrected_max - corrected_min
        ).clamp_min(eps) + original_min
        corrected = torch.where(mask_value != 0, corrected, image)
    return bias if return_bias_field else corrected


class N4BiasFieldCorrection(nn.Module):
    """Module wrapper storing N4 options while accepting image geometry per call."""

    def __init__(self, **kwargs):
        super().__init__()
        self.kwargs = kwargs

    def forward(self, image: Tensor, domain: Optional[ImageDomain] = None, mask: Optional[Tensor] = None, weight_mask: Optional[Tensor] = None) -> Tensor:
        return n4_bias_field_correction_tensor(image, domain, mask, weight_mask=weight_mask, **self.kwargs)
