"""High-level optimization interface for B-spline SVF registration."""

from math import isfinite
from typing import Dict, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor
from torch.nn import functional as F

from .bspline_domain import ImageDomain, mesh_size_for_spline_distance
from .bspline_synthesis import refine_bspline_coefficients
from .deterministic_registration import DeterministicBSplineRegistration
from .physical_gradient_descent import PhysicalGradientDescent
from antstorch.syn.core.pipeline import relocate_tensors_avoiding_mps_grid_sample_3d
from antstorch.syn.core.smoothing import gaussian_blur_replicate
from .similarity import SIMILARITY_METRICS
from .spatial_transform import affine_displacement_field

# Default physical B-spline knot spacing (ANTs' "spline distance") applied
# when neither ``mesh_size`` nor ``spline_distance`` is given, per the
# user's explicit instruction (2026-08-26): 26 mm for every B-spline
# registration in this package, matching the value real ANTs scripts
# (``antsRegistrationSyN.sh``) use in practice for ``BSplineSyN`` (see
# ``mesh_size_for_spline_distance``'s docstring and project doc §17/§22/§23)
# -- promoted here from a benchmark-harness-only default to the library's
# own default, replacing the previous literal ``mesh_size=1`` (ITK's own,
# too coarse to be useful in practice, per §16/§22).
DEFAULT_BSPLINE_SPLINE_DISTANCE_MM = 26.0


def _axis_values(value, dimension: int, name: str, *, minimum: int) -> tuple:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer or a sequence of integers")
    if isinstance(value, int):
        values = (value,) * dimension
    else:
        try:
            values = tuple(value)
        except TypeError as error:
            raise TypeError(f"{name} must be an integer or a sequence of integers") from error
        if len(values) != dimension:
            raise ValueError(f"{name} must have {dimension} values")
    if any(isinstance(v, bool) or not isinstance(v, int) for v in values):
        raise TypeError(f"{name} values must be integers")
    if any(v < minimum for v in values):
        raise ValueError(f"{name} values must be at least {minimum}")
    return values


def _closed_axes(closed, dimension: int) -> tuple:
    if isinstance(closed, bool):
        return (closed,) * dimension
    values = tuple(bool(value) for value in closed)
    if len(values) != dimension:
        raise ValueError(f"closed must have {dimension} values")
    return values


def _validate_images(
    fixed: Tensor,
    moving: Tensor,
    fixed_domain: ImageDomain,
    moving_domain: ImageDomain,
) -> None:
    if not isinstance(fixed, Tensor) or not isinstance(moving, Tensor):
        raise TypeError("fixed and moving must be torch tensors")
    if fixed.ndim != fixed_domain.dimension + 2 or tuple(fixed.shape[2:]) != fixed_domain.torch_size:
        raise ValueError("fixed tensor shape does not match fixed_domain")
    if moving.ndim != moving_domain.dimension + 2 or tuple(moving.shape[2:]) != moving_domain.torch_size:
        raise ValueError("moving tensor shape does not match moving_domain")
    if fixed.shape[:2] != moving.shape[:2]:
        raise ValueError("fixed and moving must have identical batch and channel sizes")
    if not fixed.is_floating_point() or not moving.is_floating_point():
        raise TypeError("fixed and moving must have floating-point dtypes")
    if fixed.dtype != moving.dtype or fixed.device != moving.device:
        raise ValueError("fixed and moving must have the same dtype and device")


def _level_values(value, levels: int, name: str, cast, minimum) -> tuple:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        values = (cast(value),) * levels
    else:
        try:
            values = tuple(cast(item) for item in value)
        except (TypeError, ValueError) as error:
            raise TypeError(f"{name} must be a scalar or a sequence") from error
        if len(values) != levels:
            raise ValueError(f"{name} must have one value per resolution level")
    if any(not isfinite(item) or item < minimum for item in values):
        raise ValueError(f"{name} values must be finite and at least {minimum}")
    return values


def _pyramid_configuration(shrink_factors, smoothing_sigmas, iterations, learning_rate):
    try:
        factors = tuple(shrink_factors)
    except TypeError as error:
        raise TypeError("shrink_factors must be a sequence of positive integers") from error
    if not factors or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in factors):
        raise ValueError("shrink_factors must contain positive integers")
    if factors[-1] != 1 or any(coarse != 2 * fine for coarse, fine in zip(factors, factors[1:])):
        raise ValueError("shrink_factors must be a dyadic coarse-to-fine sequence ending in 1")
    levels = len(factors)
    sigmas = _level_values(
        tuple(0.0 for _ in factors) if smoothing_sigmas is None else smoothing_sigmas,
        levels,
        "smoothing_sigmas",
        float,
        0.0,
    )
    iteration_inputs = (iterations,) * levels if isinstance(iterations, int) else tuple(iterations)
    if len(iteration_inputs) != levels:
        raise ValueError("iterations must have one value per resolution level")
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in iteration_inputs):
        raise ValueError("iterations values must be non-negative integers")
    level_iterations = iteration_inputs
    level_rates = _level_values(learning_rate, levels, "learning_rate", float, 0.0)
    if any(rate == 0 for rate in level_rates):
        raise ValueError("learning_rate values must be positive")
    return factors, sigmas, level_iterations, level_rates


def _smooth_image(image: Tensor, domain: ImageDomain, sigma: float, units: str = "mm") -> Tensor:
    """Separable Gaussian smoothing of ``image``.

    ``sigma`` is in physical domain units (``units='mm'``, the default) or in
    voxels of ``image`` (``units='vox'``, as ANTs' ``2x1x0vox``; the same
    voxel sigma on every axis whatever the spacing). Separable, via
    :func:`antstorch.syn.core.smoothing.gaussian_blur_replicate` (the dense
    N-D Gaussian up to floating-point rounding).
    """
    if units not in ("mm", "vox"):
        raise ValueError(f"smoothing sigma units must be 'mm' or 'vox', got {units!r}")
    if sigma == 0:
        return image
    if units == "vox":
        sigma_torch = (float(sigma),) * domain.dimension
    else:
        sigma_torch = tuple(reversed(tuple(sigma / spacing for spacing in domain.spacing)))
    return gaussian_blur_replicate(image, sigma_torch)


def _validate_initial_affine(initial_affine, fixed: Tensor, dimension: int) -> Optional[Tuple[Tensor, Tensor]]:
    if initial_affine is None:
        return None
    if not isinstance(initial_affine, tuple) or len(initial_affine) != 2:
        raise TypeError("initial_affine must be a (matrix, translation) tuple")
    matrix, translation = initial_affine
    if not isinstance(matrix, Tensor) or not isinstance(translation, Tensor):
        raise TypeError("initial_affine matrix and translation must be torch tensors")
    if matrix.dtype != fixed.dtype or matrix.device != fixed.device:
        raise ValueError("initial_affine must match the fixed image dtype and device")
    if translation.dtype != fixed.dtype or translation.device != fixed.device:
        raise ValueError("initial_affine must match the fixed image dtype and device")
    batch_size = fixed.shape[0]
    if matrix.ndim == 2:
        if tuple(matrix.shape) != (dimension, dimension):
            raise ValueError(f"initial_affine matrix must have shape ({dimension}, {dimension}) or (N, {dimension}, {dimension})")
        matrix = matrix.unsqueeze(0).expand(batch_size, -1, -1)
    elif matrix.ndim == 3:
        if tuple(matrix.shape) != (batch_size, dimension, dimension):
            raise ValueError(f"initial_affine matrix must have shape ({dimension}, {dimension}) or ({batch_size}, {dimension}, {dimension})")
    else:
        raise ValueError("initial_affine matrix must be 2-D or 3-D")
    if translation.ndim == 1:
        if tuple(translation.shape) != (dimension,):
            raise ValueError(f"initial_affine translation must have shape ({dimension},) or ({batch_size}, {dimension})")
        translation = translation.unsqueeze(0).expand(batch_size, -1)
    elif translation.ndim == 2:
        if tuple(translation.shape) != (batch_size, dimension):
            raise ValueError(f"initial_affine translation must have shape ({dimension},) or ({batch_size}, {dimension})")
    else:
        raise ValueError("initial_affine translation must be 1-D or 2-D")
    return matrix, translation


def _downsample(image: Tensor, domain: ImageDomain, factor: int):
    if factor == 1:
        return image, domain
    size_itk = tuple(max(2, (size - 1) // factor + 1) for size in domain.size)
    spacing = tuple(extent / (size - 1) for extent, size in zip(domain.physical_extent, size_itk))
    reduced_domain = ImageDomain(size_itk, spacing, domain.origin, domain.direction)
    mode = "bilinear" if domain.dimension == 2 else "trilinear"
    reduced = F.interpolate(image, size=reduced_domain.torch_size, mode=mode, align_corners=True)
    return reduced, reduced_domain


def bspline_svf_registration(
    fixed: Tensor,
    moving: Tensor,
    fixed_domain: ImageDomain,
    moving_domain: Optional[ImageDomain] = None,
    *,
    mesh_size: Optional[Union[int, Sequence[int]]] = None,
    spline_distance: Optional[Union[float, Sequence[float]]] = None,
    coefficient_grid_size: Optional[Union[int, Sequence[int]]] = None,
    iterations: Union[int, Sequence[int]] = 100,
    learning_rate: Union[float, Sequence[float]] = 1e-2,
    optimizer: Union[str, PhysicalGradientDescent] = "physical_gradient_descent",
    gradient_step: float = 0.2,
    momentum: float = 0.0,
    gradient_smoothing_sigma: float = 0.0,
    similarity: str = "lncc",
    neighborhood_radius: int = 2,
    num_bins: int = 32,
    coefficient_weight: float = 0.0,
    velocity_weight: float = 0.0,
    bending_weight: float = 0.0,
    squaring_steps: int = 7,
    padding_mode: str = "zeros",
    closed=False,
    stationary_boundary: bool = True,
    convergence_tolerance: Optional[float] = None,
    return_loss_history: bool = True,
    initial_coefficients: Optional[Tensor] = None,
    initial_affine: Optional[Tuple[Tensor, Tensor]] = None,
    shrink_factors: Sequence[int] = (1,),
    smoothing_sigmas: Optional[Union[float, Sequence[float]]] = None,
    verbose: bool = False,
    detach_outputs: bool = True,
    synthesis_chunk_size: Optional[int] = 262144,
) -> Dict[str, object]:
    """Optimize a cubic B-spline stationary-velocity transformation.

    Images have shape ``(N, C, Y, X)`` or ``(N, C, Z, Y, X)``. Domain,
    mesh, and coefficient-grid tuples use physical ITK axis order
    ``(x, y[, z])``; tensor spatial axes are reversed. Velocity and
    displacement channels are physical x, y, (z) components and their values
    are in the physical units of the domains. Batches of any positive size are
    supported, with one coefficient lattice optimized per batch item.

    ``similarity`` is one of ``{'mse', 'lncc', 'cc', 'lncc2', 'cc2', 'mattes',
    'mi'}`` -- identical vocabulary and implementation as
    ``affine_registration()``/``gaussian_svf_registration()``'s ``similarity``
    and :func:`antstorch.syn.syn_registration`'s ``syn_metric`` (see
    :data:`antstorch.bspline_flows.similarity.SIMILARITY_METRICS`).
    ``neighborhood_radius`` (default 2) sets the local-window size for
    ``'lncc'``/``'cc'``/``'lncc2'``/``'cc2'`` as ``2 * neighborhood_radius + 1``
    voxels; ``num_bins`` (default 32) sets the Parzen histogram bin count for
    ``'mattes'``/``'mi'``.

    ``optimizer="physical_gradient_descent"`` normalizes each batch item's
    coefficient-gradient direction after B-spline synthesis so that the
    maximum dense velocity update has physical magnitude ``gradient_step``
    times the current level's voxel diagonal. ``gradient_step`` must be in
    ``[0.1, 0.25]``. ``learning_rate`` is ignored by this optimizer.
    A configured :class:`PhysicalGradientDescent` instance can be supplied
    instead to enable coefficient-gradient momentum and physical smoothing.

    ``mesh_size`` is the number of B-spline spans. For open axes the
    coefficient-grid size is ``mesh_size + 3``; for closed axes it equals the
    mesh size. ``coefficient_grid_size`` can instead specify the control-point
    count directly. Supplying ``initial_coefficients`` makes its spatial shape
    authoritative and cannot be combined with ``coefficient_grid_size``.

    ``spline_distance``, when given, computes ``mesh_size`` from a physical
    knot spacing against ``fixed_domain``'s full extent instead — ANTs' own
    "spline distance" convention (see
    :func:`antstorch.bspline_flows.mesh_size_for_spline_distance`), the same
    un-padded formula ``n4_bias_field_correction``'s scalar ``spline_param``
    already uses. Mutually exclusive with ``mesh_size``.

    **Default (neither ``mesh_size`` nor ``spline_distance`` given):** a
    physical spline distance of ``DEFAULT_BSPLINE_SPLINE_DISTANCE_MM`` (26
    mm) is used, exactly as if ``spline_distance=26.0`` had been passed —
    *not* the literal ``mesh_size=1`` this function used before 2026-08-26.
    26 mm matches the value real ANTs scripts (``antsRegistrationSyN.sh``)
    use in practice for ``BSplineSyN``, and the same default now used by
    :func:`antstorch.syn.syn_registration`'s ``update_field_*`` mesh (see
    its own docstring) — so the two registration frameworks' B-spline
    density defaults agree without either caller specifying anything.

    ``initial_affine`` optionally supplies a fixed, non-optimized physical-space
    affine initialization as a ``(matrix, translation)`` pair — ``matrix`` of
    shape ``(dim, dim)`` or ``(N, dim, dim)`` and ``translation`` of shape
    ``(dim,)`` or ``(N, dim)``, exactly the ``(matrix, translation)`` returned
    by :func:`antstorch.bspline_flows.affine_registration.affine_registration`.
    The B-spline SVF is then optimized on top of this fixed affine: the total
    forward map applies the affine first, then the SVF flow. The affine
    displacement field is recomputed exactly at each pyramid level's own
    resolution (not interpolated), and ``invtransforms`` is computed as the
    exact analytic inverse of the composed transform rather than a numerical
    approximation.

    ``shrink_factors`` defines a dyadic coarse-to-fine pyramid ending in 1,
    for example ``(4, 2, 1)``. ``smoothing_sigmas`` are Gaussian sigmas in
    physical units. ``iterations`` and ``learning_rate`` may be scalars or
    contain one value per level. Reduced images retain their physical extent,
    and the open B-spline lattice is refined exactly between levels.
    Multi-resolution registration of closed axes is not yet supported.

    Set ``verbose=True`` to report each pyramid level and optimization loss.

    By default result tensors are detached, and iteration losses are stored as
    Python floats so optimization graphs are not retained. Set
    ``detach_outputs=False`` to retain the graph for the final evaluation only.
    The inverse transform is independently computed as ``exp(-velocity)``.

    Returns
    -------
    dict
        ``warpedmovout``, ``fwdtransforms``, and ``invtransforms`` follow the
        naming convention of ``ants.registration``, but ``fwdtransforms``/
        ``invtransforms`` are always the *pure* B-spline SVF displacement
        field alone (``exp(velocity)`` / ``exp(-velocity)``) -- never
        composed with ``initial_affine`` into one field, matching the
        separated-transform convention also used by
        :func:`antstorch.syn.syn_registration`. The affine (when
        ``initial_affine`` was given) is returned separately as
        ``affine_matrix``/``affine_translation`` (verbatim ``initial_affine``)
        and ``affine_matrix_inverse``/``affine_translation_inverse``
        (precomputed exact inverse); all four are ``None`` when no
        ``initial_affine`` was supplied. This function stays tensor-native
        and batched (no ``ants`` dependency, one coefficient lattice per
        batch item), so unlike :func:`antstorch.syn.syn_registration` it
        does not write ANTs transform files itself; use
        :mod:`antstorch.ants_transform_io` directly, per batch item, for
        that (``write_affine_transform`` for ``affine_matrix``/
        ``affine_translation``, plus ``ants.image_write`` on a
        ``fwdtransforms``/``invtransforms`` slice converted through
        :mod:`antstorch.syn.bridge`). Unlike ``ants.registration``, all
        returned transforms are in-memory tensors rather than paths to files
        on disk. The dictionary also carries fields with no
        ``ants.registration`` equivalent: ``velocity`` (the stationary
        velocity field), ``coefficients`` (the optimized B-spline control
        points), ``loss``, ``similarity``, ``coefficient_regularization``,
        ``velocity_regularization``, ``bending_regularization``,
        ``jacobian_determinant`` (of the *total* affine+SVF map, computed
        internally even though that composed field is no longer itself
        returned), ``loss_history``, and ``level_loss_history``.
    """
    if not isinstance(fixed_domain, ImageDomain):
        raise TypeError("fixed_domain must be a ImageDomain")
    moving_domain = fixed_domain if moving_domain is None else moving_domain
    if not isinstance(moving_domain, ImageDomain):
        raise TypeError("moving_domain must be a ImageDomain")
    if fixed_domain.dimension != moving_domain.dimension:
        raise ValueError("fixed_domain and moving_domain must have the same dimension")
    _relocated = relocate_tensors_avoiding_mps_grid_sample_3d(
        fixed_domain.dimension,
        "bspline_svf_registration",
        fixed=fixed,
        moving=moving,
        initial_affine=initial_affine,
        initial_coefficients=initial_coefficients,
    )
    fixed, moving, initial_affine, initial_coefficients = (
        _relocated["fixed"], _relocated["moving"], _relocated["initial_affine"], _relocated["initial_coefficients"]
    )
    _validate_images(fixed, moving, fixed_domain, moving_domain)
    if not isinstance(verbose, bool):
        raise TypeError("verbose must be a bool")

    factors, sigmas, level_iterations, level_rates = _pyramid_configuration(
        shrink_factors, smoothing_sigmas, iterations, learning_rate
    )
    optimizer_name = "physical_gradient_descent" if isinstance(optimizer, PhysicalGradientDescent) else optimizer
    if optimizer_name not in ("adam", "lbfgs", "physical_gradient_descent"):
        raise ValueError("optimizer must be 'adam', 'lbfgs', or 'physical_gradient_descent'")
    physical_optimizer = (
        optimizer
        if isinstance(optimizer, PhysicalGradientDescent)
        else PhysicalGradientDescent(gradient_step, momentum, gradient_smoothing_sigma)
        if optimizer_name == "physical_gradient_descent"
        else None
    )
    if similarity not in SIMILARITY_METRICS:
        raise ValueError(f"similarity must be one of {SIMILARITY_METRICS}, got {similarity!r}")
    if padding_mode not in ("zeros", "border", "reflection"):
        raise ValueError("padding_mode must be 'zeros', 'border', or 'reflection'")
    for name, weight in (("coefficient_weight", coefficient_weight), ("velocity_weight", velocity_weight), ("bending_weight", bending_weight)):
        if not isinstance(weight, (int, float)) or not isfinite(weight) or weight < 0:
            raise ValueError(f"{name} must be finite and non-negative")
    if convergence_tolerance is not None and (
        not isinstance(convergence_tolerance, (int, float))
        or not isfinite(convergence_tolerance)
        or convergence_tolerance < 0
    ):
        raise ValueError("convergence_tolerance must be finite and non-negative or None")

    dimension = fixed_domain.dimension
    closed_axes = _closed_axes(closed, dimension)
    if len(factors) > 1 and any(closed_axes):
        raise ValueError("multi-resolution registration does not yet support closed axes")
    initial_affine = _validate_initial_affine(initial_affine, fixed, dimension)
    if mesh_size is not None and spline_distance is not None:
        raise ValueError("spline_distance cannot be combined with mesh_size")
    if spline_distance is not None:
        if initial_coefficients is not None:
            raise ValueError("spline_distance cannot be used with initial_coefficients")
        if coefficient_grid_size is not None:
            raise ValueError("spline_distance cannot be used with coefficient_grid_size")
    if initial_coefficients is not None:
        if coefficient_grid_size is not None:
            raise ValueError("coefficient_grid_size cannot be used with initial_coefficients")
        expected_prefix = (fixed.shape[0], dimension)
        if initial_coefficients.ndim != dimension + 2 or initial_coefficients.shape[:2] != expected_prefix:
            raise ValueError("initial_coefficients has an incompatible batch, vector, or spatial rank")
        if any(size < 4 for size in initial_coefficients.shape[2:]):
            raise ValueError("initial_coefficients requires at least four control points per axis")
        if not initial_coefficients.is_floating_point():
            raise TypeError("initial_coefficients must have a floating-point dtype")
        if initial_coefficients.dtype != fixed.dtype or initial_coefficients.device != fixed.device:
            raise ValueError("initial_coefficients must match the fixed image dtype and device")
        coefficients = initial_coefficients.detach().clone().requires_grad_(True)
    else:
        resolved_spline_distance = None
        if coefficient_grid_size is None:
            if mesh_size is not None:
                mesh = _axis_values(mesh_size, dimension, "mesh_size", minimum=1)
            else:
                # Neither mesh_size nor spline_distance given: default to a
                # physical spline distance (see DEFAULT_BSPLINE_SPLINE_DISTANCE_MM
                # and the docstring above), not the old literal mesh_size=1.
                resolved_spline_distance = (
                    spline_distance if spline_distance is not None else DEFAULT_BSPLINE_SPLINE_DISTANCE_MM
                )
                mesh = mesh_size_for_spline_distance(fixed_domain, resolved_spline_distance)
            lattice_itk = tuple(m if periodic else m + 3 for m, periodic in zip(mesh, closed_axes))
            if any(periodic and size < 4 for periodic, size in zip(closed_axes, lattice_itk)):
                raise ValueError("closed axes require mesh_size of at least 4")
        else:
            mesh = None
            lattice_itk = _axis_values(coefficient_grid_size, dimension, "coefficient_grid_size", minimum=4)
        coefficients = torch.zeros(
            (fixed.shape[0], dimension) + tuple(reversed(lattice_itk)),
            dtype=fixed.dtype,
            device=fixed.device,
            requires_grad=True,
        )

    if verbose:
        print("ANTsTorch B-spline SVF registration configuration:")
        configuration = (
            ("fixed_domain", fixed_domain),
            ("moving_domain", moving_domain),
            ("fixed_shape", tuple(fixed.shape)),
            ("moving_shape", tuple(moving.shape)),
            ("dtype", fixed.dtype),
            ("device", fixed.device),
            ("initial_coefficient_shape", tuple(coefficients.shape)),
            ("mesh_size", mesh_size if mesh_size is not None else mesh),
            ("spline_distance", resolved_spline_distance),
            ("coefficient_grid_size", coefficient_grid_size),
            ("initial_coefficients_provided", initial_coefficients is not None),
            ("shrink_factors", factors),
            ("smoothing_sigmas", sigmas),
            ("iterations", level_iterations),
            ("learning_rate", level_rates),
            ("optimizer", optimizer_name),
            ("gradient_step", physical_optimizer.gradient_step if physical_optimizer else gradient_step),
            ("momentum", physical_optimizer.momentum if physical_optimizer else momentum),
            (
                "gradient_smoothing_sigma",
                physical_optimizer.smoothing_sigma if physical_optimizer else gradient_smoothing_sigma,
            ),
            ("similarity", similarity),
            ("neighborhood_radius", neighborhood_radius),
            ("coefficient_weight", coefficient_weight),
            ("velocity_weight", velocity_weight),
            ("bending_weight", bending_weight),
            ("squaring_steps", squaring_steps),
            ("padding_mode", padding_mode),
            ("closed", closed),
            ("stationary_boundary", stationary_boundary),
            ("convergence_tolerance", convergence_tolerance),
            ("return_loss_history", return_loss_history),
            ("detach_outputs", detach_outputs),
            ("synthesis_chunk_size", synthesis_chunk_size),
        )
        for name, value in configuration:
            print(f"  {name}: {value}")

    history = []
    level_history = []
    for level, (factor, sigma, iteration_count, rate) in enumerate(
        zip(factors, sigmas, level_iterations, level_rates)
    ):
        if level:
            coefficients = refine_bspline_coefficients(coefficients.detach()).requires_grad_(True)
        fixed_level, fixed_level_domain = _downsample(
            _smooth_image(fixed, fixed_domain, sigma), fixed_domain, factor
        )
        moving_level, moving_level_domain = _downsample(
            _smooth_image(moving, moving_domain, sigma), moving_domain, factor
        )
        # Exact per-level affine displacement, recomputed at this level's own
        # resolution/domain via physical_grid rather than interpolated from a
        # fixed-resolution field.
        initial_affine_displacement_level = (
            affine_displacement_field(initial_affine[0], initial_affine[1], fixed_level_domain, fixed_level)
            if initial_affine is not None
            else None
        )
        if verbose:
            voxel_diagonal = sum(spacing**2 for spacing in fixed_level_domain.spacing) ** 0.5
            control_points = tuple(reversed(coefficients.shape[2:]))
            print(
                f"Resolution level {level + 1}/{len(factors)}: "
                f"shrink_factor={factor}, smoothing_sigma={sigma:g}, "
                f"fixed_size={fixed_level_domain.size}, "
                f"moving_size={moving_level_domain.size}, "
                f"control_points={control_points}, "
                f"iterations={iteration_count}"
            )
            if optimizer_name == "physical_gradient_descent":
                print(
                    f"  physical_gradient_step={physical_optimizer.gradient_step * voxel_diagonal:.8g} "
                    f"({physical_optimizer.gradient_step:g} * voxel_diagonal {voxel_diagonal:.8g})"
                )
        model = DeterministicBSplineRegistration(
            fixed_level_domain,
            moving_level_domain,
            squaring_steps=squaring_steps,
            similarity=similarity,
            neighborhood_radius=neighborhood_radius,
            num_bins=num_bins,
            padding_mode=padding_mode,
            coefficient_weight=coefficient_weight,
            velocity_weight=velocity_weight,
            bending_weight=bending_weight,
            closed=closed,
            stationary_boundary=stationary_boundary,
            synthesis_chunk_size=synthesis_chunk_size,
        )
        if optimizer_name == "adam":
            optimizer_impl = torch.optim.Adam([coefficients], lr=rate)
        elif optimizer_name == "lbfgs":
            optimizer_impl = torch.optim.LBFGS([coefficients], lr=rate, max_iter=20)
        else:
            optimizer_impl = None
            physical_optimizer.reset()
        current_level_history = []
        previous = None
        need_loss_value = bool(return_loss_history or verbose or convergence_tolerance is not None)
        for _ in range(iteration_count):
            last_loss = None
            last_grad_ok = None

            def closure():
                nonlocal last_loss, last_grad_ok
                if optimizer_impl is None:
                    coefficients.grad = None
                else:
                    optimizer_impl.zero_grad()
                loss = model(
                    coefficients,
                    moving_level,
                    fixed_level,
                    initial_affine_displacement=initial_affine_displacement_level,
                    compute_jacobian=False,
                )["loss"]
                loss.backward()
                if coefficients.grad is None:
                    raise FloatingPointError(
                        f"non-finite coefficient gradient at resolution level {level + 1}"
                    )
                loss_det = loss.detach()
                grad_ok = torch.isfinite(coefficients.grad).all()
                if optimizer_name == "lbfgs":
                    # Single combined host sync per closure call instead of
                    # separate loss + gradient syncs before/after backward.
                    if not bool((torch.isfinite(loss_det) & grad_ok).item()):
                        if not bool(torch.isfinite(loss_det).item()):
                            raise FloatingPointError(
                                f"non-finite registration loss at resolution level {level + 1}"
                            )
                        raise FloatingPointError(
                            f"non-finite coefficient gradient at resolution level {level + 1}"
                        )
                last_loss = loss_det
                last_grad_ok = grad_ok
                return loss

            if optimizer_name == "lbfgs":
                optimizer_impl.step(closure)
                current = float(last_loss.item()) if need_loss_value else None
            else:
                closure()
                if need_loss_value:
                    # Combine loss scalar + finiteness check into one host sync
                    # (replacing 3-4 separate per-iteration syncs).
                    loss_val, grad_ok_val = torch.stack(
                        (last_loss.reshape(()), last_grad_ok.to(last_loss.dtype))
                    ).tolist()
                    if not isfinite(loss_val):
                        raise FloatingPointError(
                            f"non-finite registration loss at resolution level {level + 1}"
                        )
                    if not grad_ok_val:
                        raise FloatingPointError(
                            f"non-finite coefficient gradient at resolution level {level + 1}"
                        )
                    current = float(loss_val)
                else:
                    if not bool((torch.isfinite(last_loss) & last_grad_ok).item()):
                        if not bool(torch.isfinite(last_loss).item()):
                            raise FloatingPointError(
                                f"non-finite registration loss at resolution level {level + 1}"
                            )
                        raise FloatingPointError(
                            f"non-finite coefficient gradient at resolution level {level + 1}"
                        )
                    current = None
                if optimizer_name == "physical_gradient_descent":
                    physical_optimizer.step(
                        coefficients,
                        model.synthesis,
                        fixed_level_domain,
                        closed=closed,
                        check_finite=False,
                    )
                else:
                    optimizer_impl.step()
            if need_loss_value:
                current_level_history.append(current)
                if verbose:
                    print(f"  iteration {len(current_level_history):04d}: loss={current:.8g}")
                if previous is not None and convergence_tolerance is not None:
                    if abs(previous - current) <= convergence_tolerance * max(1.0, abs(previous)):
                        if verbose:
                            print(
                                "  convergence reached: "
                                f"change={abs(previous - current):.8g}, "
                                f"tolerance={convergence_tolerance:.8g}"
                            )
                        break
                previous = current
        level_history.append(current_level_history)
        history.extend(current_level_history)

    # The final pyramid level is full resolution by construction.
    initial_affine_displacement_full = (
        affine_displacement_field(initial_affine[0], initial_affine[1], fixed_domain, fixed)
        if initial_affine is not None
        else None
    )
    result = model(coefficients, moving, fixed, initial_affine_displacement=initial_affine_displacement_full)
    result["warpedmovout"] = result.pop("warped_moving")
    # fwdtransforms/invtransforms are now always the *pure* SVF piece alone
    # -- never composed with the affine into one field -- matching the
    # separated-transform convention also used by antstorch.syn.syn_registration()
    # (see antstorch.ants_transform_io for the file-based equivalent used
    # there; this function stays tensor-native and batched, so there is no
    # per-item file to write here, only the in-memory pieces below).
    # `displacement` (the composed field) already did its one job -- feeding
    # `jacobian_determinant` above, inside model.forward() -- and is dropped
    # here rather than also being returned.
    result.pop("displacement", None)
    result["fwdtransforms"] = result.pop("svf_displacement")
    result["invtransforms"] = model.exponential(-result["velocity"])
    if initial_affine is None:
        result["affine_matrix"] = None
        result["affine_translation"] = None
        result["affine_matrix_inverse"] = None
        result["affine_translation_inverse"] = None
    else:
        affine_matrix, affine_translation = initial_affine
        inverse_matrix = torch.linalg.inv(affine_matrix)
        inverse_translation = -torch.einsum("nij,nj->ni", inverse_matrix, affine_translation)
        result["affine_matrix"] = affine_matrix
        result["affine_translation"] = affine_translation
        # Precomputed for convenience -- exact via matrix inversion, same
        # computation the composed invtransforms used to require inline.
        result["affine_matrix_inverse"] = inverse_matrix
        result["affine_translation_inverse"] = inverse_translation
    result["coefficients"] = coefficients
    result["loss_history"] = history if return_loss_history else None
    result["level_loss_history"] = level_history if return_loss_history else None
    if detach_outputs:
        result = {key: value.detach() if isinstance(value, Tensor) else value for key, value in result.items()}
    return result
