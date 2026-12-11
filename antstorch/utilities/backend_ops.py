"""Backend-dispatched N4, denoising and registration used by the pipelines.

Each ``run_*`` function calls either the ANTsPy (C++) function or its ANTsTorch
(PyTorch, CUDA/MPS/CPU) counterpart, chosen by
:func:`antstorch.utilities.backend_manager.resolve_backend`.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import re
import tempfile
import warnings

import ants
import numpy as np

from .backend_manager import resolve_backend

_logger = logging.getLogger(__name__)
_SYNTX_ENCOURAGEMENT_EMITTED = False

# ants.registration transform names -> ANTsTorch transform models.
# The "Quick" presets map to the nearest ANTsTorch model: the result is
# comparable, not numerically identical, to the ANTs preset.
# Engines (see _antstorch_registration): "Affine" -> robust_affine, "SyN" ->
# greedy_registration (both probe MPS and fall back to the CPU on their own);
# "Rigid", "Similarity", "Translation" and "SyNOnly" keep their exact model
# through syn_registration.
_SYN_TRANSFORM_MAP = {
    "Translation": "Translation",
    "Rigid": "Rigid",
    "Similarity": "Similarity",
    "Affine": "Affine",
    "SyN": "SyN",
    "SyNOnly": "SyNOnly",
    "antsRegistrationSyNQuick[r]": "Rigid",
    "antsRegistrationSyNQuick[a]": "Affine",
    "antsRegistrationSyNQuick[s]": "SyN",
    "antsRegistrationSyNQuick[t]": "Translation",
    # "Repro" presets only differ from the Quick ones by seeding ANTs; ANTsTorch has
    # no equivalent seed switch, so they map to the same models.
    "antsRegistrationSyNQuickRepro[r]": "Rigid",
    "antsRegistrationSyNQuickRepro[a]": "Affine",
    "antsRegistrationSyNQuickRepro[s]": "SyN",
    "antsRegistrationSyNQuickRepro[t]": "Translation",
    # nbm_labeling spells the preset "antsRegistrationSyNReproQuick[a]".
    "antsRegistrationSyNReproQuick[r]": "Rigid",
    "antsRegistrationSyNReproQuick[a]": "Affine",
    "antsRegistrationSyNReproQuick[s]": "SyN",
    "antsRegistrationSyNReproQuick[t]": "Translation",
}


def run_n4(image, mask=None, *, backend=None, device=None, **kwargs):
    """N4 bias correction. ``kwargs`` (``shrink_factor``, ``convergence``,
    ``rescale_intensities``, ``return_bias_field``, ``verbose``) are accepted
    by both implementations."""
    if resolve_backend(backend, "n4") == "antstorch":
        from .n4_bias_field_correction import n4_bias_field_correction

        return n4_bias_field_correction(image, mask, device=device, **kwargs)
    return ants.n4_bias_field_correction(image, mask, **kwargs)


def run_denoise(image, mask=None, shrink_factor=1, *, backend=None, device=None):
    """Non-local-means denoising."""
    if resolve_backend(backend, "denoise") == "antstorch":
        from .denoise_image import denoise_image

        return denoise_image(image, mask, shrink_factor=shrink_factor, device=device)
    return ants.denoise_image(image, mask, shrink_factor=shrink_factor)


def _emit_syntx_encouragement(*, verbose: bool = False) -> None:
    """Emit a one-time informational note when optional ``syntx`` acceleration is unavailable."""
    global _SYNTX_ENCOURAGEMENT_EMITTED
    if _SYNTX_ENCOURAGEMENT_EMITTED:
        return
    _SYNTX_ENCOURAGEMENT_EMITTED = True
    msg = (
        "Optional package 'syntx' is not installed; install 'antstorch[syntx]' "
        "(or 'pip install syntx') to accelerate affine and deformable registration "
        "with fused Metal/CUDA kernels."
    )
    _logger.info(msg)
    if verbose:
        print(f"[antstorch] {msg}")


# syntx.greedy / syntx.robust_affine gained ``write_transforms=`` and the in-memory
# ``fwd_chain`` / ``inv_chain`` results in syntx 6.46.0; older versions raise TypeError.
_SYNTX_MIN_DELEGATION = (6, 46)


def _syntx_version() -> tuple:
    """Installed syntx version as an int tuple, ``(0,)`` when unknown."""
    try:
        from importlib.metadata import version

        parts = re.findall(r"\d+", version("syntx"))[:3]
        return tuple(int(x) for x in parts) or (0,)
    except Exception:
        return (0,)


def _load_optional_syntx(fixed, moving, fallback_fn, *, verbose: bool = False):
    """Return the optional ``syntx`` module when eligible for delegation, else ``None``."""
    if os.environ.get("ANTSTORCH_USE_SYNTX", "1").strip().lower() in ("0", "false", "no"):
        return None
    if not (isinstance(fixed, ants.ANTsImage) and isinstance(moving, ants.ANTsImage)):
        return None
    if not getattr(fallback_fn, "__module__", "").startswith("antstorch."):
        return None
    try:
        spec = importlib.util.find_spec("syntx")
    except (ValueError, ImportError):
        spec = None
    if spec is None:
        _emit_syntx_encouragement(verbose=verbose)
        return None
    if _syntx_version() < _SYNTX_MIN_DELEGATION:
        if verbose:
            logging.getLogger(__name__).info(
                "installed syntx is older than %s (no write_transforms / fwd_chain API); "
                "using the antstorch implementation.", ".".join(map(str, _SYNTX_MIN_DELEGATION))
            )
        return None
    try:
        import syntx  # optional acceleration backend; antstorch has zero hard dependency on syntx

        return syntx
    except ImportError:
        _emit_syntx_encouragement(verbose=verbose)
        return None


def _chain_disp_to_ants_image(field) -> ants.ANTsImage:
    """Convert a ``syntx.transforms.ContinuousField`` displacement volume into an ANTs vector image."""
    arr = field.tensor[0].permute(3, 2, 1, 0).contiguous().detach().cpu().numpy().astype(np.float32, copy=False)
    return ants.from_numpy(
        np.ascontiguousarray(arr),
        origin=field.origin,
        spacing=field.spacing,
        direction=field.direction,
        has_components=True,
    )


def _syntx_greedy_to_in_memory_layout(res: dict, fixed: ants.ANTsImage) -> dict:
    """Populate ``fwdtransforms`` / ``invtransforms`` with in-memory ``ANTsImage`` warps + ``.mat`` affine."""
    from syntx.spatial import export_ants_affine_transform

    fwd_chain = res.get("fwd_chain")
    inv_chain = res.get("inv_chain")
    fwd_els = list(getattr(fwd_chain, "elements", ()) or ())
    inv_els = list(getattr(inv_chain, "elements", ()) or ())

    fwd_disp = next((_chain_disp_to_ants_image(el.field) for el in fwd_els if el.kind == "displacement" and el.field is not None), None)
    inv_disp = next((_chain_disp_to_ants_image(el.field) for el in inv_els if el.kind == "inverse_displacement" and el.field is not None), None)
    aff_el = next((el for el in fwd_els if el.kind in ("affine", "rigid") and el.matrix is not None), None)

    aff_file = None
    if aff_el is not None:
        m_phys = np.asarray(aff_el.matrix, dtype=np.float64)
        t_phys = np.asarray(aff_el.offset, dtype=np.float64)
        if aff_el.center is not None:
            c_phys = np.asarray(aff_el.center, dtype=np.float64)
            t_phys = t_phys + c_phys - m_phys @ c_phys
        aff_file = tempfile.NamedTemporaryFile(suffix=".mat", delete=False).name
        export_ants_affine_transform(m_phys, t_phys, dim=int(fixed.dimension), filename=aff_file)

    if fwd_disp is None:
        raise RuntimeError("syntx.greedy(write_transforms=False) did not populate fwd_chain displacement field")

    res["fwdtransforms"] = [fwd_disp, aff_file] if aff_file is not None else [fwd_disp]
    if inv_disp is not None:
        res["invtransforms"] = [aff_file, inv_disp] if aff_file is not None else [inv_disp]
    elif aff_file is not None:
        res["invtransforms"] = [aff_file]
    return res


def _antstorch_registration(
    fixed, moving, mapped, device, verbose, *, in_memory_transforms: bool = False
):
    """Run ``mapped`` (a value of ``_SYN_TRANSFORM_MAP``) with optional ``syntx`` or ANTsTorch engine.

    All engines return ``warpedmovout``, ``fwdtransforms`` and ``invtransforms``
    in the ``ants.registration`` layout (``fwd = [warp, affine]`` and
    ``inv = [affine, inverse_warp]`` for SyN, a single affine file otherwise).
    """
    from ..utilities.device_manager import get_default_device

    if device is None:
        device = get_default_device()
    fixed, moving = fixed.clone("float"), moving.clone("float")
    if mapped == "Affine":
        from ..syn.robust_affine import robust_affine

        syntx_mod = _load_optional_syntx(fixed, moving, robust_affine, verbose=verbose)
        if syntx_mod is not None:
            return syntx_mod.robust_affine(
                fixed, moving, mode="auto", seed=42, device=str(device), verbose=verbose, write_transforms=True
            )
        return robust_affine(fixed, moving, mode="auto", seed=42, device=str(device), verbose=verbose)
    if mapped == "SyN":
        from ..greedy import greedy_registration

        syntx_mod = _load_optional_syntx(fixed, moving, greedy_registration, verbose=verbose)
        if syntx_mod is not None and int(fixed.dimension) == 3:
            res = syntx_mod.greedy(
                fixed,
                moving,
                return_inverse=True,
                seed=42,
                write_transforms=not in_memory_transforms,
                device=str(device),
                verbose=verbose,
            )
            if in_memory_transforms:
                return _syntx_greedy_to_in_memory_layout(res, fixed)
            return res
        extra_kw = {"in_memory_transforms": True} if in_memory_transforms else {}
        return greedy_registration(
            fixed, moving, return_inverse=True, seed=42, device=str(device), verbose=verbose, **extra_kw
        )
    from ..syn import syn_registration

    return syn_registration(
        fixed, moving, type_of_transform=mapped, device=device, verbose=verbose
    )


def run_registration(
    fixed,
    moving,
    type_of_transform,
    *,
    backend=None,
    device=None,
    verbose=False,
    in_memory_transforms: bool = False,
    write_transforms_to_disk: bool | None = None,
):
    """Registration returning ``warpedmovout``, ``fwdtransforms`` and
    ``invtransforms`` (transform files usable with ``ants.apply_transforms``, or
    in-memory ``ANTsImage`` displacement fields when ``in_memory_transforms=True``).
    A transform type ANTsTorch cannot express falls back to ANTs with a warning."""
    if write_transforms_to_disk is not None:
        in_memory_transforms = not bool(write_transforms_to_disk)
    if resolve_backend(backend, "registration") == "antstorch":
        mapped = _SYN_TRANSFORM_MAP.get(type_of_transform)
        if mapped is None:
            warnings.warn(
                f"type_of_transform={type_of_transform!r} has no antstorch equivalent; "
                "using ants.registration for this call.",
                RuntimeWarning,
            )
        else:
            return _antstorch_registration(
                fixed,
                moving,
                mapped,
                device,
                verbose,
                in_memory_transforms=bool(in_memory_transforms),
            )
    return ants.registration(
        fixed=fixed, moving=moving, type_of_transform=type_of_transform, verbose=verbose
    )


def run_kelly_kapowski(
    segmentation, gray_matter, white_matter, *, iterations=45, gradient_step=0.025,
    velocity_smoothing_variance=1.5, thickness_prior=None, backend=None, device=None, verbose=False,
):
    """DiReCT cortical thickness. The ANTs arguments ``its``, ``r`` and ``m`` map to
    ``iterations``, ``gradient_step`` and ``velocity_smoothing_variance`` (the same
    mapping as ``cortical_thickness2``); convergence monitoring is disabled
    (``x=0``) in the ANTs call.  ``thickness_prior`` (ANTs ``t``) is left to each
    implementation's own default (10) when None.  ANTsTorch's DiReCT agrees with KellyKapowski
    but is not voxelwise identical (see antstorch/direct/README.md)."""
    if resolve_backend(backend, "kelly_kapowski") == "antstorch":
        from ..direct import kelly_kapowski

        extra = {} if thickness_prior is None else {"thickness_prior": float(thickness_prior)}
        return kelly_kapowski(
            segmentation, gray_matter, white_matter,
            iterations=iterations, gradient_step=gradient_step,
            velocity_smoothing_variance=velocity_smoothing_variance,
            device=device, verbose=verbose, **extra,
        )
    extra = {} if thickness_prior is None else {"t": thickness_prior}
    return ants.kelly_kapowski(
        s=segmentation, g=gray_matter, w=white_matter, its=iterations,
        r=gradient_step, m=velocity_smoothing_variance, x=0, verbose=int(verbose), **extra,
    )
