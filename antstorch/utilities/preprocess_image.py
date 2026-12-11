from __future__ import annotations

import hashlib

import ants
from typing import Optional, Tuple, Dict, Any

# Brain mask of the registration template, keyed by (modality, template content).
# The template is fixed across calls, so extracting its brain once is enough.
_TEMPLATE_MASK_CACHE: Dict[Any, Any] = {}

_KNOWN_TEMPLATE_BRAIN_MASKS: Dict[str, str] = {
    "hcpyaT1Template": "hcpyaTemplateBrainMask",
    "hcpyaT2Template": "hcpyaTemplateBrainMask",
    "hcpyaFATemplate": "hcpyaTemplateBrainMask",
    "hcpinterT1Template": "hcpinterTemplateBrainMask",
    "hcpinterT2Template": "hcpinterTemplateBrainMask",
    "hcpinterFATemplate": "hcpinterTemplateBrainMask",
    "magetTemplate": "magetTemplateBrainMask",
    "mraTemplate": "mraTemplateBrainMask",
    "bsplineT2MouseTemplate": "bsplineT2MouseTemplateBrainMask",
}

_SKULL_STRIPPED_TEMPLATES = frozenset({
    "CIT168_T1w_700um_pad_adni",
    "deepFlashTemplateT1SkullStripped",
    "deepFlashTemplateT2SkullStripped",
    "deepFlashTemplate2T1SkullStripped",
    "S_template3_brain",
})


def _template_mask_key(template_image, modality):
    digest = hashlib.blake2b(template_image.numpy().tobytes(), digest_size=16).hexdigest()
    return (modality, digest, tuple(template_image.shape), tuple(template_image.spacing),
            tuple(template_image.origin), tuple(map(float, template_image.direction.ravel())))


def preprocess_brain_image(
    image: "ants.ANTsImage",
    truncate_intensity: Optional[Tuple[float, float]] = (0.01, 0.99),
    brain_extraction_modality: Optional[str] = None,
    template_transform_type: Optional[str] = None,
    template: "ants.ANTsImage | str" = "biobank",
    do_bias_correction: bool = True,
    return_bias_field: bool = False,
    do_denoising: bool = True,
    intensity_matching_type: Optional[str] = None,
    reference_image: Optional["ants.ANTsImage"] = None,
    intensity_normalization_type: Optional[str] = None,
    brain_mask: Optional["ants.ANTsImage"] = None,
    template_transforms: Optional[Dict[str, Any]] = None,
    device=None,
    verbose: bool = True,
    backend=None,
) -> Dict[str, Any]:
    """
    Basic preprocessing pipeline for T1-weighted brain MRI

    Standard preprocessing steps that have been previously described
    in various papers including the cortical thickness pipeline:

         https://www.ncbi.nlm.nih.gov/pubmed/24879923

    Arguments
    ---------
    image : ANTsImage
        input image

    truncate_intensity : 2-length tuple
        Defines the quantile threshold for truncating the image intensity

    brain_extraction_modality : string or None
        Perform brain extraction using antstorch tools.  One of "t1", "t1v0",
        "t1nobrainer", "t1combined", "flair", "t2", "bold", "fa", "t1infant",
        "t2infant", "t1threetissue", or None.

    template_transform_type : string
        See details in help for ants.registration.  Typically "Rigid" or
        "Affine".

    template : ANTs image (not skull-stripped)
        Alternatively, one can specify the default "biobank" or "croppedMni152"
        to download and use premade templates.

    do_bias_correction : boolean
        Perform N4 bias field correction.

    return_bias_field : boolean
        If True, return bias field as an additional output *without* bias
        correcting the preprocessed image.

    do_denoising : boolean
        Perform non-local means denoising.

    intensity_matching_type : string
        Either "regression" or "histogram". Only is performed if reference_image
        is not None.

    reference_image : ANTs image
        Reference image for intensity matching.

    intensity_normalization_type : string
        Either rescale the intensities to [0,1] (i.e., "01") or zero-mean, unit variance
        (i.e., "0mean").  If None normalization is not performed.

    verbose : boolean
        Print progress to the screen.

    backend : str, dict or None
        "ants" (C++) or "antstorch" (PyTorch, CUDA/MPS/CPU) for N4, denoising and
        template registration.  A dict selects per operation, e.g.
        ``{"n4": "antstorch", "denoise": "antstorch", "registration": "ants"}``.
        None uses antstorch.set_default_backend(), then ANTSTORCH_BACKEND, then "antstorch".

    brain_mask : ANTsImage or None
        Precomputed brain mask of ``image`` (voxels > 0.5 are kept).  When given, brain
        extraction of ``image`` is skipped; compute it once with antstorch.brain_extraction
        and share it between applications.

    Returns
    -------
    Dictionary with preprocessing information ANTs image (i.e., source_image) matched to the
    (reference_image).

    Example
    -------
    >>> import ants
    >>> image = ants.image_read(ants.get_ants_data('r16'))
    >>> preprocessed = preprocess_brain_image(image, brain_extraction_modality=None)
    """

    # Local imports to mirror original structure and keep dependency surface minimal
    import torch
    from ..utilities import brain_extraction
    from ..utilities import get_antstorch_data  
    from ._resample_ops import apply_transforms_prefer_torch
    from .backend_ops import run_n4, run_denoise, run_registration
    from ..utilities.device_manager import get_default_device

    if device is None:
        device = get_default_device()
    elif isinstance(device, str):
        device = torch.device(device)

    preprocessed_image = ants.image_clone(image, pixeltype='float')

    # Truncate intensity
    if truncate_intensity is not None:
        quantiles = (image.quantile(truncate_intensity[0]), image.quantile(truncate_intensity[1]))
        if verbose:
            print("Preprocessing:  truncate intensities ( low =", quantiles[0], ", high =", quantiles[1], ").")

        preprocessed_image[image < quantiles[0]] = quantiles[0]
        preprocessed_image[image > quantiles[1]] = quantiles[1]

    # Brain extraction
    mask = None
    if brain_mask is not None:
        if brain_mask.shape != preprocessed_image.shape or not ants.image_physical_space_consistency(
            preprocessed_image, brain_mask
        ):
            raise ValueError("brain_mask physical space (origin/spacing/direction) and shape must match image.")
        mask = ants.threshold_image(ants.image_clone(brain_mask, pixeltype='float'), 0.5, 1e9, 1, 0)
    elif brain_extraction_modality is not None:
        if verbose:
            print("Preprocessing:  brain extraction.")

        bext = brain_extraction(preprocessed_image, modality=brain_extraction_modality, device=device, verbose=verbose)
        if brain_extraction_modality == "t1threetissue":
            mask = ants.threshold_image(bext['segmentation_image'], 1, 1, 1, 0)
        else:
            mask = ants.threshold_image(bext, 0.5, 1, 1, 0)
            mask = ants.morphology(mask, "close", 6).iMath_fill_holes()

    # Template normalization
    transforms = None
    if template_transform_type is not None:
        if isinstance(template, str):
            template_file_name_path = get_antstorch_data(template)
            template_image = ants.image_read(template_file_name_path)
        else:
            template_image = template

        if template_transforms is not None:
            transforms = dict(
                fwdtransforms=list(template_transforms["fwdtransforms"]),
                invtransforms=list(template_transforms["invtransforms"]),
            )
            preprocessed_image = apply_transforms_prefer_torch(
                fixed=template_image, moving=preprocessed_image,
                transformlist=transforms["fwdtransforms"], interpolator="linear",
                singleprecision=True, device=device, verbose=verbose
            )
            if mask is not None:
                mask = apply_transforms_prefer_torch(
                    fixed=template_image, moving=mask,
                    transformlist=transforms["fwdtransforms"],
                    interpolator="genericLabel", singleprecision=True, device=device, verbose=verbose
                )
        elif mask is None:
            registration = run_registration(
                template_image, preprocessed_image, template_transform_type,
                backend=backend, device=device, verbose=verbose
            )
            preprocessed_image = registration['warpedmovout']
            transforms = dict(fwdtransforms=registration['fwdtransforms'],
                              invtransforms=registration['invtransforms'])
        else:
            # The template mask needs a modality even when the image mask was supplied.
            bext_mod = brain_extraction_modality or "t1"
            mask_key = _template_mask_key(template_image, bext_mod)
            template_mask = _TEMPLATE_MASK_CACHE.get(mask_key)
            if template_mask is None:
                if isinstance(template, str) and template in _KNOWN_TEMPLATE_BRAIN_MASKS:
                    mask_path = get_antstorch_data(_KNOWN_TEMPLATE_BRAIN_MASKS[template])
                    template_mask = ants.threshold_image(
                        ants.image_read(mask_path), 0.5, 1e9, 1, 0
                    )
                elif isinstance(template, str) and template in _SKULL_STRIPPED_TEMPLATES:
                    template_mask = ants.threshold_image(template_image, 1e-6, 1e9, 1, 0)
                else:
                    template_bext = brain_extraction(template_image, modality=bext_mod, device=device, verbose=verbose)
                    if bext_mod == "t1threetissue":
                        template_mask = ants.threshold_image(template_bext['segmentation_image'], 1, 1, 1, 0)
                    else:
                        template_mask = ants.threshold_image(template_bext, 0.5, 1, 1, 0)
                _TEMPLATE_MASK_CACHE[mask_key] = template_mask
            template_mask = ants.image_clone(template_mask)
            template_brain_image = template_mask * template_image

            preprocessed_brain_image = mask * preprocessed_image

            registration = run_registration(
                template_brain_image, preprocessed_brain_image, template_transform_type,
                backend=backend, device=device, verbose=verbose
            )
            transforms = dict(fwdtransforms=registration['fwdtransforms'],
                              invtransforms=registration['invtransforms'])

            preprocessed_image = apply_transforms_prefer_torch(
                fixed=template_image, moving=preprocessed_image,
                transformlist=registration['fwdtransforms'], interpolator="linear",
                singleprecision=True, device=device, verbose=verbose
            )
            mask = apply_transforms_prefer_torch(
                fixed=template_image, moving=mask, transformlist=registration['fwdtransforms'],
                interpolator="genericLabel", singleprecision=True, device=device, verbose=verbose
            )

    # Do bias correction
    bias_field = None
    if do_bias_correction:
        if verbose:
            print("Preprocessing:  bias correction.")
        if mask is None:
            n4_output = run_n4(
                preprocessed_image, shrink_factor=4, return_bias_field=return_bias_field,
                verbose=verbose, backend=backend, device=device
            )
        else:
            n4_output = run_n4(
                preprocessed_image, mask, shrink_factor=4, return_bias_field=return_bias_field,
                verbose=verbose, backend=backend, device=device
            )
        if return_bias_field:
            bias_field = n4_output
        else:
            preprocessed_image = n4_output

    # Denoising
    if do_denoising:
        if verbose:
            print("Preprocessing:  denoising.")
        if mask is None:
            preprocessed_image = run_denoise(preprocessed_image, shrink_factor=1, backend=backend, device=device)
        else:
            preprocessed_image = run_denoise(preprocessed_image, mask, shrink_factor=1, backend=backend, device=device)

    # Image matching
    if reference_image is not None and intensity_matching_type is not None:
        if verbose:
            print("Preprocessing:  intensity matching.")
        if intensity_matching_type == "regression":
            preprocessed_image = ants.regression_match_image(preprocessed_image, reference_image)
        elif intensity_matching_type == "histogram":
            preprocessed_image = ants.histogram_match_image(preprocessed_image, reference_image)
        else:
            raise ValueError("Unrecognized intensity_matching_type.")

    # Intensity normalization
    if intensity_normalization_type is not None:
        if verbose:
            print("Preprocessing:  intensity normalization.")
        if intensity_normalization_type == "01":
            preprocessed_image = (preprocessed_image - preprocessed_image.min()) / (
                preprocessed_image.max() - preprocessed_image.min()
            )
        elif intensity_normalization_type == "0mean":
            preprocessed_image = (preprocessed_image - preprocessed_image.mean()) / preprocessed_image.std()
        else:
            raise ValueError("Unrecognized intensity_normalization_type.")

    return_dict: Dict[str, Any] = {'preprocessed_image': preprocessed_image}
    if mask is not None:
        return_dict['brain_mask'] = mask
    if bias_field is not None:
        return_dict['bias_field'] = bias_field
    if transforms is not None:
        return_dict['template_transforms'] = transforms

    return return_dict
