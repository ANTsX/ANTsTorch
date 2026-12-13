import numpy as np
import torch
import torch.nn.functional as F
import ants
from ._resample_ops import apply_transforms_prefer_torch
from .backend_ops import run_n4, run_registration, run_kelly_kapowski


def _cerebellum_fast_native_region_warp(
    *,
    t1: ants.ANTsImage,
    t1_cerebellum_template: ants.ANTsImage,
    decrop_dst_slices: tuple,
    decrop_src_slices: tuple,
    fg_crop: np.ndarray | None,
    avg_region: np.ndarray,
    cerebellum_probability_image: ants.ANTsImage | None,
    invtransforms: list,
    whichtoinvert: list,
    region_labels: tuple,
    batch_apply_fn,
    relabel_lut_fn,
    device,
) -> tuple:
    """Bit-exact cerebellum posterior-fossa bbox warp when tissue/prob outputs are off."""
    tpl_shape = tuple(int(s) for s in t1_cerebellum_template.shape)

    if fg_crop is not None:
        dec_m0 = np.zeros((1, *tpl_shape), dtype=np.float32)
        dec_m0[(slice(None), *decrop_dst_slices)] = fg_crop[(None, *decrop_src_slices)]
        cer_prob_np = batch_apply_fn(
            fixed=t1,
            moving_ref=t1_cerebellum_template,
            channels_xyz=dec_m0,
            transformlist=invtransforms,
            whichtoinvert=whichtoinvert,
            device=device,
        )[0]
        del dec_m0
        cer_prob_img = ants.from_numpy(
            np.ascontiguousarray(cer_prob_np),
            origin=t1.origin,
            spacing=t1.spacing,
            direction=t1.direction,
        )
    else:
        assert cerebellum_probability_image is not None
        cer_prob_img = cerebellum_probability_image
        cer_prob_np = cer_prob_img.numpy().astype(np.float32, copy=False)

    pos_mask = cer_prob_np > 0.0
    cer_bbox_list = []
    for ax in range(3):
        other = tuple(i for i in range(3) if i != ax)
        idx = np.flatnonzero(np.any(pos_mask, axis=other))
        if idx.size == 0:
            empty_seg = ants.from_numpy(
                np.zeros(t1.shape, dtype=np.float32),
                origin=t1.origin,
                spacing=t1.spacing,
                direction=t1.direction,
            )
            return cer_prob_img, empty_seg
        cer_bbox_list.append(slice(int(idx[0]), int(idx[-1]) + 1))
    cer_bbox = (cer_bbox_list[0], cer_bbox_list[1], cer_bbox_list[2])

    dec_m2 = np.zeros((avg_region.shape[0], *tpl_shape), dtype=np.float32)
    dec_m2[(slice(None), *decrop_dst_slices)] = avg_region[(slice(None), *decrop_src_slices)]
    reg_box = batch_apply_fn(
        fixed=t1,
        moving_ref=t1_cerebellum_template,
        channels_xyz=dec_m2,
        transformlist=invtransforms,
        whichtoinvert=whichtoinvert,
        device=device,
        fixed_bbox=cer_bbox,
    )
    del dec_m2
    cp_box = cer_prob_np[cer_bbox]
    reg_box[0] *= 1.0 - cp_box
    reg_box[1:] *= cp_box
    fg_sum = np.sum(reg_box[1:], axis=0)
    box_idx = np.where(fg_sum > reg_box[0], np.argmax(reg_box[1:], axis=0) + 1, 0)
    region_seg_arr = np.zeros(t1.shape, dtype=np.float32)
    region_seg_arr[cer_bbox] = relabel_lut_fn(box_idx, region_labels, dtype=np.float32)
    region_seg = ants.from_numpy(
        region_seg_arr,
        origin=t1.origin,
        spacing=t1.spacing,
        direction=t1.direction,
    )
    return cer_prob_img, region_seg

def cerebellum_morphology(t1,
                          cerebellum_mask=None,
                          brain_mask=None,
                          compute_thickness_image=False,
                          do_preprocessing=True,
                          do_bias_correction=True,
                          device=None,
                          verbose=False,
                          backend=None,
                          do_tissue_segmentation: bool = True,
                          return_probability_images: bool = True):
    """
    Cerebellum tissue segmentation, Schmahmann parcellation, and thickness.

    Perform cerebellum segmentation using a modification of the set of
    MaGET cerebellum atlases --- https://www.cobralab.ca/cerebellum-lobules

    https://www.nature.com/articles/s41598-024-59440-6

    The tissue labeling is as follows:

    Label 1 : CSF
    Label 2 : Gray matter
    Label 3 : White matter

    The parcellation labeling is as follows:

    Label 1   : L_I_II
    Label 2   : L_III
    Label 3   : L_IV
    Label 4   : L_V
    Label 5   : L_VI
    Label 6   : L_Crus_I
    Label 7   : L_Crus_II
    Label 8   : L_VIIB
    Label 9   : L_VIIIA
    Label 10  : L_VIIIB
    Label 11  : L_IX
    Label 12  : L_X
    Label 101 : R_I_II
    Label 102 : R_III
    Label 103 : R_IV
    Label 104 : R_V
    Label 105 : R_VI
    Label 106 : R_Crus_I
    Label 107 : R_Crus_II
    Label 108 : R_VIIB
    Label 109 : R_VIIIA
    Label 110 : R_VIIIB
    Label 111 : R_IX
    Label 112 : R_X

    Arguments
    ---------
    t1 : ANTsImage
        raw or preprocessed 3-D T1-weighted whole head ( not brain extracted ) image.

    cerebellum_mask : ANTsImage
        Option for initialization.  If not specified, the cerebellum ROI is
        determined using ANTsXNet brain_extraction followed by registration
        to a template.

    compute_thickness_image : boolean
        Compute KellyKapowski thickness image of the gray matter.

    do_preprocessing : boolean
        Perform N4 bias correction and spatiall normalize to template space.

    verbose : boolean
        Print progress to the screen.

    brain_mask : ANTsImage or None
        Precomputed brain mask of the input image (voxels > 0.5 are kept).  When given,
        brain extraction is skipped; compute it once with antstorch.brain_extraction
        and share it between applications.

    backend : str, dict or None
        "ants" or "antstorch" for the internal N4, template registration and (when
        compute_thickness_image is True) KellyKapowski; a dict selects per operation
        (keys "n4", "registration", "kelly_kapowski").  None uses antstorch.set_default_backend(),
        then ANTSTORCH_BACKEND, then "antstorch".

    Returns
    -------
    List consisting of the multiple segmentation images and probability images for
    each label and foreground.  Optional thickness image.

    Example
    -------
    >>> image = ants.image_read("t1.nii.gz")
    >>> cereb = cerebellum_morphology(image)
    """

    from ..architectures.create_unet_model import create_unet_model_3d
    from ..utilities.get_pretrained_network import get_pretrained_network
    from ..utilities.get_antstorch_data import get_antstorch_data
    from ..utilities.brain_extraction import brain_extraction
    from ..utilities.device_manager import get_default_device, inference_context
    from ._cache import get_cached_data, get_cached_model
    from ._resample_ops import batch_apply_transforms_channels, relabel_segmentation_lut

    if device is None:
        device = get_default_device()
    elif isinstance(device, str):
        device = torch.device(device)

    if t1.dimension != 3:
        raise ValueError("Image dimension must be 3.")
    if compute_thickness_image and not do_tissue_segmentation:
        raise ValueError("compute_thickness_image=True requires do_tissue_segmentation=True.")
    t1 = ants.image_clone(t1, pixeltype='float')

    # SyN with the deterministic ("Repro") variant; backend="antstorch" maps it to greedy_registration.
    transform_type = "antsRegistrationSyNQuickRepro[s]"

    whichtoinvert = [True, False, True]

    ################################
    # Get templates / masks / priors (cached across calls)
    ################################
    image_size = (240, 144, 144)

    def _build_maget_static_assets():
        t1_tpl = ants.image_read(get_antstorch_data("magetTemplate"))
        t1_tpl_mask = ants.image_read(get_antstorch_data("magetTemplateBrainMask"))
        t1_tpl_brain = t1_tpl * t1_tpl_mask

        t1_cer_tpl = ants.image_read(get_antstorch_data("magetCerebellumTemplate"))
        t1_cer_tpl = (
            (t1_cer_tpl - t1_cer_tpl.min()) /
            (t1_cer_tpl.max() - t1_cer_tpl.min())
        )
        cer_xfrm = get_antstorch_data("magetCerebellumxTemplate0GenericAffine")

        priors_p = get_antstorch_data("magetCerebellumTemplatePriors")
        sp_priors = ants.image_read(priors_p)
        pr_list = ants.ndimage_to_list(sp_priors)
        cropped_pr_np = []
        for idx_pr in range(len(pr_list)):
            pr_img = ants.copy_image_info(t1_cer_tpl, pr_list[idx_pr])
            pr_list[idx_pr] = pr_img
            cropped_pr_np.append(
                ants.pad_or_crop_image_to_size(pr_img, image_size).numpy().astype(np.float32)
            )
        cropped_tpl_np = ants.pad_or_crop_image_to_size(t1_cer_tpl, image_size).numpy().astype(np.float32)

        idx_probe = ants.from_numpy(
            np.arange(int(np.prod(image_size)), dtype=np.float32).reshape(image_size) + 1.0
        )
        idx_padded = ants.pad_or_crop_image_to_size(idx_probe, t1_cer_tpl.shape)
        idx_padded = ants.pad_image(idx_padded, shape=np.array(idx_padded.shape) + 1)
        lower_idx = np.array((1, 1, 0))
        upper_idx = np.array(t1_cer_tpl.shape) + lower_idx
        idx_decropped = ants.crop_indices(idx_padded, lower_idx, upper_idx).numpy()
        nz_dec = np.nonzero(idx_decropped > 0)
        dst_slices = tuple(slice(int(c.min()), int(c.max()) + 1) for c in nz_dec)
        src_coords = np.unravel_index(idx_decropped[dst_slices].astype(np.int64) - 1, image_size)
        src_slices = tuple(slice(int(c.min()), int(c.max()) + 1) for c in src_coords)

        t1_cer_mask_in_tpl = ants.threshold_image(t1_cer_tpl, 0.1, 1.1, 1, 0)
        t1_cer_mask_in_tpl = apply_transforms_prefer_torch(
            t1_tpl, t1_cer_mask_in_tpl,
            transformlist=cer_xfrm,
            interpolator='nearestNeighbor',
            whichtoinvert=[True],
            singleprecision=True,
            device=device,
        )
        t1_tpl_cer_brain = t1_tpl_brain * t1_cer_mask_in_tpl

        return (
            t1_tpl,
            t1_tpl_brain,
            t1_cer_tpl,
            cer_xfrm,
            cropped_tpl_np,
            cropped_pr_np,
            dst_slices,
            src_slices,
            t1_tpl_cer_brain,
        )

    (
        _t1_tpl_c,
        _t1_tpl_brain_c,
        _t1_cer_tpl_c,
        cerebellum_x_template_xfrm,
        cropped_cerebellum_template_np,
        cropped_priors_np,
        decrop_dst_slices,
        decrop_src_slices,
        _t1_tpl_cer_brain_c,
    ) = get_cached_data(("cerebellum_morphology_maget_static_v3", image_size), _build_maget_static_assets)
    t1_template = _t1_tpl_c.clone()
    t1_template_brain = _t1_tpl_brain_c.clone()
    t1_cerebellum_template = _t1_cer_tpl_c.clone()
    t1_template_cerebellum_brain = _t1_tpl_cer_brain_c.clone()

    ################################
    # Preprocess images
    ################################
    t1_preprocessed = ants.image_clone(t1)
    t1_mask = None
    template_transforms = None

    if do_preprocessing and do_bias_correction:
        if verbose:
            print("Preprocessing T1.")
        # Bias correction only (matches your version)
        t1_preprocessed = run_n4(
            t1_preprocessed, shrink_factor=4, verbose=verbose,
            backend=backend, device=device
        )

    if cerebellum_mask is None:
        # Brain extraction → registration to whole-brain template
        if brain_mask is not None:
            t1_mask = ants.threshold_image(ants.image_clone(brain_mask, pixeltype='float'), 0.5, 1e9, 1, 0)
        else:
            probability_mask = brain_extraction(t1_preprocessed, modality="t1", device=device, verbose=verbose)
            t1_mask = ants.threshold_image(probability_mask, 0.5, 1, 1, 0)
        t1_brain_preprocessed = t1_preprocessed * t1_mask

        if verbose:
            print("Register T1 to whole brain template.")
        registration = run_registration(
            t1_template_brain, t1_brain_preprocessed, transform_type,
            backend=backend, device=device, verbose=verbose,
            in_memory_transforms=True,
        )
        registration['invtransforms'].append(cerebellum_x_template_xfrm)
        registration['fwdtransforms'].insert(0, cerebellum_x_template_xfrm)
        template_transforms = dict(
            fwdtransforms=registration['fwdtransforms'],
            invtransforms=registration['invtransforms']
        )
    else:
        # Mask given: register cerebellum to cerebellar portion of template
        if verbose:
            print("Register T1 cerebellum to the cerebellum of the whole brain template.")
        registration = run_registration(
            t1_template_cerebellum_brain,
            t1_preprocessed * cerebellum_mask, transform_type,
            backend=backend, device=device, verbose=verbose,
            in_memory_transforms=True,
        )
        registration['invtransforms'].append(cerebellum_x_template_xfrm)
        registration['fwdtransforms'].insert(0, cerebellum_x_template_xfrm)
        template_transforms = dict(
            fwdtransforms=registration['fwdtransforms'],
            invtransforms=registration['invtransforms']
        )

    if cerebellum_mask is not None:
        fwd_channels = np.stack(
            [
                t1_preprocessed.numpy().astype(np.float32, copy=False),
                cerebellum_mask.numpy().astype(np.float32, copy=False),
            ],
            axis=0,
        )
    else:
        fwd_channels = t1_preprocessed.numpy().astype(np.float32, copy=False)[None, ...]

    warped_fwd = batch_apply_transforms_channels(
        fixed=t1_cerebellum_template,
        moving_ref=t1_preprocessed,
        channels_xyz=fwd_channels,
        transformlist=registration['fwdtransforms'],
        device=device,
    )
    t1_preprocessed_in_cerebellum_space = ants.from_numpy(
        warped_fwd[0],
        origin=t1_cerebellum_template.origin,
        spacing=t1_cerebellum_template.spacing,
        direction=t1_cerebellum_template.direction,
    )
    t1_preprocessed_mask_in_cerebellum_space = None
    if cerebellum_mask is not None:
        t1_preprocessed_mask_in_cerebellum_space = ants.from_numpy(
            warped_fwd[1],
            origin=t1_cerebellum_template.origin,
            spacing=t1_cerebellum_template.spacing,
            direction=t1_cerebellum_template.direction,
        )

    ################################
    # Models → prediction → back to native
    ################################
    tissue_labels  = (0, 1, 2, 3)
    region_labels  = (0, *list(range(1, 13)), *list(range(101, 113)))
    image_size     = (240, 144, 144)

    cerebellum_probability_image = None
    fg_crop_m0 = None
    avg_region_m2 = None
    decropped_m0 = None
    decropped_m1 = None
    decropped_m2 = None
    which_priors = None
    use_fast_region_only = (
        not do_tissue_segmentation
        and not return_probability_images
        and not compute_thickness_image
    )

    def _decrop_channels_to_cerebellum_space(channels_arr: np.ndarray) -> np.ndarray:
        out = np.zeros((channels_arr.shape[0], *t1_cerebellum_template.shape), dtype=np.float32)
        out[(slice(None), *decrop_dst_slices)] = channels_arr[(slice(None), *decrop_src_slices)]
        return out

    start_m = 0
    if cerebellum_mask is not None:
        start_m = 1
        cerebellum_probability_image = ants.image_clone(cerebellum_mask)

    for m in range(start_m, 3):
        if m == 1 and not do_tissue_segmentation:
            if start_m == 1:
                t1_preprocessed_in_cerebellum_space *= t1_preprocessed_mask_in_cerebellum_space
                t1_preprocessed_in_cerebellum_space = (
                    (t1_preprocessed_in_cerebellum_space - t1_preprocessed_in_cerebellum_space.min())
                    / (t1_preprocessed_in_cerebellum_space.max() - t1_preprocessed_in_cerebellum_space.min())
                )
            continue

        if m == 0:
            labels = (0, 1)
            channel_size = 2
            which_priors = None
            network_name = "cerebellumWhole_pytorch"
            additional_options = ["attentionGating"]
        elif m == 1:
            labels = tissue_labels
            channel_size = len(labels)
            which_priors = (0, 1, 2)
            network_name = "cerebellumTissue_pytorch"
            additional_options = None
        else:  # m == 2
            labels = region_labels
            channel_size = len(labels)
            which_priors = (*list(range(3, 15)), *list(range(16, 28)))
            network_name = "cerebellumLabels_pytorch"
            additional_options = ["attentionGating"]

        number_of_classification_labels = len(labels)
        if verbose:
            print("Processing " + network_name)
            print("Retrieving model weights.")
        weights_file_name = get_pretrained_network(network_name)

        def _build_cerebellum_stage_model(
            ch=channel_size,
            n_out=number_of_classification_labels,
            opts=tuple(additional_options) if additional_options is not None else None,
            wf=weights_file_name,
        ):
            mdl = create_unet_model_3d(
                ch,
                number_of_outputs=n_out, mode="classification",
                number_of_filters=(32, 64, 96, 128, 256),
                convolution_kernel_size=(3, 3, 3),
                deconvolution_kernel_size=(2, 2, 2),
                dropout_rate=0.0,
                additional_options=list(opts) if opts is not None else None,
            )
            try:
                state = torch.load(wf, map_location="cpu")
                missing, unexpected = mdl.load_state_dict(state, strict=False)
                if verbose:
                    print(f"[ANTsTorch] load_state_dict: missing={len(missing)} unexpected={len(unexpected)}")
            except Exception as e:
                raise RuntimeError(f"Failed loading weights from {wf}: {e}")
            return mdl.eval().to(device)

        unet_model = get_cached_model(("cerebellum_morphology", network_name, str(device)), _build_cerebellum_stage_model)

        # Prediction
        if verbose:
            print("Prediction.")

        if m > 0:
            t1_preprocessed_in_cerebellum_space *= t1_preprocessed_mask_in_cerebellum_space

        t1_preprocessed_in_cerebellum_space = \
            ((t1_preprocessed_in_cerebellum_space - t1_preprocessed_in_cerebellum_space.min()) /
             (t1_preprocessed_in_cerebellum_space.max() - t1_preprocessed_in_cerebellum_space.min()))

        # Build batch: original + flipped (depth axis)
        batchX = np.zeros((2, channel_size, *image_size), dtype=np.float32)
        t1_resamp = ants.pad_or_crop_image_to_size(t1_preprocessed_in_cerebellum_space, image_size).numpy().astype(np.float32)
        batchX[0, 0, :, :, :] = t1_resamp
        batchX[1, 0, :, :, :] = np.flip(t1_resamp, axis=0)

        if m == 0:
            for j in range(batchX.shape[0]):
                batchX[j, 1, :, :, :] = cropped_cerebellum_template_np

        if m > 0 and which_priors is not None:
            for i in range(len(which_priors)):
                prior_np = cropped_priors_np[which_priors[i]]
                for j in range(batchX.shape[0]):
                    batchX[j, i + 1, :, :, :] = prior_np

        with inference_context(device):
            x = torch.from_numpy(batchX).float().to(device)         # (N,C,D,H,W)
            y = unet_model(x).float()                                # logits (N,C_out,D,H,W)
            prob = y.detach().cpu().numpy()                  # (N,C_out,D,H,W)

        if m == 0:
            # Foreground channel is index 1 in labels (0,1)
            fg_crop = 0.5 * (prob[0, 1] + np.flip(prob[1, 1], axis=0))
            fg_crop_m0 = fg_crop
            decropped_m0 = _decrop_channels_to_cerebellum_space(fg_crop[None, ...])
            mask_cer_arr = ((decropped_m0[0] >= 0.5) & (decropped_m0[0] <= 1.0)).astype(np.float32)
            t1_preprocessed_mask_in_cerebellum_space = ants.from_numpy(
                mask_cer_arr,
                origin=t1_cerebellum_template.origin,
                spacing=t1_cerebellum_template.spacing,
                direction=t1_cerebellum_template.direction,
            )
            if use_fast_region_only:
                decropped_m0 = None
        elif m == 1:
            avg_tissue = 0.5 * (prob[0] + np.flip(prob[1], axis=1))
            decropped_m1 = _decrop_channels_to_cerebellum_space(avg_tissue)
        else:
            # Region labels: swap left/right blocks (1..12 <-> 13..24) for the flipped view
            prob_flip = prob[1].copy()
            prob_flip[1:13], prob_flip[13:25] = prob[1, 13:25].copy(), prob[1, 1:13].copy()
            avg_region = 0.5 * (prob[0] + np.flip(prob_flip, axis=1))
            if use_fast_region_only:
                avg_region_m2 = avg_region
            else:
                decropped_m2 = _decrop_channels_to_cerebellum_space(avg_region)

    if use_fast_region_only and avg_region_m2 is not None:
        cerebellum_probability_image, region_segmentation = _cerebellum_fast_native_region_warp(
            t1=t1,
            t1_cerebellum_template=t1_cerebellum_template,
            decrop_dst_slices=decrop_dst_slices,
            decrop_src_slices=decrop_src_slices,
            fg_crop=fg_crop_m0 if start_m == 0 else None,
            avg_region=avg_region_m2,
            cerebellum_probability_image=cerebellum_probability_image,
            invtransforms=template_transforms['invtransforms'],
            whichtoinvert=whichtoinvert,
            region_labels=region_labels,
            batch_apply_fn=batch_apply_transforms_channels,
            relabel_lut_fn=relabel_segmentation_lut,
            device=device,
        )
        return {
            'cerebellum_probability_image': cerebellum_probability_image,
            'parcellation_segmentation_image': region_segmentation,
            'parcellation_probability_images': None,
            'tissue_segmentation_image': None,
            'tissue_probability_images': None,
        }

    ################################
    # Single-pass batched warp back to native T1 space + vectorized LUT relabeling
    ################################
    stack_parts = []
    if decropped_m0 is not None:
        stack_parts.append(decropped_m0)
    if decropped_m1 is not None:
        stack_parts.append(decropped_m1)
    stack_parts.append(decropped_m2)
    all_cer_channels = np.concatenate(stack_parts, axis=0)

    warped_native = batch_apply_transforms_channels(
        fixed=t1,
        moving_ref=t1_cerebellum_template,
        channels_xyz=all_cer_channels,
        transformlist=template_transforms['invtransforms'],
        whichtoinvert=whichtoinvert,
        device=device,
    )
    del all_cer_channels, decropped_m0, decropped_m1, decropped_m2

    offset = 0
    if start_m == 0:
        cer_prob_np = warped_native[0]
        cerebellum_probability_image = ants.from_numpy(
            np.ascontiguousarray(cer_prob_np),
            origin=t1.origin,
            spacing=t1.spacing,
            direction=t1.direction,
        )
        offset = 1
    else:
        cer_prob_np = cerebellum_probability_image.numpy().astype(np.float32, copy=False)

    bg_weight = 1.0 - cer_prob_np
    n_tissue = len(tissue_labels)
    if do_tissue_segmentation:
        tissue_probs_np = warped_native[offset : offset + n_tissue]
        region_probs_np = warped_native[offset + n_tissue :]
        tissue_probs_np[0] *= bg_weight
        tissue_probs_np[1:] *= cer_prob_np

        tissue_fg_sum = np.sum(tissue_probs_np[1:], axis=0)
        tissue_idx = np.where(
            tissue_fg_sum > tissue_probs_np[0],
            np.argmax(tissue_probs_np[1:], axis=0) + 1,
            0,
        )
        tissue_seg_arr = relabel_segmentation_lut(tissue_idx, tissue_labels, dtype=np.float32)
        tissue_segmentation = ants.from_numpy(
            tissue_seg_arr,
            origin=t1.origin,
            spacing=t1.spacing,
            direction=t1.direction,
        )
        if return_probability_images:
            tissue_probability_images = [
                ants.from_numpy(
                    np.ascontiguousarray(tissue_probs_np[i]),
                    origin=t1.origin,
                    spacing=t1.spacing,
                    direction=t1.direction,
                )
                for i in range(n_tissue)
            ]
        else:
            tissue_probability_images = None
    else:
        tissue_probs_np = None
        region_probs_np = warped_native[offset:]
        tissue_segmentation = None
        tissue_probability_images = None

    region_probs_np[0] *= bg_weight
    region_probs_np[1:] *= cer_prob_np

    # Region segmentation via vectorized NumPy argmax + LUT
    region_fg_sum = np.sum(region_probs_np[1:], axis=0)
    region_idx = np.where(
        region_fg_sum > region_probs_np[0],
        np.argmax(region_probs_np[1:], axis=0) + 1,
        0,
    )
    region_seg_arr = relabel_segmentation_lut(region_idx, region_labels, dtype=np.float32)
    region_segmentation = ants.from_numpy(
        region_seg_arr,
        origin=t1.origin,
        spacing=t1.spacing,
        direction=t1.direction,
    )

    if return_probability_images:
        region_probability_images = [
            ants.from_numpy(
                np.ascontiguousarray(region_probs_np[i]),
                origin=t1.origin,
                spacing=t1.spacing,
                direction=t1.direction,
            )
            for i in range(len(region_labels))
        ]
    else:
        region_probability_images = None

    if compute_thickness_image:
        gm_prob_img = (
            tissue_probability_images[2]
            if tissue_probability_images is not None
            else ants.from_numpy(
                np.ascontiguousarray(tissue_probs_np[2]),
                origin=t1.origin,
                spacing=t1.spacing,
                direction=t1.direction,
            )
        )
        wm_prob_img = (
            tissue_probability_images[3]
            if tissue_probability_images is not None
            else ants.from_numpy(
                np.ascontiguousarray(tissue_probs_np[3]),
                origin=t1.origin,
                spacing=t1.spacing,
                direction=t1.direction,
            )
        )
        # Kelly–Kapowski thickness
        kk = run_kelly_kapowski(
            tissue_segmentation,
            gm_prob_img,
            wm_prob_img,
            iterations=45, gradient_step=0.025, velocity_smoothing_variance=1.5,
            backend=backend, device=device, verbose=verbose
        )
        return {
            'cerebellum_probability_image': cerebellum_probability_image,
            'parcellation_segmentation_image': region_segmentation,
            'parcellation_probability_images': region_probability_images,
            'tissue_segmentation_image': tissue_segmentation,
            'tissue_probability_images': tissue_probability_images,
            'thickness_image': kk,
        }
    else:
        return {
            'cerebellum_probability_image': cerebellum_probability_image,
            'parcellation_segmentation_image': region_segmentation,
            'parcellation_probability_images': region_probability_images,
            'tissue_segmentation_image': tissue_segmentation,
            'tissue_probability_images': tissue_probability_images,
        }
