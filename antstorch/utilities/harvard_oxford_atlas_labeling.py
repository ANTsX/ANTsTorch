#!/usr/bin/env python3
"""
ANTsTorch port of harvard_oxford_atlas_labeling (line-by-line analog of the Keras version).
"""
import ants
import numpy as np
import torch


def _hoa_argmax_on_device(
    warped_channels: np.ndarray,
    hemi_left: np.ndarray,
    hemi_right: np.ndarray,
    labels: list | tuple,
    left_set: set,
    device: torch.device,
) -> np.ndarray:
    """Compute foreground-weighted left/right HOA argmax on ``device`` without 33 full-volume copies."""
    vol_shape = hemi_left.shape
    seg_idx = np.zeros(vol_shape, dtype=np.int32)
    nx_tot = int(vol_shape[0])
    plane_vox = max(1, int(vol_shape[1]) * int(vol_shape[2]))
    slab_step = max(1, (4 * 1024 * 1024) // plane_vox)
    n_base = len(labels)
    with torch.no_grad():
        for s0 in range(0, nx_tot, slab_step):
            s1 = min(s0 + slab_step, nx_tot)
            w_slab = torch.from_numpy(np.ascontiguousarray(warped_channels[:, s0:s1])).to(
                device=device, dtype=torch.float32
            )
            hl_t = torch.from_numpy(np.ascontiguousarray(hemi_left[s0:s1])).to(
                device=device, dtype=torch.float32
            )
            hr_t = torch.from_numpy(np.ascontiguousarray(hemi_right[s0:s1])).to(
                device=device, dtype=torch.float32
            )
            fg_t = w_slab[n_base]
            best_t = w_slab[0] * (1.0 - fg_t)
            best_idx_t = torch.zeros(best_t.shape, dtype=torch.int32, device=device)
            out_idx = 1
            for i in range(1, n_base):
                p_i = w_slab[i] * fg_t
                if labels[i] in left_set:
                    pl = p_i * hl_t
                    win_l = pl > best_t
                    best_t = torch.where(win_l, pl, best_t)
                    best_idx_t = torch.where(win_l, out_idx, best_idx_t)
                    pr = p_i * hr_t
                    win_r = pr > best_t
                    best_t = torch.where(win_r, pr, best_t)
                    best_idx_t = torch.where(win_r, out_idx + 1, best_idx_t)
                    out_idx += 2
                else:
                    win_m = p_i > best_t
                    best_t = torch.where(win_m, p_i, best_t)
                    best_idx_t = torch.where(win_m, out_idx, best_idx_t)
                    out_idx += 1
            seg_idx[s0:s1] = best_idx_t.cpu().numpy()
            del w_slab, hl_t, hr_t, fg_t, best_t, best_idx_t
    return seg_idx


def harvard_oxford_atlas_labeling(t1,
                                  do_preprocessing=True,
                                  do_bias_correction=True,
                                  brain_mask=None,
                                  template_transforms=None,
                                  hemi_mask=None,
                                  device=None,
                                  verbose=False,
                                  backend=None,
                                  return_probability_images: bool = True):


    """
    Subcortical and cerebellar labeling from a T1 image.

    Perform HOA labeling using deep learning and data from "High Resolution,
    Comprehensive Atlases of the Human Brain Morphology" number: "NIH NIMH
    5R01MH112748-04". Repository: 'https://github.com/HOA-2/SubcorticalParcellations'

    The labeling is as follows:

    Label 1: 	Lateral Ventricle Left
    Label 2:	Lateral Ventricle Right
    Label 3:	CSF
    Label 4:	Third Ventricle
    Label 5:	Fourth Ventricle
    Label 6:	5th Ventricle
    Label 7:	Nucleus Accumbens Left
    Label 8:	Nucleus Accumbens Right
    Label 9:	Caudate Left
    Label 10:	Caudate Right
    Label 11:	Putamen Left
    Label 12:	Putamen Right
    Label 13:	Globus Pallidus Left
    Label 14:	Globus Pallidus Right
    Label 15:	Brainstem
    Label 16:	Thalamus Left
    Label 17:	Thalamus Right
    Label 18:	Inferior Horn of the Lateral Ventricle Left
    Label 19:	Inferior Horn of the Lateral Ventricle Right
    Label 20:	Hippocampal Formation Left
    Label 21:	Hippocampal Formation Right
    Label 22:	Amygdala Left
    Label 23:	Amygdala Right
    Label 24:	Optic Chiasm
    Label 25:	VDC Anterior Left
    Label 26:	VDC Anterior Right
    Label 27:	VDC Posterior Left
    Label 28:	VDC Posterior Right
    Label 29:	Cerebellar Cortex Left
    Label 30:	Cerebellar Cortex Right
    Label 31:	Cerebellar White Matter Left
    Label 32:	Cerebellar White Matter Right

    Preprocessing on the training data consisted of:
       * n4 bias correction,
       * brain extraction, and
       * affine registration to HCP.
    The input T1 should undergo the same steps.  If the input T1 is the raw
    T1, these steps can be performed by the internal preprocessing, i.e. set
    do_preprocessing = True

    Arguments
    ---------
    t1 : ANTsImage
        raw or preprocessed 3-D T1-weighted brain image.

    do_preprocessing : boolean
        See description above.

    verbose : boolean
        Print progress to the screen.

    backend : str, dict or None
        "ants" or "antstorch" per operation (keys "n4", "denoise", "registration"); see
        antstorch.set_default_backend().  None uses the session default, then
        ANTSTORCH_BACKEND, then "antstorch".

    brain_mask : ANTsImage or None
        Precomputed brain mask of the input image (voxels > 0.5 are kept).  When given,
        brain extraction is skipped; compute it once with antstorch.brain_extraction
        and share it between applications.

    Returns
    -------
    Dict consisting of the segmentation image and probability images for
    each label.

    Example
    -------
    >>> image = ants.image_read("t1.nii.gz")
    >>> hoa = harvard_oxford_atlas_labeling(image)
    """

    from ..architectures import create_multihead_unet_model_3d, create_unet_model_3d
    from ..utilities import (
        brain_extraction,
        get_antstorch_data,
        get_pretrained_network,
        preprocess_brain_image,
    )
    from ..utilities.device_manager import get_default_device, inference_context
    from ._cache import get_cached_data, get_cached_model
    from ._resample_ops import batch_apply_transforms_channels, relabel_segmentation_lut

    if device is None:
        device = get_default_device()
    elif isinstance(device, str):
        device = torch.device(device)

    if t1.dimension != 3:
        raise ValueError( "Image dimension must be 3." )

    t1 = ants.image_clone(t1, pixeltype="float")

    def reshape_image(image, crop_size, interp_type = "linear"):
        image_resampled = None
        if interp_type == "linear":
            image_resampled = ants.resample_image(image, (1, 1, 1), use_voxels=False, interp_type=0)
        else:
            image_resampled = ants.resample_image(image, (1, 1, 1), use_voxels=False, interp_type=1)
        image_cropped = ants.pad_or_crop_image_to_size(image_resampled, crop_size)
        return image_cropped

    which_template = "hcpyaT1Template"
    template_transform_type = "antsRegistrationSyNQuick[a]"
    template = get_cached_data(
        ("template_image", which_template),
        lambda: ants.image_read(get_antstorch_data(which_template)),
    ).clone()

    cropped_template_size = (160, 176, 160)

    t1_preprocessed = ants.image_clone(t1)
    t1_preprocessing = None
    if do_preprocessing:
        t1_preprocessing = preprocess_brain_image(t1,
            truncate_intensity=None,
            brain_extraction_modality="t1threetissue",
            template=which_template,
            template_transform_type=template_transform_type,
            do_bias_correction=do_bias_correction,
            do_denoising=False,
            brain_mask=brain_mask,
            template_transforms=template_transforms,
            device=device,
            verbose=verbose,
            backend=backend)
        t1_preprocessed = t1_preprocessing["preprocessed_image"] * t1_preprocessing['brain_mask']
        t1_prep_np = t1_preprocessed.numpy()
        if np.any(t1_prep_np < 0.0):
            t1_preprocessed = ants.from_numpy_like(
                np.maximum(t1_prep_np, 0.0).astype(np.float32, copy=False),
                t1_preprocessed,
            )
        t1_preprocessed = reshape_image(t1_preprocessed, crop_size=cropped_template_size)

    hoa_lateral_labels = (0, 3, 4, 5, 6, 15, 24)
    hoa_lateral_left_labels = (1, 7, 9, 11, 13, 16, 18, 20, 22, 25, 27, 29, 31)
    hoa_lateral_right_labels = (2, 8, 10, 12, 14, 17, 19, 21, 23, 26, 28, 30, 32)
    hoa_extra_labels = (33, 34, 35)

    labels = sorted((*hoa_lateral_labels, *hoa_lateral_left_labels, *hoa_extra_labels))

    channel_size = 1
    number_of_classification_labels = len(labels)
    weights_path = get_pretrained_network("HarvardOxfordAtlasSubcortical_pytorch")

    def _build_hoa_model():
        base_unet_model = create_unet_model_3d(
            input_channel_size=channel_size,
            number_of_outputs=number_of_classification_labels,
            number_of_filters=(16, 32, 64, 128),
            dropout_rate=0.0,
            convolution_kernel_size=(3, 3, 3),
            deconvolution_kernel_size=(2, 2, 2),
            pool_size=(2, 2, 2),
            strides=(2, 2, 2),
            mode="classification",
            pad_crop="keras",
            additional_options=["kerasDeconvolutionStyle"],
        )
        mdl = create_multihead_unet_model_3d(
            base_unet=base_unet_model,
            n_aux_heads=1,
            use_sigmoid=True,
            n_main_outputs=number_of_classification_labels,
        )
        with torch.no_grad():
            _ = mdl(torch.zeros(1, channel_size, 16, 16, 16))
        state = torch.load(weights_path, map_location="cpu")
        mdl.load_state_dict(state, strict=True)
        mdl.eval()
        return mdl.to(device)

    unet_model = get_cached_model(("hoa_subcortical", str(device)), _build_hoa_model)

    if verbose:
        print("Model prediction using both the original and contralaterally flipped version.")

    batchX = np.zeros((2, *cropped_template_size, channel_size), dtype=np.float32)
    batchX[0,:,:,:,0] = t1_preprocessed.iMath("Normalize").numpy()
    batchX[1,:,:,:,0] = np.flip(batchX[0,:,:,:,0], axis=0)

    with inference_context(device):
        x = torch.from_numpy(np.transpose(batchX, (0, 4, 1, 2, 3))).float().to(device)  # NHWDC -> NCDHW
        out = unet_model(x)
        if isinstance(out, (list, tuple)):
            main_np = out[0].float().detach().cpu().numpy()  # [N,C,D,H,W]
            aux_np = out[1].float().detach().cpu().numpy()  # [N,1,D,H,W]
        else:
            main_np = out.float().detach().cpu().numpy()
            aux_np = None

    labels = sorted((*hoa_lateral_labels, *hoa_lateral_left_labels))
    n_base = len(labels)

    # Combine extra channels (20:) into background channel 0, then average unflipped + flipped before warping
    crop_channels = np.empty((n_base + 1, *cropped_template_size), dtype=np.float32)
    bg0 = main_np[0, 0] + np.sum(main_np[0, 20:], axis=0)
    bg1 = main_np[1, 0] + np.sum(main_np[1, 20:], axis=0)
    crop_channels[0] = 0.5 * (bg0 + np.flip(bg1, axis=0))
    crop_channels[1:n_base] = 0.5 * (
        main_np[0, 1:n_base] + np.flip(main_np[1, 1:n_base], axis=1)
    )
    if verbose:
        print("Constructing foreground probability image.")
    crop_channels[n_base] = 0.5 * (aux_np[0, 0] + np.flip(aux_np[1, 0], axis=0))
    del main_np, aux_np

    if do_preprocessing:
        inv_tx = list(t1_preprocessing['template_transforms']['invtransforms'])
        warped_channels = batch_apply_transforms_channels(
            fixed=t1,
            moving_ref=t1_preprocessed,
            channels_xyz=crop_channels,
            transformlist=inv_tx,
            whichtoinvert=[str(tx).lower().endswith((".mat", ".txt")) for tx in inv_tx],
            device=device,
            zero_padded_boundary=True,
        )
    else:
        warped_channels = crop_channels
    del crop_channels

    prob_base = warped_channels[:n_base]
    fg_prob = warped_channels[n_base]

    if hemi_mask is not None:
        bext = hemi_mask
    else:
        bext = brain_extraction(t1, modality="t1hemi", brain_mask=brain_mask, device=device, verbose=verbose)

    hemi_left = bext['probability_images'][1].numpy().astype(np.float32, copy=False)
    hemi_right = bext['probability_images'][2].numpy().astype(np.float32, copy=False)
    left_set = set(hoa_lateral_left_labels)

    hoa_all_labels = sorted((*hoa_lateral_labels, *hoa_lateral_left_labels, *hoa_lateral_right_labels))
    if not return_probability_images:
        seg_idx = _hoa_argmax_on_device(
            warped_channels, hemi_left, hemi_right, labels, left_set, device=device
        )
        del warped_channels, prob_base, fg_prob
        hoa_seg_arr = relabel_segmentation_lut(seg_idx, hoa_all_labels, dtype=np.float32)
        hoa_label_image = ants.from_numpy(
            hoa_seg_arr,
            origin=t1.origin,
            spacing=t1.spacing,
            direction=t1.direction,
        )
        return_dict = {'segmentation_image' : hoa_label_image,
                       'hemi_mask' : bext}
        if t1_preprocessing is not None and 'template_transforms' in t1_preprocessing:
            return_dict['template_transforms'] = t1_preprocessing['template_transforms']
        return return_dict

    prob_base[0] *= 1.0 - fg_prob
    prob_base[1:] *= fg_prob
    all_probs_np = np.empty((len(hoa_all_labels), *t1.shape), dtype=np.float32)
    out_idx = 0
    for i, lab in enumerate(labels):
        if lab in left_set:
            all_probs_np[out_idx] = prob_base[i] * hemi_left
            all_probs_np[out_idx + 1] = prob_base[i] * hemi_right
            out_idx += 2
        else:
            all_probs_np[out_idx] = prob_base[i]
            out_idx += 1
    del warped_channels, prob_base, fg_prob

    seg_idx = np.argmax(all_probs_np, axis=0)
    hoa_seg_arr = relabel_segmentation_lut(seg_idx, hoa_all_labels, dtype=np.float32)
    hoa_label_image = ants.from_numpy(
        hoa_seg_arr,
        origin=t1.origin,
        spacing=t1.spacing,
        direction=t1.direction,
    )
    probability_all_images = [
        ants.from_numpy(
            np.ascontiguousarray(all_probs_np[c]),
            origin=t1.origin,
            spacing=t1.spacing,
            direction=t1.direction,
        )
        for c in range(all_probs_np.shape[0])
    ]

    return_dict = {'segmentation_image' : hoa_label_image,
                   'probability_images' : probability_all_images,
                   'hemi_mask' : bext}
    if t1_preprocessing is not None and 'template_transforms' in t1_preprocessing:
        return_dict['template_transforms'] = t1_preprocessing['template_transforms']
    return return_dict
