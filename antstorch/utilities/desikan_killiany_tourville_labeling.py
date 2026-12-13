
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import ants


def _dkt_argmax_on_device(
    warped_channels: np.ndarray,
    hemi_left: np.ndarray,
    hemi_right: np.ndarray,
    n_left: int,
    device: torch.device,
) -> np.ndarray:
    """Compute foreground-weighted left/right DKT argmax on ``device`` without full-volume probability copies."""
    vol_shape = hemi_left.shape
    seg_idx = np.zeros(vol_shape, dtype=np.int32)
    nx_tot = int(vol_shape[0])
    plane_vox = max(1, int(vol_shape[1]) * int(vol_shape[2]))
    slab_step = max(1, (4 * 1024 * 1024) // plane_vox)
    with torch.no_grad():
        for s0 in range(0, nx_tot, slab_step):
            s1 = min(s0 + slab_step, nx_tot)
            w_slab = torch.from_numpy(np.ascontiguousarray(warped_channels[:, s0:s1])).to(
                device=device, dtype=torch.float32
            )
            fg_t = w_slab[-1]
            best_t = w_slab[0] * (1.0 - fg_t)
            fg_probs_t = w_slab[1:-1] * fg_t.unsqueeze(0)
            sub_max_idx_t = torch.argmax(fg_probs_t, dim=0)
            sub_max_val_t = torch.gather(fg_probs_t, 0, sub_max_idx_t.unsqueeze(0)).squeeze(0)
            del w_slab, fg_probs_t, fg_t

            hl_t = torch.from_numpy(np.ascontiguousarray(hemi_left[s0:s1])).to(
                device=device, dtype=torch.float32
            )
            hr_t = torch.from_numpy(np.ascontiguousarray(hemi_right[s0:s1])).to(
                device=device, dtype=torch.float32
            )
            seg_t = torch.zeros_like(sub_max_idx_t, dtype=torch.int32)
            idx_i32 = sub_max_idx_t.to(torch.int32)

            left_t = sub_max_val_t * hl_t
            win_l = left_t > best_t
            best_t = torch.where(win_l, left_t, best_t)
            seg_t = torch.where(win_l, idx_i32 + 1, seg_t)

            right_t = sub_max_val_t * hr_t
            win_r = right_t > best_t
            seg_t = torch.where(win_r, idx_i32 + (1 + n_left), seg_t)

            seg_idx[s0:s1] = seg_t.cpu().numpy()
            del hl_t, hr_t, left_t, right_t, best_t, sub_max_val_t, sub_max_idx_t, seg_t, idx_i32
    return seg_idx


def _dkt_cropped_lobar_parcellation(
    t1: "ants.ANTsImage",
    dkt_seg_arr: np.ndarray,
    atropos_mask_arr: np.ndarray,
    lobar_map: dict,
    hemi_map: dict,
    relabel_sparse_lut_fn,
    verbose: bool = False,
) -> "ants.ANTsImage":
    """Run ``PropagateLabelsThroughMask`` inside the tight ``+1``-halo nonzero bounding box of ``atropos_mask_arr``."""
    m_bool = atropos_mask_arr > 0.0
    ax0 = np.flatnonzero(m_bool.any(axis=(1, 2)))
    if ax0.size == 0:
        return ants.from_numpy(
            np.zeros(t1.shape, dtype=np.float32),
            origin=t1.origin,
            spacing=t1.spacing,
            direction=t1.direction,
        )
    ax1 = np.flatnonzero(m_bool.any(axis=(0, 2)))
    ax2 = np.flatnonzero(m_bool.any(axis=(0, 1)))
    lo = (
        max(0, int(ax0[0]) - 1),
        max(0, int(ax1[0]) - 1),
        max(0, int(ax2[0]) - 1),
    )
    hi = (
        min(int(t1.shape[0]), int(ax0[-1]) + 2),
        min(int(t1.shape[1]), int(ax1[-1]) + 2),
        min(int(t1.shape[2]), int(ax2[-1]) + 2),
    )
    sl = (slice(lo[0], hi[0]), slice(lo[1], hi[1]), slice(lo[2], hi[2]))
    lobar_brain_mask = ants.from_numpy(
        atropos_mask_arr,
        origin=t1.origin,
        spacing=t1.spacing,
        direction=t1.direction,
    )
    mask_crop = ants.crop_indices(lobar_brain_mask, lo, hi)
    mask_sub = atropos_mask_arr[sl]
    seg_sub = dkt_seg_arr[sl]

    dkt_lobes_crop = ants.from_numpy_like(
        np.ascontiguousarray(mask_sub * relabel_sparse_lut_fn(seg_sub, lobar_map, default=0.0, dtype=np.float32)),
        mask_crop,
    )
    lobar_crop = ants.iMath(mask_crop, "PropagateLabelsThroughMask", dkt_lobes_crop)

    if verbose:
        print("   Doing left/right hemispheres.")

    dkt_hemi_crop = ants.from_numpy_like(
        np.ascontiguousarray(mask_sub * relabel_sparse_lut_fn(seg_sub, hemi_map, default=0.0, dtype=np.float32)),
        mask_crop,
    )
    hemi_crop = ants.iMath(mask_crop, "PropagateLabelsThroughMask", dkt_hemi_crop)

    lobar_crop_arr = lobar_crop.numpy().copy()
    hemi_crop_arr = hemi_crop.numpy()
    lobar_crop_arr[(lobar_crop_arr != 0) & (hemi_crop_arr == 2)] += 4
    lobar_parc_arr = np.zeros(t1.shape, dtype=np.float32)
    lobar_parc_arr[sl] = lobar_crop_arr
    return ants.from_numpy(
        lobar_parc_arr,
        origin=t1.origin,
        spacing=t1.spacing,
        direction=t1.direction,
    )


def desikan_killiany_tourville_labeling(t1,
                                        do_preprocessing=True,
                                        do_bias_correction=True,
                                        return_probability_images=False,
                                        do_lobar_parcellation=False,
                                        brain_mask=None,
                                        template_transforms=None,
                                        hemi_mask=None,
                                        atropos_segmentation=None,
                                        device=None,
                                        verbose=False,
                                        backend=None):
    """
    Desikan-Killiany-Tourville labeling.  https://pubmed.ncbi.nlm.nih.gov/23227001/

    Perform DKT labeling using deep learning.  Description available here:
    https://mindboggle.readthedocs.io/en/latest/labels.html

    The labeling is as follows:

    Outer labels:
    Label 1002: left caudal anterior cingulate
    Label 1003: left caudal middle frontal
    Label 1005: left cuneus
    Label 1006: left entorhinal
    Label 1007: left fusiform
    Label 1008: left inferior parietal
    Label 1009: left inferior temporal
    Label 1010: left isthmus cingulate
    Label 1011: left lateral occipital
    Label 1012: left lateral orbitofrontal
    Label 1013: left lingual
    Label 1014: left medial orbitofrontal
    Label 1015: left middle temporal
    Label 1016: left parahippocampal
    Label 1017: left paracentral
    Label 1018: left pars opercularis
    Label 1019: left pars orbitalis
    Label 1020: left pars triangularis
    Label 1021: left pericalcarine
    Label 1022: left postcentral
    Label 1023: left posterior cingulate
    Label 1024: left precentral
    Label 1025: left precuneus
    Label 1026: left rostral anterior cingulate
    Label 1027: left rostral middle frontal
    Label 1028: left superior frontal
    Label 1029: left superior parietal
    Label 1030: left superior temporal
    Label 1031: left supramarginal
    Label 1034: left transverse temporal
    Label 1035: left insula
    Label 2002: right caudal anterior cingulate
    Label 2003: right caudal middle frontal
    Label 2005: right cuneus
    Label 2006: right entorhinal
    Label 2007: right fusiform
    Label 2008: right inferior parietal
    Label 2009: right inferior temporal
    Label 2010: right isthmus cingulate
    Label 2011: right lateral occipital
    Label 2012: right lateral orbitofrontal
    Label 2013: right lingual
    Label 2014: right medial orbitofrontal
    Label 2015: right middle temporal
    Label 2016: right parahippocampal
    Label 2017: right paracentral
    Label 2018: right pars opercularis
    Label 2019: right pars orbitalis
    Label 2020: right pars triangularis
    Label 2021: right pericalcarine
    Label 2022: right postcentral
    Label 2023: right posterior cingulate
    Label 2024: right precentral
    Label 2025: right precuneus
    Label 2026: right rostral anterior cingulate
    Label 2027: right rostral middle frontal
    Label 2028: right superior frontal
    Label 2029: right superior parietal
    Label 2030: right superior temporal
    Label 2031: right supramarginal
    Label 2034: right transverse temporal
    Label 2035: right insula

    Performing the lobar parcellation is based on the FreeSurfer division
    described here:

    See https://surfer.nmr.mgh.harvard.edu/fswiki/CorticalParcellation

    Frontal lobe:
    Label 1002:  left caudal anterior cingulate
    Label 1003:  left caudal middle frontal
    Label 1012:  left lateral orbitofrontal
    Label 1014:  left medial orbitofrontal
    Label 1017:  left paracentral
    Label 1018:  left pars opercularis
    Label 1019:  left pars orbitalis
    Label 1020:  left pars triangularis
    Label 1024:  left precentral
    Label 1026:  left rostral anterior cingulate
    Label 1027:  left rostral middle frontal
    Label 1028:  left superior frontal
    Label 2002:  right caudal anterior cingulate
    Label 2003:  right caudal middle frontal
    Label 2012:  right lateral orbitofrontal
    Label 2014:  right medial orbitofrontal
    Label 2017:  right paracentral
    Label 2018:  right pars opercularis
    Label 2019:  right pars orbitalis
    Label 2020:  right pars triangularis
    Label 2024:  right precentral
    Label 2026:  right rostral anterior cingulate
    Label 2027:  right rostral middle frontal
    Label 2028:  right superior frontal

    Parietal:
    Label 1008:  left inferior parietal
    Label 1010:  left isthmus cingulate
    Label 1022:  left postcentral
    Label 1023:  left posterior cingulate
    Label 1025:  left precuneus
    Label 1029:  left superior parietal
    Label 1031:  left supramarginal
    Label 2008:  right inferior parietal
    Label 2010:  right isthmus cingulate
    Label 2022:  right postcentral
    Label 2023:  right posterior cingulate
    Label 2025:  right precuneus
    Label 2029:  right superior parietal
    Label 2031:  right supramarginal

    Temporal:
    Label 1006:  left entorhinal
    Label 1007:  left fusiform
    Label 1009:  left inferior temporal
    Label 1015:  left middle temporal
    Label 1016:  left parahippocampal
    Label 1030:  left superior temporal
    Label 1034:  left transverse temporal
    Label 2006:  right entorhinal
    Label 2007:  right fusiform
    Label 2009:  right inferior temporal
    Label 2015:  right middle temporal
    Label 2016:  right parahippocampal
    Label 2030:  right superior temporal
    Label 2034:  right transverse temporal

    Occipital:
    Label 1005:  left cuneus
    Label 1011:  left lateral occipital
    Label 1013:  left lingual
    Label 1021:  left pericalcarine
    Label 2005:  right cuneus
    Label 2011:  right lateral occipital
    Label 2013:  right lingual
    Label 2021:  right pericalcarine

    Other outer labels:
    Label 1035:  left insula
    Label 2035:  right insula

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

    return_probability_images : boolean
        Whether to return the two sets of probability images for the inner and outer
        labels.

    do_lobar_parcellation : boolean
        Perform lobar parcellation (also divided by hemisphere).

    do_denoising : boolean
        Perform denoising in preprocessing of brain image.  May impact reproducibility.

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

    atropos_segmentation : ANTsImage or None
        Precomputed six-tissue segmentation (antstorch.deep_atropos) of ``t1``, used by the
        lobar parcellation instead of running deep_atropos a second time.

    version : integer
        Which version.

    Returns
    -------
    List consisting of the segmentation image and probability images for
    each label.

    Example
    -------
    >>> image = ants.image_read("t1.nii.gz")
    >>> dkt = desikan_killiany_tourville_labeling(image)
    """

    if t1.dimension != 3:
        raise ValueError("Image dimension must be 3.")

    # We assume these utilities exist in your ANTsTorch package layout.
    # If paths differ in your repo, adjust the relative imports accordingly.
    from ..architectures import create_unet_model_3d
    from ..architectures import create_multihead_unet_model_3d
    from ..utilities import get_pretrained_network
    from ..utilities import get_antstorch_data
    from ..utilities import preprocess_brain_image
    from ..utilities import brain_extraction
    from ..utilities import deep_atropos
    from ..utilities.device_manager import get_default_device, inference_context
    from ._cache import get_cached_data, get_cached_model
    from ._resample_ops import (
        batch_apply_transforms_channels,
        relabel_segmentation_lut,
        relabel_sparse_lut,
    )

    if device is None:
        device = get_default_device()
    elif isinstance(device, str):
        device = torch.device(device)

    def reshape_image(image, crop_size, interp_type="linear"):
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

    cropped_template_size = (160, 192, 160)

    ################################
    #
    # Preprocess images
    #
    ################################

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

    ################################
    #
    # Build outer model and load weights
    #
    ################################

    dkt_lateral_labels = (0,)
    deep_atropos_labels = tuple(range(1, 7))
    dkt_left_labels = (1002, 1003, *tuple(range(1005, 1032)), 1034, 1035)
    dkt_right_labels = (2002, 2003, *tuple(range(2005, 2032)), 2034, 2035)

    labels = sorted((*dkt_lateral_labels, *deep_atropos_labels, *dkt_left_labels))

    channel_size = 1
    number_of_classification_labels = len(labels)
    weights_path = get_pretrained_network("DesikanKillianyTourvilleOuter_pytorch")

    def _build_dkt_outer_model():
        base_unet = create_unet_model_3d(
            input_channel_size=channel_size,
            number_of_outputs=number_of_classification_labels,
            mode="classification",
            number_of_filters=(16, 32, 64, 128),
            dropout_rate=0.0,
            convolution_kernel_size=(3, 3, 3),
            deconvolution_kernel_size=(2, 2, 2),
        )
        mdl = create_multihead_unet_model_3d(
            base_unet,
            n_aux_heads=1,
            use_sigmoid=True,
            n_main_outputs=number_of_classification_labels,
        )
        # Materialize lazy 1x1x1 aux head with a minimal 16^3 dummy tensor instead of a full 160x192x160 CPU pass
        mdl.warmup(torch.zeros(1, 1, 16, 16, 16, dtype=torch.float32))
        sd = torch.load(weights_path, map_location="cpu")
        missing, unexpected = mdl.load_state_dict(sd, strict=False)
        if verbose:
            print(f"[ANTsTorch] load_state_dict: missing={len(missing)} unexpected={len(unexpected)}")
        mdl.eval()
        return mdl.to(device)

    unet_model = get_cached_model(("dkt_outer", str(device)), _build_dkt_outer_model)
    ################################
    #
    # Do prediction and normalize to native space
    #
    ################################

    if verbose:
        print("Model prediction.")

    # Build a 2-sample batch: original + flipped (axis=0 in ANTs/Keras => depth in Torch)
    arr0 = t1_preprocessed.iMath("Normalize").numpy().astype(np.float32)
    batchX = np.zeros((2, 1, *cropped_template_size), dtype=np.float32)
    batchX[0, 0, :, :, :] = arr0
    batchX[1, 0, :, :, :] = np.flip(arr0, axis=0)

    with inference_context(device):
        x = torch.from_numpy(batchX).to(device)  # N,C,D,H,W
        y_main, y_aux = unet_model(x)           # shapes: (N, C_out, D,H,W) and (N,1,D,H,W)
        # Move to CPU numpy for downstream ANTs ops
        main_np = y_main.float().cpu().numpy()
        aux_np = y_aux.float().cpu().numpy()

    labels_sorted = sorted((*dkt_lateral_labels, *dkt_left_labels))
    n_left = len(dkt_left_labels)
    n_atropos = len(deep_atropos_labels)

    # Average unflipped + contralaterally flipped predictions before warping (32 DKT + 1 foreground = 33 channels)
    crop_channels = np.empty((len(labels_sorted) + 1, *cropped_template_size), dtype=np.float32)
    crop_channels[0] = 0.5 * (
        np.sum(main_np[0, :8], axis=0) + np.flip(np.sum(main_np[1, :8], axis=0), axis=0)
    )
    crop_channels[1 : 1 + n_left] = 0.5 * (
        main_np[0, 1 + n_atropos : 1 + n_atropos + n_left]
        + np.flip(main_np[1, 1 + n_atropos : 1 + n_atropos + n_left], axis=1)
    )
    if verbose:
        print("Constructing foreground probability image.")
    crop_channels[-1] = 0.5 * (aux_np[0, 0] + np.flip(aux_np[1, 0], axis=0))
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

    if hemi_mask is not None:
        bext = hemi_mask
    else:
        bext = brain_extraction(t1, modality="t1hemi", brain_mask=brain_mask, device=device, verbose=verbose)

    hemi_left = bext['probability_images'][1].numpy().astype(np.float32, copy=False)
    hemi_right = bext['probability_images'][2].numpy().astype(np.float32, copy=False)

    probability_all_images = None
    if not return_probability_images:
        seg_idx = _dkt_argmax_on_device(
            warped_channels, hemi_left, hemi_right, n_left=n_left, device=device
        )
        del warped_channels
    else:
        prob_32 = warped_channels[:-1]
        fg_prob = warped_channels[-1]
        prob_32[0] *= 1.0 - fg_prob
        prob_32[1:] *= fg_prob

        best_val = prob_32[0].copy()
        seg_idx = np.zeros(t1.shape, dtype=np.int32)
        sub_max_idx = np.argmax(prob_32[1:], axis=0)
        sub_max_val = np.take_along_axis(prob_32[1:], sub_max_idx[None, ...], axis=0)[0]

        left_val = sub_max_val * hemi_left
        win_left = left_val > best_val
        best_val = np.where(win_left, left_val, best_val)
        seg_idx = np.where(win_left, sub_max_idx + 1, seg_idx)

        right_val = sub_max_val * hemi_right
        win_right = right_val > best_val
        seg_idx = np.where(win_right, sub_max_idx + (1 + n_left), seg_idx)
        del best_val, sub_max_idx, sub_max_val, left_val, right_val, win_left, win_right

        probability_all_images = [
            ants.from_numpy(
                np.ascontiguousarray(prob_32[0]),
                origin=t1.origin,
                spacing=t1.spacing,
                direction=t1.direction,
            )
        ]
        for i in range(n_left):
            probability_all_images.append(
                ants.from_numpy(
                    np.ascontiguousarray(prob_32[i + 1] * hemi_left),
                    origin=t1.origin,
                    spacing=t1.spacing,
                    direction=t1.direction,
                )
            )
        for i in range(len(dkt_right_labels)):
            probability_all_images.append(
                ants.from_numpy(
                    np.ascontiguousarray(prob_32[i + 1] * hemi_right),
                    origin=t1.origin,
                    spacing=t1.spacing,
                    direction=t1.direction,
                )
            )
        del warped_channels, prob_32, fg_prob

    dkt_all_labels = sorted((*dkt_lateral_labels, *dkt_left_labels, *dkt_right_labels))
    dkt_seg_arr = relabel_segmentation_lut(seg_idx, dkt_all_labels, dtype=np.float32)
    dkt_label_image = ants.from_numpy(
        dkt_seg_arr,
        origin=t1.origin,
        spacing=t1.spacing,
        direction=t1.direction,
    )

    if do_lobar_parcellation:

        if verbose:
            print("Doing lobar parcellation.")

        ################################
        #
        # Lobar/hemisphere parcellation
        #
        ################################

        if verbose:
            print("   Consolidating cortical labels.")

        frontal_labels = (1002, 1003, 1012, 1014, 1017, 1018, 1019, 1020, 1024, 1026, 1027, 1028,
                          2002, 2003, 2012, 2014, 2017, 2018, 2019, 2020, 2024, 2026, 2027, 2028)
        parietal_labels = (1008, 1010, 1022, 1023, 1025, 1029, 1031,
                           2008, 2010, 2022, 2023, 2025, 2029, 2031)
        temporal_labels = (1006, 1007, 1009, 1015, 1016, 1030, 1034,
                           2006, 2007, 2009, 2015, 2016, 2030, 2034)
        occipital_labels = (1005, 1011, 1013, 1021,
                            2005, 2011, 2013, 2021)

        lobar_labels = (frontal_labels, parietal_labels, temporal_labels, occipital_labels)
        lobar_map = {int(lab): float(i + 1) for i, grp in enumerate(lobar_labels) for lab in grp}
        hemi_map = {
            **{int(lab): 1.0 for lab in dkt_left_labels},
            **{int(lab): 2.0 for lab in dkt_right_labels},
        }

        if atropos_segmentation is not None:
            atropos_raw = atropos_segmentation.numpy()
        else:
            six_tissue = deep_atropos([t1, None, None], do_preprocessing=True, device=device,
                                      verbose=verbose, backend=backend, brain_mask=brain_mask)
            atropos_raw = six_tissue['segmentation_image'].numpy()

        atropos_mask_arr = (~np.isin(atropos_raw, (0, 1, 5, 6))).astype(np.float32)
        lobar_parcellation = _dkt_cropped_lobar_parcellation(
            t1=t1,
            dkt_seg_arr=dkt_seg_arr,
            atropos_mask_arr=atropos_mask_arr,
            lobar_map=lobar_map,
            hemi_map=hemi_map,
            relabel_sparse_lut_fn=relabel_sparse_lut,
            verbose=verbose,
        )

    if return_probability_images and do_lobar_parcellation:
        return_dict = {'segmentation_image' : dkt_label_image,
                       'lobar_parcellation' : lobar_parcellation,
                       'probability_images' : probability_all_images,
                       'hemi_mask' : bext}
        if t1_preprocessing is not None and 'template_transforms' in t1_preprocessing:
            return_dict['template_transforms'] = t1_preprocessing['template_transforms']
        return(return_dict)
    elif return_probability_images and not do_lobar_parcellation:
        return_dict = {'segmentation_image' : dkt_label_image,
                       'probability_images' : probability_all_images,
                       'hemi_mask' : bext}
        if t1_preprocessing is not None and 'template_transforms' in t1_preprocessing:
            return_dict['template_transforms'] = t1_preprocessing['template_transforms']
        return(return_dict)
    elif not return_probability_images and do_lobar_parcellation:
        return_dict = {'segmentation_image' : dkt_label_image,
                       'lobar_parcellation' : lobar_parcellation,
                       'hemi_mask' : bext}
        if t1_preprocessing is not None and 'template_transforms' in t1_preprocessing:
            return_dict['template_transforms'] = t1_preprocessing['template_transforms']
        return(return_dict)
    else:
        return(dkt_label_image)
