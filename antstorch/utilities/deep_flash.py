import numpy as np
import ants
from .backend_ops import run_n4, run_registration
import torch

def deep_flash(t1,
               t2=None,
               brain_mask=None,
               do_preprocessing=True,
               do_bias_correction=True,
               use_rank_intensity=True,
               device=None,
               verbose=False,
               backend=None):

    """
    Hippocampal/Enthorhinal segmentation using "Deep Flash"

    Perform hippocampal/entorhinal segmentation in T1 and T1/T2 images using
    labels from Mike Yassa's lab---https://faculty.sites.uci.edu/myassa/

    https://www.nature.com/articles/s41598-024-59440-6

    The labeling is as follows:
    Label 0 :  background
    Label 5 :  left aLEC
    Label 6 :  right aLEC
    Label 7 :  left pMEC
    Label 8 :  right pMEC
    Label 9 :  left perirhinal
    Label 10:  right perirhinal
    Label 11:  left parahippocampal
    Label 12:  right parahippocampal
    Label 13:  left DG/CA2/CA3/CA4
    Label 14:  right DG/CA2/CA3/CA4
    Label 15:  left CA1
    Label 16:  right CA1
    Label 17:  left subiculum
    Label 18:  right subiculum

    Preprocessing on the training data consisted of:
       * n4 bias correction,
       * affine registration to the "deep flash" template.
    which is performed on the input images if do_preprocessing = True.

    Arguments
    ---------
    t1 : ANTsImage
        raw or preprocessed 3-D T1-weighted brain image.

    t2 : ANTsImage
        Optional 3-D T2-weighted brain image for yassa parcellation.  If
        specified, it is assumed to be pre-aligned to the t1.

    which_parcellation : string --- "yassa"
        See above label descriptions.

    do_preprocessing : boolean
        See description above.

    use_rank_intensity : boolean
        If false, use histogram matching with cropped template ROI.  Otherwise,
        use a rank intensity transform on the cropped ROI.  Only for "yassa"
        parcellation.

    verbose : boolean
        Print progress to the screen.

    brain_mask : ANTsImage or None
        Precomputed brain mask of the input image (voxels > 0.5 are kept).  When given,
        brain extraction is skipped; compute it once with antstorch.brain_extraction
        and share it between applications.

    do_bias_correction : boolean
        Run N4 on the input(s) when do_preprocessing is True (set False if already corrected).

    backend : str, dict or None
        "ants" or "antstorch" for the internal N4 and template registration; a dict selects per
        operation (keys "n4", "registration").  None uses antstorch.set_default_backend(),
        then ANTSTORCH_BACKEND, then "antstorch".

    Returns
    -------
    List consisting of the segmentation image and probability images for
    each label and foreground.

    Example
    -------
    >>> image = ants.image_read("t1.nii.gz")
    >>> flash = deep_flash(image)
    """

    # --------------------------------
    # Early checks and options
    # --------------------------------
    if t1.dimension != 3:
        raise ValueError("Image dimension must be 3.")

    ################################
    #
    # Options temporarily taken from the user
    #
    ################################

    use_hierarchical_parcellation = True
    use_contralaterality = True

    ################################
    #
    # Preprocess input images
    #
    ################################

    t1_preprocessed = t1
    t1_mask = None
    t1_preprocessed_flipped = None

    # Load template(s)
    from ..utilities import brain_extraction
    from ..utilities import get_antstorch_data
    from ..utilities import get_pretrained_network
    from ..architectures import create_unet_model_3d
    from ..architectures import create_multihead_unet_model_3d
    from ..utilities.device_manager import get_default_device
    from ._cache import get_cached_data, get_cached_model
    from ._resample_ops import batch_apply_transforms_channels, relabel_segmentation_lut

    if device is None:
        device = get_default_device()   
    elif isinstance(device, str):
        device = torch.device(device)   

    def _batch_from_crops(
        t1_cropped, priors_list, image_size, use_contralaterality,
        t1_cropped_flipped=None, t2_cropped=None, t2_cropped_flipped=None
    ) -> np.ndarray:
        npri = len(priors_list)
        t2_flag = 1 if t2_cropped is not None else 0
        channel_size = 1 + t2_flag + npri
        N = 2 if use_contralaterality else 1
        batchX = np.zeros((N, *image_size, channel_size), dtype=np.float32)

        # channel 0: T1
        batchX[0, :, :, :, 0] = t1_cropped.numpy()
        if use_contralaterality and t1_cropped_flipped is not None:
            batchX[1, :, :, :, 0] = t1_cropped_flipped.numpy()

        # optional T2
        if t2_flag:
            batchX[0, :, :, :, 1] = t2_cropped.numpy()
            if use_contralaterality and t2_cropped_flipped is not None:
                batchX[1, :, :, :, 1] = t2_cropped_flipped.numpy()

        # priors stacked at end
        pri_start = channel_size - npri
        for i, p in enumerate(priors_list):
            arr = p.numpy()
            for j in range(N):
                batchX[j, :, :, :, pri_start + i] = arr

        return batchX

    def _predict_torch(model, batchX: np.ndarray, device):
        # NHWDC -> NCDHW
        with torch.no_grad():
            x = torch.from_numpy(np.transpose(batchX, (0, 4, 1, 2, 3))).to(device)
            out = model(x)
            if isinstance(out, (list, tuple)):
                main = out[0].detach().cpu().numpy()
                auxs = [y.detach().cpu().numpy() for y in out[1:]]
                return (main, *auxs)
            else:
                return (out.detach().cpu().numpy(),)

    t1_template = get_cached_data(
        ("template_image", "deepFlashTemplateT1SkullStripped"),
        lambda: ants.image_read(get_antstorch_data("deepFlashTemplateT1SkullStripped")),
    ).clone()

    template_transforms = None
    if do_preprocessing:
        if verbose:
            print("Preprocessing T1.")

        # Brain extraction
        if brain_mask is not None:
            t1_mask = ants.threshold_image(ants.image_clone(brain_mask, pixeltype='float'), 0.5, 1e9, 1, 0)
        else:
            probability_mask = brain_extraction(t1_preprocessed, modality="t1", device=device, verbose=verbose)
            t1_mask = ants.threshold_image(probability_mask, 0.5, 1, 1, 0)
        t1_preprocessed = t1_preprocessed * t1_mask

        # Bias correction
        if do_bias_correction:
            t1_preprocessed = run_n4(t1_preprocessed, t1_mask, shrink_factor=4, verbose=verbose,
                                     backend=backend, device=device)

        # Warp to template
        registration = run_registration(t1_template, t1_preprocessed,
                                        "antsRegistrationSyNQuickRepro[a]",
                                        backend=backend, device=device, verbose=verbose)
        template_transforms = dict(fwdtransforms=registration['fwdtransforms'],
                                   invtransforms=registration['invtransforms'])
        t1_preprocessed = registration['warpedmovout']

    if use_contralaterality:
        t1_preprocessed_array = t1_preprocessed.numpy()
        t1_preprocessed_array_flipped = np.flip(t1_preprocessed_array, axis=0)
        t1_preprocessed_flipped = ants.from_numpy(t1_preprocessed_array_flipped,
                                                  origin=t1_preprocessed.origin,
                                                  spacing=t1_preprocessed.spacing,
                                                  direction=t1_preprocessed.direction)

    t2_preprocessed = t2
    t2_preprocessed_flipped = None
    t2_template = None
    if t2 is not None:
        t2_template = ants.image_read(get_antstorch_data("deepFlashTemplateT2SkullStripped"))
        t2_template = ants.copy_image_info(t1_template, t2_template)

        if do_preprocessing:
            if verbose:
                print("Preprocessing T2.")

            # Use t1 mask
            t2_preprocessed = t2_preprocessed * t1_mask

            # Do bias correction
            if do_bias_correction:
                t2_preprocessed = run_n4(t2_preprocessed, t1_mask, shrink_factor=4, verbose=verbose,
                                         backend=backend, device=device)

            # Warp to template
            t2_preprocessed = ants.apply_transforms(fixed=t1_template,
                                                    moving=t2_preprocessed,
                                                    transformlist=template_transforms['fwdtransforms'],
                                                    verbose=verbose)

        if use_contralaterality:
            t2_preprocessed_array = t2_preprocessed.numpy()
            t2_preprocessed_array_flipped = np.flip(t2_preprocessed_array, axis=0)
            t2_preprocessed_flipped = ants.from_numpy(t2_preprocessed_array_flipped,
                                                      origin=t2_preprocessed.origin,
                                                      spacing=t2_preprocessed.spacing,
                                                      direction=t2_preprocessed.direction)

    ################################
    #
    # Initialize outputs and constants
    #
    ################################

    probability_images = list()
    labels = (0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18)
    image_size = (64, 64, 96)

    ################################
    #
    # Download spatial priors
    #
    ################################

    spatial_priors_file_name_path = get_antstorch_data("deepFlashPriors")
    spatial_priors = ants.image_read(spatial_priors_file_name_path)
    priors_image_list = ants.ndimage_to_list(spatial_priors)
    for i in range(len(priors_image_list)):
        priors_image_list[i] = ants.copy_image_info(t1_preprocessed, priors_image_list[i])

    labels_left = labels[1::2]
    priors_image_left_list = priors_image_list[1::2]
    
    probability_images_left = list()
    foreground_probability_images_left = list()
    lower_bound_left = (76, 74, 56)
    upper_bound_left = (140, 138, 152)
    priors_image_left_cropped_list  = [ants.crop_indices(p,  lower_bound_left,  upper_bound_left)  for p in priors_image_left_list]

    tmp_cropped = ants.crop_indices(t1_preprocessed, lower_bound_left, upper_bound_left)
    origin_left = tmp_cropped.origin

    spacing = tmp_cropped.spacing
    direction = tmp_cropped.direction

    t1_template_roi_left = ants.crop_indices(t1_template, lower_bound_left, upper_bound_left)
    t1_template_roi_left = (t1_template_roi_left - t1_template_roi_left.min()) / (t1_template_roi_left.max() - t1_template_roi_left.min()) * 2.0 - 1.0
    t2_template_roi_left = None
    if t2_template is not None:
        t2_template_roi_left = ants.crop_indices(t2_template, lower_bound_left, upper_bound_left)
        t2_template_roi_left = (t2_template_roi_left - t2_template_roi_left.min()) / (t2_template_roi_left.max() - t2_template_roi_left.min()) * 2.0 - 1.0

    labels_right = labels[2::2]
    priors_image_right_list = priors_image_list[2::2]

    probability_images_right = list()
    foreground_probability_images_right = list()
    lower_bound_right = (20, 74, 56)
    upper_bound_right = (84, 138, 152)
    priors_image_right_cropped_list = [ants.crop_indices(p,  lower_bound_right, upper_bound_right) for p in priors_image_right_list]

    tmp_cropped = ants.crop_indices(t1_preprocessed, lower_bound_right, upper_bound_right)
    origin_right = tmp_cropped.origin

    t1_template_roi_right = ants.crop_indices(t1_template, lower_bound_right, upper_bound_right)
    t1_template_roi_right = (t1_template_roi_right - t1_template_roi_right.min()) / (t1_template_roi_right.max() - t1_template_roi_right.min()) * 2.0 - 1.0
    t2_template_roi_right = None
    if t2_template is not None:
        t2_template_roi_right = ants.crop_indices(t2_template, lower_bound_right, upper_bound_right)
        t2_template_roi_right = (t2_template_roi_right - t2_template_roi_right.min()) / (t2_template_roi_right.max() - t2_template_roi_right.min()) * 2.0 - 1.0

    ################################
    #
    # Create model
    #
    ################################

    channel_size = 1 + len(labels_left)
    if t2 is not None:
        channel_size += 1

    number_of_classification_labels = 1 + len(labels_left)

    # 2) Create base u-net
    base_unet_model = create_unet_model_3d(
        input_channel_size=channel_size,
        number_of_outputs=number_of_classification_labels,
        number_of_filters=(32, 64, 96, 128, 256),
        convolution_kernel_size=(3, 3, 3),
        deconvolution_kernel_size=(2, 2, 2),
        pool_size=(2, 2, 2),
        strides=(2, 2, 2),
        dropout_rate=0.0,
        mode="classification",
        pad_crop="keras",
    )

    # 2) wrap for aux heads (penultimate features -> N times 1x1x1 conv)
    n_aux_heads = 3 if use_hierarchical_parcellation else 1

    unet_model = create_multihead_unet_model_3d(
        base_unet=base_unet_model,
        n_aux_heads=n_aux_heads,
        use_sigmoid=True,
        n_main_outputs=number_of_classification_labels,
    )

    # 3) warmup once so the wrapper materializes the heads
    with torch.no_grad():
        dummy = torch.zeros(1, channel_size, *image_size)
        _ = unet_model(dummy)

    # ---> CORRECTION: Allocation explicite du modèle sur le matériel cible <---
    unet_model = unet_model.to(device)

    ################################
    #
    # LEFT hemisphere
    #
    ################################

    # Determine network name
    network_name = 'deepFlashLeftT1'
    if t2 is not None:
        network_name = 'deepFlashLeftBoth'

    if use_hierarchical_parcellation:
        network_name += "Hierarchical"

    if use_rank_intensity:
        network_name += "_ri"

    if verbose:
        print("DeepFlash: retrieving model weights (left).")
    weights_file_name = get_pretrained_network(network_name + "_pytorch")
    
    # ---> CORRECTION: Chargement direct dans la mémoire du matériel cible <---
    state = torch.load(weights_file_name, map_location=device)
    
    missing, unexpected = unet_model.load_state_dict(state, strict=False)
    if verbose:
        print(f"[antstorch] load_state_dict: missing={len(missing)} unexpected={len(unexpected)}")

    unet_model.eval()

    if verbose:
        print("Prediction (left).")

    # Assemble batch for LEFT
    t1_cropped = ants.crop_indices(t1_preprocessed, lower_bound_left, upper_bound_left)
    if use_rank_intensity:
        t1_cropped_in = ants.rank_intensity(t1_cropped)
    else:
        t1_cropped_in = ants.histogram_match_image(t1_cropped, t1_template_roi_left, 255, 64, False)

    t1_cropped_flipped = None
    if use_contralaterality:
        t1_cropped_flipped = ants.crop_indices(t1_preprocessed_flipped, lower_bound_left, upper_bound_left)
        t1_cropped_flipped = ants.rank_intensity(t1_cropped_flipped) if use_rank_intensity else ants.histogram_match_image(t1_cropped_flipped, t1_template_roi_left, 255, 64, False)

    t2_cropped_in = None
    t2_cropped_flipped = None
    if t2 is not None:
        t2_cropped = ants.crop_indices(t2_preprocessed, lower_bound_left, upper_bound_left)
        t2_cropped_in = ants.rank_intensity(t2_cropped) if use_rank_intensity else ants.histogram_match_image(t2_cropped, t2_template_roi_left, 255, 64, False)
        if use_contralaterality:
            t2_cropped_flipped = ants.crop_indices(t2_preprocessed_flipped, lower_bound_left, upper_bound_left)
            t2_cropped_flipped = ants.rank_intensity(t2_cropped_flipped) if use_rank_intensity else ants.histogram_match_image(t2_cropped_flipped, t2_template_roi_left, 255, 64, False)

    batchX = _batch_from_crops(
        t1_cropped_in,
        priors_image_left_cropped_list,
        image_size,
        use_contralaterality,
        t1_cropped_flipped=t1_cropped_flipped,
        t2_cropped=t2_cropped_in,
        t2_cropped_flipped=t2_cropped_flipped,
    )

    pred_left = _predict_torch(unet_model, batchX, device=device)  # (main, aux1, aux2, aux3)

    ################################
    #
    # RIGHT hemisphere
    #
    ################################

    # Determine network name
    network_name = 'deepFlashRightT1'
    if t2 is not None:
        network_name = 'deepFlashRightBoth'

    if use_hierarchical_parcellation:
        network_name += "Hierarchical"

    if use_rank_intensity:
        network_name += "_ri"

    if verbose:
        print("DeepFlash: retrieving model weights (right).")
    weights_file_name = get_pretrained_network(network_name + "_pytorch")
    
    # ---> CORRECTION: Chargement direct dans la mémoire du matériel cible <---
    state = torch.load(weights_file_name, map_location=device)
    
    missing, unexpected = unet_model.load_state_dict(state, strict=False)
    if verbose:
        print(f"[antstorch] load_state_dict: missing={len(missing)} unexpected={len(unexpected)}")

    unet_model.eval()

    if verbose:
        print("Prediction (right).")

    # Assemble batch for RIGHT
    t1_cropped = ants.crop_indices(t1_preprocessed, lower_bound_right, upper_bound_right)
    if use_rank_intensity:
        t1_cropped_in = ants.rank_intensity(t1_cropped)
    else:
        t1_cropped_in = ants.histogram_match_image(t1_cropped, t1_template_roi_right, 255, 64, False)
    t1_cropped_flipped = None
    if use_contralaterality:
        t1_cropped_flipped = ants.crop_indices(t1_preprocessed_flipped, lower_bound_right, upper_bound_right)
        t1_cropped_flipped = ants.rank_intensity(t1_cropped_flipped) if use_rank_intensity else ants.histogram_match_image(t1_cropped_flipped, t1_template_roi_right, 255, 64, False)
    t2_cropped_in = None
    t2_cropped_flipped = None
    if t2 is not None:
        t2_cropped = ants.crop_indices(t2_preprocessed, lower_bound_right, upper_bound_right)
        t2_cropped_in = ants.rank_intensity(t2_cropped) if use_rank_intensity else ants.histogram_match_image(t2_cropped, t2_template_roi_right, 255, 64, False)
        if use_contralaterality:
            t2_cropped_flipped = ants.crop_indices(t2_preprocessed_flipped, lower_bound_right, upper_bound_right)
            t2_cropped_flipped = ants.rank_intensity(t2_cropped_flipped) if use_rank_intensity else ants.histogram_match_image(t2_cropped_flipped, t2_template_roi_right, 255, 64, False)

    batchX = _batch_from_crops(
        t1_cropped_in,
        priors_image_right_cropped_list,
        image_size,
        use_contralaterality,
        t1_cropped_flipped=t1_cropped_flipped,
        t2_cropped=t2_cropped_in,
        t2_cropped_flipped=t2_cropped_flipped,
    )

    pred_right = _predict_torch(unet_model, batchX, device=device)  # (main, aux1, aux2, aux3)

    ################################
    #
    # Decrop + average contralaterality in template space, then batch-warp once
    #
    ################################
    tpl_shape = tuple(int(s) for s in t1_preprocessed.shape)
    n_sub = len(labels_left)
    n_aux_out = len(pred_left) - 1

    sl_left = (
        slice(lower_bound_left[0], upper_bound_left[0]),
        slice(lower_bound_left[1], upper_bound_left[1]),
        slice(lower_bound_left[2], upper_bound_left[2]),
    )
    sl_right = (
        slice(lower_bound_right[0], upper_bound_right[0]),
        slice(lower_bound_right[1], upper_bound_right[1]),
        slice(lower_bound_right[2], upper_bound_right[2]),
    )
    sl_left_flipped = (
        slice(tpl_shape[0] - upper_bound_left[0], tpl_shape[0] - lower_bound_left[0]),
        sl_left[1],
        sl_left[2],
    )
    sl_right_flipped = (
        slice(tpl_shape[0] - upper_bound_right[0], tpl_shape[0] - lower_bound_right[0]),
        sl_right[1],
        sl_right[2],
    )

    # Channels: [7 left ROIs, 7 right ROIs, n_aux_out summed L+R foreground heads]
    tpl_channels = np.zeros((2 * n_sub + n_aux_out, *tpl_shape), dtype=np.float32)
    main_l = pred_left[0]
    main_r = pred_right[0]

    tpl_channels[0:n_sub, sl_left[0], sl_left[1], sl_left[2]] = main_l[0, 1 : 1 + n_sub]
    tpl_channels[n_sub : 2 * n_sub, sl_right[0], sl_right[1], sl_right[2]] = main_r[0, 1 : 1 + n_sub]

    if use_contralaterality:
        tpl_channels[0:n_sub, sl_right_flipped[0], sl_right_flipped[1], sl_right_flipped[2]] += np.flip(
            main_r[1, 1 : 1 + n_sub], axis=1
        )
        tpl_channels[0:n_sub] *= 0.5

        tpl_channels[n_sub : 2 * n_sub, sl_left_flipped[0], sl_left_flipped[1], sl_left_flipped[2]] += np.flip(
            main_l[1, 1 : 1 + n_sub], axis=1
        )
        tpl_channels[n_sub : 2 * n_sub] *= 0.5

    for k in range(n_aux_out):
        aux_l = pred_left[k + 1]
        aux_r = pred_right[k + 1]
        ch = 2 * n_sub + k
        if use_contralaterality:
            tpl_channels[ch, sl_left[0], sl_left[1], sl_left[2]] += 0.5 * aux_l[0, 0]
            tpl_channels[ch, sl_right_flipped[0], sl_right_flipped[1], sl_right_flipped[2]] += 0.5 * np.flip(
                aux_r[1, 0], axis=0
            )
            tpl_channels[ch, sl_right[0], sl_right[1], sl_right[2]] += 0.5 * aux_r[0, 0]
            tpl_channels[ch, sl_left_flipped[0], sl_left_flipped[1], sl_left_flipped[2]] += 0.5 * np.flip(
                aux_l[1, 0], axis=0
            )
        else:
            tpl_channels[ch, sl_left[0], sl_left[1], sl_left[2]] += aux_l[0, 0]
            tpl_channels[ch, sl_right[0], sl_right[1], sl_right[2]] += aux_r[0, 0]

    del pred_left, pred_right, main_l, main_r

    if do_preprocessing:
        inv_tx = list(template_transforms['invtransforms'])
        warped_all = batch_apply_transforms_channels(
            fixed=t1,
            moving_ref=t1_preprocessed,
            channels_xyz=tpl_channels,
            transformlist=inv_tx,
            whichtoinvert=[str(tx).lower().endswith((".mat", ".txt")) for tx in inv_tx],
            device=device,
        )
    else:
        warped_all = tpl_channels
    del tpl_channels

    warped_left = warped_all[0:n_sub]
    warped_right = warped_all[n_sub : 2 * n_sub]
    warped_fg = warped_all[2 * n_sub :]

    ################################
    #
    # Combine priors & convert to segmentation via NumPy argmax + LUT
    #
    ################################
    probs_fg_14 = np.empty((2 * n_sub, *t1.shape), dtype=np.float32)
    probs_fg_14[0::2] = warped_left
    probs_fg_14[1::2] = warped_right

    fg_sum = np.sum(probs_fg_14, axis=0)
    bg_prob = 1.0 - fg_sum

    seg_idx = np.where(fg_sum > bg_prob, np.argmax(probs_fg_14, axis=0) + 1, 0)
    relabeled_arr = relabel_segmentation_lut(seg_idx, labels, dtype=np.float32)
    relabeled_image = ants.from_numpy(
        relabeled_arr,
        origin=t1.origin,
        spacing=t1.spacing,
        direction=t1.direction,
    )

    probability_images.append(
        ants.from_numpy(
            np.ascontiguousarray(bg_prob),
            origin=t1.origin,
            spacing=t1.spacing,
            direction=t1.direction,
        )
    )
    for c in range(2 * n_sub):
        probability_images.append(
            ants.from_numpy(
                np.ascontiguousarray(probs_fg_14[c]),
                origin=t1.origin,
                spacing=t1.spacing,
                direction=t1.direction,
            )
        )

    foreground_probability_images = [
        ants.from_numpy(
            np.ascontiguousarray(warped_fg[k]),
            origin=t1.origin,
            spacing=t1.spacing,
            direction=t1.direction,
        )
        for k in range(n_aux_out)
    ]

    return_dict = {'segmentation_image' : relabeled_image,
                   'probability_images' : probability_images,
                   'medial_temporal_lobe_probability_image' : foreground_probability_images[0],
                   'other_region_probability_image' : foreground_probability_images[1],
                   'hippocampal_probability_image' : foreground_probability_images[2]
                    }
    return return_dict