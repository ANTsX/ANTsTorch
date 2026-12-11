from __future__ import annotations

import numpy as np
import ants
from ._cropping import crop_image_from_center_point
from .backend_ops import run_n4, run_registration
import torch
import torch.nn as nn

def cit168_labeling(t1,
                    brain_mask=None,
                    do_preprocessing=True,
                    do_bias_correction=None,
                    template_transforms=None,
                    return_transforms=False,
                    include_template_priors=True,
                    device=None,
                    verbose=False,
                    backend=None):
    """
    
    Perform CIT168 segmentation in T1 images using Pauli atlas (CIT168) 
    labels described in https://pubmed.ncbi.nlm.nih.gov/29664465/

                group_labels = [0,7,8,9,23,24,25,33,34]

                            group_labels = [0,1,2,5,6,17,18,21,22]

    The labeling is as follows:

    Label 1:   BN_STR_Pu_Left
    Labeļ 2:   BN_STR_Ca_Left
    Label 3:   BN_STR_NAC_Left.  (not modeled)
    Label 4:   EXA_Left          (not modeled)
    Label 5:   BN_GP_GPe_Left
    Label 6:   BN_GP_GPi_Left 
    Label 7:   MTg_SN_SNc_Left
    Label 8:   MTg_RN_Left
    Label 9:   MTg_SN_SNc_Left
    Label 10:  MTg_VTR_PBP_Left  (not modeled)
    Label 11:  MTg_VTR_VTA_Left  (not modeled)
    Label 12:  BN_GP_VeP_Left    (not modeled)
    Label 13:  THM_ETH_HN_Left   (not modeled)
    Label 14:  Die_HTH_Left      (not modeled)
    Label 15:  Die_HTH_MN_Left   (not modeled) 
    Label 16:  Die_STH_Left      (not modeled)
    Label 17:  BN_STR_Pu_Right
    Label 18:  BN_STR_Ca_Right
    Label 19:  BN_STR_NAC_Right  (not modeled)
    Label 20:  EXA_Right         (not modeled)
    Label 21:  BN_GP_GPe_Right
    Label 22:  BN_GP_GPi_Right
    Label 23:  MTg_SN_SNc_Right
    Label 24:  MTg_RN_Right
    Label 25:  MTg_SN_SNr_Right
    Label 26:  MTg_VTR_PBP_Right (not modeled)
    Label 27:  MTg_VTR_VTA_Right (not modeled)
    Label 28:  BN_GP_VeP_Right   (not modeled)
    Label 29:  THM_ETH_HN_Right  (not modeled)
    Label 30:  Die_HTH_Right     (not modeled)
    Label 31:  Die_HTH_MN_Right  (not modeled)
    Label 32:  Die_STH_Right     (not modeled)
    Label 33:  ReferenceRegion_Left
    Label 34:  ReferenceRegion_Right

    Preprocessing consists of:
       * n4 bias correction and
       * brain extraction
    
    Arguments
    ---------
    t1 : ANTsImage
        input image

    verbose : boolean
        Print progress to the screen.

    brain_mask : ANTsImage or None
        Precomputed brain mask of the input image (voxels > 0.5 are kept).  When given,
        brain extraction is skipped; compute it once with antstorch.brain_extraction
        and share it between applications.

    do_preprocessing : boolean
        Run N4 bias correction (False if the input is already bias corrected).

    backend : str, dict or None
        "ants" or "antstorch" for the internal N4 and template registration (including the preprocessing); a dict selects per
        operation (keys "n4", "denoise", "registration").  None uses antstorch.set_default_backend(),
        then ANTSTORCH_BACKEND, then "antstorch".

    Returns
    -------
    ANTs segmentation label and probability images.

    Example
    -------
    >>> seg = cit168_labeling(t1)
    """

    from ..utilities import get_pretrained_network
    from ..utilities import preprocess_brain_image
    from ..utilities import get_antstorch_data
    from ..architectures import create_unet_model_3d
    from ..utilities.device_manager import get_default_device, inference_context
    from ._cache import get_cached_data, get_cached_model
    from ._resample_ops import apply_transforms_single, batch_apply_transforms_channels

    if device is None:
        device = get_default_device()
    elif isinstance(device, str):
        device = torch.device(device)

    if t1.dimension != 3:
        raise ValueError("Image dimension must be 3.")

    def _build_cit168_templates():
        tpl = ants.image_read(get_antstorch_data("CIT168_T1w_700um_pad_adni"))
        tpl_s = ants.resample_image(tpl, [2, 2, 2])
        tpl_l = ants.resample_image(tpl, [0.5, 0.5, 0.5])
        tpl_seg = ants.image_read(get_antstorch_data("det_atlas_25_pad_LR_adni"))
        return tpl_s, tpl_l, tpl_seg

    _tpl_s_c, _tpl_l_c, _tpl_seg_c = get_cached_data(("cit168_templates_v1",), _build_cit168_templates)
    template_small = _tpl_s_c.clone()
    template_large = _tpl_l_c.clone()
    template_seg = _tpl_seg_c.clone()

    cropped_template_size = [160, 160, 112]

    template_transform_type = "antsRegistrationSyNQuickRepro[s]"

    ################################
    # Preprocess images
    ################################
    t1 = ants.image_clone(t1, pixeltype="float")
    run_bias = bool(do_preprocessing) if do_bias_correction is None else bool(do_bias_correction)

    t1_preprocessing = preprocess_brain_image(t1,
        truncate_intensity=[1e-4, 0.999],
        brain_extraction_modality=None if brain_mask is not None else "t1threetissue",
        brain_mask=brain_mask,
        template=None,
        do_bias_correction=run_bias,
        do_denoising=False,
        intensity_normalization_type='01',
        device=device,
        verbose=verbose,
        backend=backend)
                        
    t1_preprocessed = t1_preprocessing['preprocessed_image'] * t1_preprocessing['brain_mask']

    if template_transforms is not None:
        reg = {
            "fwdtransforms": list(template_transforms["fwdtransforms"]),
            "invtransforms": list(template_transforms["invtransforms"]),
        }
    else:
        reg = run_registration(
            template_small,
            t1_preprocessed,
            template_transform_type,
            backend=backend,
            device=device,
            verbose=verbose,
            in_memory_transforms=not bool(return_transforms),
        )
    fwd_aff = reg["fwdtransforms"][1]
    if isinstance(fwd_aff, ants.ANTsImage):
        t1_preprocessed = apply_transforms_single(
            fixed=template_large,
            moving=t1_preprocessed,
            transformlist=fwd_aff,
            interpolator="linear",
            device=device,
        )
    else:
        t1_preprocessed = ants.apply_transforms(
            fixed=template_large,
            moving=t1_preprocessed,
            transformlist=fwd_aff,
            interpolator="linear",
            singleprecision=True,
            verbose=verbose,
        )

    inv_warp_1 = reg["invtransforms"][1]
    if isinstance(inv_warp_1, ants.ANTsImage):
        template_priors = apply_transforms_single(
            fixed=t1_preprocessed,
            moving=template_seg,
            transformlist=inv_warp_1,
            interpolator="nearestNeighbor",
            device=device,
        )
    else:
        template_priors = ants.apply_transforms(
            fixed=t1_preprocessed,
            moving=template_seg,
            transformlist=inv_warp_1,
            interpolator="nearestNeighbor",
            singleprecision=True,
            verbose=verbose,
        )
                                            
    center_of_mass = list(ants.get_center_of_mass(ants.threshold_image(template_priors, 0, 0, 0, 1)))
    center_of_mass[1] = center_of_mass[1] + 10.0
    t1_cropped = crop_image_from_center_point(t1_preprocessed, center_of_mass, cropped_template_size)
    template_priors_cropped = crop_image_from_center_point(template_priors, center_of_mass, cropped_template_size)
     
    ################################
    # Build model and load weights
    ################################
    
    class CIT168Net(nn.Module):
        def __init__(self, unet0, unet1):
            super().__init__()
            self.unet0 = unet0
            self.unet1 = unet1
            
        def forward(self, x):
            out0 = self.unet0(x)
            if isinstance(out0, (list, tuple)): out0 = out0[0]
            # Concaténer le premier canal de l'entrée (T1) avec la sortie du U-Net 0
            next_in = torch.cat([x[:, 0:1, ...], out0], dim=1)
            out1 = self.unet1(next_in)
            if isinstance(out1, (list, tuple)): out1 = out1[0]
            return out1, out0

    group_specs = []
    cropped_channels_list = []

    for sn in [True, False]:
        if verbose:
            print("    CIT168: Creating model and loading weights. (sn=" + str(sn) + ")")

        if sn:
            group_labels = [0, 7, 8, 9, 23, 24, 25, 33, 34]
            cit168_weights = get_pretrained_network("deepCIT168_sn_pytorch")
        else:
            group_labels = [0, 1, 2, 5, 6, 17, 18, 21, 22]
            cit168_weights = get_pretrained_network("deepCIT168_pytorch")

        number_of_outputs = len(group_labels)
        number_of_channels = len(group_labels)

        def _build_cit168_net(
            n_ch=number_of_channels,
            n_out=number_of_outputs,
            wf=cit168_weights,
        ):
            unet0 = create_unet_model_3d(
                input_channel_size=n_ch,
                number_of_outputs=1,
                number_of_filters=(32, 64, 128, 256),
                convolution_kernel_size=(3, 3, 3),
                deconvolution_kernel_size=(2, 2, 2),
                pool_size=(2, 2, 2),
                strides=(2, 2, 2),
                dropout_rate=0.0,
                mode="sigmoid",
                additional_options=["nnUnetActivationStyle", "kerasDeconvolutionStyle"],
            )
            unet1 = create_unet_model_3d(
                input_channel_size=2,
                number_of_outputs=n_out,
                number_of_filters=(32, 64, 96, 128, 256),
                convolution_kernel_size=(3, 3, 3),
                deconvolution_kernel_size=(2, 2, 2),
                pool_size=(2, 2, 2),
                strides=(2, 2, 2),
                dropout_rate=0.0,
                mode="classification",
                additional_options=["nnUnetActivationStyle", "kerasDeconvolutionStyle"],
            )
            mdl = CIT168Net(unet0, unet1)
            state = torch.load(wf, map_location="cpu")
            mdl.load_state_dict(state, strict=True)
            mdl.eval()
            return mdl.to(device)

        unet_model = get_cached_model(("cit168_net", bool(sn), str(device)), _build_cit168_net)

        ################################
        # Do prediction
        ################################

        priors = ants.segmentation_to_one_hot(template_priors_cropped.numpy().astype('int'), 
                                              segmentation_labels=group_labels[1:len(group_labels)])
        
        # Formatage du batch PyTorch: [Batch, Channels, X, Y, Z]
        t1_arr = np.expand_dims(t1_cropped.numpy(), axis=0)
        priors_arr = np.moveaxis(priors, -1, 0)
        batchX = np.concatenate((t1_arr, priors_arr), axis=0)
        batchX = np.expand_dims(batchX, axis=0)

        if verbose:
            print("    CIT168: Model prediction.")
       
        with inference_context(device):
            x = torch.from_numpy(batchX).float().to(device)  # [1,C,D,H,W]
            out1, out0 = unet_model(x)
            pred1 = out1.float().cpu().numpy()
            pred0 = out0.float().cpu().numpy()

        group_specs.append(group_labels)
        cropped_channels_list.append(pred1[0, 1 : len(group_labels)])
        cropped_channels_list.append(pred0[0, 0:1])

    # Warp all 18 channels (2 groups x [8 probabilities + 1 foreground mask]) in a single batched pass
    all_cropped_channels = np.concatenate(cropped_channels_list, axis=0)
    del cropped_channels_list
    warped_all = batch_apply_transforms_channels(
        fixed=t1,
        moving_ref=t1_cropped,
        channels_xyz=all_cropped_channels,
        transformlist=reg['invtransforms'][0],
        whichtoinvert=[True],
        device=device,
    )
    del all_cropped_channels

    cit_arr = np.zeros(t1.shape, dtype=np.float32)
    ch_offset = 0
    for group_labels in group_specs:
        n_fg = len(group_labels) - 1
        grp_probs = warped_all[ch_offset : ch_offset + n_fg]
        grp_mask_prob = warped_all[ch_offset + n_fg]
        ch_offset += n_fg + 1

        mask_bool = (grp_mask_prob >= 0.5) & (grp_mask_prob <= 1.0)
        nz = np.nonzero(mask_bool)
        if nz[0].size == 0:
            continue

        bbox = tuple(
            slice(max(0, int(c.min()) - 1), min(int(t1.shape[d]), int(c.max()) + 2))
            for d, c in enumerate(nz)
        )
        sub_mask = mask_bool[bbox]
        sub_seg = np.zeros(sub_mask.shape, dtype=np.int32)
        sub_seg[sub_mask] = np.argmax(grp_probs[(slice(None), *bbox)][:, sub_mask], axis=0) + 1

        sub_out = cit_arr[bbox]
        for i in range(1, len(group_labels)):
            lab_mask = sub_seg == i
            if not np.any(lab_mask):
                continue
            if group_labels[i] < 33:
                comp_img = ants.iMath_get_largest_component(
                    ants.from_numpy(lab_mask.astype(np.float32)), 1
                )
                lab_mask = comp_img.numpy() > 0
            sub_out[lab_mask] += float(group_labels[i])

    del warped_all
    cit168_segmentation_image = ants.from_numpy(
        cit_arr,
        origin=t1.origin,
        spacing=t1.spacing,
        direction=t1.direction,
    )

    if include_template_priors:
        # Fill the 18 Pauli CIT168 nuclei not modeled by the two 9-class UNets
        # (NAC=3/19, EXA=4/20, PBP=10/26, VTA=11/27, VeP=12/28, HN=13/29,
        # HTH=14/30, MN=15/31, STH=16/32) from the SyN-warped det_atlas_25_pad_LR_adni
        # template segmentation where the UNet segmentation is background (0).
        unmodeled_labels = (
            3, 4, 10, 11, 12, 13, 14, 15, 16,
            19, 20, 26, 27, 28, 29, 30, 31, 32,
        )
        inv_txs = reg["invtransforms"]
        inv_flags = [
            not isinstance(tx, ants.ANTsImage) and str(tx).endswith(".mat")
            for tx in inv_txs
        ]
        if any(isinstance(tx, ants.ANTsImage) for tx in inv_txs):
            warped_template_seg = apply_transforms_single(
                fixed=t1,
                moving=template_seg,
                transformlist=inv_txs,
                whichtoinvert=inv_flags,
                interpolator="genericLabel",
                device=device,
            )
        else:
            warped_template_seg = ants.apply_transforms(
                fixed=t1,
                moving=template_seg,
                transformlist=inv_txs,
                whichtoinvert=inv_flags,
                interpolator="genericLabel",
                singleprecision=True,
                verbose=verbose,
            )
        cit_arr = cit168_segmentation_image.numpy()
        prior_arr = np.rint(warped_template_seg.numpy()).astype(cit_arr.dtype)
        fill_mask = (cit_arr == 0) & np.isin(prior_arr, unmodeled_labels)
        if np.any(fill_mask):
            cit_arr = cit_arr.copy()
            cit_arr[fill_mask] = prior_arr[fill_mask]
            cit168_segmentation_image = ants.copy_image_info(
                cit168_segmentation_image, ants.from_numpy(cit_arr)
            )

    if return_transforms:
        return {
            "segmentation_image": cit168_segmentation_image,
            "template_transforms": {
                "fwdtransforms": list(reg["fwdtransforms"]),
                "invtransforms": list(reg["invtransforms"]),
            },
        }
    return cit168_segmentation_image
