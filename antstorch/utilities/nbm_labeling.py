from __future__ import annotations

import os
import numpy as np
import ants
from ._cropping import crop_image_from_center_point
from ._resample_ops import apply_transforms_prefer_torch
import torch
import torch.nn as nn


class _NBMNet(nn.Module):
    def __init__(self, unet0, unet1):
        super().__init__()
        self.unet0 = unet0
        self.unet1 = unet1

    def forward(self, x):
        out0 = self.unet0(x)
        if isinstance(out0, (list, tuple)):
            out0 = out0[0]
        next_in = torch.cat([x, out0], dim=1)
        out1 = self.unet1(next_in)
        if isinstance(out1, (list, tuple)):
            out1 = out1[0]
        return out1, out0

def nbm_labeling(t1,
                 brain_mask=None,
                 do_bias_correction=True,
                 template_transforms=None,
                 device=None,
                 verbose=False,
                 backend=None):
    """
    Perform CH13 and Nucleaus basalis of Meynert (NBM) segmentation in 
    T1 images using Avants labels.

    The labeling is as follows:

    Label 1: CH13_left
    Label 2: CH13_right
    Label 3: NBM_left_ant
    Label 4: NBM_left_mid
    Label 5: NBM_left_pos
    Label 6: NBM_right_ant
    Label 7: NBM_right_mid
    Label 8: NBM_right_pos
    
    Preprocessing consists of:
       * n4 bias correction and
       * brain extraction

    Arguments
    ---------
    t1 : ANTsImage
        input 3-D T1-weighted image.

    device : torch.device or string, optional
        Defaults to antstorch's default device.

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
    """

    from ..utilities import get_pretrained_network
    from ..utilities import preprocess_brain_image
    from ..utilities import get_antstorch_data
    from ..architectures import create_unet_model_3d
    from ..utilities.device_manager import get_default_device, inference_context
    from ._cache import get_cached_data, get_cached_model

    if device is None:
        device = get_default_device()
    elif isinstance(device, str):
        device = torch.device(device)

    if t1.dimension != 3:
        raise ValueError("Image dimension must be 3.")

    which_template = "CIT168_T1w_700um_pad_adni"
    template_transform_type = "antsRegistrationSyNReproQuick[a]"
    center_of_mass_labels = (1, 2, 3, 4)
    cropped_template_size = (144, 96, 64)

    def _build_nbm_static_assets():
        tpl = ants.image_read(get_antstorch_data(which_template))
        tpl = ants.rank_intensity(tpl)
        tpl_seg = ants.image_read(get_antstorch_data("CIT168_basal_forebrain_adni"))
        tpl_seg_masked = ants.mask_image(tpl_seg, tpl_seg, center_of_mass_labels, binarize=True)
        com = tuple(float(c) for c in ants.get_center_of_mass(tpl_seg_masked))
        return tpl, com

    template, center_of_mass = get_cached_data(("nbm_labeling_static_v1", which_template), _build_nbm_static_assets)

    ################################
    # Preprocess images
    ################################
    t1 = ants.image_clone(t1, pixeltype="float")
    t1 = ants.iMath(t1, "Normalize")

    if template_transforms is not None and brain_mask is not None:
        t1_mask = ants.threshold_image(
            ants.image_clone(brain_mask, pixeltype="float"), 0.5, 1e9, 1, 0
        )
        t1_brain = ants.iMath(t1 * t1_mask, "TruncateIntensity", 1e-4, 0.999)
        t1_preprocessed = apply_transforms_prefer_torch(
            fixed=template,
            moving=t1_brain,
            transformlist=template_transforms["fwdtransforms"],
            interpolator="linear",
            singleprecision=True,
            device=device,
            verbose=verbose,
        )
        invtransforms = template_transforms["invtransforms"]
    else:
        t1_preprocessing = preprocess_brain_image(t1,
            truncate_intensity=[1e-4, 0.999],
            brain_extraction_modality="t1threetissue",
            template=which_template,
            template_transform_type=template_transform_type,
            do_bias_correction=do_bias_correction,
            do_denoising=False,
            brain_mask=brain_mask,
            device=device,
            verbose=verbose,
            backend=backend)
        t1_preprocessed = t1_preprocessing["preprocessed_image"] * t1_preprocessing["brain_mask"]
        invtransforms = t1_preprocessing["template_transforms"]["invtransforms"]

    t1_preprocessed = ants.rank_intensity(t1_preprocessed)

    t1_cropped = crop_image_from_center_point(t1_preprocessed, center_of_mass, cropped_template_size)

    ################################
    # Build model and load weights
    ################################

    nbm_lateral_labels = (0,)
    nbm_lateral_left_labels = (1, 3, 4, 5)
    nbm_lateral_right_labels = (2, 6, 7, 8)

    labels = sorted((*nbm_lateral_labels, *nbm_lateral_left_labels, *nbm_lateral_right_labels))
    number_of_outputs = len(labels)
    channel_size = 1

    if verbose:
        print("    NBM: Creating model and loading weights.")

    def _build_nbm_model():
        u0 = create_unet_model_3d(input_channel_size=channel_size,
                                  number_of_outputs=1,
                                  number_of_filters=(32, 64, 128, 256),
                                  convolution_kernel_size=(3, 3, 3),
                                  deconvolution_kernel_size=(2, 2, 2),
                                  pool_size=(2, 2, 2), strides=(2, 2, 2),
                                  dropout_rate=0.0,
                                  mode="sigmoid",
                                  additional_options=["nnUnetActivationStyle", "kerasDeconvolutionStyle"])

        u1 = create_unet_model_3d(input_channel_size=2,
                                  number_of_outputs=number_of_outputs,
                                  number_of_filters=(32, 64, 96, 128, 256),
                                  convolution_kernel_size=(3, 3, 3),
                                  deconvolution_kernel_size=(2, 2, 2),
                                  pool_size=(2, 2, 2), strides=(2, 2, 2),
                                  dropout_rate=0.0,
                                  mode="classification",
                                  additional_options=["nnUnetActivationStyle", "kerasDeconvolutionStyle"])

        mdl = _NBMNet(u0, u1).to(device=device, dtype=torch.float32)

        nbm_weights = os.path.expanduser("~/.antstorch/deep_nbm_rank_pytorch.pt")
        if not os.path.exists(nbm_weights):
            nbm_weights = get_pretrained_network("deep_nbm_rank_pytorch")

        state = torch.load(nbm_weights, map_location="cpu")
        mdl.load_state_dict(state, strict=True)
        mdl.eval()
        return mdl

    unet_model = get_cached_model(("deep_nbm_rank_pytorch", str(device)), _build_nbm_model)

    ################################
    # Do prediction and normalize
    ################################

    if verbose:
        print("    NBM: Model prediction using isolated and contiguous memory batches.")

    t1_arr = np.asarray(t1_cropped.numpy(), dtype=np.float32)
    t1_arr_flipped = np.ascontiguousarray(np.flip(t1_arr, axis=0), dtype=np.float32)

    with inference_context(device):
        x1 = torch.from_numpy(np.ascontiguousarray(t1_arr[None, None, ...])).to(device=device, dtype=torch.float32)
        out1_1, _ = unet_model(x1)
        p1 = out1_1.float().cpu().numpy()
        del x1, out1_1

        x2 = torch.from_numpy(t1_arr_flipped[None, None, ...]).to(device=device, dtype=torch.float32)
        out1_2, _ = unet_model(x2)
        p2 = out1_2.float().cpu().numpy()
        del x2, out1_2

        pred1 = np.concatenate([p1, p2], axis=0)

    nbm_labels = sorted((*nbm_lateral_labels, *nbm_lateral_left_labels, *nbm_lateral_right_labels))
    cropped_probs = []

    for label in nbm_labels:
        if label == 0:
            probability_array = pred1[0, 0, :, :, :]
            probability_array_flipped = np.flip(pred1[1, 0, :, :, :], axis=0)
        else:
            label_index = nbm_labels.index(label)
            probability_array = pred1[0, label_index, :, :, :]
            if label in nbm_lateral_left_labels:
                left_index = nbm_lateral_left_labels.index(label)
                right_label = nbm_lateral_right_labels[left_index]
                label_flipped_index = nbm_labels.index(right_label)
            else:
                right_index = nbm_lateral_right_labels.index(label)
                left_label = nbm_lateral_left_labels[right_index]
                label_flipped_index = nbm_labels.index(left_label)
            probability_array_flipped = np.flip(pred1[1, label_flipped_index, :, :, :], axis=0)

        cropped_probs.append((0.5 * (probability_array + probability_array_flipped)).astype(np.float32, copy=False))

    if getattr(ants.apply_transforms, "__module__", "").startswith("ants"):
        from ._resample_ops import batch_apply_transforms_channels

        warped_probs = batch_apply_transforms_channels(
            fixed=t1,
            moving_ref=t1_cropped,
            channels_xyz=np.stack(cropped_probs, axis=0),
            transformlist=invtransforms,
            whichtoinvert=[True] * len(invtransforms),
            device=device,
            interpolator="linear",
            return_ants_images=False,
        )
        probability_images = [
            ants.from_numpy_like(np.ascontiguousarray(warped_probs[i]), t1)
            for i in range(len(nbm_labels))
        ]
    else:
        probability_images = [
            ants.apply_transforms(
                fixed=t1,
                moving=ants.from_numpy_like(np.ascontiguousarray(arr), t1_cropped),
                transformlist=invtransforms,
                whichtoinvert=[True] * len(invtransforms),
                interpolator="linear",
                singleprecision=True,
                verbose=verbose,
            )
            for arr in cropped_probs
        ]
        warped_probs = np.stack([im.numpy() for im in probability_images], axis=0)

    segmentation_matrix = np.argmax(warped_probs, axis=0).astype(np.float32)
    segmentation_image = ants.from_numpy_like(np.ascontiguousarray(segmentation_matrix), t1)

    return_dict = {'segmentation_image' : segmentation_image,
                   'probability_images' : probability_images}
    return return_dict