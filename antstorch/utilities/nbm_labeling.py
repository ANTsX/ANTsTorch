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


def _fast_get_mask(image: "ants.ANTsImage", cleanup: int = 2) -> "ants.ANTsImage":
    """Exact bounding-box-cropped counterpart to ``ants.get_mask(image, cleanup=cleanup)``."""
    img_f = image if image.pixeltype == "float" else image.clone("float")
    arr = img_f.numpy()
    low_thresh = float(img_f.mean())
    high_thresh = float(img_f.max())
    thr_bool = (arr >= low_thresh) & (arr <= high_thresh)
    c = int(cleanup)
    if c <= 0 or not np.any(thr_bool):
        return ants.copy_image_info(image, ants.from_numpy(thr_bool.astype(np.float32)))

    ndim = arr.ndim
    pad = c + 2
    lo = []
    hi = []
    for d in range(ndim):
        other_axes = tuple(j for j in range(ndim) if j != d)
        nz_d = np.flatnonzero(thr_bool.any(axis=other_axes))
        lo.append(max(0, int(nz_d[0]) - pad))
        hi.append(min(int(arr.shape[d]), int(nz_d[-1]) + pad + 1))
    sl = tuple(slice(lo[d], hi[d]) for d in range(ndim))

    sub_img = ants.from_numpy(np.ascontiguousarray(thr_bool[sl], dtype=np.float32))
    m_sub = ants.iMath(sub_img, "ME", c)
    m_sub = ants.iMath(m_sub, "GetLargestComponent")
    m_sub = ants.iMath(m_sub, "MD", c)
    m_sub = ants.iMath(m_sub, "FillHoles").threshold_image(1, 2)
    while (m_sub.min() == m_sub.max()) and (c > 0):
        c -= 1
        m_sub = sub_img.clone()
        if c > 0:
            m_sub = ants.iMath(m_sub, "ME", c)
            m_sub = ants.iMath(m_sub, "MD", c)
            m_sub = ants.iMath(m_sub, "FillHoles").threshold_image(1, 2)

    out = np.zeros(arr.shape, dtype=np.float32)
    out[sl] = m_sub.numpy()
    return ants.copy_image_info(image, ants.from_numpy(out))


def _fast_rank_intensity(
    x: "ants.ANTsImage",
    mask: "ants.ANTsImage | None" = None,
    get_mask: bool = True,
    device=None,
) -> "ants.ANTsImage":
    """Vectorized PyTorch counterpart to ``ants.rank_intensity(x, mask=mask, get_mask=get_mask, method='max')``.

    Partitions zero background voxels out of the sort and evaluates exact ``method='max'`` tie-aware
    cumulative ranks via ``torch.searchsorted(..., right=True)`` and exact ``iMath('Normalize')`` scaling.
    """
    if not getattr(ants.rank_intensity, "__module__", "").startswith("ants"):
        if mask is None and get_mask:
            return ants.rank_intensity(x)
        return ants.rank_intensity(x, mask=mask, get_mask=get_mask)

    from .device_manager import get_default_device

    if device is None:
        dev = get_default_device()
    elif isinstance(device, str):
        dev = torch.device(device)
    else:
        dev = device

    eff_mask = mask
    if eff_mask is None and get_mask:
        eff_mask = _fast_get_mask(x)

    if eff_mask is not None:
        m_np = eff_mask.numpy().astype(np.float32, copy=False)
        prod_img = x * eff_mask
        v = prod_img.numpy().ravel()
    else:
        m_np = None
        v = x.numpy().ravel()

    n_tot = int(v.size)
    if n_tot == 0 or not np.all(np.isfinite(v)):
        return ants.rank_intensity(x, mask=mask, get_mask=get_mask)

    pos_mask = v > 0
    neg_mask = v < 0
    n_pos = int(np.count_nonzero(pos_mask))
    n_neg = int(np.count_nonzero(neg_mask))
    n_zero = n_tot - n_pos - n_neg

    # torch.float64 is unsupported on MPS; float32 preserves exact values when x is float32
    sort_dtype = torch.float32 if (v.dtype == np.float32 or dev.type == "mps") else torch.float64

    v_neg = None
    neg_sorted = None
    v_pos = None
    pos_sorted = None

    with torch.no_grad():
        if n_neg > 0:
            v_neg = torch.from_numpy(np.ascontiguousarray(v[neg_mask])).to(device=dev, dtype=sort_dtype)
            neg_sorted, _ = torch.sort(v_neg)
            c_min = int(torch.searchsorted(neg_sorted, neg_sorted[0:1], right=True).item())
        elif n_zero > 0:
            c_min = n_zero
        else:
            v_pos = torch.from_numpy(np.ascontiguousarray(v[pos_mask])).to(device=dev, dtype=sort_dtype)
            pos_sorted, _ = torch.sort(v_pos)
            c_min = int(torch.searchsorted(pos_sorted, pos_sorted[0:1], right=True).item())

        denom = float(n_tot - c_min)
        out_flat = np.empty(n_tot, dtype=np.float32)
        if denom <= 0.0:
            out_flat.fill(0.0)
        else:
            inv_denom = 1.0 / denom
            if n_zero > 0:
                out_flat.fill(np.float32((n_neg + n_zero - c_min) * inv_denom))
            if n_neg > 0:
                ranks_neg = torch.searchsorted(neg_sorted, v_neg, right=True).cpu().numpy().astype(np.float64)
                out_flat[neg_mask] = ((ranks_neg - float(c_min)) * inv_denom).astype(np.float32)
                del v_neg, neg_sorted, ranks_neg
            if n_pos > 0:
                if v_pos is None:
                    v_pos = torch.from_numpy(np.ascontiguousarray(v[pos_mask])).to(
                        device=dev, dtype=sort_dtype
                    )
                    pos_sorted, _ = torch.sort(v_pos)
                ranks_pos = torch.searchsorted(pos_sorted, v_pos, right=True).cpu().numpy().astype(np.float64)
                offset = float(n_neg + n_zero - c_min)
                out_flat[pos_mask] = ((ranks_pos + offset) * inv_denom).astype(np.float32)
                del v_pos, pos_sorted, ranks_pos

    out_arr = out_flat.reshape(x.shape)
    if m_np is not None:
        out_arr *= m_np
    return ants.copy_image_info(x, ants.from_numpy(out_arr))


def nbm_labeling(t1,
                 brain_mask=None,
                 do_bias_correction=True,
                 template_transforms=None,
                 device=None,
                 verbose=False,
                 backend=None,
                 return_probability_images: bool = True):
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
        tpl = _fast_rank_intensity(tpl, device=device)
        tpl_seg = ants.image_read(get_antstorch_data("CIT168_basal_forebrain_adni"))
        tpl_seg_masked = ants.mask_image(tpl_seg, tpl_seg, center_of_mass_labels, binarize=True)
        com = tuple(float(c) for c in ants.get_center_of_mass(tpl_seg_masked))
        c_idx = np.round(ants.transform_physical_point_to_index(tpl, com))
        for k in range(3):
            c_idx[k] = min(max(c_idx[k], 0), int(tpl.shape[k]) - 1)
        start_idx = (c_idx.astype(int) - (np.asarray(cropped_template_size) - 1) // 2).tolist()
        crop_lo = tuple(max(0, int(start_idx[k])) for k in range(3))
        crop_hi = tuple(min(int(tpl.shape[k]), int(start_idx[k] + cropped_template_size[k])) for k in range(3))
        dst_lo = tuple(int(crop_lo[k] - start_idx[k]) for k in range(3))
        patch_ref = ants.make_image(list(cropped_template_size))
        patch_ref.set_spacing(tpl.spacing)
        patch_ref.set_direction(tpl.direction)
        patch_ref.set_origin(tuple(ants.transform_index_to_physical_point(tpl, start_idx)))
        return tpl, com, crop_lo, crop_hi, dst_lo, patch_ref

    template, center_of_mass, _nbm_crop_lo, _nbm_crop_hi, _nbm_dst_lo, _nbm_patch_ref = get_cached_data(
        ("nbm_labeling_static_v2", which_template, cropped_template_size), _build_nbm_static_assets
    )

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

    t1_preprocessed = _fast_rank_intensity(t1_preprocessed, device=device)

    if (
        t1_preprocessed.shape == template.shape
        and ants.image_physical_space_consistency(t1_preprocessed, template)
    ):
        crop_arr = np.zeros(cropped_template_size, dtype=np.float32)
        src_sl = tuple(slice(_nbm_crop_lo[k], _nbm_crop_hi[k]) for k in range(3))
        dst_sl = tuple(
            slice(_nbm_dst_lo[k], _nbm_dst_lo[k] + (_nbm_crop_hi[k] - _nbm_crop_lo[k]))
            for k in range(3)
        )
        crop_arr[dst_sl] = t1_preprocessed.numpy()[src_sl]
        t1_cropped = ants.copy_image_info(_nbm_patch_ref, ants.from_numpy(crop_arr))
    else:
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
    batch_arr = np.ascontiguousarray(np.stack([t1_arr, t1_arr_flipped], axis=0)[:, None, ...])

    with inference_context(device):
        x_batch = torch.from_numpy(batch_arr).to(device=device, dtype=torch.float32)
        out1_batch, _ = unet_model(x_batch)
        pred1 = out1_batch.float().cpu().numpy()
        del x_batch, out1_batch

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
        from ._resample_ops import (
            batch_apply_transforms_channels,
            compute_linear_moving_box_in_fixed,
        )

        inv_flags = [True] * len(invtransforms)
        native_bbox = (
            None
            if return_probability_images
            else compute_linear_moving_box_in_fixed(
                fixed=t1,
                moving_ref=t1_cropped,
                moving_lo=(0.0, 0.0, 0.0),
                moving_hi=tuple(float(s) for s in t1_cropped.shape),
                transformlist=invtransforms,
                whichtoinvert=inv_flags,
            )
        )
        warped_probs = batch_apply_transforms_channels(
            fixed=t1,
            moving_ref=t1_cropped,
            channels_xyz=np.stack(cropped_probs, axis=0),
            transformlist=invtransforms,
            whichtoinvert=inv_flags,
            device=device,
            interpolator="linear",
            return_ants_images=False,
            fixed_bbox=native_bbox,
        )
        if return_probability_images:
            probability_images = [
                ants.from_numpy_like(np.ascontiguousarray(warped_probs[i]), t1)
                for i in range(len(nbm_labels))
            ]
            segmentation_matrix = np.argmax(warped_probs, axis=0).astype(np.float32)
        else:
            probability_images = None
            if native_bbox is None:
                segmentation_matrix = np.argmax(warped_probs, axis=0).astype(np.float32)
            else:
                segmentation_matrix = np.zeros(t1.shape, dtype=np.float32)
                if warped_probs.size > 0:
                    segmentation_matrix[native_bbox] = np.argmax(warped_probs, axis=0).astype(
                        np.float32
                    )
    else:
        warped_imgs = [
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
        warped_probs = np.stack([im.numpy() for im in warped_imgs], axis=0)
        segmentation_matrix = np.argmax(warped_probs, axis=0).astype(np.float32)
        probability_images = warped_imgs if return_probability_images else None

    segmentation_image = ants.from_numpy_like(np.ascontiguousarray(segmentation_matrix), t1)

    return_dict = {'segmentation_image' : segmentation_image,
                   'probability_images' : probability_images}
    return return_dict