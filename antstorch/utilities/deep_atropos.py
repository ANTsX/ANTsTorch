import numpy as np
import ants
import torch

def deep_atropos(
    t1,
    do_preprocessing=True,
    do_bias_correction=True,
    brain_mask=None,
    template_transforms=None,
    device=None,
    verbose=False,
    backend=None,
):
    """
    Six-tissue segmentation.

    Perform Atropos-style six tissue segmentation using deep learning.

    The labeling is as follows:
    Label 0 :  background
    Label 1 :  CSF
    Label 2 :  gray matter
    Label 3 :  white matter
    Label 4 :  deep gray matter
    Label 5 :  brain stem
    Label 6 :  cerebellum

    Preprocessing on the training data consisted of:
       * n4 bias correction,
       * denoising,
       * brain extraction, and
       * affine registration to MNI.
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

    brain_mask : ANTsImage or None
        Precomputed brain mask of the input image (voxels > 0.5 are kept).  When given,
        brain extraction is skipped; compute it once with antstorch.brain_extraction
        and share it between applications.

    backend : str, dict or None
        "ants" or "antstorch" for the internal N4 and template registration;
        a dict selects per operation (keys "n4", "registration").  None uses
        antstorch.set_default_backend(), then ANTSTORCH_BACKEND, then "antstorch".

    Returns
    -------
    Dictionary consisting of the segmentation image and probability images for
    each label.

    Example
    -------
    >>> image = ants.image_read("t1.nii.gz")
    >>> flash = deep_atropos(image)
    """

    # Local imports to avoid heavy deps at module import time
    from ..architectures import create_unet_model_3d as _create_unet_model_3d
    from ..utilities import get_antstorch_data as _get_antstorch_data
    from ..utilities import get_pretrained_network as _get_pretrained_network
    from ..utilities import brain_extraction as _brain_extraction
    from ..utilities.device_manager import get_default_device, inference_context
    from ._cache import get_cached_data, get_cached_model
    from ._resample_ops import apply_transforms_prefer_torch
    from .backend_ops import run_n4, run_registration

    if device is None:
        device = get_default_device()   
    elif isinstance(device, str):
        device = torch.device(device)   

    if not isinstance(t1, list):
        raise ValueError("This antstorch implementation only handles the list-input branch ([T1, T2, FA]).")

    if len(t1) != 3:
        raise ValueError("Length of input list must be 3.  Input images are (in order): [T1, T2, FA]. "
                         "Use None as a placeholder for missing modalities.")

    if t1[0] is None:
        raise ValueError("T1 modality must be specified.")

    # Decide which network variant to use based on provided modalities
    which_network = ""
    input_images = [t1[0]]
    if t1[1] is not None and t1[2] is not None:
        which_network = "t1_t2_fa"
        input_images.append(t1[1])
        input_images.append(t1[2])
    elif t1[1] is not None:
        which_network = "t1_t2"
        input_images.append(t1[1])
    elif t1[2] is not None:
        which_network = "t1_fa"
        input_images.append(t1[2])
    else:
        which_network = "t1"

    if verbose:
        print("Prediction using", which_network)

    # ----------------------------
    # Preprocessing
    # ----------------------------
    def truncate_image_intensity(image, truncate_values=(0.01, 0.99)):
        truncated = ants.image_clone(image)
        q = (truncated.quantile(truncate_values[0]), truncated.quantile(truncate_values[1]))
        truncated[image < q[0]] = q[0]
        truncated[image > q[1]] = q[1]
        return truncated

    patch_size = (192, 224, 192)

    def _build_hcp_static_assets():
        t1_tpl = ants.image_read(_get_antstorch_data("hcpinterT1Template"))
        tpl_mask = ants.image_read(_get_antstorch_data("hcpinterTemplateBrainMask"))
        tpl_seg = ants.image_read(_get_antstorch_data("hcpinterTemplateBrainSegmentation"))
        t1_tpl_masked = t1_tpl * tpl_mask
        s_len = (
            t1_tpl_masked.shape[0] - patch_size[0],
            t1_tpl_masked.shape[1] - patch_size[1],
            t1_tpl_masked.shape[2] - patch_size[2],
        )
        priors_patches = []
        for idx_p in range(6):
            pr = ants.threshold_image(tpl_seg, idx_p + 1, idx_p + 1, 1, 0)
            pr_sm = ants.smooth_image(pr, 1.0)
            priors_patches.append(
                ants.extract_image_patches(
                    pr_sm,
                    patch_size=patch_size,
                    max_number_of_patches="all",
                    stride_length=s_len,
                    return_as_array=True,
                )
            )
        return t1_tpl_masked, s_len, priors_patches

    hcp_t1_cached, stride_length, prior_patches = get_cached_data(("deep_atropos_hcp_static", patch_size), _build_hcp_static_assets)
    hcp_t1_template = hcp_t1_cached.clone()

    reg = None
    t1_mask = None
    preprocessed_images = []
    if do_preprocessing:
        for i, img in enumerate(input_images):
            truncated_img = truncate_image_intensity(img)
            if do_bias_correction:
                n4 = run_n4(
                    truncated_img,
                    img * 0 + 1,
                    convergence={'iters': [50, 50, 50, 50], 'tol': 0.0},
                    rescale_intensities=True,
                    verbose=verbose,
                    backend=backend,
                    device=device
                )
            else:
                n4 = truncated_img
            if i == 0:
                if brain_mask is not None:
                    t1_mask = ants.threshold_image(brain_mask, 0.5, 1e9, 1, 0)
                else:
                    t1_bext = _brain_extraction(input_images[0], modality="t1threetissue", device=device, verbose=verbose)
                    t1_mask = ants.threshold_image(t1_bext['segmentation_image'], 1, 1, 1, 0)
                n4 = n4 * t1_mask
                if template_transforms is not None:
                    reg = {
                        "fwdtransforms": list(template_transforms["fwdtransforms"]),
                        "invtransforms": list(template_transforms["invtransforms"]),
                    }
                    warped_t1 = apply_transforms_prefer_torch(
                        hcp_t1_template,
                        n4,
                        transformlist=reg["fwdtransforms"],
                        device=device,
                        verbose=verbose,
                    )
                    preprocessed_images.append(warped_t1)
                else:
                    reg = run_registration(hcp_t1_template, n4,
                                           "antsRegistrationSyNQuick[a]",
                                           backend=backend, device=device,
                                           verbose=verbose)
                    preprocessed_images.append(reg['warpedmovout'])
            else:
                n4 = n4 * t1_mask
                n4 = apply_transforms_prefer_torch(
                    hcp_t1_template,
                    n4,
                    transformlist=reg['fwdtransforms'],
                    device=device,
                    verbose=verbose,
                )
                preprocessed_images.append(n4)
            preprocessed_images[i] = ants.iMath_normalize(preprocessed_images[i])
    else:
        # Inputs are already preprocessed: only normalize (and nothing is warped back below).
        for img in input_images:
            preprocessed_images.append(ants.iMath_normalize(img))

    # ----------------------------
    # Build model and load weights (cached per network variant & device)
    # ----------------------------
    classes = ("background", "csf", "gray matter", "white matter",
               "deep gray matter", "brain stem", "cerebellum")
    n_classes = len(classes)
    in_channels = len(preprocessed_images) + len(prior_patches)  # modalities + priors

    if verbose:
        print("DeepAtropos:  retrieving model weights.")

    weights_key = {
        "t1": "DeepAtroposHcpT1Weights",
        "t1_t2": "DeepAtroposHcpT1T2Weights",
        "t1_fa": "DeepAtroposHcpT1FAWeights",
        "t1_t2_fa": "DeepAtroposHcpT1T2FAWeights",
    }[which_network]
    weights_path = _get_pretrained_network(weights_key + "_pytorch")

    def _build_deep_atropos_model():
        mdl = _create_unet_model_3d(
            input_channel_size=in_channels,
            number_of_outputs=n_classes,
            mode="classification",
            number_of_filters=(16, 32, 64, 128),
            dropout_rate=0.0,
            convolution_kernel_size=(3, 3, 3),
            deconvolution_kernel_size=(2, 2, 2),
            pad_crop="keras",
        )
        state = torch.load(weights_path, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        mdl.load_state_dict(state, strict=True)
        mdl.eval()
        return mdl.to(device)

    model = get_cached_model(("deep_atropos", which_network, in_channels, str(device)), _build_deep_atropos_model)

    # ----------------------------
    # Prediction (8 octant patches, batched by 2)
    # ----------------------------
    if verbose:
        print("Prediction.")

    predicted_data = np.zeros((8, *patch_size, n_classes), dtype=np.float32)

    modality_patches = [
        ants.extract_image_patches(
            img, patch_size=patch_size, max_number_of_patches="all",
            stride_length=stride_length, return_as_array=True
        )
        for img in preprocessed_images
    ]

    octant_batch_size = 2
    batchX = np.empty((octant_batch_size, in_channels, *patch_size), dtype=np.float32)
    with inference_context(device):
        for h0 in range(0, 8, octant_batch_size):
            b_len = min(octant_batch_size, 8 - h0)
            idx = 0
            for patches in modality_patches:
                batchX[:b_len, idx] = patches[h0 : h0 + b_len]
                idx += 1
            for patches in prior_patches:
                batchX[:b_len, idx] = patches[h0 : h0 + b_len]
                idx += 1
            xt = torch.from_numpy(batchX[:b_len]).to(device)
            yt = model(xt).float().permute(0, 2, 3, 4, 1).detach().cpu().numpy()
            predicted_data[h0 : h0 + b_len] = yt

    # ----------------------------
    # Reconstruct prob maps and warp back if needed
    # ----------------------------
    recon_images = [
        ants.reconstruct_image_from_patches(
            predicted_data[..., i],
            domain_image=hcp_t1_template,
            stride_length=stride_length,
        )
        for i in range(n_classes)
    ]

    if do_preprocessing:
        if getattr(ants.apply_transforms, "__module__", "").startswith("ants"):
            from ._resample_ops import batch_apply_transforms_channels

            inv_tx = reg["invtransforms"]
            channels_xyz = np.stack(
                [im.numpy().astype(np.float32, copy=False) for im in recon_images],
                axis=0,
            )
            warped_probs = batch_apply_transforms_channels(
                fixed=input_images[0],
                moving_ref=hcp_t1_template,
                channels_xyz=channels_xyz,
                transformlist=inv_tx,
                whichtoinvert=[True] * len(inv_tx),
                device=device,
                interpolator="linear",
                return_ants_images=False,
            )
            probability_images = [
                ants.from_numpy_like(np.ascontiguousarray(warped_probs[i]), input_images[0])
                for i in range(n_classes)
            ]
            del channels_xyz
        else:
            probability_images = [
                ants.apply_transforms(
                    fixed=input_images[0],
                    moving=recon_images[i],
                    transformlist=reg["invtransforms"],
                    whichtoinvert=[True] * len(reg["invtransforms"]),
                    interpolator="linear",
                    verbose=verbose,
                )
                for i in range(n_classes)
            ]
            warped_probs = np.stack([im.numpy() for im in probability_images], axis=0)
    else:
        probability_images = recon_images
        warped_probs = np.stack([im.numpy() for im in probability_images], axis=0)

    segmentation_matrix = np.argmax(warped_probs, axis=0).astype(np.float32)
    segmentation_image = ants.from_numpy_like(np.ascontiguousarray(segmentation_matrix), input_images[0])

    return_dict = {
        "segmentation_image": segmentation_image,
        "probability_images": probability_images,
    }
    if reg is not None:
        return_dict["template_transforms"] = {
            "fwdtransforms": list(reg["fwdtransforms"]),
            "invtransforms": list(reg["invtransforms"]),
        }
    return return_dict
