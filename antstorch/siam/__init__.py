"""Native pure-PyTorch SIAM segmentation engine for ANTsTorch."""

from .distill import (
    augment_domain_randomized_patch,
    build_slim_siam_student,
    distill_siam_student,
    export_siam_student_bundle,
    make_slim_siam_plans,
    siam_distillation_loss,
)
from .geometry import (
    SiamCanonicalTransform,
    canonical_zyx_to_native_array,
    canonical_zyx_to_native_image,
    compute_head_foreground_bbox,
    compute_ras_io_orientation,
    get_nonzero_bbox,
    image_to_canonical_zyx,
)
from .network import (
    PlainConvUNet,
    ResidualEncoderUNet,
    build_siam_network_from_plans,
    load_siam_checkpoint_weights,
)
from .predictor import (
    atomic_file_lock,
    clear_siam_cache,
    compute_new_shape,
    compute_steps_for_sliding_window,
    determine_do_sep_z_and_axis,
    get_cached_gaussian,
    get_cached_siam_bundle,
    get_siam_cache_stats,
    predict_siam_canonical_zyx,
    resample_data_on_device,
    resolve_siam_precision,
)

__all__ = [
    "PlainConvUNet",
    "ResidualEncoderUNet",
    "SiamCanonicalTransform",
    "atomic_file_lock",
    "augment_domain_randomized_patch",
    "build_siam_network_from_plans",
    "build_slim_siam_student",
    "canonical_zyx_to_native_array",
    "canonical_zyx_to_native_image",
    "clear_siam_cache",
    "compute_head_foreground_bbox",
    "compute_new_shape",
    "compute_ras_io_orientation",
    "compute_steps_for_sliding_window",
    "determine_do_sep_z_and_axis",
    "distill_siam_student",
    "export_siam_student_bundle",
    "get_cached_gaussian",
    "get_cached_siam_bundle",
    "get_nonzero_bbox",
    "get_siam_cache_stats",
    "image_to_canonical_zyx",
    "load_siam_checkpoint_weights",
    "make_slim_siam_plans",
    "predict_siam_canonical_zyx",
    "resample_data_on_device",
    "resolve_siam_precision",
    "siam_distillation_loss",
]
