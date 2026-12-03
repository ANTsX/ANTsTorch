"""Cropping helpers not available in every released ANTsPy.

``ants.crop_image_from_center_point`` was added to ANTsPy on 2026-05-12 (#905)
and is not in the latest PyPI release (antspyx 0.6.3), so ANTsTorch carries
its own copy (same algorithm) to work with both.
"""

from __future__ import annotations

import ants
import numpy as np


def crop_image_from_center_point(image, center_point, patch_size):
    """Crop a patch of ``patch_size`` voxels around a physical-space ``center_point``.

    For even sizes, ``center_point`` corresponds to the lower of the two central voxels.
    The center index is clamped to the image extent; voxels outside the image are 0.
    """
    index = np.round(ants.transform_physical_point_to_index(image, center_point))
    image_shape = image.shape
    for k in range(len(image_shape)):
        index[k] = min(max(index[k], 0), image_shape[k] - 1)

    start_index = index.astype(int) - (np.asarray(patch_size) - 1) // 2
    patch_image = ants.make_image(patch_size)
    patch_image.set_spacing(image.spacing)
    patch_image.set_direction(image.direction)
    patch_image.set_origin(tuple(ants.transform_index_to_physical_point(image, start_index)))
    return ants.resample_image_to_target(image, patch_image)
