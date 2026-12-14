"""DiReCT cortical-thickness estimation.

The tensor implementation of DiReCT lives in this namespace so its numerical
core can be used independently of the higher-level segmentation workflows in
``antstorch.utilities.cortical_thickness``.  Public functions will be exported
here as the ITK-compatible port is added.
"""

from .bridge import kelly_kapowski, kelly_kapowski_batch
from .core import DiReCTResult, direct_cortical_thickness, direct_cortical_thickness_batch

__all__ = [
    "DiReCTResult",
    "direct_cortical_thickness",
    "direct_cortical_thickness_batch",
    "kelly_kapowski",
    "kelly_kapowski_batch",
]
