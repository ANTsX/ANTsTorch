"""Socrates domain-agnostic partial-volume EM-MRF segmentation with Gauss-Legendre / Gauss-Jacobi quadrature."""

from .bridge import atropos_socrates
from .core import (
    SocratesEMResult,
    build_partial_volume_mrf_matrix,
    build_physical_mrf_kernel,
    detect_sulcal_valley_creases_3d,
    socrates_partial_volume_em,
)
from .quadrature import (
    gauss_jacobi_beta_unit_interval,
    gauss_legendre_unit_interval,
    partial_volume_log_likelihood_and_alpha,
)

__all__ = [
    "SocratesEMResult",
    "atropos_socrates",
    "build_partial_volume_mrf_matrix",
    "build_physical_mrf_kernel",
    "detect_sulcal_valley_creases_3d",
    "gauss_jacobi_beta_unit_interval",
    "gauss_legendre_unit_interval",
    "partial_volume_log_likelihood_and_alpha",
    "socrates_partial_volume_em",
]
