"""antstorch.syn.core.digital_diffeomorphism (port of syntx v6.39.0)."""
import numpy as np
import pytest
import torch

from antstorch.syn.core.digital_diffeomorphism import enforce_digital_diffeomorphism_nd
from antstorch.syn.core.inverse import update_inverse_field_nd
from antstorch.syn.core.jacobian import compute_jacobian_determinant_nd
from antstorch.syn.core.smoothing import get_boundary_mask

_META = dict(spacing=(1.0, 1.1, 0.9), origin=(2.0, -1.0, 0.5), direction=np.eye(3).flatten())


def _field(amplitude, seed=0, shape=(16, 18, 14)):
    gen = torch.Generator().manual_seed(seed)
    coarse = torch.randn((1, 3, 4, 4, 4), generator=gen, dtype=torch.float64)
    field = amplitude * torch.nn.functional.interpolate(coarse, size=shape, mode="trilinear", align_corners=True)
    field = field.movedim(1, -1)
    return field * get_boundary_mask(shape, field.device, field.dtype)


def test_idempotent_on_a_regular_field():
    W = _field(0.3)
    W_inv = update_inverse_field_nd(W, None, steps=40, method="anderson", **_META)
    stats = {}
    f, i = enforce_digital_diffeomorphism_nd(W.clone(), W_inv.clone(), ice_tol=0.3, jac_floor=0.05, steps=50,
                                             stats=stats, **_META)
    assert stats["steps"] == 0 and torch.equal(f, W) and torch.equal(i, W_inv)


def test_unfolds_a_folding_field():
    W = _field(4.0)
    spacing_t = torch.tensor(_META["spacing"][::-1], dtype=torch.float64)
    assert float(compute_jacobian_determinant_nd(W, physical_spacing=spacing_t).min()) < 0
    W_inv = update_inverse_field_nd(W, None, steps=20, method="anderson", **_META)
    stats = {}
    enforce_digital_diffeomorphism_nd(W.clone(), W_inv.clone(), ice_tol=0.3, jac_floor=0.05, steps=50,
                                      stats=stats, **_META)
    assert stats["initial_min_det_fwd"] < 0 < stats["final_min_det_fwd"]


# --- fused GPU path (core._dd_fused_kernels, ported from syntx) ------------------------------------

_GPU = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else None)


def _count_fused_calls(monkeypatch):
    """Count the calls of the four fused autograd functions as digital_diffeomorphism sees them."""
    from antstorch.syn.core import _dd_kernels

    counts = {}
    for name in ("FusedDDSparseRowStep3D", "FusedDDChordMov3D", "FusedDDChordSA3D", "FusedDDHingeLSE1D"):
        cls = getattr(_dd_kernels, name)

        def apply(*args, _real=cls.apply, _name=name, **kwargs):
            counts[_name] = counts.get(_name, 0) + 1
            return _real(*args, **kwargs)

        monkeypatch.setattr(cls, "apply", staticmethod(apply))
    return counts


def test_fused_dd_kernels_are_off_on_cpu_and_when_disabled(monkeypatch):
    from antstorch.syn.core._dd_kernels import has_gpu_kernel_backend

    assert not has_gpu_kernel_backend(torch.device("cpu"))
    monkeypatch.setenv("ANTSTORCH_DISABLE_FUSED_SYN_KERNELS", "1")
    assert not has_gpu_kernel_backend(torch.device("cuda"))
    assert not has_gpu_kernel_backend(torch.device("mps"))


@pytest.mark.skipif(_GPU is None, reason="needs CUDA or MPS")
def test_fused_dd_path_is_idempotent_on_a_regular_field():
    W = _field(0.3).float().to(_GPU)
    W_inv = update_inverse_field_nd(W, None, steps=40, method="anderson", **_META)
    stats = {}
    f, i = enforce_digital_diffeomorphism_nd(W.clone(), W_inv.clone(), ice_tol=0.3, jac_floor=0.05, steps=50,
                                             stats=stats, **_META)
    assert stats["steps"] == 0 and torch.equal(f, W) and torch.equal(i, W_inv)


@pytest.mark.skipif(_GPU is None, reason="needs CUDA or MPS")
def test_fused_dd_path_unfolds_like_the_pytorch_path(monkeypatch):
    W = _field(4.0).float().to(_GPU)
    W_inv = update_inverse_field_nd(W, None, steps=20, method="anderson", **_META)

    counts = _count_fused_calls(monkeypatch)
    stats_fused = {}
    f_fused, i_fused = enforce_digital_diffeomorphism_nd(W.clone(), W_inv.clone(), ice_tol=0.3, jac_floor=0.05,
                                                         steps=50, stats=stats_fused, **_META)
    assert sum(counts.values()) > 0, "the fused kernels were not used"

    monkeypatch.setenv("ANTSTORCH_DISABLE_FUSED_SYN_KERNELS", "1")
    counts.clear()
    stats_ref = {}
    f_ref, i_ref = enforce_digital_diffeomorphism_nd(W.clone(), W_inv.clone(), ice_tol=0.3, jac_floor=0.05,
                                                     steps=50, stats=stats_ref, **_META)
    assert sum(counts.values()) == 0

    for stats in (stats_fused, stats_ref):
        assert stats["initial_min_det_fwd"] < 0 < stats["final_min_det_fwd"]
    # Same projection, computed differently (iterative and non-convex, so not bitwise): the two results
    # move the field by comparable amounts and stay close to each other relative to that correction.
    move_fused = float((f_fused - W).abs().max())
    move_ref = float((f_ref - W).abs().max())
    assert 0.5 * move_ref <= move_fused <= 2.0 * move_ref
    assert float((f_fused - f_ref).abs().mean()) <= 0.25 * float((f_ref - W).abs().mean()) + 1e-6
