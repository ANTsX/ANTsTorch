import pytest
import torch

from antstorch.syn.core import (
    get_cached_gaussian_kernel_1d,
    separable_gaussian_filter,
    apply_sobolev_green_operator,
    apply_dsti_green_operator,
    apply_dsti1_green_operator,
    get_boundary_mask,
)


def test_gaussian_kernel_1d_sums_to_one_and_is_symmetric():
    kernel = get_cached_gaussian_kernel_1d(2.0, device=torch.device('cpu'), dtype=torch.double)
    k = kernel.view(-1)
    assert k.sum().item() == pytest.approx(1.0, abs=1e-4)
    torch.testing.assert_close(k, k.flip(0), atol=1e-10, rtol=0)


def test_separable_gaussian_filter_zero_sigma_is_identity():
    field = torch.randn(1, 5, 5, 2, dtype=torch.double)
    filtered = separable_gaussian_filter(field, sigma=0.0)
    assert filtered is field


def test_separable_gaussian_filter_preserves_sum_for_interior_impulse():
    field = torch.zeros(1, 21, 21, 2, dtype=torch.float32)
    field[0, 10, 10, 0] = 1.0
    field[0, 10, 10, 1] = 2.0
    filtered = separable_gaussian_filter(field, sigma=1.5)
    assert filtered.shape == field.shape
    torch.testing.assert_close(filtered.sum(dim=(1, 2)), field.sum(dim=(1, 2)), atol=1e-3, rtol=0)


def test_sobolev_green_operator_zero_sigma_is_identity():
    field = torch.randn(1, 6, 6, 2, dtype=torch.double)
    filtered = apply_sobolev_green_operator(field, fluid_sigma=0.0)
    assert filtered is field


def test_sobolev_green_operator_preserves_constant_field():
    field = torch.full((1, 8, 8, 2), 3.0, dtype=torch.double)
    filtered = apply_sobolev_green_operator(field, fluid_sigma=3.0)
    torch.testing.assert_close(filtered, field, atol=1e-4, rtol=1e-4)


def test_dsti_green_operator_zero_sigma_is_identity():
    field = torch.randn(1, 6, 6, 2, dtype=torch.double)
    filtered = apply_dsti_green_operator(field, fluid_sigma=0.0)
    assert filtered is field


def test_dsti_green_operator_suppresses_boundary_more_than_sobolev():
    # The DST-I "Dirichlet-Shield" kernel enforces v = 0 at the *virtual*
    # boundary points just outside the domain (n = 0 and n = N + 1 in its
    # 1-indexed sine basis), not at the first/last physical grid samples
    # themselves — so it does not zero the discrete boundary rim exactly,
    # but it should suppress boundary-rim energy markedly more than the
    # periodic Sobolev kernel, which has no boundary condition at all.
    torch.manual_seed(0)
    field = torch.randn(1, 9, 9, 2, dtype=torch.double)
    dsti = apply_dsti_green_operator(field, fluid_sigma=3.0)
    sobolev = apply_sobolev_green_operator(field, fluid_sigma=3.0)

    def _boundary_rim_norm(x):
        return torch.cat([x[0, 0, :, :].flatten(), x[0, -1, :, :].flatten(),
                           x[0, :, 0, :].flatten(), x[0, :, -1, :].flatten()]).abs().max()

    assert _boundary_rim_norm(dsti).item() < _boundary_rim_norm(sobolev).item()


def test_dsti1_alias_matches_dsti():
    torch.manual_seed(1)
    field = torch.randn(1, 6, 6, 2, dtype=torch.double)
    a = apply_dsti_green_operator(field, fluid_sigma=2.0)
    b = apply_dsti1_green_operator(field, fluid_sigma=2.0)
    torch.testing.assert_close(a, b)


def test_get_boundary_mask_zero_at_rim_one_in_interior():
    mask = get_boundary_mask((5, 6), device=torch.device('cpu'), dtype=torch.double, rim_size=1)
    assert mask.shape == (1, 5, 6, 1)
    assert mask[0, 0, :, 0].sum().item() == 0
    assert mask[0, -1, :, 0].sum().item() == 0
    assert mask[0, :, 0, 0].sum().item() == 0
    assert mask[0, :, -1, 0].sum().item() == 0
    assert mask[0, 2, 3, 0].item() == 1.0


# --- syntx's fused separable Gaussian (core._gauss_fused_kernels) ------------------------------------

_GPU = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else None)


@pytest.mark.skipif(_GPU is None, reason="needs CUDA or MPS")
@pytest.mark.parametrize("sigma, spacing, sigma_mode", [(1.5, None, "voxel"), (3.0, (1.0, 1.2, 0.9), "physical"),
                                                         ((0.0, 2.0, 1.0), None, "voxel")])
def test_fused_gpu_gaussian_matches_the_direct_kernel_and_cpu(monkeypatch, sigma, spacing, sigma_mode):
    from antstorch.syn.core import _gauss_fused_kernels
    from antstorch.syn.core.smoothing import separable_gaussian_filter

    gen = torch.Generator().manual_seed(0)
    field = torch.randn((1, 23, 27, 25, 3), generator=gen, dtype=torch.float32)
    ref_cpu = separable_gaussian_filter(field.double(), sigma, spacing=spacing, sigma_mode=sigma_mode).float()

    used = []
    real = _gauss_fused_kernels.fused_separable_gaussian_3d
    monkeypatch.setattr(_gauss_fused_kernels, "fused_separable_gaussian_3d",
                        lambda *a, **k: used.append(1) or real(*a, **k))
    fused = separable_gaussian_filter(field.to(_GPU), sigma, spacing=spacing, sigma_mode=sigma_mode)
    assert used, "the syntx kernel was not used"
    monkeypatch.setenv("ANTSTORCH_DISABLE_FUSED_SYN_KERNELS", "1")
    used.clear()
    direct_kernel = separable_gaussian_filter(field.to(_GPU), sigma, spacing=spacing, sigma_mode=sigma_mode)
    assert not used

    torch.testing.assert_close(fused.cpu(), direct_kernel.cpu(), rtol=0, atol=1e-6)  # same sums, same order
    torch.testing.assert_close(fused.cpu(), ref_cpu, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(_GPU is None, reason="needs CUDA or MPS")
def test_fused_gpu_gaussian_accelerates_fast_filter_1d_filter_and_blur(monkeypatch):
    from antstorch.syn.core import _gauss_fused_kernels
    from antstorch.syn.core.smoothing import (
        fast_separable_gaussian_filter,
        gaussian_1d_compact,
        gaussian_blur_replicate,
        separable_1d_filter,
    )

    gen = torch.Generator().manual_seed(7)
    field_cl = torch.randn((1, 19, 21, 17, 3), generator=gen, dtype=torch.float32)
    img_cf = torch.randn((1, 2, 19, 21, 17), generator=gen, dtype=torch.float32)

    used = []
    real = _gauss_fused_kernels.fused_separable_gaussian_3d
    monkeypatch.setattr(_gauss_fused_kernels, "fused_separable_gaussian_3d",
                        lambda *a, **k: used.append(1) or real(*a, **k))

    # 1. fast_separable_gaussian_filter (channel-last, zero-padded)
    got_fast = fast_separable_gaussian_filter(field_cl.to(_GPU), 1.4, sigma_mode="voxel")
    assert len(used) == 1
    ref_fast = fast_separable_gaussian_filter(field_cl.double(), 1.4, sigma_mode="voxel").float()
    torch.testing.assert_close(got_fast.cpu(), ref_fast, rtol=1e-5, atol=1e-6)

    # 2. separable_1d_filter (channel-first, zero-padded)
    ks = [gaussian_1d_compact(s, device=_GPU, dtype=torch.float32) for s in (1.2, 0.0, 1.8)]
    got_1d = separable_1d_filter(img_cf.to(_GPU), ks)
    assert len(used) == 2
    ks_cpu = [gaussian_1d_compact(s, device="cpu", dtype=torch.float64) for s in (1.2, 0.0, 1.8)]
    ref_1d = separable_1d_filter(img_cf.double(), ks_cpu).float()
    torch.testing.assert_close(got_1d.cpu(), ref_1d, rtol=1e-5, atol=1e-6)

    # 3. gaussian_blur_replicate (channel-first, replicate-padded)
    got_blur = gaussian_blur_replicate(img_cf.to(_GPU), (1.0, 1.5, 0.8))
    assert len(used) == 3
    ref_blur = gaussian_blur_replicate(img_cf.double(), (1.0, 1.5, 0.8)).float()
    torch.testing.assert_close(got_blur.cpu(), ref_blur, rtol=1e-5, atol=1e-6)
