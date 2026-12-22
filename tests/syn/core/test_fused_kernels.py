"""Tests for antstorch.syn.core._fused_kernels (fused SyN LNCC path, ported from syntx's GPU kernels).

Every test runs on CPU (exercising the exact PyTorch fallbacks) and, when available, on CUDA / MPS
(exercising the runtime-compiled kernels), always against a CPU autograd reference.
"""

import ants
import numpy as np
import pytest
import torch
import torch.nn.functional as F

import antstorch.syn.syn as syn_module
from antstorch.syn import syn_registration
from antstorch.syn.core import _fused_kernels as fk
from antstorch.syn.core.losses import _get_window_count_views, _separable_avg_pool_nd, local_ncc_loss_nd


def _devices():
    devs = ["cpu"]
    if torch.cuda.is_available():
        devs.append("cuda")
    if torch.backends.mps.is_available():
        devs.append("mps")
    return devs


DEVICES = _devices()


def _tol(device):
    # Kernels run in float32 (MPS has no float64); the reference is float64 on CPU.
    return dict(rtol=2e-4, atol=2e-6) if device != "cpu" else dict(rtol=1e-9, atol=1e-11)


def _dtype(device):
    return torch.float32 if device != "cpu" else torch.float64


def _smooth_volume(shape, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand((1, 1) + tuple(shape), generator=g, dtype=torch.float64)
    return _separable_avg_pool_nd(x, 3, count_include_pad=False)


def _random_grid(shape, seed, amplitude=0.08, identity=True):
    """Normalized (gx, gy, gz) grid: identity plus a smooth perturbation (some points outside [-1, 1])."""
    nz, ny, nx = shape
    zz, yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, nz, dtype=torch.float64),
        torch.linspace(-1, 1, ny, dtype=torch.float64),
        torch.linspace(-1, 1, nx, dtype=torch.float64),
        indexing="ij",
    )
    base = torch.stack([xx, yy, zz], dim=-1).unsqueeze(0) if identity else torch.zeros(1, nz, ny, nx, 3, dtype=torch.float64)
    g = torch.Generator().manual_seed(seed)
    noise = torch.randn((1, 3, nz, ny, nx), generator=g, dtype=torch.float64)
    noise = _separable_avg_pool_nd(noise, 5, count_include_pad=False).movedim(1, -1)
    return base + amplitude * noise / noise.abs().max()


# --- primitives -----------------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("count_include_pad", [False, True])
@pytest.mark.parametrize("window", [3, 5, 9])
def test_box_mean_matches_separable_avg_pool(device, count_include_pad, window):
    x = _smooth_volume((11, 13, 12), seed=0).repeat(2, 3, 1, 1, 1)
    ref = _separable_avg_pool_nd(x, window, count_include_pad=count_include_pad)
    out = fk.fused_box_mean_3d(x.to(device, _dtype(device)), window, count_include_pad=count_include_pad)
    torch.testing.assert_close(out.cpu().double(), ref, **_tol(device))


@pytest.mark.parametrize("device", DEVICES)
def test_box_mean_adjoint_is_the_transpose(device):
    shape = (9, 10, 11)
    window = 5
    x = torch.randn((1, 1) + shape, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    y = torch.randn((1, 1) + shape, dtype=torch.float64, generator=torch.Generator().manual_seed(2))
    dt = _dtype(device)
    _, _, pad_ratios = _get_window_count_views(shape, window, torch.device(device), dt)
    bx = fk.fused_box_mean_3d(x.to(device, dt), window, count_include_pad=False).cpu().double()
    bty = fk.fused_box_mean_adjoint_3d(y.to(device, dt), window, pad_ratios).cpu().double()
    lhs = float((bx * y).sum())
    rhs = float((x * bty).sum())
    assert abs(lhs - rhs) <= (1e-4 if device != "cpu" else 1e-10) * max(1.0, abs(lhs))


def _kink_free(grid, img_shape, tol=1e-3):
    """Mask of grid components whose voxel coordinate is not within ``tol`` of an integer.

    At integer voxel coordinates (every point of an identity grid, and the image border) trilinear
    interpolation has a kink: its derivative is one-sided, and which side ``floor`` picks depends on
    float32 rounding -- in ``grid_sample`` as in the fused kernel. Derivatives are compared off kinks.
    """
    sizes = torch.tensor([img_shape[2], img_shape[1], img_shape[0]], dtype=torch.float64)  # (x, y, z)
    u = (grid.double() + 1.0) * 0.5 * (sizes - 1.0)
    return (u - u.round()).abs() > tol


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("padding_mode", ["border", "zeros"])
@pytest.mark.parametrize("amplitude", [0.0, 0.15])
def test_trilinear_warp_and_grad_matches_grid_sample_autograd(device, padding_mode, amplitude):
    img_shape = (10, 12, 11)
    img = _smooth_volume(img_shape, seed=3)
    # amplitude=0: the identity grid of the image's own shape (every point on a kink); amplitude>0:
    # generic points, some pushed outside the image.
    grid = _random_grid(img_shape if amplitude == 0.0 else (8, 9, 7), seed=4, amplitude=amplitude)
    dt = _dtype(device)
    grid = grid.to(dt).double()  # the reference samples the exact points the kernel sees
    g_ref = grid.clone().requires_grad_(True)
    val_ref = F.grid_sample(img, g_ref, mode="bilinear", padding_mode=padding_mode, align_corners=True)
    (dgrid_ref,) = torch.autograd.grad(val_ref.sum(), g_ref)
    val, dgrid = fk.fused_trilinear_warp_and_grad_3d(img.to(device, dt), grid.to(device, dt), padding_mode=padding_mode)
    torch.testing.assert_close(val.cpu().double(), val_ref.detach(), **_tol(device))
    smooth = _kink_free(grid, img_shape)
    if amplitude > 0.0:
        assert float(smooth.double().mean()) > 0.99
    torch.testing.assert_close(dgrid.cpu().double()[smooth], dgrid_ref[smooth], **_tol(device))
    if amplitude == 0.0:
        # On a kink, the derivative is one of the two one-sided ones: the left or right cell's slope.
        assert torch.isfinite(dgrid).all()


@pytest.mark.parametrize("device", DEVICES)
def test_in_bounds_pair_matches_reference(device):
    c = _random_grid((6, 7, 8), seed=5, amplitude=0.3)
    y = _random_grid((6, 7, 8), seed=6, amplitude=0.3)
    ref = (((c >= -1) & (c <= 1)).all(-1) & ((y >= -1) & (y <= 1)).all(-1)).unsqueeze(1).double()
    dt = _dtype(device)
    out = fk.fused_in_bounds_pair_3d(c.to(device, dt), y.to(device, dt))
    assert 0 < float(ref.mean()) < 1  # the test grids do leave the image
    torch.testing.assert_close(out.cpu().double(), ref)


# --- two-sided LNCC -------------------------------------------------------------------------------


def _reference_lncc(i_img, gi, j_img, gj, window, squared, with_mask):
    gi = gi.clone().requires_grad_(True)
    gj = gj.clone().requires_grad_(True)
    a = F.grid_sample(i_img, gi, mode="bilinear", padding_mode="border", align_corners=True)
    b = F.grid_sample(j_img, gj, mode="bilinear", padding_mode="border", align_corners=True)
    mask = None
    if with_mask:
        mask = fk.fused_in_bounds_pair_3d(gi.detach(), gj.detach())
    loss = local_ncc_loss_nd(a, b, mask=mask, window_size=window, squared=squared)
    d_i, d_j = torch.autograd.grad(loss, (gi, gj))
    return loss.detach(), d_i, d_j, mask


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("squared", [True, False])
@pytest.mark.parametrize("with_mask", [True, False])
def test_exact_lncc_2sided_matches_autograd(device, squared, with_mask):
    i_img = _smooth_volume((12, 13, 11), seed=7)
    j_img = _smooth_volume((10, 12, 13), seed=8)
    gi = _random_grid((10, 11, 9), seed=9, amplitude=0.06)
    gj = _random_grid((10, 11, 9), seed=10, amplitude=0.06)
    window = 5
    loss_ref, di_ref, dj_ref, mask = _reference_lncc(i_img, gi, j_img, gj, window, squared, with_mask)
    dt = _dtype(device)
    loss, di, dj = fk.exact_lncc_2sided_loss_and_grad_3d(
        i_img.to(device, dt), gi.to(device, dt), j_img.to(device, dt), gj.to(device, dt), window,
        squared=squared, in_bounds_mask=None if mask is None else mask.to(device, dt), padding_mode="border",
    )
    tol = _tol(device)
    torch.testing.assert_close(loss.cpu().double(), loss_ref, **tol)
    scale = max(float(di_ref.abs().max()), float(dj_ref.abs().max()))
    atol = tol["atol"] + tol["rtol"] * scale
    torch.testing.assert_close(di.cpu().double(), di_ref, rtol=tol["rtol"], atol=atol)
    torch.testing.assert_close(dj.cpu().double(), dj_ref, rtol=tol["rtol"], atol=atol)


# --- switches -------------------------------------------------------------------------------------


@pytest.mark.parametrize("var", ["ANTSTORCH_DISABLE_FUSED_SYN_KERNELS", "ANTSTORCH_DISABLE_CUSTOM_KERNELS"])
def test_environment_variables_disable_the_fused_kernels(monkeypatch, var):
    monkeypatch.setenv(var, "1")
    assert not fk.fused_syn_kernels_enabled()
    assert not fk.has_runtime_kernel_backend("cuda")
    assert not fk.has_runtime_kernel_backend("mps")


def test_fused_kernels_have_no_backend_on_cpu():
    assert not fk.has_runtime_kernel_backend("cpu")


# --- SyN integration ------------------------------------------------------------------------------


def _blob_3d(size, center, sigma=3.0):
    zz, yy, xx = np.mgrid[0: size[0], 0: size[1], 0: size[2]].astype(np.float32)
    return np.exp(-(((zz - center[0]) / sigma) ** 2 + ((yy - center[1]) / sigma) ** 2
                    + ((xx - center[2]) / sigma) ** 2)).astype(np.float32)


def _ants_pair_3d(size=(18, 20, 19)):
    rng = np.random.default_rng(0)
    fixed_arr = _blob_3d(size, (9, 10, 9)) + 0.4 * _blob_3d(size, (5, 6, 12), sigma=2.0)
    moving_arr = _blob_3d(size, (8, 9, 10)) + 0.4 * _blob_3d(size, (6, 5, 11), sigma=2.0)
    fixed_arr += 0.02 * rng.standard_normal(size).astype(np.float32)
    moving_arr += 0.02 * rng.standard_normal(size).astype(np.float32)
    fixed = ants.from_numpy(np.ascontiguousarray(fixed_arr.transpose(2, 1, 0)), spacing=(1.0, 1.1, 0.9))
    moving = ants.from_numpy(np.ascontiguousarray(moving_arr.transpose(2, 1, 0)), spacing=(1.0, 1.1, 0.9))
    return fixed, moving


def _run_syn(device, **kwargs):
    fixed, moving = _ants_pair_3d()
    params = dict(
        type_of_transform="SyNOnly", syn_metric="cc2", neighborhood_radius=2,
        levels=(2, 1), reg_iterations=(6, 4), use_analytical_gradients=False, device=device,
    )
    params.update(kwargs)
    return syn_registration(fixed, moving, **params)


@pytest.mark.parametrize("syntx_parity", [False, True])
def test_syn_registration_fused_path_matches_autograd_path_on_cpu(monkeypatch, syntx_parity):
    # The CPU run of the fused path uses the exact PyTorch fallbacks of every kernel, so it checks the
    # whole fused objective (grids, mask, LNCC adjoint, chain rule to both half-warps) end to end.
    calls = []
    real = syn_module._make_fused_cc_objective

    def spy(*args, **kwargs):
        out = real(*args, **kwargs)
        calls.append(out is not None)
        return out

    monkeypatch.setattr(syn_module, "_make_fused_cc_objective", spy)
    reference = _run_syn("cpu", syntx_parity=syntx_parity)
    assert calls and not any(calls)  # no backend on CPU: autograd path

    calls.clear()
    monkeypatch.setattr(syn_module, "_fused_syn_path_available", lambda device: True)
    fused = _run_syn("cpu", syntx_parity=syntx_parity)
    assert calls and all(calls)

    np.testing.assert_allclose(fused["loss_history"], reference["loss_history"], rtol=1e-4, atol=1e-6)
    # From an identity warp the two paths may take one-sided derivatives on different sides of
    # a trilinear kink (float32 rounding of integer sample coordinates; see the _fused_kernels
    # docstring), which moves a handful of voxels slightly: on Linux CPU builds 4 of 6840 voxels
    # differ by up to 0.2% of the intensity range while the losses agree to 5e-7. Bound the
    # worst voxel by 0.5% of the range and require the bulk to agree tightly.
    for key in ("warpedmovout", "warpedfixout"):
        actual, desired = fused[key].numpy(), reference[key].numpy()
        scale = float(np.abs(desired).max())
        np.testing.assert_allclose(actual, desired, rtol=0, atol=5e-3 * scale)
        assert np.quantile(np.abs(actual - desired), 0.99) <= 1e-4 * scale


def test_fused_path_is_skipped_when_it_would_change_the_result(monkeypatch):
    monkeypatch.setattr(syn_module, "_fused_syn_path_available", lambda device: True)
    calls = []
    real = syn_module._make_fused_cc_objective

    def spy(*args, **kwargs):
        out = real(*args, **kwargs)
        calls.append(out is not None)
        return out

    monkeypatch.setattr(syn_module, "_make_fused_cc_objective", spy)
    _run_syn("cpu", use_analytical_gradients=True)  # approximate image-gradient backward, not exact
    _run_syn("cpu", syn_metric="mse")
    _run_syn("cpu", metric_chunks=2)
    assert calls and not any(calls)


_GPU = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else None)


def _smooth_field(shape, seed, amplitude_mm):
    g = torch.Generator().manual_seed(seed)
    f = torch.randn((1, 3) + tuple(shape), generator=g, dtype=torch.float64)
    f = _separable_avg_pool_nd(_separable_avg_pool_nd(f, 5, False), 5, False)
    return (amplitude_mm * f / f.abs().max()).movedim(1, -1).contiguous()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("similarity", ["cc2", "cc"])
def test_fused_syn_objective_matches_autograd_objective(monkeypatch, device, similarity):
    """The fused objective of _fit_syn_level (on the device) against the autograd objective (CPU float64),
    at smooth non-identity half-warps (off the trilinear kinks) with a non-identity affine."""
    from antstorch.syn.bridge import ants_image_metadata, ants_image_to_tensor, metadata_tensors_from_dict
    from antstorch.syn.core.grid import prepare_mid_images_and_gradients_torch

    monkeypatch.setattr(syn_module, "_fused_syn_path_available", lambda dev: True)
    fixed, moving = _ants_pair_3d()
    meta_f, meta_m = ants_image_metadata(fixed), ants_image_metadata(moving)
    shape = meta_f["torch_shape"]
    left = _smooth_field(shape, seed=11, amplitude_mm=1.3)
    right = _smooth_field(shape, seed=12, amplitude_mm=1.1)
    angle = 0.05
    M_phys = torch.tensor([[1.0, 0.0, 0.0],
                           [0.0, np.cos(angle), -np.sin(angle)],
                           [0.0, np.sin(angle), np.cos(angle)]], dtype=torch.float64) * 1.02
    t_phys = torch.tensor([0.3, -0.4, 0.2], dtype=torch.float64)

    def setup(dev, dt):
        I = ants_image_to_tensor(fixed, torch.device(dev), dt)
        J = ants_image_to_tensor(moving, torch.device(dev), dt)
        mt_f = metadata_tensors_from_dict(meta_f, dev, dt)
        mt_m = metadata_tensors_from_dict(meta_m, dev, dt)
        X = syn_module._physical_grid(meta_f, torch.device(dev), dt)
        return I, J, mt_f, mt_m, X

    # Fused objective on the device, float32.
    I, J, mt_f, mt_m, X = setup(device, torch.float32)
    fused = syn_module._make_fused_cc_objective(
        I, J, meta_f, mt_f, mt_m, X, M_phys.float().to(device), t_phys.float().to(device),
        similarity=similarity, window_size=5, metric_terms=None, metric_chunks=1, use_analytical_gradients=False,
    )
    assert fused is not None
    loss, grad_l, grad_r = fused(left.float().to(device), right.float().to(device))

    # Autograd objective (what _fit_syn_level runs otherwise), CPU float64.
    I, J, mt_f, mt_m, X = setup("cpu", torch.float64)
    l = left.clone().requires_grad_(True)
    r = right.clone().requires_grad_(True)
    a, b, _, _, valid = prepare_mid_images_and_gradients_torch(
        l, r, None, None, I, J, X,
        mt_f["shape_t"], mt_f["spacing_t"], mt_f["origin_t"], mt_f["direction_t"],
        mt_m["shape_t"], mt_m["spacing_t"], mt_m["origin_t"], mt_m["direction_t"],
        meta_f["spacing"], meta_m["spacing"], M_phys, t_phys, None,
        use_analytical_gradients=False, compute_gradients=False,
    )
    loss_ref = syn_module._similarity_loss(similarity, a, b, valid, 5, 32)
    gl_ref, gr_ref = torch.autograd.grad(loss_ref, (l, r))

    tol = dict(rtol=2e-4, atol=2e-6)  # the fused side is float32 on every device
    torch.testing.assert_close(loss.cpu().double(), loss_ref.detach(), **tol)
    for got, ref in ((grad_l, gl_ref), (grad_r, gr_ref)):
        atol = tol["atol"] + tol["rtol"] * float(ref.abs().max())
        torch.testing.assert_close(got.cpu().double(), ref, rtol=tol["rtol"], atol=atol)


@pytest.mark.skipif(_GPU is None, reason="needs CUDA or MPS")
def test_syn_registration_fused_gpu_path_registers_like_the_autograd_path(monkeypatch):
    # Trajectories are not compared point by point: level 1 starts from the identity warp, where every
    # sample is on a trilinear kink and float32 rounding (different in the two paths) picks the one-sided
    # derivative; test_fused_syn_objective_matches_autograd_objective checks the objective off kinks.
    fused = _run_syn(_GPU)
    monkeypatch.setenv("ANTSTORCH_DISABLE_FUSED_SYN_KERNELS", "1")
    reference = _run_syn(_GPU)
    # loss_history chains the pyramid levels (a finer level restarts from a higher loss): compare per level.
    for res in (fused, reference):
        for level_losses in res["level_loss_history"]:
            assert level_losses[-1] < level_losses[0]
    for got, ref in zip(fused["level_loss_history"], reference["level_loss_history"]):
        assert abs(got[-1] - ref[-1]) < 0.05
    corr = np.corrcoef(fused["warpedmovout"].numpy().ravel(), reference["warpedmovout"].numpy().ravel())[0, 1]
    assert corr > 0.99


@pytest.mark.skipif(_GPU is None, reason="needs CUDA or MPS")
def test_runtime_kernel_compile_failure_falls_back_cleanly(monkeypatch):
    """Simulated MSL / NVRTC compile failures must fall back to PyTorch without raising."""
    from antstorch.syn.core import _dd_kernels, _fused_kernels, _gauss_fused_kernels, _inv_fused_kernels
    from antstorch.syn.core.inverse import update_inverse_field_nd_anderson

    dev = torch.device(_GPU)
    if dev.type == "mps":
        monkeypatch.setattr(_fused_kernels, "_MSL_LIBRARY_CACHE", {})
        monkeypatch.setattr(_fused_kernels, "_MPS_SHADER_FAILED", False)
        monkeypatch.setattr(_fused_kernels, "_MPS_SHADER_WARNED", True)
        monkeypatch.setattr(torch.mps, "compile_shader", lambda _src: (_ for _ in ()).throw(RuntimeError("mock msl fail")))
    else:
        monkeypatch.setattr(_fused_kernels, "_CUDA_KERNEL_CACHE", {})
        monkeypatch.setattr(_fused_kernels, "_CUDA_NVRTC_FAILED", False)
        monkeypatch.setattr(_fused_kernels, "_CUDA_NVRTC_WARNED", True)
        monkeypatch.setattr(torch.cuda, "_compile_kernel", lambda _s, _n: (_ for _ in ()).throw(RuntimeError("mock nvrtc fail")))

    # DD kernel probe returns False instead of letting autograd.Function crash on None kernel
    assert not _dd_kernels.has_gpu_kernel_backend(dev)

    # Reset flag so each kernel module's own compile-failure guard is also exercised directly
    if dev.type == "mps":
        monkeypatch.setattr(_fused_kernels, "_MPS_SHADER_FAILED", False)
    else:
        monkeypatch.setattr(_fused_kernels, "_CUDA_NVRTC_FAILED", False)

    x = torch.randn((1, 1, 8, 9, 10), device=dev, dtype=torch.float32)
    out_bm = _fused_kernels.fused_box_mean_3d(x, 3, count_include_pad=False)
    assert out_bm.shape == x.shape and torch.isfinite(out_bm).all()

    if dev.type == "mps":
        monkeypatch.setattr(_fused_kernels, "_MPS_SHADER_FAILED", False)
    else:
        monkeypatch.setattr(_fused_kernels, "_CUDA_NVRTC_FAILED", False)
    w = torch.randn((1, 8, 9, 10, 3), device=dev, dtype=torch.float32) * 0.05
    inv = update_inverse_field_nd_anderson(w, steps=4, m=3, spacing=(1.0, 1.0, 1.0))
    assert inv.shape == w.shape and torch.isfinite(inv).all()

    if dev.type == "mps":
        monkeypatch.setattr(_fused_kernels, "_MPS_SHADER_FAILED", False)
    else:
        monkeypatch.setattr(_fused_kernels, "_CUDA_NVRTC_FAILED", False)
    k = torch.tensor([0.25, 0.5, 0.25], device=dev, dtype=torch.float32)
    assert _gauss_fused_kernels.fused_separable_gaussian_3d(w, [k, k, k]) is None
    assert _inv_fused_kernels.fused_anderson_step_m5(
        w.reshape(1, -1), w.reshape(1, -1), [w.reshape(1, -1), w.reshape(1, -1)],
        [w.reshape(1, -1), w.reshape(1, -1)], eye_reg=None, solve_spd_fn=None,
    ) is None
