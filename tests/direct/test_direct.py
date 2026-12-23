import numpy as np
import pytest
import torch

from antstorch.bspline_flows import ImageDomain
from antstorch.direct import direct_cortical_thickness, kelly_kapowski
from antstorch.direct.forces import binary_contour, direct_force


def _synthetic_tensors(size=12):
    axes = torch.meshgrid(*[torch.arange(size)] * 3, indexing="ij")
    radius = torch.sqrt(sum((axis - (size - 1) / 2) ** 2 for axis in axes))
    white = radius < 2.5
    gray = (radius >= 2.5) & (radius < 4.0)
    segmentation = torch.zeros((1, 1, size, size, size))
    segmentation[0, 0][gray] = 2
    segmentation[0, 0][white] = 3
    gray_probability = gray.float()[None, None] * 0.9
    white_probability = white.float()[None, None] * 0.9
    return segmentation, gray_probability, white_probability


@pytest.mark.mps
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_direct_mps_without_native_3d_sampling(monkeypatch):
    monkeypatch.setenv("ANTSTORCH_MPS_GRID_SAMPLE", "native")
    # The fused Metal/CUDA DiReCT kernels bypass grid_sample on MPS float32 3-D; disable them so the
    # CPU-fallback path of _torch_compat.grid_sample is what gets exercised.
    monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "1")
    from antstorch import _torch_compat

    original = _torch_compat.F.grid_sample

    def missing_mps_kernel(input, grid, **kwargs):
        if input.device.type == "mps" and input.ndim == 5:
            raise NotImplementedError("aten::grid_sampler_3d is unavailable")
        return original(input, grid, **kwargs)

    monkeypatch.setattr(_torch_compat.F, "grid_sample", missing_mps_kernel)
    images = _synthetic_tensors()
    domain = ImageDomain((12, 12, 12))
    options = dict(iterations=2, integration_points=2, inverse_iterations=2)
    expected = direct_cortical_thickness(*images, domain, **options)
    with pytest.warns(RuntimeWarning, match="interpolation on CPU"):
        actual = direct_cortical_thickness(
            *(image.to("mps") for image in images), domain, **options
        )
    assert actual.thickness.device.type == "mps"
    assert torch.isfinite(actual.thickness).all()
    torch.testing.assert_close(actual.thickness.cpu(), expected.thickness, atol=1e-4, rtol=1e-3)


def test_binary_contour_is_inner_boundary():
    mask = torch.zeros(1, 1, 7, 7)
    mask[:, :, 1:6, 1:6] = 1
    contour = binary_contour(mask)
    assert contour.sum().item() == 16
    assert contour[0, 0, 3, 3].item() == 0


def test_direct_force_is_restricted_to_gray_matter():
    wm = torch.ones(1, 1, 4, 4)
    gm = torch.full_like(wm, 0.5)
    mask = torch.zeros_like(wm)
    mask[:, :, 1:3, 1:3] = 1
    gradient = torch.ones(1, 2, 4, 4)
    force = direct_force(wm, gm, mask, gradient, 0.25)
    assert torch.count_nonzero(force[:, :, 0, :]) == 0
    torch.testing.assert_close(force[:, :, 1:3, 1:3], torch.full((1, 2, 2, 2), -0.0625))


@pytest.mark.parametrize("optimizer", ["direct", "reg_adam"])
def test_direct_core_returns_finite_thickness(optimizer):
    segmentation, gray, white = _synthetic_tensors()
    domain = ImageDomain((12, 12, 12))
    result = direct_cortical_thickness(
        segmentation, gray, white, domain,
        iterations=3, integration_points=2, inverse_iterations=2,
        optimizer=optimizer,
    )
    assert result.thickness.shape == segmentation.shape
    assert torch.isfinite(result.thickness).all()
    assert (result.thickness >= 0).all()
    assert torch.count_nonzero(result.thickness) > 0
    assert len(result.energy_history) == 3


def test_ant_image_bridge_preserves_output_geometry():
    ants = pytest.importorskip("ants")
    segmentation, gray, white = _synthetic_tensors(size=10)
    def image(tensor):
        return ants.from_numpy(
            tensor.numpy()[0, 0].transpose(2, 1, 0),
            spacing=(0.8, 0.9, 1.1),
            origin=(1.0, 2.0, 3.0),
        )
    seg_image, gray_image, white_image = image(segmentation), image(gray), image(white)
    result = kelly_kapowski(
        seg_image, gray_image, white_image,
        iterations=1, integration_points=1, device="cpu",
    )
    assert result.shape == seg_image.shape
    assert result.spacing == seg_image.spacing
    assert result.origin == seg_image.origin
    assert np.isfinite(result.numpy()).all()


@pytest.mark.parametrize("dimension", [2, 3])
def test_binary_contour_includes_diagonal_neighbors(dimension):
    mask = torch.ones((1, 1) + (5,) * dimension)
    mask[(0, 0) + (1,) * dimension] = 0
    contour = binary_contour(mask)
    assert contour[(0, 0) + (2,) * dimension] == 1
    assert contour[(0, 0) + (4,) * dimension] == 0
    assert not binary_contour(torch.ones_like(mask)).any()


@pytest.mark.parametrize("dimension", [2, 3])
def test_binary_contour_matches_full_neighborhood_erosion(dimension):
    from scipy.ndimage import binary_erosion

    mask = np.random.default_rng(42).random((7,) * dimension) > 0.1
    expected = mask & ~binary_erosion(
        mask, structure=np.ones((3,) * dimension), border_value=1
    )
    actual = binary_contour(torch.from_numpy(mask.astype(np.float32))[None, None])
    np.testing.assert_array_equal(actual.numpy()[0, 0], expected)


@pytest.mark.parametrize('variance', [0.25, 1.0, 2.0])
def test_scalar_smoothing_matches_ants(variance):
    import ants
    from antstorch.direct.forces import gaussian_scalar
    array = np.random.default_rng(10).random((11, 13, 15)).astype(np.float32)
    expected = ants.smooth_image(ants.from_numpy(array), variance ** 0.5,
                                sigma_in_physical_coordinates=False).numpy()
    tensor = torch.from_numpy(array.transpose(2, 1, 0).copy())[None, None]
    actual = gaussian_scalar(tensor, variance ** 0.5, maximum_error=0.01)
    np.testing.assert_allclose(actual.numpy()[0, 0].transpose(2, 1, 0), expected,
                               atol=3e-7, rtol=1e-6)


@pytest.mark.parametrize('spacing', [(1.0, 1.0), (0.7, 1.4)])
def test_probability_gradient_direction_against_smoothed_sinusoid(spacing):
    import math
    from antstorch.direct.forces import normalized_probability_gradient
    y, x = torch.meshgrid(torch.arange(96) * spacing[1],
                          torch.arange(96) * spacing[0], indexing='ij')
    kx, ky = 0.12, 0.20
    probability = (torch.cos(kx * x) + 0.7 * torch.sin(ky * y))[None, None]
    # Continuous Gaussian smoothing of each Fourier mode has an exact response.
    expected = torch.stack((-kx * math.exp(-kx*kx/2) * torch.sin(kx*x),
                            0.7 * ky * math.exp(-ky*ky/2) * torch.cos(ky*y)))[None]
    expected /= torch.linalg.vector_norm(expected, dim=1, keepdim=True)
    actual = normalized_probability_gradient(probability, sigma=1.0, spacing=spacing)
    # Exclude padding effects; measure direction because DiReCT normalizes it.
    cosine = (expected * actual).sum(1)[:, 12:-12, 12:-12].clamp(-1, 1)
    angle = torch.rad2deg(torch.acos(cosine))
    assert angle.max() < 0.5


@pytest.mark.parametrize('amplitude', [0.05, 0.3])
def test_direct_inverse_matches_ants_stopping(amplitude):
    import ants
    from antstorch.direct.core import _invert
    n = 17
    x, y, z = np.meshgrid(*[np.arange(n)] * 3, indexing='ij')
    field = np.zeros((n, n, n, 3), np.float32)
    field[..., 0] = amplitude * np.exp(-((x-8)**2 + (y-8)**2 + (z-8)**2) / 8)
    expected = ants.invert_displacement_field(
        ants.from_numpy(field, has_components=True),
        ants.from_numpy(np.zeros_like(field), has_components=True),
        maximum_number_of_iterations=20,
        max_error_tolerance_threshold=0.1,
        mean_error_tolerance_threshold=0.001,
    ).numpy()
    tensor = torch.from_numpy(field.transpose(3, 2, 1, 0).copy())[None]
    actual = _invert(tensor, torch.zeros_like(tensor), ImageDomain((n, n, n)), 20)
    np.testing.assert_allclose(actual.numpy()[0].transpose(3, 2, 1, 0), expected,
                               atol=1e-7, rtol=1e-5)


def test_kelly_kapowski_foreground_crop_matches_uncropped_and_handles_empty():
    ants = pytest.importorskip("ants")
    seg_core, gray_core, white_core = _synthetic_tensors(size=12)
    full_shape = (40, 44, 48)
    sl = (slice(14, 26), slice(16, 28), slice(18, 30))

    def embed(tensor):
        arr = np.zeros(full_shape, dtype=np.float32)
        arr[sl] = tensor.numpy()[0, 0].transpose(2, 1, 0)
        return ants.from_numpy(arr, spacing=(0.9, 1.0, 1.1), origin=(-20.0, -30.0, 10.0))

    seg_img, gray_img, white_img = embed(seg_core), embed(gray_core), embed(white_core)
    cropped = kelly_kapowski(
        seg_img, gray_img, white_img,
        iterations=3, integration_points=3, crop_foreground=True, device="cpu",
    )
    uncropped = kelly_kapowski(
        seg_img, gray_img, white_img,
        iterations=3, integration_points=3, crop_foreground=False, device="cpu",
    )
    assert cropped.shape == full_shape
    assert cropped.spacing == seg_img.spacing
    assert cropped.origin == seg_img.origin
    np.testing.assert_allclose(cropped.numpy(), uncropped.numpy(), atol=1e-5, rtol=1e-4)

    empty_seg = ants.from_numpy(np.zeros((16, 16, 16), dtype=np.float32))
    empty_out = kelly_kapowski(empty_seg, empty_seg, empty_seg, iterations=2, device="cpu")
    assert float(np.abs(empty_out.numpy()).max()) == 0.0


def test_kelly_kapowski_foreground_crop_matches_uncropped_oblique_mean_stopping():
    import math

    ants = pytest.importorskip("ants")
    seg_core, gray_core, white_core = _synthetic_tensors(size=12)
    full_shape = (40, 44, 48)
    sl = (slice(14, 26), slice(16, 28), slice(18, 30))
    th = 0.35
    direction = np.array(
        [
            [math.cos(th), -math.sin(th), 0.0],
            [math.sin(th), math.cos(th), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    def embed(tensor):
        arr = np.zeros(full_shape, dtype=np.float32)
        arr[sl] = tensor.numpy()[0, 0].transpose(2, 1, 0)
        return ants.from_numpy(
            arr,
            spacing=(0.9, 1.0, 1.1),
            origin=(-20.0, -30.0, 10.0),
            direction=direction,
        )

    seg_img, gray_img, white_img = embed(seg_core), embed(gray_core), embed(white_core)
    # gradient_step=0.2 triggers max_err > 0.1 so stopping depends on mean_err <= 0.001
    cropped = kelly_kapowski(
        seg_img,
        gray_img,
        white_img,
        iterations=3,
        integration_points=3,
        gradient_step=0.2,
        crop_foreground=True,
        device="cpu",
    )
    uncropped = kelly_kapowski(
        seg_img,
        gray_img,
        white_img,
        iterations=3,
        integration_points=3,
        gradient_step=0.2,
        crop_foreground=False,
        device="cpu",
    )
    assert cropped.shape == full_shape
    assert cropped.spacing == seg_img.spacing
    assert cropped.origin == seg_img.origin
    np.testing.assert_allclose(cropped.direction, seg_img.direction, atol=1e-7)
    np.testing.assert_allclose(cropped.numpy(), uncropped.numpy(), atol=1e-5, rtol=1e-4)


def test_direct_grid_context_oblique_direction_matches_spatial_transform():
    import math
    from antstorch.bspline_flows.spatial_transform import displacement_to_sampling_grid
    from antstorch.direct.core import _DirectGridContext

    th = 0.35
    direction = (
        (math.cos(th), -math.sin(th), 0.0),
        (math.sin(th), math.cos(th), 0.0),
        (0.0, 0.0, 1.0),
    )
    domain = ImageDomain((9, 11, 13), (0.8, 1.1, 1.3), (3.0, -5.0, 7.0), direction)
    disp = torch.randn(1, 3, 13, 11, 9, dtype=torch.float32) * 0.4
    ctx = _DirectGridContext(domain, disp.dtype, disp.device)
    assert not ctx.is_diagonal
    expected = displacement_to_sampling_grid(disp, domain, domain)
    actual = ctx.sampling_grid(disp)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_utility_cache_lru_and_clear():
    from antstorch.utilities._cache import clear_utility_caches, get_cached_data, get_cached_model

    clear_utility_caches()
    calls = {"m": 0, "d": 0}

    def build_m():
        calls["m"] += 1
        return torch.nn.Linear(2, 2).eval()

    def build_d():
        calls["d"] += 1
        return np.ones((4, 4), dtype=np.float32)

    m1 = get_cached_model(("test_m", "cpu"), build_m)
    m2 = get_cached_model(("test_m", "cpu"), build_m)
    assert m1 is m2 and calls["m"] == 1
    d1 = get_cached_data(("test_d",), build_d)
    d2 = get_cached_data(("test_d",), build_d)
    assert d1 is d2 and calls["d"] == 1
    clear_utility_caches()
    _ = get_cached_model(("test_m", "cpu"), build_m)
    assert calls["m"] == 2


def test_kelly_kapowski_tight_gm_wm_crop_excludes_non_cortical_labels():
    """Tight (2, 3) cropping ignores neck brainstem/CSF/cerebellum while matching uncropped."""
    ants = pytest.importorskip("ants")
    from antstorch.direct.bridge import _foreground_bbox_slices

    full_shape = (52, 56, 68)
    seg_arr = np.zeros(full_shape, dtype=np.float32)
    gray_arr = np.zeros(full_shape, dtype=np.float32)
    white_arr = np.zeros(full_shape, dtype=np.float32)

    # Cortical sphere (labels 2=GM, 3=WM) centered in superior cerebrum
    seg_core, gray_core, white_core = _synthetic_tensors(size=14)
    sl_cortex = (slice(19, 33), slice(21, 35), slice(34, 48))
    seg_arr[sl_cortex] = seg_core.numpy()[0, 0].transpose(2, 1, 0)
    gray_arr[sl_cortex] = gray_core.numpy()[0, 0].transpose(2, 1, 0)
    white_arr[sl_cortex] = white_core.numpy()[0, 0].transpose(2, 1, 0)

    # Add non-cortical Atropos labels extending far into neck/inferior FOV:
    # CSF=1 outer rim, deep GM=4, brainstem=5 down to z=2, cerebellum=6
    seg_arr[4:48, 4:52, 2:18] = 5.0   # brainstem extending into neck
    seg_arr[10:42, 8:28, 12:26] = 6.0  # cerebellum
    seg_arr[2:50, 2:54, 58:66] = 1.0   # superior CSF

    spacing = (1.0, 1.0, 1.0)
    origin = (-26.0, -28.0, -34.0)
    bbox = _foreground_bbox_slices(
        seg_arr,
        spacing=spacing,
        smoothing_sigma=1.0,
        velocity_smoothing_variance=1.5,
        thickness_prior=10.0,
        active_labels=(2, 3),
    )
    assert bbox is not None and len(bbox) == 3
    # Verify inferior neck (z < 18) is excluded by tight (2, 3) cropping
    assert bbox[2].start >= 18

    seg_img = ants.from_numpy(seg_arr, spacing=spacing, origin=origin)
    gray_img = ants.from_numpy(gray_arr, spacing=spacing, origin=origin)
    white_img = ants.from_numpy(white_arr, spacing=spacing, origin=origin)

    cropped = kelly_kapowski(
        seg_img,
        gray_img,
        white_img,
        iterations=5,
        integration_points=4,
        thickness_prior=10.0,
        crop_foreground=True,
        device="cpu",
    )
    uncropped = kelly_kapowski(
        seg_img,
        gray_img,
        white_img,
        iterations=5,
        integration_points=4,
        thickness_prior=10.0,
        crop_foreground=False,
        device="cpu",
    )

    c_np = cropped.numpy().ravel()
    u_np = uncropped.numpy().ravel()
    corr = float(np.corrcoef(c_np, u_np)[0, 1])
    mae = float(np.mean(np.abs(c_np - u_np)))
    assert corr > 0.99999, f"Expected r > 0.99999, got {corr}"
    assert mae < 1e-4, f"Expected MAE < 1e-4, got {mae}"

    # Fallback when active_labels has no voxels
    only_other = np.zeros((44, 44, 44), dtype=np.float32)
    only_other[20:24, 20:24, 20:24] = 9.0
    fb_bbox = _foreground_bbox_slices(only_other, spacing, 1.0, 1.5, active_labels=(2, 3))
    assert fb_bbox is not None and len(fb_bbox) == 3


def test_direct_cortical_thickness_defaults_preserved():
    """All cortical thickness defaults must remain 100% unchanged and convergence disabled by default."""
    import inspect
    from antstorch.direct import (
        direct_cortical_thickness,
        direct_cortical_thickness_batch,
        kelly_kapowski,
        kelly_kapowski_batch,
    )

    shared_defaults = {
        "iterations": 45,
        "gradient_step": 0.025,
        "smoothing_sigma": 1.0,
        "velocity_smoothing_variance": 1.5,
        "integration_points": 10,
        "thickness_prior": 10.0,
        "convergence_threshold": None,
        "convergence_window": 5,
        "min_iterations": 10,
    }
    for fn in (
        kelly_kapowski,
        kelly_kapowski_batch,
        direct_cortical_thickness,
        direct_cortical_thickness_batch,
    ):
        params = inspect.signature(fn).parameters
        for key, exp_val in shared_defaults.items():
            assert key in params, f"{fn.__name__} missing parameter {key}"
            assert params[key].default == exp_val, (
                f"{fn.__name__}.{key} default changed: got {params[key].default!r}, expected {exp_val!r}"
            )
    for core_fn in (direct_cortical_thickness, direct_cortical_thickness_batch):
        params = inspect.signature(core_fn).parameters
        assert params["inverse_iterations"].default == 20


def test_direct_outer_convergence_thin_vs_thick_and_zero_crosstalk_batch_parity():
    """Verify automatic outer convergence stops thin sheets earlier than thick sheets with 0.0 batch crosstalk."""
    ants = pytest.importorskip("ants")
    from antstorch.direct import (
        direct_cortical_thickness,
        direct_cortical_thickness_batch,
        kelly_kapowski,
        kelly_kapowski_batch,
    )

    def make_slab(shape_xyz, spacing, gm_mm, seed):
        rng = np.random.default_rng(seed)
        nx_i, ny_i, nz_i = shape_xyz
        xx = (np.arange(nx_i, dtype=np.float32) * float(spacing[0]))[:, None, None]
        wm_lo = 4.0 * float(spacing[0])
        wm_hi = 8.0 * float(spacing[0])
        gm_hi = wm_hi + float(gm_mm)

        seg_arr = np.zeros(shape_xyz, dtype=np.float32)
        wm_m = np.broadcast_to((xx >= wm_lo) & (xx < wm_hi), shape_xyz)
        gm_m = np.broadcast_to((xx >= wm_hi) & (xx < gm_hi), shape_xyz)
        sub = np.zeros_like(seg_arr)
        sub[wm_m] = 3.0
        sub[gm_m] = 2.0
        seg_arr[:, 3 : ny_i - 3, 3 : nz_i - 3] = sub[:, 3 : ny_i - 3, 3 : nz_i - 3]

        jit = rng.uniform(-0.015, 0.015, size=shape_xyz).astype(np.float32)
        gm_arr = np.clip((seg_arr == 2.0).astype(np.float32) * 0.94 + jit * (seg_arr > 0), 0.0, 1.0)
        wm_arr = np.clip((seg_arr == 3.0).astype(np.float32) * 0.94 - jit * (seg_arr > 0), 0.0, 1.0)
        origin = (-12.0 + seed, 8.0 - seed, 2.0)
        return (
            ants.from_numpy(seg_arr, origin=origin, spacing=spacing),
            ants.from_numpy(gm_arr, origin=origin, spacing=spacing),
            ants.from_numpy(wm_arr, origin=origin, spacing=spacing),
        )

    # Identical grid shape (28, 18, 18) at 0.5 mm so thin (1.5 mm) and thick (4.5 mm) share ONE batch bucket!
    sp = (0.5, 0.5, 0.5)
    thin_imgs = make_slab((28, 18, 18), sp, gm_mm=1.5, seed=11)
    thick_imgs = make_slab((28, 18, 18), sp, gm_mm=4.5, seed=22)

    def to_zyx_tensors(triple):
        return tuple(
            torch.from_numpy(np.ascontiguousarray(im.numpy().transpose(2, 1, 0), dtype=np.float32))[None, None]
            for im in triple
        )

    dom = ImageDomain((28, 18, 18), spacing=sp)
    thin_t = to_zyx_tensors(thin_imgs)
    thick_t = to_zyx_tensors(thick_imgs)

    core_kw = dict(
        iterations=45,
        gradient_step=0.025,
        integration_points=10,
        thickness_prior=6.0,
        convergence_threshold=0.002,
        convergence_window=5,
        min_iterations=10,
    )
    res_thin_conv = direct_cortical_thickness(*thin_t, dom, **core_kw)
    res_thick_conv = direct_cortical_thickness(*thick_t, dom, **core_kw)
    res_thin_45 = direct_cortical_thickness(
        *thin_t, dom, **{**core_kw, "convergence_threshold": None}
    )
    res_thick_45 = direct_cortical_thickness(
        *thick_t, dom, **{**core_kw, "convergence_threshold": None}
    )

    n_thin = len(res_thin_conv.energy_history)
    n_thick = len(res_thick_conv.energy_history)
    assert len(res_thin_45.energy_history) == 45
    assert 10 <= n_thin < n_thick < 45, f"Expected 10 <= n_thin ({n_thin}) < n_thick ({n_thick}) < 45"

    gm_thin = thin_t[0] == 2.0
    gm_thick = thick_t[0] == 2.0
    mae_thin = float((res_thin_conv.thickness[gm_thin] - res_thin_45.thickness[gm_thin]).abs().mean().item())
    mae_thick = float((res_thick_conv.thickness[gm_thick] - res_thick_45.thickness[gm_thick]).abs().mean().item())
    assert mae_thin < 0.03, f"Thin sheet converged MAE={mae_thin:.4f} mm >= 0.03 mm"
    assert mae_thick < 0.04, f"Thick sheet converged MAE={mae_thick:.4f} mm >= 0.04 mm"

    # Batch core call in a single bucket must preserve exact per-item energy_history length & 0.0 thickness diff
    batch_core = direct_cortical_thickness_batch(
        torch.cat([thin_t[0], thick_t[0]], dim=0),
        torch.cat([thin_t[1], thick_t[1]], dim=0),
        torch.cat([thin_t[2], thick_t[2]], dim=0),
        [dom, dom],
        **core_kw,
    )
    assert len(batch_core[0].energy_history) == n_thin
    assert len(batch_core[1].energy_history) == n_thick
    assert float((batch_core[0].thickness - res_thin_conv.thickness).abs().max().item()) == 0.0
    assert float((batch_core[1].thickness - res_thick_conv.thickness).abs().max().item()) == 0.0

    # End-to-end kelly_kapowski vs kelly_kapowski_batch zero-crosstalk test (crop_foreground=True & False)
    for crop_fg in (False, True):
        kk_kw = dict(
            iterations=45,
            gradient_step=0.025,
            integration_points=10,
            thickness_prior=6.0,
            crop_foreground=crop_fg,
            convergence_threshold=0.002,
            convergence_window=5,
            min_iterations=10,
            device="cpu",
        )
        solo_thin = kelly_kapowski(*thin_imgs, **kk_kw).numpy()
        solo_thick = kelly_kapowski(*thick_imgs, **kk_kw).numpy()
        batched = kelly_kapowski_batch([thin_imgs, thick_imgs], **kk_kw)
        diff_thin = float(np.max(np.abs(batched[0].numpy() - solo_thin)))
        diff_thick = float(np.max(np.abs(batched[1].numpy() - solo_thick)))
        assert diff_thin == 0.0, f"crop_foreground={crop_fg}: thin batch vs solo max_abs_diff={diff_thin}"
        assert diff_thick == 0.0, f"crop_foreground={crop_fg}: thick batch vs solo max_abs_diff={diff_thick}"


def test_mps_batch_indirect_msl_host_compile_and_exact_cpu_parity(tmp_path):
    """Compile kDirectBatchMSL on CPU via clang++ and verify indirect-dispatch early-stop matches CPU C++."""
    import ctypes
    import re
    import shutil
    import subprocess
    from pathlib import Path
    import antstorch._C as aot_c

    if shutil.which("clang++") is None:
        pytest.skip("clang++ unavailable")

    repo_root = Path(__file__).resolve().parents[2]
    mm_src = (repo_root / "csrc" / "mps" / "direct_3d.mm").read_text(encoding="utf-8")
    m = re.search(r'kDirectBatchMSL\s*=\s*R"MSL\((.*?)\)MSL"', mm_src, flags=re.S)
    assert m is not None, "Could not locate kDirectBatchMSL in csrc/mps/direct_3d.mm"
    msl_body = m.group(1)
    msl_clean = msl_body.replace("#include <metal_stdlib>", "").replace("using namespace metal;", "")
    msl_clean = re.sub(r"\[\[[^\]]+\]\]", "", msl_clean)

    cpp_shim = (
        r"""
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

using uint = unsigned int;
using std::abs;
using std::clamp;
using std::floor;
using std::isfinite;
using std::isinf;
using std::isnan;
using std::max;
using std::min;
using std::sqrt;

enum class mem_flags { mem_threadgroup };

namespace msl_ind_shim {
class Pool256 {
public:
    static Pool256& inst() { static Pool256 p; return p; }
    void barrier() {
        std::unique_lock<std::mutex> lk(bmu_);
        int g = gen_;
        if (++cnt_ == 256) { cnt_ = 0; ++gen_; bcv_.notify_all(); }
        else { bcv_.wait(lk, [&] { return gen_ != g; }); }
    }
    void run(int nb, const std::function<void(uint, uint)>& fn) {
        if (nb <= 0) return;
        { std::lock_guard<std::mutex> lk(wmu_); nb_ = nb; fn_ = &fn; done_ = 0; ++jid_; }
        wcv_.notify_all();
        std::unique_lock<std::mutex> lk(wmu_);
        dcv_.wait(lk, [&] { return done_ == 256; });
    }
    ~Pool256() {
        { std::lock_guard<std::mutex> lk(wmu_); stop_ = true; ++jid_; }
        wcv_.notify_all();
        for (auto& t : th_) if (t.joinable()) t.join();
    }
private:
    Pool256() {
        for (uint i = 0; i < 256; ++i) th_.emplace_back([this, i] {
            int seen = 0;
            while (true) {
                const std::function<void(uint, uint)>* f = nullptr; int nb = 0;
                { std::unique_lock<std::mutex> lk(wmu_); wcv_.wait(lk, [&]{ return jid_ != seen; }); seen = jid_; if (stop_) return; f = fn_; nb = nb_; }
                for (int b = 0; b < nb; ++b) { (*f)(uint(b), i); barrier(); }
                { std::lock_guard<std::mutex> lk(wmu_); if (++done_ == 256) dcv_.notify_one(); }
            }
        });
    }
    std::vector<std::thread> th_;
    std::mutex bmu_, wmu_;
    std::condition_variable bcv_, wcv_, dcv_;
    int cnt_ = 0, gen_ = 0, jid_ = 0, nb_ = 0, done_ = 0;
    bool stop_ = false;
    const std::function<void(uint, uint)>* fn_ = nullptr;
};
}
inline void threadgroup_barrier(mem_flags) { msl_ind_shim::Pool256::inst().barrier(); }
#define kernel
#define device
#define constant const
#define thread
#define threadgroup static
"""
        + msl_clean
        + r"""
extern "C" void run_msl_indirect_invert(
    const float* field, float* v, const float* m_vox_batch, const int* dims,
    const float* mean_denoms, float* err, float* snorm,
    int batch, int z_max, int y_max, int x_max, int iterations,
    float max_thresh, float mean_thresh, uint* out_final_indirect
) {
    int vol = z_max * y_max * x_max;
    int nb = (vol + 255) / 256;
    std::vector<float> block_stats(batch * nb * 2, 0.0f);
    std::vector<float> state_batch(batch * 3, 0.0f);
    std::vector<int> upd_items(batch, 0);
    std::vector<int> act_items(batch, 0);
    int counts[2] = {0, 0};
    uint indirect_args[9] = {0};

    for (int it = 0; it < iterations; ++it) {
        BatchGridParams pr{batch, 3, z_max, y_max, x_max, 0, 0, 0, max_thresh, mean_thresh, it, nb};
        if (it == 0) {
            msl_ind_shim::Pool256::inst().run(batch * nb, [&](uint gid, uint lid) {
                direct_invert_res_batch_kern(field, v, m_vox_batch, dims, state_batch.data(), err, snorm, block_stats.data(), pr, gid, lid);
            });
            msl_ind_shim::Pool256::inst().run(batch, [&](uint gid, uint lid) {
                direct_invert_reduce_batch_kern(block_stats.data(), mean_denoms, state_batch.data(), dims, pr, gid, lid);
            });
        } else {
            msl_ind_shim::Pool256::inst().run(int(indirect_args[3]), [&](uint gid, uint lid) {
                direct_invert_res_indirect_kern(field, v, m_vox_batch, dims, act_items.data(), err, snorm, block_stats.data(), pr, gid, lid);
            });
            msl_ind_shim::Pool256::inst().run(int(indirect_args[6]), [&](uint gid, uint lid) {
                direct_invert_reduce_indirect_kern(block_stats.data(), mean_denoms, state_batch.data(), act_items.data(), pr, gid, lid);
            });
        }
        for (uint lid = 0; lid < 32; ++lid) {
            direct_invert_pack_active_kern(state_batch.data(), upd_items.data(), act_items.data(), counts, indirect_args, pr, lid);
        }
        BatchGridParams pu = pr;
        pu.param0 = (it == 0) ? 0.75f : 0.5f;
        int n_upd_groups = int(indirect_args[0]);
        for (int g = 0; g < n_upd_groups; ++g) {
            for (uint lid = 0; lid < 256; ++lid) {
                direct_invert_upd_indirect_kern(v, err, snorm, dims, state_batch.data(), upd_items.data(), pu, uint(g), lid);
            }
        }
    }
    for (int i = 0; i < 9; ++i) out_final_indirect[i] = indirect_args[i];
}
"""
    )
    cpp_path = tmp_path / "msl_indirect_host.cpp"
    so_path = tmp_path / "msl_indirect_host.so"
    cpp_path.write_text(cpp_shim, encoding="utf-8")
    subprocess.run(
        ["clang++", "-O2", "-std=c++17", "-Wall", "-Werror", "-shared", "-fPIC", str(cpp_path), "-o", str(so_path)],
        check=True,
    )

    lib = ctypes.CDLL(str(so_path))
    fn = lib.run_msl_indirect_invert
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_void_p,
    ]

    # Build 3-item batch: item 0 tiny displacement (fast stop), item 1 smooth displacement, item 2 frozen (dims=0)
    batch, nz, ny, nx = 3, 10, 11, 12
    g = torch.Generator().manual_seed(99)
    zz, yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, nz),
        torch.linspace(-1.0, 1.0, ny),
        torch.linspace(-1.0, 1.0, nx),
        indexing="ij",
    )
    env = torch.exp(-3.0 * (xx**2 + yy**2 + zz**2))[None]
    field = torch.zeros((batch, 3, nz, ny, nx), dtype=torch.float32)
    field[0] = 0.02 * env
    field[1] = 0.45 * env + 0.05 * torch.randn((3, nz, ny, nx), generator=g) * env
    field[2] = 0.80 * env

    v_init = torch.zeros_like(field)
    v_init[2] = 7.25  # frozen item must remain untouched at 7.25!
    m_vox = torch.zeros((batch, 12), dtype=torch.float32)
    for b_i in range(batch):
        m_vox[b_i, 0] = 1.0
        m_vox[b_i, 4] = 1.0
        m_vox[b_i, 8] = 1.0
        m_vox[b_i, 9:12] = 1.0

    dims = torch.tensor([[nz, ny, nx], [nz, ny, nx], [0, 0, 0]], dtype=torch.int32)
    mean_denoms = torch.tensor([float(nz * ny * nx), float(nz * ny * nx), 1.0], dtype=torch.float32)

    v_cpu = v_init.clone()
    err_cpu = torch.zeros_like(field)
    sn_cpu = torch.zeros((batch, 1, nz, ny, nx), dtype=torch.float32)
    aot_c.direct_invert_batch_3d_cpu(field, v_cpu, m_vox, dims, mean_denoms, err_cpu, sn_cpu, 20, 0.1, 0.001)

    v_msl = v_init.clone()
    err_msl = torch.zeros_like(field)
    sn_msl = torch.zeros((batch, 1, nz, ny, nx), dtype=torch.float32)
    final_ind = np.zeros(9, dtype=np.uint32)
    fn(
        field.data_ptr(),
        v_msl.data_ptr(),
        m_vox.data_ptr(),
        dims.data_ptr(),
        mean_denoms.data_ptr(),
        err_msl.data_ptr(),
        sn_msl.data_ptr(),
        batch,
        nz,
        ny,
        nx,
        20,
        0.1,
        0.001,
        final_ind.ctypes.data,
    )

    assert float((v_msl[2] - 7.25).abs().max().item()) == 0.0, "Frozen item dims=(0,0,0) must not be modified"
    assert float((v_msl[:2] - v_cpu[:2]).abs().max().item()) < 1e-6
    assert tuple(int(final_ind[i]) for i in (0, 3, 6)) == (0, 0, 0), f"Expected 0 indirect groups at end, got {final_ind}"


@pytest.mark.mps
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_mps_batch_fast_kernels_exact_cpu_parity():
    """Verify 3D-grid and active-voxel-compacted MPS batch DiReCT kernels match CPU C++."""
    from antstorch._aot import get_aot_op
    from antstorch.direct import direct_cortical_thickness_batch

    g = torch.Generator().manual_seed(1234)
    batch, nz, ny, nx = 5, 16, 18, 14
    dims_c = torch.tensor(
        [[16, 18, 14], [13, 15, 12], [0, 0, 0], [16, 18, 14], [14, 16, 13]],
        dtype=torch.int32,
    )
    dims_m = dims_c.to("mps")
    mv_c = torch.zeros((batch, 12), dtype=torch.float32)
    mv_c[:, [0, 4, 8]] = 2.0
    mv_c[:, 9:12] = 2.0
    mv_m = mv_c.to("mps")

    # 1. conv1d_batch_3d_cf (1-ch and 3-ch, all 3 axes, mixed radii including 0)
    for ch in (1, 3):
        for ax in (0, 1, 2):
            src_c = torch.randn((batch, ch, nz, ny, nx), generator=g)
            w_c = torch.softmax(torch.randn((batch, 9), generator=g), dim=1)
            rad_c = torch.tensor([4, 2, 4, 0, 3], dtype=torch.int32)
            dst_c = torch.full_like(src_c, -99.0)
            dst_m = dst_c.to("mps")
            get_aot_op(torch.device("cpu"), "conv1d_batch_3d_cf")(
                src_c, w_c, rad_c, dims_c, dst_c, batch, ch, nz, ny, nx, ax
            )
            get_aot_op(torch.device("mps"), "conv1d_batch_3d_cf")(
                src_c.to("mps"), w_c.to("mps"), rad_c.to("mps"), dims_m, dst_m, batch, ch, nz, ny, nx, ax
            )
            assert float((dst_c - dst_m.cpu()).abs().max().item()) < 1e-5

    # 2. direct_binary_contour_batch_3d
    mask_c = (torch.rand((batch, 1, nz, ny, nx), generator=g) > 0.5).float()
    cnt_c = torch.full_like(mask_c, -1.0)
    cnt_m = cnt_c.to("mps")
    get_aot_op(torch.device("cpu"), "direct_binary_contour_batch_3d")(mask_c, dims_c, cnt_c)
    get_aot_op(torch.device("mps"), "direct_binary_contour_batch_3d")(mask_c.to("mps"), dims_m, cnt_m)
    assert float((cnt_c - cnt_m.cpu()).abs().max().item()) == 0.0

    # 3. direct_invert_batch_3d (sparse, dense, frozen, all-zero, nonzero boundary v)
    fld_c = torch.randn((batch, 3, nz, ny, nx), generator=g) * 0.2
    fld_c[0, :, :10] = 0.0  # sparse item
    fld_c[3].zero_()  # all-zero item
    v_c = torch.randn((batch, 3, nz, ny, nx), generator=g) * 0.08
    v_c[0, :, :10] = 0.0
    v_c[2] = 7.25  # frozen item must remain untouched
    v_c[3].zero_()
    v_m = v_c.to("mps")
    md_c = torch.tensor([float(nz * ny * nx)] * batch, dtype=torch.float32)
    err_c, sn_c = torch.empty_like(fld_c), torch.empty((batch, 1, nz, ny, nx))
    err_m, sn_m = torch.empty_like(fld_c, device="mps"), torch.empty((batch, 1, nz, ny, nx), device="mps")
    get_aot_op(torch.device("cpu"), "direct_invert_batch_3d")(
        fld_c, v_c, mv_c, dims_c, md_c, err_c, sn_c, 20, 0.1, 0.001
    )
    get_aot_op(torch.device("mps"), "direct_invert_batch_3d")(
        fld_c.to("mps"), v_m, mv_m, dims_m, md_c.to("mps"), err_m, sn_m, 20, 0.1, 0.001
    )
    assert float((v_m[2].cpu() - 7.25).abs().max().item()) == 0.0
    assert float(v_m[3].cpu().abs().max().item()) == 0.0
    assert float((v_c - v_m.cpu()).abs().max().item()) < 1e-5

    # 4. direct_grad_force_batch_3d & direct_post_update_batch_3d & direct_zero_boundary_batch_3d
    sw_c = torch.randn((batch, 1, nz, ny, nx), generator=g)
    ww_c = torch.rand((batch, 1, nz, ny, nx), generator=g)
    gp_c = torch.rand((batch, 1, nz, ny, nx), generator=g)
    gm_c = (torch.rand((batch, 1, nz, ny, nx), generator=g) > 0.7).float()
    fwd_c = torch.randn((batch, 3, nz, ny, nx), generator=g)
    fwd_m = fwd_c.to("mps")
    en_c = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], dtype=torch.float32)
    en_m = en_c.to("mps")
    get_aot_op(torch.device("cpu"), "direct_grad_force_batch_3d")(
        sw_c, ww_c, gp_c, gm_c, mv_c, dims_c, fwd_c, en_c, 0.025
    )
    get_aot_op(torch.device("mps"), "direct_grad_force_batch_3d")(
        sw_c.to("mps"), ww_c.to("mps"), gp_c.to("mps"), gm_c.to("mps"), mv_m, dims_m, fwd_m, en_m, 0.025
    )
    assert float((fwd_c - fwd_m.cpu()).abs().max().item()) < 1e-5
    assert float((en_c - en_m.cpu()).abs().max().item()) < 1e-3

    zb_c = torch.randn((batch, 3, nz, ny, nx), generator=g)
    zb_m = zb_c.to("mps")
    get_aot_op(torch.device("cpu"), "direct_zero_boundary_batch_3d")(zb_c, dims_c)
    get_aot_op(torch.device("mps"), "direct_zero_boundary_batch_3d")(zb_m, dims_m)
    assert float((zb_c - zb_m.cpu()).abs().max().item()) == 0.0

    # 5. End-to-end direct_cortical_thickness_batch CPU vs MPS parity
    seg, gp_s, wp_s = _synthetic_tensors(size=12)
    dom = ImageDomain((12, 12, 12))
    seg_b = seg.repeat(2, 1, 1, 1, 1).contiguous()
    gp_b = gp_s.repeat(2, 1, 1, 1, 1).contiguous()
    wp_b = wp_s.repeat(2, 1, 1, 1, 1).contiguous()
    res_c = direct_cortical_thickness_batch(seg_b, gp_b, wp_b, [dom, dom], iterations=6, integration_points=4)
    res_m = direct_cortical_thickness_batch(
        seg_b.to("mps"), gp_b.to("mps"), wp_b.to("mps"), [dom, dom], iterations=6, integration_points=4
    )
    for b_i in range(2):
        assert float((res_c[b_i].thickness - res_m[b_i].thickness.cpu()).abs().max().item()) < 1e-4





