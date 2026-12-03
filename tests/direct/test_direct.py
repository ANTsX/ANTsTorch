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


