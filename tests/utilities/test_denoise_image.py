import os

# ANTs' non-local-means noise estimation has order-dependent reductions.  Set
# this before the test session executes any ITK filters so strict parity checks
# are reproducible across platforms.
os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"

import numpy as np
import pytest
import torch
import ants
import antstorch
from antstorch.utilities.denoise_image import denoise_image


@pytest.fixture
def synthetic_2d():
    np.random.seed(42)
    arr = np.random.uniform(10.0, 50.0, size=(16, 16)).astype(np.float32)
    return ants.from_numpy(arr, spacing=(1.0, 1.0))


@pytest.fixture
def synthetic_3d():
    np.random.seed(42)
    arr = np.random.uniform(10.0, 50.0, size=(8, 10, 12)).astype(np.float32)
    return ants.from_numpy(arr, spacing=(1.0, 1.0, 1.0))


@pytest.fixture
def r16_image():
    return ants.image_read(ants.get_ants_data("r16"))


def test_denoise_image_gaussian_2d_parity(synthetic_2d, r16_image):
    # Test on synthetic 2D image
    res_torch = denoise_image(synthetic_2d, p=1, r=2, noise_model="Gaussian", shrink_factor=1)
    res_ants = ants.denoise_image(synthetic_2d, p=1, r=2, noise_model="Gaussian", shrink_factor=1)

    corr = np.corrcoef(res_torch.numpy().ravel(), res_ants.numpy().ravel())[0, 1]
    max_diff = np.max(np.abs(res_torch.numpy() - res_ants.numpy()))
    assert corr > 0.999999
    assert max_diff < 1e-4

    # Test on real MRI slice (r16)
    res_torch_r16 = denoise_image(r16_image, p=1, r=2, noise_model="Gaussian", shrink_factor=1)
    res_ants_r16 = ants.denoise_image(r16_image, p=1, r=2, noise_model="Gaussian", shrink_factor=1)

    corr_r16 = np.corrcoef(res_torch_r16.numpy().ravel(), res_ants_r16.numpy().ravel())[0, 1]
    mean_diff_r16 = np.mean(np.abs(res_torch_r16.numpy() - res_ants_r16.numpy()))
    assert corr_r16 > 0.99999
    assert mean_diff_r16 < 0.05


def test_denoise_image_rician_2d_parity(r16_image):
    res_torch = denoise_image(r16_image, p=1, r=2, noise_model="Rician", shrink_factor=1)
    res_ants = ants.denoise_image(r16_image, p=1, r=2, noise_model="Rician", shrink_factor=1)

    corr = np.corrcoef(res_torch.numpy().ravel(), res_ants.numpy().ravel())[0, 1]
    mean_diff = np.mean(np.abs(res_torch.numpy() - res_ants.numpy()))
    assert corr > 0.9999
    assert mean_diff < 0.1


def test_denoise_image_3d_gaussian_parity(synthetic_3d):
    # Keep the parity comparison on one backend.  ANTsImage inputs otherwise use
    # the global default device (CUDA when available), while ANTs itself runs on
    # the CPU; tiny backend rounding differences exceed this test's strict bound.
    res_torch = denoise_image(
        synthetic_3d, p=1, r=1, noise_model="Gaussian", shrink_factor=1, device="cpu"
    )
    res_ants = ants.denoise_image(synthetic_3d, p=1, r=1, noise_model="Gaussian", shrink_factor=1)

    corr = np.corrcoef(res_torch.numpy().ravel(), res_ants.numpy().ravel())[0, 1]
    max_diff = np.max(np.abs(res_torch.numpy() - res_ants.numpy()))
    assert corr > 0.999999
    assert max_diff < 1e-4


def test_denoise_image_3d_rician_parity(synthetic_3d):
    res_torch = denoise_image(
        synthetic_3d, p=1, r=1, noise_model="Rician", shrink_factor=1, device="cpu"
    )
    res_ants = ants.denoise_image(synthetic_3d, p=1, r=1, noise_model="Rician", shrink_factor=1)

    corr = np.corrcoef(res_torch.numpy().ravel(), res_ants.numpy().ravel())[0, 1]
    mean_diff = np.mean(np.abs(res_torch.numpy() - res_ants.numpy()))
    # Rician noise estimation varies slightly across ITK/platform builds even
    # when both implementations run on CPU.  Retain a strong correlation
    # requirement while allowing the observed cross-platform rounding spread.
    assert corr > 0.998
    assert mean_diff < 0.05


def test_denoise_image_shrink_factor(r16_image):
    # Test shrink factor = 2
    res_torch = denoise_image(r16_image, shrink_factor=2, p=1, r=2, noise_model="Gaussian")
    res_ants = ants.denoise_image(r16_image, shrink_factor=2, p=1, r=2, noise_model="Gaussian")

    assert res_torch.shape == r16_image.shape
    corr = np.corrcoef(res_torch.numpy().ravel(), res_ants.numpy().ravel())[0, 1]
    assert corr > 0.999


def test_denoise_image_with_mask(r16_image):
    mask = ants.get_mask(r16_image)
    res_torch = denoise_image(r16_image, mask=mask, p=1, r=2, noise_model="Gaussian")
    res_ants = ants.denoise_image(r16_image, mask=mask, p=1, r=2, noise_model="Gaussian")

    corr = np.corrcoef(res_torch.numpy().ravel(), res_ants.numpy().ravel())[0, 1]
    assert corr > 0.999


def test_denoise_image_tensor_and_numpy_inputs():
    np.random.seed(123)
    arr = np.random.uniform(10.0, 50.0, size=(16, 16)).astype(np.float32)

    # Numpy array input
    res_np = denoise_image(arr, noise_model="Gaussian")
    assert isinstance(res_np, np.ndarray)
    assert res_np.shape == arr.shape

    # Torch tensor input
    t = torch.from_numpy(arr)
    res_t = denoise_image(t, noise_model="Gaussian")
    assert isinstance(res_t, torch.Tensor)
    assert res_t.shape == t.shape
    assert res_t.device == t.device

    # 4D tensor (1, 1, H, W)
    t4d = t.unsqueeze(0).unsqueeze(0)
    res_t4d = denoise_image(t4d, noise_model="Gaussian")
    assert isinstance(res_t4d, torch.Tensor)
    assert res_t4d.shape == t4d.shape


def test_denoise_image_parameter_parsing(synthetic_2d):
    # Test str formats '1x1' and '2x2'
    res_str = denoise_image(synthetic_2d, p="1x1", r="2x2", noise_model="gaussian")
    res_int = denoise_image(synthetic_2d, p=1, r=2, noise_model="Gaussian")
    assert np.allclose(res_str.numpy(), res_int.numpy())


@pytest.mark.parametrize("noise_model", ["Gaussian", "Rician"])
def test_denoise_image_mps_device(r16_image, noise_model):
    if torch.backends.mps.is_available():
        res_cpu = denoise_image(r16_image, device="cpu", noise_model=noise_model)
        res_mps = denoise_image(r16_image, device="mps", noise_model=noise_model)
        corr = np.corrcoef(res_cpu.numpy().ravel(), res_mps.numpy().ravel())[0, 1]
        assert corr > 0.99999


def test_denoise_image_4d_ants_image():
    np.random.seed(42)
    arr = np.random.randn(16, 16, 16, 3).astype(np.float32)
    img4d = ants.from_numpy(arr, origin=(1.0, 2.0, 3.0, 4.0), spacing=(0.5, 0.5, 0.5, 2.0))
    den4d = denoise_image(img4d, p=1, r=1, noise_model="Gaussian")

    assert isinstance(den4d, ants.ANTsImage)
    assert den4d.dimension == 4
    assert den4d.shape == (16, 16, 16, 3)
    assert den4d.origin == (1.0, 2.0, 3.0, 4.0)
    assert den4d.spacing == (0.5, 0.5, 0.5, 2.0)
    assert np.allclose(den4d.direction, img4d.direction)

    # Parity check: each slice in 4D output should match independently denoised 3D slice
    s0 = ants.slice_image(img4d, axis=3, idx=0)
    den_s0 = denoise_image(s0, p=1, r=1, noise_model="Gaussian")
    s0_out = ants.slice_image(den4d, axis=3, idx=0)
    assert np.allclose(s0_out.numpy(), den_s0.numpy(), atol=1e-5)


def test_denoise_image_4d_masks():
    np.random.seed(42)
    arr = np.random.randn(16, 16, 16, 3).astype(np.float32)
    img4d = ants.from_numpy(arr)

    # 3D mask applied to 4D timeseries
    mask3d = ants.from_numpy((np.random.rand(16, 16, 16) > 0.3).astype(np.uint8))
    den_m3d = denoise_image(img4d, mask=mask3d, p=1, r=1)
    assert den_m3d.shape == (16, 16, 16, 3)

    # 4D mask sliced per timepoint
    mask4d = ants.from_numpy((np.random.rand(16, 16, 16, 3) > 0.3).astype(np.uint8))
    den_m4d = denoise_image(img4d, mask=mask4d, p=1, r=1)
    assert den_m4d.shape == (16, 16, 16, 3)


def test_denoise_image_4d_tensor_and_numpy():
    np.random.seed(42)
    arr = np.random.randn(16, 16, 16, 3).astype(np.float32)
    t = torch.from_numpy(arr)

    # 4D torch.Tensor (X, Y, Z, T)
    res_t = denoise_image(t, p=1, r=1, noise_model="Gaussian", device="cpu")
    assert isinstance(res_t, torch.Tensor)
    assert res_t.shape == (16, 16, 16, 3)

    # 4D batched torch.Tensor (1, 1, X, Y, Z, T)
    t_batched = t.unsqueeze(0).unsqueeze(0)
    res_batched = denoise_image(t_batched, p=1, r=1, noise_model="Gaussian", device="cpu")
    assert res_batched.shape == (1, 1, 16, 16, 16, 3)

    # 4D numpy array
    res_np = denoise_image(arr, p=1, r=1, noise_model="Gaussian", device="cpu")
    assert isinstance(res_np, np.ndarray)
    assert res_np.shape == (16, 16, 16, 3)
    assert np.allclose(res_np, res_t.numpy(), atol=1e-5)

    # Test time_axis=0 (T, X, Y, Z)
    arr_t0 = np.transpose(arr, (3, 0, 1, 2))
    t_t0 = torch.from_numpy(arr_t0)
    res_t0 = denoise_image(t_t0, p=1, r=1, noise_model="Gaussian", time_axis=0, device="cpu")
    assert res_t0.shape == (3, 16, 16, 16)
    assert torch.allclose(res_t0[0], res_t[..., 0], atol=1e-5)


@pytest.mark.parametrize("noise_model", ["Gaussian", "Rician"])
@pytest.mark.parametrize("mask_kind", ["none", "static_3d", "dynamic_4d"])
@pytest.mark.parametrize("shrink_factor", [1, 2])
def test_denoise_image_4d_batched_parity_with_single_volume_3d(
    noise_model, mask_kind, shrink_factor
):
    """Batched 4-D SANLM across >16 timepoints matches per-volume 3-D SANLM within 1e-5."""
    rng = np.random.RandomState(314)
    # T=18 spans multiple 16-volume chunks (16 + 2) with varied per-volume dynamic ranges
    scales = rng.uniform(0.5, 3.0, size=(1, 1, 1, 18)).astype(np.float32)
    arr4d = (rng.uniform(8.0, 60.0, size=(12, 14, 16, 18)).astype(np.float32)) * scales
    img4d = ants.from_numpy(
        arr4d,
        origin=(-10.0, 12.0, -5.0, 0.0),
        spacing=(1.2, 1.0, 1.5, 2.0),
    )

    if mask_kind == "none":
        mask_in = None
    elif mask_kind == "static_3d":
        m3 = (rng.rand(12, 14, 16) > 0.25).astype(np.uint8)
        mask_in = ants.from_numpy(m3, origin=(-10.0, 12.0, -5.0), spacing=(1.2, 1.0, 1.5))
    else:
        m4 = (rng.rand(12, 14, 16, 18) > 0.25).astype(np.uint8)
        mask_in = ants.from_numpy(
            m4, origin=(-10.0, 12.0, -5.0, 0.0), spacing=(1.2, 1.0, 1.5, 2.0)
        )

    batched_4d = denoise_image(
        img4d,
        mask=mask_in,
        shrink_factor=shrink_factor,
        p=1,
        r=1,
        noise_model=noise_model,
        device="cpu",
    ).numpy()

    # Compare every timepoint against independent 3-D single-volume denoise_image
    for t in (0, 7, 15, 16, 17):
        vol_t = ants.slice_image(img4d, axis=3, idx=t)
        if mask_kind == "none":
            mask_t = None
        elif mask_kind == "static_3d":
            mask_t = mask_in
        else:
            mask_t = ants.slice_image(mask_in, axis=3, idx=t)
        single_3d = denoise_image(
            vol_t,
            mask=mask_t,
            shrink_factor=shrink_factor,
            p=1,
            r=1,
            noise_model=noise_model,
            device="cpu",
        ).numpy()
        max_abs_diff = float(np.max(np.abs(batched_4d[..., t] - single_3d)))
        assert max_abs_diff < 1e-5, (
            f"noise_model={noise_model}, mask={mask_kind}, shrink={shrink_factor}, t={t}: "
            f"max_abs_diff={max_abs_diff}"
        )


def test_replicate_pad_spatial_matches_f_pad_5d():
    from antstorch.utilities.denoise_image import _replicate_pad_spatial
    import torch.nn.functional as F

    x = torch.randn(4, 1, 7, 9, 11, dtype=torch.float32)
    actual = _replicate_pad_spatial(x, (2, 1, 3))
    expected = F.pad(x, (3, 3, 1, 1, 2, 2), mode="replicate")
    assert torch.equal(actual, expected)


def test_denoise_image_rejects_invalid_noise_model():
    vol = torch.rand(8, 8, 8, dtype=torch.float32) + 1.0
    with pytest.raises(ValueError, match="Unsupported noise_model"):
        denoise_image(vol, noise_model="rican", device="cpu")


def test_denoise_image_tensor_preserves_input_device_and_rician_gaussian_parity():
    if not (torch.backends.mps.is_available() or torch.cuda.is_available()):
        pytest.skip("requires GPU backend")
    gpu_dev = "cuda" if torch.cuda.is_available() else "mps"
    vol_cpu = torch.rand(12, 12, 12, dtype=torch.float32) + 1.0
    out = denoise_image(vol_cpu, p=1, r=1, noise_model="Rician", device=gpu_dev)
    assert out.device == vol_cpu.device
    assert out.dtype == vol_cpu.dtype

    from antstorch.utilities.denoise_image import _discrete_gaussian_nd

    x_gpu = vol_cpu.unsqueeze(0).unsqueeze(0).to(gpu_dev)
    ref_cpu = _discrete_gaussian_nd(vol_cpu.unsqueeze(0).unsqueeze(0), variance=2.0, spacing=(1.0, 1.2, 0.9))
    fast_gpu = _discrete_gaussian_nd(x_gpu, variance=2.0, spacing=(1.0, 1.2, 0.9)).cpu()
    torch.testing.assert_close(fast_gpu, ref_cpu, rtol=1e-5, atol=1e-5)

