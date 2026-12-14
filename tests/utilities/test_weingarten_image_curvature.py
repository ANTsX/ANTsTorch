import numpy as np
import pytest
import ants
import scipy.ndimage as ndimage
import torch

from antstorch.utilities.weingarten_image_curvature import weingarten_image_curvature
from ants.ops.weingarten_image_curvature import weingarten_image_curvature as ants_weingarten_image_curvature


@pytest.fixture
def test_sphere_image():
    # Construct a 3D sphere to compute curvature
    x, y, z = np.ogrid[-15:16, -15:16, -15:16]
    # Avoid an exactly stationary center voxel.  The ANTs/ITK reference
    # normalizes its zero gradient without guarding against zero and can stall
    # in the subsequent eigensolve; a sub-voxel offset preserves the phantom.
    r = np.sqrt((x - 0.17) ** 2 + (y - 0.23) ** 2 + (z - 0.31) ** 2)
    vol = np.where(r < 10.0, 1.0 - (r / 10.0) ** 2, 0.0).astype(np.float32)
    vol = ndimage.gaussian_filter(vol, sigma=1.0)
    return ants.from_numpy(vol, origin=(0, 0, 0), spacing=(1.0, 1.0, 1.0))


@pytest.fixture
def test_sphere_anisotropic():
    # Construct a 3D sphere with anisotropic spacing
    x, y, z = np.ogrid[-15:16, -15:16, -15:16]
    r = np.sqrt((x - 0.17) ** 2 + (y - 0.23) ** 2 + (z - 0.31) ** 2)
    vol = np.where(r < 10.0, 1.0 - (r / 10.0) ** 2, 0.0).astype(np.float32)
    vol = ndimage.gaussian_filter(vol, sigma=1.0)
    return ants.from_numpy(vol, origin=(0, 0, 0), spacing=(1.2, 1.5, 1.8))


def test_weingarten_torch_vs_py_isotropic(test_sphere_image):
    image = test_sphere_image

    # 1. Mean curvature
    curv_torch = weingarten_image_curvature(image, sigma=1.5, opt="mean")
    curv_py = ants_weingarten_image_curvature(image, sigma=1.5, opt="mean")

    arr_torch = curv_torch.numpy()
    arr_py = curv_py.numpy()

    # Compare only in the non-zero region (excluding margins) where intensity is significant
    mask = (arr_torch != 0.0) & (image.numpy() > 0.01)
    assert np.any(mask)

    max_diff = np.max(np.abs(arr_torch[mask] - arr_py[mask]))
    corr = np.corrcoef(arr_torch[mask], arr_py[mask])[0, 1]

    assert max_diff < 1e-3
    assert corr > 0.999


def test_weingarten_torch_vs_py_anisotropic(test_sphere_anisotropic):
    image = test_sphere_anisotropic

    # 2. Gaussian curvature with anisotropic spacing
    curv_torch = weingarten_image_curvature(image, sigma=2.0, opt="gaussian")
    curv_py = ants_weingarten_image_curvature(image, sigma=2.0, opt="gaussian")

    arr_torch = curv_torch.numpy()
    arr_py = curv_py.numpy()

    mask = (arr_torch != 0.0) & (image.numpy() > 0.01)
    assert np.any(mask)

    max_diff = np.max(np.abs(arr_torch[mask] - arr_py[mask]))
    corr = np.corrcoef(arr_torch[mask], arr_py[mask])[0, 1]

    assert max_diff < 0.01
    assert corr > 0.999


def test_weingarten_torch_options(test_sphere_image):
    image = test_sphere_image

    # Check that all options run and match Python/ITK reference
    for opt in ["mean", "gaussian", "characterize"]:
        curv_torch = weingarten_image_curvature(image, sigma=1.5, opt=opt)
        curv_py = ants_weingarten_image_curvature(image, sigma=1.5, opt=opt)

        arr_torch = curv_torch.numpy()
        arr_py = curv_py.numpy()

        mask = (arr_torch != 0.0) & (image.numpy() > 0.01)

        if opt == "characterize":
            # Classification must match exactly
            mismatches = np.sum(arr_torch[mask] != arr_py[mask])
            assert mismatches == 0
        else:
            max_diff = np.max(np.abs(arr_torch[mask] - arr_py[mask]))
            corr = np.corrcoef(arr_torch[mask], arr_py[mask])[0, 1]
            assert max_diff < 0.01
            assert corr > 0.999


def test_weingarten_torch_masking(test_sphere_image):
    image = test_sphere_image
    # Define a binary mask restricting to center
    mask_arr = (image.numpy() > 0.1).astype(np.float32)
    mask = ants.from_numpy(mask_arr, origin=image.origin, spacing=image.spacing)

    curv_torch_masked = weingarten_image_curvature(image, sigma=1.5, opt="mean", mask=mask)
    curv_torch_unmasked = weingarten_image_curvature(image, sigma=1.5, opt="mean")

    arr_masked = curv_torch_masked.numpy()
    arr_unmasked = curv_torch_unmasked.numpy()

    # Inside the mask, they should match
    inner_mask = (mask_arr > 0.0) & (arr_unmasked != 0.0)
    assert np.allclose(arr_masked[inner_mask], arr_unmasked[inner_mask], atol=1e-5)

    # Outside the mask, output should be completely zero
    outer_mask = mask_arr == 0.0
    assert np.all(arr_masked[outer_mask] == 0.0)


def test_weingarten_torch_2d():
    # Construct a 2D circle
    x, y = np.ogrid[-15:16, -15:16]
    r = np.sqrt((x - 0.17) ** 2 + (y - 0.23) ** 2)
    vol = np.where(r < 10.0, 1.0 - (r / 10.0) ** 2, 0.0).astype(np.float32)
    vol = ndimage.gaussian_filter(vol, sigma=1.0)
    image = ants.from_numpy(vol, origin=(0, 0), spacing=(1.0, 1.0))

    curv_torch = weingarten_image_curvature(image, sigma=1.5, opt="mean")
    curv_py = ants_weingarten_image_curvature(image, sigma=1.5, opt="mean")

    arr_torch = curv_torch.numpy()
    arr_py = curv_py.numpy()

    mask = (arr_torch != 0.0) & (image.numpy() > 0.01)
    assert np.any(mask)

    max_diff = np.max(np.abs(arr_torch[mask] - arr_py[mask]))
    corr = np.corrcoef(arr_torch[mask], arr_py[mask])[0, 1]

    assert max_diff < 0.01
    assert corr > 0.999


def test_weingarten_torch_devices(test_sphere_image):
    # Verify execution on CPU
    curv_cpu = weingarten_image_curvature(test_sphere_image, sigma=1.5, opt="mean", device="cpu")
    assert curv_cpu is not None
    assert curv_cpu.shape == test_sphere_image.shape

    arr_cpu = curv_cpu.numpy()

    def assert_accelerator_agreement(curv_accelerator):
        arr_accelerator = curv_accelerator.numpy()
        assert np.all(np.isfinite(arr_accelerator))

        # Normalizing an almost-zero gradient amplifies the small rounding
        # differences between CPU and accelerator grid_sample kernels.  As in
        # the ANTs parity tests above, compare curvature only where the input
        # signal (and therefore its estimated normal) is meaningful.
        mask = (arr_cpu != 0.0) & (test_sphere_image.numpy() > 0.01)
        assert np.any(mask)
        max_diff = np.max(np.abs(arr_cpu[mask] - arr_accelerator[mask]))
        corr = np.corrcoef(arr_cpu[mask], arr_accelerator[mask])[0, 1]
        assert max_diff < 0.01
        assert corr > 0.999

    # If GPU or MPS is available, verify on accelerator as well
    if torch.cuda.is_available():
        curv_cuda = weingarten_image_curvature(test_sphere_image, sigma=1.5, opt="mean", device="cuda")
        assert_accelerator_agreement(curv_cuda)
    elif torch.backends.mps.is_available():
        curv_mps = weingarten_image_curvature(test_sphere_image, sigma=1.5, opt="mean", device="mps")
        assert_accelerator_agreement(curv_mps)


def test_weingarten_torch_3d_orientations_and_spacings():
    """
    Verify 3D curvature computation across different orientations (axial, coronal,
    sagittal flips, oblique rotation), anisotropic voxel spacings, and non-zero origins.
    Confirms exact geometry and metadata preservation (origin, spacing, direction).
    """
    x, y, z = np.ogrid[-15:16, -15:16, -15:16]
    r = np.sqrt((x - 0.17) ** 2 + (y - 0.23) ** 2 + (z - 0.31) ** 2)
    vol = np.where(r < 10.0, 1.0 - (r / 10.0) ** 2, 0.0).astype(np.float32)
    vol = ndimage.gaussian_filter(vol, sigma=1.0)

    orientations_3d = [
        ("Identity", np.eye(3)),
        ("LPS/RAI flip", np.diag([-1.0, -1.0, 1.0])),
        ("Axis permutation", np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float32)),
        (
            "Oblique 45-deg rotation",
            np.array(
                [
                    [np.cos(np.pi / 4), -np.sin(np.pi / 4), 0.0],
                    [np.sin(np.pi / 4), np.cos(np.pi / 4), 0.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float32,
            ),
        ),
    ]

    spacings_3d = [
        (1.0, 1.0, 1.0),
        (0.8, 1.2, 1.5),
        (1.5, 0.5, 2.0),
        (0.7, 1.3, 0.9),
    ]

    for o_name, d in orientations_3d:
        for sp in spacings_3d:
            origin = (12.3, -45.6, 78.9)
            img = ants.from_numpy(vol, origin=origin, spacing=sp, direction=d)

            c_torch = weingarten_image_curvature(img, sigma=1.5, opt="mean")
            c_py = ants_weingarten_image_curvature(img, sigma=1.5, opt="mean")

            # Metadata preservation
            assert c_torch.origin == img.origin
            assert c_torch.spacing == img.spacing
            assert np.allclose(c_torch.direction, img.direction)

            # Mathematical parity
            a_t = c_torch.numpy()
            a_p = c_py.numpy()
            mask = (a_t != 0.0) & (vol > 0.01)

            diff = np.max(np.abs(a_t[mask] - a_p[mask]))
            corr = np.corrcoef(a_t[mask], a_p[mask])[0, 1]

            assert corr > 0.999, f"Failed correlation for {o_name}, sp={sp}: {corr}"
            assert diff < 0.01, f"Failed max_diff for {o_name}, sp={sp}: {diff}"


def test_weingarten_torch_options_anisotropic_oriented():
    """
    Verify mean, Gaussian, and characterize curvature options on anisotropic
    volumes with non-identity direction matrices and non-zero origins.
    """
    x, y, z = np.ogrid[-15:16, -15:16, -15:16]
    r = np.sqrt((x - 0.17) ** 2 + (y - 0.23) ** 2 + (z - 0.31) ** 2)
    vol = np.where(r < 10.0, 1.0 - (r / 10.0) ** 2, 0.0).astype(np.float32)
    vol = ndimage.gaussian_filter(vol, sigma=1.0)

    dir_mat = np.diag([-1.0, -1.0, 1.0])
    img = ants.from_numpy(vol, origin=(-10.0, 20.0, 30.0), spacing=(0.8, 1.2, 1.5), direction=dir_mat)

    for opt in ["mean", "gaussian", "characterize"]:
        ct = weingarten_image_curvature(img, sigma=2.0, opt=opt)
        cp = ants_weingarten_image_curvature(img, sigma=2.0, opt=opt)

        assert ct.origin == img.origin
        assert ct.spacing == img.spacing
        assert np.allclose(ct.direction, img.direction)

        at = ct.numpy()
        ap = cp.numpy()
        mask = (at != 0.0) & (vol > 0.01)

        if opt == "characterize":
            mismatches = np.sum(at[mask] != ap[mask])
            assert mismatches == 0
        else:
            diff = np.max(np.abs(at[mask] - ap[mask]))
            corr = np.corrcoef(at[mask], ap[mask])[0, 1]
            assert diff < 0.01
            assert corr > 0.999


def test_weingarten_torch_2d_orientations_and_spacings():
    """
    Verify 2D curvature computation across non-identity directions,
    anisotropic pixel spacings, and non-zero origins.
    """
    x, y = np.ogrid[-15:16, -15:16]
    r = np.sqrt((x - 0.17) ** 2 + (y - 0.23) ** 2)
    vol2d = np.where(r < 10.0, 1.0 - (r / 10.0) ** 2, 0.0).astype(np.float32)
    vol2d = ndimage.gaussian_filter(vol2d, sigma=1.0)

    orientations_2d = [
        ("Identity", np.eye(2)),
        ("Flip X", np.diag([-1.0, 1.0])),
        ("Transpose", np.array([[0, 1], [1, 0]], dtype=np.float32)),
    ]

    spacings_2d = [
        (1.0, 1.0),
        (0.7, 1.3),
        (1.2, 0.8),
    ]

    for o_name, d2 in orientations_2d:
        for sp2 in spacings_2d:
            img2d = ants.from_numpy(vol2d, origin=(25.0, -35.0), spacing=sp2, direction=d2)
            ct2 = weingarten_image_curvature(img2d, sigma=1.5, opt="mean")
            cp2 = ants_weingarten_image_curvature(img2d, sigma=1.5, opt="mean")

            assert ct2.origin == img2d.origin
            assert ct2.spacing == img2d.spacing
            assert np.allclose(ct2.direction, img2d.direction)

            at2 = ct2.numpy()
            ap2 = cp2.numpy()
            m2 = (at2 != 0.0) & (vol2d > 0.01)
            corr2 = np.corrcoef(at2[m2], ap2[m2])[0, 1]
            assert corr2 > 0.99


def test_weingarten_torch_physical_scaling_invariance():
    """
    Verify that doubling physical spacing cuts mean curvature by exactly 2x,
    adhering to fundamental differential geometric physical scaling (kappa ~ 1/L).
    """
    x, y = np.ogrid[-15:16, -15:16]
    r = np.sqrt(x**2 + y**2)
    vol2d = np.where(r < 10.0, 1.0 - (r / 10.0) ** 2, 0.0).astype(np.float32)
    vol2d = ndimage.gaussian_filter(vol2d, sigma=1.0)

    img1 = ants.from_numpy(vol2d, spacing=(1.0, 1.0))
    img2 = ants.from_numpy(vol2d, spacing=(2.0, 2.0))

    c1 = weingarten_image_curvature(img1, sigma=1.5, opt="mean").numpy()
    c2 = weingarten_image_curvature(img2, sigma=3.0, opt="mean").numpy()

    peak1 = c1[15, 15]
    peak2 = c2[15, 15]
    ratio = peak1 / peak2

    assert np.isclose(ratio, 2.0, atol=1e-3)


def test_weingarten_torch_opt_both_and_all_single_pass(test_sphere_image):
    h_ref = weingarten_image_curvature(test_sphere_image, sigma=1.2, opt="mean").numpy()
    k_ref = weingarten_image_curvature(test_sphere_image, sigma=1.2, opt="gaussian").numpy()
    c_ref = weingarten_image_curvature(test_sphere_image, sigma=1.2, opt="characterize").numpy()

    h_both, k_both = weingarten_image_curvature(test_sphere_image, sigma=1.2, opt="both")
    assert np.allclose(h_both.numpy(), h_ref, atol=1e-6)
    assert np.allclose(k_both.numpy(), k_ref, atol=1e-6)

    h_all, k_all, c_all = weingarten_image_curvature(test_sphere_image, sigma=1.2, opt="all")
    assert np.allclose(h_all.numpy(), h_ref, atol=1e-6)
    assert np.allclose(k_all.numpy(), k_ref, atol=1e-6)
    assert np.array_equal(c_all.numpy(), c_ref)

    # Verify 2D single-pass opt='all' matches individual 2D calls
    x2, y2 = np.ogrid[-15:16, -15:16]
    r2 = np.sqrt((x2 - 0.17) ** 2 + (y2 - 0.23) ** 2)
    vol2d = ndimage.gaussian_filter(np.where(r2 < 10.0, 1.0 - (r2 / 10.0) ** 2, 0.0).astype(np.float32), sigma=1.0)
    img2d = ants.from_numpy(vol2d, spacing=(1.0, 1.0))
    h2, k2, c2 = weingarten_image_curvature(img2d, sigma=1.2, opt="all")
    assert np.allclose(h2.numpy(), weingarten_image_curvature(img2d, sigma=1.2, opt="mean").numpy(), atol=1e-6)
    assert np.allclose(k2.numpy(), weingarten_image_curvature(img2d, sigma=1.2, opt="gaussian").numpy(), atol=1e-6)
    assert np.array_equal(c2.numpy(), weingarten_image_curvature(img2d, sigma=1.2, opt="characterize").numpy())


def test_weingarten_torch_sub_0p5_sigma_and_invalid_sigma(test_sphere_image):
    c_040 = weingarten_image_curvature(test_sphere_image, sigma=0.40, opt="mean").numpy()
    c_166 = weingarten_image_curvature(test_sphere_image, sigma=1.66, opt="mean").numpy()
    assert np.all(np.isfinite(c_040))
    assert float(np.max(np.abs(c_040 - c_166))) > 1e-2

    for bad_sigma in (0.0, -0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="sigma"):
            weingarten_image_curvature(test_sphere_image, sigma=bad_sigma, opt="mean")

    with pytest.raises(ValueError, match="Unsupported opt"):
        weingarten_image_curvature(test_sphere_image, sigma=1.0, opt="invalid")


def test_weingarten_torch_symmetric_shape_operator_and_cropped_mask_parity():
    rng = np.random.default_rng(2026)
    zz, yy, xx = np.indices((96, 96, 96), dtype=np.float64)
    field = (
        10.0
        + 2.5 * np.sin(0.18 * xx) * np.cos(0.16 * yy)
        + 1.8 * np.cos(0.14 * zz)
        + 0.08 * rng.normal(size=(96, 96, 96))
    ).astype(np.float32)
    mask_arr = ((zz >= 32) & (zz < 60) & (yy >= 32) & (yy < 60) & (xx >= 32) & (xx < 60)).astype(np.float32)

    img = ants.from_numpy(field, origin=(-20.0, 15.0, 5.0), spacing=(0.8, 0.8, 0.8))
    mask = ants.copy_image_info(img, ants.from_numpy(mask_arr))

    h_crop, k_crop = weingarten_image_curvature(img, sigma=1.0, opt="both", mask=mask, device="cpu")
    h_full, k_full = weingarten_image_curvature(img, sigma=1.0, opt="both", device="cpu")

    h_c, k_c = h_crop.numpy(), k_crop.numpy()
    m = mask_arr > 0.0
    assert np.all((h_c[m] ** 2 - k_c[m]) >= -1e-6)
    assert np.allclose(h_c[m], h_full.numpy()[m], atol=5e-5)
    assert np.allclose(k_c[m], k_full.numpy()[m], atol=5e-5)
    assert np.all(h_c[~m] == 0.0) and np.all(k_c[~m] == 0.0)


def test_weingarten_torch_tensor_mask_support(test_sphere_image):
    import torch

    mask_t = torch.from_numpy((test_sphere_image.numpy() > 0.1))
    curv_t = weingarten_image_curvature(test_sphere_image, sigma=1.5, opt="mean", mask=mask_t, device="cpu")
    curv_np = weingarten_image_curvature(
        test_sphere_image, sigma=1.5, opt="mean", mask=(test_sphere_image.numpy() > 0.1), device="cpu"
    )
    np.testing.assert_allclose(curv_t.numpy(), curv_np.numpy(), atol=1e-6)


def test_aot_weingarten_parity_thread_determinism_and_sheared_direction(monkeypatch, test_sphere_anisotropic):
    """Verify AOT Weingarten H, K, characterize parity (r > 0.99999), 0.0 thread variance, and sheared direction."""
    monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "1")
    h_ref, k_ref, c_ref = [
        im.numpy()
        for im in weingarten_image_curvature(test_sphere_anisotropic, sigma=1.4, opt="all", device="cpu")
    ]

    monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "0")
    prev_t = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        h_1, k_1, c_1 = [
            im.numpy()
            for im in weingarten_image_curvature(test_sphere_anisotropic, sigma=1.4, opt="all", device="cpu")
        ]
        torch.set_num_threads(4)
        h_4, k_4, c_4 = [
            im.numpy()
            for im in weingarten_image_curvature(test_sphere_anisotropic, sigma=1.4, opt="all", device="cpu")
        ]
    finally:
        torch.set_num_threads(prev_t)

    assert float(np.max(np.abs(h_1 - h_4))) == 0.0
    assert float(np.max(np.abs(k_1 - k_4))) == 0.0
    assert float(np.max(np.abs(c_1 - c_4))) == 0.0

    fg = (h_ref != 0.0) & (test_sphere_anisotropic.numpy() > 0.01)
    assert float(np.corrcoef(h_4[fg], h_ref[fg])[0, 1]) > 0.99999
    assert float(np.corrcoef(k_4[fg], k_ref[fg])[0, 1]) > 0.99999
    assert int(np.sum(c_4[fg] != c_ref[fg])) == 0

    # Sheared non-orthonormal physical direction: physical sphere x(i) = D @ diag(sp) @ (i - c) has constant H = 1/R!
    d_shear = np.array([[1.0, 0.25, 0.0], [0.0, 1.0, 0.15], [0.0, 0.0, 1.0]], dtype=np.float64)
    sp = np.array([0.9, 1.1, 1.0], dtype=np.float64)
    idx_grid = np.stack(np.meshgrid(np.arange(35), np.arange(35), np.arange(35), indexing="ij"), axis=-1) - 17.0
    phys_pts = idx_grid @ (d_shear @ np.diag(sp)).T
    r_phys = np.linalg.norm(phys_pts - np.array([0.13, -0.19, 0.21]), axis=-1)
    vol_shear = np.where(r_phys < 11.0, 1.0 - (r_phys / 11.0) ** 2, 0.0).astype(np.float32)
    img_shear = ants.from_numpy(vol_shear, spacing=tuple(sp), direction=d_shear)

    h_sh, k_sh = weingarten_image_curvature(img_shear, sigma=1.2, opt="both", device="cpu")
    shell = (r_phys > 5.5) & (r_phys < 7.5)
    # On a true physical sphere of radius r ~ 6.5 mm, mean curvature magnitude |H| ~ 1/r ~ 0.154 with tight CV (<6%)
    h_vals = np.abs(h_sh.numpy()[shell])
    expected_h = 1.0 / r_phys[shell]
    assert float(np.mean(np.abs(h_vals - expected_h))) < 0.012
    assert np.all((h_sh.numpy()[shell] ** 2 - k_sh.numpy()[shell]) >= -1e-5)

    # Near-singular direction matrix (|det| <= 1e-6) must raise ValueError cleanly
    d_sing = np.array([[1.0, 1.0 - 1e-8, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    img_sing = ants.from_numpy(vol_shear, spacing=tuple(sp), direction=d_sing)
    with pytest.raises(ValueError, match="non-singular"):
        weingarten_image_curvature(img_sing, sigma=1.0, opt="mean", device="cpu")

