"""Tests for antstorch.ants_transform_io, focused on the newly added
read_affine_transform() -- the exact inverse of write_affine_transform(),
needed so an on-disk canonical affine (e.g. syntx's shared per-pair
robust_affine() .mat file) can be fed to antstorch.syn.syn_registration()'s
and antstorch.bspline_flows.bspline_svf_registration.bspline_svf_registration()'s
initial_affine parameter.
"""
import os

import numpy as np
import pytest

import ants

from antstorch.ants_transform_io import read_affine_transform, write_affine_transform


@pytest.mark.parametrize("dim", [2, 3])
def test_read_affine_transform_round_trips_write_affine_transform(dim, tmp_path):
    rng = np.random.RandomState(0)
    matrix = np.eye(dim) + 0.05 * rng.randn(dim, dim)
    translation = rng.randn(dim)
    path = str(tmp_path / "0GenericAffine.mat")

    write_affine_transform(matrix, translation, dim, path)
    read_matrix, read_translation = read_affine_transform(path, dim)

    assert read_matrix.shape == (dim, dim)
    assert read_translation.shape == (dim,)
    np.testing.assert_allclose(read_matrix, matrix, atol=1e-6)
    np.testing.assert_allclose(read_translation, translation, atol=1e-6)


def test_read_affine_transform_accepts_torch_tensor_inputs_to_write(tmp_path):
    import torch

    matrix = torch.eye(3) + 0.1 * torch.randn(3, 3)
    translation = torch.randn(3)
    path = str(tmp_path / "0GenericAffine.mat")

    write_affine_transform(matrix, translation, 3, path)
    read_matrix, read_translation = read_affine_transform(path, 3)

    np.testing.assert_allclose(read_matrix, matrix.numpy(), atol=1e-6)
    np.testing.assert_allclose(read_translation, translation.numpy(), atol=1e-6)


def test_read_affine_transform_rejects_dimension_mismatch(tmp_path):
    path = str(tmp_path / "0GenericAffine.mat")
    write_affine_transform(np.eye(3), np.zeros(3), 3, path)
    with pytest.raises(ValueError, match="dimension"):
        read_affine_transform(path, 2)


def test_read_affine_transform_rejects_non_affine_transform_type(tmp_path):
    path = str(tmp_path / "0Warp_as_transform.mat")
    # A transform type other than AffineTransform should be rejected with a
    # clear error rather than silently misreading its parameter layout.
    displacement_field_transform = ants.new_ants_transform(
        precision="float", dimension=3, transform_type="Euler3DTransform"
    )
    ants.write_transform(displacement_field_transform, path)
    with pytest.raises(ValueError, match="AffineTransform"):
        read_affine_transform(path, 3)


# --- write_ants_images_fast (port of syntx's parallel-zlib writer) ---------------------------------


def _displacement_image(shape=(70, 64, 60), seed=0):
    from antstorch.ants_transform_io import write_ants_images_fast  # noqa: F401  (import check)

    rng = np.random.default_rng(seed)
    arr = rng.standard_normal(shape + (3,)).astype(np.float32)
    img = ants.from_numpy(arr, origin=(1.5, -2.0, 3.25), spacing=(1.0, 1.2, 0.9), has_components=True)
    direction = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    img.set_direction(direction)
    return img


@pytest.mark.parametrize("n_images", [1, 2])
@pytest.mark.parametrize("compresslevel", [1, 4])
def test_write_ants_images_fast_round_trips_exactly(tmp_path, n_images, compresslevel):
    import gzip

    from antstorch.ants_transform_io import write_ants_images_fast

    # 70*64*60*3 float32 = 3.2 MB per image; the single-image case below uses a > 8 MiB image so the
    # parallel multi-member chunk path runs.
    shapes = [(110, 100, 90)] if n_images == 1 else [(70, 64, 60), (60, 64, 70)]
    images = [_displacement_image(shape, seed=i) for i, shape in enumerate(shapes)]
    paths = [str(tmp_path / f"w{i}.nii.gz") for i in range(n_images)]
    write_ants_images_fast(list(zip(images, paths)), compresslevel=compresslevel)

    for img, path in zip(images, paths):
        with open(path, "rb") as fh:
            assert fh.read(2) == b"\x1f\x8b"  # gzip
        with gzip.open(path, "rb") as fh:
            fh.read()  # the (possibly multi-member) stream decompresses with the standard library
        back = ants.image_read(path)
        assert back.components == 3
        np.testing.assert_array_equal(back.numpy(), img.numpy())
        np.testing.assert_allclose(back.spacing, img.spacing)
        np.testing.assert_allclose(back.origin, img.origin)
        np.testing.assert_allclose(back.direction, img.direction)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(os.path.basename(p) for p in paths)  # no temp files left


def test_write_ants_images_fast_small_or_non_gz_images_use_image_write(tmp_path):
    from antstorch.ants_transform_io import write_ants_images_fast

    small = _displacement_image((20, 20, 20))  # 8,000 voxels < 65,536
    big = _displacement_image((70, 64, 60))
    write_ants_images_fast([(small, str(tmp_path / "s.nii.gz")), (big, str(tmp_path / "b.nii")), (None, "x")])
    np.testing.assert_array_equal(ants.image_read(str(tmp_path / "s.nii.gz")).numpy(), small.numpy())
    np.testing.assert_array_equal(ants.image_read(str(tmp_path / "b.nii")).numpy(), big.numpy())


def test_write_ants_images_fast_creates_parent_dirs_and_cleans_up_on_error(tmp_path, monkeypatch):
    from antstorch.ants_transform_io import write_ants_images_fast

    img0 = _displacement_image((70, 64, 60), seed=1)
    img1 = _displacement_image((70, 64, 60), seed=2)
    nested = tmp_path / "sub" / "dir"
    p0 = str(nested / "w0.nii.gz")
    p1 = str(nested / "w1.nii.gz")

    # Parent directories created automatically
    write_ants_images_fast([(img0, p0)], compresslevel=1)
    assert os.path.exists(p0)

    # Failure on second image cleans up first image's staged .tmp_*.nii
    calls = {"n": 0}
    real_write = ants.image_write

    def flaky_write(im, path):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("simulated disk error")
        return real_write(im, path)

    err_dir = tmp_path / "err_case"
    monkeypatch.setattr(ants, "image_write", flaky_write)
    with pytest.raises(OSError, match="simulated disk error"):
        write_ants_images_fast([(img0, str(err_dir / "a.nii.gz")), (img1, str(err_dir / "b.nii.gz"))])
    assert list(err_dir.glob("*.tmp_*")) == []
