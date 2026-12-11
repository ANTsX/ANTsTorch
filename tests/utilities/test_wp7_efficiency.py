"""Tests for Wave 2B efficiency additions: brain_extraction caching, fast_write_nifti_gz, and opt-in inference precision."""

from __future__ import annotations

import contextlib
import importlib
import sys

import ants
import antstorch
import numpy as np
import pytest
import torch
import torch.nn as nn

from antstorch.utilities._cache import _DATA_CACHE, _MODEL_CACHE, clear_utility_caches
from antstorch.utilities._resample_ops import fast_write_nifti_gz
from antstorch.utilities.brain_extraction import brain_extraction
from antstorch.utilities.device_manager import (
    get_inference_precision,
    inference_context,
    set_inference_precision,
)


def test_brain_extraction_uses_get_cached_model_and_data(monkeypatch, tmp_path):
    clear_utility_caches()
    from antstorch.architectures.create_unet_model import create_unet_model_3d as _unused_cu  # noqa: F401
    cu_mod = sys.modules["antstorch.architectures.create_unet_model"]
    gd_mod = importlib.import_module("antstorch.utilities.get_antstorch_data")
    gpn_mod = importlib.import_module("antstorch.utilities.get_pretrained_network")

    tpl = ants.from_numpy(
        np.ones((16, 16, 16), dtype=np.float32),
        origin=(0.0, 0.0, 0.0),
        spacing=(1.5, 1.5, 1.5),
    )
    tpl_path = tmp_path / "S_template3.nii.gz"
    ants.image_write(tpl, str(tpl_path))

    class _DummyBEUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv3d(1, 1, kernel_size=1)

        def forward(self, x):
            return torch.sigmoid(self.conv(x))

    w_path = tmp_path / "be_t1.pt"
    torch.save(_DummyBEUNet().state_dict(), w_path)

    counts = {"data": 0, "weights": 0, "unet": 0}

    def _fake_data(key):
        counts["data"] += 1
        return str(tpl_path)

    def _fake_weights(key, target_file_name=None):
        counts["weights"] += 1
        return str(w_path)

    def _fake_create_unet(**kwargs):
        counts["unet"] += 1
        return _DummyBEUNet()

    monkeypatch.setattr(gd_mod, "get_antstorch_data", _fake_data)
    monkeypatch.setattr(gpn_mod, "get_pretrained_network", _fake_weights)
    monkeypatch.setattr(cu_mod, "create_unet_model_3d", _fake_create_unet)

    img = ants.from_numpy(
        np.random.RandomState(7).rand(16, 16, 16).astype(np.float32),
        spacing=(1.5, 1.5, 1.5),
    )
    try:
        out1 = brain_extraction(img, modality="t1", device="cpu")
        out2 = brain_extraction(img, modality="t1", device="cpu")
        assert counts == {"data": 1, "weights": 1, "unet": 1}
        assert ("brain_extraction", "t1", 1, "cpu") in _MODEL_CACHE
        assert ("brain_extraction_template", "t1") in _DATA_CACHE
        np.testing.assert_allclose(out1.numpy(), out2.numpy(), atol=0.0, rtol=0.0)

        brain_extraction.clear_cache()
        assert ("brain_extraction", "t1", 1, "cpu") not in _MODEL_CACHE
        assert ("brain_extraction_template", "t1") not in _DATA_CACHE
    finally:
        clear_utility_caches()


@pytest.mark.parametrize("mode", ["default", "isal_mock", "gzip_fallback"])
def test_fast_write_nifti_gz_bit_exact_and_clean(monkeypatch, tmp_path, mode):
    rng = np.random.RandomState(42)
    arr = rng.randn(14, 16, 12).astype(np.float32)
    direction = np.array(
        [
            [0.98, -0.199, 0.0],
            [0.199, 0.98, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    img = ants.from_numpy(
        arr,
        origin=(-12.5, 8.25, -4.0),
        spacing=(0.8, 0.8, 0.8),
        direction=direction,
    )
    ref_path = tmp_path / "ref.nii.gz"
    ants.image_write(img, str(ref_path))
    ref_read = ants.image_read(str(ref_path))

    resample_mod = importlib.import_module("antstorch.utilities._resample_ops")
    isal_calls = []
    if mode == "isal_mock":
        import gzip
        import types

        def _fake_igzip_open(path, mode_str, compresslevel=1):
            isal_calls.append((path, mode_str, compresslevel))
            return gzip.open(path, mode_str, compresslevel=compresslevel)

        monkeypatch.setattr(resample_mod, "_igzip", types.SimpleNamespace(open=_fake_igzip_open))
        monkeypatch.setattr(resample_mod.shutil, "which", lambda _cmd: None)
    elif mode == "gzip_fallback":
        monkeypatch.setattr(resample_mod, "_igzip", None)
        monkeypatch.setattr(resample_mod.shutil, "which", lambda _cmd: None)

    out_path = tmp_path / "nested" / "fast.nii.gz"
    ret = fast_write_nifti_gz(img, out_path)
    assert ret == str(out_path)
    assert out_path.exists()
    if mode == "isal_mock":
        assert len(isal_calls) == 1
        assert isal_calls[0][2] == 1
    leftovers = [p for p in out_path.parent.iterdir() if p.name.startswith(".tmp_")]
    assert leftovers == []

    fast_read = ants.image_read(str(out_path))
    assert fast_read.shape == ref_read.shape
    np.testing.assert_allclose(fast_read.numpy(), ref_read.numpy(), atol=0.0, rtol=0.0)
    np.testing.assert_allclose(fast_read.origin, ref_read.origin, atol=1e-6)
    np.testing.assert_allclose(fast_read.spacing, ref_read.spacing, atol=1e-6)
    np.testing.assert_allclose(fast_read.direction, ref_read.direction, atol=1e-6)


def test_inference_precision_and_context(monkeypatch):
    dm = importlib.import_module("antstorch.utilities.device_manager")
    prev = dm._INFERENCE_PRECISION
    try:
        dm._INFERENCE_PRECISION = None
        monkeypatch.delenv("ANTSTORCH_PRECISION", raising=False)
        assert get_inference_precision() == "fp32"
        assert antstorch.get_inference_precision() == "fp32"

        monkeypatch.setenv("ANTSTORCH_PRECISION", "bf16")
        assert get_inference_precision() == "bf16"

        with pytest.raises(ValueError):
            set_inference_precision("fp8")

        assert set_inference_precision("fp32") == "fp32"
        assert get_inference_precision() == "fp32"

        layer = nn.Conv3d(1, 2, kernel_size=1)
        x = torch.randn(1, 1, 4, 4, 4, dtype=torch.float32)
        with torch.no_grad():
            ref = layer(x).numpy()
        with inference_context("cpu"):
            out_fp32 = layer(x).float().numpy()
        np.testing.assert_array_equal(out_fp32, ref)

        # CPU remains FP32 even when bf16/fp16 is enabled
        calls = []

        @contextlib.contextmanager
        def _spy_autocast(device_type, dtype=None, **kwargs):
            calls.append((device_type, dtype))
            yield

        monkeypatch.setattr(torch.amp, "autocast", _spy_autocast)
        monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
        set_inference_precision("bf16")
        with inference_context(torch.device("cpu")):
            out_cpu_bf16 = layer(x)
            assert out_cpu_bf16.dtype == torch.float32
        assert calls == []

        with inference_context(torch.device("cuda")):
            pass
        assert calls == [("cuda", torch.bfloat16)]

        set_inference_precision("fp16")
        with inference_context("mps"):
            pass
        assert calls[-1] == ("mps", torch.float16)

        set_inference_precision("fp32")
        with inference_context("cuda"):
            pass
        assert len(calls) == 2
    finally:
        dm._INFERENCE_PRECISION = prev


def test_brain_extraction_template_clone_and_safe_clear_cache(monkeypatch, tmp_path):
    clear_utility_caches()
    from antstorch.architectures.create_unet_model import create_unet_model_3d as _unused_cu  # noqa: F401
    cu_mod = sys.modules["antstorch.architectures.create_unet_model"]
    gd_mod = importlib.import_module("antstorch.utilities.get_antstorch_data")
    gpn_mod = importlib.import_module("antstorch.utilities.get_pretrained_network")

    tpl = ants.from_numpy(
        np.ones((16, 16, 16), dtype=np.float32),
        origin=(0.0, 0.0, 0.0),
        spacing=(1.5, 1.5, 1.5),
    )
    tpl_path = tmp_path / "S_template3.nii.gz"
    ants.image_write(tpl, str(tpl_path))

    class _DummyBEUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv3d(1, 1, kernel_size=1)

        def forward(self, x):
            return torch.sigmoid(self.conv(x))

    w_path = tmp_path / "be_t1.pt"
    torch.save(_DummyBEUNet().state_dict(), w_path)

    monkeypatch.setattr(gd_mod, "get_antstorch_data", lambda _k: str(tpl_path))
    monkeypatch.setattr(gpn_mod, "get_pretrained_network", lambda _k, target_file_name=None: str(w_path))
    monkeypatch.setattr(cu_mod, "create_unet_model_3d", lambda **_kw: _DummyBEUNet())

    be_mod = importlib.import_module("antstorch.utilities.brain_extraction")
    orig_apply = ants.apply_ants_transform_to_image

    def _mutating_apply(xfrm, image, reference, **kwargs):
        ants.set_spacing(reference, (9.0, 9.0, 9.0))
        return orig_apply(xfrm, image, reference, **kwargs)

    monkeypatch.setattr(be_mod.ants, "apply_ants_transform_to_image", _mutating_apply)

    img = ants.from_numpy(np.ones((16, 16, 16), dtype=np.float32), spacing=(1.5, 1.5, 1.5))
    try:
        brain_extraction(img, modality="t1", device="cpu")
        cached_tpl = _DATA_CACHE[("brain_extraction_template", "t1")][0]
        np.testing.assert_allclose(cached_tpl.spacing, (1.5, 1.5, 1.5), atol=1e-6)

        # String keys in caches must not break clear_cache()
        _MODEL_CACHE["some_other_model"] = object()
        _DATA_CACHE["some_other_data"] = object()
        brain_extraction.clear_cache()
        assert "some_other_model" in _MODEL_CACHE
        assert "some_other_data" in _DATA_CACHE
    finally:
        clear_utility_caches()


def test_select_amp_dtype_cuda_and_mps_memoized(monkeypatch):
    dm = importlib.import_module("antstorch.utilities.device_manager")
    prev_mps = dm._MPS_BF16_SUPPORTED
    try:
        monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
        with pytest.raises(RuntimeError, match="without bfloat16 support"):
            dm._select_amp_dtype("cuda", "bf16")
        assert dm._select_amp_dtype("cuda", "fp16") == torch.float16
        monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
        assert dm._select_amp_dtype("cuda", "bf16") == torch.bfloat16

        # Probe runs once per process using F.conv3d when _MPS_BF16_SUPPORTED is None, and never silently falls back to fp16
        dm._MPS_BF16_SUPPORTED = None
        probe_calls = []

        @contextlib.contextmanager
        def _fail_mps(device_type, dtype=None, **kwargs):
            probe_calls.append((device_type, dtype))
            raise RuntimeError("no mps bf16")
            yield  # pragma: no cover

        monkeypatch.setattr(torch.amp, "autocast", _fail_mps)
        with pytest.raises(RuntimeError, match="without bfloat16 3D convolution support"):
            dm._select_amp_dtype("mps", "bf16")
        with pytest.raises(RuntimeError, match="without bfloat16 3D convolution support"):
            dm._select_amp_dtype("mps", "bf16")
        assert len(probe_calls) == 1
        assert dm._select_amp_dtype("mps", "fp16") == torch.float16
    finally:
        dm._MPS_BF16_SUPPORTED = prev_mps

    if torch.backends.mps.is_available():
        prev_real = dm._MPS_BF16_SUPPORTED
        try:
            dm._MPS_BF16_SUPPORTED = None
            res = dm._probe_mps_bf16_conv3d()
            assert isinstance(res, bool)
            if res:
                assert dm._select_amp_dtype("mps", "bf16") == torch.bfloat16
        finally:
            dm._MPS_BF16_SUPPORTED = prev_real


def test_registration_pins_seed42_and_apply_transforms_prefer_torch(monkeypatch, tmp_path):
    from antstorch.utilities import _resample_ops, backend_ops

    fixed = ants.from_numpy(np.ones((12, 12, 12), dtype=np.float32), spacing=(2.0, 2.0, 2.0))
    moving = ants.from_numpy(np.ones((12, 12, 12), dtype=np.float32), spacing=(2.0, 2.0, 2.0))
    recorded_seeds = []

    class _FakeSyntx:
        @staticmethod
        def robust_affine(f, m, **kw):
            recorded_seeds.append(("robust_affine", kw.get("seed")))
            return {"warpedmovout": f, "fwdtransforms": [], "invtransforms": []}

        @staticmethod
        def greedy(f, m, **kw):
            recorded_seeds.append(("greedy", kw.get("seed")))
            return {"warpedmovout": f, "fwdtransforms": [], "invtransforms": []}

    monkeypatch.setattr(backend_ops, "_load_optional_syntx", lambda *_a, **_kw: _FakeSyntx)
    backend_ops._antstorch_registration(fixed, moving, "Affine", "cpu", False)
    backend_ops._antstorch_registration(fixed, moving, "SyN", "cpu", False)
    assert recorded_seeds == [("robust_affine", 42), ("greedy", 42)]

    # Unmocked path routes through pure-PyTorch apply_transforms_single on real .mat
    tx = ants.new_ants_transform(precision="float", dimension=3, transform_type="AffineTransform")
    tx.set_parameters(np.concatenate([np.eye(3).ravel(), np.array([1.0, -0.5, 0.25])]))
    tx.set_fixed_parameters(np.zeros(3))
    aff_path = str(tmp_path / "aff.mat")
    ants.write_transform(tx, aff_path)

    arr = np.zeros((12, 12, 12), dtype=np.float32)
    arr[4:8, 4:8, 4:8] = 50.0
    mov = ants.from_numpy(arr, origin=(-12.0, -12.0, -12.0), spacing=(2.0, 2.0, 2.0))
    fix = ants.from_numpy(np.zeros((12, 12, 12), dtype=np.float32), origin=(-12.0, -12.0, -12.0), spacing=(2.0, 2.0, 2.0))

    r1 = _resample_ops.apply_transforms_prefer_torch(fix, mov, [aff_path], interpolator="linear", device="cpu")
    r2 = _resample_ops.apply_transforms_prefer_torch(fix, mov, [aff_path], interpolator="linear", device="cpu")
    np.testing.assert_array_equal(r1.numpy(), r2.numpy())

    # Monkeypatched ants.apply_transforms fallback honors test mocks
    monkeypatch.setattr(ants, "apply_transforms", lambda **_kw: fix)
    r_mock = _resample_ops.apply_transforms_prefer_torch(fix, mov, [aff_path], interpolator="linear", device="cpu")
    assert r_mock is fix


def test_pass1_singleton_axis_large_labels_and_weingarten_sdf_mask(tmp_path):
    from antstorch.utilities import _resample_ops, brain_extraction, weingarten_image_curvature

    # 1. Singleton-axis zero_padded_boundary=True must not smear single slice infinitely
    mov_1 = ants.from_numpy(np.ones((6, 6, 1), dtype=np.float32), origin=(0.0, 0.0, 0.0), spacing=(1.0, 1.0, 1.0))
    fix_5 = ants.from_numpy(np.zeros((6, 6, 5), dtype=np.float32), origin=(0.0, 0.0, -2.0), spacing=(1.0, 1.0, 1.0))
    id_tx = ants.new_ants_transform(precision="float", dimension=3, transform_type="AffineTransform")
    tx_path = str(tmp_path / "id.mat")
    ants.write_transform(id_tx, tx_path)
    warped_1 = _resample_ops.apply_transforms_single(
        fix_5, mov_1, [tx_path], interpolator="linear", defaultvalue=0.0, device="cpu"
    )
    arr_w = warped_1.numpy()
    assert float(arr_w[:, :, 0].sum()) == 0.0 and float(arr_w[:, :, 4].sum()) == 0.0
    assert float(arr_w[:, :, 2].sum()) == 36.0

    # 2. genericLabel preserves integer label IDs > 2^24 without float32 collision
    big_ids = np.zeros((6, 6, 6), dtype=np.uint32)
    big_ids[1:3, 1:3, 1:3] = 20_000_001
    big_ids[3:5, 3:5, 3:5] = 20_000_002
    mov_big = ants.from_numpy(big_ids, spacing=(1.0, 1.0, 1.0))
    warped_big = _resample_ops.apply_transforms_single(
        mov_big.clone(), mov_big, [tx_path], interpolator="genericLabel", defaultvalue=0, device="cpu"
    )
    assert set(np.unique(warped_big.numpy()).tolist()) == {0, 20_000_001, 20_000_002}

    # 3. weingarten_image_curvature preserves phi <= 0 voxels when explicit mask is supplied and checks mask grid
    gx, gy, gz = np.mgrid[:16, :16, :16]
    phi = np.sqrt((gx - 8.0) ** 2 + (gy - 8.0) ** 2 + (gz - 8.0) ** 2) - 4.0
    img_sdf = ants.from_numpy(phi.astype(np.float32), spacing=(1.0, 1.0, 1.0))
    shell_mask = ants.from_numpy((np.abs(phi) <= 1.5).astype(np.float32), spacing=(1.0, 1.0, 1.0))
    res_sdf = weingarten_image_curvature(img_sdf, sigma=1.0, mask=shell_mask, opt="mean", device="cpu")
    res_np = res_sdf.numpy()
    inside_neg = (phi <= 0.0) & (np.abs(phi) <= 1.5)
    assert np.any(np.abs(res_np[inside_neg]) > 1e-4)

    bad_mask = ants.from_numpy((np.abs(phi) <= 1.5).astype(np.float32), spacing=(2.0, 1.0, 1.0))
    with pytest.raises(ValueError, match="physical space"):
        weingarten_image_curvature(img_sdf, sigma=1.0, mask=bad_mask, opt="mean", device="cpu")
    with pytest.raises(ValueError, match="physical space"):
        brain_extraction(img_sdf, modality="t1hemi", brain_mask=bad_mask, device="cpu")

    # 4. brain_extraction accepts 1-element list [img] without nesting error
    arr_3d = np.ones((16, 16, 16), dtype=np.float32) * 50.0
    img_1 = ants.from_numpy(arr_3d, spacing=(1.5, 1.5, 1.5))
    try:
        out_single = brain_extraction(img_1, modality="t1", device="cpu")
        out_list = brain_extraction([img_1], modality="t1", device="cpu")
        np.testing.assert_allclose(out_single.numpy(), out_list.numpy(), atol=1e-6)
    except (FileNotFoundError, OSError):
        # Offline weight check only if weights not cached locally; shape/dimension must pass first
        pass
