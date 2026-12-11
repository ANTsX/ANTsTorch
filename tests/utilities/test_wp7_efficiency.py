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
