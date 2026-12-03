"""Wave-7 tests: optional syntx delegation without hard dependency + batched warps."""

from __future__ import annotations

import importlib
import importlib.util
import logging
import sys

import ants
import numpy as np
import pytest
import torch
import torch.nn as nn

from antstorch.utilities import backend_ops
from antstorch.utilities._resample_ops import apply_transforms_single


def _synthetic_3d_pair():
    xx, yy, zz = np.meshgrid(np.arange(20), np.arange(20), np.arange(20), indexing="ij")
    fx_arr = np.exp(-(((xx - 10.0) / 4.0) ** 2 + ((yy - 10.0) / 4.5) ** 2 + ((zz - 10.0) / 3.5) ** 2)).astype(
        np.float32
    )
    mv_arr = np.roll(fx_arr, shift=(1, -1, 0), axis=(0, 1, 2)).astype(np.float32)
    fx = ants.from_numpy(fx_arr, origin=(-20.0, -20.0, -20.0), spacing=(2.0, 2.0, 2.0))
    mv = ants.from_numpy(mv_arr, origin=(-20.0, -20.0, -20.0), spacing=(2.0, 2.0, 2.0))
    return fx, mv


def test_pyproject_has_no_required_syntx_dependency():
    import tomllib
    from pathlib import Path

    data = tomllib.loads((Path(__file__).resolve().parents[2] / "pyproject.toml").read_text())
    deps = [d.lower() for d in data["project"]["dependencies"]]
    assert not any(d.startswith("syntx") for d in deps)
    assert "syntx" in data["project"].get("optional-dependencies", {})


def test_run_registration_without_syntx_encourages_once(monkeypatch, caplog):
    fx, mv = _synthetic_3d_pair()
    calls = []
    real_find_spec = importlib.util.find_spec

    def _no_syntx_spec(name, package=None):
        if name == "syntx":
            return None
        return real_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", _no_syntx_spec)
    monkeypatch.setitem(sys.modules, "syntx", None)
    monkeypatch.setattr(backend_ops, "_SYNTX_ENCOURAGEMENT_EMITTED", False)

    g_mod = importlib.import_module("antstorch.greedy")
    ra_mod = importlib.import_module("antstorch.syn.robust_affine")

    def _fake_greedy(*a, **k):
        calls.append("greedy")
        return {"ok": "greedy"}

    def _fake_affine(*a, **k):
        calls.append("affine")
        return {"ok": "affine"}

    _fake_greedy.__module__ = "antstorch.greedy"
    _fake_affine.__module__ = "antstorch.syn.robust_affine"

    monkeypatch.setattr(g_mod, "greedy_registration", _fake_greedy)
    monkeypatch.setattr(ra_mod, "robust_affine", _fake_affine)

    with caplog.at_level(logging.INFO, logger=backend_ops.__name__):
        out1 = backend_ops.run_registration(fx, mv, "SyN", backend="antstorch", device="cpu")
        out2 = backend_ops.run_registration(fx, mv, "Affine", backend="antstorch", device="cpu")

    assert out1 == {"ok": "greedy"}
    assert out2 == {"ok": "affine"}
    assert calls == ["greedy", "affine"]
    msgs = [r.message for r in caplog.records if "syntx" in r.message.lower()]
    assert len(msgs) == 1


def test_run_registration_opt_out_env_uses_antstorch(monkeypatch):
    fx, mv = _synthetic_3d_pair()
    seen = []
    monkeypatch.setenv("ANTSTORCH_USE_SYNTX", "0")
    g_mod = importlib.import_module("antstorch.greedy")

    monkeypatch.setattr(g_mod, "greedy_registration", lambda *a, **k: seen.append(k) or {"ok": 1})
    out = backend_ops.run_registration(fx, mv, "SyN", backend="antstorch", device="cpu", in_memory_transforms=True)
    assert out == {"ok": 1}
    assert seen[0]["in_memory_transforms"] is True


def test_run_registration_delegates_to_syntx_with_in_memory_parity(tmp_path):
    if importlib.util.find_spec("syntx") is None:
        pytest.skip("Optional syntx not installed")
    if backend_ops._syntx_version() < backend_ops._SYNTX_MIN_DELEGATION:
        pytest.skip("installed syntx predates the write_transforms / fwd_chain API (syntx >= 6.46)")
    fx, mv = _synthetic_3d_pair()
    reg_mem = backend_ops.run_registration(
        fx, mv, "SyN", backend="antstorch", device="cpu", write_transforms_to_disk=False
    )
    reg_disk = backend_ops.run_registration(
        fx, mv, "SyN", backend="antstorch", device="cpu", write_transforms_to_disk=True
    )
    assert isinstance(reg_mem["fwdtransforms"][0], ants.ANTsImage)
    assert isinstance(reg_mem["fwdtransforms"][1], str)
    assert isinstance(reg_mem["invtransforms"][0], str)
    assert isinstance(reg_mem["invtransforms"][1], ants.ANTsImage)
    assert isinstance(reg_disk["fwdtransforms"][0], str)

    w_disk = ants.apply_transforms(
        fixed=fx, moving=mv, transformlist=reg_disk["fwdtransforms"], interpolator="linear"
    ).numpy()
    r_before = float(np.corrcoef(mv.numpy().ravel(), fx.numpy().ravel())[0, 1])
    r_after = float(np.corrcoef(w_disk.ravel(), fx.numpy().ravel())[0, 1])
    assert r_after > r_before
    assert float(np.corrcoef(w_disk.ravel(), reg_disk["warpedmovout"].numpy().ravel())[0, 1]) > 0.999999
    assert float(np.max(np.abs(w_disk - reg_disk["warpedmovout"].numpy()))) < 1e-5

    w_mem = apply_transforms_single(
        fixed=fx, moving=mv, transformlist=reg_mem["fwdtransforms"], interpolator="linear", device="cpu"
    ).numpy()
    ref_fwd = reg_mem["warpedmovout"].numpy()
    assert float(np.corrcoef(ref_fwd.ravel(), w_mem.ravel())[0, 1]) > 0.999999
    assert float(np.max(np.abs(ref_fwd - w_mem))) < 1e-5

    fwd_warp_path = str(tmp_path / "fwd_warp.nii.gz")
    ants.image_write(reg_mem["fwdtransforms"][0], fwd_warp_path)
    w_ants = ants.apply_transforms(
        fixed=fx,
        moving=mv,
        transformlist=[fwd_warp_path, reg_mem["fwdtransforms"][1]],
        interpolator="linear",
    ).numpy()
    assert float(np.corrcoef(w_ants.ravel(), w_mem.ravel())[0, 1]) > 0.999999
    assert float(np.max(np.abs(w_ants - w_mem))) < 1e-5

    inv_mem = apply_transforms_single(
        fixed=mv,
        moving=fx,
        transformlist=reg_mem["invtransforms"],
        interpolator="linear",
        device="cpu",
    ).numpy()
    ref_inv = reg_mem["warpedfixout"].numpy()
    assert float(np.corrcoef(ref_inv.ravel(), inv_mem.ravel())[0, 1]) > 0.999999
    assert float(np.max(np.abs(ref_inv - inv_mem))) < 1e-5


def test_deep_atropos_batched_warp_and_argmax_parity(tmp_path, monkeypatch):
    from antstorch.utilities import _cache

    rng = np.random.RandomState(42)
    t1 = ants.from_numpy(
        rng.uniform(10.0, 80.0, size=(20, 22, 20)).astype(np.float32),
        origin=(-20.0, -22.0, -20.0),
        spacing=(2.0, 2.0, 2.0),
    )
    bmask = ants.from_numpy(np.ones(t1.shape, dtype=np.float32), origin=t1.origin, spacing=t1.spacing)
    tpl = ants.from_numpy(
        rng.uniform(0.1, 1.0, size=(20, 22, 20)).astype(np.float32),
        origin=(-20.0, -22.0, -20.0),
        spacing=(2.0, 2.0, 2.0),
    )
    patch_size = (192, 224, 192)

    tx = ants.new_ants_transform(precision="float", dimension=3, transform_type="AffineTransform")
    tx.set_parameters(np.concatenate([np.eye(3).ravel(), np.array([1.2, -0.7, 0.4])]))
    tx.set_fixed_parameters(np.zeros(3))
    aff_path = str(tmp_path / "da_aff.mat")
    ants.write_transform(tx, aff_path)

    class _DummyDA(nn.Module):
        def forward(self, x):
            weights = torch.arange(1, 8, dtype=x.dtype, device=x.device).view(1, 7, 1, 1, 1)
            return torch.softmax(x[:, :7] * weights, dim=1)

    da_mod = importlib.import_module("antstorch.utilities.deep_atropos")
    mod_patch = np.broadcast_to(
        np.linspace(0.05, 0.95, patch_size[0], dtype=np.float32)[None, :, None, None],
        (8, *patch_size),
    )
    prior_patch_views = [
        np.broadcast_to(
            np.linspace(0.0, 0.15 * (k + 1), patch_size[1], dtype=np.float32)[None, None, :, None],
            (8, *patch_size),
        )
        for k in range(6)
    ]

    monkeypatch.setattr(ants, "iMath_normalize", lambda im: im)
    monkeypatch.setattr(
        ants,
        "extract_image_patches",
        lambda im, **kw: mod_patch,
    )
    monkeypatch.setattr(
        ants,
        "reconstruct_image_from_patches",
        lambda arr, domain_image, stride_length: ants.from_numpy_like(
            np.ascontiguousarray(
                arr[0, : domain_image.shape[0], : domain_image.shape[1], : domain_image.shape[2]].astype(np.float32)
            ),
            domain_image,
        ),
    )
    utils_pkg = importlib.import_module("antstorch.utilities")
    monkeypatch.setattr(utils_pkg, "get_pretrained_network", lambda name: "dummy.pt")

    _cache.clear_utility_caches()
    try:
        _cache._DATA_CACHE[("deep_atropos_hcp_static", patch_size)] = (
            tpl,
            (2, 2, 2),
            prior_patch_views,
        )
        _cache._MODEL_CACHE[("deep_atropos", "t1", 7, "cpu")] = _DummyDA()

        out_batched = da_mod.deep_atropos(
            [t1, None, None],
            do_preprocessing=True,
            do_bias_correction=False,
            brain_mask=bmask,
            template_transforms={"fwdtransforms": [aff_path], "invtransforms": [aff_path]},
            device="cpu",
        )

        orig_apply = ants.apply_transforms

        def _spy_apply(*a, **kw):
            return orig_apply(*a, **kw)

        monkeypatch.setattr(ants, "apply_transforms", _spy_apply)
        out_seq = da_mod.deep_atropos(
            [t1, None, None],
            do_preprocessing=True,
            do_bias_correction=False,
            brain_mask=bmask,
            template_transforms={"fwdtransforms": [aff_path], "invtransforms": [aff_path]},
            device="cpu",
        )

        agree = float(np.mean(out_batched["segmentation_image"].numpy() == out_seq["segmentation_image"].numpy()))
        assert agree > 0.9999
        max_pd = max(
            float(np.max(np.abs(a.numpy() - b.numpy())))
            for a, b in zip(out_batched["probability_images"], out_seq["probability_images"], strict=True)
        )
        assert max_pd < 1e-4
    finally:
        _cache.clear_utility_caches()


def test_nbm_labeling_batched_warp_and_argmax_parity(tmp_path, monkeypatch):
    rng = np.random.RandomState(7)
    t1 = ants.from_numpy(
        rng.uniform(10.0, 90.0, size=(20, 20, 20)).astype(np.float32),
        origin=(-20.0, -20.0, -20.0),
        spacing=(2.0, 2.0, 2.0),
    )
    bmask = ants.from_numpy(np.ones(t1.shape, dtype=np.float32), origin=t1.origin, spacing=t1.spacing)
    tpl = ants.from_numpy(
        rng.uniform(0.1, 1.0, size=(20, 20, 20)).astype(np.float32),
        origin=(-20.0, -20.0, -20.0),
        spacing=(2.0, 2.0, 2.0),
    )
    tpl_seg_arr = np.zeros((20, 20, 20), dtype=np.float32)
    tpl_seg_arr[8:12, 8:12, 8:12] = 1.0
    tpl_seg = ants.from_numpy(tpl_seg_arr, origin=tpl.origin, spacing=tpl.spacing)

    tpl_path = str(tmp_path / "cit_tpl.nii.gz")
    seg_path = str(tmp_path / "cit_seg.nii.gz")
    ants.image_write(tpl, tpl_path)
    ants.image_write(tpl_seg, seg_path)

    tx = ants.new_ants_transform(precision="float", dimension=3, transform_type="AffineTransform")
    tx.set_parameters(np.concatenate([np.eye(3).ravel(), np.array([1.2, -0.8, 0.4])]))
    tx.set_fixed_parameters(np.zeros(3))
    aff_path = str(tmp_path / "nbm_aff.mat")
    ants.write_transform(tx, aff_path)

    class _DummyUNet(nn.Module):
        def __init__(self, number_of_outputs: int):
            super().__init__()
            self.n_out = int(number_of_outputs)

        def forward(self, x):
            b, _, dx, dy, dz = x.shape
            if self.n_out == 1:
                return torch.sigmoid(x[:, :1])
            g = torch.Generator().manual_seed(21 + b)
            return torch.softmax(torch.randn((b, self.n_out, dx, dy, dz), generator=g) + x[:, :1] * 0.25, dim=1)

    utils_pkg = importlib.import_module("antstorch.utilities")
    arch_pkg = importlib.import_module("antstorch.architectures")
    nbm_mod = importlib.import_module("antstorch.utilities.nbm_labeling")

    monkeypatch.setattr(
        utils_pkg,
        "get_antstorch_data",
        lambda name: tpl_path if "T1w" in name else seg_path,
    )
    monkeypatch.setattr(utils_pkg, "get_pretrained_network", lambda name: str(tmp_path / "nbm.pt"))
    monkeypatch.setattr(arch_pkg, "create_unet_model_3d", lambda **kw: _DummyUNet(kw["number_of_outputs"]))
    monkeypatch.setattr(torch, "load", lambda *a, **k: {}, raising=False)
    monkeypatch.setattr(nbm_mod, "crop_image_from_center_point", lambda im, com, size: im)
    monkeypatch.setattr(ants, "rank_intensity", lambda im: im)

    out_batched = nbm_mod.nbm_labeling(
        t1,
        brain_mask=bmask,
        template_transforms={"fwdtransforms": [aff_path], "invtransforms": [aff_path]},
        device="cpu",
    )

    orig_apply = ants.apply_transforms

    def _spy_apply(*a, **kw):
        return orig_apply(*a, **kw)

    monkeypatch.setattr(ants, "apply_transforms", _spy_apply)
    out_seq = nbm_mod.nbm_labeling(
        t1,
        brain_mask=bmask,
        template_transforms={"fwdtransforms": [aff_path], "invtransforms": [aff_path]},
        device="cpu",
    )

    agree = float(np.mean(out_batched["segmentation_image"].numpy() == out_seq["segmentation_image"].numpy()))
    assert agree > 0.9999
    max_pd = max(
        float(np.max(np.abs(a.numpy() - b.numpy())))
        for a, b in zip(out_batched["probability_images"], out_seq["probability_images"], strict=True)
    )
    assert max_pd < 1e-4
