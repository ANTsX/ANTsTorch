"""Wave-8 tests: t1_grader batched physical-space warps, utility caches, cortical_thickness forwarding."""

from __future__ import annotations

import os
import sys
import tempfile
import tomllib
from pathlib import Path

import ants
import numpy as np
import pytest
import torch
import torch.nn as nn

from antstorch.utilities._cache import clear_utility_caches, get_cached_data
from antstorch.utilities.cortical_thickness import cortical_thickness
from antstorch.utilities.t1_grader import (
    _build_composed_affine_thetas,
    _sample_scaleshear_params,
    _warp_ants_affine_batch,
    t1_grader,
)


def _gpu_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def test_pyproject_still_has_no_required_syntx_dependency():
    data = tomllib.loads((Path(__file__).resolve().parents[2] / "pyproject.toml").read_text())
    deps = [d.lower() for d in data["project"]["dependencies"]]
    assert not any(d.startswith("syntx") for d in deps)


def test_t1_grader_batched_affine_warp_physical_space_parity():
    np.random.seed(123)
    ang1, ang2 = 0.25, -0.18
    d_mov = np.array([[np.cos(ang1), -np.sin(ang1), 0.0], [np.sin(ang1), np.cos(ang1), 0.0], [0.0, 0.0, 1.0]])
    d_fix = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(ang2), -np.sin(ang2)], [0.0, np.sin(ang2), np.cos(ang2)]])
    x, y, z = np.meshgrid(np.arange(24), np.arange(28), np.arange(20), indexing="ij")
    mov_np = np.exp(-((x - 12.0) ** 2 / 20.0 + (y - 14.0) ** 2 / 25.0 + (z - 10.0) ** 2 / 15.0)).astype(np.float32)
    mov = ants.from_numpy(mov_np, origin=(10.0, -5.0, 3.0), spacing=(1.1, 1.3, 1.7), direction=d_mov)
    fix = ants.from_numpy(np.zeros((20, 22, 18), dtype=np.float32), origin=(-2.0, 4.0, 1.0), spacing=(1.2, 1.0, 1.5), direction=d_fix)

    c_s = np.asarray(ants.get_center_of_mass(mov), dtype=np.float64)
    sim_ab_list = _sample_scaleshear_params(c_s, nsim=2, sd_affine=0.075)

    c_f = np.array([12.0, -3.0, 5.0], dtype=np.float64)
    p_f = np.array([0.97, 0.05, -0.02, -0.04, 1.02, 0.03, 0.02, -0.03, 0.99, 1.5, -2.0, 0.8], dtype=np.float64)
    a_f, t_f = p_f[:9].reshape(3, 3), p_f[9:]
    fwd_tx = ants.create_ants_transform(transform_type="AffineTransform", precision="float", dimension=3)
    ants.set_ants_transform_fixed_parameters(fwd_tx, c_f.tolist())
    ants.set_ants_transform_parameters(fwd_tx, p_f.tolist())

    thetas = _build_composed_affine_thetas(fix, mov, sim_ab_list, a_f, t_f, c_f)
    fix_shape = tuple(int(d) for d in fix.shape)
    out_cpu = _warp_ants_affine_batch(mov, fix_shape, thetas, torch.device("cpu"))[:, 0].numpy()

    dev = _gpu_device()
    if dev.type != "cpu":
        out_dev = _warp_ants_affine_batch(mov, fix_shape, thetas, dev)[:, 0].cpu().numpy()
        assert float(np.max(np.abs(out_dev - out_cpu))) < 1e-5

    for idx, (a_s, b_s) in enumerate(sim_ab_list):
        t_s = b_s - c_s + a_s @ c_s
        sim_tx = ants.create_ants_transform(transform_type="AffineTransform", precision="float", dimension=3)
        ants.set_ants_transform_fixed_parameters(sim_tx, c_s.tolist())
        ants.set_ants_transform_parameters(sim_tx, np.concatenate([a_s.ravel(), t_s]).tolist())
        cmp_tx = ants.compose_ants_transforms([sim_tx, fwd_tx])
        ref = ants.apply_ants_transform_to_image(cmp_tx, mov, fix, interpolation="linear").numpy()
        assert float(np.mean(np.abs(ref - out_cpu[idx]))) < 1e-4
        assert float(np.max(np.abs(ref - out_cpu[idx]))) < 1e-3


def test_t1_grader_caches_templates_and_model(monkeypatch):
    clear_utility_caches()
    tg_mod = sys.modules["antstorch.utilities.t1_grader"]
    import antstorch.utilities as u_pkg
    from antstorch.architectures import create_resnet_model_3d as _unused_cr  # ensure attr bound

    arch_pkg = sys.modules["antstorch.architectures"]

    with tempfile.TemporaryDirectory() as tmpd:
        tpl = ants.from_numpy(np.ones((24, 24, 24), dtype=np.float32), spacing=(1.0, 1.0, 1.0))
        tpl_path = os.path.join(tmpd, "tpl.nii.gz")
        ants.image_write(tpl, tpl_path)
        tx = ants.create_ants_transform(transform_type="AffineTransform", precision="float", dimension=3)
        tx_path = os.path.join(tmpd, "aff.mat")
        ants.write_transform(tx, tx_path)

        w_path = os.path.join(tmpd, "grader.pt")

        class _DummyResNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.bias = nn.Parameter(torch.zeros(4, dtype=torch.float32))

            def forward(self, x):
                logits = torch.tensor([[4.0, 1.0, 0.0, 0.0]], device=x.device, dtype=torch.float32).expand(x.shape[0], 4)
                return torch.softmax(logits + self.bias, dim=-1)

        torch.save(_DummyResNet().state_dict(), w_path)
        counts = {"data": 0, "weights": 0}

        def _fake_data(key):
            counts["data"] += 1
            return tpl_path

        def _fake_weights(key):
            counts["weights"] += 1
            return w_path

        monkeypatch.setattr(u_pkg, "get_antstorch_data", _fake_data)
        monkeypatch.setattr(u_pkg, "get_pretrained_network", _fake_weights)
        monkeypatch.setattr(arch_pkg, "create_resnet_model_3d", lambda **kw: _DummyResNet())
        monkeypatch.setattr(tg_mod, "run_registration", lambda *a, **kw: {"fwdtransforms": [tx_path]})

        img = ants.from_numpy(np.random.RandomState(0).uniform(0.1, 1.0, (24, 24, 24)).astype(np.float32), spacing=(1.0, 1.0, 1.0))
        df1 = t1_grader(img, device="cpu")
        df2 = t1_grader(img, device="cpu")
        assert list(df1.columns) == ["gradeLetter", "gradeNum"]
        assert df1["gradeLetter"].iloc[0] == "a"
        assert df2["gradeLetter"].iloc[0] == "a"
        assert counts["data"] == 1
        assert counts["weights"] == 1
    clear_utility_caches()


def test_cortical_thickness_forwards_optional_kwargs(monkeypatch):
    ct_mod = sys.modules["antstorch.utilities.cortical_thickness"]
    import antstorch.utilities.deep_atropos  # noqa: F401

    da_mod = sys.modules["antstorch.utilities.deep_atropos"]

    seen = {}

    def _fake_da(inputs, **kwargs):
        seen.update(kwargs)
        p = inputs[0]
        probs = [ants.image_clone(p) for _ in range(7)]
        return {
            "segmentation_image": ants.image_clone(p),
            "probability_images": probs,
            "template_transforms": {"fwdtransforms": ["f.mat"], "invtransforms": ["i.mat"]},
        }

    monkeypatch.setattr(da_mod, "deep_atropos", _fake_da)
    monkeypatch.setattr(ct_mod, "run_kelly_kapowski", lambda seg, gm, wm, **kw: ants.image_clone(seg))

    t1 = ants.from_numpy(np.ones((8, 8, 8), dtype=np.float32))
    bm = ants.from_numpy(np.ones((8, 8, 8), dtype=np.float32))
    tx_in = {"fwdtransforms": ["a.mat"], "invtransforms": ["b.mat"]}
    res = cortical_thickness(t1, brain_mask=bm, do_bias_correction=False, template_transforms=tx_in, device="cpu")
    assert seen["brain_mask"] is bm
    assert seen["do_bias_correction"] is False
    assert seen["template_transforms"] is tx_in
    assert "template_transforms" in res


def test_cerebellum_and_nbm_cache_keys_register():
    clear_utility_caches()
    c_calls = {"n": 0}

    def _build():
        c_calls["n"] += 1
        return ("cached", c_calls["n"])

    v1 = get_cached_data(("nbm_labeling_static_v1", "CIT168_T1w_700um_pad_adni"), _build)
    v2 = get_cached_data(("nbm_labeling_static_v1", "CIT168_T1w_700um_pad_adni"), _build)
    assert v1 == v2 == ("cached", 1)
    assert c_calls["n"] == 1
    clear_utility_caches()
