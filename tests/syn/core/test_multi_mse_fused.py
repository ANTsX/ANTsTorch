"""Fused multi-channel mean-squares term (label_msq / mse groups) vs the per-term PyTorch path."""

import ctypes
import shutil
import subprocess

import numpy as np
import pytest
import torch

from antstorch.syn.core import _multi_mse_fused_kernels as mm
from antstorch.syn.core.grid import grid_sample_nd


def _similarity_mse(a, b, valid):
    return ((a - b).square() * valid).sum() / valid.sum().clamp_min(1e-8)


def _grid(shape_out, jitter, seed, overshoot=0.0):
    g = torch.Generator().manual_seed(seed)
    base = torch.stack(torch.meshgrid(*[torch.linspace(-1, 1, n) for n in shape_out], indexing="ij"), dim=-1)
    base = base.flip(-1).unsqueeze(0)
    grid = base * (1.0 + overshoot) + jitter * torch.randn(base.shape, generator=g)
    return grid.contiguous()


def _problem(label_mode, seed=0, fixed_shape=(9, 11, 13), moving_shape=(10, 12, 8), n_labels=5):
    g = torch.Generator().manual_seed(seed)
    fixed_grid = _grid(fixed_shape, 0.08, seed + 1, overshoot=0.15)
    moving_grid = _grid(fixed_shape, 0.08, seed + 2, overshoot=0.15)
    valid = (torch.rand((1, 1) + fixed_shape, generator=g) > 0.2).float()
    weights = torch.rand(n_labels, generator=g) + 0.5
    labvals = torch.arange(1, n_labels + 1, dtype=torch.float32) * 3.0
    if label_mode:
        la = labvals[torch.randint(0, n_labels, (1, 1) + fixed_shape, generator=g)]
        lb = labvals[torch.randint(0, n_labels, (1, 1) + moving_shape, generator=g)]
        la[..., :2] = 0.0  # background voxels match no label
        a_list = [(la == v).float() for v in labvals]
        b_list = [(lb == v).float() for v in labvals]
        src_a, src_b = la, lb
    else:
        a_list = [torch.rand((1, 1) + fixed_shape, generator=g) for _ in range(n_labels)]
        b_list = [torch.rand((1, 1) + moving_shape, generator=g) for _ in range(n_labels)]
        src_a, src_b = torch.cat(a_list, dim=1), torch.cat(b_list, dim=1)
    return fixed_grid, moving_grid, valid, weights, labvals, a_list, b_list, src_a, src_b


def _reference(fixed_grid, moving_grid, valid, weights, a_list, b_list):
    fg = fixed_grid.detach().clone().requires_grad_(True)
    mg = moving_grid.detach().clone().requires_grad_(True)
    loss = 0.0
    for w, a, b in zip(weights.tolist(), a_list, b_list):
        loss = loss + w * _similarity_mse(grid_sample_nd(a, fg), grid_sample_nd(b, mg), valid)
    gf, gm = torch.autograd.grad(loss, (fg, mg))
    return loss.detach(), gf, gm


@pytest.fixture(scope="module")
def c_kernel(tmp_path_factory):
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        pytest.skip("no C compiler to check the kernel arithmetic on the host")
    d = tmp_path_factory.mktemp("multi_mse")
    src = d / "multi_mse.c"
    lib = d / "multi_mse.so"
    src.write_text(mm.c_source())
    subprocess.run([cc, "-O1", "-ffp-contract=off", "-shared", "-fPIC", str(src), "-o", str(lib), "-lm"], check=True)
    fn = ctypes.CDLL(str(lib)).multi_mse_3d_host
    fn.restype = None
    return fn


def _run_c(fn, fixed_grid, moving_grid, src_a, src_b, labvals, weights, label_mode):
    def ptr(t):
        return t.contiguous().numpy().ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    _, nz, ny, nx, _ = fixed_grid.shape
    n = nz * ny * nx
    e = np.zeros(n, np.float32)
    gf = np.zeros(n * 3, np.float32)
    gm = np.zeros(n * 3, np.float32)
    keep = [t.contiguous() for t in (fixed_grid, moving_grid, src_a, src_b, labvals, weights)]
    fz, fy, fx = src_a.shape[2:]
    mz, my, mx = src_b.shape[2:]
    fn(*[ptr(t) for t in keep],
       e.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), gf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
       gm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
       *[ctypes.c_int(int(v)) for v in (fx, fy, fz, n, mx, my, mz, weights.numel(), int(label_mode), 1)])
    shape = fixed_grid.shape
    return (torch.from_numpy(e).view(1, 1, *shape[1:4]), torch.from_numpy(gf).view(shape),
            torch.from_numpy(gm).view(shape))


@pytest.mark.parametrize("label_mode", [True, False])
def test_kernel_arithmetic_matches_analytical_grid_sample_path(c_kernel, label_mode):
    fixed_grid, moving_grid, valid, weights, labvals, a_list, b_list, src_a, src_b = _problem(label_mode)
    e, gf, gm = _run_c(c_kernel, fixed_grid, moving_grid, src_a, src_b, labvals, weights, label_mode)
    denom = valid.sum().clamp_min(1e-8)
    loss = (e * valid).sum() / denom
    scale = (valid / denom).squeeze(1).unsqueeze(-1)
    ref_loss, ref_gf, ref_gm = _reference(fixed_grid, moving_grid, valid, weights, a_list, b_list)
    torch.testing.assert_close(loss, ref_loss, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(gf * scale, ref_gf, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(gm * scale, ref_gm, rtol=1e-4, atol=1e-6)


def _gpu_devices():
    devices = []
    if torch.cuda.is_available():
        devices.append("cuda")
    if torch.backends.mps.is_available():
        devices.append("mps")
    return devices


@pytest.mark.parametrize("device", _gpu_devices() or [pytest.param("none", marks=pytest.mark.skip("no GPU"))])
@pytest.mark.parametrize("label_mode", [True, False])
def test_fused_multi_mse_matches_per_term_path_on_gpu(device, label_mode):
    if not mm.fused_multi_mse_backend_available(torch.device(device)):
        pytest.skip("runtime kernel backend unavailable")
    fixed_grid, moving_grid, valid, weights, labvals, a_list, b_list, src_a, src_b = _problem(
        label_mode, fixed_shape=(17, 19, 21), moving_shape=(18, 16, 20), n_labels=7)
    to = lambda t: t.to(device)  # noqa: E731
    fg = to(fixed_grid).requires_grad_(True)
    mg = to(moving_grid).requires_grad_(True)
    loss = mm.FusedMultiMSE3D.apply(fg, mg, to(valid), to(src_a), to(src_b), to(labvals), to(weights), label_mode)
    gf, gm = torch.autograd.grad(loss, (fg, mg))
    ref_loss, ref_gf, ref_gm = _reference(to(fixed_grid), to(moving_grid), to(valid), weights,
                                          [to(a) for a in a_list], [to(b) for b in b_list])
    torch.testing.assert_close(loss, ref_loss, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(gf, ref_gf, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(gm, ref_gm, rtol=1e-4, atol=1e-6)
    with torch.no_grad():
        value = mm.FusedMultiMSE3D.apply(to(fixed_grid), to(moving_grid), to(valid), to(src_a), to(src_b),
                                         to(labvals), to(weights), label_mode)
    torch.testing.assert_close(value, ref_loss, rtol=1e-5, atol=1e-6)


def test_label_registration_with_fused_groups_matches_per_term_path(c_kernel, monkeypatch, tmp_path):
    # The fused GPU groups, emulated on CPU with the host-compiled kernel body: the whole
    # label_image_registration (coarse 'mse' channel groups + full-resolution 'label_msq'
    # label groups, plus a CC intensity term) must follow the per-term path.
    import ants

    import antstorch.syn.syn as syn_mod
    from antstorch import label_image_registration

    def labels(shift=0):
        array = np.zeros((20, 22, 18), dtype=np.float32)
        for i, center in enumerate([(6, 6, 6), (13, 7, 6), (6, 14, 8), (8, 8, 12)], 1):
            array[tuple(slice(c - 3 + (shift if axis == 0 else 0), c + 3 + (shift if axis == 0 else 0))
                        for axis, c in enumerate(center))] = i
        return ants.from_numpy(array, spacing=(1.0, 1.1, 1.2))

    fixed, moving = labels(), labels(1)
    fixed_t = ants.smooth_image(fixed, 1.0)
    moving_t = ants.smooth_image(moving, 1.0)
    options = dict(fixed_intensity_images=fixed_t, moving_intensity_images=moving_t,
                   initial_transforms="identity",
                   type_of_deformable_transform=["SyN", 0.2, "CC", 1, (4, 4), (1, 0), (2, 1)],
                   device="cpu")
    reference = label_image_registration(fixed, moving, output_prefix=str(tmp_path / "ref"), **options)

    calls = {True: 0, False: 0}

    def host_kernel(grid_f, grid_m, src_a, src_b, labvals, weights, label_mode, need_grad):
        calls[bool(label_mode)] += 1
        return _run_c(c_kernel, grid_f.float(), grid_m.float(), src_a.float(), src_b.float(),
                      labvals.float(), weights.float(), label_mode)

    monkeypatch.setattr(syn_mod, "fused_multi_mse_backend_available", lambda device: True)
    monkeypatch.setattr(mm, "fused_multi_mse_3d", host_kernel)
    fused = label_image_registration(fixed, moving, output_prefix=str(tmp_path / "fused"), **options)

    assert calls[True] > 0 and calls[False] > 0
    np.testing.assert_allclose(fused["loss_history"], reference["loss_history"], rtol=1e-4, atol=1e-6)
    for key in ("fwdtransforms", "invtransforms"):
        for a, b in zip(fused[key], reference[key]):
            if str(a).endswith(".nii.gz"):
                np.testing.assert_allclose(ants.image_read(a).numpy(), ants.image_read(b).numpy(), atol=1e-3)
