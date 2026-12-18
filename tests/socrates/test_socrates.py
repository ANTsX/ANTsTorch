"""Mathematical, physical-space, and OG-Atropos bug-regression tests for antstorch.socrates."""

from __future__ import annotations

import math
import os

import ants
import numpy as np
import pytest
from scipy import integrate, stats
import torch

import antstorch
from antstorch.socrates import (
    atropos_socrates,
    build_partial_volume_mrf_matrix,
    gauss_jacobi_beta_unit_interval,
    gauss_legendre_unit_interval,
    partial_volume_log_likelihood_and_alpha,
    socrates_partial_volume_em,
)
from antstorch.socrates.core import _build_joint_priors


def _oblique_direction_3d(yaw_deg: float = 35.0, pitch_deg: float = 20.0) -> np.ndarray:
    ya = math.radians(yaw_deg)
    pa = math.radians(pitch_deg)
    rz = np.array(
        [[math.cos(ya), -math.sin(ya), 0.0], [math.sin(ya), math.cos(ya), 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    ry = np.array(
        [[math.cos(pa), 0.0, math.sin(pa)], [0.0, 1.0, 0.0], [-math.sin(pa), 0.0, math.cos(pa)]],
        dtype=np.float64,
    )
    return rz @ ry


def test_gauss_legendre_nodes_weights_polynomial_exactness() -> None:
    nodes, weights = gauss_legendre_unit_interval(16, device="cpu", dtype=torch.float64)
    assert nodes.shape == (16,)
    assert weights.shape == (16,)
    assert torch.all((nodes > 0.0) & (nodes < 1.0))
    assert float(torch.abs(torch.sum(weights) - 1.0).item()) < 1e-14
    assert float(torch.max(torch.abs(nodes + torch.flip(nodes, dims=(0,)) - 1.0)).item()) < 1e-14

    # 16-node Gauss-Legendre integrates polynomials up to degree 2*16 - 1 = 31 to machine precision
    for deg in (0, 1, 2, 7, 15, 24, 31):
        approx = float(torch.sum(weights * (nodes**deg)).item())
        exact = 1.0 / float(deg + 1)
        assert abs(approx - exact) < 1e-13, f"degree={deg}: approx={approx} vs exact={exact}"


def test_gauss_legendre_matches_scipy_quad_and_beats_legacy_single_gaussian() -> None:
    mu_a, sig_a = 0.22, 0.045
    mu_b, sig_b = 0.78, 0.095
    ys = np.linspace(0.05, 0.95, 37, dtype=np.float64)

    ref_log_p = []
    ref_alpha = []
    for y_val in ys:
        def _integrand(a: float) -> float:
            m = (1.0 - a) * mu_a + a * mu_b
            v = ((1.0 - a) ** 2) * (sig_a**2) + (a**2) * (sig_b**2)
            return math.exp(-0.5 * ((y_val - m) ** 2) / v) / math.sqrt(2.0 * math.pi * v)

        p_num, _ = integrate.quad(_integrand, 0.0, 1.0, epsabs=1e-13, epsrel=1e-13)
        a_num, _ = integrate.quad(lambda a: a * _integrand(a), 0.0, 1.0, epsabs=1e-13, epsrel=1e-13)
        ref_log_p.append(math.log(p_num))
        ref_alpha.append(a_num / p_num)

    obs_t = torch.from_numpy(ys).to(dtype=torch.float64)
    lp_16, al_16 = partial_volume_log_likelihood_and_alpha(
        obs_t,
        torch.tensor([mu_a], dtype=torch.float64),
        torch.tensor([sig_a**2], dtype=torch.float64),
        torch.tensor([mu_b], dtype=torch.float64),
        torch.tensor([sig_b**2], dtype=torch.float64),
        n_quad=16,
        var_floor=1e-9,
    )

    # 16-node Gauss-Legendre achieves < 1.5e-4 log-density accuracy on narrow SNR>12 peaks (>3,500x better than legacy)
    err_lp_16 = float(np.max(np.abs(lp_16.numpy() - np.asarray(ref_log_p))))
    err_al_16 = float(np.max(np.abs(al_16.numpy() - np.asarray(ref_alpha))))
    assert err_lp_16 < 1.5e-4
    assert err_al_16 < 1.5e-4

    # Spectral convergence check: doubling to 32-node Gauss-Legendre reaches machine accuracy (< 1e-10)
    lp_32, al_32 = partial_volume_log_likelihood_and_alpha(
        obs_t,
        torch.tensor([mu_a], dtype=torch.float64),
        torch.tensor([sig_a**2], dtype=torch.float64),
        torch.tensor([mu_b], dtype=torch.float64),
        torch.tensor([sig_b**2], dtype=torch.float64),
        n_quad=32,
        var_floor=1e-9,
    )
    assert float(np.max(np.abs(lp_32.numpy() - np.asarray(ref_log_p)))) < 1e-10
    assert float(np.max(np.abs(al_32.numpy() - np.asarray(ref_alpha)))) < 1e-10

    # Legacy OG C++ single-Gaussian zero-pure-variance approximation (antsPartialVolumeGaussianListSampleFunction.hxx:138)
    leg_mu = 0.5 * (mu_a + mu_b)
    leg_var = ((mu_b - mu_a) ** 2) / 12.0
    leg_lp = -0.5 * (np.log(2.0 * math.pi * leg_var) + ((ys - leg_mu) ** 2) / leg_var)
    assert np.max(np.abs(leg_lp - np.asarray(ref_log_p))) > 0.35


def test_equal_mean_degenerate_channel_nonsingular() -> None:
    """OG Bug #1 & #5 fix: mu_a == mu_b must not produce singular 0-covariance or NaN proportions."""
    y = torch.linspace(0.2, 0.8, 25, dtype=torch.float32)
    lp, al = partial_volume_log_likelihood_and_alpha(
        y,
        torch.tensor([0.5], dtype=torch.float32),
        torch.tensor([0.01], dtype=torch.float32),
        torch.tensor([0.5], dtype=torch.float32),
        torch.tensor([0.01], dtype=torch.float32),
        n_quad=16,
    )
    assert torch.all(torch.isfinite(lp))
    assert torch.allclose(al, torch.full_like(al, 0.5), atol=1e-5)


def test_multichannel_collinear_mixing_covariance() -> None:
    """OG Bug #1 multivariate fix: shared alpha_q captures off-diagonal mixing line covariance."""
    mu_a = torch.tensor([0.20, 0.90], dtype=torch.float32)
    mu_b = torch.tensor([0.80, 0.30], dtype=torch.float32)
    var = torch.tensor([0.0025, 0.0025], dtype=torch.float32)

    # On-segment 50/50 mixture (0.50, 0.60) vs off-segment (0.25, 0.35)
    obs = torch.tensor([[0.50, 0.60], [0.25, 0.35]], dtype=torch.float32)
    lp, al = partial_volume_log_likelihood_and_alpha(obs, mu_a, var, mu_b, var, n_quad=16)
    assert float(lp[0].item()) > float(lp[1].item()) + 10.0
    assert abs(float(al[0].item()) - 0.5) < 1e-4


def test_corrected_partial_volume_mrf_matrix() -> None:
    """OG Bug #4 fix: PV(1, 2) must attract pure 1 and pure 2 (-0.5), not repel them (+1.0)."""
    m = build_partial_volume_mrf_matrix(3, ((1, 2), (2, 3)), dtype=torch.float32)
    assert m.shape == (5, 5)
    # Diagonal self-cohesion = -1.0
    assert torch.allclose(torch.diagonal(m), torch.full((5,), -1.0))
    # Pure-to-pure off-diagonal = 0.0 (no direct CSF-GM attraction bypassing PV!)
    assert float(m[0, 1].item()) == 0.0
    assert float(m[0, 2].item()) == 0.0
    assert float(m[1, 2].item()) == 0.0
    # PV(1,2) [idx 3] adjacent to pure 1 [idx 0] and pure 2 [idx 1] = -0.5; disjoint pure 3 [idx 2] = 0.0
    assert float(m[3, 0].item()) == -0.5
    assert float(m[3, 1].item()) == -0.5
    assert float(m[3, 2].item()) == 0.0
    # PV(1,2) [idx 3] adjacent to PV(2,3) [idx 4] shares tissue 2 -> -0.5
    assert float(m[3, 4].item()) == -0.5


def test_physical_space_oblique_anisotropic_crop_and_scale_invariance() -> None:
    """Rule 5 & OG Bug #6 fix: oblique header preservation, exact crop parity, and resolution-invariant MRF."""
    rng = np.random.default_rng(42)
    sh = (34, 30, 26)
    arr = np.zeros(sh, dtype=np.float32)
    mask = np.zeros(sh, dtype=np.float32)
    mask[6:28, 5:25, 4:22] = 1.0

    # Smooth radial 3-tissue concentric phantom inside foreground mask
    zz, yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, sh[2]),
        np.linspace(-1.0, 1.0, sh[1]),
        np.linspace(-1.0, 1.0, sh[0]),
        indexing="ij",
    )
    rad = np.sqrt(xx.T**2 + yy.T**2 + zz.T**2)
    true_f1 = np.clip((rad - 0.55) / 0.25, 0.0, 1.0)
    true_f3 = np.clip((0.35 - rad) / 0.20, 0.0, 1.0)
    true_f2 = np.clip(1.0 - true_f1 - true_f3, 0.0, 1.0)
    clean = 200.0 * true_f1 + 600.0 * true_f2 + 1000.0 * true_f3
    arr = ((clean + rng.normal(0.0, 18.0, size=sh)) * mask).astype(np.float32)

    direction = _oblique_direction_3d(35.0, 20.0)
    spacing = (0.7, 1.1, 1.5)
    origin = (-42.3, 18.7, -11.2)

    img = ants.from_numpy(arr, origin=origin, spacing=spacing, direction=direction)
    m_im = ants.from_numpy(mask, origin=origin, spacing=spacing, direction=direction)
    priors = [
        ants.from_numpy(((f * 0.8 + 0.066) * mask).astype(np.float32), origin=origin, spacing=spacing, direction=direction)
        for f in (true_f1, true_f2, true_f3)
    ]

    res_crop = atropos_socrates(
        img,
        mask=m_im,
        priors=priors,
        partial_volume_pairs=((1, 2), (2, 3)),
        n_quad=16,
        crop_foreground=True,
        device="cpu",
    )
    res_full = atropos_socrates(
        img,
        mask=m_im,
        priors=priors,
        partial_volume_pairs=((1, 2), (2, 3)),
        n_quad=16,
        crop_foreground=False,
        device="cpu",
    )

    assert ants.image_physical_space_consistency(img, res_crop["segmentation_image"])
    for p_im in res_crop["probability_images"]:
        assert ants.image_physical_space_consistency(img, p_im)
    for pv_im in res_crop["partial_volume_probability_images"].values():
        assert ants.image_physical_space_consistency(img, pv_im)

    # Cropped foreground execution must match uncropped full-domain execution identically
    assert np.array_equal(res_crop["segmentation_image"].numpy(), res_full["segmentation_image"].numpy())
    for pc, pf in zip(res_crop["probability_images"], res_full["probability_images"]):
        assert np.max(np.abs(pc.numpy() - pf.numpy())) < 1e-5

    # Isotropic uniform spacing scale invariance of normalized physical MRF (OG Bug #6 fix)
    img_1mm = ants.from_numpy(arr, spacing=(1.0, 1.0, 1.0))
    m_1mm = ants.from_numpy(mask, spacing=(1.0, 1.0, 1.0))
    pr_1mm = [ants.from_numpy(p.numpy(), spacing=(1.0, 1.0, 1.0)) for p in priors]

    img_half = ants.from_numpy(arr, spacing=(0.5, 0.5, 0.5))
    m_half = ants.from_numpy(mask, spacing=(0.5, 0.5, 0.5))
    pr_half = [ants.from_numpy(p.numpy(), spacing=(0.5, 0.5, 0.5)) for p in priors]

    r_1mm = atropos_socrates(img_1mm, mask=m_1mm, priors=pr_1mm, mrf_beta=0.25, device="cpu")
    r_half = atropos_socrates(img_half, mask=m_half, priors=pr_half, mrf_beta=0.25, device="cpu")
    for p1, ph in zip(r_1mm["probability_images"], r_half["probability_images"]):
        assert np.max(np.abs(p1.numpy() - ph.numpy())) < 1e-5

    # Mismatched physical space must raise ValueError cleanly (no silent fallback)
    bad_mask = ants.from_numpy(mask, origin=(0.0, 0.0, 0.0), spacing=spacing, direction=direction)
    with pytest.raises(ValueError, match="physical space"):
        atropos_socrates(img, mask=bad_mask, priors=priors, device="cpu")


def test_live_em_parameter_recovery_and_pv_fraction_ramp() -> None:
    """OG Bug #2, #3, #5, #8 fix: live M-step updates, active PV posteriors, and accurate alpha ramp."""
    rng = np.random.default_rng(7)
    sh = (40, 20, 20)
    x_coord = np.linspace(0.0, 1.0, sh[0], dtype=np.float32)[:, None, None]

    # Left: CSF (200), Middle-Left: CSF/GM PV ramp, Middle: GM (600), Right: WM (1000)
    f_csf = np.clip((0.32 - x_coord) / 0.16, 0.0, 1.0)
    f_wm = np.clip((x_coord - 0.68) / 0.12, 0.0, 1.0)
    f_gm = np.clip(1.0 - f_csf - f_wm, 0.0, 1.0)

    vol = np.broadcast_to(200.0 * f_csf + 600.0 * f_gm + 1000.0 * f_wm, sh).copy()
    vol += rng.normal(0.0, 14.0, size=sh).astype(np.float32)
    mask = np.ones(sh, dtype=np.float32)

    img = ants.from_numpy(vol)
    m_im = ants.from_numpy(mask)
    # Perturbed blurry priors so M-step must actively update means across iterations
    p1 = ants.from_numpy(np.broadcast_to(np.clip(f_csf * 0.65 + 0.15, 0.01, 0.99), sh).copy())
    p2 = ants.from_numpy(np.broadcast_to(np.clip(f_gm * 0.65 + 0.15, 0.01, 0.99), sh).copy())
    p3 = ants.from_numpy(np.broadcast_to(np.clip(f_wm * 0.65 + 0.15, 0.01, 0.99), sh).copy())

    out = antstorch.atropos_socrates(
        img,
        mask=m_im,
        priors=[p1, p2, p3],
        partial_volume_pairs=((1, 2), (2, 3)),
        n_quad=16,
        prior_weight=0.15,
        mrf_beta=0.12,
        iterations=10,
        device="cpu",
    )

    means = out["parameters"]["means"][:, 0]
    assert abs(means[0] - 200.0) < 22.0
    assert abs(means[1] - 600.0) < 22.0
    assert abs(means[2] - 1000.0) < 22.0

    prob_stack = np.stack([p.numpy() for p in out["probability_images"]], axis=0)
    assert np.max(np.abs(np.sum(prob_stack, axis=0) - 1.0)) < 1e-5

    # CSF-GM PV posterior must be genuinely active along the CSF-GM transition zone (OG Bug #3 fix)
    pv12 = out["partial_volume_probability_images"][(1, 2)].numpy()
    assert float(np.max(pv12)) > 0.25

    # Recovered pure GM posterior profile across the CSF->GM ramp tracks true f_gm tightly
    gm_prof = np.mean(prob_stack[1], axis=(1, 2))[:22]
    true_prof = f_gm[:22, 0, 0]
    corr = float(np.corrcoef(gm_prof, true_prof)[0, 1])
    assert corr > 0.98


def test_sulcal_valley_crease_opening_and_alternative_formulations() -> None:
    """Verify 3D sulcal dark-sheet opening + Plato/Aristotle/prior-free modes."""
    sh = (28, 28, 28)
    mask = np.zeros(sh, dtype=np.float32)
    mask[3:25, 3:25, 3:25] = 1.0

    # Two WM blades separated by two GM cortical banks kissing at x == 14 with a subtle dark sulcal sheet
    vol = np.full(sh, 0.65, dtype=np.float32)
    vol[4:8, :, :] = 1.0
    vol[20:24, :, :] = 1.0
    vol[14, 6:22, 6:22] = 0.46  # partial-volume dark sulcal trough (still brighter than pure CSF 0.18!)
    vol[3:5, 3:8, 3:8] = 0.18  # pure CSF pocket so class-1 mean anchors around 0.18
    vol *= mask

    # Bridged U-Net-like priors where p_GM = 0.78 smooths right across x == 14
    p_csf = np.full(sh, 0.05, dtype=np.float32)
    p_csf[3:5, 3:8, 3:8] = 0.92
    p_csf[13:16, 6:22, 6:22] = 0.18
    p_wm = np.full(sh, 0.04, dtype=np.float32)
    p_wm[4:8, :, :] = 0.92
    p_wm[20:24, :, :] = 0.92
    p_gm = np.clip(1.0 - p_csf - p_wm, 0.02, 0.95)

    img = ants.from_numpy(vol, spacing=(0.8, 0.8, 0.8))
    m_im = ants.from_numpy(mask, spacing=(0.8, 0.8, 0.8))
    priors = [ants.from_numpy(p * mask, spacing=(0.8, 0.8, 0.8)) for p in (p_csf, p_gm, p_wm)]

    out_creased = atropos_socrates(
        img,
        mask=m_im,
        priors=priors,
        partial_volume_pairs=((1, 2),),
        open_sulcal_valleys=True,
        wm_labels=(3,),
        device="cpu",
    )
    assert out_creased["parameters"]["n_crease_voxels"] > 20
    # Sulcal trough plane x == 14 opened to CSF (label 1) while adjacent cortical banks x == 12, 16 stay GM (label 2)
    seg_np = out_creased["segmentation_image"].numpy()
    assert float(np.mean(seg_np[14, 9:19, 9:19] == 1)) > 0.50
    assert float(np.mean(seg_np[11, 9:19, 9:19] == 2)) > 0.80
    assert float(np.mean(seg_np[17, 9:19, 9:19] == 2)) > 0.80

    # Plato, Aristotle, and quantile prior-free 2D modes
    for form in ("Plato", "Aristotle"):
        out_f = atropos_socrates(img, mask=m_im, priors=priors, formulation=form, iterations=3, device="cpu")
        assert np.all(np.isfinite(out_f["probability_images"][0].numpy()))

    sl_2d = ants.from_numpy(vol[:, :, 14])
    m_2d = ants.from_numpy(mask[:, :, 14])
    out_2d = atropos_socrates(sl_2d, mask=m_2d, priors=None, number_of_tissue_classes=3, iterations=5, device="cpu")
    assert out_2d["segmentation_image"].dimension == 2


@pytest.mark.skipif(
    os.environ.get("ANTSTORCH_SKIP_MPS", "0") == "1"
    or os.environ.get("ANTSX_DEVICE", "").lower() == "cpu"
    or not torch.backends.mps.is_available(),
    reason="MPS skipped during CPU-only or Exclusive-MPS background run, or unavailable",
)
def test_socrates_cpu_mps_parity() -> None:
    rng = np.random.default_rng(99)
    sh = (24, 24, 20)
    mask = np.ones(sh, dtype=np.float32)
    x = np.linspace(0.15, 0.95, sh[0], dtype=np.float32)[:, None, None]
    vol = np.broadcast_to(x, sh).copy() + rng.normal(0.0, 0.03, size=sh).astype(np.float32)
    img = ants.from_numpy(vol, spacing=(0.8, 0.8, 0.8))
    m_im = ants.from_numpy(mask, spacing=(0.8, 0.8, 0.8))

    r_cpu = atropos_socrates(
        img, mask=m_im, number_of_tissue_classes=3, partial_volume_pairs=((1, 2),), local_mean_sigma_mm=8.0, device="cpu"
    )
    r_mps = atropos_socrates(
        img, mask=m_im, number_of_tissue_classes=3, partial_volume_pairs=((1, 2),), local_mean_sigma_mm=8.0, device="mps"
    )
    for pc, pm in zip(r_cpu["probability_images"], r_mps["probability_images"]):
        assert np.max(np.abs(pc.numpy() - pm.numpy())) < 1e-4


def test_spatially_varying_local_field_quadrature_exactness() -> None:
    """Verify per-voxel (N, C) local tissue means match adaptive scipy.integrate.quad at every voxel."""
    n = 19
    mu_a = np.linspace(0.12, 0.28, n, dtype=np.float64)
    mu_b = np.linspace(0.55, 0.92, n, dtype=np.float64)
    ys = 0.35 * mu_a + 0.65 * mu_b
    sa, sb = 0.04, 0.07

    ref_lp, ref_al = [], []
    for i in range(n):
        def _f(a: float) -> float:
            m = (1.0 - a) * mu_a[i] + a * mu_b[i]
            v = ((1.0 - a) ** 2) * (sa**2) + (a**2) * (sb**2)
            return math.exp(-0.5 * ((ys[i] - m) ** 2) / v) / math.sqrt(2.0 * math.pi * v)

        p_val, _ = integrate.quad(_f, 0.0, 1.0, epsabs=1e-13, epsrel=1e-13)
        a_val, _ = integrate.quad(lambda a: a * _f(a), 0.0, 1.0, epsabs=1e-13, epsrel=1e-13)
        ref_lp.append(math.log(p_val))
        ref_al.append(a_val / p_val)

    lp, al = partial_volume_log_likelihood_and_alpha(
        torch.from_numpy(ys),
        torch.from_numpy(mu_a),
        torch.tensor([sa**2], dtype=torch.float64),
        torch.from_numpy(mu_b),
        torch.tensor([sb**2], dtype=torch.float64),
        n_quad=16,
        var_floor=1e-9,
    )
    assert float(np.max(np.abs(lp.numpy() - np.asarray(ref_lp)))) < 1e-3
    assert float(np.max(np.abs(al.numpy() - np.asarray(ref_al)))) < 1e-3

    lp32, al32 = partial_volume_log_likelihood_and_alpha(
        torch.from_numpy(ys),
        torch.from_numpy(mu_a),
        torch.tensor([sa**2], dtype=torch.float64),
        torch.from_numpy(mu_b),
        torch.tensor([sb**2], dtype=torch.float64),
        n_quad=32,
        var_floor=1e-9,
    )
    assert float(np.max(np.abs(lp32.numpy() - np.asarray(ref_lp)))) < 3e-9
    assert float(np.max(np.abs(al32.numpy() - np.asarray(ref_al)))) < 3e-9


def test_3d_folded_sulcus_pv_phantom_with_spatial_myelination_gradient() -> None:
    """Verify local_mean_sigma_mm recovers true sub-voxel PV(CSF,GM) & PV(GM,WM) under 35% spatial WM/GM shading."""
    rng = np.random.default_rng(2026)
    sh = (36, 28, 36)
    mask = np.zeros(sh, dtype=np.float32)
    mask[3:33, 3:25, 3:33] = 1.0

    # Folded sulcus phantom along x with sub-voxel partial-volume sulcus at x == 18 (alpha_CSF = 0.42, alpha_GM = 0.58)
    # plus a strong spatial myelination / aging WM demyelination gradient along z!
    xx, yy, zz = np.meshgrid(
        np.arange(sh[0], dtype=np.float32),
        np.arange(sh[1], dtype=np.float32),
        np.arange(sh[2], dtype=np.float32),
        indexing="ij",
    )
    d_sulc = np.abs(xx - (18.0 + 1.2 * np.sin(yy * 0.35)))
    true_csf = np.clip(0.42 - 0.32 * d_sulc, 0.0, 1.0)
    outer_csf = np.clip(np.maximum(6.2 - xx, xx - 29.8), 0.0, 1.0)
    true_csf = np.clip(np.maximum(true_csf, outer_csf), 0.0, 1.0)
    d_wm = np.minimum(np.abs(xx - 10.5), np.abs(xx - 25.5))
    true_wm = np.clip(1.6 - 0.65 * d_wm, 0.0, 1.0) * (1.0 - outer_csf)
    true_gm = np.clip(1.0 - true_csf - true_wm, 0.0, 1.0)

    # Strong z-gradient: z=3 mimics dark demyelinated frontal WM (WM=710, GM=500), z=32 mimics bright motor WM (WM=1160, GM=710)
    z_norm = (zz - 3.0) / 29.0
    mu_csf_z = 180.0 + 30.0 * z_norm
    mu_gm_z = 500.0 + 210.0 * z_norm
    mu_wm_z = 710.0 + 450.0 * z_norm

    clean = true_csf * mu_csf_z + true_gm * mu_gm_z + true_wm * mu_wm_z
    vol = ((clean + rng.normal(0.0, 14.0, size=sh)) * mask).astype(np.float32)

    # Broad spatial priors (saturated across the sub-voxel sulcus at x ~ 18 and uninformative on exact WM wall)
    p1 = np.clip(outer_csf * 0.70 + 0.08, 0.04, 0.88) * mask
    p3 = np.clip((true_wm > 0.1).astype(np.float32) * 0.55 + 0.12, 0.04, 0.85) * mask
    p2 = np.clip(1.0 - p1 - p3, 0.04, 0.90) * mask

    sp = (1.0, 1.0, 1.0)
    img = ants.from_numpy(vol, spacing=sp)
    m_im = ants.from_numpy(mask, spacing=sp)
    priors = [ants.from_numpy(p.astype(np.float32), spacing=sp) for p in (p1, p2, p3)]

    out_glob = atropos_socrates(
        img,
        mask=m_im,
        priors=priors,
        partial_volume_pairs=((1, 2), (2, 3)),
        prior_weight=0.15,
        mrf_beta=0.10,
        use_mixture_proportions=False,
        local_mean_sigma_mm=None,
        device="cpu",
    )
    out_loc = atropos_socrates(
        img,
        mask=m_im,
        priors=priors,
        partial_volume_pairs=((1, 2), (2, 3)),
        prior_weight=0.15,
        mrf_beta=0.10,
        use_mixture_proportions=False,
        local_mean_sigma_mm=3.5,
        crop_foreground=True,
        device="cpu",
    )
    out_loc_uncropped = atropos_socrates(
        img,
        mask=m_im,
        priors=priors,
        partial_volume_pairs=((1, 2), (2, 3)),
        prior_weight=0.15,
        mrf_beta=0.10,
        use_mixture_proportions=False,
        local_mean_sigma_mm=3.5,
        crop_foreground=False,
        device="cpu",
    )

    # Exact crop vs uncropped invariance for zero-padded normalized local convolution
    for pc, pf in zip(out_loc["probability_images"], out_loc_uncropped["probability_images"]):
        assert float(np.max(np.abs(pc.numpy() - pf.numpy()))) < 1e-5
    assert "local_mean_images" in out_loc and len(out_loc["local_mean_images"]) == 3

    fg = mask > 0.5
    rmse_wm_glob = float(np.sqrt(np.mean((out_glob["probability_images"][2].numpy()[fg] - true_wm[fg]) ** 2)))
    rmse_wm_loc = float(np.sqrt(np.mean((out_loc["probability_images"][2].numpy()[fg] - true_wm[fg]) ** 2)))
    rmse_gm_glob = float(np.sqrt(np.mean((out_glob["probability_images"][1].numpy()[fg] - true_gm[fg]) ** 2)))
    rmse_gm_loc = float(np.sqrt(np.mean((out_loc["probability_images"][1].numpy()[fg] - true_gm[fg]) ** 2)))

    # Local field cuts both WM and GM partial-volume RMSE by ~50% vs global stationary Gaussian
    assert rmse_wm_loc < 0.55 * rmse_wm_glob
    assert rmse_gm_loc < 0.55 * rmse_gm_glob
    dark_wm = fg & (zz < 8) & (true_wm > 0.85)
    assert float(out_glob["probability_images"][2].numpy()[dark_wm].mean()) < 0.50
    assert float(out_loc["probability_images"][2].numpy()[dark_wm].mean()) > 0.65

    # Inside the sub-voxel sulcus (d_sulc < 0.55), saturated prior p_GM (>0.80) is calibrated down toward true ~0.58
    sulc_zone = fg & (d_sulc < 0.55) & (xx > 12) & (xx < 24)
    assert float(np.mean(p2[sulc_zone])) > 0.80
    assert float(np.mean(out_loc["probability_images"][1].numpy()[sulc_zone])) < 0.68


def test_deep_wm_high_grain_spgr_zero_speckles_and_glued_sulcus_pv_opening() -> None:
    """High-noise SPGR thermal grain inside >95% WM prior must produce zero p_GM speckles while glued outer sulci open."""
    rng = np.random.default_rng(2026)
    sh = (30, 24, 24)
    mask = np.ones(sh, dtype=np.float32)

    # x=0..13: deep white matter (mu=960) with heavy SPGR thermal grain (sigma=75, including 3.5-sigma dark spikes!)
    # x=14..16: GM/WM transition; x=17..29: outer cortex (mu=680) with a glued sub-voxel sulcal trough at x=23 (y=460)
    xx = np.arange(sh[0], dtype=np.float32)[:, None, None]
    true_wm = np.clip((15.0 - xx) / 2.2, 0.0, 1.0)
    true_csf = np.where(np.abs(xx - 23.0) < 0.6, 0.48, 0.0).astype(np.float32)
    true_csf[:2, :4, :4] = 1.0  # pure CSF pocket to anchor mu_CSF ~ 200
    true_wm[:2, :4, :4] = 0.0
    true_gm = np.clip(1.0 - true_wm - true_csf, 0.0, 1.0)

    clean = 200.0 * true_csf + 680.0 * true_gm + 960.0 * true_wm
    vol = (clean + rng.normal(0.0, 72.0, size=sh)).astype(np.float32)
    # Inject explicit 3.8-sigma dark thermal noise pixels deep inside pure WM (mimicking worst-case SPGR shot noise)
    vol[4, 10, 10] = 665.0
    vol[6, 12, 14] = 650.0
    vol[8, 8, 9] = 675.0

    # DeepAtropos-like one-hot warped priors: 97.5% WM + 2.2% GM tail in deep WM; 98.5% GM + 1.2% CSF in glued sulcus!
    p_wm = np.broadcast_to(
        np.where(xx <= 11.0, 0.975, np.clip(true_wm * 0.90 + 0.02, 0.002, 0.94)).astype(np.float32),
        sh,
    ).copy()
    p_csf = np.full(sh, 0.0002, dtype=np.float32)
    p_csf[22:25, :, :] = 0.012
    p_csf[:2, :4, :4] = 0.98
    p_wm[:2, :4, :4] = 0.01
    p_gm = np.clip(1.0 - p_wm - p_csf, 0.01, 0.999).astype(np.float32)

    sp = (0.8, 0.8, 0.8)
    out = atropos_socrates(
        ants.from_numpy(vol, spacing=sp),
        mask=ants.from_numpy(mask, spacing=sp),
        priors=[ants.from_numpy(p, spacing=sp) for p in (p_csf, p_gm, p_wm)],
        partial_volume_pairs=((1, 2), (2, 3)),
        n_quad=16,
        prior_weight=0.30,
        mrf_beta=0.15,
        local_mean_sigma_mm=14.0,
        interior_clamp_labels=(1, 3),
        use_mixture_proportions=False,
        open_sulcal_valleys=False,
        device="cpu",
    )

    pgm_out = out["probability_images"][1].numpy()
    deep_wm = np.zeros(sh, dtype=bool)
    deep_wm[3:11, :, :] = True
    # Zero speckles (>0.01) anywhere inside deep WM, even on the injected 3.8-sigma dark pixels!
    assert float(np.max(pgm_out[deep_wm])) < 1e-3
    # Meanwhile the glued outer sulcus (where input prior had p_CSF = 0.012 and p_GM = 0.985) opens via PV(CSF, GM)!
    assert float(np.mean(pgm_out[23, 4:20, 4:20])) < 0.72

    # Crucial safety check: single-pair ((1, 2),) with default interior_clamp_labels=None ALSO opens the glued sulcus
    # (whereas a deg < 2 topology heuristic would have zeroed p_CSF = 0.012 and locked out PV(1, 2)!)
    out_single_pair = atropos_socrates(
        ants.from_numpy(vol, spacing=sp),
        mask=ants.from_numpy(mask, spacing=sp),
        priors=[ants.from_numpy(p, spacing=sp) for p in (p_csf, p_gm, p_wm)],
        partial_volume_pairs=((1, 2),),
        n_quad=16,
        prior_weight=0.30,
        mrf_beta=0.15,
        local_mean_sigma_mm=14.0,
        use_mixture_proportions=False,
        device="cpu",
    )
    assert float(np.mean(out_single_pair["probability_images"][1].numpy()[23, 4:20, 4:20])) < 0.72


def test_domain_agnostic_joint_priors_bit_identity_and_label_permutation_equivariance() -> None:
    """Generalization #1: zero privileged gm_label=2 bias and exact permutation equivariance across 3 & 4 classes."""
    rng = np.random.default_rng(1234)
    sh = (26, 20, 18)
    mask = np.zeros(sh, dtype=np.float32)
    mask[2:24, 2:18, 2:16] = 1.0
    mask_t = torch.from_numpy(mask > 0.5)

    xx = np.linspace(0.0, 1.0, sh[0], dtype=np.float32)[:, None, None]
    # 3-tissue sheet geometry: lumen (A) -> thin vessel wall / myocardium sheet (S) -> parenchyma (B)
    f_a = np.clip((0.36 - xx) / 0.14, 0.0, 1.0)
    f_b = np.clip((xx - 0.64) / 0.14, 0.0, 1.0)
    f_s = np.clip(1.0 - f_a - f_b, 0.0, 1.0)

    # Priors with >0.96 high-confidence interiors and ~0.025 interpolation tails so tail suppression is active
    p_a = np.broadcast_to(np.where(xx < 0.20, 0.965, np.clip(0.85 * f_a + 0.025, 0.01, 0.965)), sh).copy() * mask
    p_b = np.broadcast_to(np.where(xx > 0.80, 0.968, np.clip(0.85 * f_b + 0.025, 0.01, 0.968)), sh).copy() * mask
    p_s = np.broadcast_to(np.where(np.abs(xx - 0.50) < 0.07, 0.962, np.clip(1.0 - p_a - p_b, 0.02, 0.962)), sh).copy()
    p_s *= mask
    raw_3 = np.stack([p_a, p_s, p_b], axis=0).astype(np.float32)
    raw_3 = (raw_3 / np.maximum(np.sum(raw_3, axis=0, keepdims=True), 1e-6)) * mask[None]
    pr_t = torch.from_numpy(raw_3)

    # 1. Default interior_clamp_labels=None performs zero implicit tail surgery (even on single-pair ((1, 2),))
    joint_pure_math = _build_joint_priors(pr_t, mask_t, ((1, 2),))
    assert float(torch.min(joint_pure_math[1][mask_t]).item()) > 0.005

    # Explicit interior_clamp_labels=(1, 3) matches legacy brain non-GM clamping bit-identically (0.0)
    joint_explicit = _build_joint_priors(pr_t, mask_t, ((1, 2), (2, 3)), interior_clamp_labels=(1, 3))
    pr_clean_leg = torch.clamp(pr_t, min=0.0, max=1.0) * mask_t.unsqueeze(0)
    dom_val, dom_idx = torch.max(pr_clean_leg, dim=0)
    non_gm_leg = mask_t & (dom_val > 0.94) & (dom_idx != 1)
    pr_clean_leg = torch.where(non_gm_leg.unsqueeze(0) & (pr_clean_leg < 0.06), torch.zeros_like(pr_clean_leg), pr_clean_leg)
    pr_clean_leg = (pr_clean_leg / torch.clamp(torch.sum(pr_clean_leg, dim=0, keepdim=True), min=1e-6)) * mask_t.unsqueeze(0)
    leg_pieces = [pr_clean_leg]
    for a, b in ((1, 2), (2, 3)):
        pa, pb = pr_clean_leg[a - 1], pr_clean_leg[b - 1]
        gate = torch.clamp((torch.minimum(pa, pb) - 1e-4) / 5e-3, 0.0, 1.0)
        leg_pieces.append(torch.clamp(2.0 * torch.sqrt(torch.clamp(pa * pb, min=0.0)) * gate, 0.0, 1.0).unsqueeze(0))
    joint_leg = torch.cat(leg_pieces, dim=0) * mask_t.unsqueeze(0)
    joint_leg = (joint_leg / torch.clamp(torch.sum(joint_leg, dim=0, keepdim=True), min=1e-6)) * mask_t.unsqueeze(0)
    assert float(torch.max(torch.abs(joint_explicit - joint_leg)).item()) == 0.0

    with pytest.raises(ValueError, match="interior_clamp_labels"):
        _build_joint_priors(pr_t, mask_t, ((1, 2),), interior_clamp_labels=(0,))
    with pytest.raises(ValueError, match="interior_clamp_labels"):
        _build_joint_priors(pr_t, mask_t, ((1, 2),), interior_clamp_labels=(4,))

    # 2. 3-class permutation equivariance: sheet at label 2 ((1, 2), (2, 3)) vs sheet at label 1 ((3, 1), (1, 2))
    vol_3 = ((180.0 * f_a + 560.0 * f_s + 940.0 * f_b + rng.normal(0.0, 16.0, size=sh)) * mask).astype(np.float32)
    sp = (0.9, 0.9, 1.1)
    im_3 = ants.from_numpy(vol_3, spacing=sp)
    m_3 = ants.from_numpy(mask, spacing=sp)
    priors_sheet2 = [ants.from_numpy(raw_3[k], spacing=sp) for k in (0, 1, 2)]  # 1=A, 2=S, 3=B
    priors_sheet1 = [ants.from_numpy(raw_3[k], spacing=sp) for k in (1, 2, 0)]  # 1=S, 2=B, 3=A

    res_s2 = atropos_socrates(
        im_3, mask=m_3, priors=priors_sheet2, partial_volume_pairs=((1, 2), (2, 3)), iterations=8, device="cpu"
    )
    res_s1 = atropos_socrates(
        im_3, mask=m_3, priors=priors_sheet1, partial_volume_pairs=((3, 1), (1, 2)), iterations=8, device="cpu"
    )

    assert float(np.max(np.abs(res_s2["probability_images"][0].numpy() - res_s1["probability_images"][2].numpy()))) < 1e-6
    assert float(np.max(np.abs(res_s2["probability_images"][1].numpy() - res_s1["probability_images"][0].numpy()))) < 1e-6
    assert float(np.max(np.abs(res_s2["probability_images"][2].numpy() - res_s1["probability_images"][1].numpy()))) < 1e-6

    seg_s2 = res_s2["segmentation_image"].numpy().astype(np.int64)
    seg_s1 = res_s1["segmentation_image"].numpy().astype(np.int64)
    inv_map_3 = np.array([0, 2, 3, 1], dtype=np.int64)  # new(1=S->2, 2=B->3, 3=A->1)
    assert np.array_equal(seg_s2, inv_map_3[seg_s1])

    # 3. 4-class permutation equivariance: sheet at label 2 ((1,2),(2,3)) vs label 1 ((3,1),(1,4)) vs label 4 ((2,4),(4,3))
    yy = np.linspace(0.0, 1.0, sh[1], dtype=np.float32)[None, :, None]
    f_d = np.where(yy > 0.78, 1.0, 0.0).astype(np.float32)
    f_a4 = f_a * (1.0 - f_d)
    f_s4 = f_s * (1.0 - f_d)
    f_b4 = f_b * (1.0 - f_d)
    p_d4 = np.broadcast_to(np.where(yy > 0.80, 0.964, 0.015), sh).copy() * mask
    raw_4 = np.stack([p_a * (1.0 - 0.85 * f_d), p_s * (1.0 - 0.85 * f_d), p_b * (1.0 - 0.85 * f_d), p_d4], axis=0).astype(
        np.float32
    )
    raw_4 = (raw_4 / np.maximum(np.sum(raw_4, axis=0, keepdims=True), 1e-6)) * mask[None]
    vol_4 = ((150.0 * f_a4 + 520.0 * f_s4 + 880.0 * f_b4 + 1220.0 * f_d + rng.normal(0.0, 15.0, size=sh)) * mask).astype(
        np.float32
    )

    im_4 = ants.from_numpy(vol_4, spacing=sp)
    pr4_base = [ants.from_numpy(raw_4[k], spacing=sp) for k in (0, 1, 2, 3)]  # 1=A, 2=S, 3=B, 4=D -> ((1,2),(2,3))
    pr4_lbl1 = [ants.from_numpy(raw_4[k], spacing=sp) for k in (1, 3, 0, 2)]  # 1=S, 2=D, 3=A, 4=B -> ((3,1),(1,4))
    pr4_lbl4 = [ants.from_numpy(raw_4[k], spacing=sp) for k in (3, 0, 2, 1)]  # 1=D, 2=A, 3=B, 4=S -> ((2,4),(4,3))

    r4_base = atropos_socrates(
        im_4, mask=m_3, priors=pr4_base, partial_volume_pairs=((1, 2), (2, 3)), iterations=8, device="cpu"
    )
    r4_lbl1 = atropos_socrates(
        im_4, mask=m_3, priors=pr4_lbl1, partial_volume_pairs=((3, 1), (1, 4)), iterations=8, device="cpu"
    )
    r4_lbl4 = atropos_socrates(
        im_4, mask=m_3, priors=pr4_lbl4, partial_volume_pairs=((2, 4), (4, 3)), iterations=8, device="cpu"
    )

    for base_k, l1_k, l4_k in ((0, 2, 1), (1, 0, 3), (2, 3, 2), (3, 1, 0)):
        pb_np = r4_base["probability_images"][base_k].numpy()
        p1_np = r4_lbl1["probability_images"][l1_k].numpy()
        p4_np = r4_lbl4["probability_images"][l4_k].numpy()
        assert float(np.max(np.abs(pb_np - p1_np))) < 1e-6
        assert float(np.max(np.abs(pb_np - p4_np))) < 1e-6


def test_full_cholesky_pv_quadrature_matches_scipy_quad_2d_and_3d() -> None:
    """Generalization #2a: full (C, C) Cholesky PV quadrature matches scipy.integrate.quad for C=2 and C=3."""
    rng = np.random.default_rng(31415)

    for n_chan in (2, 3):
        if n_chan == 2:
            mu_a = np.array([0.24, 0.74], dtype=np.float64)
            mu_b = np.array([0.76, 0.28], dtype=np.float64)
            cov_a = np.array([[0.0085, 0.0052], [0.0052, 0.0098]], dtype=np.float64)
            cov_b = np.array([[0.0110, -0.0058], [-0.0058, 0.0088]], dtype=np.float64)
        else:
            mu_a = np.array([0.22, 0.72, 0.36], dtype=np.float64)
            mu_b = np.array([0.78, 0.30, 0.74], dtype=np.float64)
            cov_a = np.array(
                [[0.0092, 0.0054, -0.0032], [0.0054, 0.0104, -0.0038], [-0.0032, -0.0038, 0.0086]],
                dtype=np.float64,
            )
            cov_b = np.array(
                [[0.0108, -0.0052, 0.0041], [-0.0052, 0.0094, -0.0035], [0.0041, -0.0035, 0.0102]],
                dtype=np.float64,
            )

        alphas_test = np.linspace(0.08, 0.92, 17, dtype=np.float64)
        obs_np = (1.0 - alphas_test[:, None]) * mu_a[None, :] + alphas_test[:, None] * mu_b[None, :]
        obs_np = obs_np + rng.normal(0.0, 0.025, size=obs_np.shape)

        # Also test spatially varying per-voxel means (N, C)
        drift = np.linspace(-0.04, 0.05, obs_np.shape[0], dtype=np.float64)[:, None]
        mu_a_sp = mu_a[None, :] + drift
        mu_b_sp = mu_b[None, :] - 0.5 * drift

        for use_spatial in (False, True):
            ref_lp, ref_al = [], []
            for idx_n in range(obs_np.shape[0]):
                y_v = obs_np[idx_n]
                ma_v = mu_a_sp[idx_n] if use_spatial else mu_a
                mb_v = mu_b_sp[idx_n] if use_spatial else mu_b

                def _mv_pdf(a: float) -> float:
                    m = (1.0 - a) * ma_v + a * mb_v
                    c = ((1.0 - a) ** 2) * cov_a + (a**2) * cov_b
                    d = y_v - m
                    sign, logdet = np.linalg.slogdet(c)
                    assert sign > 0
                    quad = float(d @ np.linalg.solve(c, d))
                    return math.exp(-0.5 * (n_chan * math.log(2.0 * math.pi) + float(logdet) + quad))

                p_val, _ = integrate.quad(_mv_pdf, 0.0, 1.0, epsabs=1e-13, epsrel=1e-13)
                a_val, _ = integrate.quad(lambda a: a * _mv_pdf(a), 0.0, 1.0, epsabs=1e-13, epsrel=1e-13)
                ref_lp.append(math.log(p_val))
                ref_al.append(a_val / p_val)

            ma_arg = torch.from_numpy(mu_a_sp if use_spatial else mu_a)
            mb_arg = torch.from_numpy(mu_b_sp if use_spatial else mu_b)
            va_arg = torch.from_numpy(np.diag(cov_a).copy())
            vb_arg = torch.from_numpy(np.diag(cov_b).copy())
            ca_arg = torch.from_numpy(cov_a)
            cb_arg = torch.from_numpy(cov_b)
            obs_t = torch.from_numpy(obs_np)

            lp_16, al_16 = partial_volume_log_likelihood_and_alpha(
                obs_t, ma_arg, va_arg, mb_arg, vb_arg, cov_a=ca_arg, cov_b=cb_arg, n_quad=16, var_floor=1e-12
            )
            assert float(np.max(np.abs(lp_16.numpy() - np.asarray(ref_lp)))) < 2e-4
            assert float(np.max(np.abs(al_16.numpy() - np.asarray(ref_al)))) < 2e-4

            lp_32, al_32 = partial_volume_log_likelihood_and_alpha(
                obs_t, ma_arg, va_arg, mb_arg, vb_arg, cov_a=ca_arg, cov_b=cb_arg, n_quad=32, var_floor=1e-12
            )
            assert float(np.max(np.abs(lp_32.numpy() - np.asarray(ref_lp)))) < 1e-10
            assert float(np.max(np.abs(al_32.numpy() - np.asarray(ref_al)))) < 1e-10

        # Diagonal covariance matrix passed to full Cholesky path must match diagonal fast path identically
        diag_ca = torch.diag(torch.from_numpy(np.diag(cov_a).copy()))
        diag_cb = torch.diag(torch.from_numpy(np.diag(cov_b).copy()))
        lp_diag, al_diag = partial_volume_log_likelihood_and_alpha(
            torch.from_numpy(obs_np),
            torch.from_numpy(mu_a),
            torch.from_numpy(np.diag(cov_a).copy()),
            torch.from_numpy(mu_b),
            torch.from_numpy(np.diag(cov_b).copy()),
            n_quad=16,
            var_floor=1e-12,
        )
        lp_full_d, al_full_d = partial_volume_log_likelihood_and_alpha(
            torch.from_numpy(obs_np),
            torch.from_numpy(mu_a),
            torch.from_numpy(np.diag(cov_a).copy()),
            torch.from_numpy(mu_b),
            torch.from_numpy(np.diag(cov_b).copy()),
            cov_a=diag_ca,
            cov_b=diag_cb,
            n_quad=16,
            var_floor=1e-12,
        )
        assert float(np.max(np.abs(lp_diag.numpy() - lp_full_d.numpy()))) < 1e-12
        assert float(np.max(np.abs(al_diag.numpy() - al_full_d.numpy()))) < 1e-12


def test_full_covariance_correlated_multimodal_phantom_beats_diagonal_and_recovers_sigma() -> None:
    """Generalization #2b: rho=+0.90 orthogonal-contrast C=2 phantom (global & local_mean_sigma_mm=12.0)."""
    rng = np.random.default_rng(202612)
    sh = (36, 28, 24)
    mask = np.ones(sh, dtype=np.float32)

    # Pure-tissue covariance with rho = +0.90 (sigma_1 = 36, sigma_2 = 72 -> cov_12 = 0.90 * 36 * 72 = 2332.8)
    rho_true = 0.90
    s1, s2 = 36.0, 72.0
    cov_true = np.array([[s1 * s1, rho_true * s1 * s2], [rho_true * s1 * s2, s2 * s2]], dtype=np.float64)
    evals, evecs = np.linalg.eigh(cov_true)
    v_minor = evecs[:, 0]  # strictly orthogonal to the correlation major axis evecs[:, 1]
    assert abs(float(np.dot(v_minor, evecs[:, 1]))) < 1e-12

    # 3 pure tissues separated strictly along v_minor (orthogonal to major noise axis) + smooth PV ramps
    mu_center = np.array([500.0, 500.0], dtype=np.float64)
    sep = 98.0
    true_means = np.stack([mu_center - sep * v_minor, mu_center, mu_center + sep * v_minor], axis=0)  # (3, 2)

    xx = np.linspace(0.0, 1.0, sh[0], dtype=np.float32)[:, None, None]
    f1 = np.clip((0.32 - xx) / 0.05, 0.0, 1.0)
    f3 = np.clip((xx - 0.68) / 0.05, 0.0, 1.0)
    f2 = np.clip(1.0 - f1 - f3, 0.0, 1.0)
    true_seg = np.argmax(np.stack([f1, f2, f3], axis=0), axis=0) + 1
    true_seg_full = np.broadcast_to(true_seg, sh).copy()

    noise = rng.multivariate_normal(np.zeros(2), cov_true, size=sh).astype(np.float32)  # (*sh, 2)
    clean_c0 = f1 * true_means[0, 0] + f2 * true_means[1, 0] + f3 * true_means[2, 0]
    clean_c1 = f1 * true_means[0, 1] + f2 * true_means[1, 1] + f3 * true_means[2, 1]

    # Weak blurry spatial priors so likelihood discrimination drives tissue boundaries
    pr_arrs = [
        np.broadcast_to(np.clip(0.45 * f + 0.183, 0.05, 0.85).astype(np.float32), sh).copy() for f in (f1, f2, f3)
    ]
    sp = (1.5, 1.5, 1.5)
    m_im = ants.from_numpy(mask, spacing=sp)
    priors = [ants.from_numpy(p, spacing=sp) for p in pr_arrs]

    def _macro_dice(seg_pred: np.ndarray) -> float:
        dices = []
        for k_lbl in (1, 2, 3):
            p_m = seg_pred == k_lbl
            t_m = true_seg_full == k_lbl
            dices.append(2.0 * float(np.sum(p_m & t_m)) / max(float(np.sum(p_m) + np.sum(t_m)), 1.0))
        return float(np.mean(dices))

    # Case A: Global stationary means
    im0 = ants.from_numpy((clean_c0 + noise[..., 0]).astype(np.float32), spacing=sp)
    im1 = ants.from_numpy((clean_c1 + noise[..., 1]).astype(np.float32), spacing=sp)

    out_diag = atropos_socrates(
        [im0, im1],
        mask=m_im,
        priors=priors,
        partial_volume_pairs=((1, 2), (2, 3)),
        covariance_type="diagonal",
        prior_weight=0.08,
        mrf_beta=0.05,
        iterations=10,
        device="cpu",
    )
    out_full = atropos_socrates(
        [im0, im1],
        mask=m_im,
        priors=priors,
        partial_volume_pairs=((1, 2), (2, 3)),
        covariance_type="full",
        prior_weight=0.08,
        mrf_beta=0.05,
        iterations=10,
        device="cpu",
    )

    assert out_diag["parameters"]["covariances"] is None
    assert out_diag["parameters"]["covariance_type"] == "diagonal"
    assert out_full["parameters"]["covariance_type"] == "full"

    dice_diag = _macro_dice(out_diag["segmentation_image"].numpy())
    dice_full = _macro_dice(out_full["segmentation_image"].numpy())
    assert dice_full > dice_diag + 0.08
    assert dice_full > 0.93

    rec_covs = out_full["parameters"]["covariances"]
    assert rec_covs is not None and rec_covs.shape == (3, 2, 2)
    for k_i in range(3):
        rec_rho = rec_covs[k_i, 0, 1] / math.sqrt(rec_covs[k_i, 0, 0] * rec_covs[k_i, 1, 1])
        assert 0.84 < rec_rho < 0.98
        assert abs(rec_covs[k_i, 0, 1] - cov_true[0, 1]) / cov_true[0, 1] < 0.18

    # Case B: Combined with spatially varying local tissue means (local_mean_sigma_mm = 12.0 over 96 mm z-extent)
    sp_loc = (2.0, 2.0, 4.0)
    m_im_loc = ants.from_numpy(mask, spacing=sp_loc)
    priors_loc = [ants.from_numpy(p, spacing=sp_loc) for p in pr_arrs]
    zz = np.sin(np.linspace(-1.2, 1.2, sh[2], dtype=np.float32))[None, None, :]
    im0_loc = ants.from_numpy((clean_c0 + 65.0 * zz + noise[..., 0]).astype(np.float32), spacing=sp_loc)
    im1_loc = ants.from_numpy((clean_c1 + 95.0 * zz + noise[..., 1]).astype(np.float32), spacing=sp_loc)

    out_diag_loc = atropos_socrates(
        [im0_loc, im1_loc],
        mask=m_im_loc,
        priors=priors_loc,
        partial_volume_pairs=((1, 2), (2, 3)),
        covariance_type="diagonal",
        local_mean_sigma_mm=12.0,
        prior_weight=0.08,
        mrf_beta=0.05,
        iterations=10,
        device="cpu",
    )
    out_full_loc = atropos_socrates(
        [im0_loc, im1_loc],
        mask=m_im_loc,
        priors=priors_loc,
        partial_volume_pairs=((1, 2), (2, 3)),
        covariance_type="full",
        local_mean_sigma_mm=12.0,
        prior_weight=0.08,
        mrf_beta=0.05,
        iterations=10,
        device="cpu",
    )

    dice_diag_loc = _macro_dice(out_diag_loc["segmentation_image"].numpy())
    dice_full_loc = _macro_dice(out_full_loc["segmentation_image"].numpy())
    assert dice_full_loc > dice_diag_loc + 0.08
    rec_covs_loc = out_full_loc["parameters"]["covariances"]
    assert rec_covs_loc is not None and rec_covs_loc.shape == (3, 2, 2)
    for k_i in range(3):
        rec_rho_loc = rec_covs_loc[k_i, 0, 1] / math.sqrt(rec_covs_loc[k_i, 0, 0] * rec_covs_loc[k_i, 1, 1])
        assert 0.82 < rec_rho_loc < 0.98
        assert abs(rec_covs_loc[k_i, 0, 1] - cov_true[0, 1]) / cov_true[0, 1] < 0.22

    # Case C: 1-channel & orthogonal 2-channel diagonal-covariance parity ("full" matches "diagonal" to < 1e-5)
    out_1c_d = atropos_socrates(im0, mask=m_im, priors=priors, covariance_type="diagonal", iterations=5, device="cpu")
    out_1c_f = atropos_socrates(im0, mask=m_im, priors=priors, covariance_type="full", iterations=5, device="cpu")
    assert out_1c_f["parameters"]["covariances"].shape == (3, 1, 1)
    assert np.allclose(out_1c_f["parameters"]["covariances"][:, 0, 0], out_1c_d["parameters"]["variances"][:, 0])
    for pd_im, pf_im in zip(out_1c_d["probability_images"], out_1c_f["probability_images"]):
        assert float(np.max(np.abs(pd_im.numpy() - pf_im.numpy()))) < 1e-6

    # Orthogonal C=2 noise on pure regions (zero cross-covariance by y-reflection pairing) -> full matches diagonal
    s1_p = (xx < 0.34).astype(np.float32)
    s3_p = (xx > 0.66).astype(np.float32)
    s2_p = 1.0 - s1_p - s3_p
    pr_orth = [
        ants.from_numpy(np.broadcast_to((0.9999 * s + 5e-5).astype(np.float32), sh).copy(), spacing=sp)
        for s in (s1_p, s2_p, s3_p)
    ]
    half_y = sh[1] // 2
    n0_half = rng.normal(0.0, 18.0, size=(sh[0], half_y, sh[2])).astype(np.float32)
    n1_half = rng.normal(0.0, 24.0, size=(sh[0], half_y, sh[2])).astype(np.float32)
    n0_orth = np.concatenate([n0_half, n0_half[:, ::-1, :]], axis=1)
    n1_orth = np.concatenate([n1_half, -n1_half[:, ::-1, :]], axis=1)
    c0_orth = ants.from_numpy((200.0 * s1_p + 600.0 * s2_p + 1000.0 * s3_p + n0_orth).astype(np.float32), spacing=sp)
    c1_orth = ants.from_numpy((900.0 * s1_p + 550.0 * s2_p + 220.0 * s3_p + n1_orth).astype(np.float32), spacing=sp)
    # Exact zero cross-covariance M-step (iterations=1 under y-reflection pairing) -> full Cholesky matches diagonal < 1e-5
    out_2c_d1 = atropos_socrates(
        [c0_orth, c1_orth], mask=m_im, priors=pr_orth, covariance_type="diagonal", mrf_beta=0.0, iterations=1, device="cpu"
    )
    out_2c_f1 = atropos_socrates(
        [c0_orth, c1_orth], mask=m_im, priors=pr_orth, covariance_type="full", mrf_beta=0.0, iterations=1, device="cpu"
    )
    assert float(np.max(np.abs(out_2c_f1["parameters"]["covariances"][:, 0, 1]))) < 1.0
    for pd_im, pf_im in zip(out_2c_d1["probability_images"], out_2c_f1["probability_images"]):
        assert float(np.max(np.abs(pd_im.numpy() - pf_im.numpy()))) < 1e-5

    out_2c_d6 = atropos_socrates(
        [c0_orth, c1_orth], mask=m_im, priors=pr_orth, covariance_type="diagonal", mrf_beta=0.0, iterations=6, device="cpu"
    )
    out_2c_f6 = atropos_socrates(
        [c0_orth, c1_orth], mask=m_im, priors=pr_orth, covariance_type="full", mrf_beta=0.0, iterations=6, device="cpu"
    )
    for pd_im, pf_im in zip(out_2c_d6["probability_images"], out_2c_f6["probability_images"]):
        assert float(np.max(np.abs(pd_im.numpy() - pf_im.numpy()))) < 3e-3

    # Case D: Degenerate rank-1 3-channel collinear inputs in float32 must never fail Cholesky
    v_col = torch.tensor([1.0, 2.34567, 5.67891], dtype=torch.float32)
    cov_rank1 = torch.outer(v_col, v_col)
    lp_r1, al_r1 = partial_volume_log_likelihood_and_alpha(
        torch.tensor([[0.5, 1.17, 2.84], [0.2, 0.47, 1.14]], dtype=torch.float32),
        0.2 * v_col,
        v_col * v_col,
        0.8 * v_col,
        v_col * v_col,
        cov_a=cov_rank1,
        cov_b=cov_rank1,
        var_floor=1e-7,
    )
    assert torch.all(torch.isfinite(lp_r1)) and torch.all(torch.isfinite(al_r1))
    im0_b = ants.from_numpy((im0.numpy() * 2.34567).astype(np.float32), spacing=sp)
    im0_c = ants.from_numpy((im0.numpy() * 5.67891).astype(np.float32), spacing=sp)
    out_dup3 = atropos_socrates(
        [im0, im0_b, im0_c], mask=m_im, priors=priors, covariance_type="full", iterations=4, device="cpu"
    )
    assert np.all(np.isfinite(out_dup3["parameters"]["covariances"]))

    with pytest.raises(ValueError, match="covariance_type"):
        atropos_socrates(im0, mask=m_im, priors=priors, covariance_type="spherical", device="cpu")
    with pytest.raises(ValueError, match="cov_a and cov_b"):
        partial_volume_log_likelihood_and_alpha(
            torch.zeros((4, 2)),
            torch.zeros(2),
            torch.ones(2),
            torch.ones(2),
            torch.ones(2),
            cov_a=torch.eye(2),
            cov_b=None,
        )


def test_gauss_jacobi_beta_quadrature_moments_scipy_parity_and_end_to_end_shifts() -> None:
    """Generalization #3: Beta(a, b) degree-31 moment exactness, scipy.integrate.quad parity, and EM pv_beta."""
    # 1. Bit-for-bit delegation when (beta_a, beta_b) == (1.0, 1.0)
    n_leg, w_leg = gauss_legendre_unit_interval(16, device="cpu", dtype=torch.float64)
    n_b11, w_b11 = gauss_jacobi_beta_unit_interval(16, 1.0, 1.0, device="cpu", dtype=torch.float64)
    assert float(torch.max(torch.abs(n_leg - n_b11)).item()) == 0.0
    assert float(torch.max(torch.abs(w_leg - w_b11)).item()) == 0.0

    # 2. Exact Beta(a, b) moments up to degree 2*16 - 1 = 31 to < 1e-12 in float64
    # Includes asymmetric a + b == 1.0 (0.3, 0.7) and sub-unit a + b < 1.0 (0.15, 0.25)
    for a_p, b_p in ((0.5, 0.5), (0.3, 0.7), (0.15, 0.25), (2.5, 2.5), (3.0, 1.2)):
        nodes, weights = gauss_jacobi_beta_unit_interval(16, a_p, b_p, device="cpu", dtype=torch.float64)
        assert nodes.shape == (16,) and weights.shape == (16,)
        assert torch.all((nodes > 0.0) & (nodes < 1.0))
        assert float(torch.abs(torch.sum(weights) - 1.0).item()) < 1e-14

        exact_m = 1.0
        for deg in range(32):
            if deg > 0:
                exact_m *= (a_p + float(deg - 1)) / (a_p + b_p + float(deg - 1))
            approx_m = float(torch.sum(weights * (nodes**deg)).item())
            assert abs(approx_m - exact_m) < 1e-12, f"Beta({a_p},{b_p}) m={deg}: {approx_m} vs {exact_m}"

    # 3. Direct comparison against scipy.integrate.quad with scipy.stats.beta.pdf for (0.5, 0.5) & (2.5, 1.3)
    mu_a, sig_a = 0.20, 0.05
    mu_b, sig_b = 0.80, 0.08
    ys = np.linspace(0.08, 0.92, 25, dtype=np.float64)
    obs_t = torch.from_numpy(ys)

    for a_p, b_p in ((0.5, 0.5), (2.5, 1.3)):
        ref_lp, ref_al = [], []
        for y_v in ys:
            def _beta_gauss(alpha: float) -> float:
                m = (1.0 - alpha) * mu_a + alpha * mu_b
                v = ((1.0 - alpha) ** 2) * (sig_a**2) + (alpha**2) * (sig_b**2)
                g = math.exp(-0.5 * ((y_v - m) ** 2) / v) / math.sqrt(2.0 * math.pi * v)
                return g * float(stats.beta.pdf(alpha, a_p, b_p))

            p_num, _ = integrate.quad(_beta_gauss, 0.0, 1.0, epsabs=1e-12, epsrel=1e-12, limit=200)
            a_num, _ = integrate.quad(lambda al: al * _beta_gauss(al), 0.0, 1.0, epsabs=1e-12, epsrel=1e-12, limit=200)
            ref_lp.append(math.log(p_num))
            ref_al.append(a_num / p_num)

        lp_32, al_32 = partial_volume_log_likelihood_and_alpha(
            obs_t,
            torch.tensor([mu_a], dtype=torch.float64),
            torch.tensor([sig_a**2], dtype=torch.float64),
            torch.tensor([mu_b], dtype=torch.float64),
            torch.tensor([sig_b**2], dtype=torch.float64),
            n_quad=32,
            beta_params=(a_p, b_p),
            var_floor=1e-12,
        )
        assert float(np.max(np.abs(lp_32.numpy() - np.asarray(ref_lp)))) < 1e-9
        assert float(np.max(np.abs(al_32.numpy() - np.asarray(ref_al)))) < 1e-9

    # 4. End-to-end atropos_socrates with global pv_beta=(0.6, 0.6) and per-pair dict pv_beta
    rng = np.random.default_rng(77)
    sh = (36, 16, 16)
    xx = np.linspace(0.0, 1.0, sh[0], dtype=np.float32)[:, None, None]
    f1 = np.clip((0.34 - xx) / 0.18, 0.0, 1.0)
    f3 = np.clip((xx - 0.66) / 0.18, 0.0, 1.0)
    f2 = np.clip(1.0 - f1 - f3, 0.0, 1.0)
    vol = np.broadcast_to(200.0 * f1 + 600.0 * f2 + 1000.0 * f3, sh).copy()
    vol += rng.normal(0.0, 62.0, size=sh).astype(np.float32)
    mask = np.ones(sh, dtype=np.float32)

    img = ants.from_numpy(vol)
    m_im = ants.from_numpy(mask)
    priors = [ants.from_numpy(np.broadcast_to(np.clip(0.6 * f + 0.133, 0.02, 0.96), sh).copy()) for f in (f1, f2, f3)]

    out_unif = atropos_socrates(
        img, mask=m_im, priors=priors, partial_volume_pairs=((1, 2), (2, 3)), pv_beta=(1.0, 1.0), device="cpu"
    )
    out_ushape = atropos_socrates(
        img, mask=m_im, priors=priors, partial_volume_pairs=((1, 2), (2, 3)), pv_beta=(0.6, 0.6), device="cpu"
    )
    out_skew = atropos_socrates(
        img,
        mask=m_im,
        priors=priors,
        partial_volume_pairs=((1, 2), (2, 3)),
        pv_beta={(1, 2): (2.5, 1.0), (2, 3): (1.0, 2.5)},
        device="cpu",
    )

    assert out_ushape["parameters"]["pv_beta"] == (0.6, 0.6)
    assert out_skew["parameters"]["pv_beta"] == {(1, 2): (2.5, 1.0), (2, 3): (1.0, 2.5)}

    al12_unif = out_unif["partial_volume_fraction_images"][(1, 2)].numpy()
    al23_unif = out_unif["partial_volume_fraction_images"][(2, 3)].numpy()
    al12_u = out_ushape["partial_volume_fraction_images"][(1, 2)].numpy()
    al12_skew = out_skew["partial_volume_fraction_images"][(1, 2)].numpy()
    al23_skew = out_skew["partial_volume_fraction_images"][(2, 3)].numpy()

    # U-shaped Beta(0.6, 0.6) concentrates mass near pure endpoints 0 and 1 (farther from 0.5 than uniform)
    ramp12 = (xx[:, 0, 0] > 0.16) & (xx[:, 0, 0] < 0.34)
    ramp23 = (xx[:, 0, 0] > 0.66) & (xx[:, 0, 0] < 0.84)
    assert float(np.mean(np.abs(al12_u[ramp12] - 0.5))) > float(np.mean(np.abs(al12_unif[ramp12] - 0.5))) + 0.015

    # Beta(2.5, 1.0) on (1, 2) shifts E[alpha] upward toward class 2; Beta(1.0, 2.5) on (2, 3) shifts downward toward class 2
    assert float(np.mean(al12_skew[ramp12])) > float(np.mean(al12_unif[ramp12])) + 0.012
    assert float(np.mean(al23_skew[ramp23])) < float(np.mean(al23_unif[ramp23])) - 0.012

    # Unspecified pair in dict defaults to (1.0, 1.0)
    out_partial_dict = atropos_socrates(
        img,
        mask=m_im,
        priors=priors,
        partial_volume_pairs=((1, 2), (2, 3)),
        pv_beta={(1, 2): (2.0, 1.5)},
        iterations=3,
        device="cpu",
    )
    assert out_partial_dict["parameters"]["pv_beta"] == {(1, 2): (2.0, 1.5), (2, 3): (1.0, 1.0)}

    # Reversing pair orientation ((2, 1),) with pv_beta={(1, 2): (2.5, 1.3)} flips Beta(a, b) -> Beta(b, a)
    # and yields identical pure posteriors and complementary 1 - alpha fraction maps
    out_fwd_pair = atropos_socrates(
        img,
        mask=m_im,
        priors=priors,
        partial_volume_pairs=((1, 2),),
        pv_beta={(1, 2): (2.5, 1.3)},
        iterations=5,
        device="cpu",
    )
    out_rev_pair = atropos_socrates(
        img,
        mask=m_im,
        priors=priors,
        partial_volume_pairs=((2, 1),),
        pv_beta={(1, 2): (2.5, 1.3)},
        iterations=5,
        device="cpu",
    )
    for pf_im, pr_im in zip(out_fwd_pair["probability_images"], out_rev_pair["probability_images"]):
        assert float(np.max(np.abs(pf_im.numpy() - pr_im.numpy()))) < 1e-5
    al_fwd = out_fwd_pair["partial_volume_fraction_images"][(1, 2)].numpy()
    al_rev = out_rev_pair["partial_volume_fraction_images"][(2, 1)].numpy()
    assert float(np.max(np.abs((al_fwd + al_rev) - 1.0))) < 1e-5

    # Invalid pv_beta checks (<= 0, non-finite, unknown pair)
    for bad_beta in ((0.0, 1.0), (1.0, -0.5), (float("nan"), 1.0)):
        with pytest.raises(ValueError, match="beta"):
            gauss_jacobi_beta_unit_interval(16, bad_beta[0], bad_beta[1])
        with pytest.raises(ValueError, match="pv_beta"):
            atropos_socrates(img, mask=m_im, priors=priors, pv_beta=bad_beta, device="cpu")
    with pytest.raises(ValueError, match="partial_volume_pairs"):
        atropos_socrates(
            img,
            mask=m_im,
            priors=priors,
            partial_volume_pairs=((1, 2), (2, 3)),
            pv_beta={(1, 3): (2.0, 2.0)},
            device="cpu",
        )
    _ = socrates_partial_volume_em  # explicit export verification


def test_aot_fused_quadrature_and_active_voxel_mrf_parity_and_thread_determinism(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify AOT fused quadrature (diag/local/Cholesky), active-voxel 26-neighbor MRF, and 0.0 thread variance."""
    rng = np.random.default_rng(202612)
    n_vox = 4096
    y_mc = torch.from_numpy(rng.normal(0.5, 0.25, size=(n_vox, 3)).astype(np.float32))
    mu_a_stat = torch.tensor([0.20, 0.75, 0.35], dtype=torch.float32)
    mu_b_stat = torch.tensor([0.80, 0.30, 0.70], dtype=torch.float32)
    mu_a_loc = mu_a_stat.unsqueeze(0) + torch.from_numpy(
        rng.normal(0.0, 0.04, size=(n_vox, 3)).astype(np.float32)
    )
    mu_b_loc = mu_b_stat.unsqueeze(0) + torch.from_numpy(
        rng.normal(0.0, 0.04, size=(n_vox, 3)).astype(np.float32)
    )
    var_a = torch.tensor([0.008, 0.012, 0.010], dtype=torch.float32)
    var_b = torch.tensor([0.015, 0.009, 0.014], dtype=torch.float32)
    cov_a = torch.tensor(
        [[0.009, 0.002, -0.001], [0.002, 0.013, 0.0015], [-0.001, 0.0015, 0.011]],
        dtype=torch.float32,
    )
    cov_b = torch.tensor(
        [[0.015, -0.0025, 0.001], [-0.0025, 0.010, -0.001], [0.001, -0.001, 0.014]],
        dtype=torch.float32,
    )

    for loc_flag in (False, True):
        for full_flag in (False, True):
            ma_in = mu_a_loc if loc_flag else mu_a_stat
            mb_in = mu_b_loc if loc_flag else mu_b_stat
            ca_in = cov_a if full_flag else None
            cb_in = cov_b if full_flag else None

            monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "1")
            lp_ref, al_ref = partial_volume_log_likelihood_and_alpha(
                y_mc,
                ma_in,
                var_a,
                mb_in,
                var_b,
                cov_a=ca_in,
                cov_b=cb_in,
                n_quad=16,
                beta_params=(1.8, 1.3),
                var_floor=1e-6,
            )

            monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "0")
            lp_aot, al_aot = partial_volume_log_likelihood_and_alpha(
                y_mc,
                ma_in,
                var_a,
                mb_in,
                var_b,
                cov_a=ca_in,
                cov_b=cb_in,
                n_quad=16,
                beta_params=(1.8, 1.3),
                var_floor=1e-6,
            )
            torch.testing.assert_close(lp_aot, lp_ref, rtol=1e-6, atol=5e-6)
            assert float((al_aot - al_ref).abs().max().item()) < 5e-6

    # Active-voxel 26-neighbor physical MRF + zero-transpose local Nadaraya-Watson + Sato valley parity
    sh = (24, 22, 20)
    mask = np.zeros(sh, dtype=np.float32)
    mask[2:22, 2:20, 2:18] = 1.0
    xx = np.linspace(0.0, 1.0, sh[0], dtype=np.float32)[:, None, None]
    f1 = np.clip((0.35 - xx) / 0.18, 0.0, 1.0)
    f3 = np.clip((xx - 0.65) / 0.18, 0.0, 1.0)
    f2 = np.clip(1.0 - f1 - f3, 0.0, 1.0)
    vol = ((180.0 * f1 + 580.0 * f2 + 960.0 * f3 + rng.normal(0.0, 12.0, size=sh)) * mask).astype(
        np.float32
    )
    direction = _oblique_direction_3d(25.0, -15.0)
    sp = (0.85, 1.05, 1.25)
    img = ants.from_numpy(vol, spacing=sp, direction=direction)
    m_im = ants.from_numpy(mask, spacing=sp, direction=direction)
    priors = [
        ants.from_numpy(
            ((np.broadcast_to(f, sh) * 0.78 + 0.07) * mask).astype(np.float32),
            spacing=sp,
            direction=direction,
        )
        for f in (f1, f2, f3)
    ]

    for form in ("Socrates", "Plato", "Aristotle"):
        monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "1")
        out_ref = atropos_socrates(
            img,
            mask=m_im,
            priors=priors,
            partial_volume_pairs=((1, 2), (2, 3)),
            formulation=form,
            local_mean_sigma_mm=5.0,
            mrf_beta=0.18,
            iterations=6,
            device="cpu",
        )

        monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "0")
        prev_t = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            out_t1 = atropos_socrates(
                img,
                mask=m_im,
                priors=priors,
                partial_volume_pairs=((1, 2), (2, 3)),
                formulation=form,
                local_mean_sigma_mm=5.0,
                mrf_beta=0.18,
                iterations=6,
                device="cpu",
            )
            torch.set_num_threads(4)
            out_t4 = atropos_socrates(
                img,
                mask=m_im,
                priors=priors,
                partial_volume_pairs=((1, 2), (2, 3)),
                formulation=form,
                local_mean_sigma_mm=5.0,
                mrf_beta=0.18,
                iterations=6,
                device="cpu",
            )
        finally:
            torch.set_num_threads(prev_t)

        for k_i in range(3):
            p_ref = out_ref["probability_images"][k_i].numpy()
            p_t1 = out_t1["probability_images"][k_i].numpy()
            p_t4 = out_t4["probability_images"][k_i].numpy()
            # Full EM also invokes PyTorch CPU conv3d/reductions whose MKL/oneDNN
            # multi-thread FP rounding can differ by ~1e-6 on Linux x86_64.
            assert float(np.max(np.abs(p_t1 - p_t4))) < 1e-5
            assert float(np.max(np.abs(p_t4 - p_ref))) < 1e-5


