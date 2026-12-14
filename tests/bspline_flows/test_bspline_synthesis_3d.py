import torch

from antstorch.bspline_flows import ImageDomain, CubicBSplineSynthesis


def test_zero_constant_batch_and_chunks_3d():
    domain = ImageDomain((8, 7, 6), spacing=(0.7, 1.2, 2.4), origin=(3, -2, 9))
    coefficients = torch.ones(2, 3, 5, 6, 7, dtype=torch.double)
    coefficients[:, 0] *= 1.25
    coefficients[:, 1] *= -2.0
    coefficients[:, 2] *= 4.5
    output = CubicBSplineSynthesis(domain, chunk_size=17)(coefficients)
    assert output.shape == (2, 3, 6, 7, 8)
    expected = torch.tensor([1.25, -2.0, 4.5], dtype=torch.double)[None, :, None, None, None].expand_as(output)
    torch.testing.assert_close(output, expected, rtol=2e-14, atol=2e-14)


def test_periodic_closed_dimensions_preserve_constant_3d():
    coefficients = torch.full((1, 3, 4, 5, 6), 0.75, dtype=torch.double)
    output = CubicBSplineSynthesis(ImageDomain((9, 8, 7)), closed=True)(coefficients)
    torch.testing.assert_close(output, torch.full_like(output, 0.75), rtol=2e-14, atol=2e-14)


def test_separable_kronecker_fit_matches_scattered_one_hot_3d():
    from antstorch.bspline_flows.bspline_synthesis import (
        _bspline_fit_context,
        _bspline_fit_geometry,
        _bspline_fit_solve,
    )

    torch.manual_seed(42)
    sample_shape = (14, 11, 9)
    lattice_itk = (6, 5, 7)
    eps = 1e-6
    n_samples = sample_shape[0] * sample_shape[1] * sample_shape[2]
    weights = torch.rand(2, n_samples, dtype=torch.double)
    residuals = torch.randn(2, n_samples, dtype=torch.double)

    geom_sep = _bspline_fit_geometry(sample_shape, lattice_itk, torch.double, torch.device("cpu"), eps)
    assert getattr(geom_sep, "separable", None) is not None
    ctx_sep = _bspline_fit_context(weights, geom_sep, stable_accumulation=True)
    assert ctx_sep["mode"] == "separable"
    out_sep = _bspline_fit_solve(residuals, weights, ctx_sep, eps)

    # Strip .separable by converting to a plain 4-tuple so _bspline_fit_context exercises
    # both the stable one-hot and vectorized scatter paths on the exact same inputs.
    geom_tuple = tuple(geom_sep)
    ctx_stable = _bspline_fit_context(weights, geom_tuple, stable_accumulation=True)
    assert ctx_stable["mode"] == "stable"
    out_stable = _bspline_fit_solve(residuals, weights, ctx_stable, eps)

    ctx_vec = _bspline_fit_context(weights, geom_tuple, stable_accumulation=False)
    assert ctx_vec["mode"] == "vectorized"
    out_vec = _bspline_fit_solve(residuals, weights, ctx_vec, eps)

    torch.testing.assert_close(out_sep, out_stable, rtol=1e-13, atol=1e-13)
    torch.testing.assert_close(out_sep, out_vec, rtol=1e-13, atol=1e-13)


def test_aot_bspline_n4_and_dd_kernels_parity_and_zero_thread_variance(monkeypatch):
    """Verify AOT 64-tap B-spline synthesis/backward/fit, N4 200-bin histogram, and _dd_kernels parity + 0.0 variance."""
    from antstorch.bspline_flows.bspline_scattered_data import (
        _bspline_fit_dense_grid_chunked,
        fit_bspline_object_to_scattered_data,
    )
    from antstorch.bspline_flows.bspline_synthesis import synthesize_bspline_velocity
    from antstorch.bspline_flows.n4_bias_field_correction import _histogram_sharpen
    from antstorch.syn.core import _dd_kernels

    g = torch.Generator().manual_seed(20261214)
    domain = ImageDomain((16, 14, 12), spacing=(0.9, 1.1, 1.3), origin=(-5.0, 3.0, 2.0))
    coeff0 = torch.randn((2, 3, 6, 7, 8), generator=g, dtype=torch.float32)

    # 1. 64-tap synthesis + first-order autograd backward + 0.0 thread variance
    monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "1")
    c_ref = coeff0.clone().requires_grad_(True)
    y_ref = synthesize_bspline_velocity(c_ref, domain, stationary_boundary=True)
    g_out = torch.randn_like(y_ref)
    y_ref.backward(g_out)
    grad_ref = c_ref.grad.detach().clone()

    monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "0")
    prev_t = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        c_t1 = coeff0.clone().requires_grad_(True)
        y_t1 = synthesize_bspline_velocity(c_t1, domain, stationary_boundary=True)
        y_t1.backward(g_out)
        grad_t1 = c_t1.grad.detach().clone()

        torch.set_num_threads(4)
        c_t4 = coeff0.clone().requires_grad_(True)
        y_t4 = synthesize_bspline_velocity(c_t4, domain, stationary_boundary=True)
        y_t4.backward(g_out)
        grad_t4 = c_t4.grad.detach().clone()
    finally:
        torch.set_num_threads(prev_t)

    assert float((y_t1.detach() - y_t4.detach()).abs().max().item()) == 0.0
    assert float((grad_t1 - grad_t4).abs().max().item()) == 0.0
    assert float((y_t4.detach() - y_ref.detach()).abs().max().item()) < 1e-5
    assert float((grad_t4 - grad_ref).abs().max().item()) < 5e-5

    # 2. Dense-grid chunked B-spline fit + multi-level scattered-data fit
    n_pts = 16 * 14 * 12
    vals_flat = torch.randn((3, n_pts), generator=g, dtype=torch.float32)
    wgts_flat = torch.rand((3, n_pts), generator=g, dtype=torch.float32) + 0.05
    sc_pts = torch.rand((512, 3), generator=g, dtype=torch.float32) * torch.tensor([12.0, 13.0, 13.0])
    sc_val = torch.randn((512, 2), generator=g, dtype=torch.float32)

    monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "1")
    df_ref = _bspline_fit_dense_grid_chunked(vals_flat, wgts_flat, domain, (8, 7, 6), 1e-6, chunk_size=500)
    sf_ref = fit_bspline_object_to_scattered_data(
        sc_val, sc_pts, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (14, 15, 15), number_of_fitting_levels=3, mesh_size=2
    )

    monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "0")
    df_aot = _bspline_fit_dense_grid_chunked(vals_flat, wgts_flat, domain, (8, 7, 6), 1e-6, chunk_size=500)
    sf_aot = fit_bspline_object_to_scattered_data(
        sc_val, sc_pts, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (14, 15, 15), number_of_fitting_levels=3, mesh_size=2
    )
    assert float((df_aot - df_ref).abs().max().item()) < 1e-5
    assert float((sf_aot - sf_ref).abs().max().item()) < 1e-5

    # 3. N4 200-bin linear-interp histogram sharpening parity + 0.0 thread variance
    log_img = torch.randn((1, 2, 18, 20, 16), generator=g, dtype=torch.float32) * 0.4 + 2.0
    inc = torch.rand((1, 2, 18, 20, 16), generator=g) > 0.15
    n4_kw = dict(
        number_of_histogram_bins=200,
        wiener_filter_noise=0.01,
        bias_field_fwhm=0.15,
        eps=1e-6,
        stable_accumulation=True,
    )
    monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "1")
    n4_ref = _histogram_sharpen(log_img, inc, **n4_kw)

    monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "0")
    try:
        torch.set_num_threads(1)
        n4_t1 = _histogram_sharpen(log_img, inc, **n4_kw)
        torch.set_num_threads(4)
        n4_t4 = _histogram_sharpen(log_img, inc, **n4_kw)
    finally:
        torch.set_num_threads(prev_t)
    assert float((n4_t1 - n4_t4).abs().max().item()) == 0.0
    assert float((n4_t4 - n4_ref).abs().max().item()) < 1e-5

    # 4. SyN _dd_kernels (scatter_add_f32, jacobian_det_3d, dual_fd_jacobian_min_3d, vec3_affine_3d)
    idx_1d = torch.randint(-1, 32, (1024,), generator=g, dtype=torch.long)
    src_2d = torch.randn((1024, 3), generator=g, dtype=torch.float32)
    dst_ref = torch.zeros((32, 3), dtype=torch.float32)
    valid = idx_1d >= 0
    dst_ref.index_add_(0, idx_1d[valid], src_2d[valid])

    dst_t1 = torch.zeros((32, 3), dtype=torch.float32)
    dst_t4 = torch.zeros((32, 3), dtype=torch.float32)
    try:
        torch.set_num_threads(1)
        assert _dd_kernels.fused_deterministic_scatter_add_f32(dst_t1, idx_1d, src_2d, add_into_dst=True)
        torch.set_num_threads(4)
        assert _dd_kernels.fused_deterministic_scatter_add_f32(dst_t4, idx_1d, src_2d, add_into_dst=True)
    finally:
        torch.set_num_threads(prev_t)
    assert float((dst_t1 - dst_t4).abs().max().item()) == 0.0
    assert float((dst_t4 - dst_ref).abs().max().item()) < 1e-5

    u_disp = torch.randn((1, 10, 12, 14, 3), generator=g, dtype=torch.float32) * 0.05
    d_mat = torch.tensor([[0.96, -0.28, 0.0], [0.28, 0.96, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
    d_inv = torch.linalg.inv(d_mat)
    from antstorch.syn.core.digital_diffeomorphism import (
        _d_rev_t_and_scale,
        _eval_dual_fd_det_min_fast,
        _physical_fd_det_only,
    )
    from antstorch.syn.core.grid import physical_disp_to_normalized_fast

    d_rev_t, s_d = _d_rev_t_and_scale(d_inv)
    steps_rev = [1.2, 0.9, 0.8]
    base_pts = torch.randn((1, 10, 12, 14, 3), generator=g, dtype=torch.float32)
    bias_3 = torch.tensor([-0.5, 0.25, -0.75], dtype=torch.float32)

    monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "1")
    j_ref = _physical_fd_det_only(u_disp, steps_rev, d_inv)
    jmin_ref = _eval_dual_fd_det_min_fast(u_disp, steps_rev, d_rev_t, s_d, True, True)
    aff_ref = physical_disp_to_normalized_fast(base_pts, u_disp, d_mat, bias_3, subtract=True)

    monkeypatch.setenv("ANTSTORCH_DISABLE_CUSTOM_KERNELS", "0")
    j_aot = _dd_kernels.fused_jacobian_det_3d(u_disp, steps_rev, d_inv)
    jmin_aot = _dd_kernels.fused_dual_fd_jacobian_min_3d(u_disp, steps_rev, d_rev_t, s_d, True)
    aff_aot = physical_disp_to_normalized_fast(base_pts, u_disp, d_mat, bias_3, subtract=True)
    assert j_aot is not None and jmin_aot is not None
    assert float((j_aot - j_ref).abs().max().item()) < 1e-5
    assert float((jmin_aot - jmin_ref).abs().max().item()) < 1e-5
    assert float((aff_aot - aff_ref).abs().max().item()) < 1e-5

