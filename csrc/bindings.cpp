#include <torch/extension.h>

#include "ops.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "ANTsTorch AOT pre-compiled triple-backend (CPU + Metal MPS + CUDA) compute kernels";

    m.def("has_mps", []() -> bool {
#if defined(ANTSTORCH_WITH_MPS)
        return true;
#else
        return false;
#endif
    });

    m.def("has_cuda", []() -> bool {
#if defined(ANTSTORCH_WITH_CUDA)
        return true;
#else
        return false;
#endif
    });

    // 1. CPU DiReCT & Separable 1D Convolutions (also aliased without _cpu suffix for _kernels.py drop-in)
    m.def("conv1d_3d_cf", &antstorch::conv1d_3d_cf_cpu);
    m.def("conv1d_3d_cf_cpu", &antstorch::conv1d_3d_cf_cpu);
    m.def("conv1d_zero_3d_cf_cpu", &antstorch::conv1d_zero_3d_cf_cpu);
    m.def("conv1d_3d_cl", &antstorch::conv1d_3d_cl_cpu);
    m.def("conv1d_3d_cl_cpu", &antstorch::conv1d_3d_cl_cpu);
    m.def("direct_invert_loop_3d", &antstorch::direct_invert_loop_3d_cpu);
    m.def("direct_invert_loop_3d_cpu", &antstorch::direct_invert_loop_3d_cpu);
    m.def("direct_advect_3d", &antstorch::direct_advect_3d_cpu);
    m.def("direct_advect_3d_cpu", &antstorch::direct_advect_3d_cpu);
    m.def("direct_grad_force_3d", &antstorch::direct_grad_force_3d_cpu);
    m.def("direct_grad_force_3d_cpu", &antstorch::direct_grad_force_3d_cpu);

    // Batched 4D DiReCT CPU
    m.def("conv1d_batch_3d_cf_cpu", &antstorch::conv1d_batch_3d_cf_cpu);
    m.def("direct_binary_contour_batch_3d_cpu", &antstorch::direct_binary_contour_batch_3d_cpu);
    m.def("direct_invert_batch_3d_cpu", &antstorch::direct_invert_batch_3d_cpu);
    m.def("direct_advect_batch_3d_cpu", &antstorch::direct_advect_batch_3d_cpu);
    m.def("direct_grad_force_batch_3d_cpu", &antstorch::direct_grad_force_batch_3d_cpu);
    m.def("direct_post_update_batch_3d_cpu", &antstorch::direct_post_update_batch_3d_cpu);
    m.def("direct_zero_boundary_batch_3d_cpu", &antstorch::direct_zero_boundary_batch_3d_cpu);

    // 2. CPU 3D SANLM & Cephes Rician i0e/i1e
    m.def("sanlm_prefilter_3d_cpu", &antstorch::sanlm_prefilter_3d_cpu);
    m.def("sanlm_denoise_core_3d_cpu", &antstorch::sanlm_denoise_core_3d_cpu);
    m.def("cephes_i0e_cpu", &antstorch::cephes_i0e_cpu);
    m.def("cephes_i1e_cpu", &antstorch::cephes_i1e_cpu);
    m.def("sanlm_rician_cf_cpu", &antstorch::sanlm_rician_cf_cpu);

    // 3. CPU Weingarten & Sato Valley Crease
    m.def("weingarten_cse_grad_3d_cpu", &antstorch::weingarten_cse_grad_3d_cpu);
    m.def("weingarten_tangent27_3d_cpu", &antstorch::weingarten_tangent27_3d_cpu);
    m.def("sato_valley_crease_3d_cpu", &antstorch::sato_valley_crease_3d_cpu);

    // 4. CPU Socrates Fused Quadrature & Active-Voxel Physical MRF
    m.def("socrates_fused_quadrature_diag_cpu", &antstorch::socrates_fused_quadrature_diag_cpu);
    m.def("socrates_fused_quadrature_chol_cpu", &antstorch::socrates_fused_quadrature_chol_cpu);
    m.def("socrates_build_mrf_graph_cpu", &antstorch::socrates_build_mrf_graph_cpu);
    m.def("socrates_active_mrf_estep_cpu", &antstorch::socrates_active_mrf_estep_cpu);

    // 5. CPU SyN _dd_kernels, N4 Histogram & 64-Tap Cubic B-Splines
    m.def("fused_deterministic_scatter_add_f32_cpu", &antstorch::fused_deterministic_scatter_add_f32_cpu);
    m.def("fused_jacobian_det_3d_cpu", &antstorch::fused_jacobian_det_3d_cpu);
    m.def("fused_dual_fd_jacobian_min_3d_cpu", &antstorch::fused_dual_fd_jacobian_min_3d_cpu);
    m.def("fused_vec3_affine_3d_cpu", &antstorch::fused_vec3_affine_3d_cpu);
    m.def("n4_histogram_accumulate_cpu", &antstorch::n4_histogram_accumulate_cpu);
    m.def("n4_histogram_lookup_cpu", &antstorch::n4_histogram_lookup_cpu);
    m.def("bspline_synthesize_3d_cpu", &antstorch::bspline_synthesize_3d_cpu);
    m.def("bspline_synthesize_backward_3d_cpu", &antstorch::bspline_synthesize_backward_3d_cpu);
    m.def("bspline_dense_fit_3d_cpu", &antstorch::bspline_dense_fit_3d_cpu);
    m.def("bspline_scattered_omega_delta_3d_cpu", &antstorch::bspline_scattered_omega_delta_3d_cpu);
    m.def("bspline_eval_points_3d_cpu", &antstorch::bspline_eval_points_3d_cpu);

    // 6. CPU SIAM Cubic B-Spline IIR Prefilter
    m.def("siam_bspline_prefilter_axis_cpu", &antstorch::siam_bspline_prefilter_axis_cpu);
    m.def("siam_bspline_prefilter_3d_cpu", &antstorch::siam_bspline_prefilter_3d_cpu);

#if defined(ANTSTORCH_WITH_MPS)
    m.def("grid_sample_3d_forward_mps", &antstorch::grid_sample_3d_forward_mps);
    m.def("grid_sample_3d_backward_mps", &antstorch::grid_sample_3d_backward_mps);

    m.def("conv1d_3d_cf_mps", &antstorch::conv1d_3d_cf_mps);
    m.def("conv1d_zero_3d_cf_mps", &antstorch::conv1d_zero_3d_cf_mps);
    m.def("conv1d_batch_3d_cf_mps", &antstorch::conv1d_batch_3d_cf_mps);
    m.def("direct_binary_contour_batch_3d_mps", &antstorch::direct_binary_contour_batch_3d_mps);
    m.def("direct_invert_batch_3d_mps", &antstorch::direct_invert_batch_3d_mps);
    m.def("direct_advect_batch_3d_mps", &antstorch::direct_advect_batch_3d_mps);
    m.def("direct_grad_force_batch_3d_mps", &antstorch::direct_grad_force_batch_3d_mps);
    m.def("direct_post_update_batch_3d_mps", &antstorch::direct_post_update_batch_3d_mps);
    m.def("direct_zero_boundary_batch_3d_mps", &antstorch::direct_zero_boundary_batch_3d_mps);

    m.def("sanlm_denoise_core_3d_mps", &antstorch::sanlm_denoise_core_3d_mps);
    m.def("cephes_i0e_mps", &antstorch::cephes_i0e_mps);
    m.def("cephes_i1e_mps", &antstorch::cephes_i1e_mps);
    m.def("sanlm_rician_cf_mps", &antstorch::sanlm_rician_cf_mps);

    m.def("weingarten_cse_grad_3d_mps", &antstorch::weingarten_cse_grad_3d_mps);
    m.def("weingarten_tangent27_3d_mps", &antstorch::weingarten_tangent27_3d_mps);
    m.def("sato_valley_crease_3d_mps", &antstorch::sato_valley_crease_3d_mps);

    m.def("socrates_fused_quadrature_diag_mps", &antstorch::socrates_fused_quadrature_diag_mps);
    m.def("socrates_fused_quadrature_chol_mps", &antstorch::socrates_fused_quadrature_chol_mps);
    m.def("socrates_active_mrf_estep_mps", &antstorch::socrates_active_mrf_estep_mps);

    m.def("fused_deterministic_scatter_add_f32_mps", &antstorch::fused_deterministic_scatter_add_f32_mps);
    m.def("fused_jacobian_det_3d_mps", &antstorch::fused_jacobian_det_3d_mps);
    m.def("fused_dual_fd_jacobian_min_3d_mps", &antstorch::fused_dual_fd_jacobian_min_3d_mps);
    m.def("fused_vec3_affine_3d_mps", &antstorch::fused_vec3_affine_3d_mps);
    m.def("n4_histogram_accumulate_mps", &antstorch::n4_histogram_accumulate_mps);
    m.def("n4_histogram_lookup_mps", &antstorch::n4_histogram_lookup_mps);
    m.def("bspline_synthesize_3d_mps", &antstorch::bspline_synthesize_3d_mps);
    m.def("bspline_synthesize_backward_3d_mps", &antstorch::bspline_synthesize_backward_3d_mps);
    m.def("bspline_dense_fit_3d_mps", &antstorch::bspline_dense_fit_3d_mps);
#endif

#if defined(ANTSTORCH_WITH_CUDA)
    m.def("conv1d_3d_cf_cuda", &antstorch::conv1d_3d_cf_cuda);
    m.def("conv1d_zero_3d_cf_cuda", &antstorch::conv1d_zero_3d_cf_cuda);
    m.def("conv1d_batch_3d_cf_cuda", &antstorch::conv1d_batch_3d_cf_cuda);
    m.def("direct_binary_contour_batch_3d_cuda", &antstorch::direct_binary_contour_batch_3d_cuda);
    m.def("direct_invert_batch_3d_cuda", &antstorch::direct_invert_batch_3d_cuda);
    m.def("direct_advect_batch_3d_cuda", &antstorch::direct_advect_batch_3d_cuda);
    m.def("direct_grad_force_batch_3d_cuda", &antstorch::direct_grad_force_batch_3d_cuda);
    m.def("direct_post_update_batch_3d_cuda", &antstorch::direct_post_update_batch_3d_cuda);
    m.def("direct_zero_boundary_batch_3d_cuda", &antstorch::direct_zero_boundary_batch_3d_cuda);

    m.def("sanlm_denoise_core_3d_cuda", &antstorch::sanlm_denoise_core_3d_cuda);
    m.def("cephes_i0e_cuda", &antstorch::cephes_i0e_cuda);
    m.def("cephes_i1e_cuda", &antstorch::cephes_i1e_cuda);
    m.def("sanlm_rician_cf_cuda", &antstorch::sanlm_rician_cf_cuda);

    m.def("weingarten_cse_grad_3d_cuda", &antstorch::weingarten_cse_grad_3d_cuda);
    m.def("weingarten_tangent27_3d_cuda", &antstorch::weingarten_tangent27_3d_cuda);
    m.def("sato_valley_crease_3d_cuda", &antstorch::sato_valley_crease_3d_cuda);

    m.def("socrates_fused_quadrature_diag_cuda", &antstorch::socrates_fused_quadrature_diag_cuda);
    m.def("socrates_fused_quadrature_chol_cuda", &antstorch::socrates_fused_quadrature_chol_cuda);
    m.def("socrates_active_mrf_estep_cuda", &antstorch::socrates_active_mrf_estep_cuda);

    m.def("fused_deterministic_scatter_add_f32_cuda", &antstorch::fused_deterministic_scatter_add_f32_cuda);
    m.def("fused_jacobian_det_3d_cuda", &antstorch::fused_jacobian_det_3d_cuda);
    m.def("fused_dual_fd_jacobian_min_3d_cuda", &antstorch::fused_dual_fd_jacobian_min_3d_cuda);
    m.def("fused_vec3_affine_3d_cuda", &antstorch::fused_vec3_affine_3d_cuda);
    m.def("n4_histogram_accumulate_cuda", &antstorch::n4_histogram_accumulate_cuda);
    m.def("n4_histogram_lookup_cuda", &antstorch::n4_histogram_lookup_cuda);
    m.def("bspline_synthesize_3d_cuda", &antstorch::bspline_synthesize_3d_cuda);
    m.def("bspline_synthesize_backward_3d_cuda", &antstorch::bspline_synthesize_backward_3d_cuda);
    m.def("bspline_dense_fit_3d_cuda", &antstorch::bspline_dense_fit_3d_cuda);
#endif
}
