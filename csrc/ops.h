// Unified C++ declarations for antstorch._C across CPU, Apple Metal MPS, and NVIDIA CUDA.

#pragma once

#include <ATen/ATen.h>
#include <cstdint>
#include <tuple>
#include <vector>

namespace antstorch {

// ============================================================================
// 1. DiReCT + Independent-Batch 4D DiReCT + Separable 1D Convolutions
// ============================================================================
void conv1d_3d_cf_cpu(
    at::Tensor src, at::Tensor weights, at::Tensor dst,
    int64_t bc, int64_t nz, int64_t ny, int64_t nx, int64_t radius, int64_t axis);
void conv1d_zero_3d_cf_cpu(
    at::Tensor src, at::Tensor weights, at::Tensor dst,
    int64_t bc, int64_t nz, int64_t ny, int64_t nx, int64_t radius, int64_t axis);
void conv1d_3d_cl_cpu(
    at::Tensor src, at::Tensor weights, at::Tensor dst,
    int64_t batch, int64_t nz, int64_t ny, int64_t nx, int64_t channels, int64_t radius, int64_t axis);
void direct_invert_loop_3d_cpu(
    at::Tensor field, at::Tensor v, at::Tensor m_vox, at::Tensor err, at::Tensor snorm,
    int64_t nz, int64_t ny, int64_t nx, int64_t iterations,
    double max_thresh, double mean_thresh, double mean_denom);
void direct_advect_3d_cpu(
    at::Tensor inv_field, at::Tensor inv_inc, at::Tensor white_prob, at::Tensor white_contour,
    at::Tensor gray_mask, at::Tensor active, at::Tensor m_vox, at::Tensor integrated,
    at::Tensor velocity, at::Tensor thickness, at::Tensor hit, at::Tensor total,
    at::Tensor warped_white_out, int64_t nz, int64_t ny, int64_t nx, int64_t point);
void direct_grad_force_3d_cpu(
    at::Tensor smoothed_white, at::Tensor warped_white, at::Tensor gray_prob, at::Tensor gray_mask,
    at::Tensor m_vox, at::Tensor fwd_inc, at::Tensor energy,
    int64_t nz, int64_t ny, int64_t nx, double grad_step);

// Batched (B, C, Z_max, Y_max, X_max) per-item bounded DiReCT kernels
void conv1d_batch_3d_cf_cpu(
    at::Tensor src, at::Tensor weights_2d, at::Tensor radii, at::Tensor dims, at::Tensor dst,
    int64_t batch, int64_t channels, int64_t z_max, int64_t y_max, int64_t x_max, int64_t axis);
void direct_binary_contour_batch_3d_cpu(
    at::Tensor mask, at::Tensor dims, at::Tensor contour_out);
void direct_invert_batch_3d_cpu(
    at::Tensor field, at::Tensor v, at::Tensor m_vox_batch, at::Tensor dims,
    at::Tensor mean_denoms, at::Tensor err, at::Tensor snorm,
    int64_t iterations, double max_thresh, double mean_thresh);
void direct_advect_batch_3d_cpu(
    at::Tensor inv_field, at::Tensor inv_inc, at::Tensor white_prob, at::Tensor white_contour,
    at::Tensor gray_mask, at::Tensor active, at::Tensor m_vox_batch, at::Tensor dims,
    at::Tensor integrated, at::Tensor velocity, at::Tensor thickness,
    at::Tensor hit, at::Tensor total, at::Tensor warped_white_out, int64_t point);
void direct_grad_force_batch_3d_cpu(
    at::Tensor smoothed_white, at::Tensor warped_white, at::Tensor gray_prob, at::Tensor gray_mask,
    at::Tensor m_vox_batch, at::Tensor dims, at::Tensor fwd_inc, at::Tensor energy_batch,
    double grad_step);
void direct_post_update_batch_3d_cpu(
    at::Tensor smooth_hit, at::Tensor smooth_total, at::Tensor gray_mask,
    at::Tensor fwd_inc, at::Tensor dims, at::Tensor thickness, at::Tensor velocity,
    double thickness_prior);
void direct_zero_boundary_batch_3d_cpu(at::Tensor field, at::Tensor dims);

// ============================================================================
// 2. 3D SANLM + In-Register Chebyshev Rician i0e/i1e
// ============================================================================
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
sanlm_prefilter_3d_cpu(
    at::Tensor tensor, at::Tensor mask_opt,
    int64_t pz, int64_t py, int64_t px, double epsilon);
std::tuple<at::Tensor, at::Tensor, at::Tensor>
sanlm_denoise_core_3d_cpu(
    at::Tensor tensor, at::Tensor mean_t, at::Tensor var_t, at::Tensor res,
    at::Tensor local_noise_var, at::Tensor val_img, at::Tensor c_valid_u8, at::Tensor max_val,
    int64_t pz, int64_t py, int64_t px, int64_t rz, int64_t ry, int64_t rx,
    double epsilon, double mean_thresh, double var_thresh);
at::Tensor cephes_i0e_cpu(at::Tensor x);
at::Tensor cephes_i1e_cpu(at::Tensor x);
at::Tensor sanlm_rician_cf_cpu(at::Tensor snr);

// ============================================================================
// 3. Weingarten 27-Point Curvature + Analytic 3x3 Valley-Crease Hessian
// ============================================================================
at::Tensor weingarten_cse_grad_3d_cpu(
    at::Tensor vol3,
    at::Tensor k0_d, at::Tensor k1_d,
    at::Tensor k0_h, at::Tensor k1_h,
    at::Tensor k0_w, at::Tensor k1_w,
    double s0, double s1, double s2,
    at::Tensor g_mat);
std::tuple<at::Tensor, at::Tensor, at::Tensor> weingarten_tangent27_3d_cpu(
    at::Tensor vol3, at::Tensor grad_vol, at::Tensor mask_u8_opt,
    at::Tensor grid_uvz, at::Tensor d_pinv_uv, at::Tensor v_mat,
    int64_t lo_d, int64_t lo_h, int64_t lo_w,
    int64_t full_d, int64_t full_h, int64_t full_w,
    bool need_h, bool need_k, bool need_c);
std::tuple<at::Tensor, at::Tensor, at::Tensor> sato_valley_crease_3d_cpu(
    at::Tensor intensity_3d, at::Tensor cand_u8,
    at::Tensor k0_d, at::Tensor k0_h, at::Tensor k0_w,
    double s0, double s1, double s2,
    at::Tensor inv_dt);

// ============================================================================
// 4. Socrates Fused Quadrature + Active-Voxel 26-Neighbor Physical MRF
// ============================================================================
std::tuple<at::Tensor, at::Tensor> socrates_fused_quadrature_diag_cpu(
    at::Tensor y, at::Tensor ma, bool sp_ma, at::Tensor mb, bool sp_mb,
    at::Tensor va, bool sp_va, at::Tensor vb, bool sp_vb,
    at::Tensor alpha_q, at::Tensor log_wq, double var_floor);
std::tuple<at::Tensor, at::Tensor> socrates_fused_quadrature_chol_cpu(
    at::Tensor y, at::Tensor ma, bool sp_ma, at::Tensor mb, bool sp_mb,
    at::Tensor inv_chol_q, at::Tensor log_norm_q,
    at::Tensor alpha_q, at::Tensor log_wq);
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> socrates_build_mrf_graph_cpu(
    at::Tensor mask_u8, at::Tensor ker_3d,
    int64_t rx, int64_t ry, int64_t rz);
std::tuple<double, double> socrates_active_mrf_estep_cpu(
    at::Tensor q_vox, at::Tensor q_out_vox,
    at::Tensor pi_vox, at::Tensor log_ll_vox, at::Tensor log_tau,
    at::Tensor log_dist_vox_opt, at::Tensor plato_mask_u32_opt,
    at::Tensor act_map, at::Tensor act_pos, at::Tensor nb_steps,
    at::Tensor w_nb, at::Tensor inv_nb_denom, at::Tensor delta_mat,
    int64_t k_pure, bool use_mrf, double mrf_beta,
    double w_pr, double temp, double damp, int64_t iteration);

// ============================================================================
// 5. SyN _dd_kernels + N4 Histogram + 64-Tap Cubic B-Spline Synthesis/Fit
// ============================================================================
void fused_deterministic_scatter_add_f32_cpu(
    at::Tensor dst_2d, at::Tensor idx_1d, at::Tensor src_2d, bool add_into_dst);
at::Tensor fused_jacobian_det_3d_cpu(
    at::Tensor u, double hz, double hy, double hx, at::Tensor d_rev_inv);
at::Tensor fused_dual_fd_jacobian_min_3d_cpu(
    at::Tensor u_fd, double hz, double hy, double hx,
    at::Tensor d_rev_t, double s_d, bool include_4th);
at::Tensor fused_vec3_affine_3d_cpu(
    at::Tensor x, at::Tensor m_mat, at::Tensor bias_opt, at::Tensor add_base_opt,
    bool subtract_x, bool base_bcast);

at::Tensor n4_histogram_accumulate_cpu(
    at::Tensor log_image, at::Tensor included_u8,
    at::Tensor minimum, at::Tensor slope, int64_t bins);
at::Tensor n4_histogram_lookup_cpu(
    at::Tensor log_image, at::Tensor included_u8,
    at::Tensor minimum, at::Tensor slope, at::Tensor hist_range,
    at::Tensor mapping, int64_t bins, double eps);

at::Tensor bspline_synthesize_3d_cpu(
    at::Tensor coefficients,
    at::Tensor idx_z, at::Tensor w_z,
    at::Tensor idx_y, at::Tensor w_y,
    at::Tensor idx_x, at::Tensor w_x,
    bool stationary_boundary);
at::Tensor bspline_synthesize_backward_3d_cpu(
    at::Tensor grad_out,
    int64_t kz, int64_t ky, int64_t kx,
    at::Tensor idx_z, at::Tensor w_z,
    at::Tensor idx_y, at::Tensor w_y,
    at::Tensor idx_x, at::Tensor w_x,
    bool stationary_boundary);
at::Tensor bspline_dense_fit_3d_cpu(
    at::Tensor values_flat, at::Tensor weight_flat,
    int64_t dz, int64_t dy, int64_t dx,
    int64_t kz, int64_t ky, int64_t kx,
    at::Tensor idx_z, at::Tensor w_z,
    at::Tensor idx_y, at::Tensor w_y,
    at::Tensor idx_x, at::Tensor w_x,
    double eps);
std::tuple<at::Tensor, at::Tensor> bspline_scattered_omega_delta_3d_cpu(
    at::Tensor values_flat, at::Tensor weight_flat,
    at::Tensor u_x, at::Tensor u_y, at::Tensor u_z,
    int64_t kx, int64_t ky, int64_t kz,
    bool closed_x, bool closed_y, bool closed_z,
    double eps);
at::Tensor bspline_eval_points_3d_cpu(
    at::Tensor coefficients,
    at::Tensor u_x, at::Tensor u_y, at::Tensor u_z,
    bool closed_x, bool closed_y, bool closed_z);

// ============================================================================
// 6. SIAM Cubic B-Spline Causal + Anticausal IIR Prefilter (CPU)
// ============================================================================
at::Tensor siam_bspline_prefilter_axis_cpu(at::Tensor tensor, int64_t axis);
at::Tensor siam_bspline_prefilter_3d_cpu(at::Tensor tensor, std::vector<int64_t> axes);

// ============================================================================
// Apple Metal MPS Declarations (macOS)
// ============================================================================
#if defined(ANTSTORCH_WITH_MPS)
at::Tensor grid_sample_3d_forward_mps(
    at::Tensor image, at::Tensor grid,
    bool align_corners, int64_t padding_mode, bool is_nearest);
std::tuple<at::Tensor, at::Tensor> grid_sample_3d_backward_mps(
    at::Tensor image, at::Tensor grid, at::Tensor grad_out,
    bool align_corners, int64_t padding_mode, bool is_nearest,
    bool need_input_grad, bool need_grid_grad);

void conv1d_3d_cf_mps(
    at::Tensor src, at::Tensor weights, at::Tensor dst,
    int64_t bc, int64_t nz, int64_t ny, int64_t nx, int64_t radius, int64_t axis);
void conv1d_zero_3d_cf_mps(
    at::Tensor src, at::Tensor weights, at::Tensor dst,
    int64_t bc, int64_t nz, int64_t ny, int64_t nx, int64_t radius, int64_t axis);
void conv1d_batch_3d_cf_mps(
    at::Tensor src, at::Tensor weights_2d, at::Tensor radii, at::Tensor dims, at::Tensor dst,
    int64_t batch, int64_t channels, int64_t z_max, int64_t y_max, int64_t x_max, int64_t axis);
void direct_binary_contour_batch_3d_mps(
    at::Tensor mask, at::Tensor dims, at::Tensor contour_out);
void direct_invert_batch_3d_mps(
    at::Tensor field, at::Tensor v, at::Tensor m_vox_batch, at::Tensor dims,
    at::Tensor mean_denoms, at::Tensor err, at::Tensor snorm,
    int64_t iterations, double max_thresh, double mean_thresh);
void direct_advect_batch_3d_mps(
    at::Tensor inv_field, at::Tensor inv_inc, at::Tensor white_prob, at::Tensor white_contour,
    at::Tensor gray_mask, at::Tensor active, at::Tensor m_vox_batch, at::Tensor dims,
    at::Tensor integrated, at::Tensor velocity, at::Tensor thickness,
    at::Tensor hit, at::Tensor total, at::Tensor warped_white_out, int64_t point);
void direct_grad_force_batch_3d_mps(
    at::Tensor smoothed_white, at::Tensor warped_white, at::Tensor gray_prob, at::Tensor gray_mask,
    at::Tensor m_vox_batch, at::Tensor dims, at::Tensor fwd_inc, at::Tensor energy_batch,
    double grad_step);
void direct_post_update_batch_3d_mps(
    at::Tensor smooth_hit, at::Tensor smooth_total, at::Tensor gray_mask,
    at::Tensor fwd_inc, at::Tensor dims, at::Tensor thickness, at::Tensor velocity,
    double thickness_prior);
void direct_zero_boundary_batch_3d_mps(at::Tensor field, at::Tensor dims);

std::tuple<at::Tensor, at::Tensor, at::Tensor> sanlm_denoise_core_3d_mps(
    at::Tensor tensor, at::Tensor mean_t, at::Tensor var_t, at::Tensor res,
    at::Tensor local_noise_var, at::Tensor val_img, at::Tensor c_valid_u8, at::Tensor max_val,
    int64_t pz, int64_t py, int64_t px, int64_t rz, int64_t ry, int64_t rx,
    double epsilon, double mean_thresh, double var_thresh);
at::Tensor cephes_i0e_mps(at::Tensor x);
at::Tensor cephes_i1e_mps(at::Tensor x);
at::Tensor sanlm_rician_cf_mps(at::Tensor snr);

at::Tensor weingarten_cse_grad_3d_mps(
    at::Tensor vol3,
    at::Tensor k0_d, at::Tensor k1_d,
    at::Tensor k0_h, at::Tensor k1_h,
    at::Tensor k0_w, at::Tensor k1_w,
    double s0, double s1, double s2,
    at::Tensor g_mat);
std::tuple<at::Tensor, at::Tensor, at::Tensor> weingarten_tangent27_3d_mps(
    at::Tensor vol3, at::Tensor grad_vol, at::Tensor mask_u8_opt,
    at::Tensor grid_uvz, at::Tensor d_pinv_uv, at::Tensor v_mat,
    int64_t lo_d, int64_t lo_h, int64_t lo_w,
    int64_t full_d, int64_t full_h, int64_t full_w,
    bool need_h, bool need_k, bool need_c);
std::tuple<at::Tensor, at::Tensor, at::Tensor> sato_valley_crease_3d_mps(
    at::Tensor intensity_3d, at::Tensor cand_u8,
    at::Tensor k0_d, at::Tensor k0_h, at::Tensor k0_w,
    double s0, double s1, double s2,
    at::Tensor inv_dt);

std::tuple<at::Tensor, at::Tensor> socrates_fused_quadrature_diag_mps(
    at::Tensor y, at::Tensor ma, bool sp_ma, at::Tensor mb, bool sp_mb,
    at::Tensor va, bool sp_va, at::Tensor vb, bool sp_vb,
    at::Tensor alpha_q, at::Tensor log_wq, double var_floor);
std::tuple<at::Tensor, at::Tensor> socrates_fused_quadrature_chol_mps(
    at::Tensor y, at::Tensor ma, bool sp_ma, at::Tensor mb, bool sp_mb,
    at::Tensor inv_chol_q, at::Tensor log_norm_q,
    at::Tensor alpha_q, at::Tensor log_wq);
std::tuple<at::Tensor, at::Tensor> socrates_active_mrf_estep_mps(
    at::Tensor q_vox, at::Tensor q_out_vox,
    at::Tensor pi_vox, at::Tensor log_ll_vox, at::Tensor log_tau,
    at::Tensor log_dist_vox_opt, at::Tensor plato_mask_u32_opt,
    at::Tensor act_map, at::Tensor act_pos, at::Tensor nb_steps,
    at::Tensor w_nb, at::Tensor inv_nb_denom, at::Tensor delta_mat,
    int64_t k_pure, bool use_mrf, double mrf_beta,
    double w_pr, double temp, double damp, int64_t iteration);

void fused_deterministic_scatter_add_f32_mps(
    at::Tensor dst_2d, at::Tensor idx_1d, at::Tensor src_2d, bool add_into_dst);
at::Tensor fused_jacobian_det_3d_mps(
    at::Tensor u, double hz, double hy, double hx, at::Tensor d_rev_inv);
at::Tensor fused_dual_fd_jacobian_min_3d_mps(
    at::Tensor u_fd, double hz, double hy, double hx,
    at::Tensor d_rev_t, double s_d, bool include_4th);
at::Tensor fused_vec3_affine_3d_mps(
    at::Tensor x, at::Tensor m_mat, at::Tensor bias_opt, at::Tensor add_base_opt,
    bool subtract_x, bool base_bcast);
at::Tensor n4_histogram_accumulate_mps(
    at::Tensor log_image, at::Tensor included_u8,
    at::Tensor minimum, at::Tensor slope, int64_t bins);
at::Tensor n4_histogram_lookup_mps(
    at::Tensor log_image, at::Tensor included_u8,
    at::Tensor minimum, at::Tensor slope, at::Tensor hist_range,
    at::Tensor mapping, int64_t bins, double eps);
at::Tensor bspline_synthesize_3d_mps(
    at::Tensor coefficients,
    at::Tensor idx_z, at::Tensor w_z,
    at::Tensor idx_y, at::Tensor w_y,
    at::Tensor idx_x, at::Tensor w_x,
    bool stationary_boundary);
at::Tensor bspline_synthesize_backward_3d_mps(
    at::Tensor grad_out,
    int64_t kz, int64_t ky, int64_t kx,
    at::Tensor idx_z, at::Tensor w_z,
    at::Tensor idx_y, at::Tensor w_y,
    at::Tensor idx_x, at::Tensor w_x,
    bool stationary_boundary);
at::Tensor bspline_dense_fit_3d_mps(
    at::Tensor values_flat, at::Tensor weight_flat,
    int64_t dz, int64_t dy, int64_t dx,
    int64_t kz, int64_t ky, int64_t kx,
    at::Tensor idx_z, at::Tensor w_z,
    at::Tensor idx_y, at::Tensor w_y,
    at::Tensor idx_x, at::Tensor w_x,
    double eps);
#endif  // ANTSTORCH_WITH_MPS

// ============================================================================
// NVIDIA CUDA Declarations (Linux / Windows with CUDA_HOME)
// ============================================================================
#if defined(ANTSTORCH_WITH_CUDA)
void conv1d_3d_cf_cuda(
    at::Tensor src, at::Tensor weights, at::Tensor dst,
    int64_t bc, int64_t nz, int64_t ny, int64_t nx, int64_t radius, int64_t axis);
void conv1d_zero_3d_cf_cuda(
    at::Tensor src, at::Tensor weights, at::Tensor dst,
    int64_t bc, int64_t nz, int64_t ny, int64_t nx, int64_t radius, int64_t axis);
void conv1d_batch_3d_cf_cuda(
    at::Tensor src, at::Tensor weights_2d, at::Tensor radii, at::Tensor dims, at::Tensor dst,
    int64_t batch, int64_t channels, int64_t z_max, int64_t y_max, int64_t x_max, int64_t axis);
void direct_binary_contour_batch_3d_cuda(
    at::Tensor mask, at::Tensor dims, at::Tensor contour_out);
void direct_invert_batch_3d_cuda(
    at::Tensor field, at::Tensor v, at::Tensor m_vox_batch, at::Tensor dims,
    at::Tensor mean_denoms, at::Tensor err, at::Tensor snorm,
    int64_t iterations, double max_thresh, double mean_thresh);
void direct_advect_batch_3d_cuda(
    at::Tensor inv_field, at::Tensor inv_inc, at::Tensor white_prob, at::Tensor white_contour,
    at::Tensor gray_mask, at::Tensor active, at::Tensor m_vox_batch, at::Tensor dims,
    at::Tensor integrated, at::Tensor velocity, at::Tensor thickness,
    at::Tensor hit, at::Tensor total, at::Tensor warped_white_out, int64_t point);
void direct_grad_force_batch_3d_cuda(
    at::Tensor smoothed_white, at::Tensor warped_white, at::Tensor gray_prob, at::Tensor gray_mask,
    at::Tensor m_vox_batch, at::Tensor dims, at::Tensor fwd_inc, at::Tensor energy_batch,
    double grad_step);
void direct_post_update_batch_3d_cuda(
    at::Tensor smooth_hit, at::Tensor smooth_total, at::Tensor gray_mask,
    at::Tensor fwd_inc, at::Tensor dims, at::Tensor thickness, at::Tensor velocity,
    double thickness_prior);
void direct_zero_boundary_batch_3d_cuda(at::Tensor field, at::Tensor dims);

std::tuple<at::Tensor, at::Tensor, at::Tensor> sanlm_denoise_core_3d_cuda(
    at::Tensor tensor, at::Tensor mean_t, at::Tensor var_t, at::Tensor res,
    at::Tensor local_noise_var, at::Tensor val_img, at::Tensor c_valid_u8, at::Tensor max_val,
    int64_t pz, int64_t py, int64_t px, int64_t rz, int64_t ry, int64_t rx,
    double epsilon, double mean_thresh, double var_thresh);
at::Tensor cephes_i0e_cuda(at::Tensor x);
at::Tensor cephes_i1e_cuda(at::Tensor x);
at::Tensor sanlm_rician_cf_cuda(at::Tensor snr);

at::Tensor weingarten_cse_grad_3d_cuda(
    at::Tensor vol3,
    at::Tensor k0_d, at::Tensor k1_d,
    at::Tensor k0_h, at::Tensor k1_h,
    at::Tensor k0_w, at::Tensor k1_w,
    double s0, double s1, double s2,
    at::Tensor g_mat);
std::tuple<at::Tensor, at::Tensor, at::Tensor> weingarten_tangent27_3d_cuda(
    at::Tensor vol3, at::Tensor grad_vol, at::Tensor mask_u8_opt,
    at::Tensor grid_uvz, at::Tensor d_pinv_uv, at::Tensor v_mat,
    int64_t lo_d, int64_t lo_h, int64_t lo_w,
    int64_t full_d, int64_t full_h, int64_t full_w,
    bool need_h, bool need_k, bool need_c);
std::tuple<at::Tensor, at::Tensor, at::Tensor> sato_valley_crease_3d_cuda(
    at::Tensor intensity_3d, at::Tensor cand_u8,
    at::Tensor k0_d, at::Tensor k0_h, at::Tensor k0_w,
    double s0, double s1, double s2,
    at::Tensor inv_dt);

std::tuple<at::Tensor, at::Tensor> socrates_fused_quadrature_diag_cuda(
    at::Tensor y, at::Tensor ma, bool sp_ma, at::Tensor mb, bool sp_mb,
    at::Tensor va, bool sp_va, at::Tensor vb, bool sp_vb,
    at::Tensor alpha_q, at::Tensor log_wq, double var_floor);
std::tuple<at::Tensor, at::Tensor> socrates_fused_quadrature_chol_cuda(
    at::Tensor y, at::Tensor ma, bool sp_ma, at::Tensor mb, bool sp_mb,
    at::Tensor inv_chol_q, at::Tensor log_norm_q,
    at::Tensor alpha_q, at::Tensor log_wq);
std::tuple<at::Tensor, at::Tensor> socrates_active_mrf_estep_cuda(
    at::Tensor q_vox, at::Tensor q_out_vox,
    at::Tensor pi_vox, at::Tensor log_ll_vox, at::Tensor log_tau,
    at::Tensor log_dist_vox_opt, at::Tensor plato_mask_u32_opt,
    at::Tensor act_map, at::Tensor act_pos, at::Tensor nb_steps,
    at::Tensor w_nb, at::Tensor inv_nb_denom, at::Tensor delta_mat,
    int64_t k_pure, bool use_mrf, double mrf_beta,
    double w_pr, double temp, double damp, int64_t iteration);

void fused_deterministic_scatter_add_f32_cuda(
    at::Tensor dst_2d, at::Tensor idx_1d, at::Tensor src_2d, bool add_into_dst);
at::Tensor fused_jacobian_det_3d_cuda(
    at::Tensor u, double hz, double hy, double hx, at::Tensor d_rev_inv);
at::Tensor fused_dual_fd_jacobian_min_3d_cuda(
    at::Tensor u_fd, double hz, double hy, double hx,
    at::Tensor d_rev_t, double s_d, bool include_4th);
at::Tensor fused_vec3_affine_3d_cuda(
    at::Tensor x, at::Tensor m_mat, at::Tensor bias_opt, at::Tensor add_base_opt,
    bool subtract_x, bool base_bcast);
at::Tensor n4_histogram_accumulate_cuda(
    at::Tensor log_image, at::Tensor included_u8,
    at::Tensor minimum, at::Tensor slope, int64_t bins);
at::Tensor n4_histogram_lookup_cuda(
    at::Tensor log_image, at::Tensor included_u8,
    at::Tensor minimum, at::Tensor slope, at::Tensor hist_range,
    at::Tensor mapping, int64_t bins, double eps);
at::Tensor bspline_synthesize_3d_cuda(
    at::Tensor coefficients,
    at::Tensor idx_z, at::Tensor w_z,
    at::Tensor idx_y, at::Tensor w_y,
    at::Tensor idx_x, at::Tensor w_x,
    bool stationary_boundary);
at::Tensor bspline_synthesize_backward_3d_cuda(
    at::Tensor grad_out,
    int64_t kz, int64_t ky, int64_t kx,
    at::Tensor idx_z, at::Tensor w_z,
    at::Tensor idx_y, at::Tensor w_y,
    at::Tensor idx_x, at::Tensor w_x,
    bool stationary_boundary);
at::Tensor bspline_dense_fit_3d_cuda(
    at::Tensor values_flat, at::Tensor weight_flat,
    int64_t dz, int64_t dy, int64_t dx,
    int64_t kz, int64_t ky, int64_t kx,
    at::Tensor idx_z, at::Tensor w_z,
    at::Tensor idx_y, at::Tensor w_y,
    at::Tensor idx_x, at::Tensor w_x,
    double eps);
#endif  // ANTSTORCH_WITH_CUDA

}  // namespace antstorch
