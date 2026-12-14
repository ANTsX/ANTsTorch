#if defined(ANTSTORCH_WITH_MPS)

#include "mps/mps_common.h"
#include "ops.h"

#include <ATen/ops/empty.h>
#include <ATen/ops/zeros.h>

namespace antstorch {

namespace {

constexpr const char* kDirectBatchMSL = R"MSL(
#include <metal_stdlib>
using namespace metal;

inline float sanitize_nan_inf_msl(float x) {
    if (isnan(x)) return 0.0f;
    if (isinf(x)) return x > 0.0f ? 3.402823466e+38f : -3.402823466e+38f;
    return x;
}

inline float clamp_coord_border_msl(float g, int n) {
    if (isnan(g)) return 0.0f;
    float hi = float(n - 1);
    return g < 0.0f ? 0.0f : (g > hi ? hi : g);
}

inline float sample_border_1ch_strided_msl(
    const device float* img,
    float gx, float gy, float gz,
    int nz, int ny, int nx,
    long plane_s, long row_s
) {
    float cx = clamp_coord_border_msl(gx, nx);
    float cy = clamp_coord_border_msl(gy, ny);
    float cz = clamp_coord_border_msl(gz, nz);
    int ix0 = int(floor(cx));
    int iy0 = int(floor(cy));
    int iz0 = int(floor(cz));
    float fx = cx - float(ix0);
    float fy = cy - float(iy0);
    float fz = cz - float(iz0);
    int ix1 = ix0 + 1 < nx ? ix0 + 1 : nx - 1;
    int iy1 = iy0 + 1 < ny ? iy0 + 1 : ny - 1;
    int iz1 = iz0 + 1 < nz ? iz0 + 1 : nz - 1;
    long z0 = long(iz0) * plane_s;
    long z1 = long(iz1) * plane_s;
    long y0 = long(iy0) * row_s;
    long y1 = long(iy1) * row_s;
    float wx0 = 1.0f - fx;
    float wy0 = 1.0f - fy;
    float wz0 = 1.0f - fz;
    float c00 = img[z0 + y0 + ix0] * wx0 + img[z0 + y0 + ix1] * fx;
    float c01 = img[z0 + y1 + ix0] * wx0 + img[z0 + y1 + ix1] * fx;
    float c10 = img[z1 + y0 + ix0] * wx0 + img[z1 + y0 + ix1] * fx;
    float c11 = img[z1 + y1 + ix0] * wx0 + img[z1 + y1 + ix1] * fx;
    return (c00 * wy0 + c01 * fy) * wz0 + (c10 * wy0 + c11 * fy) * fz;
}

inline void sample_border_3ch_strided_msl(
    const device float* fld,
    float gx, float gy, float gz,
    int nz, int ny, int nx,
    long vol_s, long plane_s, long row_s,
    thread float& ox, thread float& oy, thread float& oz
) {
    float cx = clamp_coord_border_msl(gx, nx);
    float cy = clamp_coord_border_msl(gy, ny);
    float cz = clamp_coord_border_msl(gz, nz);
    int ix0 = int(floor(cx));
    int iy0 = int(floor(cy));
    int iz0 = int(floor(cz));
    float fx = cx - float(ix0);
    float fy = cy - float(iy0);
    float fz = cz - float(iz0);
    int ix1 = ix0 + 1 < nx ? ix0 + 1 : nx - 1;
    int iy1 = iy0 + 1 < ny ? iy0 + 1 : ny - 1;
    int iz1 = iz0 + 1 < nz ? iz0 + 1 : nz - 1;
    long z0 = long(iz0) * plane_s;
    long z1 = long(iz1) * plane_s;
    long y0 = long(iy0) * row_s;
    long y1 = long(iy1) * row_s;
    long i000 = z0 + y0 + ix0;
    long i001 = z0 + y0 + ix1;
    long i010 = z0 + y1 + ix0;
    long i011 = z0 + y1 + ix1;
    long i100 = z1 + y0 + ix0;
    long i101 = z1 + y0 + ix1;
    long i110 = z1 + y1 + ix0;
    long i111 = z1 + y1 + ix1;
    float wx0 = 1.0f - fx;
    float wy0 = 1.0f - fy;
    float wz0 = 1.0f - fz;

    const device float* p0 = fld;
    float c00 = p0[i000] * wx0 + p0[i001] * fx;
    float c01 = p0[i010] * wx0 + p0[i011] * fx;
    float c10 = p0[i100] * wx0 + p0[i101] * fx;
    float c11 = p0[i110] * wx0 + p0[i111] * fx;
    ox = (c00 * wy0 + c01 * fy) * wz0 + (c10 * wy0 + c11 * fy) * fz;

    const device float* p1 = fld + vol_s;
    c00 = p1[i000] * wx0 + p1[i001] * fx;
    c01 = p1[i010] * wx0 + p1[i011] * fx;
    c10 = p1[i100] * wx0 + p1[i101] * fx;
    c11 = p1[i110] * wx0 + p1[i111] * fx;
    oy = (c00 * wy0 + c01 * fy) * wz0 + (c10 * wy0 + c11 * fy) * fz;

    const device float* p2 = fld + 2 * vol_s;
    c00 = p2[i000] * wx0 + p2[i001] * fx;
    c01 = p2[i010] * wx0 + p2[i011] * fx;
    c10 = p2[i100] * wx0 + p2[i101] * fx;
    c11 = p2[i110] * wx0 + p2[i111] * fx;
    oz = (c00 * wy0 + c01 * fy) * wz0 + (c10 * wy0 + c11 * fy) * fz;
}

inline void sample_zeros_2ch_strided_msl(
    const device float* ch0,
    const device float* ch1,
    float gx, float gy, float gz,
    int nz, int ny, int nx,
    long plane_s, long row_s,
    thread float& o0, thread float& o1
) {
    if (!isfinite(gx) || !isfinite(gy) || !isfinite(gz) ||
        gx <= -1.0f || gx >= float(nx) ||
        gy <= -1.0f || gy >= float(ny) ||
        gz <= -1.0f || gz >= float(nz)) {
        o0 = 0.0f;
        o1 = 0.0f;
        return;
    }
    int ix0 = int(floor(gx));
    int iy0 = int(floor(gy));
    int iz0 = int(floor(gz));
    float fx = gx - float(ix0);
    float fy = gy - float(iy0);
    float fz = gz - float(iz0);
    float s0 = 0.0f;
    float s1 = 0.0f;
    for (int dz = 0; dz < 2; ++dz) {
        int iz = iz0 + dz;
        if (iz < 0 || iz >= nz) continue;
        float wz = dz ? fz : (1.0f - fz);
        long zb = long(iz) * plane_s;
        for (int dy = 0; dy < 2; ++dy) {
            int iy = iy0 + dy;
            if (iy < 0 || iy >= ny) continue;
            float wyz = wz * (dy ? fy : (1.0f - fy));
            long yb = zb + long(iy) * row_s;
            for (int dx = 0; dx < 2; ++dx) {
                int ix = ix0 + dx;
                if (ix < 0 || ix >= nx) continue;
                float w = wyz * (dx ? fx : (1.0f - fx));
                long idx = yb + ix;
                s0 += ch0[idx] * w;
                s1 += ch1[idx] * w;
            }
        }
    }
    o0 = s0;
    o1 = s1;
}

struct Conv1dParams {
    int bc;
    int nz;
    int ny;
    int nx;
    int radius;
    int axis;
    int replicate_pad;
};

kernel void conv1d_3d_cf_kern(
    const device float* src [[buffer(0)]],
    const device float* weights [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant Conv1dParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    long plane = long(p.ny) * long(p.nx);
    long vol = long(p.nz) * plane;
    long total = long(p.bc) * vol;
    if (long(tid) >= total) return;

    long rem = long(tid);
    int ix = int(rem % p.nx);
    rem /= p.nx;
    int iy = int(rem % p.ny);
    rem /= p.ny;
    int iz = int(rem % p.nz);
    long b = rem / p.nz;

    int r = p.radius;
    float acc = 0.0f;
    if (p.axis == 0) {
        long base = b * vol + long(iy) * p.nx + ix;
        for (int k = -r; k <= r; ++k) {
            int cz = iz + k;
            if (p.replicate_pad) {
                cz = cz < 0 ? 0 : (cz >= p.nz ? p.nz - 1 : cz);
                acc += weights[k + r] * src[base + long(cz) * plane];
            } else if (cz >= 0 && cz < p.nz) {
                acc += weights[k + r] * src[base + long(cz) * plane];
            }
        }
    } else if (p.axis == 1) {
        long base = (b * p.nz + iz) * plane + ix;
        for (int k = -r; k <= r; ++k) {
            int cy = iy + k;
            if (p.replicate_pad) {
                cy = cy < 0 ? 0 : (cy >= p.ny ? p.ny - 1 : cy);
                acc += weights[k + r] * src[base + long(cy) * p.nx];
            } else if (cy >= 0 && cy < p.ny) {
                acc += weights[k + r] * src[base + long(cy) * p.nx];
            }
        }
    } else {
        long base = ((b * p.nz + iz) * p.ny + iy) * p.nx;
        for (int k = -r; k <= r; ++k) {
            int cx = ix + k;
            if (p.replicate_pad) {
                cx = cx < 0 ? 0 : (cx >= p.nx ? p.nx - 1 : cx);
                acc += weights[k + r] * src[base + cx];
            } else if (cx >= 0 && cx < p.nx) {
                acc += weights[k + r] * src[base + cx];
            }
        }
    }
    dst[tid] = acc;
}

struct BatchGridParams {
    int batch;
    int channels;
    int z_max;
    int y_max;
    int x_max;
    int w_stride;
    int axis;
    int point;
    float param0;
    float param1;
    int iteration;
    int n_blocks_per_b;
};

kernel void conv1d_batch_3d_cf_kern(
    const device float* src [[buffer(0)]],
    const device float* weights_2d [[buffer(1)]],
    const device int* radii [[buffer(2)]],
    const device int* dims [[buffer(3)]],
    device float* dst [[buffer(4)]],
    constant BatchGridParams& p [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    long plane = long(p.y_max) * long(p.x_max);
    long vol = long(p.z_max) * plane;
    long bc = long(p.batch) * long(p.channels);
    long total = bc * vol;
    if (long(tid) >= total) return;

    long rem = long(tid);
    int ix = int(rem % p.x_max);
    rem /= p.x_max;
    int iy = int(rem % p.y_max);
    rem /= p.y_max;
    int iz = int(rem % p.z_max);
    long bc_idx = rem / p.z_max;
    long b = bc_idx / p.channels;

    int nz_b = dims[3 * b];
    int ny_b = dims[3 * b + 1];
    int nx_b = dims[3 * b + 2];
    if (iz >= nz_b || iy >= ny_b || ix >= nx_b) {
        dst[tid] = 0.0f;
        return;
    }

    int r = radii[b];
    if (r <= 0) {
        dst[tid] = src[tid];
        return;
    }
    const device float* w = weights_2d + b * long(p.w_stride);
    float acc = 0.0f;
    if (p.axis == 0) {
        long base = bc_idx * vol + long(iy) * p.x_max + ix;
        for (int k = -r; k <= r; ++k) {
            int cz = iz + k;
            cz = cz < 0 ? 0 : (cz >= nz_b ? nz_b - 1 : cz);
            acc += w[k + r] * src[base + long(cz) * plane];
        }
    } else if (p.axis == 1) {
        long base = (bc_idx * p.z_max + iz) * plane + ix;
        for (int k = -r; k <= r; ++k) {
            int cy = iy + k;
            cy = cy < 0 ? 0 : (cy >= ny_b ? ny_b - 1 : cy);
            acc += w[k + r] * src[base + long(cy) * p.x_max];
        }
    } else {
        long base = ((bc_idx * p.z_max + iz) * p.y_max + iy) * p.x_max;
        for (int k = -r; k <= r; ++k) {
            int cx = ix + k;
            cx = cx < 0 ? 0 : (cx >= nx_b ? nx_b - 1 : cx);
            acc += w[k + r] * src[base + cx];
        }
    }
    dst[tid] = acc;
}

kernel void direct_binary_contour_batch_kern(
    const device float* mask [[buffer(0)]],
    const device int* dims [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant BatchGridParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    long plane = long(p.y_max) * long(p.x_max);
    long vol = long(p.z_max) * plane;
    long total = long(p.batch) * vol;
    if (long(tid) >= total) return;

    long rem = long(tid);
    int ix = int(rem % p.x_max);
    rem /= p.x_max;
    int iy = int(rem % p.y_max);
    rem /= p.y_max;
    int iz = int(rem % p.z_max);
    long b = rem / p.z_max;

    int nz_b = dims[3 * b];
    int ny_b = dims[3 * b + 1];
    int nx_b = dims[3 * b + 2];
    if (iz >= nz_b || iy >= ny_b || ix >= nx_b || !(mask[tid] > 0.0f)) {
        out[tid] = 0.0f;
        return;
    }

    const device float* m_vol = mask + b * vol;
    int zlo = max(0, iz - 1), zhi = min(nz_b - 1, iz + 1);
    int ylo = max(0, iy - 1), yhi = min(ny_b - 1, iy + 1);
    int xlo = max(0, ix - 1), xhi = min(nx_b - 1, ix + 1);
    for (int cz = zlo; cz <= zhi; ++cz) {
        for (int cy = ylo; cy <= yhi; ++cy) {
            long row_off = long(cz) * plane + long(cy) * p.x_max;
            for (int cx = xlo; cx <= xhi; ++cx) {
                if (!(m_vol[row_off + cx] > 0.0f)) {
                    out[tid] = 1.0f;
                    return;
                }
            }
        }
    }
    out[tid] = 0.0f;
}

[[max_total_threads_per_threadgroup(256)]]
kernel void direct_invert_res_batch_kern(
    const device float* field [[buffer(0)]],
    const device float* v [[buffer(1)]],
    const device float* m_vox_batch [[buffer(2)]],
    const device int* dims [[buffer(3)]],
    const device float* state_batch [[buffer(4)]],
    device float* err_out [[buffer(5)]],
    device float* snorm_out [[buffer(6)]],
    device float* block_stats [[buffer(7)]],
    constant BatchGridParams& p [[buffer(8)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]
) {
    long b = long(gid) / long(p.n_blocks_per_b);
    long local_blk = long(gid) % long(p.n_blocks_per_b);
    if (b >= long(p.batch)) return;
    if (p.iteration > 0 && state_batch[3 * b + 2] < 0.5f) return;

    threadgroup float s_max[256];
    threadgroup float s_sum[256];

    long plane = long(p.y_max) * long(p.x_max);
    long vol = long(p.z_max) * plane;
    long vox_idx = local_blk * 256 + long(lid);
    int nz_b = dims[3 * b];
    int ny_b = dims[3 * b + 1];
    int nx_b = dims[3 * b + 2];

    float local_max = 0.0f;
    float local_sum = 0.0f;
    if (vox_idx < vol) {
        int ix = int(vox_idx % p.x_max);
        long t1 = vox_idx / p.x_max;
        int iy = int(t1 % p.y_max);
        int iz = int(t1 / p.y_max);
        if (iz < nz_b && iy < ny_b && ix < nx_b) {
            long b3 = b * 3 * vol;
            long b1 = b * vol;
            const device float* fld_b = field + b3;
            const device float* v_b = v + b3;
            device float* err_b = err_out + b3;
            device float* sn_b = snorm_out + b1;
            const device float* mv = m_vox_batch + 12 * b;

            float vx = v_b[vox_idx];
            float vy = v_b[vol + vox_idx];
            float vz = v_b[2 * vol + vox_idx];
            if (vx == 0.0f && vy == 0.0f && vz == 0.0f &&
                fld_b[vox_idx] == 0.0f && fld_b[vol + vox_idx] == 0.0f && fld_b[2 * vol + vox_idx] == 0.0f) {
                sn_b[vox_idx] = 0.0f;
            } else {
                float gx = float(ix) + mv[0] * vx + mv[1] * vy + mv[2] * vz;
                float gy = float(iy) + mv[3] * vx + mv[4] * vy + mv[5] * vz;
                float gz = float(iz) + mv[6] * vx + mv[7] * vy + mv[8] * vz;
                float fx_v = 0.0f, fy_v = 0.0f, fz_v = 0.0f;
                sample_border_3ch_strided_msl(
                    fld_b, gx, gy, gz, nz_b, ny_b, nx_b, vol, plane, p.x_max, fx_v, fy_v, fz_v);
                float ex = vx + fx_v;
                float ey = vy + fy_v;
                float ez = vz + fz_v;
                err_b[vox_idx] = ex;
                err_b[vol + vox_idx] = ey;
                err_b[2 * vol + vox_idx] = ez;
                float dx = ex * mv[9], dy = ey * mv[10], dz = ez * mv[11];
                float sn = sqrt(dx * dx + dy * dy + dz * dz);
                sn_b[vox_idx] = sn;
                local_max = sn;
                local_sum = sn;
            }
        }
    }

    s_max[lid] = local_max;
    s_sum[lid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            float a = s_max[lid], bb = s_max[lid + s];
            s_max[lid] = (isnan(bb) || bb > a) ? bb : a;
            s_sum[lid] += s_sum[lid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) {
        long out_off = (b * long(p.n_blocks_per_b) + local_blk) * 2;
        block_stats[out_off] = s_max[0];
        block_stats[out_off + 1] = s_sum[0];
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void direct_invert_reduce_batch_kern(
    const device float* block_stats [[buffer(0)]],
    const device float* mean_denoms [[buffer(1)]],
    device float* state_batch [[buffer(2)]],
    const device int* dims [[buffer(3)]],
    constant BatchGridParams& p [[buffer(4)]],
    uint b [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]
) {
    if (int(b) >= p.batch) return;
    if (dims[3 * b] <= 0 || dims[3 * b + 1] <= 0 || dims[3 * b + 2] <= 0) {
        if (lid == 0u) {
            state_batch[3 * b + 0] = 0.0f;
            state_batch[3 * b + 1] = 0.0f;
            state_batch[3 * b + 2] = 0.0f;
        }
        return;
    }
    if (p.iteration > 0 && state_batch[3 * b + 2] < 0.5f) {
        if (lid == 0u) {
            state_batch[3 * b + 1] = 0.0f;
            state_batch[3 * b + 2] = 0.0f;
        }
        return;
    }
    threadgroup float s_max[256];
    threadgroup float s_sum[256];
    float lmax = 0.0f, lsum = 0.0f;
    long base = long(b) * long(p.n_blocks_per_b) * 2;
    for (int k = int(lid); k < p.n_blocks_per_b; k += 256) {
        float bm = block_stats[base + 2 * k];
        float bs = block_stats[base + 2 * k + 1];
        lmax = (isnan(bm) || bm > lmax) ? bm : lmax;
        lsum += bs;
    }
    s_max[lid] = lmax;
    s_sum[lid] = lsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            float a = s_max[lid], bb = s_max[lid + s];
            s_max[lid] = (isnan(bb) || bb > a) ? bb : a;
            s_sum[lid] += s_sum[lid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) {
        float max_err = s_max[0];
        float mean_err = s_sum[0] / mean_denoms[b];
        state_batch[3 * b + 0] = max_err;
        state_batch[3 * b + 1] = 1.0f;
        state_batch[3 * b + 2] = (max_err <= p.param0 || mean_err <= p.param1) ? 0.0f : 1.0f;
    }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void direct_invert_pack_active_kern(
    const device float* state_batch [[buffer(0)]],
    device int* upd_items [[buffer(1)]],
    device int* act_items [[buffer(2)]],
    device int* counts [[buffer(3)]],
    device uint* indirect_args [[buffer(4)]],
    constant BatchGridParams& p [[buffer(5)]],
    uint lid [[thread_position_in_threadgroup]]
) {
    if (lid != 0u) return;
    uint nb = uint(p.n_blocks_per_b);
    if (p.iteration == 0) {
        int n_upd = 0;
        int n_act = 0;
        for (int b = 0; b < p.batch; ++b) {
            if (state_batch[3 * b + 1] > 0.5f) {
                upd_items[n_upd++] = b;
            }
            if (state_batch[3 * b + 2] > 0.5f) {
                act_items[n_act++] = b;
            }
        }
        counts[0] = n_upd;
        counts[1] = n_act;
        indirect_args[0] = uint(n_upd) * nb;
        indirect_args[1] = 1u;
        indirect_args[2] = 1u;
        indirect_args[3] = uint(n_act) * nb;
        indirect_args[4] = 1u;
        indirect_args[5] = 1u;
        indirect_args[6] = uint(n_act);
        indirect_args[7] = 1u;
        indirect_args[8] = 1u;
        return;
    }

    int n_cur = counts[1];
    if (n_cur <= 0) {
        counts[0] = 0;
        counts[1] = 0;
        indirect_args[0] = 0u;
        indirect_args[1] = 1u;
        indirect_args[2] = 1u;
        indirect_args[3] = 0u;
        indirect_args[4] = 1u;
        indirect_args[5] = 1u;
        indirect_args[6] = 0u;
        indirect_args[7] = 1u;
        indirect_args[8] = 1u;
        return;
    }

    int n_next = 0;
    for (int k = 0; k < n_cur; ++k) {
        int b = act_items[k];
        upd_items[k] = b;
        if (state_batch[3 * b + 2] > 0.5f) {
            act_items[n_next++] = b;
        }
    }
    counts[0] = n_cur;
    counts[1] = n_next;
    indirect_args[0] = uint(n_cur) * nb;
    indirect_args[1] = 1u;
    indirect_args[2] = 1u;
    indirect_args[3] = uint(n_next) * nb;
    indirect_args[4] = 1u;
    indirect_args[5] = 1u;
    indirect_args[6] = uint(n_next);
    indirect_args[7] = 1u;
    indirect_args[8] = 1u;
}

[[max_total_threads_per_threadgroup(256)]]
kernel void direct_invert_res_indirect_kern(
    const device float* field [[buffer(0)]],
    const device float* v [[buffer(1)]],
    const device float* m_vox_batch [[buffer(2)]],
    const device int* dims [[buffer(3)]],
    const device int* act_items [[buffer(4)]],
    device float* err_out [[buffer(5)]],
    device float* snorm_out [[buffer(6)]],
    device float* block_stats [[buffer(7)]],
    constant BatchGridParams& p [[buffer(8)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]
) {
    long slot = long(gid) / long(p.n_blocks_per_b);
    long local_blk = long(gid) % long(p.n_blocks_per_b);
    long b = long(act_items[slot]);

    threadgroup float s_max[256];
    threadgroup float s_sum[256];

    long plane = long(p.y_max) * long(p.x_max);
    long vol = long(p.z_max) * plane;
    long vox_idx = local_blk * 256 + long(lid);
    int nz_b = dims[3 * b];
    int ny_b = dims[3 * b + 1];
    int nx_b = dims[3 * b + 2];

    float local_max = 0.0f;
    float local_sum = 0.0f;
    if (vox_idx < vol) {
        int ix = int(vox_idx % p.x_max);
        long t1 = vox_idx / p.x_max;
        int iy = int(t1 % p.y_max);
        int iz = int(t1 / p.y_max);
        if (iz < nz_b && iy < ny_b && ix < nx_b) {
            long b3 = b * 3 * vol;
            long b1 = b * vol;
            const device float* fld_b = field + b3;
            const device float* v_b = v + b3;
            device float* err_b = err_out + b3;
            device float* sn_b = snorm_out + b1;
            const device float* mv = m_vox_batch + 12 * b;

            float vx = v_b[vox_idx];
            float vy = v_b[vol + vox_idx];
            float vz = v_b[2 * vol + vox_idx];
            if (vx == 0.0f && vy == 0.0f && vz == 0.0f &&
                fld_b[vox_idx] == 0.0f && fld_b[vol + vox_idx] == 0.0f && fld_b[2 * vol + vox_idx] == 0.0f) {
                sn_b[vox_idx] = 0.0f;
            } else {
                float gx = float(ix) + mv[0] * vx + mv[1] * vy + mv[2] * vz;
                float gy = float(iy) + mv[3] * vx + mv[4] * vy + mv[5] * vz;
                float gz = float(iz) + mv[6] * vx + mv[7] * vy + mv[8] * vz;
                float fx_v = 0.0f, fy_v = 0.0f, fz_v = 0.0f;
                sample_border_3ch_strided_msl(
                    fld_b, gx, gy, gz, nz_b, ny_b, nx_b, vol, plane, p.x_max, fx_v, fy_v, fz_v);
                float ex = vx + fx_v;
                float ey = vy + fy_v;
                float ez = vz + fz_v;
                err_b[vox_idx] = ex;
                err_b[vol + vox_idx] = ey;
                err_b[2 * vol + vox_idx] = ez;
                float dx = ex * mv[9], dy = ey * mv[10], dz = ez * mv[11];
                float sn = sqrt(dx * dx + dy * dy + dz * dz);
                sn_b[vox_idx] = sn;
                local_max = sn;
                local_sum = sn;
            }
        }
    }

    s_max[lid] = local_max;
    s_sum[lid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            float a = s_max[lid], bb = s_max[lid + s];
            s_max[lid] = (isnan(bb) || bb > a) ? bb : a;
            s_sum[lid] += s_sum[lid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) {
        long out_off = (b * long(p.n_blocks_per_b) + local_blk) * 2;
        block_stats[out_off] = s_max[0];
        block_stats[out_off + 1] = s_sum[0];
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void direct_invert_reduce_indirect_kern(
    const device float* block_stats [[buffer(0)]],
    const device float* mean_denoms [[buffer(1)]],
    device float* state_batch [[buffer(2)]],
    const device int* act_items [[buffer(3)]],
    constant BatchGridParams& p [[buffer(4)]],
    uint slot [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]
) {
    long b = long(act_items[slot]);
    threadgroup float s_max[256];
    threadgroup float s_sum[256];
    float lmax = 0.0f, lsum = 0.0f;
    long base = b * long(p.n_blocks_per_b) * 2;
    for (int k = int(lid); k < p.n_blocks_per_b; k += 256) {
        float bm = block_stats[base + 2 * k];
        float bs = block_stats[base + 2 * k + 1];
        lmax = (isnan(bm) || bm > lmax) ? bm : lmax;
        lsum += bs;
    }
    s_max[lid] = lmax;
    s_sum[lid] = lsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            float a = s_max[lid], bb = s_max[lid + s];
            s_max[lid] = (isnan(bb) || bb > a) ? bb : a;
            s_sum[lid] += s_sum[lid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) {
        float max_err = s_max[0];
        float mean_err = s_sum[0] / mean_denoms[b];
        state_batch[3 * b + 0] = max_err;
        state_batch[3 * b + 1] = 1.0f;
        state_batch[3 * b + 2] = (max_err <= p.param0 || mean_err <= p.param1) ? 0.0f : 1.0f;
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void direct_invert_upd_indirect_kern(
    device float* v [[buffer(0)]],
    const device float* err [[buffer(1)]],
    const device float* snorm [[buffer(2)]],
    const device int* dims [[buffer(3)]],
    const device float* state_batch [[buffer(4)]],
    const device int* upd_items [[buffer(5)]],
    constant BatchGridParams& p [[buffer(6)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]
) {
    long plane = long(p.y_max) * long(p.x_max);
    long vol = long(p.z_max) * plane;
    long slot = long(gid) / long(p.n_blocks_per_b);
    long local_blk = long(gid) % long(p.n_blocks_per_b);
    long idx = local_blk * 256 + long(lid);
    if (idx >= vol) return;

    long b = long(upd_items[slot]);
    int ix = int(idx % p.x_max);
    long t1 = idx / p.x_max;
    int iy = int(t1 % p.y_max);
    int iz = int(t1 / p.y_max);

    int nz_b = dims[3 * b], ny_b = dims[3 * b + 1], nx_b = dims[3 * b + 2];
    device float* v_b = v + b * 3 * vol;
    if (iz >= nz_b || iy >= ny_b || ix >= nx_b ||
        iz == 0 || iz == nz_b - 1 || iy == 0 || iy == ny_b - 1 || ix == 0 || ix == nx_b - 1) {
        v_b[idx] = 0.0f;
        v_b[vol + idx] = 0.0f;
        v_b[2 * vol + idx] = 0.0f;
        return;
    }
    float sn = snorm[b * vol + idx];
    if (sn == 0.0f) return;
    float eps = p.param0;
    float clip_th = eps * state_batch[3 * b];
    float denom = sn < 1e-10f ? 1e-10f : sn;
    float factor = eps * ((sn > clip_th) ? (clip_th / denom) : 1.0f);
    const device float* err_b = err + b * 3 * vol;
    v_b[idx] -= factor * err_b[idx];
    v_b[vol + idx] -= factor * err_b[vol + idx];
    v_b[2 * vol + idx] -= factor * err_b[2 * vol + idx];
}

kernel void direct_advect_batch_kern(
    device float* inv_field [[buffer(0)]],
    const device float* inv_inc [[buffer(1)]],
    const device float* white_prob [[buffer(2)]],
    const device float* white_contour [[buffer(3)]],
    const device float* gray_mask [[buffer(4)]],
    const device float* active [[buffer(5)]],
    const device float* m_vox_batch [[buffer(6)]],
    const device int* dims [[buffer(7)]],
    device float* integrated [[buffer(8)]],
    device float* velocity [[buffer(9)]],
    device float* thickness [[buffer(10)]],
    device float* hit [[buffer(11)]],
    device float* total_out [[buffer(12)]],
    device float* warped_white_out [[buffer(13)]],
    constant BatchGridParams& p [[buffer(14)]],
    uint tid [[thread_position_in_grid]]
) {
    long plane = long(p.y_max) * long(p.x_max);
    long vol = long(p.z_max) * plane;
    long tot = long(p.batch) * vol;
    if (long(tid) >= tot) return;

    long b = long(tid) / vol;
    long idx = long(tid) % vol;
    int ix = int(idx % p.x_max);
    long t1 = idx / p.x_max;
    int iy = int(t1 % p.y_max);
    int iz = int(t1 / p.y_max);

    int nz_b = dims[3 * b], ny_b = dims[3 * b + 1], nx_b = dims[3 * b + 2];
    if (iz >= nz_b || iy >= ny_b || ix >= nx_b) return;

    long b3 = b * 3 * vol;
    long b1 = b * vol;
    device float* inv_f = inv_field + b3;
    const device float* inc = inv_inc + b3;
    device float* integ = integrated + b3;
    device float* vel = velocity + b3;
    const device float* wp = white_prob + b1;
    const device float* wc = white_contour + b1;
    const device float* gm_p = gray_mask + b1;
    const device float* act_p = active + b1;
    device float* th = thickness + b1;
    device float* hit_p = hit + b1;
    device float* tot_p = total_out + b1;
    device float* ww_p = warped_white_out + b1;
    const device float* mv = m_vox_batch + 12 * b;

    float act = act_p[idx];
    float ivx = inv_f[idx], ivy = inv_f[vol + idx], ivz = inv_f[2 * vol + idx];
    if (act == 0.0f && ivx == 0.0f && ivy == 0.0f && ivz == 0.0f &&
        inc[idx] == 0.0f && inc[vol + idx] == 0.0f && inc[2 * vol + idx] == 0.0f) {
        ww_p[idx] = wp[idx];
        if (p.point == 0) {
            hit_p[idx] = 0.0f;
            th[idx] = 0.0f;
            tot_p[idx] = 0.0f;
            integ[idx] = 0.0f; integ[vol + idx] = 0.0f; integ[2 * vol + idx] = 0.0f;
            vel[idx] = 0.0f; vel[vol + idx] = 0.0f; vel[2 * vol + idx] = 0.0f;
        }
        return;
    }

    float fix = float(ix), fiy = float(iy), fiz = float(iz);
    float cgx = fix + mv[0] * ivx + mv[1] * ivy + mv[2] * ivz;
    float cgy = fiy + mv[3] * ivx + mv[4] * ivy + mv[5] * ivz;
    float cgz = fiz + mv[6] * ivx + mv[7] * ivy + mv[8] * ivz;
    float sdx = 0.0f, sdy = 0.0f, sdz = 0.0f;
    sample_border_3ch_strided_msl(inc, cgx, cgy, cgz, nz_b, ny_b, nx_b, vol, plane, p.x_max, sdx, sdy, sdz);

    float nvx = ivx + sdx, nvy = ivy + sdy, nvz = ivz + sdz;
    float igx = fix + mv[0] * nvx + mv[1] * nvy + mv[2] * nvz;
    float igy = fiy + mv[3] * nvx + mv[4] * nvy + mv[5] * nvz;
    float igz = fiz + mv[6] * nvx + mv[7] * nvy + mv[8] * nvz;
    ww_p[idx] = sample_border_1ch_strided_msl(wp, igx, igy, igz, nz_b, ny_b, nx_b, plane, p.x_max);

    if (p.point == 0) {
        float ux = integ[idx], uy = integ[vol + idx], uz = integ[2 * vol + idx];
        float norm = sqrt(ux * ux + uy * uy + uz * uz);
        float wcv = wc[idx];
        float thv = norm * wcv;
        hit_p[idx] = wcv;
        th[idx] = thv;
        tot_p[idx] = thv;
        integ[idx] = 0.0f; integ[vol + idx] = 0.0f; integ[2 * vol + idx] = 0.0f;
        vel[idx] *= act; vel[vol + idx] *= act; vel[2 * vol + idx] *= act;
    } else {
        float gm = gm_p[idx];
        if (gm != 0.0f) {
            float wc_s = 0.0f, th_s = 0.0f;
            sample_zeros_2ch_strided_msl(wc, th, igx, igy, igz, nz_b, ny_b, nx_b, plane, p.x_max, wc_s, th_s);
            hit_p[idx] += wc_s * gm;
            tot_p[idx] += th_s * gm;
        }
        integ[idx] *= act; integ[vol + idx] *= act; integ[2 * vol + idx] *= act;
    }
    inv_f[idx] = nvx * act;
    inv_f[vol + idx] = nvy * act;
    inv_f[2 * vol + idx] = nvz * act;
}

[[max_total_threads_per_threadgroup(256)]]
kernel void direct_grad_force_batch_kern(
    const device float* smoothed_white [[buffer(0)]],
    const device float* warped_white [[buffer(1)]],
    const device float* gray_prob [[buffer(2)]],
    const device float* gray_mask [[buffer(3)]],
    const device float* m_vox_batch [[buffer(4)]],
    const device int* dims [[buffer(5)]],
    device float* fwd_inc [[buffer(6)]],
    device float* energy_blocks [[buffer(7)]],
    constant BatchGridParams& p [[buffer(8)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]
) {
    long b = long(gid) / long(p.n_blocks_per_b);
    long local_blk = long(gid) % long(p.n_blocks_per_b);
    if (b >= long(p.batch)) return;

    threadgroup float s_sum[256];
    long plane = long(p.y_max) * long(p.x_max);
    long vol = long(p.z_max) * plane;
    long idx = local_blk * 256 + long(lid);
    int nz_b = dims[3 * b], ny_b = dims[3 * b + 1], nx_b = dims[3 * b + 2];

    float local_e = 0.0f;
    if (idx < vol) {
        int ix = int(idx % p.x_max);
        long t1 = idx / p.x_max;
        int iy = int(t1 % p.y_max);
        int iz = int(t1 / p.y_max);
        if (iz < nz_b && iy < ny_b && ix < nx_b) {
            long b1 = b * vol;
            long b3 = b * 3 * vol;
            const device float* sw = smoothed_white + b1;
            const device float* ww = warped_white + b1;
            const device float* gp_p = gray_prob + b1;
            const device float* gm_p = gray_mask + b1;
            device float* fwd = fwd_inc + b3;
            const device float* mv = m_vox_batch + 12 * b;

            float gm = gm_p[idx];
            float gp = gp_p[idx];
            float delta = ww[idx] - gp;
            if (gm != 0.0f) {
                local_e = abs(delta) * gm;
                float gx = 0.0f, gy = 0.0f, gz = 0.0f;
                if (nx_b > 1) {
                    if (ix == 0) gx = (sw[idx + 1] - sw[idx]) * mv[9];
                    else if (ix == nx_b - 1) gx = (sw[idx] - sw[idx - 1]) * mv[9];
                    else gx = (sw[idx + 1] - sw[idx - 1]) * (0.5f * mv[9]);
                }
                if (ny_b > 1) {
                    if (iy == 0) gy = (sw[idx + p.x_max] - sw[idx]) * mv[10];
                    else if (iy == ny_b - 1) gy = (sw[idx] - sw[idx - p.x_max]) * mv[10];
                    else gy = (sw[idx + p.x_max] - sw[idx - p.x_max]) * (0.5f * mv[10]);
                }
                if (nz_b > 1) {
                    if (iz == 0) gz = (sw[idx + plane] - sw[idx]) * mv[11];
                    else if (iz == nz_b - 1) gz = (sw[idx] - sw[idx - plane]) * mv[11];
                    else gz = (sw[idx + plane] - sw[idx - plane]) * (0.5f * mv[11]);
                }
                float norm = sqrt(gx * gx + gy * gy + gz * gz);
                if (norm > 1e-3f) {
                    float inv_n = 1.0f / norm;
                    gx *= inv_n; gy *= inv_n; gz *= inv_n;
                } else {
                    gx = 0.0f; gy = 0.0f; gz = 0.0f;
                }
                float speed = -delta * gp * gm * p.param0;
                fwd[idx] += sanitize_nan_inf_msl(gx * speed);
                fwd[vol + idx] += sanitize_nan_inf_msl(gy * speed);
                fwd[2 * vol + idx] += sanitize_nan_inf_msl(gz * speed);
            }
        }
    }
    s_sum[lid] = local_e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) s_sum[lid] += s_sum[lid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) {
        energy_blocks[b * long(p.n_blocks_per_b) + local_blk] = s_sum[0];
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void direct_reduce_energy_batch_kern(
    const device float* energy_blocks [[buffer(0)]],
    device float* energy_batch [[buffer(1)]],
    constant BatchGridParams& p [[buffer(2)]],
    uint b [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]
) {
    if (int(b) >= p.batch) return;
    threadgroup float s_sum[256];
    float lsum = 0.0f;
    long base = long(b) * long(p.n_blocks_per_b);
    for (int k = int(lid); k < p.n_blocks_per_b; k += 256) {
        lsum += energy_blocks[base + k];
    }
    s_sum[lid] = lsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) s_sum[lid] += s_sum[lid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) energy_batch[b] += s_sum[0];
}

kernel void direct_post_update_batch_kern(
    const device float* smooth_hit [[buffer(0)]],
    const device float* smooth_total [[buffer(1)]],
    const device float* gray_mask [[buffer(2)]],
    const device float* fwd_inc [[buffer(3)]],
    const device int* dims [[buffer(4)]],
    device float* thickness [[buffer(5)]],
    device float* velocity [[buffer(6)]],
    constant BatchGridParams& p [[buffer(7)]],
    uint tid [[thread_position_in_grid]]
) {
    long plane = long(p.y_max) * long(p.x_max);
    long vol = long(p.z_max) * plane;
    long tot = long(p.batch) * vol;
    if (long(tid) >= tot) return;

    long b = long(tid) / vol;
    long idx = long(tid) % vol;
    int ix = int(idx % p.x_max);
    long t1 = idx / p.x_max;
    int iy = int(t1 % p.y_max);
    int iz = int(t1 / p.y_max);

    int nz_b = dims[3 * b], ny_b = dims[3 * b + 1], nx_b = dims[3 * b + 2];
    long b3 = b * 3 * vol;
    long b1 = b * vol;
    if (iz >= nz_b || iy >= ny_b || ix >= nx_b) {
        thickness[b1 + idx] = 0.0f;
        velocity[b3 + idx] = 0.0f;
        velocity[b3 + vol + idx] = 0.0f;
        velocity[b3 + 2 * vol + idx] = 0.0f;
        return;
    }

    float sh = smooth_hit[b * long(p.w_stride) + idx];
    float st = smooth_total[b * long(p.axis) + idx];
    float gm = gray_mask[b1 + idx];
    float est = 0.0f;
    if (sh > 0.001f) {
        float ratio = st / max(sh, 0.001f);
        est = max(ratio, 0.0f) * gm;
    }
    thickness[b1 + idx] = est;

    float vx = velocity[b3 + idx] + fwd_inc[b3 + idx];
    float vy = velocity[b3 + vol + idx] + fwd_inc[b3 + vol + idx];
    float vz = velocity[b3 + 2 * vol + idx] + fwd_inc[b3 + 2 * vol + idx];
    float prior = p.param0;
    if (prior > 0.0f && gm > 0.0f) {
        float frac = min(prior / max(est, 1e-6f), 1.0f);
        float sc = frac * frac;
        vx *= sc; vy *= sc; vz *= sc;
    }
    velocity[b3 + idx] = vx;
    velocity[b3 + vol + idx] = vy;
    velocity[b3 + 2 * vol + idx] = vz;
}

kernel void direct_zero_boundary_batch_kern(
    device float* field [[buffer(0)]],
    const device int* dims [[buffer(1)]],
    constant BatchGridParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    long plane = long(p.y_max) * long(p.x_max);
    long vol = long(p.z_max) * plane;
    long bc = long(p.batch) * long(p.channels);
    long tot = bc * vol;
    if (long(tid) >= tot) return;

    long bc_idx = long(tid) / vol;
    long b = bc_idx / p.channels;
    long idx = long(tid) % vol;
    int ix = int(idx % p.x_max);
    long t1 = idx / p.x_max;
    int iy = int(t1 % p.y_max);
    int iz = int(t1 / p.y_max);

    int nz_b = dims[3 * b], ny_b = dims[3 * b + 1], nx_b = dims[3 * b + 2];
    if (iz == 0 || iz >= nz_b - 1 || iy == 0 || iy >= ny_b - 1 || ix == 0 || ix >= nx_b - 1) {
        field[tid] = 0.0f;
    }
}
)MSL";

struct Conv1dParams {
    int bc;
    int nz;
    int ny;
    int nx;
    int radius;
    int axis;
    int replicate_pad;
};

struct BatchGridParams {
    int batch;
    int channels;
    int z_max;
    int y_max;
    int x_max;
    int w_stride;
    int axis;
    int point;
    float param0;
    float param1;
    int iteration;
    int n_blocks_per_b;
};

void launch_conv1d_mps(
    at::Tensor src, at::Tensor weights, at::Tensor dst,
    int64_t bc, int64_t nz, int64_t ny, int64_t nx, int64_t radius, int64_t axis, int replicate_pad) {
    const int64_t total = bc * nz * ny * nx;
    if (total <= 0) return;
    Conv1dParams p{
        static_cast<int>(bc), static_cast<int>(nz), static_cast<int>(ny), static_cast<int>(nx),
        static_cast<int>(radius), static_cast<int>(axis), replicate_pad};
    id<MTLComputePipelineState> pso = mps::get_pso("direct_batch_3d", kDirectBatchMSL, "conv1d_3d_cf_kern");
    at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
    at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
        @autoreleasepool {
            id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
            mps::set_tensor(enc, src, 0);
            mps::set_tensor(enc, weights, 1);
            mps::set_tensor(enc, dst, 2);
            mps::set_scalar(enc, p, 3);
            mps::dispatch_1d(enc, pso, static_cast<NSUInteger>(total), 256);
        }
    });
}

struct MpsDirectScratch {
    at::Tensor block_stats;
    at::Tensor state_batch;
    at::Tensor upd_items;
    at::Tensor act_items;
    at::Tensor counts;
    at::Tensor indirect_args;
    at::Tensor energy_blocks;

    void ensure_invert(const at::Tensor& ref, int64_t batch, int64_t n_blocks_per_b) {
        const auto f_opts = ref.options();
        const auto i_opts = ref.options().dtype(at::kInt);
        const int64_t need_bs = batch * n_blocks_per_b * 2;
        if (!block_stats.defined() || block_stats.numel() < need_bs) {
            block_stats = at::empty({need_bs}, f_opts);
        }
        const int64_t need_st = batch * 3;
        if (!state_batch.defined() || state_batch.numel() < need_st) {
            state_batch = at::empty({need_st}, f_opts);
        }
        if (!upd_items.defined() || upd_items.numel() < batch) {
            upd_items = at::empty({batch}, i_opts);
            act_items = at::empty({batch}, i_opts);
        }
        if (!counts.defined()) {
            counts = at::empty({2}, i_opts);
            indirect_args = at::empty({9}, i_opts);
        }
    }

    void ensure_energy(const at::Tensor& ref, int64_t batch, int64_t n_blocks_per_b) {
        const int64_t need_eb = batch * n_blocks_per_b;
        if (!energy_blocks.defined() || energy_blocks.numel() < need_eb) {
            energy_blocks = at::empty({need_eb}, ref.options());
        }
    }
};

MpsDirectScratch& get_mps_direct_scratch() {
    thread_local MpsDirectScratch scratch;
    return scratch;
}

}  // namespace

void conv1d_3d_cf_mps(
    at::Tensor src, at::Tensor weights, at::Tensor dst,
    int64_t bc, int64_t nz, int64_t ny, int64_t nx, int64_t radius, int64_t axis) {
    launch_conv1d_mps(src, weights, dst, bc, nz, ny, nx, radius, axis, 1);
}

void conv1d_zero_3d_cf_mps(
    at::Tensor src, at::Tensor weights, at::Tensor dst,
    int64_t bc, int64_t nz, int64_t ny, int64_t nx, int64_t radius, int64_t axis) {
    launch_conv1d_mps(src, weights, dst, bc, nz, ny, nx, radius, axis, 0);
}

void conv1d_batch_3d_cf_mps(
    at::Tensor src, at::Tensor weights_2d, at::Tensor radii, at::Tensor dims, at::Tensor dst,
    int64_t batch, int64_t channels, int64_t z_max, int64_t y_max, int64_t x_max, int64_t axis) {
    const int64_t total = batch * channels * z_max * y_max * x_max;
    if (total <= 0) return;
    BatchGridParams p{
        static_cast<int>(batch), static_cast<int>(channels),
        static_cast<int>(z_max), static_cast<int>(y_max), static_cast<int>(x_max),
        static_cast<int>(weights_2d.size(1)), static_cast<int>(axis), 0, 0.0f, 0.0f, 0, 0};
    id<MTLComputePipelineState> pso = mps::get_pso("direct_batch_3d", kDirectBatchMSL, "conv1d_batch_3d_cf_kern");
    at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
    at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
        @autoreleasepool {
            id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
            mps::set_tensor(enc, src, 0);
            mps::set_tensor(enc, weights_2d, 1);
            mps::set_tensor(enc, radii, 2);
            mps::set_tensor(enc, dims, 3);
            mps::set_tensor(enc, dst, 4);
            mps::set_scalar(enc, p, 5);
            mps::dispatch_1d(enc, pso, static_cast<NSUInteger>(total), 256);
        }
    });
}

void direct_binary_contour_batch_3d_mps(at::Tensor mask, at::Tensor dims, at::Tensor contour_out) {
    const int64_t batch = mask.size(0), z_max = mask.size(2), y_max = mask.size(3), x_max = mask.size(4);
    const int64_t total = batch * z_max * y_max * x_max;
    if (total <= 0) return;
    BatchGridParams p{
        static_cast<int>(batch), 1, static_cast<int>(z_max), static_cast<int>(y_max), static_cast<int>(x_max),
        0, 0, 0, 0.0f, 0.0f, 0, 0};
    id<MTLComputePipelineState> pso = mps::get_pso("direct_batch_3d", kDirectBatchMSL, "direct_binary_contour_batch_kern");
    at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
    at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
        @autoreleasepool {
            id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
            mps::set_tensor(enc, mask, 0);
            mps::set_tensor(enc, dims, 1);
            mps::set_tensor(enc, contour_out, 2);
            mps::set_scalar(enc, p, 3);
            mps::dispatch_1d(enc, pso, static_cast<NSUInteger>(total), 256);
        }
    });
}

void direct_invert_batch_3d_mps(
    at::Tensor field, at::Tensor v, at::Tensor m_vox_batch, at::Tensor dims,
    at::Tensor mean_denoms, at::Tensor err, at::Tensor snorm,
    int64_t iterations, double max_thresh, double mean_thresh) {
    const int64_t batch = field.size(0), z_max = field.size(2), y_max = field.size(3), x_max = field.size(4);
    const int64_t vol = z_max * y_max * x_max;
    if (batch <= 0 || vol <= 0 || iterations <= 0) return;
    const int64_t n_blocks_per_b = (vol + 255) / 256;

    MpsDirectScratch& ws = get_mps_direct_scratch();
    ws.ensure_invert(field, batch, n_blocks_per_b);

    id<MTLComputePipelineState> pso_res0 = mps::get_pso("direct_batch_3d", kDirectBatchMSL, "direct_invert_res_batch_kern");
    id<MTLComputePipelineState> pso_red0 = mps::get_pso("direct_batch_3d", kDirectBatchMSL, "direct_invert_reduce_batch_kern");
    id<MTLComputePipelineState> pso_pack = mps::get_pso("direct_batch_3d", kDirectBatchMSL, "direct_invert_pack_active_kern");
    id<MTLComputePipelineState> pso_res_ind = mps::get_pso("direct_batch_3d", kDirectBatchMSL, "direct_invert_res_indirect_kern");
    id<MTLComputePipelineState> pso_red_ind = mps::get_pso("direct_batch_3d", kDirectBatchMSL, "direct_invert_reduce_indirect_kern");
    id<MTLComputePipelineState> pso_upd_ind = mps::get_pso("direct_batch_3d", kDirectBatchMSL, "direct_invert_upd_indirect_kern");
    at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();

    at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
        @autoreleasepool {
            id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
            for (int64_t it = 0; it < iterations; ++it) {
                BatchGridParams pr{
                    static_cast<int>(batch), 3,
                    static_cast<int>(z_max), static_cast<int>(y_max), static_cast<int>(x_max),
                    0, 0, 0, static_cast<float>(max_thresh), static_cast<float>(mean_thresh),
                    static_cast<int>(it), static_cast<int>(n_blocks_per_b)};
                if (it == 0) {
                    mps::set_tensor(enc, field, 0);
                    mps::set_tensor(enc, v, 1);
                    mps::set_tensor(enc, m_vox_batch, 2);
                    mps::set_tensor(enc, dims, 3);
                    mps::set_tensor(enc, ws.state_batch, 4);
                    mps::set_tensor(enc, err, 5);
                    mps::set_tensor(enc, snorm, 6);
                    mps::set_tensor(enc, ws.block_stats, 7);
                    mps::set_scalar(enc, pr, 8);
                    mps::dispatch_groups_1d(enc, pso_res0, static_cast<NSUInteger>(batch * n_blocks_per_b), 256);

                    mps::set_tensor(enc, ws.block_stats, 0);
                    mps::set_tensor(enc, mean_denoms, 1);
                    mps::set_tensor(enc, ws.state_batch, 2);
                    mps::set_tensor(enc, dims, 3);
                    mps::set_scalar(enc, pr, 4);
                    mps::dispatch_groups_1d(enc, pso_red0, static_cast<NSUInteger>(batch), 256);
                } else {
                    mps::set_tensor(enc, field, 0);
                    mps::set_tensor(enc, v, 1);
                    mps::set_tensor(enc, m_vox_batch, 2);
                    mps::set_tensor(enc, dims, 3);
                    mps::set_tensor(enc, ws.act_items, 4);
                    mps::set_tensor(enc, err, 5);
                    mps::set_tensor(enc, snorm, 6);
                    mps::set_tensor(enc, ws.block_stats, 7);
                    mps::set_scalar(enc, pr, 8);
                    mps::dispatch_groups_indirect_1d(enc, pso_res_ind, ws.indirect_args, 12, 256);

                    mps::set_tensor(enc, ws.block_stats, 0);
                    mps::set_tensor(enc, mean_denoms, 1);
                    mps::set_tensor(enc, ws.state_batch, 2);
                    mps::set_tensor(enc, ws.act_items, 3);
                    mps::set_scalar(enc, pr, 4);
                    mps::dispatch_groups_indirect_1d(enc, pso_red_ind, ws.indirect_args, 24, 256);
                }

                mps::set_tensor(enc, ws.state_batch, 0);
                mps::set_tensor(enc, ws.upd_items, 1);
                mps::set_tensor(enc, ws.act_items, 2);
                mps::set_tensor(enc, ws.counts, 3);
                mps::set_tensor(enc, ws.indirect_args, 4);
                mps::set_scalar(enc, pr, 5);
                mps::dispatch_groups_1d(enc, pso_pack, 1, 32);

                BatchGridParams pu = pr;
                pu.param0 = (it == 0) ? 0.75f : 0.5f;
                mps::set_tensor(enc, v, 0);
                mps::set_tensor(enc, err, 1);
                mps::set_tensor(enc, snorm, 2);
                mps::set_tensor(enc, dims, 3);
                mps::set_tensor(enc, ws.state_batch, 4);
                mps::set_tensor(enc, ws.upd_items, 5);
                mps::set_scalar(enc, pu, 6);
                mps::dispatch_groups_indirect_1d(enc, pso_upd_ind, ws.indirect_args, 0, 256);
            }
        }
    });
}

void direct_advect_batch_3d_mps(
    at::Tensor inv_field, at::Tensor inv_inc, at::Tensor white_prob, at::Tensor white_contour,
    at::Tensor gray_mask, at::Tensor active, at::Tensor m_vox_batch, at::Tensor dims,
    at::Tensor integrated, at::Tensor velocity, at::Tensor thickness,
    at::Tensor hit, at::Tensor total, at::Tensor warped_white_out, int64_t point) {
    const int64_t batch = inv_field.size(0), z_max = inv_field.size(2), y_max = inv_field.size(3), x_max = inv_field.size(4);
    const int64_t tot = batch * z_max * y_max * x_max;
    if (tot <= 0) return;
    BatchGridParams p{
        static_cast<int>(batch), 3, static_cast<int>(z_max), static_cast<int>(y_max), static_cast<int>(x_max),
        0, 0, static_cast<int>(point), 0.0f, 0.0f, 0, 0};
    id<MTLComputePipelineState> pso = mps::get_pso("direct_batch_3d", kDirectBatchMSL, "direct_advect_batch_kern");
    at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
    at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
        @autoreleasepool {
            id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
            mps::set_tensor(enc, inv_field, 0);
            mps::set_tensor(enc, inv_inc, 1);
            mps::set_tensor(enc, white_prob, 2);
            mps::set_tensor(enc, white_contour, 3);
            mps::set_tensor(enc, gray_mask, 4);
            mps::set_tensor(enc, active, 5);
            mps::set_tensor(enc, m_vox_batch, 6);
            mps::set_tensor(enc, dims, 7);
            mps::set_tensor(enc, integrated, 8);
            mps::set_tensor(enc, velocity, 9);
            mps::set_tensor(enc, thickness, 10);
            mps::set_tensor(enc, hit, 11);
            mps::set_tensor(enc, total, 12);
            mps::set_tensor(enc, warped_white_out, 13);
            mps::set_scalar(enc, p, 14);
            mps::dispatch_1d(enc, pso, static_cast<NSUInteger>(tot), 256);
        }
    });
}

void direct_grad_force_batch_3d_mps(
    at::Tensor smoothed_white, at::Tensor warped_white, at::Tensor gray_prob, at::Tensor gray_mask,
    at::Tensor m_vox_batch, at::Tensor dims, at::Tensor fwd_inc, at::Tensor energy_batch,
    double grad_step) {
    const int64_t batch = warped_white.size(0), z_max = warped_white.size(2), y_max = warped_white.size(3), x_max = warped_white.size(4);
    const int64_t vol = z_max * y_max * x_max;
    if (batch <= 0 || vol <= 0) return;
    const int64_t n_blocks_per_b = (vol + 255) / 256;
    MpsDirectScratch& ws = get_mps_direct_scratch();
    ws.ensure_energy(warped_white, batch, n_blocks_per_b);
    BatchGridParams p{
        static_cast<int>(batch), 3, static_cast<int>(z_max), static_cast<int>(y_max), static_cast<int>(x_max),
        0, 0, 0, static_cast<float>(grad_step), 0.0f, 0, static_cast<int>(n_blocks_per_b)};
    id<MTLComputePipelineState> pso_gf = mps::get_pso("direct_batch_3d", kDirectBatchMSL, "direct_grad_force_batch_kern");
    id<MTLComputePipelineState> pso_re = mps::get_pso("direct_batch_3d", kDirectBatchMSL, "direct_reduce_energy_batch_kern");
    at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
    at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
        @autoreleasepool {
            id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
            mps::set_tensor(enc, smoothed_white, 0);
            mps::set_tensor(enc, warped_white, 1);
            mps::set_tensor(enc, gray_prob, 2);
            mps::set_tensor(enc, gray_mask, 3);
            mps::set_tensor(enc, m_vox_batch, 4);
            mps::set_tensor(enc, dims, 5);
            mps::set_tensor(enc, fwd_inc, 6);
            mps::set_tensor(enc, ws.energy_blocks, 7);
            mps::set_scalar(enc, p, 8);
            mps::dispatch_groups_1d(enc, pso_gf, static_cast<NSUInteger>(batch * n_blocks_per_b), 256);

            mps::set_tensor(enc, ws.energy_blocks, 0);
            mps::set_tensor(enc, energy_batch, 1);
            mps::set_scalar(enc, p, 2);
            mps::dispatch_groups_1d(enc, pso_re, static_cast<NSUInteger>(batch), 256);
        }
    });
}

void direct_post_update_batch_3d_mps(
    at::Tensor smooth_hit, at::Tensor smooth_total, at::Tensor gray_mask,
    at::Tensor fwd_inc, at::Tensor dims, at::Tensor thickness, at::Tensor velocity,
    double thickness_prior) {
    const int64_t batch = gray_mask.size(0), z_max = gray_mask.size(2), y_max = gray_mask.size(3), x_max = gray_mask.size(4);
    const int64_t tot = batch * z_max * y_max * x_max;
    if (tot <= 0) return;
    BatchGridParams p{
        static_cast<int>(batch), 1, static_cast<int>(z_max), static_cast<int>(y_max), static_cast<int>(x_max),
        static_cast<int>(smooth_hit.stride(0)), static_cast<int>(smooth_total.stride(0)),
        0, static_cast<float>(thickness_prior), 0.0f, 0, 0};
    id<MTLComputePipelineState> pso = mps::get_pso("direct_batch_3d", kDirectBatchMSL, "direct_post_update_batch_kern");
    at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
    at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
        @autoreleasepool {
            id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
            mps::set_tensor(enc, smooth_hit, 0);
            mps::set_tensor(enc, smooth_total, 1);
            mps::set_tensor(enc, gray_mask, 2);
            mps::set_tensor(enc, fwd_inc, 3);
            mps::set_tensor(enc, dims, 4);
            mps::set_tensor(enc, thickness, 5);
            mps::set_tensor(enc, velocity, 6);
            mps::set_scalar(enc, p, 7);
            mps::dispatch_1d(enc, pso, static_cast<NSUInteger>(tot), 256);
        }
    });
}

void direct_zero_boundary_batch_3d_mps(at::Tensor field, at::Tensor dims) {
    const int64_t batch = field.size(0), channels = field.size(1);
    const int64_t z_max = field.size(2), y_max = field.size(3), x_max = field.size(4);
    const int64_t tot = batch * channels * z_max * y_max * x_max;
    if (tot <= 0) return;
    BatchGridParams p{
        static_cast<int>(batch), static_cast<int>(channels),
        static_cast<int>(z_max), static_cast<int>(y_max), static_cast<int>(x_max),
        0, 0, 0, 0.0f, 0.0f, 0, 0};
    id<MTLComputePipelineState> pso = mps::get_pso("direct_batch_3d", kDirectBatchMSL, "direct_zero_boundary_batch_kern");
    at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
    at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
        @autoreleasepool {
            id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
            mps::set_tensor(enc, field, 0);
            mps::set_tensor(enc, dims, 1);
            mps::set_scalar(enc, p, 2);
            mps::dispatch_1d(enc, pso, static_cast<NSUInteger>(tot), 256);
        }
    });
}

}  // namespace antstorch

#endif  // ANTSTORCH_WITH_MPS
