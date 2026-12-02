// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 ArWen contributors
// Written from published papers; not bitwise to MOM6, CICE or any other ocean or sea-ice model.
// Conservative high-latitude zonal filter (a one-dimensional Shapiro-type smoother along rows):
//   Shapiro, R. (1970). Smoothing, filtering, and boundary effects. Rev. Geophys., 8, 359-387.
// Tracers are volume-weighted by the z* column thickness H + eta (the tracer step's own), so
// sum_i (H + eta) * area_t * phi is conserved to float64 rounding; velocities are smoothed
// along rows. Applied only on rows where alpha_row[j] > 0 (dx_t[j] < dx_ref); elsewhere identity.
#ifndef REAL_T
#define REAL_T double
#endif
typedef REAL_T real;

extern "C" __global__ void ocean_polar_filter_tracers(
    const real* __restrict__ T_in,
    const real* __restrict__ S_in,
    const real* __restrict__ H,
    const real* __restrict__ eta,
    const real* __restrict__ alpha_row,
    const real* __restrict__ mask_t,
    const real* __restrict__ mask_u,
    real* __restrict__ T_out,
    real* __restrict__ S_out,
    int nz,
    int ny,
    int nx,
    int j_offset,
    int j_end)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = j_offset + blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= nx || j >= j_end) return;

    int idx2 = j * nx + i;
    int stride = ny * nx;

    if (mask_t[idx2] <= (real)0.5) {
        for (int k = 0; k < nz; ++k) {
            T_out[k * stride + idx2] = (real)0.0;
            S_out[k * stride + idx2] = (real)0.0;
        }
        return;
    }

    real alpha = alpha_row[j];
    if (alpha <= (real)0.0) {
        for (int k = 0; k < nz; ++k) {
            int idx3 = k * stride + idx2;
            T_out[idx3] = T_in[idx3];
            S_out[idx3] = S_in[idx3];
        }
        return;
    }

    int im1 = (i == 0) ? (nx - 1) : (i - 1);
    int ip1 = (i + 1 == nx) ? 0 : (i + 1);
    int idx_w = j * nx + im1;
    int idx_e = j * nx + ip1;

    real m_ue = mask_u[idx2];
    real m_uw = mask_u[idx_w];

    real H_c = H[idx2] + eta[idx2];
    real H_e = H[idx_e] + eta[idx_e];
    real H_w = H[idx_w] + eta[idx_w];

    // Symmetric face depth fmin(H_i, H_{i+1}) guarantees exact conservation
    // sum_i H_i * phi_out[i] == sum_i H_i * phi_in[i] AND monotonicity for alpha <= 0.25.
    real c_e = (m_ue > (real)0.5) ? (alpha * fmin(H_c, H_e) / H_c) : (real)0.0;
    real c_w = (m_uw > (real)0.5) ? (alpha * fmin(H_c, H_w) / H_c) : (real)0.0;

    for (int k = 0; k < nz; ++k) {
        int base = k * stride;
        real Tc = T_in[base + idx2];
        real Te = T_in[base + idx_e];
        real Tw = T_in[base + idx_w];
        T_out[base + idx2] = Tc - c_e * (Tc - Te) + c_w * (Tw - Tc);

        real Sc = S_in[base + idx2];
        real Se = S_in[base + idx_e];
        real Sw = S_in[base + idx_w];
        S_out[base + idx2] = Sc - c_e * (Sc - Se) + c_w * (Sw - Sc);
    }
}

extern "C" __global__ void ocean_polar_filter_vel(
    const real* __restrict__ u_in,
    const real* __restrict__ v_in,
    const real* __restrict__ alpha_row,
    const real* __restrict__ mask_u,
    const real* __restrict__ mask_v,
    real* __restrict__ u_out,
    real* __restrict__ v_out,
    int nz,
    int ny,
    int nx,
    int j_offset,
    int j_end)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = j_offset + blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= nx || j >= j_end) return;

    int idx2 = j * nx + i;
    int stride = ny * nx;
    int im1 = (i == 0) ? (nx - 1) : (i - 1);
    int ip1 = (i + 1 == nx) ? 0 : (i + 1);
    int idx_w = j * nx + im1;
    int idx_e = j * nx + ip1;

    real alpha = alpha_row[j];
    real mu_c = mask_u[idx2];
    real mv_c = mask_v[idx2];

    if (alpha <= (real)0.0) {
        for (int k = 0; k < nz; ++k) {
            int idx3 = k * stride + idx2;
            u_out[idx3] = (mu_c > (real)0.5) ? u_in[idx3] : (real)0.0;
            v_out[idx3] = (mv_c > (real)0.5) ? v_in[idx3] : (real)0.0;
        }
        return;
    }

    real mu_e = (mu_c > (real)0.5 && mask_u[idx_e] > (real)0.5) ? alpha : (real)0.0;
    real mu_w = (mu_c > (real)0.5 && mask_u[idx_w] > (real)0.5) ? alpha : (real)0.0;
    real mv_e = (mv_c > (real)0.5 && mask_v[idx_e] > (real)0.5) ? alpha : (real)0.0;
    real mv_w = (mv_c > (real)0.5 && mask_v[idx_w] > (real)0.5) ? alpha : (real)0.0;

    for (int k = 0; k < nz; ++k) {
        int base = k * stride;
        if (mu_c > (real)0.5) {
            real uc = u_in[base + idx2];
            u_out[base + idx2] = uc - mu_e * (uc - u_in[base + idx_e]) + mu_w * (u_in[base + idx_w] - uc);
        } else {
            u_out[base + idx2] = (real)0.0;
        }
        if (mv_c > (real)0.5) {
            real vc = v_in[base + idx2];
            v_out[base + idx2] = vc - mv_e * (vc - v_in[base + idx_e]) + mv_w * (v_in[base + idx_w] - vc);
        } else {
            v_out[base + idx2] = (real)0.0;
        }
    }
}
