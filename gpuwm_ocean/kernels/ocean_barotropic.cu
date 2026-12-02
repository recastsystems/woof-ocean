// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 ArWen contributors
// Written from published papers; not bitwise to MOM6, CICE or any other ocean or sea-ice model.
// Split-explicit forward-backward barotropic step with a linear free surface, and the
// reconciliation of the baroclinic depth mean with the barotropic velocity.
//   Adcroft, A., et al. (2019). The GFDL Global Ocean and Sea Ice Model OM4.0.
//     J. Adv. Model. Earth Syst., 11, 3167-3211.

#ifndef REAL_T
#define REAL_T double
#endif
typedef REAL_T real;

__global__ void ocean_bt_step_eta(
    const real* __restrict__ eta_in,
    const real* __restrict__ ubt,
    const real* __restrict__ vbt,
    const real* __restrict__ dy_t,
    const real* __restrict__ dx_v,
    const real* __restrict__ face_u,
    const real* __restrict__ face_v,
    const real* __restrict__ area_t,
    const real* __restrict__ mask_t,
    const real* __restrict__ fw,
    real* __restrict__ eta_out,
    int ny,
    int nx,
    real dt_bt,
    real rho0,
    int j_offset,
    int j_end)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = j_offset + blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= nx || j >= j_end) return;

    int idx2 = j * nx + i;
    if (mask_t[idx2] <= (real)0.5) {
        eta_out[idx2] = (real)0.0;
        return;
    }
    // fw: the surface freshwater flux into the ocean (kg m-2 s-1: precipitation, melt and runoff
    // less evaporation and freezing). It is a volume flux, fw / rho0 m/s at the surface: an
    // evaporating sea falls and draws its water through its strait (the Red Sea's net inflow
    // through Bab-el-Mandeb), and the salt it leaves behind stays in the sea.

    int im1 = (i == 0) ? (nx - 1) : (i - 1);
    int idx_w = j * nx + im1;

    // face_u, face_v: the open share of each face's width (sub-grid straits; 1 elsewhere)
    real fx_e = ubt[idx2] * dy_t[j] * face_u[idx2];
    real fx_w = ubt[idx_w] * dy_t[j] * face_u[idx_w];
    real fy_n = vbt[idx2] * dx_v[j] * face_v[idx2];
    real fy_s = (real)0.0;
    if (j > 0) {
        fy_s = vbt[(j - 1) * nx + i] * dx_v[j - 1] * face_v[(j - 1) * nx + i];
    }

    real div_uv = ((fx_e - fx_w) + (fy_n - fy_s)) / area_t[idx2];
    eta_out[idx2] = eta_in[idx2] - dt_bt * div_uv + dt_bt * (fw[idx2] / rho0);
}

__global__ void ocean_bt_step_uv(
    const real* __restrict__ ubt_in,
    const real* __restrict__ vbt_in,
    const real* __restrict__ eta,
    const real* __restrict__ fu_bt,
    const real* __restrict__ fv_bt,
    const real* __restrict__ H,
    const real* __restrict__ dx_t,
    const real* __restrict__ dy_t,
    const real* __restrict__ f_cor,
    const real* __restrict__ mask_u,
    const real* __restrict__ mask_v,
    const real* __restrict__ face_u,
    const real* __restrict__ face_v,
    const real* __restrict__ strait_k_u,
    const real* __restrict__ strait_k_v,
    real* __restrict__ ubt_out,
    real* __restrict__ vbt_out,
    int ny,
    int nx,
    real dt_bt,
    real grav,
    real r_bt,
    int j_offset,
    int j_end)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = j_offset + blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= nx || j >= j_end) return;

    int idx2 = j * nx + i;
    int im1 = (i == 0) ? (nx - 1) : (i - 1);
    int ip1 = (i + 1 == nx) ? 0 : (i + 1);
    int jm1 = (j == 0) ? 0 : (j - 1);
    int jp1 = (j + 1 == ny) ? (ny - 1) : (j + 1);

    int idx_e = j * nx + ip1;
    int idx_w = j * nx + im1;
    int idx_n = jp1 * nx + i;
    int idx_s = jm1 * nx + i;
    int idx_se = jm1 * nx + ip1;
    int idx_nw = jp1 * nx + im1;

    real damp = (real)1.0 / ((real)1.0 + dt_bt * r_bt);

    if (mask_u[idx2] > (real)0.5) {
        real H_u = (real)0.5 * (H[idx2] + H[idx_e]);
        // the neighbours' velocities weighted by their open width: a strait narrower than its
        // face carries its velocity on that share of the face only, and its Coriolis force on
        // the full faces around it is that share of it (unweighted, a narrow face's fast current
        // drove its neighbours through Coriolis until the run blew up)
        real vbt_at_u = (real)0.25 * (face_v[idx2] * vbt_in[idx2] + face_v[idx_e] * vbt_in[idx_e]
                                    + face_v[idx_s] * vbt_in[idx_s] + face_v[idx_se] * vbt_in[idx_se]);
        real pgf_bt = -grav * H_u * (eta[idx_e] - eta[idx2]) / dx_t[j];
        real a_u = f_cor[j] * dt_bt;
        real ubt_rot = (ubt_in[idx2] + a_u * vbt_at_u) / ((real)1.0 + (real)0.5 * a_u * a_u);
        // the strait's losses on a face narrower than its width, implicit (strait_k_u, 1/m, set by
        // the model from the grid): the head lost where it opens out again (Borda-Carnot,
        // (1 - face)^2 / 2 over the face's length) and the friction along its length at its own
        // depth (cd_bot x length share / section depth); none on a face open across its width.
        // Without them the sea-level difference across a narrow face drove 10-15 m/s through it
        real kc_u = strait_k_u[idx2];
        real spd_u = fabs(ubt_in[idx2]) / H_u;
        ubt_out[idx2] = (ubt_rot + dt_bt * (pgf_bt + fu_bt[idx2])) * damp / ((real)1.0 + dt_bt * kc_u * spd_u);
    } else {
        ubt_out[idx2] = (real)0.0;
    }

    if (mask_v[idx2] > (real)0.5) {
        real H_v = (real)0.5 * (H[idx2] + H[idx_n]);
        real dy_v = (real)0.5 * (dy_t[j] + dy_t[jp1]);
        real f_v = (real)0.5 * (f_cor[j] + f_cor[jp1]);
        real ubt_at_v = (real)0.25 * (face_u[idx2] * ubt_in[idx2] + face_u[idx_w] * ubt_in[idx_w]
                                    + face_u[idx_n] * ubt_in[idx_n] + face_u[idx_nw] * ubt_in[idx_nw]);
        real pgf_bt = -grav * H_v * (eta[idx_n] - eta[idx2]) / dy_v;
        real a_v = f_v * dt_bt;
        real vbt_rot = (vbt_in[idx2] - a_v * ubt_at_v) / ((real)1.0 + (real)0.5 * a_v * a_v);
        real kc_v = strait_k_v[idx2];
        real spd_v = fabs(vbt_in[idx2]) / H_v;
        vbt_out[idx2] = (vbt_rot + dt_bt * (pgf_bt + fv_bt[idx2])) * damp / ((real)1.0 + dt_bt * kc_v * spd_v);
    } else {
        vbt_out[idx2] = (real)0.0;
    }
}

__global__ void ocean_bt_reconcile(
    const real* __restrict__ u_in,
    const real* __restrict__ v_in,
    const real* __restrict__ ubt,
    const real* __restrict__ vbt,
    const real* __restrict__ H,
    const real* __restrict__ dz_frac,
    const real* __restrict__ mask_u,
    const real* __restrict__ mask_v,
    const real* __restrict__ face_u,
    const real* __restrict__ face_v,
    const real* __restrict__ face_z_u,
    const real* __restrict__ face_z_v,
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
    int ip1 = (i + 1 == nx) ? 0 : (i + 1);
    int jp1 = (j + 1 == ny) ? (ny - 1) : (j + 1);

    if (mask_u[idx2] > (real)0.5) {
        real H_u = (real)0.5 * (H[idx2] + H[j * nx + ip1]);
        // the depth mean over the face's open section (each level weighted by its open share over
        // the face's): the barotropic transport is that section's, and a level below the strait's
        // section stays closed (0)
        real s_u = face_u[idx2];
        real u_bar = (real)0.0;
        for (int k = 0; k < nz; ++k) {
            u_bar = u_bar + ((face_z_u[k * stride + idx2] / s_u) * dz_frac[k]) * u_in[k * stride + idx2];
        }
        real du = ubt[idx2] / H_u - u_bar;
        for (int k = 0; k < nz; ++k) {
            real open_k = (face_z_u[k * stride + idx2] > (real)0.0) ? (real)1.0 : (real)0.0;
            u_out[k * stride + idx2] = (u_in[k * stride + idx2] + du) * open_k;
        }
    } else {
        for (int k = 0; k < nz; ++k) {
            u_out[k * stride + idx2] = (real)0.0;
        }
    }

    if (mask_v[idx2] > (real)0.5) {
        real H_v = (real)0.5 * (H[idx2] + H[jp1 * nx + i]);
        real s_v = face_v[idx2];
        real v_bar = (real)0.0;
        for (int k = 0; k < nz; ++k) {
            v_bar = v_bar + ((face_z_v[k * stride + idx2] / s_v) * dz_frac[k]) * v_in[k * stride + idx2];
        }
        real dv = vbt[idx2] / H_v - v_bar;
        for (int k = 0; k < nz; ++k) {
            real open_k = (face_z_v[k * stride + idx2] > (real)0.0) ? (real)1.0 : (real)0.0;
            v_out[k * stride + idx2] = (v_in[k * stride + idx2] + dv) * open_k;
        }
    } else {
        for (int k = 0; k < nz; ++k) {
            v_out[k * stride + idx2] = (real)0.0;
        }
    }
}
