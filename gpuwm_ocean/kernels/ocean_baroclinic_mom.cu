// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 ArWen contributors
// Written from published papers; not bitwise to MOM6, CICE or any other ocean or sea-ice model.
// Baroclinic momentum: pressure gradient, Coriolis, Laplacian viscosity, surface stress,
// quadratic bottom drag and implicit vertical viscosity (Thomas solve). No momentum advection.
//   Adcroft, A., et al. (2019). The GFDL Global Ocean and Sea Ice Model OM4.0.
//     J. Adv. Model. Earth Syst., 11, 3167-3211.
// The pressure gradient on the terrain-following levels is the difference of the two columns'
// pressures at one depth (the face's level depth), each column's pressure the exact integral from
// the surface of its density anomaly, linear between the level centres (the profile the hydrostatic
// integral of ocean_eos_hydrostatic already assumes), continued along the first segment above the
// first centre, and below the shallower column's last centre the horizontal density difference
// there held: a uniform stratification over any sea floor gives no gradient, and a smooth one a
// small one (the
// pressure-gradient error of terrain-following coordinates, Haney 1991, and the remedy of taking
// both columns' pressures at the same depth from a reconstruction of each column's density,
// Shchepetkin and McWilliams 2003, here with the linear reconstruction, which keeps the step linear
// in the state and so its tangent-linear and adjoint exact):
//   Haney, R. L. (1991). J. Phys. Oceanogr., 21, 610-619;
//   Shchepetkin, A. F. and McWilliams, J. C. (2003). J. Geophys. Res., 108(C3), 3090.
// The density anomaly at the centres is recovered from phi_p, the hydrostatic integral of
// ocean_eos_hydrostatic (constant from the surface to the first centre, trapezoid between).

#ifndef REAL_T
#define REAL_T double
#endif
typedef REAL_T real;
// Named model parameters (gpuwm_ocean.params): the runtime passes -D only for a value that
// differs from the default written here, so a default build compiles the same tokens as before.
#ifndef OCN_VISC_CFL
#define OCN_VISC_CFL 0.025
#endif


#ifndef OCN_MAX_NZ
#define OCN_MAX_NZ 32
#endif

// A column's density anomaly (times g) at its centres from its hydrostatic pressure phi (the
// inverse of ocean_eos_hydrostatic's integral), and the slope of each segment between centres.
// z: centre depths, dz: level thicknesses.
__device__ __forceinline__ void ocn_column_profile(const real* phi, const real* z, const real* dz, int nz,
                                                   real* q, real* d)
{
    q[0] = phi[0] / z[0];
    for (int k = 1; k < nz; ++k) {
        q[k] = ((real)2.0 * (phi[k] - phi[k - 1]) - q[k - 1] * dz[k - 1]) / dz[k];
    }
    for (int k = 0; k < nz - 1; ++k) {
        d[k] = (q[k + 1] - q[k]) / (z[k + 1] - z[k]);
    }
    d[nz - 1] = d[nz - 2];
}

// The column's density anomaly (times g) at depth zt, on the same lines (zt inside the column).
__device__ __forceinline__ real ocn_column_density(const real* z, const real* q, const real* d, int nz, real zt)
{
    real r = q[0] + d[0] * (zt - z[0]);
    for (int j = 1; j < nz; ++j) {
        r = (zt > z[j]) ? (q[j] + d[j] * (zt - z[j])) : r;
    }
    return r;
}

// The column's pressure at depth zt: the exact integral from the surface of its density anomaly,
// linear between the centres and continued along the first and the last segment beyond them.
// Linear in the density, so the tangent-linear and adjoint are exact and the step stays as linear
// in the state as the earlier correction was; no overshoot at a sharp thermocline.
__device__ __forceinline__ real ocn_column_pressure(const real* z, const real* q, const real* d, int nz, real zt)
{
    // the surface to the first centre, along the first segment's line
    real a = fmin(fmax(zt, (real)0.0), z[0]);
    real b = a - z[0];
    real p = q[0] * a + d[0] * (real)0.5 * (b * b - z[0] * z[0]);
    for (int j = 0; j < nz - 1; ++j) {
        real h = z[j + 1] - z[j];
        real t = fmin(fmax(zt - z[j], (real)0.0), h);
        p = p + q[j] * t + (real)0.5 * d[j] * t * t;
    }
    // (below the last centre: the last segment's line; the face never asks for it, see zl above)
    real e = fmax(zt - z[nz - 1], (real)0.0);
    p = p + q[nz - 1] * e + (real)0.5 * d[nz - 1] * e * e;
    return p;
}

__global__ void ocean_baroclinic_mom(
    const real* __restrict__ u_in,
    const real* __restrict__ v_in,
    const real* __restrict__ phi_p,
    const real* __restrict__ Kv,
    const real* __restrict__ tau_x,
    const real* __restrict__ tau_y,
    const real* __restrict__ H,
    const real* __restrict__ dz_frac,
    const real* __restrict__ dx_t,
    const real* __restrict__ dy_t,
    const real* __restrict__ dx_v,
    const real* __restrict__ f_cor,
    const real* __restrict__ mask_u,
    const real* __restrict__ mask_v,
    const real* __restrict__ face_u,
    const real* __restrict__ face_v,
    const real* __restrict__ face_z_u,
    const real* __restrict__ face_z_v,
    const real* __restrict__ strait_k_u,
    const real* __restrict__ strait_k_v,
    real* __restrict__ u_out,
    real* __restrict__ v_out,
    real* __restrict__ fu_bt,
    real* __restrict__ fv_bt,
    int nz,
    int ny,
    int nx,
    real dt,
    real rho0,
    real Ah,
    real cd_bot,
    real u_tide,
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
    int jm1 = (j == 0) ? 0 : (j - 1);
    int jp1 = (j + 1 == ny) ? (ny - 1) : (j + 1);

    int idx_e = j * nx + ip1;
    int idx_w = j * nx + im1;
    int idx_n = jp1 * nx + i;
    int idx_s = jm1 * nx + i;
    int idx_se = jm1 * nx + ip1;
    int idx_nw = jp1 * nx + im1;

    // -------------------------------------------------------------------------
    // U-momentum column at east face (j, i) between T(j,i) and T(j,ip1)
    // -------------------------------------------------------------------------
    if (mask_u[idx2] > (real)0.5) {
        real H_c = H[idx2];
        real H_e = H[idx_e];
        real H_u = (real)0.5 * (H_c + H_e);
        real dx_u = dx_t[j];
        real dy_u = dy_t[j];
        // the strait's losses on each level (ocean_bt_step_uv)
        real kc_u = strait_k_u[idx2];
        real f_u = f_cor[j];
        real a_cor_u = f_u * dt;
        real inv_cor_u = (real)1.0 / ((real)1.0 + (real)0.5 * a_cor_u * a_cor_u);
        real tau_xu = (real)0.5 * (tau_x[idx2] + tau_x[idx_e]);
        real Ah_x = fmin(Ah, (real)OCN_VISC_CFL * dx_u * dx_u / dt);
        real Ah_y = fmin(Ah, (real)OCN_VISC_CFL * dy_u * dy_u / dt);

        real dz_u[OCN_MAX_NZ];
        real wz_u[OCN_MAX_NZ];
        real rhs[OCN_MAX_NZ];
        real a_tri[OCN_MAX_NZ];
        real b_tri[OCN_MAX_NZ];
        real c_tri[OCN_MAX_NZ];
        real cp[OCN_MAX_NZ];
        real dp[OCN_MAX_NZ];
        real sol[OCN_MAX_NZ];

        // the two columns' level centres, thicknesses, density anomaly (x g) and its reconstruction
        real zcc[OCN_MAX_NZ];
        real zco[OCN_MAX_NZ];
        real dzc[OCN_MAX_NZ];
        real dzo[OCN_MAX_NZ];
        real phc[OCN_MAX_NZ];
        real pho[OCN_MAX_NZ];
        real qc[OCN_MAX_NZ];
        real qo[OCN_MAX_NZ];
        real dqc[OCN_MAX_NZ];
        real dqo[OCN_MAX_NZ];
        {
            real zacc = (real)0.0;
            for (int k = 0; k < nz; ++k) {
                real dzf = dz_frac[k];
                real zfc = zacc + (real)0.5 * dzf;
                zacc = zacc + dzf;
                zcc[k] = H_c * zfc;
                zco[k] = H_e * zfc;
                dzc[k] = H_c * dzf;
                dzo[k] = H_e * dzf;
                phc[k] = phi_p[k * stride + idx2];
                pho[k] = phi_p[k * stride + idx_e];
            }
        }
        ocn_column_profile(phc, zcc, dzc, nz, qc, dqc);
        ocn_column_profile(pho, zco, dzo, nz, qo, dqo);

        // each level's open share over the face's (its depth mean): 1 on a face open across its width;
        // on a narrowed face the levels below the strait's section are closed (0) and the barotropic
        // forcing is the mean over the open section only, so water below the sill drives no current
        real s_u = face_u[idx2];
        for (int k = 0; k < nz; ++k) {
            wz_u[k] = face_z_u[k * stride + idx2] / s_u;
        }
        real fu_int = wz_u[0] * tau_xu / rho0;
        real speed_bot_u = (real)0.0;

        for (int k = 0; k < nz; ++k) {
            int base = k * stride;
            real dzf = dz_frac[k];
            real dzk = H_u * dzf;
            dz_u[k] = dzk;

            real uc = u_in[base + idx2];
            real ue = u_in[base + idx_e];
            real uw = u_in[base + idx_w];
            real un = u_in[base + idx_n];
            real us = u_in[base + idx_s];

            // neighbours weighted by their open width (sub-grid straits; ocean_bt_step_uv)
            real v_at_u = (real)0.25 * (face_z_v[base + idx2] * v_in[base + idx2] + face_z_v[base + idx_e] * v_in[base + idx_e]
                                      + face_z_v[base + idx_s] * v_in[base + idx_s] + face_z_v[base + idx_se] * v_in[base + idx_se]);

            // the two columns' pressures at the face's level depth
            real zt = (real)0.5 * (zcc[k] + zco[k]);
            // below the shallower column's last centre (zl) there is water on one side only: the
            // horizontal density difference at zl is held below it (no extrapolation of either
            // column's profile into the rock)
            real zl = fmin(zcc[nz - 1], zco[nz - 1]);
            real zb = fmin(zt, zl);
            real dp_const_z = ocn_column_pressure(zco, qo, dqo, nz, zb)
                            - ocn_column_pressure(zcc, qc, dqc, nz, zb)
                            + (ocn_column_density(zco, qo, dqo, nz, zb) - ocn_column_density(zcc, qc, dqc, nz, zb))
                              * (zt - zb);
            real pgf = -dp_const_z / (rho0 * dx_u);

            real visc = Ah_x * (ue - (real)2.0 * uc + uw) / (dx_u * dx_u)
                      + Ah_y * (un - (real)2.0 * uc + us) / (dy_u * dy_u);
            real sfc = (k == 0) ? (tau_xu / (rho0 * dzk)) : (real)0.0;

            // Unconditionally stable O(dt^2) semi-implicit inertial Coriolis rotation
            real u_rot = (uc + a_cor_u * v_at_u) * inv_cor_u;
            rhs[k] = u_rot + dt * (pgf + visc + sfc);
            fu_int = fu_int + (wz_u[k] * dzk) * pgf;

            if (k == nz - 1) {
                speed_bot_u = sqrt(uc * uc + v_at_u * v_at_u + u_tide * u_tide);
            }
        }

        // Build implicit vertical viscosity tridiagonal system
        for (int k = 0; k < nz; ++k) {
            real a_k = (real)0.0;
            real c_k = (real)0.0;
            if (k > 0) {
                int base_m = (k - 1) * stride;
                real kv_up = (real)0.5 * (Kv[base_m + idx2] + Kv[base_m + idx_e]);
                real dz_m = (real)0.5 * (dz_u[k - 1] + dz_u[k]);
                a_k = -dt * (kv_up / dz_m) / dz_u[k];
            }
            if (k < nz - 1) {
                int base_k = k * stride;
                real kv_dn = (real)0.5 * (Kv[base_k + idx2] + Kv[base_k + idx_e]);
                real dz_p = (real)0.5 * (dz_u[k] + dz_u[k + 1]);
                c_k = -dt * (kv_dn / dz_p) / dz_u[k];
            }
            real b_k = (real)1.0 - a_k - c_k;
            b_k = b_k + dt * kc_u * fabs(u_in[k * stride + idx2]);
            if (k == nz - 1) {
                b_k = b_k + dt * cd_bot * speed_bot_u / dz_u[k];
            }
            // a level below the strait's section holds no water: its velocity is 0 (the level
            // above meets it as a wall)
            real open_k = (wz_u[k] > (real)0.0) ? (real)1.0 : (real)0.0;
            rhs[k] = open_k * rhs[k];
            a_tri[k] = open_k * a_k;
            b_tri[k] = open_k * b_k + ((real)1.0 - open_k);
            c_tri[k] = open_k * c_k;
        }

        cp[0] = c_tri[0] / b_tri[0];
        dp[0] = rhs[0] / b_tri[0];
        for (int k = 1; k < nz; ++k) {
            real denom = b_tri[k] - a_tri[k] * cp[k - 1];
            cp[k] = c_tri[k] / denom;
            dp[k] = (rhs[k] - a_tri[k] * dp[k - 1]) / denom;
        }
        sol[nz - 1] = dp[nz - 1];
        for (int k = nz - 2; k >= 0; --k) {
            sol[k] = dp[k] - cp[k] * sol[k + 1];
        }

        for (int k = 0; k < nz; ++k) {
            u_out[k * stride + idx2] = sol[k];
        }
        fu_bt[idx2] = fu_int - (wz_u[nz - 1] * cd_bot) * speed_bot_u * sol[nz - 1];
    } else {
        for (int k = 0; k < nz; ++k) {
            u_out[k * stride + idx2] = (real)0.0;
        }
        fu_bt[idx2] = (real)0.0;
    }

    // -------------------------------------------------------------------------
    // V-momentum column at north face (j, i) between T(j,i) and T(jp1,i)
    // -------------------------------------------------------------------------
    if (mask_v[idx2] > (real)0.5) {
        real H_c = H[idx2];
        real H_n = H[idx_n];
        real H_v = (real)0.5 * (H_c + H_n);
        real dx_vl = dx_v[j];
        real dy_v = (real)0.5 * (dy_t[j] + dy_t[jp1]);
        real kc_v = strait_k_v[idx2];
        real f_v = (real)0.5 * (f_cor[j] + f_cor[jp1]);
        real a_cor_v = f_v * dt;
        real inv_cor_v = (real)1.0 / ((real)1.0 + (real)0.5 * a_cor_v * a_cor_v);
        real tau_yv = (real)0.5 * (tau_y[idx2] + tau_y[idx_n]);
        real Ah_x = fmin(Ah, (real)OCN_VISC_CFL * dx_vl * dx_vl / dt);
        real Ah_y = fmin(Ah, (real)OCN_VISC_CFL * dy_v * dy_v / dt);

        real dz_v[OCN_MAX_NZ];
        real wz_v[OCN_MAX_NZ];
        real rhs[OCN_MAX_NZ];
        real a_tri[OCN_MAX_NZ];
        real b_tri[OCN_MAX_NZ];
        real c_tri[OCN_MAX_NZ];
        real cp[OCN_MAX_NZ];
        real dp[OCN_MAX_NZ];
        real sol[OCN_MAX_NZ];

        // the two columns' level centres, thicknesses, density anomaly (x g) and its reconstruction
        real zcc[OCN_MAX_NZ];
        real zco[OCN_MAX_NZ];
        real dzc[OCN_MAX_NZ];
        real dzo[OCN_MAX_NZ];
        real phc[OCN_MAX_NZ];
        real pho[OCN_MAX_NZ];
        real qc[OCN_MAX_NZ];
        real qo[OCN_MAX_NZ];
        real dqc[OCN_MAX_NZ];
        real dqo[OCN_MAX_NZ];
        {
            real zacc = (real)0.0;
            for (int k = 0; k < nz; ++k) {
                real dzf = dz_frac[k];
                real zfc = zacc + (real)0.5 * dzf;
                zacc = zacc + dzf;
                zcc[k] = H_c * zfc;
                zco[k] = H_n * zfc;
                dzc[k] = H_c * dzf;
                dzo[k] = H_n * dzf;
                phc[k] = phi_p[k * stride + idx2];
                pho[k] = phi_p[k * stride + idx_n];
            }
        }
        ocn_column_profile(phc, zcc, dzc, nz, qc, dqc);
        ocn_column_profile(pho, zco, dzo, nz, qo, dqo);

        real s_v = face_v[idx2];
        for (int k = 0; k < nz; ++k) {
            wz_v[k] = face_z_v[k * stride + idx2] / s_v;
        }
        real fv_int = wz_v[0] * tau_yv / rho0;
        real speed_bot_v = (real)0.0;

        for (int k = 0; k < nz; ++k) {
            int base = k * stride;
            real dzf = dz_frac[k];
            real dzk = H_v * dzf;
            dz_v[k] = dzk;

            real vc = v_in[base + idx2];
            real ve = v_in[base + idx_e];
            real vw = v_in[base + idx_w];
            real vn = v_in[base + idx_n];
            real vs = v_in[base + idx_s];

            real u_at_v = (real)0.25 * (face_z_u[base + idx2] * u_in[base + idx2] + face_z_u[base + idx_w] * u_in[base + idx_w]
                                      + face_z_u[base + idx_n] * u_in[base + idx_n] + face_z_u[base + idx_nw] * u_in[base + idx_nw]);

            // the two columns' pressures at the face's level depth
            real zt = (real)0.5 * (zcc[k] + zco[k]);
            // below the shallower column's last centre (zl) there is water on one side only: the
            // horizontal density difference at zl is held below it (no extrapolation of either
            // column's profile into the rock)
            real zl = fmin(zcc[nz - 1], zco[nz - 1]);
            real zb = fmin(zt, zl);
            real dp_const_z = ocn_column_pressure(zco, qo, dqo, nz, zb)
                            - ocn_column_pressure(zcc, qc, dqc, nz, zb)
                            + (ocn_column_density(zco, qo, dqo, nz, zb) - ocn_column_density(zcc, qc, dqc, nz, zb))
                              * (zt - zb);
            real pgf = -dp_const_z / (rho0 * dy_v);

            real visc = Ah_x * (ve - (real)2.0 * vc + vw) / (dx_vl * dx_vl)
                      + Ah_y * (vn - (real)2.0 * vc + vs) / (dy_v * dy_v);
            real sfc = (k == 0) ? (tau_yv / (rho0 * dzk)) : (real)0.0;

            real v_rot = (vc - a_cor_v * u_at_v) * inv_cor_v;
            rhs[k] = v_rot + dt * (pgf + visc + sfc);
            fv_int = fv_int + (wz_v[k] * dzk) * pgf;

            if (k == nz - 1) {
                speed_bot_v = sqrt(u_at_v * u_at_v + vc * vc + u_tide * u_tide);
            }
        }

        for (int k = 0; k < nz; ++k) {
            real a_k = (real)0.0;
            real c_k = (real)0.0;
            if (k > 0) {
                int base_m = (k - 1) * stride;
                real kv_up = (real)0.5 * (Kv[base_m + idx2] + Kv[base_m + idx_n]);
                real dz_m = (real)0.5 * (dz_v[k - 1] + dz_v[k]);
                a_k = -dt * (kv_up / dz_m) / dz_v[k];
            }
            if (k < nz - 1) {
                int base_k = k * stride;
                real kv_dn = (real)0.5 * (Kv[base_k + idx2] + Kv[base_k + idx_n]);
                real dz_p = (real)0.5 * (dz_v[k] + dz_v[k + 1]);
                c_k = -dt * (kv_dn / dz_p) / dz_v[k];
            }
            real b_k = (real)1.0 - a_k - c_k;
            b_k = b_k + dt * kc_v * fabs(v_in[k * stride + idx2]);
            if (k == nz - 1) {
                b_k = b_k + dt * cd_bot * speed_bot_v / dz_v[k];
            }
            real open_k = (wz_v[k] > (real)0.0) ? (real)1.0 : (real)0.0;
            rhs[k] = open_k * rhs[k];
            a_tri[k] = open_k * a_k;
            b_tri[k] = open_k * b_k + ((real)1.0 - open_k);
            c_tri[k] = open_k * c_k;
        }

        cp[0] = c_tri[0] / b_tri[0];
        dp[0] = rhs[0] / b_tri[0];
        for (int k = 1; k < nz; ++k) {
            real denom = b_tri[k] - a_tri[k] * cp[k - 1];
            cp[k] = c_tri[k] / denom;
            dp[k] = (rhs[k] - a_tri[k] * dp[k - 1]) / denom;
        }
        sol[nz - 1] = dp[nz - 1];
        for (int k = nz - 2; k >= 0; --k) {
            sol[k] = dp[k] - cp[k] * sol[k + 1];
        }

        for (int k = 0; k < nz; ++k) {
            v_out[k * stride + idx2] = sol[k];
        }
        fv_bt[idx2] = fv_int - (wz_v[nz - 1] * cd_bot) * speed_bot_v * sol[nz - 1];
    } else {
        for (int k = 0; k < nz; ++k) {
            v_out[k * stride + idx2] = (real)0.0;
        }
        fv_bt[idx2] = (real)0.0;
    }
}
