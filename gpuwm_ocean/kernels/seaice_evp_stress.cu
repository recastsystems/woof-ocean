// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 ArWen contributors
// Written from published papers; not bitwise to MOM6, CICE or any other ocean or sea-ice model.
// Sea-ice internal stress: one elastic-viscous-plastic subcycle on a collocated grid with
// central differences (the papers use a B grid), elliptical yield curve.
//   Hunke, E. C. and Dukowicz, J. K. (1997). An elastic-viscous-plastic model for sea ice
//     dynamics. J. Phys. Oceanogr., 27, 1849-1867.
//   Hibler, W. D. III (1979). A dynamic thermodynamic sea ice model. J. Phys. Oceanogr., 9, 815-846.


#ifndef REAL_T
#define REAL_T double
#endif
typedef REAL_T real;
// Named model parameters (gpuwm_ocean.params): the runtime passes -D only for a value that
// differs from the default written here, so a default build compiles the same tokens as before.
#ifndef OCN_ICE_CP
#define OCN_ICE_CP 20.0
#endif


extern "C" __global__ void seaice_evp_stress(
    const real* __restrict__ u_ice,
    const real* __restrict__ v_ice,
    const real* __restrict__ ice_conc,
    const real* __restrict__ ice_vol,
    const real* __restrict__ sig11_in,
    const real* __restrict__ sig22_in,
    const real* __restrict__ sig12_in,
    const real* __restrict__ dx_t,
    const real* __restrict__ dy_t,
    const real* __restrict__ mask_t,
    real* __restrict__ sig11_out,
    real* __restrict__ sig22_out,
    real* __restrict__ sig12_out,
    real dt_e,
    real T_e,
    int ny,
    int nx,
    int j_offset,
    int j_end)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = j_offset + blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= nx || j >= j_end) return;

    int idx = j * nx + i;
    real m = mask_t[idx];
    if (m < (real)0.5) {
        sig11_out[idx] = (real)0.0;
        sig22_out[idx] = (real)0.0;
        sig12_out[idx] = (real)0.0;
        return;
    }

    int im = (i == 0) ? (nx - 1) : (i - 1);
    int ip = (i == nx - 1) ? 0 : (i + 1);
    int jm = (j > 0) ? (j - 1) : 0;
    int jp = (j < ny - 1) ? (j + 1) : (ny - 1);

    int idx_im = j * nx + im;
    int idx_ip = j * nx + ip;
    int idx_jm = jm * nx + i;
    int idx_jp = jp * nx + i;

    real m_im = mask_t[idx_im];
    real m_ip = mask_t[idx_ip];
    real m_jm = mask_t[idx_jm];
    real m_jp = mask_t[idx_jp];

    real dx = dx_t[j];
    real dy = dy_t[j];
    real inv2dx = (real)0.5 / dx;
    real inv2dy = (real)0.5 / dy;

    real u_ip = u_ice[idx_ip] * m_ip;
    real u_im = u_ice[idx_im] * m_im;
    real v_ip = v_ice[idx_ip] * m_ip;
    real v_im = v_ice[idx_im] * m_im;

    real u_jp = u_ice[idx_jp] * m_jp;
    real u_jm = u_ice[idx_jm] * m_jm;
    real v_jp = v_ice[idx_jp] * m_jp;
    real v_jm = v_ice[idx_jm] * m_jm;

    // Strain rate tensor components on spherical grid
    real e11 = (u_ip - u_im) * inv2dx;
    real e22 = (v_jp - v_jm) * inv2dy;
    real du_dy = (u_jp - u_jm) * inv2dy;
    real dv_dx = (v_ip - v_im) * inv2dx;
    real e12 = (real)0.5 * (du_dy + dv_dx);

    // Hibler (1979) ice strength P = P* * h * exp(-C_p * (1 - A))
    real P_star = (real)27500.0;
    real C_p = (real)OCN_ICE_CP;
    real rho_ice = (real)917.0;
    real a_cl = fmin((real)1.0, fmax((real)0.0, ice_conc[idx]));
    real v_cl = fmax((real)0.0, ice_vol[idx]);
    real P = P_star * v_cl * exp(-C_p * ((real)1.0 - a_cl));

    // Elliptical yield curve (e = 2.0, e^2 = 4.0) with Hunke (2001) CFL viscosity cap
    real e2 = (real)4.0;
    real D_I = e11 + e22;
    real D_T = e11 - e22;
    real D_S = (real)2.0 * e12;

    real dmin_cell = fmin(dx, dy);
    real delta_cfl = (real)4.0 * (P_star / rho_ice) * (dt_e * dt_e) / (T_e * dmin_cell * dmin_cell);
    real delta_min = fmax((real)2.0e-9, delta_cfl);
    real Delta = sqrt(D_I * D_I + (D_T * D_T + D_S * D_S) / e2 + delta_min * delta_min);

    // Equilibrium VP stresses on elliptical yield curve
    real sig_p_eq = P * (D_I / Delta - (real)1.0);
    real sig_m_eq = (P / e2) * (D_T / Delta);
    real sig12_eq = (P / e2) * (e12 / Delta);

    // Implicit elastic damping subcycle update (Hunke & Dukowicz 1997 eqs. 24-26)
    real alpha_e = dt_e / T_e;
    real inv_den = (real)1.0 / ((real)1.0 + alpha_e);

    real sig_p_old = sig11_in[idx] + sig22_in[idx];
    real sig_m_old = sig11_in[idx] - sig22_in[idx];
    real sig12_old = sig12_in[idx];

    real sig_p_new = (sig_p_old + alpha_e * sig_p_eq) * inv_den;
    real sig_m_new = (sig_m_old + alpha_e * sig_m_eq) * inv_den;
    real sig12_new = (sig12_old + alpha_e * sig12_eq) * inv_den;

    sig11_out[idx] = (real)0.5 * (sig_p_new + sig_m_new) * m + (real)0.0;
    sig22_out[idx] = (real)0.5 * (sig_p_new - sig_m_new) * m + (real)0.0;
    sig12_out[idx] = sig12_new * m + (real)0.0;
}
