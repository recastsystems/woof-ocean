// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 ArWen contributors
// Written from published papers; not bitwise to MOM6, CICE or any other ocean or sea-ice model.
// Equation of state and hydrostatic pressure on terrain-following levels.
//   Wright, D. G. (1997). An equation of state for use in ocean models: Eckart's formula
//     revisited. J. Atmos. Oceanic Technol., 14, 735-740 (Table 1 coefficients).
//   Adcroft, A., et al. (2019). The GFDL Global Ocean and Sea Ice Model OM4.0.
//     J. Adv. Model. Earth Syst., 11, 3167-3211 (hydrostatic pressure integral).

#ifndef REAL_T
#define REAL_T double
#endif
typedef REAL_T real;

__global__ void ocean_eos_hydrostatic(
    const real* __restrict__ T,
    const real* __restrict__ S,
    const real* __restrict__ H,
    const real* __restrict__ dz_frac,
    const real* __restrict__ mask_t,
    real* __restrict__ rho,
    real* __restrict__ drho_dT,
    real* __restrict__ drho_dS,
    real* __restrict__ phi_p,
    int nz,
    int ny,
    int nx,
    real rho0,
    real grav,
    int j_offset,
    int j_end)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = j_offset + blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= nx || j >= j_end) return;

    int idx2 = j * nx + i;
    int stride = ny * nx;
    real m = mask_t[idx2];

    if (m <= (real)0.5) {
        for (int k = 0; k < nz; ++k) {
            int idx3 = k * stride + idx2;
            rho[idx3] = rho0;
            drho_dT[idx3] = (real)0.0;
            drho_dS[idx3] = (real)0.0;
            phi_p[idx3] = (real)0.0;
        }
        return;
    }

    // Wright (1997) Table 1 full-range rational polynomial coefficients
    const real A0 = (real)7.057924e-4;
    const real A1 = (real)3.480336e-7;
    const real A2 = (real)(-1.112733e-7);
    const real B0 = (real)5.790749e8;
    const real B1 = (real)3.516535e6;
    const real B2 = (real)(-4.002714e4);
    const real B3 = (real)2.084372e2;
    const real B4 = (real)5.944068e5;
    const real B5 = (real)(-9.643486e3);
    const real C0 = (real)1.704853e5;
    const real C1 = (real)7.904722e2;
    const real C2 = (real)(-7.984422);
    const real C3 = (real)5.140652e-2;
    const real C4 = (real)(-2.302158e2);
    const real C5 = (real)(-3.079464);

    real H_ij = H[idx2];
    real z_top = (real)0.0;
    real phi_acc = (real)0.0;
    real drho_prev = (real)0.0;
    real dz_prev = (real)0.0;

    // Reference Wright (1997) compressibility baseline at T_ref=4 C, S_ref=35 psu
    // (horizontally uniform f(p), removes thermobaric pressure-cliff offset in phi_p)
    const real T_REF = (real)4.0;
    const real S_REF = (real)35.0;
    const real alpha0_ref = A0 + A1 * T_REF + A2 * S_REF;
    const real p0_ref = B0 + T_REF * (B1 + T_REF * (B2 + B3 * T_REF)) + S_REF * (B4 + B5 * T_REF);
    const real lam_ref = C0 + T_REF * (C1 + T_REF * (C2 + C3 * T_REF)) + S_REF * (C4 + C5 * T_REF);

    for (int k = 0; k < nz; ++k) {
        int idx3 = k * stride + idx2;
        real dz = H_ij * dz_frac[k];
        real z_c = z_top + (real)0.5 * dz;
        real p_pa = rho0 * grav * z_c;

        real tc = T[idx3];
        real sc = S[idx3];

        real alpha0 = A0 + A1 * tc + A2 * sc;
        real p0 = B0 + tc * (B1 + tc * (B2 + B3 * tc)) + sc * (B4 + B5 * tc);
        real lam = C0 + tc * (C1 + tc * (C2 + C3 * tc)) + sc * (C4 + C5 * tc);

        real pp = p_pa + p0;
        real inv_pp = (real)1.0 / pp;
        real lam_over_pp = lam * inv_pp;
        real inv_rho = alpha0 + lam_over_pp;
        real rho_k = (real)1.0 / inv_rho;

        real pp_ref = p_pa + p0_ref;
        real rho_ref_k = (real)1.0 / (alpha0_ref + lam_ref / pp_ref);
        real drho_k = rho_k - rho_ref_k;

        real p0_t = B1 + tc * ((real)2.0 * B2 + (real)3.0 * B3 * tc) + B5 * sc;
        real p0_s = B4 + B5 * tc;
        real lam_t = C1 + tc * ((real)2.0 * C2 + (real)3.0 * C3 * tc) + C5 * sc;
        real lam_s = C4 + C5 * tc;

        real dinv_dT = A1 + (lam_t - lam_over_pp * p0_t) * inv_pp;
        real dinv_dS = A2 + (lam_s - lam_over_pp * p0_s) * inv_pp;
        real rho2 = rho_k * rho_k;
        real drho_dt_k = -rho2 * dinv_dT;
        real drho_ds_k = -rho2 * dinv_dS;

        if (k == 0) {
            phi_acc = (real)0.5 * grav * drho_k * dz;
        } else {
            phi_acc = phi_acc + (real)0.5 * grav * (drho_prev * dz_prev + drho_k * dz);
        }

        rho[idx3] = rho_k;
        drho_dT[idx3] = drho_dt_k;
        drho_dS[idx3] = drho_ds_k;
        phi_p[idx3] = phi_acc;

        z_top = z_top + dz;
        drho_prev = drho_k;
        dz_prev = dz;
    }
}
