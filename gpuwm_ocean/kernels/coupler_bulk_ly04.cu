// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 ArWen contributors
// Written from published papers; not bitwise to MOM6, CICE or any other ocean or sea-ice model.
// Bulk air-sea and air-ice fluxes: five fixed stability iterations, smooth rain/snow split
// around 273.15 K.
//   Large, W. G. and Yeager, S. G. (2004). Diurnal to decadal global forcing for ocean and
//     sea-ice models: the data sets and flux climatologies. NCAR/TN-460+STR, eqs. 5-14.
//   Large, W. G. and Yeager, S. G. (2009). The global climatology of an interannually varying
//     air-sea flux data set. Clim. Dyn., 33, 341-364.

#ifndef REAL_T
#define REAL_T double
#endif
typedef REAL_T real;

extern "C" __global__ void coupler_bulk_ly04(
    const real* __restrict__ T_atm,
    const real* __restrict__ q_atm,
    const real* __restrict__ u_atm,
    const real* __restrict__ v_atm,
    const real* __restrict__ p_atm,
    const real* __restrict__ swdn,
    const real* __restrict__ lwdn,
    const real* __restrict__ precip,
    const real* __restrict__ sst_c,
    const real* __restrict__ u_ocn,
    const real* __restrict__ v_ocn,
    const real* __restrict__ tsfc_ice,
    const real* __restrict__ u_ice,
    const real* __restrict__ v_ice,
    const real* __restrict__ mask_t,
    real* __restrict__ tau_x_ao,
    real* __restrict__ tau_y_ao,
    real* __restrict__ sh_ocn,
    real* __restrict__ lh_ocn,
    real* __restrict__ evap_ocn,
    real* __restrict__ q_sw_ocn,
    real* __restrict__ q_ns_ocn,
    real* __restrict__ fw_ocn,
    real* __restrict__ tau_x_ai,
    real* __restrict__ tau_y_ai,
    real* __restrict__ ch_ice,
    real* __restrict__ snowfall,
    int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    if (mask_t[idx] <= (real)0.5) {
        tau_x_ao[idx] = (real)0.0;
        tau_y_ao[idx] = (real)0.0;
        sh_ocn[idx]   = (real)0.0;
        lh_ocn[idx]   = (real)0.0;
        evap_ocn[idx] = (real)0.0;
        q_sw_ocn[idx] = (real)0.0;
        q_ns_ocn[idx] = (real)0.0;
        fw_ocn[idx]   = (real)0.0;
        tau_x_ai[idx] = (real)0.0;
        tau_y_ai[idx] = (real)0.0;
        ch_ice[idx]   = (real)0.0;
        snowfall[idx] = (real)0.0;
        return;
    }

    const real R_d       = (real)287.05;
    const real cp_a      = (real)1004.67;
    const real grav      = (real)9.80665;
    const real kappa     = (real)0.4;
    const real L_v       = (real)2.501e6;
    const real sigma_sb  = (real)5.670374419e-8;
    const real z_ref     = (real)10.0;
    const real u_min     = (real)0.5;
    const real alb_ocn   = (real)0.066;
    const real emiss_ocn = (real)0.985;
    const real half_pi   = (real)1.5707963267948966;

    real ta   = T_atm[idx];
    real qa   = q_atm[idx];
    real ua   = u_atm[idx];
    real va   = v_atm[idx];
    real pa   = p_atm[idx];
    real sw   = swdn[idx];
    real lw   = lwdn[idx];
    real pr   = precip[idx];
    real sst  = sst_c[idx];
    real uo   = u_ocn[idx];
    real vo   = v_ocn[idx];
    real ti   = tsfc_ice[idx];
    real ui   = u_ice[idx];
    real vi   = v_ice[idx];

    // Smooth regularized relative wind speed over open ocean
    real du = ua - uo;
    real dv = va - vo;
    real U  = sqrt(du * du + dv * dv + u_min * u_min);

    // Air density and seawater surface saturation specific humidity (0.98 salinity factor)
    real sst_K = sst + (real)273.15;
    real tv_fac = (real)1.0 + (real)0.608 * qa;
    real T_v = ta * tv_fac;
    real rho_a = pa / (R_d * T_v);

    real e_sat = (real)611.21 * exp((real)17.502 * sst / (sst + (real)240.97));
    real q_sat = (real)0.98 * (real)0.62197 * e_sat / (pa - (real)0.37803 * e_sat);

    real dT  = ta - sst_K;
    real dq  = qa - q_sat;
    real dTv = dT * tv_fac + (real)0.608 * ta * dq;

    // Smooth stability weight for neutral Stanton number C_H_n (Large & Yeager 2004, Eq. 6b)
    real s_unst = (real)0.5 * ((real)1.0 - tanh(dTv / (real)0.5));
    real ch_fac = s_unst * (real)32.7e-3 + ((real)1.0 - s_unst) * (real)18.0e-3;

    // Initial 10 m neutral transfer coefficients (Large & Yeager 2004, Eqs. 6a-6c)
    real u_10 = U;
    real cd_n = (real)2.7e-3 / u_10 + (real)1.42e-4 + (real)7.64e-5 * u_10;
    real sq_cd_n = sqrt(cd_n);
    real ch_n = ch_fac * sq_cd_n;
    real ce_n = (real)34.6e-3 * sq_cd_n;

    real cd = cd_n;
    real ch = ch_n;
    real ce = ce_n;

    // 5 fixed smooth Monin-Obukhov stability iterations (Large & Yeager 2004, Eqs. 7-14)
    for (int it = 0; it < 5; ++it) {
        real sq_cd  = sqrt(cd);
        real u_star = sq_cd * U;
        real t_star = (ch / sq_cd) * dT;
        real q_star = (ce / sq_cd) * dq;

        real b_star = grav * (t_star / T_v + (real)0.608 * q_star / tv_fac);
        real zeta_raw = kappa * z_ref * b_star / (u_star * u_star + (real)1.0e-6);
        real zeta = (real)10.0 * tanh(zeta_raw / (real)10.0);

        // Smooth split into unstable (z_neg <= 0) and stable (z_pos >= 0) branches
        real z_abs = sqrt(zeta * zeta + (real)1.0e-6);
        real z_neg = (real)0.5 * (zeta - z_abs);
        real z_pos = (real)0.5 * (zeta + z_abs);

        // Large & Yeager (2004) Eqs. 8-9
        real x2 = sqrt((real)1.0 - (real)16.0 * z_neg);
        real x  = sqrt(x2);
        real psi_m_u = (real)2.0 * log((real)0.5 * ((real)1.0 + x))
                     + log((real)0.5 * ((real)1.0 + x2))
                     - (real)2.0 * atan(x) + half_pi;
        real psi_h_u = (real)2.0 * log((real)0.5 * ((real)1.0 + x2));

        real psi_m = psi_m_u - (real)5.0 * z_pos;
        real psi_h = psi_h_u - (real)5.0 * z_pos;

        // Smooth lower floor at 0.2 for stability denominators
        real dm_raw = (real)1.0 - (sq_cd_n / kappa) * psi_m;
        real dm_s = dm_raw - (real)0.2;
        real denom_m = (real)0.5 * (dm_s + sqrt(dm_s * dm_s + (real)1.0e-4)) + (real)0.2;

        real u_10_raw = U / denom_m;
        u_10 = sqrt(u_10_raw * u_10_raw + u_min * u_min);

        cd_n = (real)2.7e-3 / u_10 + (real)1.42e-4 + (real)7.64e-5 * u_10;
        sq_cd_n = sqrt(cd_n);
        ch_n = ch_fac * sq_cd_n;
        ce_n = (real)34.6e-3 * sq_cd_n;

        real dh_raw = (real)1.0 - (ch_n / (kappa * sq_cd_n)) * psi_h;
        real dh_s = dh_raw - (real)0.2;
        real denom_h = (real)0.5 * (dh_s + sqrt(dh_s * dh_s + (real)1.0e-4)) + (real)0.2;

        real de_raw = (real)1.0 - (ce_n / (kappa * sq_cd_n)) * psi_h;
        real de_s = de_raw - (real)0.2;
        real denom_e = (real)0.5 * (de_s + sqrt(de_s * de_s + (real)1.0e-4)) + (real)0.2;

        real f_m = (real)1.0 / denom_m;
        cd = cd_n * f_m * f_m;
        ch = ch_n * f_m / denom_h;
        ce = ce_n * f_m / denom_e;
    }

    // Open-ocean turbulent & radiative fluxes (>0 warms ocean; fw > 0 freshens ocean)
    real tx_ao = rho_a * cd * U * du;
    real ty_ao = rho_a * cd * U * dv;
    real sh_o  = rho_a * cp_a * ch * U * dT;
    real ev_o  = -rho_a * ce * U * dq;
    real lh_o  = -L_v * ev_o;
    real qsw_o = ((real)1.0 - alb_ocn) * sw;
    real sst2  = sst_K * sst_K;
    real lw_up = emiss_ocn * sigma_sb * sst2 * sst2;
    real qns_o = (emiss_ocn * lw - lw_up) + sh_o + lh_o;
    real fw_o  = pr - ev_o;

    // Air-ice momentum & heat transfer with smooth bulk Richardson stability modulation
    real du_i = ua - ui;
    real dv_i = va - vi;
    real U_i  = sqrt(du_i * du_i + dv_i * dv_i + u_min * u_min);
    real dT_i = ta - ti;
    real ri_i = grav * z_ref * dT_i / (ta * U_i * U_i);
    real ri_pos = (real)0.5 * (ri_i + sqrt(ri_i * ri_i + (real)1.0e-4));
    real stab_i = (real)1.0 / ((real)1.0 + (real)5.0 * ri_pos);
    real c_ice  = (real)1.63e-3 * ((real)0.35 + (real)0.65 * stab_i);

    real tx_ai = rho_a * c_ice * U_i * du_i;
    real ty_ai = rho_a * c_ice * U_i * dv_i;
    real ch_i  = rho_a * cp_a * c_ice * U_i;

    // Smooth rain/snow phase transition around T_atm = 273.15 K
    real f_snow = (real)0.5 * ((real)1.0 - tanh((ta - (real)273.15) / (real)1.5));
    real snw = pr * f_snow;

    tau_x_ao[idx] = tx_ao;
    tau_y_ao[idx] = ty_ao;
    sh_ocn[idx]   = sh_o;
    lh_ocn[idx]   = lh_o;
    evap_ocn[idx] = ev_o;
    q_sw_ocn[idx] = qsw_o;
    q_ns_ocn[idx] = qns_o;
    fw_ocn[idx]   = fw_o;
    tau_x_ai[idx] = tx_ai;
    tau_y_ai[idx] = ty_ai;
    ch_ice[idx]   = ch_i;
    snowfall[idx] = snw;
}
