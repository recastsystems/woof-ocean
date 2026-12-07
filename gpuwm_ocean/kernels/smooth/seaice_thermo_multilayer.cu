// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 ArWen contributors
// Written from published papers; not bitwise to MOM6, CICE or any other ocean or sea-ice model.
// Sea-ice thermodynamics: four ice layers and one snow layer, surface energy balance, basal
// and lateral melt, frazil growth, area change. Smoothed switches and clamps throughout.
// RAMPED VARIANT (opt-in, regularise="ice_ramps"): not the forecast kernel. The snow-melt
// minimum is a p=4 smooth minimum, and the lateral-melt, frazil-uptake and melt-only terms are
// C2 ramps x^3/(x^2 + w^2) that are exactly zero on the far side, in place of the forecast's
// sqrt smoothing and fmax(0, q_frazil). Below about 0.5 W m-2 the ramp gives the ice less
// frazil heat than the ocean released (a leak of at most 0.1 W m-2 a cell), which the
// forecast kernel does not have. By default its derivative stands in for the forecast
// kernel's in the tangent-linear and adjoint only; with smooth_forward=True the forecast runs it.
//   Bitz, C. M. and Lipscomb, W. H. (1999). An energy-conserving thermodynamic model of sea ice.
//     J. Geophys. Res., 104, 15669-15677.
//   Semtner, A. J. Jr. (1976). A model for the thermodynamic growth of sea ice in numerical
//     investigations of climate. J. Phys. Oceanogr., 6, 379-389.
//   Maykut, G. A. and Perovich, D. K. (1987). The role of shortwave radiation in the summer
//     decay of a sea ice cover. J. Geophys. Res., 92, 7032-7044.


#ifndef REAL_T
#define REAL_T double
#endif
typedef REAL_T real;
// Named model parameters (gpuwm_ocean.params): the runtime passes -D only for a value that
// differs from the default written here, so a default build compiles the same tokens as before.
#ifndef OCN_ICE_LATMELT
#define OCN_ICE_LATMELT 1.67e-8
#endif


extern "C" __global__ void seaice_thermo_multilayer(
    const real* __restrict__ ice_conc_in,
    const real* __restrict__ ice_vol_in,
    const real* __restrict__ snow_vol_in,
    const real* __restrict__ tsfc_in,
    const real* __restrict__ T_ice_in,
    const real* __restrict__ sst_ocn,
    const real* __restrict__ sss_ocn,
    const real* __restrict__ q_io,
    const real* __restrict__ q_frazil,
    const real* __restrict__ T_atm,
    const real* __restrict__ q_atm,
    const real* __restrict__ p_atm,
    const real* __restrict__ ch_ice,
    const real* __restrict__ swdn,
    const real* __restrict__ lwdn,
    const real* __restrict__ snowfall,
    const real* __restrict__ q_sfc_ice_in,
    const real* __restrict__ dq_dt_ice_in,
    const real* __restrict__ tsfc_ref_in,
    const real* __restrict__ sublim_ice_in,
    const real* __restrict__ rain_ice_in,
    const real* __restrict__ snow_ice_in,
    const real* __restrict__ sh_ice_in,
    const real* __restrict__ lh_ice_in,
    const real* __restrict__ alb_ice_in,
    const real* __restrict__ mask_t,
    real* __restrict__ ice_conc_out,
    real* __restrict__ ice_vol_out,
    real* __restrict__ snow_vol_out,
    real* __restrict__ tsfc_out,
    real* __restrict__ T_ice_out,
    real* __restrict__ albedo_ice,
    real* __restrict__ sh_ice,
    real* __restrict__ lh_ice,
    real* __restrict__ fw_io,
    real* __restrict__ salt_io,
    real* __restrict__ q_ocn_excess,
    real* __restrict__ q_sfc_ice_out,
    real dt,
    int ny,
    int nx,
    int n_ice,
    int use_prescribed_sfc,
    int j_offset,
    int j_end)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = j_offset + blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= nx || j >= j_end) return;

    int idx = j * nx + i;
    int n2d = ny * nx;
    real m = mask_t[idx];

    real T_melt = (real)273.15;
    if (m < (real)0.5) {
        ice_conc_out[idx] = (real)0.0;
        ice_vol_out[idx] = (real)0.0;
        snow_vol_out[idx] = (real)0.0;
        tsfc_out[idx] = T_melt;
        for (int k = 0; k < n_ice; ++k) T_ice_out[k * n2d + idx] = (real)0.0;
        albedo_ice[idx] = (real)0.0;
        sh_ice[idx] = (real)0.0;
        lh_ice[idx] = (real)0.0;
        fw_io[idx] = (real)0.0;
        salt_io[idx] = (real)0.0;
        q_ocn_excess[idx] = (real)0.0;
        q_sfc_ice_out[idx] = (real)0.0;
        return;
    }

    // Physical constants (SI)
    real rho_ice = (real)917.0;
    real rho_sno = (real)330.0;
    real rho_w = (real)1026.0;
    real L_f = (real)333700.0;
    real L_s = (real)2833700.0;
    real c_ice = (real)2106.0;
    real c_air = (real)1004.5;
    real R_air = (real)287.05;
    real k_ice = (real)2.03;
    real k_sno = (real)0.31;
    real sigma_sb = (real)5.670374419e-8;
    real emiss = (real)0.98;
    real S_ice = (real)4.0;
    real h_new = (real)0.5;
    real mu_sal = (real)0.054;

    real a_old = fmin((real)1.0, fmax((real)0.0, ice_conc_in[idx]));
    real v_old = fmax((real)0.0, ice_vol_in[idx]);
    real s_old = fmax((real)0.0, snow_vol_in[idx]);

    // Seawater freezing point T_f(S) = -0.054 * S [deg C]
    real sss = fmax((real)0.0, sss_ocn[idx]);
    real T_f_c = -mu_sal * sss;

    real s_1 = (real)0.0;
    real dv_sub_ice = (real)0.0;
    real m_sub_act = (real)0.0;
    real sf_eff = (real)0.0;
    real rf_eff = (real)0.0;

    if (use_prescribed_sfc == 0) {
        // Standalone mode: exact original snowfall accumulation (0 B unchanged)
        real sf_pos = fmax((real)0.0, snowfall[idx]);
        s_1 = s_old + a_old * sf_pos * dt / rho_sno;
    } else {
        // Coupled over-ice water balance: snowfall adds to snow, atmosphere sublimation removes
        // from snow first then ice (deposition adds to snow), rain on ice passes to ocean.
        sf_eff = fmax((real)0.0, snow_ice_in[idx]);
        rf_eff = fmax((real)0.0, rain_ice_in[idx]);
        real m_s1 = rho_sno * s_old + a_old * sf_eff * dt;
        real m_sub = a_old * sublim_ice_in[idx] * dt;
        real dm_sub_sno = fmin(m_sub, m_s1);
        real m_s_after = fmax((real)0.0, m_s1 - dm_sub_sno);
        s_1 = m_s_after / rho_sno;
        real dm_sub_ice = fmax((real)0.0, m_sub - dm_sub_sno);
        dv_sub_ice = fmin(dm_sub_ice / rho_ice, v_old);
        m_sub_act = dm_sub_sno + rho_ice * dv_sub_ice;
    }

    // Regularized ice & snow thicknesses (smooth even as a_old -> 0)
    real a_eps = (real)1.0e-3;
    real hi = fmax((real)0.05, v_old / (a_old + a_eps));
    real hs = s_1 / (a_old + a_eps);

    int nl = (n_ice > 8) ? 8 : n_ice;
    real dz = hi / (real)nl;
    real k_top = (real)1.0 / (hs / k_sno + (real)0.5 * dz / k_ice);
    real T_ice0_k = T_ice_in[idx] + T_melt;

    real Ts_out = T_melt;
    real alb = (real)0.65;
    real sh_f = (real)0.0;
    real lh_f = (real)0.0;
    real q_sfc_app = (real)0.0;
    real q_melt_sfc = (real)0.0;

    if (use_prescribed_sfc == 0) {
        // Smooth snow-ice albedo feedback (bare ice ~0.65, snow ~0.82, melting ~0.55)
        real f_sno = hs / (hs + (real)0.02);
        real alb_cold = (real)0.65 * ((real)1.0 - f_sno) + (real)0.82 * f_sno;
        real ts_prev = fmin(T_melt, fmax((real)200.0, tsfc_in[idx]));
        real f_melt = (real)0.5 * ((real)1.0 + tanh((ts_prev - (T_melt - (real)1.0)) / (real)0.5));
        alb = alb_cold * ((real)1.0 - f_melt) + (real)0.55 * f_melt;

        // Atmospheric parameters
        real Ta = fmax((real)150.0, T_atm[idx]);
        real qa = fmax((real)0.0, q_atm[idx]);
        real pa = fmax((real)50000.0, p_atm[idx]);
        real ch = fmax((real)1.0e-5, ch_ice[idx]);
        real sw_in = fmax((real)0.0, swdn[idx]);
        real lw_in = fmax((real)0.0, lwdn[idx]);

        real rho_a = pa / (R_air * Ta * ((real)1.0 + (real)0.61 * qa));
        real sw_abs = ((real)1.0 - alb) * sw_in;

        // Fixed-iteration (6 iterations) damped Newton solver for surface skin temp Ts [K]
        real Ts = ts_prev;
        for (int it = 0; it < 6; ++it) {
            real denom_e = Ts - (real)0.55;
            real es = (real)611.2 * exp((real)22.46 * (Ts - T_melt) / denom_e);
            real pm_e = fmax((real)100.0, pa - es);
            real qs = (real)0.622 * es / pm_e;
            real dqs_dT = qs * (pa / pm_e) * ((real)22.46 * (real)272.6 / (denom_e * denom_e));

            real Ts2 = Ts * Ts;
            real Ts3 = Ts2 * Ts;
            real Ts4 = Ts2 * Ts2;

            real lw_net = emiss * (lw_in - sigma_sb * Ts4);
            real sh_it = rho_a * c_air * ch * (Ts - Ta);
            real lh_it = rho_a * L_s * ch * (qs - qa);
            real q_cond_it = k_top * (T_ice0_k - Ts);

            real F = sw_abs + lw_net - sh_it - lh_it + q_cond_it;
            real dF_dT = -(real)4.0 * emiss * sigma_sb * Ts3
                         - rho_a * c_air * ch
                         - rho_a * L_s * ch * dqs_dT
                         - k_top;

            real step = -F / dF_dT;
            step = (real)20.0 * tanh(step / (real)20.0);
            Ts = Ts + step;
            Ts = fmax((real)180.0, fmin((real)320.0, Ts));
        }

        // Smooth upper clamp Ts_out <= T_melt (273.15 K)
        real eps_T = (real)0.1;
        real dTm = T_melt - Ts;
        Ts_out = T_melt - (real)0.5 * (dTm + sqrt(dTm * dTm + eps_T * eps_T));
        Ts_out = fmax((real)180.0, Ts_out);

        // Re-evaluate surface fluxes and net surface melt flux at Ts_out
        real denom_e_f = Ts_out - (real)0.55;
        real es_f = (real)611.2 * exp((real)22.46 * (Ts_out - T_melt) / denom_e_f);
        real qs_f = (real)0.622 * es_f / fmax((real)100.0, pa - es_f);
        real Ts_out2 = Ts_out * Ts_out;
        real lw_net_f = emiss * (lw_in - sigma_sb * Ts_out2 * Ts_out2);
        sh_f = rho_a * c_air * ch * (Ts_out - Ta);
        lh_f = rho_a * L_s * ch * (qs_f - qa);
        real q_cond_top = k_top * (T_ice0_k - Ts_out);

        q_sfc_app = sw_abs + lw_net_f - sh_f - lh_f;
        real F_sfc = q_sfc_app + q_cond_top;
        q_melt_sfc = (real)0.5 * (F_sfc + sqrt(F_sfc * F_sfc + (real)1.0e-4));
    } else {
        // Coupled over-ice surface energy balance (interface rev 2):
        // Use the atmosphere's own ice-tile net flux q_sfc_ice_in and sensitivity dq_dt_ice_in
        // about tsfc_ref_in for the skin solve, so atmosphere and ocean ice share one balance.
        real q_ref = q_sfc_ice_in[idx];
        real dqdt = fmax((real)0.0, dq_dt_ice_in[idx]);
        real T_ref = fmin(T_melt, fmax((real)180.0, tsfc_ref_in[idx]));
        real Ts_lin = (q_ref + dqdt * T_ref + k_top * T_ice0_k) / (dqdt + k_top);
        real Ts = fmax((real)180.0, fmin((real)320.0, Ts_lin));

        real eps_T = (real)0.01;
        real dTm = T_melt - Ts;
        Ts_out = T_melt - (real)0.5 * (dTm + sqrt(dTm * dTm + eps_T * eps_T));
        Ts_out = fmax((real)180.0, Ts_out);

        q_sfc_app = q_ref - dqdt * (Ts_out - T_ref);
        real q_cond_top = k_top * (T_ice0_k - Ts_out);
        real F_sfc = q_sfc_app + q_cond_top;
        q_melt_sfc = (real)0.5 * (F_sfc + sqrt(F_sfc * F_sfc + (real)1.0e-4));
        alb = fmin((real)0.95, fmax((real)0.05, alb_ice_in[idx]));
        sh_f = sh_ice_in[idx];
        lh_f = lh_ice_in[idx];
    }

    // Tridiagonal implicit conductive heat equation (Thomas algorithm) for n_ice layers
    // Bitz & Lipscomb (1999) effective brine-pocket heat capacity + implicit conduction
    real a_tri[8];
    real b_tri[8];
    real c_tri[8];
    real d_tri[8];
    real T_sol[8];

    real G_int = k_ice / dz;
    real k_bot = (real)2.0 * k_ice / dz;
    real T_sfc_c = Ts_out - T_melt;

    for (int k = 0; k < nl; ++k) {
        real T_old_k = T_ice_in[k * n2d + idx];
        real T_brine = fmin((real)(-0.2), T_old_k);
        real c_eff = c_ice + L_f * mu_sal * S_ice / (T_brine * T_brine + (real)0.25);
        real cap_dt = rho_ice * c_eff * dz / dt;

        if (k == 0) {
            a_tri[k] = (real)0.0;
            c_tri[k] = (nl > 1) ? (-G_int) : (real)0.0;
            b_tri[k] = cap_dt + k_top + ((nl > 1) ? G_int : k_bot);
            d_tri[k] = cap_dt * T_old_k + k_top * T_sfc_c + ((nl == 1) ? (k_bot * T_f_c) : (real)0.0);
        } else if (k == nl - 1) {
            a_tri[k] = -G_int;
            c_tri[k] = (real)0.0;
            b_tri[k] = cap_dt + G_int + k_bot;
            d_tri[k] = cap_dt * T_old_k + k_bot * T_f_c;
        } else {
            a_tri[k] = -G_int;
            c_tri[k] = -G_int;
            b_tri[k] = cap_dt + (real)2.0 * G_int;
            d_tri[k] = cap_dt * T_old_k;
        }
    }

    // Thomas forward elimination (strictly diagonally dominant -> unconditionally stable)
    for (int k = 1; k < nl; ++k) {
        real w = a_tri[k] / b_tri[k - 1];
        b_tri[k] = b_tri[k] - w * c_tri[k - 1];
        d_tri[k] = d_tri[k] - w * d_tri[k - 1];
    }

    // Thomas back substitution
    T_sol[nl - 1] = d_tri[nl - 1] / b_tri[nl - 1];
    for (int k = nl - 2; k >= 0; --k) {
        T_sol[k] = (d_tri[k] - c_tri[k] * T_sol[k + 1]) / b_tri[k];
    }

    // Upward conductive heat flux at ice base (>0 drives basal freezing)
    real q_cond_bot = k_bot * (T_f_c - T_sol[nl - 1]);

    // Top surface melt: melts snow first, then ice (scaled in meters of snow for FP32 conditioning)
    real ds_demand = (a_old * q_melt_sfc * dt) / (rho_sno * L_f);
    real s1_2 = s_1 * s_1;
    real dsd_2 = ds_demand * ds_demand;
    real ds_melt_top = (s_1 * ds_demand) / sqrt(sqrt(s1_2 * s1_2 + dsd_2 * dsd_2 + (real)1.0e-24));
    real s_2 = fmax((real)0.0, s_1 - ds_melt_top);
    real ds_rem = fmax((real)0.0, ds_demand - ds_melt_top);
    real dv_melt_top = ds_rem * (rho_sno / rho_ice);

    // Basal freeze/melt driven by (q_cond_bot - q_io)
    // q_io is per unit cell area (the merge kernel carries the ice fraction); q_cond_bot is per
    // unit ice area. The ocean pays exactly this q_io (model.surface_step).
    real dv_bot = (a_old * q_cond_bot - q_io[idx]) * dt / (rho_ice * L_f);

    // Lateral melt from warm ocean SST > T_f (Maykut & Perovich 1987)
    real dT_ocn = sst_ocn[idx] - T_f_c;
    real dT_lat = (dT_ocn > (real)0.0) ? (dT_ocn * dT_ocn * dT_ocn / (dT_ocn * dT_ocn + (real)0.04)) : (real)0.0;
    real lat_frac = (real)OCN_ICE_LATMELT * dT_lat * dt; // default (pi / D_floe) * 1.6e-6 with D_floe = 300 m
    real lat_frac_cap = (real)0.5 * tanh((real)2.0 * lat_frac);
    real da_lat = a_old * lat_frac_cap;
    real dv_lat = v_old * lat_frac_cap;
    real ds_lat = s_2 * lat_frac_cap;
    real s_3 = fmax((real)0.0, s_2 - ds_lat);

    // Frazil ice accretion from ocean supercooling heat flux q_frazil [W/m^2]
    real qf_raw = q_frazil[idx];
    real qf_pos = (qf_raw > (real)0.0) ? (qf_raw * qf_raw * qf_raw / (qf_raw * qf_raw + (real)0.04)) : (real)0.0;
    real dv_frazil = qf_pos * dt / (rho_ice * L_f);

    // Ice volume & excess ocean heat bookkeeping
    real v_prov = (v_old - dv_sub_ice) + dv_bot - dv_melt_top - dv_lat + dv_frazil;
    real v_out = fmax((real)0.0, v_prov);
    real v_excess = fmax((real)0.0, -v_prov);
    real q_exc = v_excess * rho_ice * L_f / dt;

    // Snow, area and layer temperatures go smoothly with the last of the ice, v^2 / (v^2 + eps^2)
    // with eps = 1e-4 m: 1 to within (eps / v)^2 for any ice there is. (v / (v + eps) took eps / v
    // of the area every step: about 2 % a day of a loose pack 0.4 m thick, for nothing.)
    real ice_keep = (v_out * v_out) / (v_out * v_out + (real)1.0e-8);
    real s_out = s_3 * ice_keep;

    // Ice area update (Hibler 1979 / Semtner 1976)
    real da_freeze = ((real)1.0 - a_old) * dv_frazil / h_new;
    real dv_net_ice = v_out - v_old - dv_frazil;
    real dv_melt_only = (dv_net_ice < (real)0.0) ? (dv_net_ice * dv_net_ice * dv_net_ice / (dv_net_ice * dv_net_ice + (real)1.0e-8)) : (real)0.0;
    real da_melt = (real)0.5 * a_old * dv_melt_only / (v_old + (real)1.0e-3);
    real a_prov = fmax((real)0.0, a_old + da_freeze + da_melt - da_lat) * ice_keep;

    // Upper cap: identity up to 0.995, then tanh to 1.
    real a_out = (a_prov > (real)0.995)
        ? ((real)0.995 + (real)0.005 * tanh((a_prov - (real)0.995) / (real)0.005))
        : a_prov;

    // Freshwater & brine salt fluxes INTO ocean
    real dv_thermo = v_out - v_old;
    real fw_flux = (real)0.0;
    if (use_prescribed_sfc == 0) {
        real ds_melted = s_1 - s_out;
        fw_flux = (-rho_ice * dv_thermo + rho_sno * ds_melted) / dt;
    } else {
        // Exact mass-conserving ice+snow water budget:
        // (M_new - M_old) + fw_io * dt == a_old * (snow + rain) * dt - m_sub_act
        real m_ice_old = rho_ice * v_old + rho_sno * s_old;
        real m_ice_new = rho_ice * v_out + rho_sno * s_out;
        fw_flux = (a_old * (sf_eff + rf_eff) * dt - m_sub_act + (m_ice_old - m_ice_new)) / dt;
    }
    real S_eff = fmax(sss, S_ice);
    real salt_flux = (S_eff - S_ice - sss) * (rho_ice / rho_w) * (dv_thermo / dt);

    // Store outputs
    ice_conc_out[idx] = a_out;
    ice_vol_out[idx] = v_out;
    snow_vol_out[idx] = s_out;
    tsfc_out[idx] = Ts_out;
    for (int k = 0; k < nl; ++k) {
        real T_cl = fmin((real)0.0, fmax((real)(-60.0), T_sol[k]));
        T_ice_out[k * n2d + idx] = T_cl * ice_keep + T_f_c * ((real)1.0 - ice_keep);
    }
    albedo_ice[idx] = alb;
    sh_ice[idx] = a_old * sh_f;
    lh_ice[idx] = a_old * lh_f;
    fw_io[idx] = fw_flux;
    salt_io[idx] = salt_flux;
    q_ocn_excess[idx] = q_exc;
    q_sfc_ice_out[idx] = a_old * q_sfc_app;
}
