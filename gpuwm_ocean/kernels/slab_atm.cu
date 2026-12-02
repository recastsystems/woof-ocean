// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 ArWen contributors
// Written from published papers; not bitwise to MOM6, CICE or any other ocean or sea-ice model.
// A STAND-IN for an atmosphere, not an atmosphere model: a single-level air slab per cell of a
// Voronoi mesh. Air temperature, humidity and wind relax to fixed target fields (by default
// 2.5, 2.0 and 1.5 days: the parameters air_relax_T_days, air_relax_q_days, air_relax_uv_days),
// take the surface fluxes from the ocean and ice, and mix with neighbours on the cell graph.
//   Large, W. G. and Yeager, S. G. (2004). NCAR/TN-460+STR (the surface flux terms).

#ifndef REAL_T
#define REAL_T double
#endif
typedef REAL_T real;
// Named model parameters (gpuwm_ocean.params): the runtime passes -D only for a value that
// differs from the default written here, so a default build compiles the same tokens as before.
#ifndef OCN_AIR_TAU_T_DAYS
#define OCN_AIR_TAU_T_DAYS 2.5
#endif
#ifndef OCN_AIR_TAU_Q_DAYS
#define OCN_AIR_TAU_Q_DAYS 2.0
#endif
#ifndef OCN_AIR_TAU_UV_DAYS
#define OCN_AIR_TAU_UV_DAYS 1.5
#endif


extern "C" __global__ void slab_atm_step(
    const real* T_atm_in,
    const real* q_atm_in,
    const real* u_atm_in,
    const real* v_atm_in,
    const real* T_sfc_atm,
    const real* albedo_atm,
    const real* sh_atm,
    const real* lh_atm,
    const real* taux_atm,
    const real* tauy_atm,
    const real* swdn_atm,
    const real* lwdn_atm,
    const real* T_eq_atm,
    const real* q_eq_atm,
    const real* u_eq_atm,
    const real* v_eq_atm,
    const real* wet_frac_atm,
    const int* cells_on_cell,
    const int* n_edges_on_cell,
    real* T_atm_out,
    real* q_atm_out,
    real* u_atm_out,
    real* v_atm_out,
    real dt,
    int n_cells,
    int max_edges
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_cells) return;

    const real rho_a = (real)1.225;
    const real cp_a  = (real)1004.5;
    const real lv    = (real)2.5e6;
    const real h_pbl = (real)800.0;
    const real inv_rho_h = (real)1.0 / (rho_a * h_pbl);
    const real inv_heat_cap = (real)1.0 / (rho_a * cp_a * h_pbl);
    const real sigma_sb = (real)5.670374419e-8;
    const real tau_relax_T = (real)86400.0 * (real)OCN_AIR_TAU_T_DAYS;
    const real tau_relax_q = (real)86400.0 * (real)OCN_AIR_TAU_Q_DAYS;
    const real tau_relax_u = (real)86400.0 * (real)OCN_AIR_TAU_UV_DAYS;
    const real k_diff = (real)2.5e-6; // Voronoi graph diffusive mixing rate [1/s]

    real T0 = T_atm_in[c];
    real q0 = q_atm_in[c];
    real u0 = u_atm_in[c];
    real v0 = v_atm_in[c];
    real wf = wet_frac_atm[c];

    // Voronoi graph Laplacian over cellsOnCell (0-based indices)
    int nedges = n_edges_on_cell[c];
    real lap_T = (real)0.0;
    real lap_q = (real)0.0;
    real lap_u = (real)0.0;
    real lap_v = (real)0.0;
    for (int e = 0; e < max_edges; ++e) {
        if (e < nedges) {
            int nb = cells_on_cell[c * max_edges + e];
            if (nb >= 0 && nb < n_cells) {
                lap_T += (T_atm_in[nb] - T0);
                lap_q += (q_atm_in[nb] - q0);
                lap_u += (u_atm_in[nb] - u0);
                lap_v += (v_atm_in[nb] - v0);
            }
        }
    }

    // Radiative feedback from surface skin temp & reflected shortwave
    real Ts = T_sfc_atm[c];
    real alb = albedo_atm[c];
    real lw_up = (real)0.98 * sigma_sb * Ts * Ts * Ts * Ts;
    real rad_abs_pbl = (real)0.15 * (lw_up - lwdn_atm[c]) + (real)0.08 * alb * swdn_atm[c];

    // Surface turbulent sensible, latent, and momentum coupling (weighted by ocean+ice coverage wf)
    real dT_dt = wf * (sh_atm[c] + rad_abs_pbl) * inv_heat_cap
               + (T_eq_atm[c] - T0) / tau_relax_T
               + k_diff * lap_T;
    real dq_dt = wf * (lh_atm[c] / lv) * inv_rho_h
               + (q_eq_atm[c] - q0) / tau_relax_q
               + k_diff * lap_q;
    real du_dt = -wf * taux_atm[c] * inv_rho_h
               + (u_eq_atm[c] - u0) / tau_relax_u
               + k_diff * lap_u;
    real dv_dt = -wf * tauy_atm[c] * inv_rho_h
               + (v_eq_atm[c] - v0) / tau_relax_u
               + k_diff * lap_v;

    real T1 = T0 + dt * dT_dt;
    real q1 = q0 + dt * dq_dt;
    // Smooth positivity floor on specific humidity
    real q_min = (real)1.0e-5;
    if (q1 < q_min) q1 = q_min;

    T_atm_out[c] = T1;
    q_atm_out[c] = q1;
    u_atm_out[c] = u0 + dt * du_dt;
    v_atm_out[c] = v0 + dt * dv_dt;
}
