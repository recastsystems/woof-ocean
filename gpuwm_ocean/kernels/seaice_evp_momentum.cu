// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 ArWen contributors
// Written from published papers; not bitwise to MOM6, CICE or any other ocean or sea-ice model.
// Sea-ice momentum: one elastic-viscous-plastic subcycle on a collocated grid (central
// differences, with a Laplacian filter against grid-scale noise), air and ocean drag, Coriolis
// and sea-surface tilt.
//   Hunke, E. C. and Dukowicz, J. K. (1997). J. Phys. Oceanogr., 27, 1849-1867.
//   Hunke, E. C. and Dukowicz, J. K. (2002). The elastic-viscous-plastic sea ice dynamics model
//     in general orthogonal curvilinear coordinates on a sphere. J. Comput. Phys., 170, 18-38.


#ifndef REAL_T
#define REAL_T double
#endif
typedef REAL_T real;

extern "C" __global__ void seaice_evp_momentum(
    const real* __restrict__ u_ice_in,
    const real* __restrict__ v_ice_in,
    const real* __restrict__ sig11,
    const real* __restrict__ sig22,
    const real* __restrict__ sig12,
    const real* __restrict__ ice_conc,
    const real* __restrict__ ice_vol,
    const real* __restrict__ snow_vol,
    const real* __restrict__ tau_x_ai,
    const real* __restrict__ tau_y_ai,
    const real* __restrict__ u_ocn,
    const real* __restrict__ v_ocn,
    const real* __restrict__ eta,
    const real* __restrict__ dx_t,
    const real* __restrict__ dy_t,
    const real* __restrict__ f_cor,
    const real* __restrict__ mask_t,
    real* __restrict__ u_ice_out,
    real* __restrict__ v_ice_out,
    real* __restrict__ tau_x_io,
    real* __restrict__ tau_y_io,
    real dt_e,
    real dt_full,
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
        u_ice_out[idx] = (real)0.0;
        v_ice_out[idx] = (real)0.0;
        tau_x_io[idx] = (real)0.0;
        tau_y_io[idx] = (real)0.0;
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

    real rho_ice = (real)917.0;
    real rho_sno = (real)330.0;
    real rho_w = (real)1026.0;
    real grav = (real)9.80665;
    real C_io = (real)5.5e-3;
    real u0 = (real)1.0e-2;
    real m_min = (real)10.0;

    real a_cl = fmin((real)1.0, fmax((real)0.0, ice_conc[idx]));
    real v_cl = fmax((real)0.0, ice_vol[idx]);
    real s_cl = fmax((real)0.0, snow_vol[idx]);

    real m_raw = rho_ice * v_cl + rho_sno * s_cl;
    real m_eff = m_raw + m_min;
    real w_ice = a_cl / (a_cl + (real)0.01);

    // Internal stress divergence (dsig11/dx + dsig12/dy, dsig12/dx + dsig22/dy)
    real dsig11_dx = (sig11[idx_ip] * m_ip - sig11[idx_im] * m_im) * inv2dx;
    real dsig12_dy = (sig12[idx_jp] * m_jp - sig12[idx_jm] * m_jm) * inv2dy;
    real dsig12_dx = (sig12[idx_ip] * m_ip - sig12[idx_im] * m_im) * inv2dx;
    real dsig22_dy = (sig22[idx_jp] * m_jp - sig22[idx_jm] * m_jm) * inv2dy;

    real F_int_x = w_ice * (dsig11_dx + dsig12_dy);
    real F_int_y = w_ice * (dsig12_dx + dsig22_dy);

    // Sea-surface tilt -m_ice * g * grad(eta) with zero-gradient coastal BC
    real eta_c = eta[idx];
    real eta_ip = m_ip * eta[idx_ip] + ((real)1.0 - m_ip) * eta_c;
    real eta_im = m_im * eta[idx_im] + ((real)1.0 - m_im) * eta_c;
    real eta_jp = m_jp * eta[idx_jp] + ((real)1.0 - m_jp) * eta_c;
    real eta_jm = m_jm * eta[idx_jm] + ((real)1.0 - m_jm) * eta_c;
    real deta_dx = (eta_ip - eta_im) * inv2dx;
    real deta_dy = (eta_jp - eta_jm) * inv2dy;

    real F_tilt_x = -m_raw * grav * deta_dx;
    real F_tilt_y = -m_raw * grav * deta_dy;

    // Light masked Laplacian filter to damp collocated 2*dx checkerboard modes
    real u_c = u_ice_in[idx];
    real v_c = v_ice_in[idx];
    real dmin_cell = fmin(dx, dy);
    real nu_lap = (real)0.01 * dmin_cell * dmin_cell / dt_full;
    real lap_u = ((u_ice_in[idx_ip] * m_ip - u_c) * m_ip + (u_ice_in[idx_im] * m_im - u_c) * m_im) / (dx * dx)
               + ((u_ice_in[idx_jp] * m_jp - u_c) * m_jp + (u_ice_in[idx_jm] * m_jm - u_c) * m_jm) / (dy * dy);
    real lap_v = ((v_ice_in[idx_ip] * m_ip - v_c) * m_ip + (v_ice_in[idx_im] * m_im - v_c) * m_im) / (dx * dx)
               + ((v_ice_in[idx_jp] * m_jp - v_c) * m_jp + (v_ice_in[idx_jm] * m_jm - v_c) * m_jm) / (dy * dy);
    real F_visc_x = m_eff * nu_lap * lap_u;
    real F_visc_y = m_eff * nu_lap * lap_v;

    // Quadratic ice-ocean drag linearized around current relative velocity
    real uo = u_ocn[idx];
    real vo = v_ocn[idx];
    real du_rel = u_c - uo;
    real dv_rel = v_c - vo;
    real speed = sqrt(du_rel * du_rel + dv_rel * dv_rel + u0 * u0);
    real C_w = a_cl * rho_w * C_io * speed;

    // Semi-implicit 2x2 Coriolis + drag update (Hunke & Dukowicz 1997)
    real inv_dte = (real)1.0 / dt_e;
    real damp_open = ((real)1.0 - a_cl) * m_min * inv_dte;
    real A = m_eff * inv_dte + C_w + damp_open;
    real B = m_eff * f_cor[j];

    real rhs_u = m_eff * inv_dte * u_c + C_w * uo + F_int_x + a_cl * tau_x_ai[idx] + F_tilt_x + F_visc_x;
    real rhs_v = m_eff * inv_dte * v_c + C_w * vo + F_int_y + a_cl * tau_y_ai[idx] + F_tilt_y + F_visc_y;

    real inv_det = (real)1.0 / (A * A + B * B);
    real u_new = (A * rhs_u + B * rhs_v) * inv_det * m;
    real v_new = (-B * rhs_u + A * rhs_v) * inv_det * m;

    u_ice_out[idx] = u_new;
    v_ice_out[idx] = v_new;

    // Equal-and-opposite stress exerted BY ice ON ocean [N/m^2, grid-cell averaged]
    tau_x_io[idx] = C_w * (u_new - uo) * m;
    tau_y_io[idx] = C_w * (v_new - vo) * m;
}
