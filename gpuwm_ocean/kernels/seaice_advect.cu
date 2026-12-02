// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 ArWen contributors
// Written from published papers; not bitwise to MOM6, CICE or any other ocean or sea-ice model.
// Sea-ice transport: smoothed donor-cell advection of concentration, volume, snow and layer
// enthalpy, then an area cap (identity below a concentration of 0.995, tanh to 1 above).
//   Hibler, W. D. III (1979). A dynamic thermodynamic sea ice model. J. Phys. Oceanogr., 9, 815-846.


#ifndef REAL_T
#define REAL_T double
#endif
typedef REAL_T real;

extern "C" __global__ void seaice_advect_ridge(
    const real* __restrict__ ice_conc_in,
    const real* __restrict__ ice_vol_in,
    const real* __restrict__ snow_vol_in,
    const real* __restrict__ T_ice_in,
    const real* __restrict__ u_ice,
    const real* __restrict__ v_ice,
    const real* __restrict__ dx_t,
    const real* __restrict__ dy_t,
    const real* __restrict__ area_t,
    const real* __restrict__ mask_t,
    real* __restrict__ ice_conc_out,
    real* __restrict__ ice_vol_out,
    real* __restrict__ snow_vol_out,
    real* __restrict__ T_ice_out,
    real dt,
    int ny,
    int nx,
    int n_ice,
    int j_offset,
    int j_end)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = j_offset + blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= nx || j >= j_end) return;

    int idx = j * nx + i;
    int n2d = ny * nx;
    real m = mask_t[idx];
    if (m < (real)0.5) {
        ice_conc_out[idx] = (real)0.0;
        ice_vol_out[idx] = (real)0.0;
        snow_vol_out[idx] = (real)0.0;
        for (int k = 0; k < n_ice; ++k) {
            T_ice_out[k * n2d + idx] = (real)0.0;
        }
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

    real m_e = m * mask_t[idx_ip];
    real m_w = m * mask_t[idx_im];
    real m_n = (j < ny - 1) ? (m * mask_t[idx_jp]) : (real)0.0;
    real m_s = (j > 0) ? (m * mask_t[idx_jm]) : (real)0.0;

    // Symmetric face lengths so flux leaving cell == flux entering neighbor
    real L_e = dy_t[j];
    real L_w = dy_t[j];
    real L_n = (real)0.5 * (dx_t[j] + dx_t[jp]);
    real L_s = (real)0.5 * (dx_t[jm] + dx_t[j]);

    // Smooth conservative donor-cell (upwind) face volume transports [m^2/s]
    real u_e = (real)0.5 * (u_ice[idx] + u_ice[idx_ip]) * m_e;
    real u_w = (real)0.5 * (u_ice[idx_im] + u_ice[idx]) * m_w;
    real v_n = (real)0.5 * (v_ice[idx] + v_ice[idx_jp]) * m_n;
    real v_s = (real)0.5 * (v_ice[idx_jm] + v_ice[idx]) * m_s;

    real U_e = u_e * L_e;
    real U_w = u_w * L_w;
    real V_n = v_n * L_n;
    real V_s = v_s * L_s;

    real eps_u = (real)1.0e-4;
    real ee = eps_u * L_e * m_e;
    real ew = eps_u * L_w * m_w;
    real en = eps_u * L_n * m_n;
    real es = eps_u * L_s * m_s;

    real Ue_pos = (real)0.5 * (U_e + sqrt(U_e * U_e + ee * ee));
    real Ue_neg = (real)0.5 * (U_e - sqrt(U_e * U_e + ee * ee));
    real Uw_pos = (real)0.5 * (U_w + sqrt(U_w * U_w + ew * ew));
    real Uw_neg = (real)0.5 * (U_w - sqrt(U_w * U_w + ew * ew));
    real Vn_pos = (real)0.5 * (V_n + sqrt(V_n * V_n + en * en));
    real Vn_neg = (real)0.5 * (V_n - sqrt(V_n * V_n + en * en));
    real Vs_pos = (real)0.5 * (V_s + sqrt(V_s * V_s + es * es));
    real Vs_neg = (real)0.5 * (V_s - sqrt(V_s * V_s + es * es));

    real fac = dt / area_t[idx];

    // Conservative flux divergence for ice_conc, ice_vol, snow_vol
    real a_c = ice_conc_in[idx];
    real a_adv = a_c - fac * (
        (Ue_pos * a_c + Ue_neg * ice_conc_in[idx_ip]) - (Uw_pos * ice_conc_in[idx_im] + Uw_neg * a_c)
      + (Vn_pos * a_c + Vn_neg * ice_conc_in[idx_jp]) - (Vs_pos * ice_conc_in[idx_jm] + Vs_neg * a_c));

    real v_c = ice_vol_in[idx];
    real v_ip = ice_vol_in[idx_ip];
    real v_im = ice_vol_in[idx_im];
    real v_jp = ice_vol_in[idx_jp];
    real v_jm = ice_vol_in[idx_jm];
    real v_adv = v_c - fac * (
        (Ue_pos * v_c + Ue_neg * v_ip) - (Uw_pos * v_im + Uw_neg * v_c)
      + (Vn_pos * v_c + Vn_neg * v_jp) - (Vs_pos * v_jm + Vs_neg * v_c));

    real s_c = snow_vol_in[idx];
    real s_adv = s_c - fac * (
        (Ue_pos * s_c + Ue_neg * snow_vol_in[idx_ip]) - (Uw_pos * snow_vol_in[idx_im] + Uw_neg * s_c)
      + (Vn_pos * s_c + Vn_neg * snow_vol_in[idx_jp]) - (Vs_pos * snow_vol_in[idx_jm] + Vs_neg * s_c));

    real v_pos = fmax((real)0.0, v_adv);
    real s_pos = fmax((real)0.0, s_adv);
    real a_nonneg = fmax((real)0.0, a_adv);

    // Area cap (ridging): identity up to a concentration of 0.995, then tanh to 1. Volume and
    // snow are kept, so thickness grows where the cap acts.
    real a_ridged = (a_nonneg > (real)0.995)
        ? ((real)0.995 + (real)0.005 * tanh((a_nonneg - (real)0.995) / (real)0.005))
        : a_nonneg;

    ice_conc_out[idx] = a_ridged * m;
    ice_vol_out[idx] = v_pos * m;
    snow_vol_out[idx] = s_pos * m;

    // Conservative volume-weighted advection of internal ice layer temperatures E_k = ice_vol * T_ice[k]
    real eps_v = (real)1.0e-6;
    for (int k = 0; k < n_ice; ++k) {
        int off = k * n2d;
        real Tc = T_ice_in[off + idx];
        real Ec = v_c * Tc;
        real E_ip = v_ip * T_ice_in[off + idx_ip];
        real E_im = v_im * T_ice_in[off + idx_im];
        real E_jp = v_jp * T_ice_in[off + idx_jp];
        real E_jm = v_jm * T_ice_in[off + idx_jm];

        real E_adv = Ec - fac * (
            (Ue_pos * Ec + Ue_neg * E_ip) - (Uw_pos * E_im + Uw_neg * Ec)
          + (Vn_pos * Ec + Vn_neg * E_jp) - (Vs_pos * E_jm + Vs_neg * Ec));

        real T_new = (E_adv + eps_v * Tc) / (v_pos + eps_v);
        T_ice_out[off + idx] = fmin((real)0.0, fmax((real)(-60.0), T_new)) * m;
    }
}
