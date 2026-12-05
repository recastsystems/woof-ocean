// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 ArWen contributors
// Written from published papers; not bitwise to MOM6, CICE or any other ocean or sea-ice model.
// The fast forward path's kernels (experimental, off by default: GPUWM_OCEAN_FAST=1; see
// gpuwm_ocean/fast_forward.py and docs/options.md). Each computes, in float64 throughout, the
// equations of the default kernel named beside it, in a different order: reciprocals of the
// grid's fixed spacings taken once, the column pressure integrated once per column instead of
// once per level, interface quantities shared, the ice-ocean stress and the barotropic
// transports averaged as they are made. The order of the float64 operations differs from the
// default kernels', so the forecast moves at round-off; none of these kernels has a
// tangent-linear or adjoint, and recorded runs never use them.
//   seaice_evp_prep_fast, seaice_evp_stress_fast, seaice_evp_momentum_accum_fast
//                                       seaice_evp_stress, seaice_evp_momentum (and the stress mean)
//   ocean_bt_step_eta_accum_fast, ocean_bt_step_uv_fast
//                                       ocean_bt_step_eta, ocean_bt_step_uv (and the transport means)
//   ocean_baroclinic_mom_u_fast, ocean_baroclinic_mom_v_fast   ocean_baroclinic_mom
//   ocean_kpp_mixing_fast                                       ocean_kpp_mixing
//   ocean_tracer_face_mean_fast, ocean_tracer_face_flux_fast, ocean_tracer_div_w_fast
//                                                               ocean_tracer_adv_horiz
//   ocean_tracer_vert_mix_fast                                  ocean_tracer_vert_mix
//   ocean_polar_filter_vel_band_fast, ocean_polar_filter_tracers_band_fast, ocean_polar_copy_band_fast
//                                       ocean_polar_filter_vel, ocean_polar_filter_tracers (filtered rows only)
//   ocean_fast_bulk_post, ocean_fast_qns_fix, ocean_fast_add_runoff
//                                       the coupling's sign flips, scale and sums (model.py)
// The named parameters' macros (gpuwm_ocean/params.py) keep the default kernels' defaults.

#ifndef REAL_T
#define REAL_T double
#endif
typedef REAL_T real;

#ifndef OCN_VISC_CFL
#define OCN_VISC_CFL 0.025
#endif
#ifndef OCN_KPP_NU_BG
#define OCN_KPP_NU_BG 1.0e-4
#endif
#ifndef OCN_ICE_CP
#define OCN_ICE_CP 20.0
#endif
#ifndef OCN_MAX_NZ
#define OCN_MAX_NZ 32
#endif

// ---------------------------------------------------------------------------
// 1. The coupling's small array operations
// ---------------------------------------------------------------------------
extern "C" __global__ void ocean_fast_bulk_post(
    const real* __restrict__ sh_ocn,
    const real* __restrict__ lh_ocn,
    const real* __restrict__ ch_ice_in,
    real* __restrict__ sh_up,
    real* __restrict__ lh_up,
    real* __restrict__ ch_ice_out,
    real ch_scale,
    int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    sh_up[idx] = -sh_ocn[idx];
    lh_up[idx] = -lh_ocn[idx];
    ch_ice_out[idx] = ch_scale * ch_ice_in[idx];
}

extern "C" __global__ void ocean_fast_qns_fix(
    real* __restrict__ q_ns_tot,
    const real* __restrict__ mg_q_io,
    const real* __restrict__ pre_q_io,
    int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    q_ns_tot[idx] = q_ns_tot[idx] + mg_q_io[idx] - pre_q_io[idx];
}

extern "C" __global__ void ocean_fast_add_runoff(
    const real* __restrict__ fw_in,
    const real* __restrict__ runoff,
    real* __restrict__ fw_out,
    real rho0,
    int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    fw_out[idx] = fw_in[idx] + rho0 * runoff[idx];
}

// ---------------------------------------------------------------------------
// 2. Sea-ice EVP: the subcycles' fixed terms once per step, then stress and momentum
// ---------------------------------------------------------------------------
extern "C" __global__ void seaice_evp_prep_fast(
    const real* __restrict__ ice_conc,
    const real* __restrict__ ice_vol,
    const real* __restrict__ snow_vol,
    const real* __restrict__ tau_x_ai,
    const real* __restrict__ tau_y_ai,
    const real* __restrict__ eta,
    const real* __restrict__ dx_t,
    const real* __restrict__ dy_t,
    const real* __restrict__ mask_t,
    real* __restrict__ P_out,
    real* __restrict__ m_eff_out,
    real* __restrict__ w_ice_out,
    real* __restrict__ fx_const_out,
    real* __restrict__ fy_const_out,
    int ny, int nx)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= nx || j >= ny) return;
    int idx = j * nx + i;
    real m = mask_t[idx];
    if (m < (real)0.5) {
        P_out[idx] = (real)0.0;
        m_eff_out[idx] = (real)10.0;
        w_ice_out[idx] = (real)0.0;
        fx_const_out[idx] = (real)0.0;
        fy_const_out[idx] = (real)0.0;
        return;
    }
    real a_cl = fmin((real)1.0, fmax((real)0.0, ice_conc[idx]));
    real v_cl = fmax((real)0.0, ice_vol[idx]);
    real s_cl = fmax((real)0.0, snow_vol[idx]);

    const real P_star = (real)27500.0;
    const real C_p = (real)OCN_ICE_CP;
    real P = (v_cl > (real)0.0) ? (P_star * v_cl * exp(-C_p * ((real)1.0 - a_cl))) : (real)0.0;
    P_out[idx] = P;

    const real rho_ice = (real)917.0;
    const real rho_sno = (real)330.0;
    const real grav = (real)9.80665;
    const real m_min = (real)10.0;

    real m_raw = rho_ice * v_cl + rho_sno * s_cl;
    m_eff_out[idx] = m_raw + m_min;
    w_ice_out[idx] = (a_cl > (real)0.0) ? (a_cl / (a_cl + (real)0.01)) : (real)0.0;

    real fx = a_cl * tau_x_ai[idx];
    real fy = a_cl * tau_y_ai[idx];
    if (m_raw > (real)0.0) {
        int im = (i == 0) ? (nx - 1) : (i - 1);
        int ip = (i == nx - 1) ? 0 : (i + 1);
        int jm = (j > 0) ? (j - 1) : 0;
        int jp = (j < ny - 1) ? (j + 1) : (ny - 1);
        int idx_im = j * nx + im, idx_ip = j * nx + ip;
        int idx_jm = jm * nx + i, idx_jp = jp * nx + i;
        real m_im = mask_t[idx_im], m_ip = mask_t[idx_ip];
        real m_jm = mask_t[idx_jm], m_jp = mask_t[idx_jp];
        real eta_c = eta[idx];
        real eta_ip = m_ip * eta[idx_ip] + ((real)1.0 - m_ip) * eta_c;
        real eta_im = m_im * eta[idx_im] + ((real)1.0 - m_im) * eta_c;
        real eta_jp = m_jp * eta[idx_jp] + ((real)1.0 - m_jp) * eta_c;
        real eta_jm = m_jm * eta[idx_jm] + ((real)1.0 - m_jm) * eta_c;
        real inv2dx = (real)0.5 / dx_t[j];
        real inv2dy = (real)0.5 / dy_t[j];
        fx = fx - m_raw * grav * ((eta_ip - eta_im) * inv2dx);
        fy = fy - m_raw * grav * ((eta_jp - eta_jm) * inv2dy);
    }
    fx_const_out[idx] = fx;
    fy_const_out[idx] = fy;
}

extern "C" __global__ void seaice_evp_stress_fast(
    const real* __restrict__ u_ice,
    const real* __restrict__ v_ice,
    const real* __restrict__ P_arr,
    const real* __restrict__ sig11_in,
    const real* __restrict__ sig22_in,
    const real* __restrict__ sig12_in,
    const real* __restrict__ inv2dx_t,
    const real* __restrict__ inv2dy_t,
    const real* __restrict__ delta_min_row,
    const real* __restrict__ mask_t,
    real* __restrict__ sig11_out,
    real* __restrict__ sig22_out,
    real* __restrict__ sig12_out,
    real alpha_e,
    real inv_den,
    int ny, int nx)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= nx || j >= ny) return;

    int idx = j * nx + i;
    real m = mask_t[idx];
    if (m < (real)0.5) {
        sig11_out[idx] = (real)0.0;
        sig22_out[idx] = (real)0.0;
        sig12_out[idx] = (real)0.0;
        return;
    }

    real P = P_arr[idx];
    real s11_old = sig11_in[idx];
    real s22_old = sig22_in[idx];
    real s12_old = sig12_in[idx];

    if (P <= (real)0.0) {
        sig11_out[idx] = s11_old * inv_den;
        sig22_out[idx] = s22_old * inv_den;
        sig12_out[idx] = s12_old * inv_den;
        return;
    }

    int im = (i == 0) ? (nx - 1) : (i - 1);
    int ip = (i == nx - 1) ? 0 : (i + 1);
    int jm = (j > 0) ? (j - 1) : 0;
    int jp = (j < ny - 1) ? (j + 1) : (ny - 1);

    int idx_im = j * nx + im, idx_ip = j * nx + ip;
    int idx_jm = jm * nx + i, idx_jp = jp * nx + i;

    real m_im = mask_t[idx_im], m_ip = mask_t[idx_ip];
    real m_jm = mask_t[idx_jm], m_jp = mask_t[idx_jp];

    real inv2dx = inv2dx_t[j];
    real inv2dy = inv2dy_t[j];

    real e11 = (u_ice[idx_ip] * m_ip - u_ice[idx_im] * m_im) * inv2dx;
    real e22 = (v_ice[idx_jp] * m_jp - v_ice[idx_jm] * m_jm) * inv2dy;
    real du_dy = (u_ice[idx_jp] * m_jp - u_ice[idx_jm] * m_jm) * inv2dy;
    real dv_dx = (v_ice[idx_ip] * m_ip - v_ice[idx_im] * m_im) * inv2dx;
    real e12 = (real)0.5 * (du_dy + dv_dx);

    real D_I = e11 + e22;
    real D_T = e11 - e22;
    real D_S = (real)2.0 * e12;
    real dmin_val = delta_min_row[j];
    real Delta = sqrt(D_I * D_I + (real)0.25 * (D_T * D_T + D_S * D_S) + dmin_val * dmin_val);
    real inv_Delta = (real)1.0 / Delta;
    real P_invD = P * inv_Delta;

    real sig_p_eq = P_invD * D_I - P;
    real sig_m_eq = ((real)0.25 * P_invD) * D_T;
    real sig12_eq = ((real)0.25 * P_invD) * e12;

    real sig_p_new = ((s11_old + s22_old) + alpha_e * sig_p_eq) * inv_den;
    real sig_m_new = ((s11_old - s22_old) + alpha_e * sig_m_eq) * inv_den;
    real sig12_new = (s12_old + alpha_e * sig12_eq) * inv_den;

    sig11_out[idx] = (real)0.5 * (sig_p_new + sig_m_new);
    sig22_out[idx] = (real)0.5 * (sig_p_new - sig_m_new);
    sig12_out[idx] = sig12_new;
}

extern "C" __global__ void seaice_evp_momentum_accum_fast(
    const real* __restrict__ u_ice_in,
    const real* __restrict__ v_ice_in,
    const real* __restrict__ sig11,
    const real* __restrict__ sig22,
    const real* __restrict__ sig12,
    const real* __restrict__ ice_conc,
    const real* __restrict__ m_eff_arr,
    const real* __restrict__ w_ice_arr,
    const real* __restrict__ fx_const_arr,
    const real* __restrict__ fy_const_arr,
    const real* __restrict__ u_ocn,
    const real* __restrict__ v_ocn,
    const real* __restrict__ inv2dx_t,
    const real* __restrict__ inv2dy_t,
    const real* __restrict__ inv_dx2_t,
    const real* __restrict__ inv_dy2_t,
    const real* __restrict__ nu_lap_row,
    const real* __restrict__ f_cor,
    const real* __restrict__ mask_t,
    real* __restrict__ u_ice_out,
    real* __restrict__ v_ice_out,
    real* __restrict__ tau_x_acc,
    real* __restrict__ tau_y_acc,
    real inv_dte,
    real c_evp,
    int first_sub,
    int ny, int nx)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= nx || j >= ny) return;

    int idx = j * nx + i;
    real m = mask_t[idx];
    if (m < (real)0.5) {
        u_ice_out[idx] = (real)0.0;
        v_ice_out[idx] = (real)0.0;
        if (first_sub) {
            tau_x_acc[idx] = (real)0.0;
            tau_y_acc[idx] = (real)0.0;
        }
        return;
    }

    int im = (i == 0) ? (nx - 1) : (i - 1);
    int ip = (i == nx - 1) ? 0 : (i + 1);
    int jm = (j > 0) ? (j - 1) : 0;
    int jp = (j < ny - 1) ? (j + 1) : (ny - 1);

    int idx_im = j * nx + im, idx_ip = j * nx + ip;
    int idx_jm = jm * nx + i, idx_jp = jp * nx + i;

    real m_im = mask_t[idx_im], m_ip = mask_t[idx_ip];
    real m_jm = mask_t[idx_jm], m_jp = mask_t[idx_jp];

    real u_c = u_ice_in[idx];
    real v_c = v_ice_in[idx];
    real u_ip = u_ice_in[idx_ip], u_im = u_ice_in[idx_im];
    real u_jp = u_ice_in[idx_jp], u_jm = u_ice_in[idx_jm];
    real v_ip = v_ice_in[idx_ip], v_im = v_ice_in[idx_im];
    real v_jp = v_ice_in[idx_jp], v_jm = v_ice_in[idx_jm];

    real a_cl = fmin((real)1.0, fmax((real)0.0, ice_conc[idx]));
    // Open water at rest with no forcing: the default kernel gives exactly zero here
    if (a_cl <= (real)0.0 && u_c == (real)0.0 && v_c == (real)0.0
        && u_ip == (real)0.0 && u_im == (real)0.0 && u_jp == (real)0.0 && u_jm == (real)0.0
        && v_ip == (real)0.0 && v_im == (real)0.0 && v_jp == (real)0.0 && v_jm == (real)0.0
        && fx_const_arr[idx] == (real)0.0 && fy_const_arr[idx] == (real)0.0) {
        u_ice_out[idx] = (real)0.0;
        v_ice_out[idx] = (real)0.0;
        if (first_sub) {
            tau_x_acc[idx] = (real)0.0;
            tau_y_acc[idx] = (real)0.0;
        }
        return;
    }

    real inv2dx = inv2dx_t[j];
    real inv2dy = inv2dy_t[j];
    real inv_dx2 = inv_dx2_t[j];
    real inv_dy2 = inv_dy2_t[j];

    real m_eff = m_eff_arr[idx];
    real w_ice = w_ice_arr[idx];

    real F_int_x = (real)0.0;
    real F_int_y = (real)0.0;
    if (w_ice > (real)0.0) {
        real dsig11_dx = (sig11[idx_ip] * m_ip - sig11[idx_im] * m_im) * inv2dx;
        real dsig12_dy = (sig12[idx_jp] * m_jp - sig12[idx_jm] * m_jm) * inv2dy;
        real dsig12_dx = (sig12[idx_ip] * m_ip - sig12[idx_im] * m_im) * inv2dx;
        real dsig22_dy = (sig22[idx_jp] * m_jp - sig22[idx_jm] * m_jm) * inv2dy;
        F_int_x = w_ice * (dsig11_dx + dsig12_dy);
        F_int_y = w_ice * (dsig12_dx + dsig22_dy);
    }

    real lap_u = ((u_ip * m_ip - u_c) * m_ip + (u_im * m_im - u_c) * m_im) * inv_dx2
               + ((u_jp * m_jp - u_c) * m_jp + (u_jm * m_jm - u_c) * m_jm) * inv_dy2;
    real lap_v = ((v_ip * m_ip - v_c) * m_ip + (v_im * m_im - v_c) * m_im) * inv_dx2
               + ((v_jp * m_jp - v_c) * m_jp + (v_jm * m_jm - v_c) * m_jm) * inv_dy2;
    real mn = m_eff * nu_lap_row[j];
    real F_visc_x = mn * lap_u;
    real F_visc_y = mn * lap_v;

    const real rho_w_Cio = (real)1026.0 * (real)5.5e-3;
    const real u0_sq = (real)1.0e-4;
    const real m_min = (real)10.0;

    real uo = u_ocn[idx];
    real vo = v_ocn[idx];
    real C_w = (real)0.0;
    if (a_cl > (real)0.0) {
        real du_rel = u_c - uo;
        real dv_rel = v_c - vo;
        real speed = sqrt(du_rel * du_rel + dv_rel * dv_rel + u0_sq);
        C_w = a_cl * rho_w_Cio * speed;
    }

    real damp_open = ((real)1.0 - a_cl) * m_min * inv_dte;
    real A = m_eff * inv_dte + C_w + damp_open;
    real B = m_eff * f_cor[j];

    real rhs_u = m_eff * inv_dte * u_c + C_w * uo + F_int_x + fx_const_arr[idx] + F_visc_x;
    real rhs_v = m_eff * inv_dte * v_c + C_w * vo + F_int_y + fy_const_arr[idx] + F_visc_y;

    real inv_det = (real)1.0 / (A * A + B * B);
    real u_new = (A * rhs_u + B * rhs_v) * inv_det;
    real v_new = (-B * rhs_u + A * rhs_v) * inv_det;

    u_ice_out[idx] = u_new;
    v_ice_out[idx] = v_new;

    real tx = C_w * (u_new - uo) * c_evp;
    real ty = C_w * (v_new - vo) * c_evp;
    if (first_sub) {
        tau_x_acc[idx] = tx;
        tau_y_acc[idx] = ty;
    } else {
        tau_x_acc[idx] = tau_x_acc[idx] + tx;
        tau_y_acc[idx] = tau_y_acc[idx] + ty;
    }
}

// ---------------------------------------------------------------------------
// 3. Barotropic substeps with the transport means accumulated as they run
// ---------------------------------------------------------------------------
extern "C" __global__ void ocean_bt_step_eta_accum_fast(
    const real* __restrict__ eta_in,
    const real* __restrict__ ubt,
    const real* __restrict__ vbt,
    const real* __restrict__ dy_t,
    const real* __restrict__ dx_v,
    const real* __restrict__ face_u,
    const real* __restrict__ face_v,
    const real* __restrict__ inv_area_t,
    const real* __restrict__ mask_t,
    const real* __restrict__ fw,
    real* __restrict__ eta_out,
    real* __restrict__ ubt_acc,
    real* __restrict__ vbt_acc,
    real dt_bt,
    real dt_bt_inv_rho0,
    real c_bt,
    int first_sub,
    int ny, int nx)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= nx || j >= ny) return;

    int idx2 = j * nx + i;
    real u_c = ubt[idx2];
    real v_c = vbt[idx2];
    if (first_sub) {
        ubt_acc[idx2] = c_bt * u_c;
        vbt_acc[idx2] = c_bt * v_c;
    } else {
        ubt_acc[idx2] = ubt_acc[idx2] + c_bt * u_c;
        vbt_acc[idx2] = vbt_acc[idx2] + c_bt * v_c;
    }

    if (mask_t[idx2] <= (real)0.5) {
        eta_out[idx2] = (real)0.0;
        return;
    }

    int im1 = (i == 0) ? (nx - 1) : (i - 1);
    int idx_w = j * nx + im1;

    real dy = dy_t[j];
    real fx_e = u_c * dy * face_u[idx2];
    real fx_w = ubt[idx_w] * dy * face_u[idx_w];
    real fy_n = v_c * dx_v[j] * face_v[idx2];
    real fy_s = (real)0.0;
    if (j > 0) {
        int idx_s = (j - 1) * nx + i;
        fy_s = vbt[idx_s] * dx_v[j - 1] * face_v[idx_s];
    }

    real div_uv = ((fx_e - fx_w) + (fy_n - fy_s)) * inv_area_t[idx2];
    eta_out[idx2] = eta_in[idx2] - dt_bt * div_uv + dt_bt_inv_rho0 * fw[idx2];
}

extern "C" __global__ void ocean_bt_step_uv_fast(
    const real* __restrict__ ubt_in,
    const real* __restrict__ vbt_in,
    const real* __restrict__ eta,
    const real* __restrict__ fu_bt,
    const real* __restrict__ fv_bt,
    const real* __restrict__ H,
    const real* __restrict__ inv_dx_t,
    const real* __restrict__ inv_dy_v,
    const real* __restrict__ a_u_row,
    const real* __restrict__ inv_cor_u_row,
    const real* __restrict__ a_v_row,
    const real* __restrict__ inv_cor_v_row,
    const real* __restrict__ mask_u,
    const real* __restrict__ mask_v,
    const real* __restrict__ face_u,
    const real* __restrict__ face_v,
    const real* __restrict__ strait_k_u,
    const real* __restrict__ strait_k_v,
    real* __restrict__ ubt_out,
    real* __restrict__ vbt_out,
    real dt_bt,
    real grav,
    real damp,
    int ny, int nx)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= nx || j >= ny) return;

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

    real H_c = H[idx2];
    real eta_c = eta[idx2];

    if (mask_u[idx2] > (real)0.5) {
        real H_u = (real)0.5 * (H_c + H[idx_e]);
        real vbt_at_u = (real)0.25 * (face_v[idx2] * vbt_in[idx2] + face_v[idx_e] * vbt_in[idx_e]
                                    + face_v[idx_s] * vbt_in[idx_s] + face_v[idx_se] * vbt_in[idx_se]);
        real pgf_bt = -grav * H_u * (eta[idx_e] - eta_c) * inv_dx_t[j];
        real u_in = ubt_in[idx2];
        real ubt_rot = (u_in + a_u_row[j] * vbt_at_u) * inv_cor_u_row[j];
        real val = (ubt_rot + dt_bt * (pgf_bt + fu_bt[idx2])) * damp;
        real kc_u = strait_k_u[idx2];
        if (kc_u > (real)0.0) {
            real spd_u = fabs(u_in) / H_u;
            val = val / ((real)1.0 + dt_bt * kc_u * spd_u);
        }
        ubt_out[idx2] = val;
    } else {
        ubt_out[idx2] = (real)0.0;
    }

    if (mask_v[idx2] > (real)0.5) {
        real H_v = (real)0.5 * (H_c + H[idx_n]);
        real ubt_at_v = (real)0.25 * (face_u[idx2] * ubt_in[idx2] + face_u[idx_w] * ubt_in[idx_w]
                                    + face_u[idx_n] * ubt_in[idx_n] + face_u[idx_nw] * ubt_in[idx_nw]);
        real pgf_bt = -grav * H_v * (eta[idx_n] - eta_c) * inv_dy_v[j];
        real v_in = vbt_in[idx2];
        real vbt_rot = (v_in - a_v_row[j] * ubt_at_v) * inv_cor_v_row[j];
        real val = (vbt_rot + dt_bt * (pgf_bt + fv_bt[idx2])) * damp;
        real kc_v = strait_k_v[idx2];
        if (kc_v > (real)0.0) {
            real spd_v = fabs(v_in) / H_v;
            val = val / ((real)1.0 + dt_bt * kc_v * spd_v);
        }
        vbt_out[idx2] = val;
    } else {
        vbt_out[idx2] = (real)0.0;
    }
}

// ---------------------------------------------------------------------------
// 4. Baroclinic momentum, u and v in separate kernels:
//    reciprocals of the level spacings shared in the block
//    the column pressure integrated once per column; the tridiagonal solve built as it goes
// ---------------------------------------------------------------------------
__device__ __forceinline__ void ocn_build_profile_cum(
    const real* __restrict__ phi_p,
    int idx2, int stride,
    real H_col, real inv_H,
    const real* __restrict__ s_dzf,
    const real* __restrict__ s_inv_dzf,
    const real* __restrict__ s_zfc,
    const real* __restrict__ s_dzc,
    const real* __restrict__ s_inv_dzc,
    int nz,
    real* q, real* d, real* P_cum)
{
    real phi_prev = phi_p[idx2];
    real q_prev = phi_prev * inv_H * ((real)2.0 * s_inv_dzf[0]);
    q[0] = q_prev;
    for (int k = 1; k < nz; ++k) {
        real phi_k = phi_p[k * stride + idx2];
        real q_k = ((real)2.0 * (phi_k - phi_prev) * inv_H - q_prev * s_dzf[k - 1]) * s_inv_dzf[k];
        q[k] = q_k;
        phi_prev = phi_k;
        q_prev = q_k;
    }
    for (int k = 0; k < nz - 1; ++k) {
        d[k] = (q[k + 1] - q[k]) * inv_H * s_inv_dzc[k];
    }
    d[nz - 1] = d[nz - 2];

    real z0 = H_col * s_zfc[0];
    real p = q[0] * z0 - (real)0.5 * d[0] * z0 * z0;
    P_cum[0] = p;
    for (int k = 0; k < nz - 1; ++k) {
        real h = H_col * s_dzc[k];
        p = p + q[k] * h + (real)0.5 * d[k] * h * h;
        P_cum[k + 1] = p;
    }
}

__device__ __forceinline__ void ocn_eval_p_rho_cursor(
    real zb, real H_col,
    const real* __restrict__ s_zfc,
    const real* q, const real* d, const real* P_cum,
    int nz, int& jc,
    real& p_out, real& rho_out)
{
    real z0 = H_col * s_zfc[0];
    if (zb <= z0) {
        real a = fmax(zb, (real)0.0);
        real b = a - z0;
        p_out = q[0] * a + d[0] * (real)0.5 * (b * b - z0 * z0);
        rho_out = q[0] + d[0] * (zb - z0);
        return;
    }
    while (jc < nz - 1 && zb > H_col * s_zfc[jc + 1]) {
        ++jc;
    }
    real zj = H_col * s_zfc[jc];
    real t = zb - zj;
    p_out = P_cum[jc] + q[jc] * t + (real)0.5 * d[jc] * t * t;
    rho_out = q[jc] + d[jc] * t;
}

extern "C" __global__ __launch_bounds__(128) void ocean_baroclinic_mom_u_fast(
    const real* __restrict__ u_in,
    const real* __restrict__ v_in,
    const real* __restrict__ phi_p,
    const real* __restrict__ Kv,
    const real* __restrict__ tau_x,
    const real* __restrict__ H,
    const real* __restrict__ dz_frac,
    const real* __restrict__ dx_t,
    const real* __restrict__ dy_t,
    const real* __restrict__ f_cor,
    const real* __restrict__ mask_u,
    const real* __restrict__ face_u,
    const real* __restrict__ face_z_u,
    const real* __restrict__ face_z_v,
    const real* __restrict__ strait_k_u,
    real* __restrict__ u_out,
    real* __restrict__ fu_bt,
    int nz, int ny, int nx,
    real dt, real rho0, real Ah, real cd_bot, real u_tide)
{
    __shared__ real s_dzf[OCN_MAX_NZ];
    __shared__ real s_inv_dzf[OCN_MAX_NZ];
    __shared__ real s_zfc[OCN_MAX_NZ];
    __shared__ real s_dzc[OCN_MAX_NZ];
    __shared__ real s_inv_dzc[OCN_MAX_NZ];
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    if (tid == 0) {
        real zacc = (real)0.0;
        for (int k = 0; k < nz; ++k) {
            real d = dz_frac[k];
            s_dzf[k] = d;
            s_inv_dzf[k] = (real)1.0 / d;
            s_zfc[k] = zacc + (real)0.5 * d;
            zacc += d;
        }
        for (int k = 0; k < nz - 1; ++k) {
            real dc = s_zfc[k + 1] - s_zfc[k];
            s_dzc[k] = dc;
            s_inv_dzc[k] = (real)1.0 / dc;
        }
    }
    __syncthreads();

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= nx || j >= ny) return;

    int idx2 = j * nx + i;
    int stride = ny * nx;
    if (mask_u[idx2] <= (real)0.5) {
        for (int k = 0; k < nz; ++k) u_out[k * stride + idx2] = (real)0.0;
        fu_bt[idx2] = (real)0.0;
        return;
    }

    int im1 = (i == 0) ? (nx - 1) : (i - 1);
    int ip1 = (i + 1 == nx) ? 0 : (i + 1);
    int jm1 = (j == 0) ? 0 : (j - 1);
    int jp1 = (j + 1 == ny) ? (ny - 1) : (j + 1);
    int idx_e = j * nx + ip1, idx_w = j * nx + im1;
    int idx_n = jp1 * nx + i, idx_s = jm1 * nx + i, idx_se = jm1 * nx + ip1;

    real H_c = H[idx2];
    real H_e = H[idx_e];
    real H_u = (real)0.5 * (H_c + H_e);
    real inv_Hc = (real)1.0 / H_c;
    real inv_He = (real)1.0 / H_e;
    real inv_Hu = (real)1.0 / H_u;
    real dx_u = dx_t[j];
    real dy_u = dy_t[j];
    real inv_dx2 = (real)1.0 / (dx_u * dx_u);
    real inv_dy2 = (real)1.0 / (dy_u * dy_u);
    real inv_rho0 = (real)1.0 / rho0;
    real inv_rho0_dx = inv_rho0 / dx_u;
    real kc_u = strait_k_u[idx2];
    real a_cor_u = f_cor[j] * dt;
    real inv_cor_u = (real)1.0 / ((real)1.0 + (real)0.5 * a_cor_u * a_cor_u);
    real tau_xu = (real)0.5 * (tau_x[idx2] + tau_x[idx_e]);
    real Ah_x_inv = fmin(Ah, (real)OCN_VISC_CFL * dx_u * dx_u / dt) * inv_dx2;
    real Ah_y_inv = fmin(Ah, (real)OCN_VISC_CFL * dy_u * dy_u / dt) * inv_dy2;
    real inv_su = (real)1.0 / face_u[idx2];

    real qc[OCN_MAX_NZ], dqc[OCN_MAX_NZ], Pc[OCN_MAX_NZ];
    real qo[OCN_MAX_NZ], dqo[OCN_MAX_NZ], Po[OCN_MAX_NZ];
    ocn_build_profile_cum(phi_p, idx2, stride, H_c, inv_Hc, s_dzf, s_inv_dzf, s_zfc, s_dzc, s_inv_dzc, nz, qc, dqc, Pc);
    ocn_build_profile_cum(phi_p, idx_e, stride, H_e, inv_He, s_dzf, s_inv_dzf, s_zfc, s_dzc, s_inv_dzc, nz, qo, dqo, Po);

    real cp_arr[OCN_MAX_NZ], dp_arr[OCN_MAX_NZ];
    real zl = fmin(H_c, H_e) * s_zfc[nz - 1];
    real wz0 = face_z_u[idx2] * inv_su;
    real fu_int = wz0 * tau_xu * inv_rho0;
    real speed_bot_u = (real)0.0;
    real wz_bot = (real)0.0;

    int jc = 0, jo = 0;
    real kv_up_div_dzm = (real)0.0;
    real cp_prev = (real)0.0, dp_prev = (real)0.0;

    for (int k = 0; k < nz; ++k) {
        int base = k * stride;
        real dzf = s_dzf[k];
        real dzk = H_u * dzf;
        real inv_dzk = inv_Hu * s_inv_dzf[k];
        real wz_k = face_z_u[base + idx2] * inv_su;
        if (k == nz - 1) wz_bot = wz_k;

        real uc = u_in[base + idx2];
        real ue = u_in[base + idx_e];
        real uw = u_in[base + idx_w];
        real un = u_in[base + idx_n];
        real us = u_in[base + idx_s];

        real v_at_u = (real)0.25 * (face_z_v[base + idx2] * v_in[base + idx2] + face_z_v[base + idx_e] * v_in[base + idx_e]
                                  + face_z_v[base + idx_s] * v_in[base + idx_s] + face_z_v[base + idx_se] * v_in[base + idx_se]);

        real zt = H_u * s_zfc[k];
        real zb = fmin(zt, zl);
        real pc_val, rc_val, po_val, ro_val;
        ocn_eval_p_rho_cursor(zb, H_c, s_zfc, qc, dqc, Pc, nz, jc, pc_val, rc_val);
        ocn_eval_p_rho_cursor(zb, H_e, s_zfc, qo, dqo, Po, nz, jo, po_val, ro_val);
        real dp_const_z = (po_val - pc_val) + (ro_val - rc_val) * (zt - zb);
        real pgf = -dp_const_z * inv_rho0_dx;

        real visc = Ah_x_inv * (ue - (real)2.0 * uc + uw) + Ah_y_inv * (un - (real)2.0 * uc + us);
        real sfc = (k == 0) ? (tau_xu * inv_dzk * inv_rho0) : (real)0.0;
        real u_rot = (uc + a_cor_u * v_at_u) * inv_cor_u;
        real rhs_k = u_rot + dt * (pgf + visc + sfc);
        fu_int = fu_int + (wz_k * dzk) * pgf;

        real a_k = (k > 0) ? (-dt * kv_up_div_dzm * inv_dzk) : (real)0.0;
        real c_k = (real)0.0;
        if (k < nz - 1) {
            real kv_dn = (real)0.5 * (Kv[base + idx2] + Kv[base + idx_e]);
            real kv_dn_div_dzp = kv_dn * inv_Hu * s_inv_dzc[k];
            c_k = -dt * kv_dn_div_dzp * inv_dzk;
            kv_up_div_dzm = kv_dn_div_dzp;
        }
        real b_k = (real)1.0 - a_k - c_k + dt * kc_u * fabs(uc);
        if (k == nz - 1) {
            speed_bot_u = sqrt(uc * uc + v_at_u * v_at_u + u_tide * u_tide);
            b_k = b_k + dt * cd_bot * speed_bot_u * inv_dzk;
        }
        real open_k = (wz_k > (real)0.0) ? (real)1.0 : (real)0.0;
        rhs_k = open_k * rhs_k;
        a_k = open_k * a_k;
        b_k = open_k * b_k + ((real)1.0 - open_k);
        c_k = open_k * c_k;

        real denom = (k == 0) ? b_k : (b_k - a_k * cp_prev);
        real inv_denom = (real)1.0 / denom;
        cp_prev = c_k * inv_denom;
        dp_prev = (k == 0) ? (rhs_k * inv_denom) : ((rhs_k - a_k * dp_prev) * inv_denom);
        cp_arr[k] = cp_prev;
        dp_arr[k] = dp_prev;
    }

    real sol_next = dp_arr[nz - 1];
    real sol_bot = sol_next;
    u_out[(nz - 1) * stride + idx2] = sol_next;
    for (int k = nz - 2; k >= 0; --k) {
        sol_next = dp_arr[k] - cp_arr[k] * sol_next;
        u_out[k * stride + idx2] = sol_next;
    }
    fu_bt[idx2] = fu_int - (wz_bot * cd_bot) * speed_bot_u * sol_bot;
}

extern "C" __global__ __launch_bounds__(128) void ocean_baroclinic_mom_v_fast(
    const real* __restrict__ u_in,
    const real* __restrict__ v_in,
    const real* __restrict__ phi_p,
    const real* __restrict__ Kv,
    const real* __restrict__ tau_y,
    const real* __restrict__ H,
    const real* __restrict__ dz_frac,
    const real* __restrict__ dy_t,
    const real* __restrict__ dx_v,
    const real* __restrict__ f_cor,
    const real* __restrict__ mask_v,
    const real* __restrict__ face_v,
    const real* __restrict__ face_z_u,
    const real* __restrict__ face_z_v,
    const real* __restrict__ strait_k_v,
    real* __restrict__ v_out,
    real* __restrict__ fv_bt,
    int nz, int ny, int nx,
    real dt, real rho0, real Ah, real cd_bot, real u_tide)
{
    __shared__ real s_dzf[OCN_MAX_NZ];
    __shared__ real s_inv_dzf[OCN_MAX_NZ];
    __shared__ real s_zfc[OCN_MAX_NZ];
    __shared__ real s_dzc[OCN_MAX_NZ];
    __shared__ real s_inv_dzc[OCN_MAX_NZ];
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    if (tid == 0) {
        real zacc = (real)0.0;
        for (int k = 0; k < nz; ++k) {
            real d = dz_frac[k];
            s_dzf[k] = d;
            s_inv_dzf[k] = (real)1.0 / d;
            s_zfc[k] = zacc + (real)0.5 * d;
            zacc += d;
        }
        for (int k = 0; k < nz - 1; ++k) {
            real dc = s_zfc[k + 1] - s_zfc[k];
            s_dzc[k] = dc;
            s_inv_dzc[k] = (real)1.0 / dc;
        }
    }
    __syncthreads();

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= nx || j >= ny) return;

    int idx2 = j * nx + i;
    int stride = ny * nx;
    if (mask_v[idx2] <= (real)0.5) {
        for (int k = 0; k < nz; ++k) v_out[k * stride + idx2] = (real)0.0;
        fv_bt[idx2] = (real)0.0;
        return;
    }

    int im1 = (i == 0) ? (nx - 1) : (i - 1);
    int ip1 = (i + 1 == nx) ? 0 : (i + 1);
    int jm1 = (j == 0) ? 0 : (j - 1);
    int jp1 = (j + 1 == ny) ? (ny - 1) : (j + 1);
    int idx_e = j * nx + ip1, idx_w = j * nx + im1;
    int idx_n = jp1 * nx + i, idx_s = jm1 * nx + i, idx_nw = jp1 * nx + im1;

    real H_c = H[idx2];
    real H_n = H[idx_n];
    real H_v = (real)0.5 * (H_c + H_n);
    real inv_Hc = (real)1.0 / H_c;
    real inv_Hn = (real)1.0 / H_n;
    real inv_Hv = (real)1.0 / H_v;
    real dx_vl = dx_v[j];
    real dy_v = (real)0.5 * (dy_t[j] + dy_t[jp1]);
    real inv_dx2 = (real)1.0 / (dx_vl * dx_vl);
    real inv_dy2 = (real)1.0 / (dy_v * dy_v);
    real inv_rho0 = (real)1.0 / rho0;
    real inv_rho0_dy = inv_rho0 / dy_v;
    real kc_v = strait_k_v[idx2];
    real f_v = (real)0.5 * (f_cor[j] + f_cor[jp1]);
    real a_cor_v = f_v * dt;
    real inv_cor_v = (real)1.0 / ((real)1.0 + (real)0.5 * a_cor_v * a_cor_v);
    real tau_yv = (real)0.5 * (tau_y[idx2] + tau_y[idx_n]);
    real Ah_x_inv = fmin(Ah, (real)OCN_VISC_CFL * dx_vl * dx_vl / dt) * inv_dx2;
    real Ah_y_inv = fmin(Ah, (real)OCN_VISC_CFL * dy_v * dy_v / dt) * inv_dy2;
    real inv_sv = (real)1.0 / face_v[idx2];

    real qc[OCN_MAX_NZ], dqc[OCN_MAX_NZ], Pc[OCN_MAX_NZ];
    real qo[OCN_MAX_NZ], dqo[OCN_MAX_NZ], Po[OCN_MAX_NZ];
    ocn_build_profile_cum(phi_p, idx2, stride, H_c, inv_Hc, s_dzf, s_inv_dzf, s_zfc, s_dzc, s_inv_dzc, nz, qc, dqc, Pc);
    ocn_build_profile_cum(phi_p, idx_n, stride, H_n, inv_Hn, s_dzf, s_inv_dzf, s_zfc, s_dzc, s_inv_dzc, nz, qo, dqo, Po);

    real cp_arr[OCN_MAX_NZ], dp_arr[OCN_MAX_NZ];
    real zl = fmin(H_c, H_n) * s_zfc[nz - 1];
    real wz0 = face_z_v[idx2] * inv_sv;
    real fv_int = wz0 * tau_yv * inv_rho0;
    real speed_bot_v = (real)0.0;
    real wz_bot = (real)0.0;

    int jc = 0, jo = 0;
    real kv_up_div_dzm = (real)0.0;
    real cp_prev = (real)0.0, dp_prev = (real)0.0;

    for (int k = 0; k < nz; ++k) {
        int base = k * stride;
        real dzf = s_dzf[k];
        real dzk = H_v * dzf;
        real inv_dzk = inv_Hv * s_inv_dzf[k];
        real wz_k = face_z_v[base + idx2] * inv_sv;
        if (k == nz - 1) wz_bot = wz_k;

        real vc = v_in[base + idx2];
        real ve = v_in[base + idx_e];
        real vw = v_in[base + idx_w];
        real vn = v_in[base + idx_n];
        real vs = v_in[base + idx_s];

        real u_at_v = (real)0.25 * (face_z_u[base + idx2] * u_in[base + idx2] + face_z_u[base + idx_w] * u_in[base + idx_w]
                                  + face_z_u[base + idx_n] * u_in[base + idx_n] + face_z_u[base + idx_nw] * u_in[base + idx_nw]);

        real zt = H_v * s_zfc[k];
        real zb = fmin(zt, zl);
        real pc_val, rc_val, po_val, ro_val;
        ocn_eval_p_rho_cursor(zb, H_c, s_zfc, qc, dqc, Pc, nz, jc, pc_val, rc_val);
        ocn_eval_p_rho_cursor(zb, H_n, s_zfc, qo, dqo, Po, nz, jo, po_val, ro_val);
        real dp_const_z = (po_val - pc_val) + (ro_val - rc_val) * (zt - zb);
        real pgf = -dp_const_z * inv_rho0_dy;

        real visc = Ah_x_inv * (ve - (real)2.0 * vc + vw) + Ah_y_inv * (vn - (real)2.0 * vc + vs);
        real sfc = (k == 0) ? (tau_yv * inv_dzk * inv_rho0) : (real)0.0;
        real v_rot = (vc - a_cor_v * u_at_v) * inv_cor_v;
        real rhs_k = v_rot + dt * (pgf + visc + sfc);
        fv_int = fv_int + (wz_k * dzk) * pgf;

        real a_k = (k > 0) ? (-dt * kv_up_div_dzm * inv_dzk) : (real)0.0;
        real c_k = (real)0.0;
        if (k < nz - 1) {
            real kv_dn = (real)0.5 * (Kv[base + idx2] + Kv[base + idx_n]);
            real kv_dn_div_dzp = kv_dn * inv_Hv * s_inv_dzc[k];
            c_k = -dt * kv_dn_div_dzp * inv_dzk;
            kv_up_div_dzm = kv_dn_div_dzp;
        }
        real b_k = (real)1.0 - a_k - c_k + dt * kc_v * fabs(vc);
        if (k == nz - 1) {
            speed_bot_v = sqrt(u_at_v * u_at_v + vc * vc + u_tide * u_tide);
            b_k = b_k + dt * cd_bot * speed_bot_v * inv_dzk;
        }
        real open_k = (wz_k > (real)0.0) ? (real)1.0 : (real)0.0;
        rhs_k = open_k * rhs_k;
        a_k = open_k * a_k;
        b_k = open_k * b_k + ((real)1.0 - open_k);
        c_k = open_k * c_k;

        real denom = (k == 0) ? b_k : (b_k - a_k * cp_prev);
        real inv_denom = (real)1.0 / denom;
        cp_prev = c_k * inv_denom;
        dp_prev = (k == 0) ? (rhs_k * inv_denom) : ((rhs_k - a_k * dp_prev) * inv_denom);
        cp_arr[k] = cp_prev;
        dp_arr[k] = dp_prev;
    }

    real sol_next = dp_arr[nz - 1];
    real sol_bot = sol_next;
    v_out[(nz - 1) * stride + idx2] = sol_next;
    for (int k = nz - 2; k >= 0; --k) {
        sol_next = dp_arr[k] - cp_arr[k] * sol_next;
        v_out[k * stride + idx2] = sol_next;
    }
    fv_bt[idx2] = fv_int - (wz_bot * cd_bot) * speed_bot_v * sol_bot;
}

// ---------------------------------------------------------------------------
// 5. KPP mixing: each interface's level range found once
// ---------------------------------------------------------------------------
__device__ __forceinline__ void kpp_vel_scales_fast(
    real sigma_h, real ustar, real u3, real inv_u3, real bflux, real& w_m, real& w_s)
{
    const real VK = (real)0.4;
    const real ZETA_M = (real)(-0.2);
    const real A_M = (real)1.26;
    const real C_M = (real)8.38;
    const real ZETA_S = (real)(-1.0);
    const real A_S = (real)(-28.86);
    const real C_S = (real)98.96;

    real kb = VK * sigma_h * bflux;
    real zeta = kb * inv_u3;
    if (zeta >= (real)0.0) {
        real ws_st = VK * ustar / ((real)1.0 + (real)5.0 * zeta);
        w_m = fmax(ws_st, (real)1.0e-10);
        w_s = w_m;
    } else {
        if (zeta > ZETA_M) {
            real fac = (real)1.0 - (real)16.0 * zeta;
            w_m = VK * ustar * sqrt(sqrt(fac));
        } else {
            w_m = VK * cbrt(A_M * u3 - C_M * kb);
        }
        if (zeta > ZETA_S) {
            real fac = (real)1.0 - (real)16.0 * zeta;
            w_s = VK * ustar * sqrt(fac);
        } else {
            w_s = VK * cbrt(A_S * u3 - C_S * kb);
        }
        w_m = fmax(w_m, (real)1.0e-10);
        w_s = fmax(w_s, (real)1.0e-10);
    }
}

extern "C" __global__ __launch_bounds__(128) void ocean_kpp_mixing_fast(
    const real* __restrict__ T,
    const real* __restrict__ S,
    const real* __restrict__ u,
    const real* __restrict__ v,
    const real* __restrict__ rho,
    const real* __restrict__ drho_dT,
    const real* __restrict__ drho_dS,
    const real* __restrict__ tau_x,
    const real* __restrict__ tau_y,
    const real* __restrict__ q_sw,
    const real* __restrict__ q_ns,
    const real* __restrict__ fw,
    const real* __restrict__ salt_flx,
    const real* __restrict__ H,
    const real* __restrict__ dz_frac,
    const real* __restrict__ f_cor,
    const real* __restrict__ mask_t,
    real* __restrict__ Kv,
    real* __restrict__ Kt,
    real* __restrict__ hbl,
    real* __restrict__ ghat_T,
    real* __restrict__ ghat_S,
    int nz, int ny, int nx,
    real rho0, real cp0, real grav)
{
    __shared__ real s_dzf[OCN_MAX_NZ];
    __shared__ real s_zfc[OCN_MAX_NZ];
    __shared__ real s_zwf[OCN_MAX_NZ];
    __shared__ real s_inv_dzc[OCN_MAX_NZ];
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    if (tid == 0) {
        real zacc = (real)0.0;
        for (int k = 0; k < nz; ++k) {
            real d = dz_frac[k];
            s_dzf[k] = d;
            s_zfc[k] = zacc + (real)0.5 * d;
            zacc += d;
            s_zwf[k] = zacc;
        }
        for (int k = 0; k < nz - 1; ++k) {
            s_inv_dzc[k] = (real)1.0 / (s_zfc[k + 1] - s_zfc[k]);
        }
    }
    __syncthreads();

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= nx || j >= ny) return;

    int idx2 = j * nx + i;
    int stride = ny * nx;
    if (mask_t[idx2] <= (real)0.5) {
        hbl[idx2] = (real)0.0;
        for (int k = 0; k < nz; ++k) {
            int idx3 = k * stride + idx2;
            Kv[idx3] = (real)0.0;
            Kt[idx3] = (real)0.0;
            ghat_T[idx3] = (real)0.0;
            ghat_S[idx3] = (real)0.0;
        }
        return;
    }

    const real VK = (real)0.4;
    const real RIC = (real)0.3;
    const real EPS = (real)0.1;
    const real VT_COEFF = (real)4.738751116968196;
    const real CS_NONLOCAL = (real)6.32751549451471;
    const real NU0 = (real)5.0e-3;
    const real RI0 = (real)0.7;
    const real INV_RI0 = (real)1.0 / (real)0.7;
    const real KAPPA_CONV = (real)0.1;
    const real KAPPA_BG = (real)1.0e-5;
    const real SHEAR2_FLOOR = (real)1.0e-8;
    const real NU_BG = (real)OCN_KPP_NU_BG;
    const real DZ_MIX_MIN = (real)1.0;
    const real INV_17 = (real)1.0 / (real)17.0;

    int im1 = (i == 0) ? (nx - 1) : (i - 1);
    int jm1 = (j == 0) ? 0 : (j - 1);
    int idx2_w = j * nx + im1;
    int idx2_s = jm1 * nx + i;

    real H_ij = H[idx2];
    real inv_H = (real)1.0 / H_ij;
    real T_col[OCN_MAX_NZ], S_col[OCN_MAX_NZ];
    real uT_col[OCN_MAX_NZ], vT_col[OCN_MAX_NZ];
    real dT_col[OCN_MAX_NZ], dS_col[OCN_MAX_NZ];
    real n2_if[OCN_MAX_NZ];
    unsigned char lo_arr[OCN_MAX_NZ], hi_arr[OCN_MAX_NZ];

    for (int k = 0; k < nz; ++k) {
        int idx3 = k * stride + idx2;
        T_col[k] = T[idx3];
        S_col[k] = S[idx3];
        dT_col[k] = drho_dT[idx3];
        dS_col[k] = drho_dS[idx3];
        uT_col[k] = (real)0.5 * (u[idx3] + u[k * stride + idx2_w]);
        real v_s = (j > 0) ? v[k * stride + idx2_s] : (real)0.0;
        vT_col[k] = (real)0.5 * (v[idx3] + v_s);
    }

    real drho_step[OCN_MAX_NZ];
    for (int m = 0; m < nz - 1; ++m) {
        drho_step[m] = (real)0.5 * (dT_col[m] + dT_col[m + 1]) * (T_col[m + 1] - T_col[m])
                     + (real)0.5 * (dS_col[m] + dS_col[m + 1]) * (S_col[m + 1] - S_col[m]);
    }
    real grav_inv_rho0 = grav / rho0;
    real grav_inv_rho0_H = grav_inv_rho0 * inv_H;
    for (int k = 0; k < nz - 1; ++k) {
        int lo = k, hi = k + 1;
        if (H_ij * (s_zfc[hi] - s_zfc[lo]) >= DZ_MIX_MIN) {
            lo_arr[k] = (unsigned char)lo;
            hi_arr[k] = (unsigned char)hi;
            n2_if[k] = grav_inv_rho0_H * drho_step[k] * s_inv_dzc[k];
        } else {
            while (H_ij * (s_zfc[hi] - s_zfc[lo]) < DZ_MIX_MIN && (lo > 0 || hi < nz - 1)) {
                if (lo > 0 && (hi >= nz - 1 || k - lo <= hi - k - 1)) {
                    --lo;
                } else if (hi < nz - 1) {
                    ++hi;
                } else {
                    break;
                }
            }
            lo_arr[k] = (unsigned char)lo;
            hi_arr[k] = (unsigned char)hi;
            real drho_sum = (real)0.0;
            for (int m = lo; m < hi; ++m) drho_sum += drho_step[m];
            real dz_sum = H_ij * (s_zfc[hi] - s_zfc[lo]);
            n2_if[k] = grav_inv_rho0 * (drho_sum / dz_sum);
        }
    }
    n2_if[nz - 1] = (real)0.0;

    real tx = tau_x[idx2], ty = tau_y[idx2];
    real tau_mag = sqrt(tx * tx + ty * ty + (real)1.0e-10);
    real ustar = sqrt(tau_mag / rho0 + (real)1.0e-10);
    real u3 = ustar * ustar * ustar;
    real inv_u3 = (real)1.0 / u3;

    real inv_rho_top = (real)1.0 / rho[idx2];
    real inv_rho0_cp0 = (real)1.0 / (rho0 * cp0);
    real alpha_top = -dT_col[0] * inv_rho_top;
    real beta_top = dS_col[0] * inv_rho_top;
    real s_flx_eff = salt_flx[idx2] - S_col[0] * fw[idx2] * inv_rho_top;
    real q_ns_ij = q_ns[idx2];
    real q_sw_ij = q_sw[idx2];
    real b_ns = grav * (alpha_top * q_ns_ij * inv_rho0_cp0 - beta_top * s_flx_eff);
    real b_sw = grav * (alpha_top * q_sw_ij * inv_rho0_cp0);

    real T_ref = T_col[0], S_ref = S_col[0], u_ref = uT_col[0], v_ref = vT_col[0];
    if (H_ij * s_dzf[0] < DZ_MIX_MIN) {
        real w_sum = (real)0.0, T_sum = (real)0.0, S_sum = (real)0.0, u_sum = (real)0.0, v_sum = (real)0.0;
        for (int k = 0; k < nz; ++k) {
            real zwk = H_ij * s_zwf[k];
            real dzk = H_ij * s_dzf[k];
            real w_k = fmax(fmin(zwk, DZ_MIX_MIN) - (zwk - dzk), (real)0.0);
            if (w_k <= (real)0.0) break;
            w_sum += w_k;
            T_sum += w_k * T_col[k];
            S_sum += w_k * S_col[k];
            u_sum += w_k * uT_col[k];
            v_sum += w_k * vT_col[k];
        }
        real inv_w = (real)1.0 / w_sum;
        T_ref = T_sum * inv_w; S_ref = S_sum * inv_w;
        u_ref = u_sum * inv_w; v_ref = v_sum * inv_w;
    }

    real h_bl = H_ij;
    real rib_prev = (real)0.0;
    real zc_prev = H_ij * s_zfc[0];
    real grav_inv_rtop = grav * inv_rho_top;
    for (int k = 1; k < nz; ++k) {
        real zck = H_ij * s_zfc[k];
        real dB = -grav_inv_rtop * (dT_col[k] * (T_ref - T_col[k]) + dS_col[k] * (S_ref - S_col[k]));
        real du = u_ref - uT_col[k];
        real dv = v_ref - vT_col[k];
        real dV2 = du * du + dv * dv;
        real sw_rem = (zck < (real)500.0) ? ((real)0.67 * exp(-zck) + (real)0.33 * exp(-zck * INV_17)) : (real)0.0;
        real bfl_k = b_ns + b_sw * ((real)1.0 - sw_rem);
        real wm_t, ws_t;
        kpp_vel_scales_fast(EPS * zck, ustar, u3, inv_u3, bfl_k, wm_t, ws_t);
        real n2_above = n2_if[k - 1];
        real n2_below = (k < nz - 1) ? n2_if[k] : n2_if[k - 1];
        real n2_c = (real)0.5 * (n2_above + n2_below);
        real n2_pos = (real)0.5 * (n2_c + sqrt(n2_c * n2_c + (real)1.0e-12));
        real N_t = sqrt(n2_pos + (real)1.0e-12);
        real vt2 = VT_COEFF * zck * N_t * ws_t;
        real rib_k = dB * zck / (dV2 + vt2 + (real)1.0e-10);
        if (rib_k > RIC) {
            real denom = fmax(rib_k - rib_prev, (real)1.0e-12);
            real frac = fmin(fmax((RIC - rib_prev) / denom, (real)0.0), (real)1.0);
            h_bl = zc_prev + frac * (zck - zc_prev);
            break;
        }
        rib_prev = rib_k;
        zc_prev = zck;
    }

    real sw_at_h = (h_bl < (real)500.0) ? ((real)0.67 * exp(-h_bl) + (real)0.33 * exp(-h_bl * INV_17)) : (real)0.0;
    real bfl = b_ns + b_sw * ((real)1.0 - sw_at_h);
    if (bfl > (real)0.0) {
        real f_abs = sqrt(f_cor[j] * f_cor[j] + (real)1.0e-10);
        real h_ek = (real)0.7 * ustar / f_abs;
        real h_mo = u3 / (VK * bfl + (real)1.0e-20);
        h_bl = fmin(h_bl, fmin(h_ek, h_mo));
    }
    h_bl = fmin(fmax(h_bl, H_ij * s_zfc[0]), H_ij);
    hbl[idx2] = h_bl;

    real inv_hbl = (real)1.0 / h_bl;
    real unst_ind = (real)0.5 * ((real)1.0 - tanh(bfl * (real)1.0e8));
    real q_ns_scaled = q_ns_ij * inv_rho0_cp0;
    real inv_H2 = inv_H * inv_H;

    for (int k = 0; k < nz; ++k) {
        int idx3 = k * stride + idx2;
        if (k == nz - 1) {
            Kv[idx3] = (real)0.0; Kt[idx3] = (real)0.0;
            ghat_T[idx3] = (real)0.0; ghat_S[idx3] = (real)0.0;
            continue;
        }
        int lo = (int)lo_arr[k], hi = (int)hi_arr[k];
        real du_if = uT_col[lo] - uT_col[hi];
        real dv_if = vT_col[lo] - vT_col[hi];
        real shear2;
        if (hi == lo + 1) {
            real inv_dz = s_inv_dzc[lo];
            shear2 = (du_if * du_if + dv_if * dv_if) * inv_H2 * (inv_dz * inv_dz);
        } else {
            real dz_mid = H_ij * (s_zfc[hi] - s_zfc[lo]);
            shear2 = (du_if * du_if + dv_if * dv_if) / (dz_mid * dz_mid);
        }
        real n2k = n2_if[k];
        real nu_sh = (real)0.0;
        if (n2k <= (real)0.0) {
            nu_sh = NU0;
        } else {
            real denom_sh = shear2 + SHEAR2_FLOOR;
            if (n2k < RI0 * denom_sh) {
                real rr = (n2k * INV_RI0) / denom_sh;
                real one_m = (real)1.0 - rr * rr;
                nu_sh = NU0 * one_m * one_m * one_m;
            }
        }
        real conv_w = (n2k < (real)0.0) ? ((n2k * n2k) / (n2k * n2k + (real)1.0e-10)) : (real)0.0;
        real kt_tot = KAPPA_BG + nu_sh + KAPPA_CONV * conv_w;
        real kv_tot = NU_BG + nu_sh + KAPPA_CONV * conv_w;
        real gh_t = (real)0.0, gh_s = (real)0.0;

        real sigma = (H_ij * s_zwf[k]) * inv_hbl;
        if (sigma < (real)1.0) {
            real sig_ws = (bfl < (real)0.0) ? fmin(sigma, EPS) : sigma;
            real wm_k, ws_k;
            kpp_vel_scales_fast(sig_ws * h_bl, ustar, u3, inv_u3, bfl, wm_k, ws_k);
            real one_m_s = (real)1.0 - sigma;
            real G_s = sigma * one_m_s * one_m_s;
            kt_tot += h_bl * ws_k * G_s;
            kv_tot += h_bl * wm_k * G_s;
            real nl_fac = CS_NONLOCAL * G_s * unst_ind;
            gh_t = nl_fac * q_ns_scaled;
            gh_s = nl_fac * s_flx_eff;
        }
        Kv[idx3] = kv_tot;
        Kt[idx3] = kt_tot;
        ghat_T[idx3] = gh_t;
        ghat_S[idx3] = gh_s;
    }
}

// ---------------------------------------------------------------------------
// 6. Horizontal tracer transport in face-flux form:
//    each face flux computed once, on (nx, ny, nz) threads,
//    then each column's divergence and vertical velocity.
// ---------------------------------------------------------------------------
__device__ __forceinline__ real tvd_mc_fast(
    real vol_flx, real phi_mm, real phi_m, real phi_p, real phi_pp,
    real mask_mm, real mask_pp, real diff_cond)
{
    real dc = phi_p - phi_m;
    real du, phi_base, sign_f;
    if (vol_flx >= (real)0.0) {
        du = (mask_mm > (real)0.5) ? (phi_m - phi_mm) : (real)0.0;
        phi_base = phi_m;
        sign_f = (real)0.5;
    } else {
        du = (mask_pp > (real)0.5) ? (phi_pp - phi_p) : (real)0.0;
        phi_base = phi_p;
        sign_f = (real)(-0.5);
    }
    real prod = du * dc;
    real lim = (real)0.0;
    if (prod > (real)0.0) {
        real denom = dc * dc + (real)1.0e-12;
        if (prod >= (real)3.0 * denom) {
            lim = (real)2.0;
        } else {
            real r = prod / denom;
            lim = fmin((real)2.0 * r, (real)0.5 * ((real)1.0 + r));
        }
    }
    real phi_f = phi_base + sign_f * lim * dc;
    return vol_flx * phi_f - diff_cond * dc;
}

extern "C" __global__ void ocean_tracer_face_mean_fast(
    const real* __restrict__ u,
    const real* __restrict__ v,
    const real* __restrict__ dz_frac,
    const real* __restrict__ mask_u,
    const real* __restrict__ mask_v,
    const real* __restrict__ face_u,
    const real* __restrict__ face_v,
    const real* __restrict__ face_z_u,
    const real* __restrict__ face_z_v,
    real* __restrict__ ub_out,
    real* __restrict__ vb_out,
    int nz, int ny, int nx)
{
    __shared__ real s_dzf[OCN_MAX_NZ];
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    if (tid < nz) s_dzf[tid] = dz_frac[tid];
    __syncthreads();

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= nx || j >= ny) return;
    int idx2 = j * nx + i;
    int stride = ny * nx;

    if (mask_u[idx2] > (real)0.5) {
        real inv_wu = (real)1.0 / face_u[idx2];
        real acc = (real)0.0;
        for (int k = 0; k < nz; ++k) {
            int i3 = k * stride + idx2;
            acc += (face_z_u[i3] * inv_wu * s_dzf[k]) * u[i3];
        }
        ub_out[idx2] = acc;
    } else {
        ub_out[idx2] = (real)0.0;
    }

    if (mask_v[idx2] > (real)0.5) {
        real inv_wv = (real)1.0 / face_v[idx2];
        real acc = (real)0.0;
        for (int k = 0; k < nz; ++k) {
            int i3 = k * stride + idx2;
            acc += (face_z_v[i3] * inv_wv * s_dzf[k]) * v[i3];
        }
        vb_out[idx2] = acc;
    } else {
        vb_out[idx2] = (real)0.0;
    }
}

extern "C" __global__ void ocean_tracer_face_flux_fast(
    const real* __restrict__ T_in,
    const real* __restrict__ S_in,
    const real* __restrict__ u,
    const real* __restrict__ v,
    const real* __restrict__ ub,
    const real* __restrict__ vb,
    const real* __restrict__ ubt_mean,
    const real* __restrict__ vbt_mean,
    const real* __restrict__ H,
    const real* __restrict__ dz_frac,
    const real* __restrict__ dx_t,
    const real* __restrict__ dy_t,
    const real* __restrict__ dx_v,
    const real* __restrict__ mask_t,
    const real* __restrict__ mask_u,
    const real* __restrict__ mask_v,
    const real* __restrict__ face_z_u,
    const real* __restrict__ face_z_v,
    real* __restrict__ vol_u_out,
    real* __restrict__ fT_u_out,
    real* __restrict__ fS_u_out,
    real* __restrict__ vol_v_out,
    real* __restrict__ fT_v_out,
    real* __restrict__ fS_v_out,
    int nz, int ny, int nx,
    real dt, real kappa_h)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;

    int idx2 = j * nx + i;
    int stride = ny * nx;
    int base = k * stride;
    int idx3 = base + idx2;
    real dzf = dz_frac[k];
    real inv_dt = (real)1.0 / dt;

    // East face (u-face at j, i between cell i and cell ip1)
    if (mask_u[idx2] > (real)0.5) {
        int im1 = (i == 0) ? (nx - 1) : (i - 1);
        int ip1 = (i + 1 == nx) ? 0 : (i + 1);
        int ip2 = (ip1 + 1 == nx) ? 0 : (ip1 + 1);
        int idx_w1 = j * nx + im1, idx_e1 = j * nx + ip1, idx_e2 = j * nx + ip2;
        real H_ue = (real)0.5 * (H[idx2] + H[idx_e1]);
        real dx_c = dx_t[j], dy_c = dy_t[j];
        real zue = face_z_u[idx3];
        real vol_e = (u[idx3] - ub[idx2]) * dy_c * zue * H_ue * dzf + zue * dzf * (ubt_mean[idx2] * dy_c);
        real cond_e = fmin(kappa_h, (real)0.08 * dx_c * dx_c * inv_dt) * dy_c * zue * H_ue * dzf / dx_c;
        real m_w1 = mask_t[idx_w1], m_e2 = mask_t[idx_e2];
        vol_u_out[idx3] = vol_e;
        fT_u_out[idx3] = tvd_mc_fast(vol_e, T_in[base + idx_w1], T_in[idx3], T_in[base + idx_e1], T_in[base + idx_e2], m_w1, m_e2, cond_e);
        fS_u_out[idx3] = tvd_mc_fast(vol_e, S_in[base + idx_w1], S_in[idx3], S_in[base + idx_e1], S_in[base + idx_e2], m_w1, m_e2, cond_e);
    } else {
        vol_u_out[idx3] = (real)0.0;
        fT_u_out[idx3] = (real)0.0;
        fS_u_out[idx3] = (real)0.0;
    }

    // North face (v-face at j, i between cell j and cell jp1)
    if (mask_v[idx2] > (real)0.5) {
        int jm1 = (j > 0) ? (j - 1) : 0;
        int jp1 = (j + 1 < ny) ? (j + 1) : (ny - 1);
        int jp2 = (jp1 + 1 < ny) ? (jp1 + 1) : (ny - 1);
        int idx_s1 = jm1 * nx + i, idx_n1 = jp1 * nx + i, idx_n2 = jp2 * nx + i;
        real H_vn = (real)0.5 * (H[idx2] + H[idx_n1]);
        real dy_n = (real)0.5 * (dy_t[j] + dy_t[jp1]);
        real dx_vn = dx_v[j];
        real zvn = face_z_v[idx3];
        real vol_n = (v[idx3] - vb[idx2]) * dx_vn * zvn * H_vn * dzf + zvn * dzf * (vbt_mean[idx2] * dx_vn);
        real cond_n = fmin(kappa_h, (real)0.08 * dy_n * dy_n * inv_dt) * dx_vn * zvn * H_vn * dzf / dy_n;
        real m_s1 = (j > 0) ? mask_t[idx_s1] : (real)0.0;
        real m_n2 = (j + 2 < ny) ? mask_t[idx_n2] : (real)0.0;
        vol_v_out[idx3] = vol_n;
        fT_v_out[idx3] = tvd_mc_fast(vol_n, T_in[base + idx_s1], T_in[idx3], T_in[base + idx_n1], T_in[base + idx_n2], m_s1, m_n2, cond_n);
        fS_v_out[idx3] = tvd_mc_fast(vol_n, S_in[base + idx_s1], S_in[idx3], S_in[base + idx_n1], S_in[base + idx_n2], m_s1, m_n2, cond_n);
    } else {
        vol_v_out[idx3] = (real)0.0;
        fT_v_out[idx3] = (real)0.0;
        fS_v_out[idx3] = (real)0.0;
    }
}

extern "C" __global__ void ocean_tracer_div_w_fast(
    const real* __restrict__ T_in,
    const real* __restrict__ S_in,
    const real* __restrict__ vol_u,
    const real* __restrict__ fT_u,
    const real* __restrict__ fS_u,
    const real* __restrict__ vol_v,
    const real* __restrict__ fT_v,
    const real* __restrict__ fS_v,
    const real* __restrict__ eta_old,
    const real* __restrict__ eta_new,
    const real* __restrict__ H,
    const real* __restrict__ dz_frac,
    const real* __restrict__ area_t,
    const real* __restrict__ mask_t,
    const real* __restrict__ fw,
    real* __restrict__ T_mid,
    real* __restrict__ S_mid,
    real* __restrict__ w,
    int nz, int ny, int nx,
    real dt, real rho0)
{
    __shared__ real s_dzf[OCN_MAX_NZ];
    __shared__ real s_inv_dzf[OCN_MAX_NZ];
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    if (tid < nz) {
        real d = dz_frac[tid];
        s_dzf[tid] = d;
        s_inv_dzf[tid] = (real)1.0 / d;
    }
    __syncthreads();

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= nx || j >= ny) return;

    int idx2 = j * nx + i;
    int stride = ny * nx;
    if (mask_t[idx2] <= (real)0.5) {
        for (int k = 0; k < nz; ++k) {
            int idx3 = k * stride + idx2;
            T_mid[idx3] = (real)0.0;
            S_mid[idx3] = (real)0.0;
            w[idx3] = (real)0.0;
        }
        return;
    }

    int im1 = (i == 0) ? (nx - 1) : (i - 1);
    int idx_w1 = j * nx + im1;
    int idx_s1 = (j > 0) ? ((j - 1) * nx + i) : 0;

    real H_c = H[idx2];
    real area_c = area_t[idx2];
    real inv_area_c = (real)1.0 / area_c;
    real h_old = H_c + eta_old[idx2];
    real h_new = H_c + eta_new[idx2];
    real inv_hnew = (real)1.0 / h_new;
    real ratio_old_new = h_old * inv_hnew;
    real dt_inv_area_hnew = dt * inv_area_c * inv_hnew;

    real div_vol[OCN_MAX_NZ];
    real div_vol_col = (real)0.0;

    for (int k = 0; k < nz; ++k) {
        int base = k * stride;
        int i3 = base + idx2;
        int iw = base + idx_w1;
        real ve = vol_u[i3], vw = vol_u[iw];
        real vn = vol_v[i3], vs = (j > 0) ? vol_v[base + idx_s1] : (real)0.0;
        real dv_k = (ve - vw) + (vn - vs);
        div_vol[k] = dv_k;
        div_vol_col += dv_k;

        real fTe = fT_u[i3], fTw = fT_u[iw];
        real fTn = fT_v[i3], fTs = (j > 0) ? fT_v[base + idx_s1] : (real)0.0;
        real fSe = fS_u[i3], fSw = fS_u[iw];
        real fSn = fS_v[i3], fSs = (j > 0) ? fS_v[base + idx_s1] : (real)0.0;

        real dt_inv_vnew = dt_inv_area_hnew * s_inv_dzf[k];
        T_mid[i3] = T_in[i3] * ratio_old_new - dt_inv_vnew * ((fTe - fTw) + (fTn - fTs));
        S_mid[i3] = S_in[i3] * ratio_old_new - dt_inv_vnew * ((fSe - fSw) + (fSn - fSs));
    }

    real fw_vol = fw[idx2] * area_c / rho0;
    real div_minus_fw = div_vol_col - fw_vol;
    real w_bot = (real)0.0;
    w[(nz - 1) * stride + idx2] = (real)0.0;
    for (int k = nz - 1; k >= 1; --k) {
        real w_above = w_bot - (div_vol[k] - s_dzf[k] * div_minus_fw) * inv_area_c;
        w[(k - 1) * stride + idx2] = w_above;
        w_bot = w_above;
    }
}

// ---------------------------------------------------------------------------
// 7. Vertical tracer transport and mixing:
//    level reciprocals shared in the block; the limiter takes no divide where it saturates
// ---------------------------------------------------------------------------
__device__ __forceinline__ real smooth_pos_fast(real x, real scale, real inv_scale)
{
    real z = x * inv_scale;
    if (z > (real)20.0) return x;
    if (z < (real)(-20.0)) return (real)0.0;
    return scale * log1p(exp(z));
}

extern "C" __global__ __launch_bounds__(128) void ocean_tracer_vert_mix_fast(
    const real* __restrict__ T_mid,
    const real* __restrict__ S_mid,
    const real* __restrict__ w,
    const real* __restrict__ eta,
    const real* __restrict__ Kt,
    const real* __restrict__ ghat_T,
    const real* __restrict__ ghat_S,
    const real* __restrict__ q_sw,
    const real* __restrict__ q_ns,
    const real* __restrict__ fw,
    const real* __restrict__ T_fw,
    const real* __restrict__ salt_flx,
    const real* __restrict__ H,
    const real* __restrict__ dz_frac,
    const real* __restrict__ mask_t,
    real* __restrict__ T_out,
    real* __restrict__ S_out,
    real* __restrict__ q_frazil,
    int nz, int ny, int nx,
    real dt, real rho0, real cp0)
{
    __shared__ real s_dzf[OCN_MAX_NZ];
    __shared__ real s_inv_dzf[OCN_MAX_NZ];
    __shared__ real s_inv_dzmid[OCN_MAX_NZ];
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    if (tid == 0) {
        for (int k = 0; k < nz; ++k) {
            real d = dz_frac[k];
            s_dzf[k] = d;
            s_inv_dzf[k] = (real)1.0 / d;
        }
        for (int k = 0; k < nz - 1; ++k) {
            s_inv_dzmid[k] = (real)2.0 / (s_dzf[k] + s_dzf[k + 1]);
        }
    }
    __syncthreads();

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= nx || j >= ny) return;

    int idx2 = j * nx + i;
    int stride = ny * nx;
    if (mask_t[idx2] <= (real)0.5) {
        q_frazil[idx2] = (real)0.0;
        for (int k = 0; k < nz; ++k) {
            int idx3 = k * stride + idx2;
            T_out[idx3] = (real)0.0;
            S_out[idx3] = (real)0.0;
        }
        return;
    }

    real H_ij = H[idx2] + eta[idx2];
    real inv_H = (real)1.0 / H_ij;
    real dt_inv_H = dt * inv_H;
    real inv_rho0 = (real)1.0 / rho0;
    real inv_rho0_cp0 = inv_rho0 / cp0;
    const real INV_17 = (real)1.0 / (real)17.0;

    real q_sw_scaled = q_sw[idx2] * inv_rho0_cp0;
    real q_ns_scaled = q_ns[idx2] * inv_rho0_cp0;
    real fw_vol_s = fw[idx2] * inv_rho0;
    real sflx_ij = salt_flx[idx2];

    real rhs_T[OCN_MAX_NZ], rhs_S[OCN_MAX_NZ];
    real Tq[OCN_MAX_NZ], Sq[OCN_MAX_NZ];
    unsigned char okq[OCN_MAX_NZ];

    real z_top = (real)0.0, sw_prev = (real)1.0;
    real ghT_abv = (real)0.0, ghS_abv = (real)0.0;
    real w_abv = -fw_vol_s;

    for (int k = 0; k < nz; ++k) {
        int idx3 = k * stride + idx2;
        real dzf = s_dzf[k];
        real dzk = H_ij * dzf;
        real inv_dz = dt_inv_H * s_inv_dzf[k];
        real z_bot = z_top + dzk;

        real sw_bot = (k == nz - 1) ? (real)0.0
                    : ((z_bot < (real)500.0) ? ((real)0.67 * exp(-z_bot) + (real)0.33 * exp(-z_bot * INV_17)) : (real)0.0);
        real f_abs = sw_prev - sw_bot;
        real rT = inv_dz * (q_sw_scaled * f_abs);
        real rS = (real)0.0;
        if (k == 0) {
            rT += inv_dz * (q_ns_scaled + fw_vol_s * T_fw[idx2]);
            rS += inv_dz * sflx_ij;
        }
        real ghT_blw = (k < nz - 1) ? ghat_T[idx3] : (real)0.0;
        real ghS_blw = (k < nz - 1) ? ghat_S[idx3] : (real)0.0;
        rhs_T[k] = rT + inv_dz * (ghT_abv - ghT_blw);
        rhs_S[k] = rS + inv_dz * (ghS_abv - ghS_blw);
        ghT_abv = ghT_blw;
        ghS_abv = ghS_blw;
        z_top = z_bot;
        sw_prev = sw_bot;

        real w_blw = (k < nz - 1) ? w[idx3] : (real)0.0;
        real vh = dzk + dt * (w_abv - w_blw);
        int ok = (vh > (real)0.5 * dzk) ? 1 : 0;
        real ratio = ok ? (dzk / vh) : (real)1.0;
        Tq[k] = T_mid[idx3] * ratio;
        Sq[k] = S_mid[idx3] * ratio;
        okq[k] = (unsigned char)ok;
        w_abv = w_blw;
    }

    for (int k = 0; k < nz - 1; ++k) {
        real wk = w[k * stride + idx2];
        int up = (wk > (real)0.0) ? 1 : 0;
        int km = up ? (k + 1) : k;
        int kp = up ? k : (k + 1);
        int kmm = up ? (k + 2) : (k - 1);
        int kmm_c = (kmm >= 0 && kmm < nz) ? kmm : km;
        real cour = fabs(wk) * (dt_inv_H * s_inv_dzf[km]);
        if (cour < (real)1.0 && okq[km] && okq[kp] && okq[kmm_c]) {
            real dcT = Tq[kp] - Tq[km];
            real duT = Tq[km] - Tq[kmm_c];
            real prodT = duT * dcT;
            real lT = (real)0.0;
            if (prodT > (real)0.0) {
                real denT = dcT * dcT + (real)1.0e-12;
                if (prodT >= (real)3.0 * denT) lT = (real)2.0;
                else { real r = prodT / denT; lT = fmin((real)2.0 * r, (real)0.5 * ((real)1.0 + r)); }
            }
            real dcS = Sq[kp] - Sq[km];
            real duS = Sq[km] - Sq[kmm_c];
            real prodS = duS * dcS;
            real lS = (real)0.0;
            if (prodS > (real)0.0) {
                real denS = dcS * dcS + (real)1.0e-12;
                if (prodS >= (real)3.0 * denS) lS = (real)2.0;
                else { real r = prodS / denS; lS = fmin((real)2.0 * r, (real)0.5 * ((real)1.0 + r)); }
            }
            real fac = wk * (real)0.5 * ((real)1.0 - cour);
            real fT = fac * lT * dcT;
            real fS = fac * lS * dcS;
            real idz_k = dt_inv_H * s_inv_dzf[k];
            real idz_kp = dt_inv_H * s_inv_dzf[k + 1];
            rhs_T[k] += idz_k * fT;
            rhs_T[k + 1] -= idz_kp * fT;
            rhs_S[k] += idz_k * fS;
            rhs_S[k + 1] -= idz_kp * fS;
        }
    }

    real cp_T[OCN_MAX_NZ], dp_T[OCN_MAX_NZ], dp_S[OCN_MAX_NZ];
    real dm_prev = (real)0.0, wu_prev = (real)0.0, wd_prev = (real)0.0;
    real Tk_prev = (real)0.0, Sk_prev = (real)0.0;
    real Tk_cur = T_mid[idx2], Sk_cur = S_mid[idx2];
    real cp_prev = (real)0.0, dpT_prev = (real)0.0, dpS_prev = (real)0.0;

    for (int k = 0; k < nz; ++k) {
        int i3 = k * stride + idx2;
        real Tk = Tk_cur, Sk = Sk_cur;
        real c_abv_dn = dm_prev + wd_prev;
        real c_abv_up = dm_prev + wu_prev;
        real AmT = (k > 0) ? (dm_prev * (Tk - Tk_prev) + wu_prev * Tk - wd_prev * Tk_prev) : (real)0.0;
        real AmS = (k > 0) ? (dm_prev * (Sk - Sk_prev) + wu_prev * Sk - wd_prev * Sk_prev) : (real)0.0;

        real c_blw_up = (real)0.0, c_blw_dn = (real)0.0;
        real dp_cur = (real)0.0, wu_cur = (real)0.0, wd_cur = (real)0.0;
        real Tk_next = (real)0.0, Sk_next = (real)0.0;
        if (k < nz - 1) {
            int ip = (k + 1) * stride + idx2;
            Tk_next = T_mid[ip];
            Sk_next = S_mid[ip];
            dp_cur = Kt[i3] * inv_H * s_inv_dzmid[k];
            real wp = w[i3];
            real wa = sqrt(wp * wp + (real)1.0e-12);
            wu_cur = (real)0.5 * (wp + wa);
            wd_cur = (real)0.5 * (-wp + wa);
            c_blw_up = dp_cur + wu_cur;
            c_blw_dn = dp_cur + wd_cur;
            AmT += dp_cur * (Tk - Tk_next) + wd_cur * Tk - wu_cur * Tk_next;
            AmS += dp_cur * (Sk - Sk_next) + wd_cur * Sk - wu_cur * Sk_next;
        }

        real inv_dz = dt_inv_H * s_inv_dzf[k];
        real a_k = -inv_dz * c_abv_dn;
        real c_k = -inv_dz * c_blw_up;
        real b_k = (real)1.0 + inv_dz * (c_abv_up + c_blw_dn);
        real rTk = rhs_T[k] - inv_dz * AmT;
        real rSk = rhs_S[k] - inv_dz * AmS;

        real denom = (k == 0) ? b_k : (b_k - a_k * cp_prev);
        real inv_denom = (real)1.0 / denom;
        cp_prev = c_k * inv_denom;
        dpT_prev = (k == 0) ? (rTk * inv_denom) : ((rTk - a_k * dpT_prev) * inv_denom);
        dpS_prev = (k == 0) ? (rSk * inv_denom) : ((rSk - a_k * dpS_prev) * inv_denom);
        cp_T[k] = cp_prev;
        dp_T[k] = dpT_prev;
        dp_S[k] = dpS_prev;

        dm_prev = dp_cur; wu_prev = wu_cur; wd_prev = wd_cur;
        Tk_prev = Tk; Sk_prev = Sk;
        Tk_cur = Tk_next; Sk_cur = Sk_next;
    }

    real rho0_cp0_inv_dt = rho0 * cp0 / dt;
    real q_frz = (real)0.0;
    real dT_next = (real)0.0, dS_next = (real)0.0;
    for (int k = nz - 1; k >= 0; --k) {
        int idx3 = k * stride + idx2;
        real dTk = (k == nz - 1) ? dp_T[k] : (dp_T[k] - cp_T[k] * dT_next);
        real dSk = (k == nz - 1) ? dp_S[k] : (dp_S[k] - cp_T[k] * dS_next);
        dT_next = dTk;
        dS_next = dSk;

        real t_sol = T_mid[idx3] + dTk;
        real s_sol = fmax(S_mid[idx3] + dSk, (real)0.1);
        real t_f = (real)(-0.054) * s_sol;
        real deficit = smooth_pos_fast(t_f - t_sol, (real)0.002, (real)500.0);
        T_out[idx3] = t_sol + deficit;
        S_out[idx3] = s_sol;
        q_frz += deficit * H_ij * s_dzf[k];
    }
    q_frazil[idx2] = q_frz * rho0_cp0_inv_dt;
}

// ---------------------------------------------------------------------------
// 8. Polar filter on the filtered rows only (alpha_row > 0)
// ---------------------------------------------------------------------------
extern "C" __global__ void ocean_polar_filter_vel_band_fast(
    const real* __restrict__ u_in,
    const real* __restrict__ v_in,
    const real* __restrict__ alpha_row,
    const real* __restrict__ mask_u,
    const real* __restrict__ mask_v,
    real* __restrict__ u_out,
    real* __restrict__ v_out,
    int nz, int ny, int nx,
    int j_start, int j_count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int jr = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= nx || jr >= j_count) return;
    int j = j_start + jr;
    int idx2 = j * nx + i;
    int stride = ny * nx;
    int im1 = (i == 0) ? (nx - 1) : (i - 1);
    int ip1 = (i + 1 == nx) ? 0 : (i + 1);
    int idx_w = j * nx + im1, idx_e = j * nx + ip1;

    real alpha = alpha_row[j];
    real mu_c = mask_u[idx2], mv_c = mask_v[idx2];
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

extern "C" __global__ void ocean_polar_filter_tracers_band_fast(
    const real* __restrict__ T_in,
    const real* __restrict__ S_in,
    const real* __restrict__ H,
    const real* __restrict__ eta,
    const real* __restrict__ alpha_row,
    const real* __restrict__ mask_t,
    const real* __restrict__ mask_u,
    real* __restrict__ T_out,
    real* __restrict__ S_out,
    int nz, int ny, int nx,
    int j_start, int j_count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int jr = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= nx || jr >= j_count) return;
    int j = j_start + jr;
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
    int idx_w = j * nx + im1, idx_e = j * nx + ip1;
    real H_c = H[idx2] + eta[idx2];
    real inv_Hc = alpha / H_c;
    real c_e = (mask_u[idx2] > (real)0.5) ? (fmin(H_c, H[idx_e] + eta[idx_e]) * inv_Hc) : (real)0.0;
    real c_w = (mask_u[idx_w] > (real)0.5) ? (fmin(H_c, H[idx_w] + eta[idx_w]) * inv_Hc) : (real)0.0;

    for (int k = 0; k < nz; ++k) {
        int base = k * stride;
        real Tc = T_in[base + idx2];
        T_out[base + idx2] = Tc - c_e * (Tc - T_in[base + idx_e]) + c_w * (T_in[base + idx_w] - Tc);
        real Sc = S_in[base + idx2];
        S_out[base + idx2] = Sc - c_e * (Sc - S_in[base + idx_e]) + c_w * (S_in[base + idx_w] - Sc);
    }
}

extern "C" __global__ void ocean_polar_copy_band_fast(
    const real* __restrict__ a_in,
    const real* __restrict__ b_in,
    real* __restrict__ a_out,
    real* __restrict__ b_out,
    int nz, int ny, int nx,
    int j_start, int j_count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int jr = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= nx || jr >= j_count) return;
    int j = j_start + jr;
    int idx2 = j * nx + i;
    int stride = ny * nx;
    for (int k = 0; k < nz; ++k) {
        int idx3 = k * stride + idx2;
        a_out[idx3] = a_in[idx3];
        b_out[idx3] = b_in[idx3];
    }
}
