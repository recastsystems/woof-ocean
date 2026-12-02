// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 ArWen contributors
// Written from published papers; not bitwise to MOM6, CICE or any other ocean or sea-ice model.
// K-profile boundary-layer and interior vertical mixing.
//   Large, W. G., McWilliams, J. C. and Doney, S. C. (1994). Oceanic vertical mixing: a review
//     and a model with a nonlocal boundary layer parameterization. Rev. Geophys., 32, 363-403.
// Simplified: G(sigma) = sigma (1 - sigma)^2 with no matching at the boundary-layer base.
// SMOOTHED VARIANT (opt-in, regularise="kpp"): not the forecast kernel. The boundary-layer
// depth is a continuous survival integral over the bulk Richardson number (width 0.08) instead
// of the first interpolated crossing; the Ekman and Monin-Obukhov caps, the stable/unstable
// velocity scales and the convective-limit switches are tanh blends and smooth minima; the
// Richardson numbers carry larger regularisers (1e-4 bulk, 1e-6 gradient). By default its
// derivative stands in for the forecast kernel's in the tangent-linear and adjoint only; with
// smooth_forward=True the forecast runs it too (and the forecast changes).

#ifndef REAL_T
#define REAL_T double
#endif
typedef REAL_T real;
// Named model parameters (gpuwm_ocean.params): the runtime passes -D only for a value that
// differs from the default written here, so a default build compiles the same tokens as before.
#ifndef OCN_KPP_NU_BG
#define OCN_KPP_NU_BG 1.0e-4
#endif


#ifndef OCN_MAX_NZ
#define OCN_MAX_NZ 32
#endif

__device__ __forceinline__ real kpp_smin(real a, real b, real eps)
{
    real d = a - b;
    return (real)0.5 * (a + b - sqrt(d * d + eps * eps));
}

__device__ __forceinline__ real kpp_smax(real a, real b, real eps)
{
    real d = a - b;
    return (real)0.5 * (a + b + sqrt(d * d + eps * eps));
}

__device__ __forceinline__ void kpp_vel_scales(
    real sigma_h,
    real ustar,
    real bflux,
    real& w_m,
    real& w_s)
{
    const real VK = (real)0.4;
    const real ZETA_M = (real)(-0.2);
    const real A_M = (real)1.26;
    const real C_M = (real)8.38;
    const real ZETA_S = (real)(-1.0);
    const real A_S = (real)(-28.86);
    const real C_S = (real)98.96;

    real u3 = ustar * ustar * ustar;
    real kb = VK * sigma_h * bflux;
    real zeta = kb / u3;

    // Smooth stable vs unstable blend across zeta = 0 (C-infinity)
    real w_st = (real)0.5 * ((real)1.0 + tanh(zeta / (real)0.05));
    real zeta_pos = (real)0.5 * (zeta + sqrt(zeta * zeta + (real)1.0e-4));
    real zeta_neg = (real)0.5 * (zeta - sqrt(zeta * zeta + (real)1.0e-4));
    real kb_neg = zeta_neg * u3;

    // Stable branch
    real ws_stable = VK * ustar / ((real)1.0 + (real)5.0 * zeta_pos);

    // Unstable momentum branch (C^1 matched at ZETA_M = -0.2, smoothed)
    real wm_mod = VK * ustar * sqrt(sqrt((real)1.0 - (real)16.0 * kpp_smax(zeta_neg, ZETA_M, (real)0.02)));
    real arg_m = kpp_smax(A_M * u3 - C_M * kb_neg, (real)1.0e-20, (real)1.0e-18);
    real wm_conv = VK * cbrt(arg_m);
    real bm_w = (real)0.5 * ((real)1.0 + tanh((zeta_neg - ZETA_M) / (real)0.04));
    real wm_unst = bm_w * wm_mod + ((real)1.0 - bm_w) * wm_conv;

    // Unstable scalar branch (C^1 matched at ZETA_S = -1.0, smoothed)
    real ws_mod = VK * ustar * sqrt((real)1.0 - (real)16.0 * kpp_smax(zeta_neg, ZETA_S, (real)0.05));
    real arg_s = kpp_smax(A_S * u3 - C_S * kb_neg, (real)1.0e-20, (real)1.0e-18);
    real ws_conv = VK * cbrt(arg_s);
    real bs_w = (real)0.5 * ((real)1.0 + tanh((zeta_neg - ZETA_S) / (real)0.1));
    real ws_unst = bs_w * ws_mod + ((real)1.0 - bs_w) * ws_conv;

    real wm_raw = w_st * ws_stable + ((real)1.0 - w_st) * wm_unst;
    real ws_raw = w_st * ws_stable + ((real)1.0 - w_st) * ws_unst;
    w_m = kpp_smax(wm_raw, (real)1.0e-10, (real)1.0e-11);
    w_s = kpp_smax(ws_raw, (real)1.0e-10, (real)1.0e-11);
}

__global__ void ocean_kpp_mixing(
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
    int nz,
    int ny,
    int nx,
    real rho0,
    real cp0,
    real grav,
    int j_offset,
    int j_end)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = j_offset + blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= nx || j >= j_end) return;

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
    // Both coefficients are written as Large, McWilliams and Doney (1994) define them, from the
    // constants above (kappa = VK, epsilon = EPS, Ri_c = RIC) and c_s = 98.96 (their scalar
    // velocity-scale constant), beta_T = -0.2 and C_v = 1.6 (inside the 1 to 2 range they give).
    //   unresolved shear, their eq. (23):  Vt^2 = VT_COEFF d N w_s,
    //     VT_COEFF = C_v sqrt(-beta_T) / (Ri_c kappa^2) / sqrt(c_s epsilon) = 4.738751116968196
    //   nonlocal transport, their eq. (20): K gamma = CS_NONLOCAL G(sigma) (surface flux),
    //     CS_NONLOCAL = C* kappa (c_s kappa epsilon)^(1/3), C* = 10, = 6.32751549451471
    // tests/test_kpp_constants.py recomputes both from those constants.
    const real VT_COEFF = (real)4.738751116968196;
    const real CS_NONLOCAL = (real)6.32751549451471;
    const real NU0 = (real)5.0e-3;
    const real RI0 = (real)0.7;
    const real KAPPA_CONV = (real)0.1;
    const real KAPPA_BG = (real)1.0e-5;
    const real NU_BG = (real)OCN_KPP_NU_BG;
    // The least distance, m, between the two level centres KPP takes a gradient over. The levels
    // are fractions of the column depth, so at the 10 m depth floor the top levels are 1.3 cm
    // thick: N^2 and S^2 across one such pair move by a hundred times more than across 1 m for
    // the same change of the water, and the shear mixing and the boundary-layer depth switch
    // on centimetres of water (the release gate's one-step Taylor test failed on it, 74.5 N
    // 141.5 E, a 12 m shelf column, the real 1 degree case of 2026-11-08). Each interface's
    // gradient is taken between the nearest levels around it whose centres are at least this far
    // apart, and the bulk Richardson number's reference is the mean of the top this-many metres.
    // Only the grid decides the levels; where every level pair and the top level already span it
    // (on the 30-level real grid, every column deeper than about 800 m) the kernel computes what
    // it computed before, to the bit.
    const real DZ_MIX_MIN = (real)1.0;

    int im1 = (i == 0) ? (nx - 1) : (i - 1);
    int jm1 = (j == 0) ? 0 : (j - 1);
    int idx2_w = j * nx + im1;
    int idx2_s = jm1 * nx + i;

    real H_ij = H[idx2];
    real dz_col[OCN_MAX_NZ];
    real zc_col[OCN_MAX_NZ];
    real zw_col[OCN_MAX_NZ];
    real T_col[OCN_MAX_NZ];
    real S_col[OCN_MAX_NZ];
    real uT_col[OCN_MAX_NZ];
    real vT_col[OCN_MAX_NZ];
    real dT_col[OCN_MAX_NZ];
    real dS_col[OCN_MAX_NZ];
    real n2_if[OCN_MAX_NZ];
    real rib_col[OCN_MAX_NZ];

    real z_acc = (real)0.0;
    for (int k = 0; k < nz; ++k) {
        int idx3 = k * stride + idx2;
        real dzk = H_ij * dz_frac[k];
        dz_col[k] = dzk;
        zc_col[k] = z_acc + (real)0.5 * dzk;
        z_acc = z_acc + dzk;
        zw_col[k] = z_acc;

        T_col[k] = T[idx3];
        S_col[k] = S[idx3];
        dT_col[k] = drho_dT[idx3];
        dS_col[k] = drho_dS[idx3];
        uT_col[k] = (real)0.5 * (u[idx3] + u[k * stride + idx2_w]);
        real v_s = (real)0.0;
        if (j > 0) v_s = v[k * stride + idx2_s];
        vT_col[k] = (real)0.5 * (v[idx3] + v_s);
    }

    // Brunt-Vaisala frequency squared N^2 at interface below cell k (k = 0..nz-2), between the
    // levels lo and hi around it whose centres are at least DZ_MIX_MIN apart: the sum of the
    // density steps between them over the sum of the distances (one step where one pair spans it)
    for (int k = 0; k < nz - 1; ++k) {
        int lo = k;
        int hi = k + 1;
        for (int it = 0; it < nz; ++it) {
            if (zc_col[hi] - zc_col[lo] < DZ_MIX_MIN) {
                if (lo > 0 && (hi >= nz - 1 || k - lo <= hi - k - 1)) {
                    lo = lo - 1;
                } else if (hi < nz - 1) {
                    hi = hi + 1;
                }
            }
        }
        real drho_sum = (real)0.0;
        real dz_sum = (real)0.0;
        for (int m = 0; m < nz - 1; ++m) {
            if (m >= lo && m < hi) {
                drho_sum = drho_sum + ((real)0.5 * (dT_col[m] + dT_col[m + 1]) * (T_col[m + 1] - T_col[m])
                                     + (real)0.5 * (dS_col[m] + dS_col[m + 1]) * (S_col[m + 1] - S_col[m]));
                dz_sum = dz_sum + (real)0.5 * (dz_col[m] + dz_col[m + 1]);
            }
        }
        real drho_dz = drho_sum / dz_sum;
        n2_if[k] = (grav / rho0) * drho_dz;
    }
    n2_if[nz - 1] = (real)0.0;

    // Surface friction velocity u* (smooth away from zero)
    real tx = tau_x[idx2];
    real ty = tau_y[idx2];
    real tau_mag = sqrt(tx * tx + ty * ty + (real)1.0e-10);
    real ustar = sqrt(tau_mag / rho0 + (real)1.0e-10);

    // Surface buoyancy flux (LMD94 convention: >0 stabilizing, <0 destabilizing)
    real rho_top = rho[idx2];
    real inv_rho_top = (real)1.0 / rho_top;
    real alpha_top = -dT_col[0] * inv_rho_top;
    real beta_top = dS_col[0] * inv_rho_top;
    real s_flx_eff = salt_flx[idx2] - S_col[0] * fw[idx2] * inv_rho_top;
    real q_ns_ij = q_ns[idx2];
    real q_sw_ij = q_sw[idx2];
    real b_ns = grav * (alpha_top * q_ns_ij / (rho0 * cp0) - beta_top * s_flx_eff);
    real b_sw = grav * (alpha_top * q_sw_ij / (rho0 * cp0));

    // The bulk Richardson number's reference water: the top level, or where it is thinner than
    // DZ_MIX_MIN, the thickness-weighted mean of the top DZ_MIX_MIN (the weights are the grid's)
    real T_ref = T_col[0];
    real S_ref = S_col[0];
    real u_ref = uT_col[0];
    real v_ref = vT_col[0];
    if (dz_col[0] < DZ_MIX_MIN) {
        real w_sum = (real)0.0;
        real T_sum = (real)0.0;
        real S_sum = (real)0.0;
        real u_sum = (real)0.0;
        real v_sum = (real)0.0;
        for (int k = 0; k < nz; ++k) {
            real w_k = fmax(fmin(zw_col[k], DZ_MIX_MIN) - (zw_col[k] - dz_col[k]), (real)0.0);
            w_sum = w_sum + w_k;
            T_sum = T_sum + w_k * T_col[k];
            S_sum = S_sum + w_k * S_col[k];
            u_sum = u_sum + w_k * uT_col[k];
            v_sum = v_sum + w_k * vT_col[k];
        }
        T_ref = T_sum / w_sum;
        S_ref = S_sum / w_sum;
        u_ref = u_sum / w_sum;
        v_ref = v_sum / w_sum;
    }

    // Bulk Richardson number Ri_b(z)
    rib_col[0] = (real)0.0;
    for (int k = 1; k < nz; ++k) {
        real dB = -(grav * inv_rho_top) * (dT_col[k] * (T_ref - T_col[k])
                                         + dS_col[k] * (S_ref - S_col[k]));
        real du = u_ref - uT_col[k];
        real dv = v_ref - vT_col[k];
        real dV2 = du * du + dv * dv;

        // Jerlov Type I absorbed shortwave fraction above zc_col[k]
        real sw_rem = (real)0.67 * exp(-zc_col[k] / (real)1.0)
                    + (real)0.33 * exp(-zc_col[k] / (real)17.0);
        real bfl_k = b_ns + b_sw * ((real)1.0 - sw_rem);
        real wm_t, ws_t;
        kpp_vel_scales(EPS * zc_col[k], ustar, bfl_k, wm_t, ws_t);

        real n2_above = n2_if[k - 1];
        real n2_below = (k < nz - 1) ? n2_if[k] : n2_if[k - 1];
        real n2_c = (real)0.5 * (n2_above + n2_below);
        real n2_pos = (real)0.5 * (n2_c + sqrt(n2_c * n2_c + (real)1.0e-8));
        real N_t = sqrt(n2_pos + (real)1.0e-7);
        real vt2 = VT_COEFF * zc_col[k] * N_t * ws_t;

        rib_col[k] = dB * zc_col[k] / (dV2 + vt2 + (real)1.0e-4);
    }

    // C-infinity smooth LMD94 boundary-layer depth (monotone cumulative survival integral)
    real h_bl = zc_col[0];
    real surv = (real)1.0;
    for (int k = 1; k < nz; ++k) {
        real pass_k = (real)0.5 * ((real)1.0 - tanh((rib_col[k] - RIC) / (real)0.08));
        surv = surv * pass_k;
        h_bl = h_bl + surv * (zc_col[k] - zc_col[k - 1]);
    }

    // Surface buoyancy flux evaluated at h_bl
    real sw_at_h = (real)0.67 * exp(-h_bl / (real)1.0)
                 + (real)0.33 * exp(-h_bl / (real)17.0);
    real bfl = b_ns + b_sw * ((real)1.0 - sw_at_h);

    // C-infinity smooth stabilizing blend for Ekman & Monin-Obukhov limits (LMD94 eq. 24)
    real stab_w = (real)0.5 * ((real)1.0 + tanh(bfl / (real)1.0e-7));
    real bfl_pos = (real)0.5 * (bfl + sqrt(bfl * bfl + (real)1.0e-14));
    real f_abs = sqrt(f_cor[j] * f_cor[j] + (real)1.0e-10);
    real h_ek = (real)0.7 * ustar / f_abs;
    real h_mo = (ustar * ustar * ustar) / (VK * bfl_pos + (real)1.0e-8);
    real h_em = kpp_smin(h_ek, h_mo, (real)2.0);
    real h_stab = kpp_smin(h_bl, h_em, (real)2.0);
    h_bl = ((real)1.0 - stab_w) * h_bl + stab_w * h_stab;
    h_bl = kpp_smin(kpp_smax(h_bl, zc_col[0], (real)1.0), H_ij, (real)1.0);
    hbl[idx2] = h_bl;

    // Smooth unstable indicator for nonlocal transport
    real unst_ind = (real)0.5 * ((real)1.0 - tanh(bfl / (real)1.0e-7));

    // Compute Kv, Kt, ghat_T, ghat_S at each interface k (below cell k)
    for (int k = 0; k < nz; ++k) {
        int idx3 = k * stride + idx2;
        if (k == nz - 1) {
            Kv[idx3] = (real)0.0;
            Kt[idx3] = (real)0.0;
            ghat_T[idx3] = (real)0.0;
            ghat_S[idx3] = (real)0.0;
            continue;
        }

        // Interior mixing: shear instability + smooth convective adjustment + background
        // S^2 between the same levels lo and hi as N^2 (at least DZ_MIX_MIN apart)
        int lo = k;
        int hi = k + 1;
        for (int it = 0; it < nz; ++it) {
            if (zc_col[hi] - zc_col[lo] < DZ_MIX_MIN) {
                if (lo > 0 && (hi >= nz - 1 || k - lo <= hi - k - 1)) {
                    lo = lo - 1;
                } else if (hi < nz - 1) {
                    hi = hi + 1;
                }
            }
        }
        real dz_mid = (real)0.0;
        for (int m = 0; m < nz - 1; ++m) {
            if (m >= lo && m < hi) {
                dz_mid = dz_mid + (real)0.5 * (dz_col[m] + dz_col[m + 1]);
            }
        }
        real du_if = uT_col[lo] - uT_col[hi];
        real dv_if = vT_col[lo] - vT_col[hi];
        real shear2 = (du_if * du_if + dv_if * dv_if) / (dz_mid * dz_mid);
        real ri_g = n2_if[k] / (shear2 + (real)1.0e-6);

        real nu_sh = (real)0.0;
        if (ri_g <= (real)0.0) {
            nu_sh = NU0;
        } else if (ri_g < RI0) {
            real rr = ri_g / RI0;
            real one_m = (real)1.0 - rr * rr;
            nu_sh = NU0 * one_m * one_m * one_m;
        }

        // Convective adjustment only where the column is unstable (N^2 < 0); none in stable water.
        real conv_w = (n2_if[k] < (real)0.0) ? ((n2_if[k] * n2_if[k]) / (n2_if[k] * n2_if[k] + (real)1.0e-10)) : (real)0.0;
        real kt_int = KAPPA_BG + nu_sh + KAPPA_CONV * conv_w;
        real kv_int = NU_BG + nu_sh + KAPPA_CONV * conv_w;

        // Boundary-layer profile K(sigma) = h_bl * w(sigma) * G(sigma)
        real sigma = zw_col[k] / h_bl;
        real kt_tot = kt_int;
        real kv_tot = kv_int;
        real gh_t = (real)0.0;
        real gh_s = (real)0.0;

        if (sigma < (real)1.0) {
            real sig_cap = kpp_smin(sigma, EPS, (real)0.02);
            real sig_ws = stab_w * sigma + ((real)1.0 - stab_w) * sig_cap;
            real wm_k, ws_k;
            kpp_vel_scales(sig_ws * h_bl, ustar, bfl, wm_k, ws_k);
            real one_m_s = (real)1.0 - sigma;
            real G_s = sigma * one_m_s * one_m_s;
            kt_tot = kt_int + h_bl * ws_k * G_s;
            kv_tot = kv_int + h_bl * wm_k * G_s;

            real nl_fac = CS_NONLOCAL * G_s * unst_ind;
            gh_t = nl_fac * (q_ns_ij / (rho0 * cp0));
            gh_s = nl_fac * s_flx_eff;
        }

        Kv[idx3] = kv_tot;
        Kt[idx3] = kt_tot;
        ghat_T[idx3] = gh_t;
        ghat_S[idx3] = gh_s;
    }
}
