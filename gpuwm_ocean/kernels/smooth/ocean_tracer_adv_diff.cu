// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 ArWen contributors
// Written from published papers; not bitwise to MOM6, CICE or any other ocean or sea-ice model.
// Horizontal tracer advection with a monotonized-central flux limiter and Laplacian diffusion;
// vertical advection (implicit upwind with a limited second-order correction), two-band shortwave absorption, KPP nonlocal transport, implicit vertical
// mixing and frazil formation at T_f = -0.054 S.
// Conservative in heat and salt: a level's thickness is dz_frac (H + eta) (z*), and the
// barotropic part of the layer volume fluxes is the mean of the barotropic transports the sea
// level took over the step's substeps, so each column's volume change equals its sea level change
// and the tracer content moves only between neighbours. The surface freshwater flux is a volume
// flux (fw / rho0 at the surface, in the sea level and in the top interface's vertical velocity):
// the water enters or leaves through the top of the column with no salt and at the temperature
// T_fw, so salt content changes only through the ice's salt flux and the volume carries the rest.
//   Sweby, P. K. (1984). High resolution schemes using flux limiters for hyperbolic
//     conservation laws. SIAM J. Numer. Anal., 21, 995-1011.
//   Adcroft, A., et al. (2019). J. Adv. Model. Earth Syst., 11, 3167-3211.
//   Large, W. G., McWilliams, J. C. and Doney, S. C. (1994). Rev. Geophys., 32, 363-403.
// SMOOTHED-LIMITER VARIANT (opt-in, regularise="limiter"): not the forecast kernel. The
// horizontal flux limiter is a smooth van Leer form with dc*dc + 1e-4 in place of the
// forecast's monotonized-central limiter; where neighbour differences are under about 0.01 K
// or psu it falls to first-order upwind (more numerical diffusion in a weak-gradient interior).
// The vertical step is the forecast's, unchanged. By default its derivative stands in for the
// forecast kernel's in the tangent-linear and adjoint only; with smooth_forward=True the
// forecast runs it.

#ifndef REAL_T
#define REAL_T double
#endif
typedef REAL_T real;

#ifndef OCN_MAX_NZ
#define OCN_MAX_NZ 32
#endif

__device__ __forceinline__ real tvd_mc_face_flux(
    real vol_flx,
    real phi_mm,
    real phi_m,
    real phi_p,
    real phi_pp,
    real mask_mm,
    real mask_pp,
    real diff_cond)
{
    real dc = phi_p - phi_m;
    real adv;
    if (vol_flx >= (real)0.0) {
        real du = (mask_mm > (real)0.5) ? (phi_m - phi_mm) : (real)0.0;
        real r = (du * dc) / (dc * dc + (real)1.0e-4);
        real r_pos = (r > (real)0.0) ? (r * r * r / (r * r + (real)1.0e-4)) : (real)0.0;
        real lim = ((real)2.0 * r_pos) / ((real)1.0 + r_pos);
        real phi_f = phi_m + (real)0.5 * lim * dc;
        adv = vol_flx * phi_f;
    } else {
        real du = (mask_pp > (real)0.5) ? (phi_pp - phi_p) : (real)0.0;
        real r = (du * dc) / (dc * dc + (real)1.0e-4);
        real r_pos = (r > (real)0.0) ? (r * r * r / (r * r + (real)1.0e-4)) : (real)0.0;
        real lim = ((real)2.0 * r_pos) / ((real)1.0 + r_pos);
        real phi_f = phi_p - (real)0.5 * lim * dc;
        adv = vol_flx * phi_f;
    }
    real diff = -diff_cond * dc;
    return adv + diff;
}

__global__ void ocean_tracer_adv_horiz(
    const real* __restrict__ T_in,
    const real* __restrict__ S_in,
    const real* __restrict__ u,
    const real* __restrict__ v,
    const real* __restrict__ eta_old,
    const real* __restrict__ eta_new,
    const real* __restrict__ ubt_mean,
    const real* __restrict__ vbt_mean,
    const real* __restrict__ H,
    const real* __restrict__ dz_frac,
    const real* __restrict__ dx_t,
    const real* __restrict__ dy_t,
    const real* __restrict__ dx_v,
    const real* __restrict__ area_t,
    const real* __restrict__ mask_t,
    const real* __restrict__ mask_u,
    const real* __restrict__ mask_v,
    const real* __restrict__ face_u,
    const real* __restrict__ face_v,
    const real* __restrict__ face_z_u,
    const real* __restrict__ face_z_v,
    const real* __restrict__ fw,
    real* __restrict__ T_mid,
    real* __restrict__ S_mid,
    real* __restrict__ w,
    int nz,
    int ny,
    int nx,
    real dt,
    real kappa_h,
    real rho0,
    int j_offset,
    int j_end)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = j_offset + blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= nx || j >= j_end) return;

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
    int im2 = (im1 == 0) ? (nx - 1) : (im1 - 1);
    int ip1 = (i + 1 == nx) ? 0 : (i + 1);
    int ip2 = (ip1 + 1 == nx) ? 0 : (ip1 + 1);

    int jm1 = (j > 0) ? (j - 1) : 0;
    int jm2 = (jm1 > 0) ? (jm1 - 1) : 0;
    int jp1 = (j + 1 < ny) ? (j + 1) : (ny - 1);
    int jp2 = (jp1 + 1 < ny) ? (jp1 + 1) : (ny - 1);

    int idx_w1 = j * nx + im1;
    int idx_w2 = j * nx + im2;
    int idx_e1 = j * nx + ip1;
    int idx_e2 = j * nx + ip2;
    int idx_s1 = jm1 * nx + i;
    int idx_s2 = jm2 * nx + i;
    int idx_n1 = jp1 * nx + i;
    int idx_n2 = jp2 * nx + i;

    real m_ue = mask_u[idx2];
    real m_uw = mask_u[idx_w1];
    real m_vn = mask_v[idx2];
    real m_vs = (real)0.0;
    if (j > 0) m_vs = mask_v[idx_s1];
    // the open share of each face's width: under 1 where a strait is narrower than the face
    // (set by gpuwm-ocean-bathy from the 60 s source; 1 elsewhere)
    real w_ue = face_u[idx2];
    real w_uw = face_u[idx_w1];
    real w_vn = face_v[idx2];
    real w_vs = (real)1.0;
    if (j > 0) w_vs = face_v[idx_s1];

    real m_w1 = mask_t[idx_w1];
    real m_w2 = mask_t[idx_w2];
    real m_e1 = mask_t[idx_e1];
    real m_e2 = mask_t[idx_e2];
    real m_s1 = (real)0.0;
    if (j > 0) m_s1 = mask_t[idx_s1];
    real m_s2 = (real)0.0;
    if (j > 1) m_s2 = mask_t[idx_s2];
    real m_n1 = (real)0.0;
    if (j + 1 < ny) m_n1 = mask_t[idx_n1];
    real m_n2 = (real)0.0;
    if (j + 2 < ny) m_n2 = mask_t[idx_n2];

    real H_c = H[idx2];
    real H_ue = (real)0.5 * (H_c + H[idx_e1]);
    real H_uw = (real)0.5 * (H_c + H[idx_w1]);
    real H_vn = (real)0.5 * (H_c + H[idx_n1]);
    real H_vs = H_c;
    if (j > 0) H_vs = (real)0.5 * (H_c + H[idx_s1]);

    real dx_c = dx_t[j];
    real dy_c = dy_t[j];
    real dy_n = (real)0.5 * (dy_t[j] + dy_t[jp1]);
    real dy_s = dy_c;
    if (j > 0) dy_s = (real)0.5 * (dy_t[j] + dy_t[jm1]);
    real dx_vn = dx_v[j];
    real dx_vs = dx_c;
    if (j > 0) dx_vs = dx_v[jm1];
    real area_c = area_t[idx2];

    real kh_x = fmin(kappa_h, (real)0.08 * dx_c * dx_c / dt);
    real kh_yn = fmin(kappa_h, (real)0.08 * dy_n * dy_n / dt);
    real kh_ys = fmin(kappa_h, (real)0.08 * dy_s * dy_s / dt);

    real div_vol[OCN_MAX_NZ];
    real div_vol_col = (real)0.0;

    // each face's open share on each level (a narrowed face's section, zero below its deepest
    // point; the face's share on every level elsewhere), and that over the face's share: a level's
    // weight in the face's depth mean (1 on a face open across its width)
    real z_ue[OCN_MAX_NZ];
    real z_uw[OCN_MAX_NZ];
    real z_vn[OCN_MAX_NZ];
    real z_vs[OCN_MAX_NZ];
    for (int k = 0; k < nz; ++k) {
        int base = k * stride;
        z_ue[k] = face_z_u[base + idx2];
        z_uw[k] = face_z_u[base + idx_w1];
        z_vn[k] = face_z_v[base + idx2];
        z_vs[k] = (real)1.0;
        if (j > 0) z_vs[k] = face_z_v[base + idx_s1];
    }

    // column means of the velocity at the four faces over their open sections, and the barotropic
    // transports the sea level took (substep mean): the layer flux is its baroclinic part plus the
    // level's share of that transport
    real ub_e = (real)0.0;
    real ub_w = (real)0.0;
    real vb_n = (real)0.0;
    real vb_s = (real)0.0;
    for (int k = 0; k < nz; ++k) {
        int base = k * stride;
        real dzf = dz_frac[k];
        // (a closed face has no share to divide by, and no current)
        if (m_ue > (real)0.5) ub_e = ub_e + ((z_ue[k] / w_ue) * dzf) * u[base + idx2];
        if (m_uw > (real)0.5) ub_w = ub_w + ((z_uw[k] / w_uw) * dzf) * u[base + idx_w1];
        if (m_vn > (real)0.5) vb_n = vb_n + ((z_vn[k] / w_vn) * dzf) * v[base + idx2];
        if (m_vs > (real)0.5) vb_s = vb_s + ((z_vs[k] / w_vs) * dzf) * v[base + idx_s1];
    }
    real U_e = ubt_mean[idx2] * dy_c * w_ue;
    real U_w = ubt_mean[idx_w1] * dy_c * w_uw;
    real V_n = vbt_mean[idx2] * dx_vn * w_vn;
    real V_s = (real)0.0;
    if (j > 0) V_s = vbt_mean[idx_s1] * dx_vs * w_vs;

    // Pass 1: compute layer horizontal volume divergence and column-integrated barotropic divergence
    for (int k = 0; k < nz; ++k) {
        int base = k * stride;
        real dzf = dz_frac[k];
        real dz_ue = H_ue * dzf;
        real dz_uw = H_uw * dzf;
        real dz_vn = H_vn * dzf;
        real dz_vs = H_vs * dzf;

        real vol_e = (m_ue > (real)0.5) ? ((u[base + idx2] - ub_e) * dy_c * z_ue[k] * dz_ue + ((z_ue[k] / w_ue) * dzf) * U_e) : (real)0.0;
        real vol_w = (m_uw > (real)0.5) ? ((u[base + idx_w1] - ub_w) * dy_c * z_uw[k] * dz_uw + ((z_uw[k] / w_uw) * dzf) * U_w) : (real)0.0;
        real vol_n = (m_vn > (real)0.5) ? ((v[base + idx2] - vb_n) * dx_vn * z_vn[k] * dz_vn + ((z_vn[k] / w_vn) * dzf) * V_n) : (real)0.0;
        real vol_s = (m_vs > (real)0.5) ? ((v[base + idx_s1] - vb_s) * dx_vs * z_vs[k] * dz_vs + ((z_vs[k] / w_vs) * dzf) * V_s) : (real)0.0;

        real dv_k = (vol_e - vol_w) + (vol_n - vol_s);
        div_vol[k] = dv_k;
        div_vol_col = div_vol_col + dv_k;
    }

    // Pass 2: conservative TVD horizontal advection + diffusion on z* levels: the content
    // T dz_frac (H + eta_old) area less the net face fluxes, over the new volume
    // dz_frac (H + eta_new) area; the vertical step moves the rest of each layer's volume change
    real h_old = H_c + eta_old[idx2];
    real h_new = H_c + eta_new[idx2];
    for (int k = 0; k < nz; ++k) {
        int base = k * stride;
        real dzf = dz_frac[k];
        real dz_ue = H_ue * dzf;
        real dz_uw = H_uw * dzf;
        real dz_vn = H_vn * dzf;
        real dz_vs = H_vs * dzf;

        real vol_e = (m_ue > (real)0.5) ? ((u[base + idx2] - ub_e) * dy_c * z_ue[k] * dz_ue + ((z_ue[k] / w_ue) * dzf) * U_e) : (real)0.0;
        real vol_w = (m_uw > (real)0.5) ? ((u[base + idx_w1] - ub_w) * dy_c * z_uw[k] * dz_uw + ((z_uw[k] / w_uw) * dzf) * U_w) : (real)0.0;
        real vol_n = (m_vn > (real)0.5) ? ((v[base + idx2] - vb_n) * dx_vn * z_vn[k] * dz_vn + ((z_vn[k] / w_vn) * dzf) * V_n) : (real)0.0;
        real vol_s = (m_vs > (real)0.5) ? ((v[base + idx_s1] - vb_s) * dx_vs * z_vs[k] * dz_vs + ((z_vs[k] / w_vs) * dzf) * V_s) : (real)0.0;

        real cond_e = kh_x * dy_c * z_ue[k] * dz_ue / dx_c;
        real cond_w = kh_x * dy_c * z_uw[k] * dz_uw / dx_c;
        real cond_n = kh_yn * dx_vn * z_vn[k] * dz_vn / dy_n;
        real cond_s = kh_ys * dx_vs * z_vs[k] * dz_vs / dy_s;

        real Tc = T_in[base + idx2];
        real Tw1 = T_in[base + idx_w1];
        real Tw2 = T_in[base + idx_w2];
        real Te1 = T_in[base + idx_e1];
        real Te2 = T_in[base + idx_e2];
        real Ts1 = T_in[base + idx_s1];
        real Ts2 = T_in[base + idx_s2];
        real Tn1 = T_in[base + idx_n1];
        real Tn2 = T_in[base + idx_n2];

        real fT_e = (m_ue > (real)0.5) ? tvd_mc_face_flux(vol_e, Tw1, Tc, Te1, Te2, m_w1, m_e2, cond_e) : (real)0.0;
        real fT_w = (m_uw > (real)0.5) ? tvd_mc_face_flux(vol_w, Tw2, Tw1, Tc, Te1, m_w2, m_e1, cond_w) : (real)0.0;
        real fT_n = (m_vn > (real)0.5) ? tvd_mc_face_flux(vol_n, Ts1, Tc, Tn1, Tn2, m_s1, m_n2, cond_n) : (real)0.0;
        real fT_s = (m_vs > (real)0.5) ? tvd_mc_face_flux(vol_s, Ts2, Ts1, Tc, Tn1, m_s2, m_n1, cond_s) : (real)0.0;

        real vol_old = area_c * dzf * h_old;
        real vol_new = area_c * dzf * h_new;
        T_mid[base + idx2] = (Tc * vol_old - dt * ((fT_e - fT_w) + (fT_n - fT_s))) / vol_new;

        real Sc = S_in[base + idx2];
        real Sw1 = S_in[base + idx_w1];
        real Sw2 = S_in[base + idx_w2];
        real Se1 = S_in[base + idx_e1];
        real Se2 = S_in[base + idx_e2];
        real Ss1 = S_in[base + idx_s1];
        real Ss2 = S_in[base + idx_s2];
        real Sn1 = S_in[base + idx_n1];
        real Sn2 = S_in[base + idx_n2];

        real fS_e = (m_ue > (real)0.5) ? tvd_mc_face_flux(vol_e, Sw1, Sc, Se1, Se2, m_w1, m_e2, cond_e) : (real)0.0;
        real fS_w = (m_uw > (real)0.5) ? tvd_mc_face_flux(vol_w, Sw2, Sw1, Sc, Se1, m_w2, m_e1, cond_w) : (real)0.0;
        real fS_n = (m_vn > (real)0.5) ? tvd_mc_face_flux(vol_n, Ss1, Sc, Sn1, Sn2, m_s1, m_n2, cond_n) : (real)0.0;
        real fS_s = (m_vs > (real)0.5) ? tvd_mc_face_flux(vol_s, Ss2, Ss1, Sc, Sn1, m_s2, m_n1, cond_s) : (real)0.0;

        S_mid[base + idx2] = (Sc * vol_old - dt * ((fS_e - fS_w) + (fS_n - fS_s))) / vol_new;
    }

    // Integrate the vertical velocity w[k] (at interface below layer k, positive upward). Each
    // level stretches with the column (z*): by its share dz_frac of the column's volume change,
    // the transport's convergence plus the surface freshwater volume fw / rho0 area, which enters
    // or leaves through the top (the top interface's velocity is -fw / rho0)
    real fw_vol = fw[idx2] * area_c / rho0;
    real w_bot = (real)0.0;
    w[(nz - 1) * stride + idx2] = (real)0.0;
    for (int k = nz - 1; k >= 1; --k) {
        real w_above = w_bot - (div_vol[k] - dz_frac[k] * (div_vol_col - fw_vol)) / area_c;
        w[(k - 1) * stride + idx2] = w_above;
        w_bot = w_above;
    }
}

__device__ __forceinline__ real smooth_pos(real x, real scale)
{
    real z = x / scale;
    if (z > (real)20.0) return x;
    if (z < (real)(-20.0)) return (real)0.0;
    return scale * log1p(exp(z));
}

__global__ void ocean_tracer_vert_mix(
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
    int nz,
    int ny,
    int nx,
    real dt,
    real rho0,
    real cp0,
    int j_offset,
    int j_end)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = j_offset + blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= nx || j >= j_end) return;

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

    real H_ij = H[idx2] + eta[idx2];  // z* column thickness
    real dz_col[OCN_MAX_NZ];
    real a_tri[OCN_MAX_NZ];
    real b_tri[OCN_MAX_NZ];
    real c_tri[OCN_MAX_NZ];
    real rhs_T[OCN_MAX_NZ];
    real rhs_S[OCN_MAX_NZ];
    real cp_T[OCN_MAX_NZ];
    real dp_T[OCN_MAX_NZ];
    real dp_S[OCN_MAX_NZ];
    real T_sol[OCN_MAX_NZ];
    real S_sol[OCN_MAX_NZ];

    real q_sw_ij = q_sw[idx2];
    real q_ns_ij = q_ns[idx2];
    real fw_ij = fw[idx2];
    real sflx_ij = salt_flx[idx2];

    real z_top = (real)0.0;
    real sw_prev = (real)1.0;

    for (int k = 0; k < nz; ++k) {
        int idx3 = k * stride + idx2;
        real dzk = H_ij * dz_frac[k];
        dz_col[k] = dzk;
        real z_bot = z_top + dzk;

        // Jerlov Type I two-band penetrative shortwave (R=0.67, z1=1m, z2=17m)
        real sw_bot = (k == nz - 1)
            ? (real)0.0
            : ((real)0.67 * exp(-z_bot / (real)1.0) + (real)0.33 * exp(-z_bot / (real)17.0));
        real f_abs = sw_prev - sw_bot;

        real rT = (dt / dzk) * (q_sw_ij * f_abs / (rho0 * cp0));
        real rS = (real)0.0;

        if (k == 0) {
            rT = rT + (dt / dzk) * (q_ns_ij / (rho0 * cp0));
            // the surface water carries no salt (its volume dilutes or concentrates the level
            // through the sea level: no virtual salt flux) and its heat at T_fw
            rT = rT + (dt / dzk) * (fw_ij / rho0) * T_fw[idx2];
            rS = rS + (dt / dzk) * sflx_ij;
        }

        // KPP nonlocal transport flux divergence (exact column conservation)
        real ghT_abv = (k > 0) ? ghat_T[(k - 1) * stride + idx2] : (real)0.0;
        real ghT_blw = (k < nz - 1) ? ghat_T[idx3] : (real)0.0;
        real ghS_abv = (k > 0) ? ghat_S[(k - 1) * stride + idx2] : (real)0.0;
        real ghS_blw = (k < nz - 1) ? ghat_S[idx3] : (real)0.0;

        rhs_T[k] = rT + (dt / dzk) * (ghT_abv - ghT_blw);
        rhs_S[k] = rS + (dt / dzk) * (ghS_abv - ghS_blw);

        z_top = z_bot;
        sw_prev = sw_bot;
    }

    // Second-order vertical advection. The implicit step below is first-order upwind, and its
    // numerical diffusion, 0.5 |w| dz, carried heat down out of the upper ocean: about 950 W/m2
    // out of the tropical upper 120 m of the coupled real start, against 250 W/m2 by the
    // centred flux. An explicit limited correction per interface (monotonized-central limiter,
    // Sweby 1984) restores the second-order face value where the interface's Courant number
    // |w| dt / dz is under one, and leaves the upwind step alone where it is not. Conservative:
    // what one level gains through an interface the other loses.
    // The face values are taken from each level's concentration after the horizontal step: its
    // content T_mid dz over the volume that step left it, dz + dt (w_above - w_below) (the volume
    // the vertical step then brings back to dz). T_mid itself is content over dz, not a
    // concentration, where the level's horizontal flow diverges: a uniform tracer c leaves the
    // horizontal step as c (dz + dt (w_above - w_below)) / dz, and differences of T_mid carried c
    // times that divergence into the correction (a uniform 35 psu moved by 0.0125 psu in one
    // 600 s step at 0.25 degree, and the density noise it made grew the deep currents to
    // 9 m/s in two days). A level the horizontal step left with under half its volume has no
    // correction at its interfaces (the upwind step alone).
    real Tq[OCN_MAX_NZ];
    real Sq[OCN_MAX_NZ];
    real okq[OCN_MAX_NZ];
    for (int k = 0; k < nz; ++k) {
        // (the top interface carries the surface freshwater: -fw / rho0)
        real w_abv = (k > 0) ? w[(k - 1) * stride + idx2] : -(fw_ij / rho0);
        real w_blw = (k < nz - 1) ? w[k * stride + idx2] : (real)0.0;
        real vh = dz_col[k] + dt * (w_abv - w_blw);
        real ok = (vh > (real)0.5 * dz_col[k]) ? (real)1.0 : (real)0.0;
        real vq = (ok > (real)0.5) ? vh : dz_col[k];
        Tq[k] = T_mid[k * stride + idx2] * dz_col[k] / vq;
        Sq[k] = S_mid[k * stride + idx2] * dz_col[k] / vq;
        okq[k] = ok;
    }
    for (int k = 0; k < nz - 1; ++k) {
        real wk = w[k * stride + idx2];                      // interface below level k, upward
        int up = (wk > (real)0.0) ? 1 : 0;                   // 1: the flow comes from below
        int km = (up == 1) ? (k + 1) : k;                    // upwind level
        int kp = (up == 1) ? k : (k + 1);                    // downwind level
        int kmm = (up == 1) ? (k + 2) : (k - 1);             // beyond the upwind level
        int has_mm = (kmm >= 0 && kmm < nz) ? 1 : 0;
        int kmm_c = (has_mm == 1) ? kmm : km;
        real cour = fabs(wk) * dt / dz_col[km];
        real on = (cour < (real)1.0) ? okq[km] * okq[kp] * okq[kmm_c] : (real)0.0;
        real Tm = Tq[km];
        real Tp = Tq[kp];
        real Tmm = Tq[kmm_c];
        real Sm = Sq[km];
        real Sp = Sq[kp];
        real Smm = Sq[kmm_c];
        real dcT = Tp - Tm;
        real duT = Tm - Tmm;
        real rT_ = (duT * dcT) / (dcT * dcT + (real)1.0e-12);
        real lT = fmax((real)0.0, fmin(fmin((real)2.0 * rT_, (real)0.5 * ((real)1.0 + rT_)), (real)2.0));
        real dcS = Sp - Sm;
        real duS = Sm - Smm;
        real rS_ = (duS * dcS) / (dcS * dcS + (real)1.0e-12);
        real lS = fmax((real)0.0, fmin(fmin((real)2.0 * rS_, (real)0.5 * ((real)1.0 + rS_)), (real)2.0));
        real fT = wk * on * (real)0.5 * ((real)1.0 - cour) * lT * dcT;
        real fS = wk * on * (real)0.5 * ((real)1.0 - cour) * lS * dcS;
        rhs_T[k] = rhs_T[k] + (dt / dz_col[k]) * fT;
        rhs_T[k + 1] = rhs_T[k + 1] - (dt / dz_col[k + 1]) * fT;
        rhs_S[k] = rhs_S[k] + (dt / dz_col[k]) * fS;
        rhs_S[k + 1] = rhs_S[k + 1] - (dt / dz_col[k + 1]) * fS;
    }

    // Build conservative implicit vertical upwind-advection + vertical-diffusion matrix
    for (int k = 0; k < nz; ++k) {
        real c_abv_dn = (real)0.0;
        real c_abv_up = (real)0.0;
        real c_blw_up = (real)0.0;
        real c_blw_dn = (real)0.0;

        if (k > 0) {
            int idx_m = (k - 1) * stride + idx2;
            real dz_m = (real)0.5 * (dz_col[k - 1] + dz_col[k]);
            real diff_m = Kt[idx_m] / dz_m;
            real wm = w[idx_m];
            real w_abs = sqrt(wm * wm + (real)1.0e-12);
            real w_up = (real)0.5 * (wm + w_abs);
            real w_dn = (real)0.5 * (-wm + w_abs);
            c_abv_dn = diff_m + w_dn;
            c_abv_up = diff_m + w_up;
        }
        if (k < nz - 1) {
            int idx_k = k * stride + idx2;
            real dz_p = (real)0.5 * (dz_col[k] + dz_col[k + 1]);
            real diff_p = Kt[idx_k] / dz_p;
            real wp = w[idx_k];
            real w_abs = sqrt(wp * wp + (real)1.0e-12);
            real w_up = (real)0.5 * (wp + w_abs);
            real w_dn = (real)0.5 * (-wp + w_abs);
            c_blw_up = diff_p + w_up;
            c_blw_dn = diff_p + w_dn;
        }

        real inv_dz = dt / dz_col[k];
        a_tri[k] = -inv_dz * c_abv_dn;
        c_tri[k] = -inv_dz * c_blw_up;
        b_tri[k] = (real)1.0 + inv_dz * (c_abv_up + c_blw_dn);
        // The step is solved for its increment: A (x - x_mid) = rhs - (A - I) x_mid, where rhs holds
        // the increments alone and (A - I) x_mid is formed from level differences (diffusion through
        // each interface, and the upwind fluxes). The same solution; but solving A x = x_mid + rhs
        // directly makes the derivative carry Kt's tangent times the levels' whole values, which
        // cancel between neighbouring levels of a well-mixed column: KPP's Kt tangents reach 1e2 to
        // 1e3 there, and the tangent-linear and the adjoint each kept about 1e-9 of rounding from
        // it (docs/adjoint.md, the 6-step whole-model G2)
        int i3 = k * stride + idx2;
        real Tk = T_mid[i3];
        real Sk = S_mid[i3];
        real AmT = (real)0.0;
        real AmS = (real)0.0;
        if (k > 0) {
            int im = (k - 1) * stride + idx2;
            real dz_m = (real)0.5 * (dz_col[k - 1] + dz_col[k]);
            real dm = Kt[im] / dz_m;
            real wm = w[im];
            real wa = sqrt(wm * wm + (real)1.0e-12);
            real wu = (real)0.5 * (wm + wa);
            real wd = (real)0.5 * (-wm + wa);
            AmT = AmT + dm * (Tk - T_mid[im]) + wu * Tk - wd * T_mid[im];
            AmS = AmS + dm * (Sk - S_mid[im]) + wu * Sk - wd * S_mid[im];
        }
        if (k < nz - 1) {
            int ip = (k + 1) * stride + idx2;
            real dz_p = (real)0.5 * (dz_col[k] + dz_col[k + 1]);
            real dp = Kt[i3] / dz_p;
            real wp = w[i3];
            real wa = sqrt(wp * wp + (real)1.0e-12);
            real wu = (real)0.5 * (wp + wa);
            real wd = (real)0.5 * (-wp + wa);
            AmT = AmT + dp * (Tk - T_mid[ip]) + wd * Tk - wu * T_mid[ip];
            AmS = AmS + dp * (Sk - S_mid[ip]) + wd * Sk - wu * S_mid[ip];
        }
        rhs_T[k] = rhs_T[k] - inv_dz * AmT;
        rhs_S[k] = rhs_S[k] - inv_dz * AmS;
    }

    // Shared Thomas elimination for T and S
    cp_T[0] = c_tri[0] / b_tri[0];
    dp_T[0] = rhs_T[0] / b_tri[0];
    dp_S[0] = rhs_S[0] / b_tri[0];
    for (int k = 1; k < nz; ++k) {
        real denom = b_tri[k] - a_tri[k] * cp_T[k - 1];
        cp_T[k] = c_tri[k] / denom;
        dp_T[k] = (rhs_T[k] - a_tri[k] * dp_T[k - 1]) / denom;
        dp_S[k] = (rhs_S[k] - a_tri[k] * dp_S[k - 1]) / denom;
    }
    T_sol[nz - 1] = dp_T[nz - 1];
    S_sol[nz - 1] = dp_S[nz - 1];
    for (int k = nz - 2; k >= 0; --k) {
        T_sol[k] = dp_T[k] - cp_T[k] * T_sol[k + 1];
        S_sol[k] = dp_S[k] - cp_T[k] * S_sol[k + 1];
    }
    for (int k = 0; k < nz; ++k) {
        T_sol[k] = T_mid[k * stride + idx2] + T_sol[k];
        S_sol[k] = S_mid[k * stride + idx2] + S_sol[k];
    }

    // Frazil freezing check: T_f(S) = -0.054 * S; smooth clamp & exact heat flux q_frazil [W/m^2]
    real q_frz = (real)0.0;
    for (int k = 0; k < nz; ++k) {
        int idx3 = k * stride + idx2;
        real s_k = fmax(S_sol[k], (real)0.1);
        real t_f = (real)(-0.054) * s_k;
        real deficit = smooth_pos(t_f - T_sol[k], (real)0.002);
        T_out[idx3] = T_sol[k] + deficit;
        S_out[idx3] = s_k;
        q_frz = q_frz + deficit * rho0 * cp0 * dz_col[k] / dt;
    }
    q_frazil[idx2] = q_frz;
}
