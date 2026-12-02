// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 ArWen contributors
// Written from published papers; not bitwise to MOM6, CICE or any other ocean or sea-ice model.
// Ice-ocean basal heat flux, merge of open-water and ice fluxes into the ocean's surface
// forcing, and ice-fraction-weighted surface fields for the atmosphere.
//   McPhee, M. G. (1992). Turbulent heat flux in the upper ocean under sea ice.
//     J. Geophys. Res., 97, 5365-5379.
//   Large, W. G. and Yeager, S. G. (2004, 2009), as in coupler_bulk_ly04.cu.

#ifndef REAL_T
#define REAL_T double
#endif
typedef REAL_T real;

extern "C" __global__ void coupler_ice_ocean_merge(
    const real* __restrict__ ice_conc,
    const real* __restrict__ tsfc_ice,
    const real* __restrict__ albedo_ice,
    const real* __restrict__ sh_ice,
    const real* __restrict__ lh_ice,
    const real* __restrict__ u_ice,
    const real* __restrict__ v_ice,
    const real* __restrict__ tau_x_io,
    const real* __restrict__ tau_y_io,
    const real* __restrict__ fw_io,
    const real* __restrict__ salt_io,
    const real* __restrict__ q_ocn_excess,
    const real* __restrict__ sst_c,
    const real* __restrict__ sss_psu,
    const real* __restrict__ u_ocn,
    const real* __restrict__ v_ocn,
    const real* __restrict__ tau_x_ao,
    const real* __restrict__ tau_y_ao,
    const real* __restrict__ sh_ocn,
    const real* __restrict__ lh_ocn,
    const real* __restrict__ q_sw_ocn,
    const real* __restrict__ q_ns_ocn,
    const real* __restrict__ fw_ocn,
    const real* __restrict__ mask_t,
    real* __restrict__ tau_x_ocn,
    real* __restrict__ tau_y_ocn,
    real* __restrict__ q_sw_tot,
    real* __restrict__ q_ns_tot,
    real* __restrict__ fw_tot,
    real* __restrict__ salt_flx,
    real* __restrict__ q_io,
    real* __restrict__ T_sfc_comp,
    real* __restrict__ albedo_comp,
    real* __restrict__ sh_comp,
    real* __restrict__ lh_comp,
    real* __restrict__ taux_comp,
    real* __restrict__ tauy_comp,
    int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    if (mask_t[idx] <= (real)0.5) {
        tau_x_ocn[idx]   = (real)0.0;
        tau_y_ocn[idx]   = (real)0.0;
        q_sw_tot[idx]    = (real)0.0;
        q_ns_tot[idx]    = (real)0.0;
        fw_tot[idx]      = (real)0.0;
        salt_flx[idx]    = (real)0.0;
        q_io[idx]        = (real)0.0;
        T_sfc_comp[idx]  = (real)0.0;
        albedo_comp[idx] = (real)0.0;
        sh_comp[idx]     = (real)0.0;
        lh_comp[idx]     = (real)0.0;
        taux_comp[idx]   = (real)0.0;
        tauy_comp[idx]   = (real)0.0;
        return;
    }

    const real rho0      = (real)1026.0;
    const real cp0       = (real)3996.0;
    const real c_io_drag = (real)5.5e-3;
    const real c_h_io    = (real)6.0e-3;
    const real alb_ocn   = (real)0.066;

    real ai   = ice_conc[idx];
    real focn = (real)1.0 - ai;
    real sst  = sst_c[idx];
    real sss  = sss_psu[idx];
    real sst_K = sst + (real)273.15;

    // Ice-ocean basal heat flux (McPhee 1992): q_io > 0 means ocean -> ice
    real t_frz  = -(real)0.054 * sss;
    real du_io  = u_ice[idx] - u_ocn[idx];
    real dv_io  = v_ice[idx] - v_ocn[idx];
    real u_star = sqrt(c_io_drag * (du_io * du_io + dv_io * dv_io) + (real)2.5e-5);
    real qio    = ai * rho0 * cp0 * c_h_io * u_star * (sst - t_frz);

    // Merged ocean surface forcing
    real tx_o  = focn * tau_x_ao[idx] + ai * tau_x_io[idx];
    real ty_o  = focn * tau_y_ao[idx] + ai * tau_y_io[idx];
    real qsw_o = focn * q_sw_ocn[idx];
    real qns_o = focn * q_ns_ocn[idx] - qio + q_ocn_excess[idx];
    real fw_o  = focn * fw_ocn[idx] + fw_io[idx];
    real slt_o = salt_io[idx];

    // Ice-fraction weighted composite surface fields for atmosphere (W_o2a)
    real tsfc_c = focn * sst_K + ai * tsfc_ice[idx];
    real alb_c  = focn * alb_ocn + ai * albedo_ice[idx];
    real sh_c   = focn * sh_ocn[idx] + ai * sh_ice[idx];
    real lh_c   = focn * lh_ocn[idx] + ai * lh_ice[idx];

    tau_x_ocn[idx]   = tx_o;
    tau_y_ocn[idx]   = ty_o;
    q_sw_tot[idx]    = qsw_o;
    q_ns_tot[idx]    = qns_o;
    fw_tot[idx]      = fw_o;
    salt_flx[idx]    = slt_o;
    q_io[idx]        = qio;
    T_sfc_comp[idx]  = tsfc_c;
    albedo_comp[idx] = alb_c;
    sh_comp[idx]     = sh_c;
    lh_comp[idx]     = lh_c;
    taux_comp[idx]   = tx_o;
    tauy_comp[idx]   = ty_o;
}
