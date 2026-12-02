# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The ice-ocean exchange is charged once: the basal heat flux the merge kernel hands the ice
(per unit cell area, the ice fraction already in it) melts exactly that heat's worth of ice,
the ocean pays the same flux the ice was given, and the ice's growth and melt water changes
the ocean's salt by (S - S_ice) rho_ice / rho_w dv in all (brine plus the virtual salt flux on
the same water, once)."""
import numpy as np
import pytest

pytestmark = pytest.mark.gpu

RHO_ICE, RHO_W, L_F, S_ICE = 917.0, 1026.0, 333700.0, 4.0  # the kernel's constants


def _thermo(m, cp, a_old, q_io, sss=34.0, sst=-1.5):
    ny, nx = 1, 4
    n = ny * nx
    s2 = (ny, nx)
    full = lambda v: cp.full(s2, float(v), dtype=np.float64)
    ins = {"ice_conc_in": full(a_old), "ice_vol_in": full(2.0 * a_old), "snow_vol_in": full(0.0),
           "tsfc_in": full(-10.0), "T_ice_in": cp.full((m.n_ice, ny, nx), -6.0, dtype=np.float64),
           "sst_ocn": full(sst), "sss_ocn": full(sss), "q_io": cp.asarray(np.reshape(q_io, s2), dtype=np.float64),
           "q_frazil": full(0.0), "T_atm": full(263.15), "q_atm": full(1.5e-3), "p_atm": full(101325.0),
           "ch_ice": full(1.3e-3), "swdn": full(0.0), "lwdn": full(250.0), "snowfall": full(0.0),
           "mask_t": full(1.0)}
    # interface revision 2's over-ice inputs, unused here (use_prescribed_sfc = 0: the ice's own balance)
    for k in ("q_sfc_ice_in", "dq_dt_ice_in", "tsfc_ref_in", "sublim_ice_in", "rain_ice_in", "snow_ice_in",
              "sh_ice_in", "lh_ice_in", "alb_ice_in"):
        ins[k] = full(0.0)
    outs = {k: s2 for k in ("ice_conc_out", "ice_vol_out", "snow_vol_out", "tsfc_out", "albedo_ice",
                            "sh_ice", "lh_ice", "fw_io", "salt_io", "q_ocn_excess", "q_sfc_ice_out")}
    outs["T_ice_out"] = (m.n_ice, ny, nx)
    o = m.rt.call("seaice_thermo_multilayer", ins, outs,
                  {"dt": m.dt, "ny": ny, "nx": nx, "n_ice": m.n_ice, "use_prescribed_sfc": 0})
    return {k: cp.asnumpy(v).reshape(n) for k, v in o.items() if k not in ("T_ice_out", "q_sfc_ice_out")}, n


def test_basal_heat_is_charged_once_and_salt_once(tmp_path):
    import cupy as cp
    from gpuwm_ocean.model import CoupledOceanIce

    m = CoupledOceanIce.idealized("idealized-5deg", data_dir=tmp_path)
    a = 0.6
    q = np.array([0.0, 5.0, 20.0, 40.0])  # W/m2 of cell area, ocean to ice
    o, n = _thermo(m, cp, a, q)
    dv = o["ice_vol_out"] - o["ice_vol_out"][0]
    # every extra W/m2 of q_io melts q dt / (rho_ice L_f) of ice per unit cell area, not a times it
    np.testing.assert_allclose(dv[1:], -q[1:] * m.dt / (RHO_ICE * L_F), rtol=1e-10, atol=0.0)
    # salt: brine term plus the ocean's virtual salt flux on the same water equals
    # (S - S_ice) rho_ice / rho_w dv / dt (no snow here, so fw_io is the ice's water alone)
    v0 = 2.0 * a
    dvt = (o["ice_vol_out"] - v0) / m.dt
    total = o["salt_io"] - 34.0 * o["fw_io"] / RHO_W
    np.testing.assert_allclose(total, (34.0 - S_ICE) * (RHO_ICE / RHO_W) * dvt, rtol=1e-10, atol=1e-20)


def test_ocean_pays_the_basal_heat_the_ice_was_given(tmp_path):
    from gpuwm_ocean.model import CoupledOceanIce

    m = CoupledOceanIce.idealized("idealized-5deg", data_dir=tmp_path)
    s = m.run(m.initial_state(), 24)[0]
    seen = {}
    ice_fn = m._ice

    def spy(ice, f, over_ice=None):
        seen["q_io_ice"] = f["q_io"]
        return ice_fn(ice, f, over_ice)

    m._ice = spy
    try:
        ny, nx = m.ny, m.nx
        from gpuwm_ocean.model import AIR_REMAPPED
        air_o = {k: m._remap(s["air"][k], m.a2o, ny * nx, (ny, nx)) for k in AIR_REMAPPED}
        _oc, _ice, _qf, mg = m.surface_step(s, air_o)
    finally:
        m._ice = ice_fn
    assert mg["q_io"] is seen["q_io_ice"]
