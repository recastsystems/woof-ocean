# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The surface freshwater flux is a volume flux. An evaporating column falls by fw / rho0 dt,
keeps its salt (the water leaves without it, so the top level grows saltier) and keeps a uniform
temperature uniform (the water leaves at the surface temperature); a raining column rises and
freshens its top level. Before, fw entered only as a virtual salt flux on the top level and the
sea level never moved with it: the Red Sea, which has no rivers and loses about 2 m of water a
year to the air, could draw no net inflow through Bab-el-Mandeb (its 15-day coupled mean was a
0.10 Sv net outflow from the start's sea level and could never turn)."""
import numpy as np
import pytest

pytestmark = pytest.mark.gpu

RHO0, CP0 = 1026.0, 3996.0


def _column_step(cp, fw_value, T0=20.0, S0=35.0, H0=600.0, dt=3600.0, nz=8, ny=3, nx=4):
    from gpuwm_ocean.runtime import Runtime
    d = 50.0e3
    f = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=np.float64))  # noqa: E731
    zf = np.linspace(0.0, 1.0, nz + 1) ** 1.5
    dzf = np.diff(zf)
    mask_v = np.ones((ny, nx))
    mask_v[-1] = 0.0
    g = {"H": f(np.full((ny, nx), H0)), "dz_frac": f(dzf), "dx_t": f(np.full(ny, d)), "dy_t": f(np.full(ny, d)),
         "dx_v": f(np.full(ny, d)), "area_t": f(np.full((ny, nx), d * d)), "mask_t": f(np.ones((ny, nx))),
         "mask_u": f(np.ones((ny, nx))), "mask_v": f(mask_v), "face_u": f(np.ones((ny, nx))),
         "face_v": f(np.ones((ny, nx))), "face_z_u": f(np.ones((nz, ny, nx))), "face_z_v": f(np.ones((nz, ny, nx)))}
    rt = Runtime(nz)
    z2 = np.zeros((ny, nx))
    fw = f(np.full((ny, nx), fw_value))
    eta = rt.call("ocean_bt_step_eta",
                  {"eta_in": f(z2), "ubt": f(z2), "vbt": f(z2), "fw": fw,
                   **{k: g[k] for k in ("dy_t", "dx_v", "face_u", "face_v", "area_t", "mask_t")}},
                  {"eta_out": (ny, nx)}, {"ny": ny, "nx": nx, "dt_bt": dt, "rho0": RHO0})["eta_out"]
    T = np.full((nz, ny, nx), T0)
    S = np.full((nz, ny, nx), S0)
    h = rt.call("ocean_tracer_adv_horiz",
                {"T_in": f(T), "S_in": f(S), "u": f(np.zeros(T.shape)), "v": f(np.zeros(T.shape)),
                 "eta_old": f(z2), "eta_new": eta, "ubt_mean": f(z2), "vbt_mean": f(z2), "fw": fw,
                 **{k: g[k] for k in ("H", "dz_frac", "dx_t", "dy_t", "dx_v", "area_t", "mask_t", "mask_u",
                                      "mask_v", "face_u", "face_v", "face_z_u", "face_z_v")}},
                {"T_mid": T.shape, "S_mid": T.shape, "w": T.shape},
                {"nz": nz, "ny": ny, "nx": nx, "dt": dt, "kappa_h": 0.0, "rho0": RHO0})
    z3 = cp.zeros(T.shape)
    vm = rt.call("ocean_tracer_vert_mix",
                 {"T_mid": h["T_mid"], "S_mid": h["S_mid"], "w": h["w"], "eta": eta, "Kt": z3, "ghat_T": z3,
                  "ghat_S": z3, "q_sw": f(z2), "q_ns": f(z2), "fw": fw, "T_fw": f(np.full((ny, nx), T0)),
                  "salt_flx": f(z2), "H": g["H"], "dz_frac": g["dz_frac"], "mask_t": g["mask_t"]},
                 {"T_out": T.shape, "S_out": T.shape, "q_frazil": (ny, nx)},
                 {"nz": nz, "ny": ny, "nx": nx, "dt": dt, "rho0": RHO0, "cp0": CP0})
    return (cp.asnumpy(eta), cp.asnumpy(vm["T_out"]), cp.asnumpy(vm["S_out"]), dzf)


@pytest.mark.parametrize("fw_value", [-2.0e-4, 3.0e-4])
def test_fresh_water_moves_the_sea_level_and_carries_no_salt(fw_value):
    cp = pytest.importorskip("cupy")
    H0, dt, T0, S0 = 600.0, 3600.0, 20.0, 35.0
    eta, T1, S1, dzf = _column_step(cp, fw_value, T0=T0, S0=S0, H0=H0, dt=dt)
    want = dt * fw_value / RHO0
    # the sea level moves by the water (Red Sea evaporation, 2 m a year, is 6e-5 kg m-2 s-1)
    assert np.abs(eta - want).max() <= 1e-15 + 1e-12 * abs(want), (eta[0, 0], want)
    # salt is kept: the column's content is unchanged though its volume is not
    h1 = H0 + eta
    content = (S1 * dzf[:, None, None] * h1[None]).sum(axis=0)
    assert np.abs(content - S0 * H0).max() <= 1e-12 * S0 * H0, np.abs(content - S0 * H0).max()
    # the water enters or leaves through the top: the top level carries the change (the levels
    # below see only the vertical step's small regularised exchange with it)
    top_change = (S1[0] - S0) * dzf[0] * h1           # psu m, the top level's content change
    assert np.abs(top_change / (-S0 * want) - 1.0).max() < 1e-3, top_change[0, 0] / (-S0 * want)
    assert (S1[0] > S0).all() if fw_value < 0 else (S1[0] < S0).all()
    # at the surface temperature, a uniform temperature stays uniform
    assert np.abs(T1 - T0).max() < 1e-12, np.abs(T1 - T0).max()
