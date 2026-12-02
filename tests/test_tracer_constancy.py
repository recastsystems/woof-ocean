# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""A uniform tracer stays uniform through the tracer step (horizontal, then vertical with its
second-order correction) in a flow whose levels diverge. The horizontal stage leaves a uniform
c as c (dz + dt (w_above - w_below)) / dz; the vertical correction must take its differences
from the concentration, not from that. On the step before this test the correction used the
horizontal stage's output directly, and a uniform 35 psu moved by 0.0125 psu in one 600 s step
of the 0.25 degree real case (deep Weddell Sea), and here by 2.8e-4 psu (1.6e-5 K for a
uniform 2 C); now both stay within 1.5e-14."""
import numpy as np
import pytest

pytestmark = pytest.mark.gpu


def _tracer_step(rt, cp, T, S, u, v, H, dzf, dt):
    nz, ny, nx = T.shape
    d = 25.0e3
    f = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=np.float64))  # noqa: E731
    mask_t = np.ones((ny, nx))
    mask_u = np.ones((ny, nx))
    mask_v = np.ones((ny, nx))
    mask_v[-1] = 0.0
    z2 = np.zeros((ny, nx))
    g = {"H": f(H), "dz_frac": f(dzf), "dx_t": f(np.full(ny, d)), "dy_t": f(np.full(ny, d)),
         "dx_v": f(np.full(ny, d)), "area_t": f(np.full((ny, nx), d * d)), "mask_t": f(mask_t),
         "mask_u": f(mask_u), "mask_v": f(mask_v), "face_u": f(np.ones((ny, nx))), "face_v": f(np.ones((ny, nx))),
         "face_z_u": f(np.ones(T.shape)), "face_z_v": f(np.ones(T.shape))}
    dims = {"nz": nz, "ny": ny, "nx": nx}
    h = rt.call("ocean_tracer_adv_horiz",
                {"T_in": f(T), "S_in": f(S), "u": f(u), "v": f(v), "eta_old": f(z2), "eta_new": f(z2),
                 "ubt_mean": f(z2), "vbt_mean": f(z2), **{k: g[k] for k in (
                     "H", "dz_frac", "dx_t", "dy_t", "dx_v", "area_t", "mask_t", "mask_u", "mask_v", "face_u", "face_v",
                     "face_z_u", "face_z_v")}, "fw": f(z2)},
                {"T_mid": T.shape, "S_mid": T.shape, "w": T.shape}, {**dims, "dt": dt, "kappa_h": 0.0, "rho0": 1026.0})
    z3 = cp.zeros(T.shape)
    vm = rt.call("ocean_tracer_vert_mix",
                 {"T_mid": h["T_mid"], "S_mid": h["S_mid"], "w": h["w"], "eta": f(z2), "Kt": z3, "ghat_T": z3,
                  "ghat_S": z3, "q_sw": f(z2), "q_ns": f(z2), "fw": f(z2), "T_fw": f(z2), "salt_flx": f(z2), "H": g["H"],
                  "dz_frac": g["dz_frac"], "mask_t": g["mask_t"]},
                 {"T_out": T.shape, "S_out": T.shape, "q_frazil": (ny, nx)},
                 {**dims, "dt": dt, "rho0": 1026.0, "cp0": 3996.0})
    return cp.asnumpy(vm["T_out"]), cp.asnumpy(vm["S_out"]), cp.asnumpy(h["w"])


def test_a_uniform_tracer_stays_uniform_where_the_levels_diverge():
    cp = pytest.importorskip("cupy")
    from gpuwm_ocean.runtime import Runtime
    nz, ny, nx, dt = 12, 4, 16, 600.0
    zf = np.linspace(0.0, 1.0, nz + 1) ** 2.0
    dzf = np.diff(zf)
    x = np.arange(nx) * 2.0 * np.pi / nx
    H = np.broadcast_to(4000.0 - 600.0 * np.cos(x)[None, :], (ny, nx)).copy()   # a sloping floor, rx0 under 0.2
    k = np.arange(nz)[:, None, None]
    # level currents of 0.5 m/s that change sign with depth and along x: the levels diverge
    u = 0.5 * np.cos(np.pi * (k + 0.5) / nz) * np.sin(x)[None, None, :] * np.ones((1, ny, 1))
    v = 0.2 * np.sin(np.pi * (k + 0.5) / nz) * np.cos(2.0 * x)[None, None, :] * np.ones((1, ny, 1))
    v[:, -1] = 0.0
    rt = Runtime(nz)
    T = np.full((nz, ny, nx), 2.0)
    S = np.full((nz, ny, nx), 35.0)
    T1, S1, w = _tracer_step(rt, cp, T, S, u, v, H, dzf, dt)
    assert np.max(np.abs(w)) > 1.0e-3            # the levels really diverge
    print(f"max |T - 2| {np.max(np.abs(T1 - 2.0)):.3e}, max |S - 35| {np.max(np.abs(S1 - 35.0)):.3e}")
    assert np.max(np.abs(T1 - 2.0)) < 1.0e-12
    assert np.max(np.abs(S1 - 35.0)) < 1.0e-11
