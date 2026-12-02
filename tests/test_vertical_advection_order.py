# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""Vertical advection loses no heat to numerical diffusion beyond second order. A resting,
stratified column, no mixing, with a vertical velocity that goes up for 20 steps and back down
for 20, must come back to its start. A first-order upwind step diffuses the thermocline on
the way and cools the upper 120 m; the second-order step must lose under half of what the
upwind step loses. The step without the correction fails this test."""
import numpy as np
import pytest

pytestmark = pytest.mark.gpu


def _upwind_column(T, w_iface, dz, dt):
    """Implicit first-order upwind advection of one column (the old step), in numpy."""
    n = T.size
    A = np.zeros((n, n))
    for k in range(n):
        A[k, k] = 1.0
    for k in range(n - 1):                       # interface below level k, w upward
        w = w_iface[k]
        up, dn = max(w, 0.0), max(-w, 0.0)
        # level k: gains up * T[k+1], loses dn * T[k]; level k+1 the reverse
        A[k, k + 1] -= dt / dz[k] * up
        A[k, k] += dt / dz[k] * dn
        A[k + 1, k] -= dt / dz[k + 1] * dn
        A[k + 1, k + 1] += dt / dz[k + 1] * up
    return np.linalg.solve(A, T)


def test_a_reversed_vertical_flow_returns_the_column_to_its_start():
    cp = pytest.importorskip("cupy")
    from gpuwm_ocean.runtime import Runtime
    nz, H, dt = 30, 4000.0, 900.0
    zf = np.linspace(0.0, 1.0, nz + 1) ** 2.0
    dzf = np.diff(zf)
    dz = H * dzf
    zc = 0.5 * (zf[:-1] + zf[1:]) * H
    T0 = 2.0 + 24.0 / (1.0 + np.exp((zc - 120.0) / 25.0))       # a sharp thermocline at 120 m
    S0 = np.full(nz, 35.0)
    w0 = 3.0e-4
    rt = Runtime(nz)
    f2 = lambda v: cp.asarray(np.full((1, 1), v, dtype=np.float64))  # noqa: E731
    col = lambda a: cp.asarray(np.ascontiguousarray(a.reshape(nz, 1, 1)))  # noqa: E731
    z3 = cp.zeros((nz, 1, 1))
    T, S = col(T0), col(S0)
    Tu = T0.copy()
    for step in range(40):
        w = (w0 if step < 20 else -w0) * np.ones(nz)
        w[-1] = 0.0
        out = rt.call("ocean_tracer_vert_mix",
                      {"T_mid": T, "S_mid": S, "w": col(w), "eta": f2(0.0), "Kt": z3, "ghat_T": z3, "ghat_S": z3,
                       "q_sw": f2(0.0), "q_ns": f2(0.0), "fw": f2(0.0), "T_fw": f2(0.0), "salt_flx": f2(0.0), "H": f2(H),
                       "dz_frac": cp.asarray(dzf), "mask_t": f2(1.0)},
                      {"T_out": (nz, 1, 1), "S_out": (nz, 1, 1), "q_frazil": (1, 1)},
                      {"nz": nz, "ny": 1, "nx": 1, "dt": dt, "rho0": 1025.0, "cp0": 3992.0})
        T, S = out["T_out"], out["S_out"]
        Tu = _upwind_column(Tu, w[:-1], dz, dt)
    up = zc < 120.0
    heat = lambda t: float((np.asarray(t).ravel() * dz)[up].sum())  # noqa: E731
    lost_now = heat(T0) - heat(cp.asnumpy(T))
    lost_upwind = heat(T0) - heat(Tu)
    print(f"upper 120 m heat lost (K m): this step {lost_now:.4g}, first-order upwind {lost_upwind:.4g}")
    assert lost_upwind > 0.0
    # the column's total heat is kept to rounding either way
    assert abs(float((cp.asnumpy(T).ravel() * dz).sum() - (T0 * dz).sum())) < 1e-9 * float((T0 * dz).sum())
    assert lost_now < 0.5 * lost_upwind, (lost_now, lost_upwind)
