# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""KPP takes no gradient over centimetres of water. The levels are fractions of the column depth,
so in a 10 m shelf column the top levels are about a centimetre thick. A still, neutral column
(no shear, N^2 = 0, so the interior shear mixing is fully on) whose top level is warmed by 1e-7 K
must keep its mixing: across one 2.2 cm level pair that warming is N^2 = 4e-9 s^-2, a gradient
Richardson number of 0.4, and three quarters of the shear mixing (0.005 m2/s) switched off. Over at
least 1 m of water it is a Richardson number under 0.01. The kernel that takes N^2 and S^2 between adjacent levels
fails this test; with them taken between levels at least DZ_MIX_MIN = 1 m apart it passes. The same
warming in a 4000 m column (every level pair already over 1 m apart) is the control."""
import numpy as np
import pytest

pytestmark = pytest.mark.gpu

NU0 = 5.0e-3


def _kpp(rt, cp, H, T0, nz, dzf):
    f2 = lambda v: cp.asarray(np.full((1, 1), v, dtype=np.float64))  # noqa: E731
    col = lambda a: cp.asarray(np.ascontiguousarray(np.asarray(a, dtype=np.float64).reshape(nz, 1, 1)))  # noqa: E731
    z3 = cp.zeros((nz, 1, 1))
    out = rt.call("ocean_kpp_mixing",
                  {"T": col(T0), "S": col(np.full(nz, 34.0)), "u": z3, "v": z3, "rho": f2(1027.0),
                   "drho_dT": col(np.full(nz, -0.1)), "drho_dS": col(np.full(nz, 0.78)),
                   "tau_x": f2(0.0), "tau_y": f2(0.0), "q_sw": f2(0.0), "q_ns": f2(0.0), "fw": f2(0.0),
                   "salt_flx": f2(0.0), "H": f2(H), "dz_frac": cp.asarray(dzf), "f_cor": cp.asarray([1.4e-4]),
                   "mask_t": f2(1.0)},
                  {"Kv": (nz, 1, 1), "Kt": (nz, 1, 1), "hbl": (1, 1), "ghat_T": (nz, 1, 1), "ghat_S": (nz, 1, 1)},
                  {"nz": nz, "ny": 1, "nx": 1, "rho0": 1025.0, "cp0": 3992.0, "grav": 9.80616})
    return cp.asnumpy(out["Kv"]).ravel(), float(cp.asnumpy(out["hbl"]).ravel()[0])


@pytest.mark.parametrize("H", [10.0, 4000.0])
def test_a_1e7_kelvin_warming_of_the_top_level_keeps_the_shear_mixing(H):
    cp = pytest.importorskip("cupy")
    from gpuwm_ocean.runtime import Runtime
    nz = 30
    dzf = np.diff(np.linspace(0.0, 1.0, nz + 1) ** 2)          # top level 0.11 % of the depth
    rt = Runtime(nz)
    T0 = np.full(nz, -1.0)
    T1 = T0.copy()
    T1[0] += 1.0e-7
    kv0, h0 = _kpp(rt, cp, H, T0, nz, dzf)
    kv1, h1 = _kpp(rt, cp, H, T1, nz, dzf)
    print(f"H {H} m: top level {H * dzf[0] * 100:.2f} cm; Kv change {np.abs(kv1 - kv0)[:-1].max():.3e} m2/s; hbl {h0:.4f} -> {h1:.4f} m")
    assert kv0[0] > NU0                                         # the still, neutral column mixes
    assert np.abs(kv1 - kv0)[:-1].max() < 0.05 * NU0, (H, np.abs(kv1 - kv0)[:-1].max())
    assert abs(h1 - h0) < 1.0e-3 * max(h0, 1.0)
