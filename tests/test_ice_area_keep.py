# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""Sea ice that neither melts nor is carried away keeps its area, however many steps it takes.

The thermodynamics' smooth switches once leaked area every step: the factor that lets snow, area
and layer temperatures go with the last of the ice (v / (v + 1e-4 m)) took 1e-4 m / v of the area
each step, and the switch that keeps only melting (0.5 (dv - sqrt(dv^2 + 1e-8))) counted half a
tenth of a millimetre of melt each step even where the ice grew. Thin, loose pack lost about 2 % of
its area a day for nothing (the Antarctic pack of a 1 degree real case lost two thirds in 30 days;
observed: a quarter)."""
import numpy as np
import pytest

pytestmark = pytest.mark.gpu


def _step(rt, st, ny, nx, n_ice, dt, sst_c=None, q_io=0.0, T_air=255.0):
    cp = rt.cp
    s2 = (ny, nx)
    f = lambda v: cp.full(s2, float(v))  # noqa: E731
    z = f(0.0)
    tf = -0.054 * 34.0
    ins = {"ice_conc_in": st["a"], "ice_vol_in": st["v"], "snow_vol_in": st["s"], "tsfc_in": st["ts"],
           "T_ice_in": st["T"], "sst_ocn": f(tf if sst_c is None else sst_c), "sss_ocn": f(34.0), "q_io": f(q_io),
           "q_frazil": z, "T_atm": f(T_air), "q_atm": f(5e-4), "p_atm": f(101325.0),
           "ch_ice": f(1.225 * 1004.5 * 1.3e-3 * 6.0), "swdn": f(60.0), "lwdn": f(230.0), "snowfall": z,
           "q_sfc_ice_in": z, "dq_dt_ice_in": z, "tsfc_ref_in": z, "sublim_ice_in": z, "rain_ice_in": z,
           "snow_ice_in": z, "sh_ice_in": z, "lh_ice_in": z, "alb_ice_in": z, "mask_t": f(1.0)}
    outs = {"ice_conc_out": s2, "ice_vol_out": s2, "snow_vol_out": s2, "tsfc_out": s2, "T_ice_out": (n_ice, ny, nx),
            "albedo_ice": s2, "sh_ice": s2, "lh_ice": s2, "fw_io": s2, "salt_io": s2, "q_ocn_excess": s2,
            "q_sfc_ice_out": s2}
    o = rt.call("seaice_thermo_multilayer", ins, outs,
                {"dt": dt, "ny": ny, "nx": nx, "n_ice": n_ice, "use_prescribed_sfc": 0})
    return {"a": o["ice_conc_out"], "v": o["ice_vol_out"], "s": o["snow_vol_out"], "ts": o["tsfc_out"],
            "T": o["T_ice_out"]}


@pytest.mark.parametrize("conc, thick", [(0.5, 0.8), (0.9, 1.5), (0.3, 0.4)])
def test_ice_that_grows_keeps_its_area(conc, thick):
    import cupy as cp
    from gpuwm_ocean.runtime import Runtime
    rt = Runtime(12)
    ny, nx, n_ice, dt = 2, 4, 4, 900.0
    T = cp.stack([cp.full((ny, nx), -10.0 + 8.2 * (k + 0.5) / n_ice) for k in range(n_ice)])
    st = {"a": cp.full((ny, nx), conc), "v": cp.full((ny, nx), conc * thick), "s": cp.full((ny, nx), conc * 0.05),
          "ts": cp.full((ny, nx), 263.15), "T": T}
    a0 = float(st["a"].mean())
    for _ in range(96):                          # a day of 900 s steps in cold air over water at freezing
        st = _step(rt, st, ny, nx, n_ice, dt)
    a1, v1 = float(st["a"].mean()), float(st["v"].mean())
    assert v1 > conc * thick                     # it grew (conduction to the cold surface)
    # what it may lose: the lateral melt's smooth floor (7e-5 a day at the freezing point) and the
    # vanishing factor's (1e-4 m / v)^2 a step (7e-5 a day for 0.12 m); 0.1.1 lost 7e-3 to 8e-2 a day
    assert a1 >= a0 * (1.0 - 3e-4), (a0, a1)


def test_melting_ice_loses_area_as_its_thickness_says():
    """Under a basal heat flux the area falls as Hibler's (1979) a / (2 h) per metre melted, no faster."""
    import cupy as cp
    from gpuwm_ocean.runtime import Runtime
    rt = Runtime(12)
    ny, nx, n_ice, dt = 2, 4, 4, 900.0
    conc, thick = 0.6, 0.8
    T = cp.stack([cp.full((ny, nx), -1.9) for _ in range(n_ice)])
    st = {"a": cp.full((ny, nx), conc), "v": cp.full((ny, nx), conc * thick), "s": cp.zeros((ny, nx)),
          "ts": cp.full((ny, nx), 271.0), "T": T}
    v0 = float(st["v"].mean())
    for _ in range(96):
        st = _step(rt, st, ny, nx, n_ice, dt, q_io=30.0, T_air=271.0)
    a1, v1 = float(st["a"].mean()), float(st["v"].mean())
    assert v1 < v0
    # Hibler: da = a dv / (2 v) step by step; over a day of small steps, a1 / a0 ~ (v1 / v0) ** 0.5,
    # with the lateral melt's small share beside it
    want = conc * (v1 / v0) ** 0.5
    assert abs(a1 - want) < 0.002, (a1, want)
