# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The ocean's books close over two days of steps (z* levels): its volume changes by exactly the
surface freshwater it took (fw / rho0: the freshwater flux is a volume flux), its salt by exactly
the ice's salt flux (the surface water carries no salt), and its heat by the heat it took through
its surface plus the frazil heat it gave back plus the heat the surface water carried in or out at
the step's SST: the tracer step moves heat and salt only between neighbours. Before the z* step the
horizontal stage alone lost up to 123 W/m2 a step on the real 1 degree case; before the volume
flux the sea level never moved with fresh water (a virtual salt flux), so an evaporating sea such as
the Red Sea could draw no water through its strait."""
import pytest

pytestmark = pytest.mark.gpu


def test_the_ocean_volume_salt_and_heat_books_close_over_two_days_of_steps():
    cp = pytest.importorskip("cupy")
    from gpuwm_ocean import grid as G
    from gpuwm_ocean.model import AIR_REMAPPED, SURFACE_PAIRS, CoupledOceanIce, budgets

    m = CoupledOceanIce.idealized("idealized-5deg")
    Ao = m.geo["area_t"] * m.geo["mask_t"]
    st = m.initial_state()
    b0 = budgets(m, st)
    took = water = salt_in = water_heat = 0.0
    for _ in range(96):
        air = st["air"]
        air_o = {k: m._remap(air[k], m.a2o, m.ny * m.nx, (m.ny, m.nx)) for k in AIR_REMAPPED}
        sst = st["ocean"]["T"][0]
        oc, ice, qf, mg = m.surface_step(st, air_o)
        took += float(cp.sum((mg["q_sw_tot"] + mg["q_ns_tot"] + qf) * Ao)) * m.dt
        water += float(cp.sum(mg["fw_tot"] * Ao)) * m.dt / G.RHO0
        water_heat += float(cp.sum(mg["fw_tot"] * sst * Ao)) * m.dt * G.CP0
        salt_in += float(cp.sum(mg["salt_flx"] * Ao)) * m.dt
        sfc = {ka: m._remap(mg[kc], m.o2a, m.n_atm, (m.n_atm,)) for ka, kc in SURFACE_PAIRS}
        st = {"ocean": oc, "ice": ice, "air": m._air(air, sfc), "q_frazil": qf}
    b = budgets(m, st)
    assert b["finite"]
    # the stand-in air evaporates more than it rains: the books must see a real volume change
    assert abs(water) > 1.0e9, water
    dv = b["eta_volume_m3"] - b0["eta_volume_m3"]
    assert abs(dv - water) <= 1e-9 * abs(water), (dv, water)
    ds = b["salt_psu_m3"] - b0["salt_psu_m3"]
    assert abs(ds - salt_in) <= 1e-9 * (abs(salt_in) + 35.0 * abs(water)), (ds, salt_in, 35.0 * water)
    gap = b["heat_J"] - b0["heat_J"] - took - water_heat
    assert abs(gap) <= 1e-9 * abs(took), (gap, took, water_heat)
