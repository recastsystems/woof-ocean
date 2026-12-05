# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""River runoff (experimental, off by default): the shipped table, the placement rule, the
monthly interpolation, and on a card the model with it off (no runoff operation, the forecast of
a model built without the option) and on (the rivers' water joins the volume freshwater flux:
volume grown by it, salt kept, heat at the surface temperature)."""
import numpy as np
import pytest

from gpuwm_ocean import grid as G
from gpuwm_ocean import rivers


def test_the_shipped_table_names_its_source_and_licence():
    text = rivers.TABLES["dai2017"].read_text(encoding="utf-8")
    assert "doi:10.5065/D6V69H1T" in text and "Creative Commons Attribution 4.0" in text
    rows = rivers.load_table("dai2017")
    assert len(rows) == 894                 # 921 less the 27 tributaries the table marks
    by = {r["name"]: r for r in rows}
    assert "Tapajos" not in by and "Amazon" in by
    # the Danube's long-term flow at its mouth is about 200 km3/yr (6,500 m3/s)
    assert 180.0 < by["Danube"]["q"].mean() * 365.25 * 86400e-9 < 230.0
    assert all(r["source"].startswith("dai2017:") for r in rows)


def test_an_unknown_table_is_refused_by_name():
    with pytest.raises(ValueError, match="unknown river table"):
        rivers.resolve("no-such-rivers")


def test_placement_keeps_every_river_s_flow_on_wet_cells_under_the_cap():
    g = G.idealized(*G.GRIDS["idealized-5deg"][:3])
    rows = [{"name": "a", "lat": 30.0, "lon": 200.0, "q": np.linspace(1.0e5, 2.0e5, 12), "source": "t"},
            {"name": "b", "lat": -10.0, "lon": 330.0, "q": np.full(12, 5.0e3), "source": "t"},
            {"name": "inland", "lat": 50.0, "lon": 90.0, "q": np.full(12, 1.0e3), "source": "t"}]
    pl = rivers.place(g, rows)
    area = g["area_t"]
    wet = g["mask_t"] > 0.5
    assert not (pl["monthly"][:, ~wet] != 0.0).any()
    placed = {r["name"]: r for r in pl["placed"]}
    assert set(placed) == {"a", "b"} and [d["name"] for d in pl["dropped"]] == ["inland"]
    for m in range(12):
        tot = float((pl["monthly"][m] * area).sum())
        want = rows[0]["q"][m] + rows[1]["q"][m]
        assert abs(tot - want) <= 1e-9 * want
    for r in pl["placed"]:
        assert r["max_rate_m_s"] <= rivers.CAP_M_S * (1.0 + 1e-12)


def test_monthly_values_hold_at_mid_month_and_are_linear_between():
    m = np.arange(12, dtype=np.float64)[:, None, None] * np.ones((1, 2, 3))
    assert np.allclose(rivers.at_date(m, "2026-01-16"), 0.0)
    assert np.allclose(rivers.at_date(m, "2026-11-08T00:00:00Z"), 9.0 + (312.0 - 289.0) / 30.5)
    jan1 = rivers.at_date(m, "2026-01-01")             # between mid-December and mid-January
    assert np.allclose(jan1, 11.0 * (1.0 - (1.0 + 15.0) / 31.0))


@pytest.mark.gpu
def test_runoff_off_runs_no_runoff_operation_and_the_same_forecast():
    pytest.importorskip("cupy")
    from gpuwm_ocean.ad.fd_worker import state_hash
    from gpuwm_ocean.model import CoupledOceanIce
    a = CoupledOceanIce.idealized("idealized-5deg")
    b = CoupledOceanIce.idealized("idealized-5deg", runoff="off")
    assert not a.runoff_on and not b.runoff_on and a.config()["runoff"] is None
    ea, rec = a.run(a.initial_state(), 4, record=True)
    eb, _ = b.run(b.initial_state(), 4, fast=False)     # the recorded run's kernels, unrecorded
    assert len(rec.ops) == len(b.run(b.initial_state(), 4, record=True)[1].ops)
    assert state_hash(a.to_host(ea)) == state_hash(b.to_host(eb))
    # and the default forward (the fast path) is the same with the rivers named off
    fa, _ = a.run(a.initial_state(), 4)
    fb, _ = b.run(b.initial_state(), 4)
    assert state_hash(a.to_host(fa)) == state_hash(b.to_host(fb))


@pytest.mark.gpu
def test_runoff_on_adds_the_rivers_water_and_no_salt():
    """One step from the same start: the fluxes before the ocean step are the same with and
    without the rivers, so the difference is the rivers alone: the volume grows by their water,
    the salt content does not change, and the heat grows by their water at the surface
    temperature."""
    cp = pytest.importorskip("cupy")
    from gpuwm_ocean.model import CoupledOceanIce, budgets
    from gpuwm_ocean import grid as Gr
    on = CoupledOceanIce.idealized("idealized-5deg", runoff="dai2017")
    off = CoupledOceanIce.idealized("idealized-5deg")
    assert on.runoff_on
    s_on, s_off = on.initial_state(), off.initial_state()
    b0 = budgets(on, s_on)
    e_on, _ = on.run(s_on, 1)
    e_off, _ = off.run(s_off, 1)
    b_on, b_off = budgets(on, e_on), budgets(off, e_off)
    river = b0["runoff_m3_s"] * on.dt
    assert river > 0.0
    dv = b_on["eta_volume_m3"] - b_off["eta_volume_m3"]
    assert abs(dv - river) <= 1e-9 * river
    assert abs(b_on["salt_psu_m3"] - b_off["salt_psu_m3"]) <= 1e-13 * b_off["salt_psu_m3"]
    A = on.geo["area_t"] * on.geo["mask_t"]
    heat = float(cp.sum(on.runoff_field * A * s_on["ocean"]["T"][0])) * on.dt * Gr.RHO0 * Gr.CP0
    assert abs((b_on["heat_J"] - b_off["heat_J"]) - heat) <= 1e-3 * abs(heat)
