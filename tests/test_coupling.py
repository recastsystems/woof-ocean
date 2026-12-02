# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The coupling interface conserves heat, freshwater and salt across its remap to rounding in
float64, both ways, on a latitude-longitude atmosphere whose cells do not line up with the ocean grid and on a Voronoi one; on a card, one
coupled step through the interface hands the atmosphere exactly the integrals the ocean took,
and the interface driven by the stand-in's own air reproduces the stand-alone step byte for byte."""
import numpy as np
import pytest

from gpuwm_ocean import coupling as C
from gpuwm_ocean import grid as G
from gpuwm_ocean import mesh as M
from gpuwm_ocean import remap as R

# relative to the summed magnitude of the terms: a few float64 roundings of a sum over ~1e4 cells
TOL = 1e-13


def _program_or_skip():
    try:
        return R.program("gpuwm-ocean-remap")
    except FileNotFoundError:
        pytest.skip("gpuwm-ocean-remap is not built (python tools/build_programs.py)")


def _csr_apply(csr, x, n_rows):
    rp, ci, w = csr
    rows = np.repeat(np.arange(n_rows), np.diff(rp))
    return np.bincount(rows, weights=w * x[ci], minlength=n_rows)


def _fields(g, n, rng):
    """Heat (W m-2), freshwater (kg m-2 s-1) and salt (psu m s-1) shaped like real fluxes."""
    return {"heat": 120.0 * rng.standard_normal(n) - 15.0,
            "freshwater": 3e-5 * rng.standard_normal(n) + 1e-6,
            "salt": 4e-6 * rng.standard_normal(n)}


@pytest.mark.parametrize("air", ["latlon-3x3.75", "icosahedral-3"])
def test_interface_remap_conserves_heat_water_salt(tmp_path, air):
    _program_or_skip()
    g = G.idealized(36, 72, 4)
    cells = C.latlon_cells(3.0, 3.75) if air == "latlon-3x3.75" else M.icosahedral(3)
    b = R.build(g, cells, cache_dir=tmp_path)
    n_ocn, n_air = 36 * 72, int(b["n_atm"])
    a_o = b["A_ocn_wet"].ravel()
    a_a = b["A_atm_wet"]
    wet = g["mask_t"].ravel() > 0.5
    # the remap's ocean areas are the grid's wet cell areas
    np.testing.assert_allclose(a_o[wet], np.asarray(g["area_t"]).ravel()[wet], rtol=1e-14)
    rng = np.random.default_rng(7)
    worst = 0.0
    # atmosphere -> ocean (imports and open-water fluxes)
    for name, f in _fields(g, n_air, rng).items():
        src = a_a * f
        dst = a_o * _csr_apply(b["a2o"], f, n_ocn)
        err = abs(src.sum() - dst.sum()) / np.abs(src).sum()
        worst = max(worst, err)
        assert err <= TOL, (air, "a2o", name, err)
    # ocean -> atmosphere (exports)
    for name, f in _fields(g, n_ocn, rng).items():
        f = np.where(wet, f, 0.0)
        src = a_o * f
        dst = a_a * _csr_apply(b["o2a"], f, n_air)
        err = abs(src.sum() - dst.sum()) / np.abs(src).sum()
        worst = max(worst, err)
        assert err <= TOL, (air, "o2a", name, err)
    # a constant stays constant on every wet ocean cell, and every air cell with wet area
    ones = _csr_apply(b["a2o"], np.ones(n_air), n_ocn)
    np.testing.assert_allclose(ones[wet], 1.0, atol=1e-14)
    ones = _csr_apply(b["o2a"], np.where(wet, 1.0, 0.0), n_air)
    np.testing.assert_allclose(ones[a_a > 0], 1.0, atol=1e-13)


def test_latlon_cells_cover_the_sphere():
    c = C.latlon_cells(2.5)
    assert c["lat"].size == 72 * 144
    np.testing.assert_allclose(c["area"].sum(), 4.0 * np.pi, rtol=1e-14)


@pytest.mark.gpu
def test_coupled_step_hands_back_what_the_ocean_took(tmp_path):
    _program_or_skip()
    import cupy as cp
    from gpuwm_ocean.model import CoupledOceanIce
    model = CoupledOceanIce.idealized("idealized-5deg", data_dir=tmp_path)
    s0 = model.initial_state()
    cpl = C.OceanCoupler(model, C.latlon_cells(3.0, 3.75), cache_dir=tmp_path / "remap")
    n = cpl.n_air
    lat = cp.asarray(cpl.cells["lat"])
    imports = {"T_atm": 299.0 - 44.0 * cp.sin(lat) ** 2, "q_atm": 0.016 * cp.cos(lat) ** 2 + 8e-4,
               "u_atm": 5.0 * cp.cos(lat), "v_atm": cp.zeros(n), "p_atm": cp.full(n, 101325.0),
               "swdn_atm": 200.0 * cp.cos(lat) ** 2 + 20.0, "lwdn_atm": 300.0 * cp.cos(lat) + 150.0,
               "precip_atm": cp.full(n, 2e-5)}
    sfc = cpl.surface(s0)
    assert sfc["sst"].shape == (n,)
    for ow in (None, {"tau_x": 0.05 * cp.cos(lat), "tau_y": cp.zeros(n), "q_sw_net": 150.0 * cp.cos(lat) ** 2,
                      "q_ns_net": cp.full(n, -60.0), "fw_net": cp.full(n, 1e-6),
                      "sh_up": cp.full(n, 15.0), "lh_up": cp.full(n, 45.0)}):
        s1, ex = cpl.step(s0, imports, ow)
        assert set(ex) == set(C.EXPORTS)
        oc = cpl.last_ocean_fields
        for k in ("q_heat_ocean", "fw_ocean", "salt_ocean", "tau_x", "sh_up"):
            a, b = cpl.integral_ocean(oc[k]), cpl.integral_air(ex[k])
            scale = float(cp.sum(cpl.ocean_area_m2 * cp.abs(oc[k]) * model.geo["mask_t"])) or 1.0
            assert abs(a - b) <= TOL * scale, (k, a, b)
        assert all(bool(cp.isfinite(v).all()) for v in ex.values())


@pytest.mark.gpu
def test_interface_with_the_stand_in_air_is_the_stand_alone_step(tmp_path):
    _program_or_skip()
    from gpuwm_ocean.model import CoupledOceanIce
    model = CoupledOceanIce.idealized("idealized-5deg", data_dir=tmp_path)
    s0 = model.initial_state()
    ref, _ = model.step(s0)
    cpl = C.OceanCoupler(model, model.mesh, cache_dir=tmp_path / "remap")
    got, _ = cpl.step(s0, s0["air"])
    for g in ("ocean", "ice"):
        for k in ref[g]:
            assert ref[g][k].get().tobytes() == got[g][k].get().tobytes(), (g, k)
    assert ref["q_frazil"].get().tobytes() == got["q_frazil"].get().tobytes()


@pytest.mark.gpu
def test_flat_state_restart_and_fields(tmp_path):
    """Revision 1: a state kept as named arrays and read back continues byte for byte, and
    fields() gives the ocean and ice on the air cells without stepping anything."""
    _program_or_skip()
    import cupy as cp
    from gpuwm_ocean.model import CoupledOceanIce
    assert C.INTERFACE_VERSION == 1 and C.INTERFACE_REVISION >= 1
    model = CoupledOceanIce.idealized("idealized-5deg", data_dir=tmp_path)
    cpl = C.OceanCoupler(model, C.latlon_cells(3.0, 3.75), cache_dir=tmp_path / "remap")
    s0 = model.initial_state()
    lat = cp.asarray(cpl.cells["lat"])
    n = cpl.n_air
    imports = {"T_atm": 299.0 - 44.0 * cp.sin(lat) ** 2, "q_atm": 0.016 * cp.cos(lat) ** 2 + 8e-4,
               "u_atm": 5.0 * cp.cos(lat), "v_atm": cp.zeros(n), "p_atm": cp.full(n, 101325.0),
               "swdn_atm": 200.0 * cp.cos(lat) ** 2 + 20.0, "lwdn_atm": 300.0 * cp.cos(lat) + 150.0,
               "precip_atm": cp.full(n, 2e-5)}
    s1, _ = cpl.step(s0, imports)
    host = {k: cp.asnumpy(v) for k, v in C.flat_state(s1).items()}
    assert list(host)[0] == "ocean/T" and "q_frazil" in host
    back = C.state_from_flat(model, host)
    a, _ = cpl.step(s1, imports)
    b, _ = cpl.step(back, imports)
    for (g, k, x), (_h, _l, y) in zip(C.state_arrays(a), C.state_arrays(b)):
        assert x.get().tobytes() == y.get().tobytes(), (g, k)
    f = cpl.fields(s1)
    assert set(f) == {"sst", "ice_frac", "ice_thick", "ssh", "u", "v", "hbl", "wet_area_m2"}
    assert all(v.shape == (n,) for v in f.values())
    assert f["sst"].get().tobytes() == cpl.surface(s1)["sst"].get().tobytes()
    assert bool((f["ice_thick"] >= 0.0).all()) and bool(cp.isfinite(f["ice_thick"]).all())
    bad = dict(host)
    bad.pop("ice/ice_vol")
    with pytest.raises(ValueError, match="ice/ice_vol"):
        C.state_from_flat(model, bad)


def _docs_example(name: str) -> str:
    """The python block under the heading ``name`` in docs/coupling.md."""
    from pathlib import Path
    doc = Path(__file__).resolve().parents[1] / "docs" / "coupling.md"
    if not doc.exists():
        pytest.skip("docs/coupling.md is not beside the tests (run from a checkout)")
    text = doc.read_text(encoding="utf-8")
    sec = text.split(f"## {name}", 1)[1]
    return sec.split("```python", 1)[1].split("```", 1)[0]


@pytest.mark.gpu
def test_docs_derivatives_example_runs(tmp_path, monkeypatch):
    """The example in docs/coupling.md, "Derivatives", runs as written; its checkpointed
    adjoint equals the stored one byte for byte, and the caller's array finds its gradient."""
    _program_or_skip()
    import cupy as cp
    monkeypatch.setenv("GPUWM_OCEAN_DATA", str(tmp_path))
    ns: dict = {}
    exec(compile(_docs_example("Derivatives"), "docs/coupling.md", "exec"), ns)
    g, gc, imports = ns["g"], ns["gc"], ns["imports"]
    for grp in ("ocean", "ice"):
        for k in g.start[grp]:
            assert g.start[grp][k].tobytes() == gc.start[grp][k].tobytes(), (grp, k)
    assert bool(cp.any(g.start["ocean"]["T"]))
    for k in imports:
        total = sum(g.imports[i][k] for i in range(len(g.imports)))
        np.testing.assert_allclose(cp.asnumpy(g.of(imports[k])), cp.asnumpy(total), rtol=1e-15, atol=0)
        assert g.of(imports[k]).tobytes() == gc.of(imports[k]).tobytes(), k
    assert bool(cp.any(g.imports[0]["T_atm"]))


@pytest.mark.gpu
@pytest.mark.parametrize("air", ["latlon-3x3.75", "icosahedral-3"])
def test_coupled_derivatives(tmp_path, air):
    """Dot test (1 step and the window; exact and held; both sides non-zero), Taylor, repeat,
    zero in zero out, checkpointed against stored (0 bytes), gradients by the caller's array."""
    _program_or_skip()
    from gpuwm_ocean.ad.coupled_checks import coupled_check, verdict
    from gpuwm_ocean.model import CoupledOceanIce
    model = CoupledOceanIce.idealized("idealized-5deg", data_dir=tmp_path)
    s0, _ = model.run(model.initial_state(), 48)
    cells = C.latlon_cells(3.0, 3.75) if air == "latlon-3x3.75" else M.icosahedral(3)
    cpl = C.OceanCoupler(model, cells, cache_dir=tmp_path / "remap")
    shape = (60, 96) if air == "latlon-3x3.75" else None
    res = coupled_check(model, cpl, s0, steps=3, caller_shape=shape, log=lambda *a: None)
    v = verdict(res)
    assert v["all"], (v, res)


@pytest.mark.gpu
@pytest.mark.parametrize("air", ["latlon-0.9375x1.25", "icosahedral-6"])
def test_coupled_derivatives_real_case(tmp_path, air):
    """The same on a real case named by GPUWM_OCEAN_TEST_CASE (a directory from
    ``gpuwm-ocean init``), after 4 steps from its start."""
    import os
    case = os.environ.get("GPUWM_OCEAN_TEST_CASE")
    if not case:
        pytest.skip("set GPUWM_OCEAN_TEST_CASE to a real case directory")
    _program_or_skip()
    from gpuwm_ocean.ad.coupled_checks import coupled_check, verdict
    from gpuwm_ocean.model import CoupledOceanIce
    model = CoupledOceanIce.real(case)
    s0, _ = model.run(model.initial_state(), 4)
    cells = C.latlon_cells(0.9375, 1.25) if air.startswith("latlon") else M.icosahedral(6)
    cpl = C.OceanCoupler(model, cells, cache_dir=tmp_path / "remap")
    shape = (192, 288) if air.startswith("latlon") else None
    steps = int(os.environ.get("GPUWM_OCEAN_TEST_STEPS", "4"))
    res = coupled_check(model, cpl, s0, steps=steps, caller_shape=shape, log=print)
    # the real grid's forecast switches (KPP levels) at every size above about 1e-7: the
    # Taylor ratio converges only at the smallest sizes (docs/adjoint.md)
    v = verdict(res, taylor_tol=1e-3)
    assert v["all"], (v, res)
