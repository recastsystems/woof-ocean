# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The fast forward path as a whole, on a card: the default forward, GPUWM_OCEAN_FAST=0 (fast=False)
and strict numerics taking the reference kernels, the reference kernels' forecast to round-off
with every option it supports, repeatable to the byte, and never under the derivatives (a
recorded run, the checkpointed adjoint, adjoint-test and sensitivity run the reference kernels
whatever the switch says)."""
import numpy as np
import pytest

pytestmark = pytest.mark.gpu

#: worst difference after a few steps, relative to the field's largest value
REL = 1e-9


def _model(tmp, **kw):
    """A model whose runs take the reference kernels unless ``fast=True`` is given (the tests
    below compare the fast path with them, from the same reference spin-ups as before)."""
    from gpuwm_ocean.model import CoupledOceanIce
    kw.setdefault("fast", False)
    return CoupledOceanIce.idealized("idealized-5deg", data_dir=tmp, **kw)


def _host(m, st):
    from gpuwm_ocean.model import state_arrays
    return {f"{g}/{k}": a.get() for g, k, a in state_arrays(st)}


def _close(a, b, rel=REL):
    worst = {}
    for k in a:
        assert np.isfinite(b[k]).all(), k
        scale = max(float(np.max(np.abs(a[k]))), 1e-300)
        d = float(np.max(np.abs(a[k] - b[k])))
        assert d <= rel * scale, f"{k}: {d:.3e} > {rel:g} x {scale:.3e}"
        worst[k] = d / scale
    return worst


def _same(a, b):
    for k in a:
        assert a[k].tobytes() == b[k].tobytes(), k


@pytest.mark.parametrize("value", [None, "1"])
def test_on_by_default(tmp_path, monkeypatch, value):
    """Unset (the default) or 1: a plain model's unrecorded runs take the fast path."""
    from gpuwm_ocean import fast_forward as F
    from gpuwm_ocean.model import CoupledOceanIce
    if value is None:
        monkeypatch.delenv("GPUWM_OCEAN_FAST", raising=False)
    else:
        monkeypatch.setenv("GPUWM_OCEAN_FAST", value)
    m = CoupledOceanIce.idealized("idealized-5deg", data_dir=tmp_path)
    assert m.fast is True and m.config()["forward"] == F.FORWARD_FAST
    s = m.initial_state()
    a, _ = m.run(s, 3)
    assert m._fast is not None
    b, _ = m.run(s, 3, fast=True)
    _same(_host(m, a), _host(m, b))


@pytest.mark.parametrize("how", ["env", "argument"])
def test_zero_is_the_way_back_to_the_reference_kernels(tmp_path, monkeypatch, how):
    """GPUWM_OCEAN_FAST=0 or fast=False: the reference kernels, the fast path never built."""
    from gpuwm_ocean import fast_forward as F
    from gpuwm_ocean.model import CoupledOceanIce
    if how == "env":
        monkeypatch.setenv("GPUWM_OCEAN_FAST", "0")
        m = CoupledOceanIce.idealized("idealized-5deg", data_dir=tmp_path)
    else:
        monkeypatch.delenv("GPUWM_OCEAN_FAST", raising=False)
        m = CoupledOceanIce.idealized("idealized-5deg", data_dir=tmp_path, fast=False)
    assert m.fast is False and m.config()["forward"] == F.FORWARD_REFERENCE
    s = m.initial_state()
    a, _ = m.run(s, 3)
    assert getattr(m, "_fast", None) is None      # the reference kernels never build it
    b, rec = m.run(s, 3, record=True)             # a recorded run: the reference kernels
    _same(_host(m, a), _host(m, b))


def test_strict_numerics_selects_the_reference_kernels(tmp_path):
    """With the switch unset a strict model is not refused: its runs take the reference kernels
    (strict), and its record says what selected them. In a fresh process, because strict
    numerics must be set before gpuwm is imported (as ``--strict`` does)."""
    import os
    import subprocess
    import sys
    code = f"""
import numpy as np
from gpuwm_ocean import fast_forward as F
from gpuwm_ocean.model import CoupledOceanIce, state_arrays
m = CoupledOceanIce.idealized("idealized-5deg", data_dir={str(tmp_path)!r}, strict=True)
assert m.fast is False and m.rt.strict
assert m.config()["forward"] == F.FORWARD_REFERENCE + " (selected by strict numerics)", m.config()["forward"]
s = m.initial_state()
a, _ = m.run(s, 2)
assert getattr(m, "_fast", None) is None
b, _ = m.run(s, 2, record=True)
for (g, k, x), (_, _, y) in zip(state_arrays(a), state_arrays(b)):
    assert x.get().tobytes() == y.get().tobytes(), (g, k)
print("ok")
"""
    env = {k: v for k, v in os.environ.items() if k != "GPUWM_OCEAN_FAST"}
    env["GPUWM_NUMERICS"] = "strict"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=tmp_path)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stdout + r.stderr


def test_fast_against_the_reference_kernels_over_eight_steps_and_the_books(tmp_path):
    from gpuwm_ocean.model import budgets
    m = _model(tmp_path)
    s, _ = m.run(m.initial_state(), 48)
    d, _ = m.run(s, 8)
    f, _ = m.run(s, 8, fast=True)
    hd, hf = _host(m, d), _host(m, f)
    _close(hd, hf)
    mask = np.asarray(m.grid["mask_t"]) <= 0.5
    for k in hd:   # land: exactly the reference kernels' (where no kernel writes, both are zero)
        if hd[k].shape[-2:] == mask.shape:
            land = np.broadcast_to(mask, hd[k].shape)
            assert hd[k][land].tobytes() == hf[k][land].tobytes(), k
    bd, bf = budgets(m, d), budgets(m, f)
    assert bf["finite"]
    for k in ("heat_J", "salt_psu_m3", "ice_volume_m3", "ice_area_m2"):
        assert abs(bd[k] - bf[k]) <= 1e-12 * abs(bd[k]), k
    assert abs(bd["eta_volume_m3"] - bf["eta_volume_m3"]) <= 1e-9 * max(abs(bd["eta_volume_m3"]), 1.0)


@pytest.mark.parametrize("steps", [1, 2, 3, 4])
def test_land_is_the_reference_kernels_from_a_start_with_values_on_land(tmp_path, steps):
    """A start may hold values on land (a state from elsewhere); the fast path's two alternating
    buffers must not carry them on (both parities of the step count), because every kernel of
    the step writes each land cell of its outputs as the reference kernels do."""
    import cupy as cp
    from gpuwm_ocean.model import state_arrays
    m = _model(tmp_path)
    s, _ = m.run(m.initial_state(), 24)
    land = np.asarray(m.grid["mask_t"]) <= 0.5
    for g, k, a in state_arrays(s):
        if a.shape[-2:] == land.shape:
            a[cp.asarray(np.broadcast_to(land, a.shape))] = 1.0
    d, _ = m.run(s, steps)
    f, _ = m.run(s, steps, fast=True)
    hd, hf = _host(m, d), _host(m, f)
    _close(hd, hf)
    for k in hd:
        if hd[k].shape[-2:] == land.shape:
            sel = np.broadcast_to(land, hd[k].shape)
            assert hd[k][sel].tobytes() == hf[k][sel].tobytes(), k


def test_the_books_close_on_the_fast_path_over_two_days():
    """tests/test_tracer_conservation.py's books, on the fast path: the volume changes by the
    fresh water taken, the salt by the ice's salt flux, the heat by what crossed the surface,
    the frazil heat and the heat the surface water carried."""
    import cupy as cp
    from gpuwm_ocean import grid as G
    from gpuwm_ocean.model import budgets
    m = _model(None, fast=True)
    Ao = m.geo["area_t"] * m.geo["mask_t"]
    st = m.initial_state()
    b0 = budgets(m, st)
    acc = {"took": 0.0, "water": 0.0, "water_heat": 0.0, "salt_in": 0.0}
    sst = [st["ocean"]["T"][0].copy()]

    def every(i, s, fl):
        acc["took"] += float(cp.sum((fl["q_sw"] + fl["q_ns"] + s["q_frazil"]) * Ao)) * m.dt
        acc["water"] += float(cp.sum(fl["fw"] * Ao)) * m.dt / G.RHO0
        acc["water_heat"] += float(cp.sum(fl["fw"] * sst[0] * Ao)) * m.dt * G.CP0
        acc["salt_in"] += float(cp.sum(fl["salt_flx"] * Ao)) * m.dt
        sst[0] = s["ocean"]["T"][0].copy()
    end, _ = m.run(st, 96, every=every)
    b = budgets(m, end)
    assert b["finite"]
    water = acc["water"]
    assert abs(water) > 1.0e9, water
    assert abs(b["eta_volume_m3"] - b0["eta_volume_m3"] - water) <= 1e-9 * abs(water)
    ds = b["salt_psu_m3"] - b0["salt_psu_m3"]
    assert abs(ds - acc["salt_in"]) <= 1e-9 * (abs(acc["salt_in"]) + 35.0 * abs(water))
    gap = b["heat_J"] - b0["heat_J"] - acc["took"] - acc["water_heat"]
    assert abs(gap) <= 1e-9 * abs(acc["took"]), (gap, acc["took"])


def test_repeatable_and_split_runs_equal_one_run(tmp_path):
    """The same start gives the same bytes run after run (the graphs are reused), and 2 + 3
    steps give what 5 do (the alternating buffers end where they should)."""
    m = _model(tmp_path, fast=True)
    s, _ = m.run(m.initial_state(), 24, fast=False)
    a, _ = m.run(s, 5)
    b, _ = m.run(s, 5)
    c1, _ = m.run(s, 2)
    c, _ = m.run(c1, 3)
    one, _ = m.run(s, 1)
    one_b, _ = m.run(s, 1)
    ha = _host(m, a)
    _same(ha, _host(m, b))
    _same(ha, _host(m, c))
    _same(_host(m, one), _host(m, one_b))
    # the start is not changed by a run
    s2, _ = m.run(m.initial_state(), 24, fast=False)
    _same(_host(m, s), _host(m, s2))


def test_every_is_called_each_step_with_the_fluxes(tmp_path):
    m = _model(tmp_path, fast=True)
    s = m.initial_state()
    seen, seen_d = [], []

    def every(i, st, fl):
        seen.append((i, float(st["ocean"]["T"][0].sum()), sorted(fl), float(fl["q_ns"].sum())))

    def every_d(i, st, fl):
        seen_d.append((i, float(st["ocean"]["T"][0].sum()), sorted(fl), float(fl["q_ns"].sum())))
    m.run(s, 4, every=every)
    m.run(s, 4, every=every_d, fast=False)
    assert [x[0] for x in seen] == [1, 2, 3, 4]
    for (i, t, keys, q), (_, td, keys_d, qd) in zip(seen, seen_d):
        assert keys == keys_d
        assert abs(t - td) <= 1e-12 * abs(td) and abs(q - qd) <= 1e-9 * max(abs(qd), 1.0), i


def test_rivers_follow_the_date_during_a_run(tmp_path):
    """With runoff, set_date inside every (as run and real do daily) moves the rivers the fast
    path adds, as it moves the reference kernels'."""
    from gpuwm_ocean.model import CoupledOceanIce
    m = CoupledOceanIce.idealized("idealized-5deg", data_dir=tmp_path, runoff="dai2017", runoff_date="2026-01-15", fast=False)
    s, _ = m.run(m.initial_state(), 4)

    def go(fast, move):
        m.set_date("2026-01-15")

        def every(i, st, fl):
            if move and i == 2:
                m.set_date("2026-07-15")
        end, _ = m.run(s, 4, every=every, fast=fast)
        return _host(m, end)
    d_move, f_move = go(False, True), go(True, True)
    f_still = go(True, False)
    _close(d_move, f_move)
    assert any(f_move[k].tobytes() != f_still[k].tobytes() for k in f_move)


def test_a_held_air_field_changed_inside_every_reaches_the_next_step(tmp_path):
    """The air's held fields (pressure, radiation, precipitation) are remapped each step on both
    paths: halving the shortwave in place inside ``every`` after step 2 moves the fast run as it
    moves the reference kernels' run."""
    m = _model(tmp_path)
    s, _ = m.run(m.initial_state(), 24)

    def go(fast, change):
        def every(i, st, fl):
            if change and i == 2:
                st["air"]["swdn_atm"] *= 0.5
        end, _ = m.run(m.copy_state(s), 4, every=every, fast=fast)
        return _host(m, end)
    d_change, f_change, f_same = go(False, True), go(True, True), go(True, False)
    _close(d_change, f_change)
    assert f_change["ocean/T"].tobytes() != f_same["ocean/T"].tobytes()


def test_named_parameters_reach_the_fast_kernels(tmp_path):
    """Each named parameter of a kernel the fast path replaces moves the fast run as it moves the
    reference kernels' run."""
    from gpuwm_ocean.model import CoupledOceanIce
    base = CoupledOceanIce.idealized("idealized-5deg", data_dir=tmp_path, fast=False)
    s, _ = base.run(base.initial_state(), 48)
    fb, _ = base.run(s, 4, fast=True)
    for name, value in (("ice_strength_cp", 15.0), ("kpp_bg_viscosity", 2e-4), ("visc_cfl", 1e-4)):
        m = CoupledOceanIce.idealized("idealized-5deg", data_dir=tmp_path, params={name: value}, fast=False)
        d, _ = m.run(s, 4)
        f, _ = m.run(s, 4, fast=True)
        hd, hf = _host(m, d), _host(m, f)
        _close(hd, hf)
        hb = _host(base, fb)
        assert any(hf[k].tobytes() != hb[k].tobytes() for k in hf), name


@pytest.mark.parametrize("passes_wanted", [2, 3])
def test_polar_filter_runs(tmp_path, passes_wanted):
    from gpuwm_ocean import grid as G
    from gpuwm_ocean.model import CoupledOceanIce, narrowest_wet_cell
    grid = G.idealized(*G.GRIDS["idealized-5deg"][:3])
    dx = narrowest_wet_cell(grid) * (passes_wanted - 0.5) ** (2.0 / 3.0)
    m = CoupledOceanIce.idealized("idealized-5deg", data_dir=tmp_path, polar_filter_dx_m=dx, fast=False)
    assert m.polar_filter_passes == passes_wanted
    s, _ = m.run(m.initial_state(), 24)
    d, _ = m.run(s, 6)
    f, _ = m.run(s, 6, fast=True)
    _close(_host(m, d), _host(m, f))


def test_recorded_runs_and_the_checkpointed_adjoint_run_the_reference_kernels(tmp_path):
    """On a fast model a recorded run is the reference kernels' forward to the byte, and the
    checkpointed adjoint (whose recomputed steps are not recorded) equals the stored one."""
    import cupy as cp
    from gpuwm_ocean.ad import directions as D
    m = _model(tmp_path, fast=True)
    d = _model(tmp_path)
    s, _ = d.run(d.initial_state(), 24)
    a, rec = m.run(s, 4, record=True)
    b, _ = d.run(s, 4)
    _same(_host(m, a), _host(d, b))
    w = D.weights(m.to_host(s), m.grid["mask_t"])
    seed = {g: ({k: cp.asarray(v) for k, v in w[g].items()} if g != "q_frazil" else cp.asarray(w[g]))
            for g in ("ocean", "ice", "air", "q_frazil")}
    full = m.to_host(m.adjoint(rec, s, a, seed, scatter="deterministic"))
    ck, stats = m.adjoint_checkpointed(m.copy_state(s), 4, lambda s1: seed, slots=2, scatter="deterministic")
    ck = m.to_host(ck)
    for g in ("ocean", "ice", "air"):
        for k in full[g]:
            assert full[g][k].tobytes() == ck[g][k].tobytes(), (g, k)
    assert stats["forward_steps"] == stats["optimal"]


@pytest.mark.parametrize("value", [None, "1", "0"])
def test_adjoint_test_whatever_the_switch_says(tmp_path, monkeypatch, value):
    """adjoint-test with the switch unset (the default), 1 and 0: every check holds (the adjoint
    is the transpose of the tangent-linear, both of the reference kernels, which every forward
    run of the checks takes), and the receipt says the fast path was not used when it would
    otherwise have run."""
    from gpuwm_ocean.ad.gates import adjoint_test
    from gpuwm_ocean.fast_forward import FORWARD_REFERENCE, NOT_FOR_DERIVATIVES
    if value is None:
        monkeypatch.delenv("GPUWM_OCEAN_FAST", raising=False)
    else:
        monkeypatch.setenv("GPUWM_OCEAN_FAST", value)
    r = adjoint_test({"grid": "idealized-5deg", "data_dir": str(tmp_path)}, spinup_steps=96,
                     windows=(1, 2), release=False, workdir=tmp_path / "w", log=lambda *a: None)
    v = r["verdict"]
    assert v["G1"] and v["G2_whole_model"] and v["G2_per_kernel"] and v["G4"] and v["checkpoints"], v
    assert all(x["bytes_differing"] == 0 for x in r["G1"]["record_vs_not"].values())
    if value == "0":
        assert "fast_forward" not in r
    else:
        assert r["fast_forward"] == NOT_FOR_DERIVATIVES
    assert r["config"]["forward"] == FORWARD_REFERENCE


def test_sensitivity_is_the_reference_kernels_gradient_whatever_the_switch_says(tmp_path, monkeypatch):
    """sensitivity with the switch unset (the default) runs every forward (spin-up, recorded
    window, the finite-difference check) on the reference kernels: its gradient is the one made
    with GPUWM_OCEAN_FAST=0, to the byte, and its model has no fast path."""
    from gpuwm_ocean.ad.sensitivity import sensitivity
    from gpuwm_ocean.fast_forward import FORWARD_REFERENCE
    spec = {"grid": "idealized-5deg", "data_dir": str(tmp_path)}
    quiet = lambda *a: None  # noqa: E731
    kw = dict(steps=2, spinup_steps=24, maps=False, check_cells=1, scatter="deterministic", log=quiet)
    monkeypatch.setenv("GPUWM_OCEAN_FAST", "0")
    off = sensitivity(spec, out_dir=tmp_path / "off", **kw)
    monkeypatch.delenv("GPUWM_OCEAN_FAST", raising=False)
    on = sensitivity(spec, out_dir=tmp_path / "on", **kw)
    assert on["config"]["forward"] == FORWARD_REFERENCE
    g_off, g_on = np.load(tmp_path / "off" / "gradient.npz"), np.load(tmp_path / "on" / "gradient.npz")
    assert sorted(g_off.files) == sorted(g_on.files)
    for k in g_off.files:
        assert g_off[k].tobytes() == g_on[k].tobytes(), k
    assert on["J"] == off["J"] and on["check"]["outcome"] == off["check"]["outcome"]


def test_a_strict_runtime_refuses_a_fast_run(tmp_path):
    """run(fast=True) on a model whose kernels are strict is refused by name (a strict model
    itself refuses fast=True when it is built: tests/test_fast_switch.py; built with the switch
    unset it takes the reference kernels: test_strict_numerics_selects_the_reference_kernels)."""
    from gpuwm_ocean.fast_forward import STRICT_REFUSAL
    m = _model(tmp_path)
    m.rt.strict = True
    with pytest.raises(ValueError) as e:
        m.run(m.initial_state(), 1, fast=True)
    assert str(e.value) == STRICT_REFUSAL
