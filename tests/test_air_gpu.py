# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The analysed air on a card: read at the model's clock on both forwards, recorded or not, never
the start state's own air, a run past the table refused by name; and on a real case (named by
GPUWM_OCEAN_TEST_CASE) the sea's latent heat loss kept through two days, where the stand-in slab's
fell by half."""
import os
import subprocess
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.gpu


def _model_and_table(tmp_path):
    from gpuwm_ocean.data import air as A
    from gpuwm_ocean.model import CoupledOceanIce
    m0 = CoupledOceanIce.idealized("idealized-5deg", data_dir=tmp_path)
    base = m0.standin_air()
    tab = {"t_s": np.array([0.0, 21600.0, 43200.0]),
           "source": np.array(["analysis", "analysed x f006", "analysed x f012"])}
    for i, k in enumerate(A.STATE + A.MEAN):
        tab[k] = np.stack([base[k] * (1.0 + 0.02 * r * (1 if i % 2 else -1)) for r in range(3)])
    p = tmp_path / "air.npz"
    np.savez(p, **tab)
    return CoupledOceanIce.idealized("idealized-5deg", data_dir=tmp_path, air_table=p), tab


def _host(m, s):
    return m.to_host(s)


def test_the_analysed_air_is_read_at_the_models_clock(tmp_path):
    m, tab = _model_and_table(tmp_path)
    assert m.air_mode == "analysed" and m.config()["air"].startswith("analysed")
    s0 = m.initial_state()
    assert m.time_s == 0.0
    steps = int(21600 / m.dt)
    ref, _ = m.run(s0, steps, fast=False)
    assert m.time_s == 21600.0
    want = m.air_table.at(21600.0)
    h = _host(m, ref)
    for k in want:
        assert h["air"][k].tobytes() == want[k].get().tobytes(), k
    # the run never reads the start state's own air: the table's air at the clock replaces it
    odd = m.copy_state(s0)
    odd["air"]["T_atm"] += 50.0
    odd["air"]["swdn_atm"] *= 0.0
    m.set_time(0.0)
    ref2, _ = m.run(odd, steps, fast=False)
    h2 = _host(m, ref2)
    for g in ("ocean", "ice", "air"):
        for k in h[g]:
            assert h[g][k].tobytes() == h2[g][k].tobytes(), (g, k)
    # a recorded run is the reference run, byte for byte
    m.set_time(0.0)
    rec, r = m.run(s0, steps, record=True)
    hr = _host(m, rec)
    assert len(r) > 0
    for g in ("ocean", "ice", "air"):
        for k in h[g]:
            assert h[g][k].tobytes() == hr[g][k].tobytes(), (g, k)
    # the fast forward reads the same air (the same at the end; the ocean to round-off)
    m.set_time(0.0)
    fast, _ = m.run(s0, steps, fast=True)
    hf = _host(m, fast)
    for k in want:
        assert hf["air"][k].tobytes() == want[k].get().tobytes(), k
    assert np.allclose(hf["ocean"]["T"], h["ocean"]["T"], rtol=0, atol=1e-8)
    # two half runs are the whole run (the clock carries on between them)
    m.set_time(0.0)
    a, _ = m.run(s0, steps // 2, fast=False)
    b, _ = m.run(a, steps - steps // 2, fast=False)
    hb = _host(m, b)
    for g in ("ocean", "ice", "air"):
        for k in h[g]:
            assert h[g][k].tobytes() == hb[g][k].tobytes(), (g, k)


def test_a_run_past_the_air_table_is_refused_by_name(tmp_path):
    m, _ = _model_and_table(tmp_path)
    s0 = m.initial_state()
    with pytest.raises(ValueError, match="covers 0.5 days"):
        m.run(s0, int(43200 / m.dt) + 1)
    with pytest.raises(ValueError, match="covers 0 to 0.5 days"):
        m.set_time(50000.0)


def _latent(m, s):
    """The ocean's mean latent heat flux (W/m2, negative: the sea loses heat) over its open water."""
    from gpuwm_ocean.model import AIR_REMAPPED
    cp = m.cp
    ny, nx = m.ny, m.nx
    air_o = {k: m._remap(s["air"][k], m.a2o, ny * nx, (ny, nx)) for k in AIR_REMAPPED}
    oc = s["ocean"]
    b = m._bulk(air_o, oc["T"][0], oc["u"][0], oc["v"][0], s["ice"])
    w = m.geo["area_t"] * m.geo["mask_t"]
    return float(cp.sum((1.0 - s["ice"]["ice_conc"]) * b["lh_ocn"] * w) / cp.sum(w))


def test_a_real_case_keeps_its_latent_heat_loss():
    case = os.environ.get("GPUWM_OCEAN_TEST_CASE")
    if not case:
        pytest.skip("set GPUWM_OCEAN_TEST_CASE to a real case directory")
    from gpuwm_ocean.model import CoupledOceanIce
    m = CoupledOceanIce.real(case)
    s = m.initial_state()
    lh0 = _latent(m, s)
    s, _ = m.run(s, int(round(2 * 86400.0 / m.dt)))
    lh2 = _latent(m, s)
    # the stand-in slab of 0.1.1 let its air take the sea's heat and water and lose half its wind:
    # on the 1 degree case of 2025-11-08 its mean fell from 108 W/m2 at the start to 38 W/m2 on day 2
    assert lh0 < -50.0
    assert lh2 < 0.8 * lh0, (lh0, lh2)


_LERP = """
import sys
import numpy as np
if sys.argv[1] == "gpuwm-first":
    import gpuwm, gpuwm.numerics          # arms gpuwm's compile hook before the air's kernel compiles
import cupy as cp
from gpuwm_ocean.data import air as A
rng = np.random.default_rng(7)
tab = {"t_s": np.array([0.0, 21600.0])}
for k in A.STATE + A.MEAN:
    tab[k] = rng.uniform(-3.0e2, 3.0e2, (2, 4099))
np.savez(sys.argv[2], **tab)
t = A.AirTable(cp, sys.argv[2])
bad = 0
for frac in (0.1, 0.3, 0.7, 0.9, 1.0 / 3.0):
    got = t.at(21600.0 * frac)
    k, w, _ = t.where(21600.0 * frac)
    for name in A.STATE:
        a, b = tab[name][0], tab[name][1]
        want = a + w * (b - a)              # the separate operations, each rounded
        bad += int((got[name].get() != want).sum())
print("words differing", bad)
sys.exit(1 if bad else 0)
"""


@pytest.mark.parametrize("order", ["plain", "gpuwm-first"])
def test_the_air_between_records_is_rounded_as_separate_operations_whoever_imported_first(tmp_path, order):
    """The analysed air between two records equals a + w (b - a) with each operation rounded, on the
    card, whether or not gpuwm (and its compile hook, which drops --fmad=false outside strict
    numerics) was imported before the air's kernel was first compiled: the forecast of a real case
    does not depend on what the process did before it (a map drawn first, say)."""
    r = subprocess.run([sys.executable, "-c", _LERP, order, str(tmp_path / "air.npz")], capture_output=True,
                       text=True)
    assert r.returncode == 0, r.stdout + r.stderr[-2000:]
