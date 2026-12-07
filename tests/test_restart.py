# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""Restart files from the command line: ``run`` writes ``restart.npz``, ``run --restart FILE`` continues
from it, and a run stopped and continued in a fresh process is the run that was never stopped, to the
byte, on both forwards. A restart this model cannot continue exactly is refused by name: another
release or format, another grid, another forward, another model, a damaged copy, a start file.

The card tests are the small, fast form of the release-size check (the real 1 degree case, 15 + 15
days against 30 days straight)."""
import json
import os
from pathlib import Path
import subprocess
import sys
import types

import numpy as np
import pytest

from gpuwm_ocean.cli import main


class _Restart:
    """gpuwm_ocean.restart, imported when a test first uses it."""

    def __getattr__(self, name):
        import importlib
        return getattr(importlib.import_module("gpuwm_ocean.restart"), name)


RS = _Restart()


def _cli(args, tmp, env=None):
    e = dict(os.environ)
    e.pop("GPUWM_OCEAN_FAST", None)
    e.update(env or {})
    e.setdefault("GPUWM_OCEAN_DATA", str(tmp / "data"))
    return subprocess.run([sys.executable, "-c", "import sys; from gpuwm_ocean.cli import main; "
                           "sys.exit(main(sys.argv[1:]))", *args], capture_output=True, text=True, env=e, cwd=tmp)


def _arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: np.array(z[k]) for k in z.files if k != "meta"}


def _fake_restart(path, **meta_over):
    from gpuwm_ocean import __version__
    meta = {"format": RS.FORMAT, "format_version": RS.FORMAT_VERSION, "version": __version__}
    meta.update(meta_over)
    np.savez(path, meta=np.array(json.dumps(meta)), ocean_T=np.zeros(3))
    return path


# -- no card needed --------------------------------------------------------------------------------

def test_a_start_file_is_not_a_restart(tmp_path):
    p = tmp_path / "start.npz"
    np.savez(p, ocean_T=np.zeros((2, 3, 4)))
    with pytest.raises(RS.RestartRefused, match="not a gpuwm-ocean restart file"):
        RS.read_meta(p)


def test_a_restart_of_another_release_or_format_is_refused_by_name(tmp_path):
    from gpuwm_ocean import __version__
    with pytest.raises(RS.RestartRefused, match=r"written by gpuwm-ocean 0\.0\.9, and this is " + __version__):
        RS.read_meta(_fake_restart(tmp_path / "a.npz", version="0.0.9"))
    with pytest.raises(RS.RestartRefused, match="restart format 99"):
        RS.read_meta(_fake_restart(tmp_path / "b.npz", format_version=99))
    with pytest.raises(RS.RestartRefused, match="no such file"):
        RS.read_meta(tmp_path / "missing.npz")


@pytest.mark.parametrize("bad", ["missing", "start", "version"])
def test_run_refuses_a_bad_restart_before_any_card_work(tmp_path, capsys, monkeypatch, bad):
    """Exit 2 with one line naming the file and the reason; no output folder, no card touched."""
    monkeypatch.chdir(tmp_path)
    p = tmp_path / "r.npz"
    if bad == "start":
        np.savez(p, ocean_T=np.zeros(3))
    elif bad == "version":
        _fake_restart(p, version="0.0.9")

    def no_card():
        raise AssertionError("the card was asked for before the restart was read")
    import gpuwm_ocean.cli as C
    monkeypatch.setattr(C, "_need_card", no_card)
    with pytest.raises(SystemExit) as e:
        main(["run", "--restart", str(p), "--days", "1", "--out", "x"])
    assert e.value.code == 2
    assert f"--restart {p}" in capsys.readouterr().err
    assert not (tmp_path / "x").exists()


class _Dev:
    """A host array standing in for a card array (``.get()``)."""

    def __init__(self, a):
        self.a = np.asarray(a)

    def get(self):
        return self.a


def _stand_in_model(**over):
    grid = {"kind": "idealized", "ny": 2, "nx": 3, "nz": 2, "H": np.full((2, 3), 100.0), "mask_t": np.ones((2, 3))}
    mesh = {"name": "icos-L1", "lat": np.zeros(4), "lon": np.arange(4.0)}
    m = types.SimpleNamespace(
        grid=grid, mesh=mesh, ny=2, nx=3, nz=2, n_atm=4, n_ice=4, dt=1800.0, n_bt_sub=12, n_evp=20, Ah=5000.0,
        kappa_h=500.0, cd_bot=2.5e-3, u_tide=0.05, r_bt=1e-5, polar_filter_passes=0, polar_filter_dx_m=0.0,
        params={"a": 1.0}, rt=types.SimpleNamespace(strict=False, regularise=(), smooth_forward=False),
        runoff_on=False, runoff_table=None, runoff_date=None, fast=True,
        a2o=(_Dev([0, 1]), _Dev([0]), _Dev([1.0])), o2a=(_Dev([0, 1]), _Dev([0]), _Dev([1.0])))
    for k, v in over.items():
        setattr(m, k, v)
    return m


def _meta_of(m):
    from gpuwm_ocean import __version__
    mesh_sha, remap_sha = RS.air_sha256(m)
    return {"format": RS.FORMAT, "format_version": RS.FORMAT_VERSION, "version": __version__,
            "grid": {"ny": m.ny, "nx": m.nx, "nz": m.nz, "sha256": RS.grid_sha256(m.grid)},
            "air": {"mesh": m.mesh["name"], "cells": m.n_atm, "mesh_sha256": mesh_sha, "remap_sha256": remap_sha},
            "forward": RS.forward_of(m), "model": RS.model_settings(m)}


def test_the_model_that_wrote_a_restart_can_continue_it():
    m = _stand_in_model()
    RS.check(_meta_of(m), m)


@pytest.mark.parametrize("change, words", [
    ({"fast": False}, "another forward: the restart was written by the fast forward path, and this run would take "
                      r"the reference kernels\. The two differ at round-off"),
    ({"rt": types.SimpleNamespace(strict=True, regularise=(), smooth_forward=False), "fast": False},
     "another forward: the restart was written by the fast forward path, and this run would take the "
     "reference kernels with strict numerics"),
    ({"dt": 900.0}, "another model: dt_s"),
    ({"params": {"a": 2.0}}, "another model: params"),
    ({"n_atm": 5}, "another air mesh"),
])
def test_a_restart_another_model_wrote_is_refused_by_name(change, words):
    meta = _meta_of(_stand_in_model())
    with pytest.raises(RS.RestartRefused, match=words):
        RS.check(meta, _stand_in_model(**change))


def test_a_restart_from_another_grid_is_refused_by_name():
    meta = _meta_of(_stand_in_model())
    deeper = _stand_in_model()
    deeper.grid = {**deeper.grid, "H": np.full((2, 3), 200.0)}
    with pytest.raises(RS.RestartRefused, match="another grid: the same shape"):
        RS.check(meta, deeper)
    wider = _stand_in_model(nx=4)
    with pytest.raises(RS.RestartRefused, match=r"another grid: the restart's is 2 x 3 x 2, this run's 2 x 4 x 2"):
        RS.check(meta, wider)


def test_the_run_door_offers_restart_and_save_names_a_start_file():
    from gpuwm_ocean.cli import build_parser
    a = build_parser().parse_args(["run", "--restart", "r.npz", "--days", "1", "--out", "x"])
    assert a.restart == "r.npz" and a.case is None and a.grid is None and not a.no_restart
    a = build_parser().parse_args(["real", "--date", "2025-11-08", "--out", "x", "--no-restart"])
    assert a.no_restart


def test_save_writes_the_names_of_a_start_file():
    from gpuwm_ocean.model import AIR_KEYS, ICE_KEYS, OCEAN_KEYS
    host = {"ocean": {k: np.zeros(1) for k in OCEAN_KEYS}, "ice": {k: np.zeros(1) for k in ICE_KEYS},
            "air": {k: np.zeros(1) for k in AIR_KEYS}, "q_frazil": np.zeros(1)}
    names = set(RS.start_arrays(host))
    assert {"ocean_T", "ice_ice_conc", "air_T_atm", "air_precip_atm", "q_frazil"} <= names
    assert not any("/" in n for n in names)


# -- on a card: stopped and continued in a fresh process = never stopped -----------------------------

def _ran(r):
    assert r.returncode == 0, r.stderr[-3000:]
    return r


@pytest.mark.gpu
@pytest.mark.parametrize("fast", ["", "0"])
def test_four_and_four_steps_are_eight_steps_to_the_byte_in_a_fresh_process(tmp_path, fast):
    env = {"GPUWM_OCEAN_FAST": fast} if fast else {}
    _ran(_cli(["run", "--grid", "idealized-5deg", "--steps", "8", "--out", "straight"], tmp_path, env))
    _ran(_cli(["run", "--grid", "idealized-5deg", "--steps", "4", "--out", "first"], tmp_path, env))
    r = _ran(_cli(["run", "--restart", "first/restart.npz", "--steps", "4", "--out", "second"], tmp_path, env))
    one = json.loads((tmp_path / "straight" / "run.json").read_text())
    two = json.loads((tmp_path / "second" / "run.json").read_text())
    assert two["end_state_sha256"] == one["end_state_sha256"]
    assert (two["start_step"], two["end_step"]) == (4, 8)
    assert two["config"]["forward"] == one["config"]["forward"]
    a, b = _arrays(tmp_path / "straight" / "restart.npz"), _arrays(tmp_path / "second" / "restart.npz")
    assert a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)
    with np.load(tmp_path / "second" / "restart.npz") as z:
        meta = json.loads(str(z["meta"]))
    assert meta["clock"]["step"] == 8 and meta["clock"]["valid"] == "2000-01-15T04:00:00Z"
    assert "forward:" in r.stderr


@pytest.mark.gpu
def test_a_restart_is_continued_only_by_the_forward_that_wrote_it(tmp_path):
    _ran(_cli(["run", "--grid", "idealized-5deg", "--steps", "2", "--out", "fast"], tmp_path))
    r = _cli(["run", "--restart", "fast/restart.npz", "--steps", "2", "--out", "ref"], tmp_path,
             {"GPUWM_OCEAN_FAST": "0"})
    assert r.returncode == 2
    assert "another forward: the restart was written by the fast forward path" in r.stderr
    assert "unset GPUWM_OCEAN_FAST" in r.stderr
    r = _cli(["run", "--restart", "fast/restart.npz", "--steps", "2", "--out", "strict", "--strict"], tmp_path)
    assert r.returncode == 2 and "another forward" in r.stderr


@pytest.mark.gpu
def test_a_restart_from_another_grid_is_refused_on_the_card(tmp_path):
    _ran(_cli(["run", "--grid", "idealized-5deg", "--steps", "1", "--out", "five"], tmp_path))
    r = _cli(["run", "--restart", "five/restart.npz", "--grid", "idealized-1deg", "--steps", "1", "--out", "one"],
             tmp_path)
    assert r.returncode == 2 and "another grid: the restart's is 36 x 72 x 12 (idealized-5deg)" in r.stderr
    assert "another model" not in r.stderr and "remapping" not in r.stderr


@pytest.mark.gpu
def test_a_damaged_restart_is_refused(tmp_path):
    _ran(_cli(["run", "--grid", "idealized-5deg", "--steps", "1", "--out", "a"], tmp_path))
    p = tmp_path / "a" / "restart.npz"
    with np.load(p) as z:
        arrays = {k: np.array(z[k]) for k in z.files}
    arrays["ocean_T"][0, 10, 10] += 1.0
    np.savez(p, **arrays)
    r = _cli(["run", "--restart", str(p), "--steps", "1", "--out", "b"], tmp_path)
    assert r.returncode == 2 and "do not match the sha256" in r.stderr


@pytest.mark.gpu
def test_the_air_targets_are_the_restarts_not_the_start_files(tmp_path):
    """The restart carries the air's relaxation targets apart from the air's state."""
    from gpuwm_ocean.model import CoupledOceanIce
    m = CoupledOceanIce.idealized("idealized-5deg", data_dir=tmp_path)
    s0 = m.initial_state()
    end, _ = m.run(s0, 3)
    p = RS.write(tmp_path / "r.npz", m, end, step=3)
    z = _arrays(p)
    assert not np.array_equal(z["target_T"], z["air_T_atm"])
    np.testing.assert_array_equal(z["target_T"], m.air_targets["T"].get())
    m2 = CoupledOceanIce.idealized("idealized-5deg", data_dir=tmp_path)
    m2.air_targets["T"][...] += 1.0          # a model whose targets moved: the restart puts them back
    s, meta = RS.load(p, m2)
    np.testing.assert_array_equal(m2.air_targets["T"].get(), z["target_T"])
    assert meta["clock"]["step"] == 3
    a, _ = m.run(end, 2)
    b, _ = m2.run(s, 2)
    from gpuwm_ocean.ad.fd_worker import state_hash
    assert state_hash(m.to_host(a)) == state_hash(m2.to_host(b))


# -- the analysed air: a restart carries the clock, and the other air is refused by name ---------------

def _analysed_model(tmp_path):
    """The idealized 5 degree model on a three-record analysed air table (as tests/test_air_gpu.py)."""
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
    return lambda: CoupledOceanIce.idealized("idealized-5deg", data_dir=tmp_path, air_table=p)


@pytest.mark.gpu
@pytest.mark.parametrize("fast", [True, False])
def test_a_restart_on_the_analysed_air_continues_at_its_clock_to_the_byte(tmp_path, fast):
    make = _analysed_model(tmp_path)
    m = make()
    n = int(round(43200.0 / m.dt))
    half = n // 2
    s0 = m.initial_state()
    straight, _ = m.run(s0, n, fast=fast)
    one = m.to_host(straight)
    m.set_time(0.0)
    first, _ = m.run(m.initial_state(), half, fast=fast)
    path = RS.write(tmp_path / "restart.npz", m, first, step=half)
    with np.load(path) as z:
        meta = json.loads(str(z["meta"]))
    assert meta["air"]["mode"] == "analysed"
    m2 = make()                                       # a new model: its clock starts at 0
    assert m2.time_s == 0.0
    s, meta2 = RS.load(path, m2)
    assert m2.time_s == half * m2.dt                  # the restart's clock
    second, _ = m2.run(s, n - half, fast=fast)
    two = m2.to_host(second)
    for g in ("ocean", "ice", "air"):
        for k in one[g]:
            assert one[g][k].tobytes() == two[g][k].tobytes(), (g, k)


@pytest.mark.parametrize("wrote, runs, words", [
    ("analysed", "standin", r"the other air: the restart ran on the analysed air, and this run would take the "
                            r"stand-in air slab; continue it on the air that wrote it \(--air analysed\)"),
    ("standin", "analysed", r"the other air: the restart ran on the stand-in air slab, and this run would take the "
                            r"analysed air; continue it on the air that wrote it \(--air standin\)"),
])
def test_a_restart_on_the_other_air_is_refused_by_name(wrote, runs, words):
    table = lambda mode: object() if mode == "analysed" else None   # noqa: E731
    writer = _stand_in_model(air_table=table(wrote))
    meta = _meta_of(writer)
    meta["air"]["mode"] = RS.air_mode(writer)
    assert meta["air"]["mode"] == wrote
    RS.check(meta, _stand_in_model(air_table=table(wrote)))
    with pytest.raises(RS.RestartRefused, match=words):
        RS.check(meta, _stand_in_model(air_table=table(runs)))


def test_a_record_without_the_airs_mode_is_the_stand_in_slabs():
    """A record without the air's mode is the stand-in slab's."""
    RS.check(_meta_of(_stand_in_model()), _stand_in_model())
    with pytest.raises(RS.RestartRefused, match="the other air"):
        RS.check(_meta_of(_stand_in_model()), _stand_in_model(air_table=object()))


@pytest.mark.gpu
def test_a_restart_past_the_cases_air_is_refused_by_name(tmp_path):
    make = _analysed_model(tmp_path)
    m = make()
    n = int(round(43200.0 / m.dt))
    s, _ = m.run(m.initial_state(), n)
    path = RS.write(tmp_path / "end.npz", m, s, step=n)
    m2 = make()
    s2, _ = RS.load(path, m2)                          # the clock at the table's end is inside it
    with pytest.raises(ValueError, match="covers 0.5 days"):
        m2.run(s2, 1)
