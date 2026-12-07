# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""bench on a card, through its smoke door (``--case idealized-5deg``: the test grid in place of
the recipe's real case): the forecast it times is the forecast of one plain run of all its
steps, to the byte; its output is written where and when the recipe says; the receipt holds
the figures and the report reads them. And an adjoint-test recipe runs the adjoint test and
writes its verdict."""
import json

import pytest

pytestmark = pytest.mark.gpu


def test_bench_times_the_forecast_of_one_plain_run(tmp_path, monkeypatch):
    from gpuwm_ocean import bench as B
    from gpuwm_ocean.ad.fd_worker import state_hash
    from gpuwm_ocean.model import CoupledOceanIce
    monkeypatch.setenv("GPUWM_OCEAN_DATA", str(tmp_path / "data"))
    monkeypatch.delenv("GPUWM_OCEAN_FAST", raising=False)
    rec = B.bench("forward-1deg-30d", tmp_path / "b", case="idealized-5deg", days=2.0, log=lambda *a: None)
    f = rec["figures"]
    m = CoupledOceanIce.idealized("idealized-5deg")
    steps = int(round(2 * 86400.0 / m.dt))
    assert f["steps"] == steps and f["warmup_steps"] == 12 and f["timed_steps"] == steps - 12
    end, _ = m.run(m.initial_state(), steps)
    assert rec["end_state_sha256"] == state_hash(m.to_host(end))
    assert rec["config"]["forward"] == m.config()["forward"]
    assert f["forward"].startswith("fast forward path")
    out = sorted(p.name for p in (tmp_path / "b" / "output").iterdir())
    assert out == ["day0001.npz", "day0002.npz"]
    assert (tmp_path / "b" / "end_state.npz").is_file() and f["output_files"] == 3
    assert f["output_bytes"] == sum(p.stat().st_size for p in (tmp_path / "b").rglob("*.npz"))
    assert f["warm_step_ms"] > 0 and f["sypd_warm"] > 0 and f["peak_device_used_mib"] > 0
    assert f["peak_pool_mib"] > 0 and f["finite"] is True
    assert f["overrides"] == {"days": [30.0, 2.0]}
    assert f["switches"] == {"GPUWM_OCEAN_DATA": str(tmp_path / "data")}
    on_disk = json.loads((tmp_path / "b" / "receipt.json").read_text())
    assert on_disk["figures"] == json.loads(json.dumps(f))
    assert B.report_lines(on_disk)[0].startswith("recipe: forward-1deg-30d (forward): the idealized-5deg test grid")


def test_bench_refuses_a_run_no_longer_than_its_warmup(tmp_path, monkeypatch):
    from gpuwm_ocean import bench as B
    monkeypatch.setenv("GPUWM_OCEAN_DATA", str(tmp_path / "data"))
    with pytest.raises(ValueError, match="warm-up"):
        B.bench("forward-1deg-30d", tmp_path / "b", case="idealized-5deg", days=0.25, log=lambda *a: None)


def test_an_adjoint_recipe_runs_the_adjoint_test(tmp_path, monkeypatch):
    from gpuwm_ocean import bench as B
    monkeypatch.setenv("GPUWM_OCEAN_DATA", str(tmp_path / "data"))
    r = json.loads(json.dumps(B.load_recipe("adjoint-1deg-release")))
    r.update(name="adjoint-small", adjoint={"spinup_steps": 96, "windows": [1, 2], "release": False})
    p = tmp_path / "adjoint-small.json"
    p.write_text(json.dumps(r))
    rec = B.bench(str(p), tmp_path / "a", case="idealized-5deg", log=lambda *a: None)
    f = rec["figures"]
    assert f["kind"] == "adjoint-test" and f["windows"] == [1, 2] and f["release"] is False
    assert f["adjoint_test_min"] > 0
    # the receipt carries the adjoint test's own verdict, word for word (the bench judges nothing itself)
    full = json.loads((tmp_path / "a" / "adjoint-test.json").read_text())
    v = full["verdict"]
    assert f["all"] is v["all"] and f["release_rule"] is v["release_rule"] is True
    # after 96 steps of spin-up one step holds every check; a G3 fail over the longer window is the
    # scoped-out kind docs/adjoint.md names (the release rule allows it), nothing else may fail
    assert v["G3_one_step_no_fail"] is True and not v["G3_fails"].get("1")
    assert set(f["failed"]) <= {"G3"}
    assert all(int(w) > 1 for w, fails in v["G3_fails"].items() if fails)
    assert "adjoint test: spin-up 96 steps" in "\n".join(B.report_lines(rec))
