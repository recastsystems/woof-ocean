# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The release rule on a made-up receipt: a G3 fail over one step blocks; a fail over a longer
window blocks only until docs/adjoint.md names it."""
import importlib.util
import json
from pathlib import Path

import pytest

from gpuwm_ocean.ad.gates import verdict

ROOT = Path(__file__).resolve().parents[1]


def _receipt(fails_1, fails_6):
    res = lambda fails: {"results": {**{f: {"outcome": "fail"} for f in fails}, "field:ocean/S:random": {"outcome": "taylor"}}}
    return {"G1": {"record_vs_not": {1: {"bytes_differing": 0}}, "per_kernel_max_relative": 0.0},
            "per_kernel": {"k": {"G2": {"holds": True}}}, "G2_window": {1: {"holds": True}},
            "G3": {1: res(fails_1), 6: res(fails_6)},
            "G4": {"repeat_bytes_differing": 0, "zero_seed_nonzero_words": 0},
            "checkpoints": {3: {"bytes_differing_from_full": 0, "forward_steps": 7, "optimal": 7}}}


def test_one_step_fail_blocks_and_longer_fail_is_listed():
    v = verdict(_receipt(["group:ice:random"], []))
    assert not v["G3_one_step_no_fail"] and not v["release_rule"]
    v = verdict(_receipt([], ["field:ocean/u:random"]))
    assert v["G3_one_step_no_fail"] and v["release_rule"] and not v["all"]
    assert v["G3_longer_window_fails"] == {6: ["field:ocean/u:random"]}


def test_release_gate_reads_the_scoped_out_names():
    if not (ROOT / "tools" / "release_gate.py").is_file() or not (ROOT / "docs" / "adjoint.md").is_file():
        pytest.skip("needs a source checkout (tools/ and docs/ beside tests/)")
    spec = importlib.util.spec_from_file_location("release_gate", ROOT / "tools" / "release_gate.py")
    rg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rg)
    named = rg.scoped_out_names(ROOT)
    assert rg.SCOPED_OUT_HEADING in (ROOT / "docs" / "adjoint.md").read_text(encoding="utf-8")
    assert "`real-1deg 6 " in named


def test_a_longer_window_holds_within_its_ordering_spread_and_not_beyond():
    # the release receipt of the b1dedd4 wheel on the real 1 degree case: 6 steps 4.26e-12 against
    # an ordering spread of 2.7e-10 (one step 1e-16, every kernel under 1e-15)
    r = _receipt([], [])
    r["G2_window"] = {1: {"holds": True},
                      6: {"relative": 4.26e-12, "ordering_spread": 2.7e-10, "holds": False}}
    v = verdict(r)
    assert v["G2_whole_model_longer_windows"][6]["holds"] and v["all"] and v["release_rule"]
    assert v["G2_whole_model_longer_windows"][6]["holds_at_1e-12"] is False
    # a wrong derivative misses by far more than the spread: still not "all"
    r["G2_window"][6] = {"relative": 3.0e-6, "ordering_spread": 2.7e-10, "holds": False}
    v = verdict(r)
    assert not v["G2_whole_model_longer_windows"][6]["holds"] and not v["all"]


def _gate():
    if not (ROOT / "tools" / "release_gate.py").is_file():
        pytest.skip("needs a source checkout (tools/ beside tests/)")
    spec = importlib.util.spec_from_file_location("release_gate", ROOT / "tools" / "release_gate.py")
    rg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rg)
    return rg


@pytest.mark.parametrize("with_case", [False, True])
def test_the_cards_stage_runs_the_fast_kernel_tests_on_the_real_case_it_is_given(tmp_path, monkeypatch, with_case):
    """The 5 degree test grid has no narrowed strait and no shelf column, so the gate's cards stage
    also runs the fast kernels' tests on the real case when it has one; a failure there fails it."""
    rg = _gate()
    calls = []

    def fake_run(cmd, peak=None, env=None):
        calls.append((cmd, env))
        return 1 if (env or {}).get(rg.TEST_CASE_ENV) else 0
    monkeypatch.setattr(rg, "run", fake_run)
    case = tmp_path / "c1"
    case.mkdir()
    argv = ["--out", str(tmp_path / "out"), "--stages", "cards"] + (["--case", str(case)] if with_case else [])
    rc = rg.main(argv)
    assert "pytest" in calls[0][0] and calls[0][1] is None
    if not with_case:
        assert rc == 0 and len(calls) == 1
        return
    assert rc == 1 and len(calls) == 2
    cmd, env = calls[1]
    assert env[rg.TEST_CASE_ENV] == str(case.resolve())
    assert [c for c in cmd if c.endswith(".py")] == [str(ROOT / t) for t in rg.REAL_CASE_TESTS]
    assert all((ROOT / t).is_file() for t in rg.REAL_CASE_TESTS)
    summary = json.loads((tmp_path / "out" / "release-gate.json").read_text())
    assert any(f.startswith("pytest -m gpu on the real case") for f in summary["failures"])
