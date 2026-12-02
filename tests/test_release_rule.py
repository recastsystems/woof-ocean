# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The release rule on a made-up receipt: a G3 fail over one step blocks; a fail over a longer
window blocks only until docs/adjoint.md names it."""
import importlib.util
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
