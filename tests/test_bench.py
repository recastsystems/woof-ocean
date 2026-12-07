# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The benchmark recipes and the report, without a card: every shipped recipe parses and is the
one docs/benchmarks.md lists (both ways), a recipe that would not run as written is refused by
name, simulated years per day are counted as the builder's receipts count them, and the report
prints a recorded receipt's own figures. Also: docs/options.md lists the fast forward path's
kernels, the same as the code's list (both ways)."""
import json
from pathlib import Path
import re

import pytest

from gpuwm_ocean import bench as B
from gpuwm_ocean import fast_forward as F

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
#: a receipt written by `gpuwm-ocean bench forward-025deg-30d --days 2` on a 32 GB sm_120 card
#: shared with other jobs (the card's retail name replaced by its class; nothing else changed)
RECORDED = HERE / "data" / "bench-receipt-forward-025deg-2d.json"
docs = pytest.mark.skipif(not (ROOT / "docs" / "benchmarks.md").is_file(),
                          reason="needs the source text (docs/) beside the tests")


def test_every_shipped_recipe_parses_and_is_named_by_its_file():
    names = B.recipe_names()
    assert {"forward-1deg-30d", "forward-1deg-1y", "forward-025deg-30d", "forward-025deg-1y",
            "adjoint-1deg-release"} <= set(names)
    for n in names:
        r = B.load_recipe(n)
        assert r["name"] == n
        if r["kind"] == "forward":
            assert r["case"]["air"] == "analysed"          # the release's default air for a real case
    assert B.load_recipe("forward-1deg-1y")["run"]["days"] == 365
    assert B.load_recipe("forward-025deg-30d")["case"]["res"] == "0.25"
    a = B.load_recipe("adjoint-1deg-release")["adjoint"]
    assert a == {"spinup_steps": 96, "windows": [1, 6], "release": True}


@docs
def test_the_docs_list_the_shipped_recipes_both_ways():
    text = (ROOT / "docs" / "benchmarks.md").read_text(encoding="utf-8")
    table = text.split("## The recipes", 1)[1].split("\n## ", 1)[0]
    in_docs = set(re.findall(r"^\| `([\w-]+)` \|", table, flags=re.MULTILINE))
    assert in_docs == set(B.recipe_names())
    for n in B.recipe_names():
        r = B.load_recipe(n)
        row = next(line for line in table.splitlines() if line.startswith(f"| `{n}` |"))
        assert f"| {r['kind']} |" in row, row
        res = "1 degree" if r["case"]["res"] == "1" else "0.25 degree"
        assert res in row and r["case"]["date"] in row, row
        if r["kind"] == "forward":
            assert f"{r['run']['days']:g} days" in row, row


def _good():
    return json.loads(json.dumps(B.load_recipe("forward-1deg-30d")))


@pytest.mark.parametrize("change, words", [
    (lambda r: r.update(speed="max"), "unknown key"),
    (lambda r: r["run"].update(dayz=3), "unknown key"),
    (lambda r: r.update(kind="sprint"), "kind must be"),
    (lambda r: r["case"].update(res="0.5"), "case.res"),
    (lambda r: r["case"].update(date="8 Nov 2025"), "case.date"),
    (lambda r: r["case"].update(air="slab"), "case.air"),
    (lambda r: r["run"].pop("days"), "run.days"),
    (lambda r: r["run"].update(warmup_steps=0), "warmup_steps"),
    (lambda r: r.update(adjoint={"windows": [1]}), "forward recipe"),
])
def test_a_recipe_that_would_not_run_as_written_is_refused(change, words):
    r = _good()
    change(r)
    with pytest.raises(ValueError, match=words):
        B.check_recipe(r)


def test_an_adjoint_recipe_runs_the_standin_air_only():
    r = json.loads(json.dumps(B.load_recipe("adjoint-1deg-release")))
    r["case"]["air"] = "analysed"
    with pytest.raises(ValueError, match="stand-in air"):
        B.check_recipe(r)


def test_an_unknown_recipe_names_the_shipped_ones():
    with pytest.raises(ValueError, match="forward-1deg-30d"):
        B.load_recipe("forward-2deg-30d")


def test_simulated_years_per_day():
    # 192 steps of 900 s in 0.7585428 s: 623.70 simulated years per day (a year of 365.25 days),
    # as a receipt of the 1 degree case on a 96 GB sm_120 card counts them
    assert B.sypd(192 * 900.0, 0.7585428429883905) == pytest.approx(623.6966314949042, rel=1e-12)
    assert B.sypd(365.25 * 86400.0, 86400.0) == pytest.approx(1.0, rel=1e-15)


def _recorded():
    return json.loads(RECORDED.read_text(encoding="utf-8"))


def test_the_recorded_receipt_is_a_receipt_of_the_recipe():
    r = _recorded()
    assert r["schema"] == B.SCHEMA
    assert r["recipe"] == B.load_recipe("forward-025deg-30d")
    assert r["overrides"] == {"days": [30.0, 2.0]}
    f = r["figures"]
    assert f["steps"] == 288 and f["warmup_steps"] == 12 and f["timed_steps"] == 276
    assert f["dt_s"] == 600.0 and f["mean_dt_s"] == 600.0 and f["simulated_days"] == 2.0
    # the figures agree with the stage times they come from
    assert f["warm_step_ms"] == pytest.approx(1000.0 * (f["steps_s"] - f["output_in_steps_s"]) / 276, rel=1e-9)
    assert f["sypd_warm"] == pytest.approx(B.sypd(276 * 600.0, f["warm_step_ms"] * 276 / 1000.0), rel=1e-9)
    assert f["sypd_forecast_and_output"] == pytest.approx(B.sypd(288 * 600.0, 60.0 * f["forecast_and_output_min"]),
                                                          rel=1e-9)
    assert f["output_files"] == 3                 # day 1, day 2 and the end state


def test_the_report_prints_the_receipts_own_figures():
    r = _recorded()
    f = r["figures"]
    lines = B.report_lines(r)
    text = "\n".join(lines)
    assert lines[0] == ("recipe: forward-025deg-30d (forward): 0.25 degree real case of 2025-11-08 "
                        "(woa start, analysed air)")
    assert f"warm step: {f['warm_step_ms']:,.3f} ms; simulated years per day (warm steps): {f['sypd_warm']:,.1f}" in text
    assert f"forecast and output: {f['forecast_and_output_min']:,.2f} min" in text
    assert f"simulated years per day (forecast and output): {f['sypd_forecast_and_output']:,.1f}" in text
    assert f"peak card memory: {f['peak_device_used_mib']:,.0f} MiB in use on the card" in text
    assert f"output: {f['output_files']:,} files, {f['output_bytes']:,} bytes" in text
    assert f"steps: 288 (warm-up 12, timed 276); dt 600 s, mean dt 600 s; 2 simulated days" in text
    assert f"{f['package']} {f['version']}, commit {f['commit']}" in text
    assert f"compute capability {f['compute_capability']}" in text
    assert "overrides of the recipe: days 30.0 -> 2.0" in text
    assert "forward: fast forward path" in text
    rows = B.report_table([r, r])
    assert len(rows) == 4 and rows[2] == rows[3]
    assert f"| {f['warm_step_ms']:,.3f} |" in rows[2] and f"| {f['sypd_warm']:,.1f} |" in rows[2]


def test_report_from_the_command_line(capsys, tmp_path):
    from gpuwm_ocean.cli import main
    assert main(["report", str(RECORDED), "--json"]) == 0
    got = json.loads(capsys.readouterr().out)
    assert got == [_recorded()["figures"]]
    bad = tmp_path / "x.json"
    bad.write_text(json.dumps({"what": "gpuwm-ocean run"}))
    assert main(["report", str(bad)]) == 2
    assert "not a gpuwm-ocean bench receipt" in capsys.readouterr().err


def test_bench_list_needs_no_card(capsys):
    from gpuwm_ocean.cli import main
    assert main(["bench", "--list"]) == 0
    out = capsys.readouterr().out
    for n in B.recipe_names():
        assert n in out


@docs
def test_the_docs_list_the_fast_paths_kernels_both_ways():
    text = (ROOT / "docs" / "options.md").read_text(encoding="utf-8")
    section = text.split("### What the fast forward path is made of", 1)[1].split("\n## ", 1)[0]
    in_docs = re.findall(r"^\| `(\w+)` \|", section, flags=re.MULTILINE)
    assert len(in_docs) == len(set(in_docs))
    assert set(in_docs) == set(F.FAST_KERNELS)
    assert "GPUWM_OCEAN_FAST" in section and "default" in section
