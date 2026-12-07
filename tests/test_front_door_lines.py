# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""What the front door prints (no card needed): run and real name their forward in one line on stderr
in every mode; fetch writes its progress as it goes when its output is a file or a pipe, names the
server it is waiting on, gives its totals, and says when a day NOAA has not posted yet normally
appears; the renderer's own lines stay behind --verbose; the README's links work from the package
index; doctor reports and says whether a run can start."""
import datetime as dt
import http.server
import json
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import urllib.error

import pytest

from gpuwm_ocean import fast_forward as F
from gpuwm_ocean.cli import main
from gpuwm_ocean.data import fetch as FE

ROOT = Path(__file__).resolve().parents[1]


class _Stop(Exception):
    pass


def _forward_lines(err: str) -> list:
    return [ln for ln in err.splitlines() if ln.startswith("forward:") or ln == F.STRICT_NOTE
            or ln == F.SMOOTH_NOTE]


DEFAULT = "forward: the fast forward path (fused float64 kernels, CUDA graphs), the default"
OFF = "forward: the reference kernels (the forward of 0.1.0), as GPUWM_OCEAN_FAST=0 asks"


@pytest.mark.parametrize("env, extra, want", [(None, [], DEFAULT), ("0", [], OFF), ("1", [], DEFAULT),
                                              (None, ["--strict"], F.STRICT_NOTE),
                                              ("0", ["--strict"], F.STRICT_NOTE)])
@pytest.mark.parametrize("door", [["run", "--grid", "idealized-5deg", "--days", "1"], ["real", "--date", "2025-11-08"]])
def test_run_and_real_name_their_forward_in_one_line(monkeypatch, capsys, tmp_path, door, env, extra, want):
    import gpuwm_ocean.cli as C
    if env is None:
        monkeypatch.delenv(F.ENV, raising=False)
    else:
        monkeypatch.setenv(F.ENV, env)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(C, "_need_card", lambda: None)

    def stop(*a, **k):
        raise _Stop()
    import gpuwm_ocean.ad.spec as S
    import gpuwm_ocean.data.fetch as FF
    monkeypatch.setattr(S, "build_model", stop)
    monkeypatch.setattr(FF, "fetch", stop)
    with pytest.raises(_Stop):
        main(door + ["--out", "x"] + extra)
    lines = _forward_lines(capsys.readouterr().err)
    assert len(lines) == 1 and lines[0].startswith(want), lines


def test_the_forward_line_names_the_forward_the_model_takes(monkeypatch):
    from gpuwm_ocean.model import _forward_name
    import types
    for env, name, words in ((None, F.FORWARD_FAST, "forward: the fast forward path"),
                             ("0", F.FORWARD_REFERENCE, "forward: the reference kernels")):
        if env is None:
            monkeypatch.delenv(F.ENV, raising=False)
        else:
            monkeypatch.setenv(F.ENV, env)
        m = types.SimpleNamespace(fast=F.requested(), rt=types.SimpleNamespace(strict=False, smooth_forward=False))
        assert _forward_name(m) == name
        assert F.forward_line().startswith(words)


# -- fetch ---------------------------------------------------------------------------------------------

class _Busy(http.server.BaseHTTPRequestHandler):
    """Answers 503 first (the server is busy), then the file."""
    calls = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        type(self).calls.append(1)
        if len(type(self).calls) == 1:
            self.send_response(503)
            self.end_headers()
            return
        body = b"x" * 1000
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def test_fetch_writes_its_lines_as_it_goes_into_a_pipe(tmp_path):
    """The waiting line reaches a pipe while fetch is still waiting, not when it ends; it names the
    server."""
    _Busy.calls = []
    srv = http.server.HTTPServer(("127.0.0.1", 0), _Busy)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    code = ("import time\nfrom gpuwm_ocean.data import fetch as F\nwait = time.sleep\nF.time.sleep = lambda s: wait(6)\n"
            f"F._get('http://127.0.0.1:{srv.server_port}/f.bin', __import__('pathlib').Path(r'{tmp_path}') / 'f.bin')\n")
    try:
        t0 = time.monotonic()
        p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
        first = p.stdout.readline()
        second = p.stdout.readline()
        t_second = time.monotonic() - t0
        rest = p.stdout.read()
        assert p.wait(timeout=60) == 0
        t_end = time.monotonic() - t0
    finally:
        srv.shutdown()
    assert first.startswith("fetching f.bin from 127.0.0.1:")
    assert second.startswith(f"waiting on 127.0.0.1:{srv.server_port}: try 1 of 8 for f.bin failed (HTTP 503)")
    assert "trying again in 10 s" in second
    assert t_second < t_end - 4.0, "the waiting line arrived only when fetch ended"
    assert "fetched f.bin (1,000 bytes)" in rest


def _fake_get(store, missing=()):
    def get(url, dest, log=print, attempts=8):
        store.append(url)
        if any(m in url for m in missing):
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        dest.write_bytes(b"stub")
    return get


def test_fetch_ends_with_its_totals(tmp_path, monkeypatch):
    seen, said = [], []
    monkeypatch.setattr(FE, "_get", _fake_get(seen))
    monkeypatch.setattr(FE, "PINNED", {})
    FE.fetch("2025-11-08", tmp_path, log=said.append)
    assert re.fullmatch(r"fetch: 2025-11-08: 10 files in .*; 10 downloaded now \(40 bytes\), 0 already there; \d+ s",
                        said[-1]), said[-1]
    FE.fetch("2025-11-08", tmp_path, log=said.append)
    assert "0 downloaded now (0 bytes), 10 already there" in said[-1]


def test_a_day_noaa_has_not_posted_is_refused_first_saying_when_it_appears(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(FE, "_get", _fake_get(seen, missing=("oisst",)))
    monkeypatch.setattr(FE, "PINNED", {})
    today = dt.datetime.now(dt.timezone.utc).date()
    with pytest.raises(SystemExit) as e:
        FE.fetch(today.isoformat(), tmp_path, log=lambda *a: None)
    msg = str(e.value)
    assert f"no OISST v2.1 file for {today.isoformat()} yet" in msg
    assert f"{(today + dt.timedelta(days=1)).isoformat()} about 14:30 UTC" in msg
    assert all("oisst" in u for u in seen), "fetch downloaded other files before finding the day missing"


def test_an_old_day_with_no_file_says_so(monkeypatch):
    msg = FE.no_oisst_message(dt.date(2020, 1, 1), today=dt.date(2026, 12, 6))
    assert "on NOAA's server" in msg and "yet" not in msg


def test_a_day_with_no_gfs_yet_says_when_it_appears(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(FE, "_get", _fake_get(seen, missing=("gfs",)))
    monkeypatch.setattr(FE, "PINNED", {})
    with pytest.raises(SystemExit) as e:
        FE.fetch("2025-11-08", tmp_path, log=lambda *a: None)
    assert "normally in NOAA's bucket by about 03:45 UTC that day" in str(e.value)
    assert "--ocean-only" in str(e.value)


# -- the README from the package index ---------------------------------------------------------------

def _readme():
    p = ROOT / "README.md"
    if not p.exists():
        pytest.skip("no README.md beside the tests")
    return p.read_text(encoding="utf-8")


@pytest.mark.skipif(not (ROOT / "pyproject.toml").is_file(),
                    reason="needs the source tree (pyproject.toml, docs/) beside the tests")
def test_the_readme_links_work_from_the_package_index():
    """The wheel carries no docs/: every docs/*.md the README names is a link to the public
    repository's file at this release's tag, and that file is in the source tree."""
    import tomllib
    proj = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    base = proj["urls"]["Repository"].rstrip("/") + f"/blob/v{proj['version']}/"
    text = _readme()
    linked = re.sub(r"\[[^\]]*\]\(" + re.escape(base) + r"[^)]*\)", "", text)
    bare = re.findall(r"docs/[\w-]+\.md", linked)
    assert not bare, f"docs named by path only (no link that works from the package index): {bare}"
    links = re.findall(r"\]\((https://[^)]+)\)", text)
    for url in links:
        if url.startswith(base):
            path, _, anchor = url[len(base):].partition("#")
            assert (ROOT / path).is_file(), url
            if anchor:   # a heading's anchor as the repository's page makes it
                heads = [re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-")
                         for h in re.findall(r"^#+ (.+)$", (ROOT / path).read_text(encoding="utf-8"), re.M)]
                assert anchor in heads, url
    assert any(u.startswith(base + "docs/") for u in links)
    assert proj["urls"]["Changelog"] == base + "CHANGELOG.md"


def test_the_readme_month_has_its_observed_analysis():
    """The README's real-Earth month ends on a day whose final OISST file NOAA has posted (it can be
    checked against observations on the day the README is read)."""
    import tomllib  # noqa: F401  (Python 3.11+)
    text = _readme()
    m = re.search(r"gpuwm-ocean real --date (\d{4}-\d{2}-\d{2})[^\n]*--days (\d+)", text)
    assert m, "the README has no real-Earth month"
    end = dt.date.fromisoformat(m.group(1)) + dt.timedelta(days=int(m.group(2)))
    released = dt.date(2026, 12, 6)
    assert end + dt.timedelta(days=FE.OISST_FINAL_AFTER_DAYS) <= released


# -- maps ----------------------------------------------------------------------------------------------

def test_maps_print_one_line_a_batch_and_the_renderers_lines_only_when_verbose(tmp_path, capfd):
    pytest.importorskip("gpuwm")
    from gpuwm.rustwx import find_renderer
    if find_renderer() is None:
        pytest.skip("needs gpuwm's renderer (rw_wrfbatch)")
    import numpy as np
    from gpuwm_ocean import plots
    ny, nx = 18, 36
    g = {"lat_t": -85.0 + (np.arange(ny) + 0.5) * 170.0 / ny, "lon_t": (np.arange(nx) + 0.5) * 10.0,
         "mask_t": np.ones((ny, nx))}
    host = {"ocean": {"T": np.full((1, ny, nx), 10.0), "u": np.zeros((1, ny, nx)), "v": np.zeros((1, ny, nx)),
                      "eta": np.zeros((ny, nx))}, "ice": {"ice_conc": np.zeros((ny, nx)), "ice_vol": np.zeros((ny, nx))}}
    capfd.readouterr()
    pngs = plots.state_maps(g, host, tmp_path / "quiet", "start", plots.valid_time(None, 0.0))
    out, err = capfd.readouterr()
    assert len(pngs) == 3
    assert out == ""
    lines = [ln for ln in err.splitlines() if ln.strip()]
    assert len(lines) == 1 and lines[0].startswith("maps: 3 drawn under ") and lines[0].endswith("(sst, speed, ssh)")
    plots.VERBOSE = True
    try:
        plots.state_maps(g, host, tmp_path / "loud", "start", plots.valid_time(None, 0.0))
    finally:
        plots.VERBOSE = False
    out, err = capfd.readouterr()
    assert "FINISHED" in out + err


# -- doctor --------------------------------------------------------------------------------------------

def test_doctor_is_a_door_and_reports_in_the_projects_form(capsys, tmp_path):
    rc = main(["doctor", "--data", str(tmp_path / "nothing")])
    out, err = capsys.readouterr()
    assert out.startswith("gpuwm-ocean doctor (")
    for name in ("python:", "gpuwm:", "forward:", "data folder:"):
        assert name in out
    assert all(re.match(r"  (ok|info|SHORT|MISSING|FAIL)\s+\S", ln) for ln in out.splitlines()[1:-1] if ln.strip())
    if rc:
        assert "a run cannot start here:" in err
    else:
        assert "a run can start here" in out
        assert "compute capability" in out and "memory: idealized-5deg" in out


def test_doctor_json(capsys, tmp_path):
    rc = main(["doctor", "--json", "--data", str(tmp_path)])
    rep = json.loads(capsys.readouterr().out)
    assert rep["run_can_start"] is (rc == 0)
    assert {i["status"] for i in rep["items"]} <= {"ok", "info", "SHORT", "MISSING", "FAIL"}
    if not rep["run_can_start"]:
        assert rep["stops"]


def test_doctor_without_a_card_exits_1_saying_why(monkeypatch, capsys, tmp_path):
    import gpuwm_ocean.doctor as D

    def no_card(items, stops):
        items.append(D._item("FAIL", "card", "the CUDA runtime reports no device"))
        stops.append("no CUDA card")
        return None
    monkeypatch.setattr(D, "check_card", no_card)
    assert main(["doctor", "--data", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    # every reason is named (without gpuwm installed, "gpuwm is not installed" comes first)
    assert "a run cannot start here: " in err and "no CUDA card" in err.split("a run cannot start here: ", 1)[1]
