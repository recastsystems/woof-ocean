# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""fetch survives a transfer the server drops part way, and resumes from the bytes it has."""
import http.server
import threading

from gpuwm_ocean.data import fetch as F

BODY = bytes(range(256)) * 4096  # 1 MiB


class _Dropping(http.server.BaseHTTPRequestHandler):
    calls = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        rng = self.headers.get("Range")
        start = int(rng.split("=")[1].rstrip("-")) if rng else 0
        type(self).calls.append(start)
        part = BODY[start:]
        self.send_response(206 if rng else 200)
        self.send_header("Content-Length", str(len(part)))
        self.end_headers()
        if len(type(self).calls) == 1:
            self.wfile.write(part[: len(part) // 3])  # drop the first transfer a third of the way in
            self.wfile.flush()
            self.connection.close()
            return
        self.wfile.write(part)


def test_dropped_transfer_resumes(tmp_path, monkeypatch):
    srv = http.server.HTTPServer(("127.0.0.1", 0), _Dropping)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(F.time, "sleep", lambda s: None)
    try:
        dest = tmp_path / "f.bin"
        F._get(f"http://127.0.0.1:{srv.server_port}/f.bin", dest, log=lambda *a: None)
        assert dest.read_bytes() == BODY
        assert _Dropping.calls[0] == 0 and _Dropping.calls[1] > 0
    finally:
        srv.shutdown()


def test_a_second_fetch_keeps_what_the_first_recorded_about_the_sst_file(tmp_path, monkeypatch):
    """The day's OISST file is kept, not fetched again; the manifest must go on saying which
    file it was (preliminary or final), or a case built later cannot name its source."""
    calls = []

    def fake_get(url, dest, log=print, attempts=8):
        calls.append(url)
        dest.write_bytes(url.encode())

    monkeypatch.setattr(F, "_get", fake_get)
    monkeypatch.setattr(F, "PINNED", {})
    m1 = F.fetch("2026-11-08", tmp_path, log=lambda *a: None)
    assert m1["oisst_kind"] == "final" and m1["oisst_url"].endswith("oisst-avhrr-v02r01.20261108.nc")
    n = len(calls)
    m2 = F.fetch("2026-11-08", tmp_path, log=lambda *a: None)
    assert len(calls) == n, "a second fetch downloaded again"
    assert (m2["oisst_kind"], m2["oisst_url"]) == (m1["oisst_kind"], m1["oisst_url"])
    assert m2["files"] == m1["files"]


def test_fetch_ocean_only_skips_gfs(tmp_path, monkeypatch):
    seen = []

    def fake_get(url, dest, log=print, attempts=8):
        seen.append(url)
        dest.write_bytes(b"stub")

    monkeypatch.setattr(F, "_get", fake_get)
    monkeypatch.setattr(F, "PINNED", {})
    m = F.fetch("2026-11-08", tmp_path, include_gfs=False, log=lambda *a: None)
    assert m["include_gfs"] is False
    # ETOPO + OISST + WOA23: the start's month and the annual mean of T and S, and the eleven other salinity months
    # gpuwm-global's tripolar start reads (tests/test_fetch_woa_months.py)
    assert len(seen) == 17
    assert all("gfs" not in u.lower() for u in seen)


def test_cli_ocean_only_flags_parse():
    from gpuwm_ocean.cli import build_parser
    ap = build_parser()
    a1 = ap.parse_args(["fetch", "--date", "2026-11-08", "--ocean-only"])
    assert a1.ocean_only is True
    a2 = ap.parse_args(["init", "--date", "2026-11-08", "--res", "1", "--out", "c1",
                        "--ocean-only", "--rx0-max", "0.20", "--polar-cap-lat", "85"])
    assert a2.ocean_only is True
    assert a2.rx0_max == 0.20
    assert a2.polar_cap_lat == 85.0
