# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""fetch brings the WOA23 months the ocean starts read.

The breakage this prevents (recast-woof-ocean 0.1.2 with gpuwm-global 0.5.2, 16 Dec 2026): the
coupled-ocean steps fetched with --ocean-only, which brought only the start's month and the annual
mean, and gpuwm-global's tripolar start (ocean build-init) then stopped at the first missing month
of WOA23 salinity (woa23_decav91C0_s01_01.nc): it reads all twelve for its surface-salinity
targets."""
import pytest

from gpuwm_ocean.data import fetch as F

SAL = {f"woa23_decav91C0_s{m:02d}_01.nc" for m in range(1, 13)}
TEMP = {f"woa23_decav91C0_t{m:02d}_01.nc" for m in range(1, 13)}
ANNUAL = {"woa23_decav91C0_t00_01.nc", "woa23_decav91C0_s00_01.nc"}


def _fetch(tmp_path, monkeypatch, **kw):
    seen = []

    def fake_get(url, dest, log=print, attempts=8):
        seen.append(url.rsplit("/", 1)[1])
        dest.write_bytes(b"stub")

    monkeypatch.setattr(F, "_get", fake_get)
    monkeypatch.setattr(F, "PINNED", {})
    m = F.fetch("2026-11-20", tmp_path, log=lambda *a: None, **kw)
    return m, {n for n in seen if n.startswith("woa23_")}


def test_ocean_only_brings_every_salinity_month_a_tripolar_start_reads(tmp_path, monkeypatch):
    m, woa = _fetch(tmp_path, monkeypatch, include_gfs=False)
    assert SAL <= woa and ANNUAL <= woa
    assert woa == SAL | ANNUAL | {"woa23_decav91C0_t11_01.nc"}
    assert m["woa_months"] == "salinity"
    assert SAL <= {k.rsplit("/", 1)[1] for k in m["files"]}
    # the folder gpuwm-global's build-init reads (--woa-dir DATA/fixed) holds each month it opens
    assert all((tmp_path / "fixed" / name).exists() for name in SAL | ANNUAL)


def test_a_case_of_this_package_still_fetches_only_its_month_and_the_annual_mean(tmp_path, monkeypatch):
    m, woa = _fetch(tmp_path, monkeypatch, include_gfs=True)
    assert woa == ANNUAL | {"woa23_decav91C0_t11_01.nc", "woa23_decav91C0_s11_01.nc"}
    assert m["woa_months"] == "start"


def test_the_months_can_be_named(tmp_path, monkeypatch):
    _, woa = _fetch(tmp_path / "a", monkeypatch, include_gfs=False, woa_months="all")
    assert woa == SAL | TEMP | ANNUAL
    _, woa = _fetch(tmp_path / "b", monkeypatch, include_gfs=False, woa_months="start")
    assert woa == ANNUAL | {"woa23_decav91C0_t11_01.nc", "woa23_decav91C0_s11_01.nc"}
    with pytest.raises(SystemExit, match="unknown WOA23 months"):
        F.woa_names(11, "winter")


def test_every_month_a_fetch_brings_has_a_pinned_sha256():
    """A month fetched once is checked against the pin: a file changed at NCEI, or a damaged
    download, is refused by name rather than read into a start."""
    for month in range(1, 13):
        for name, _ in F.woa_names(month, "all"):
            assert name in F.PINNED, name


def test_the_cli_passes_the_months(monkeypatch, tmp_path):
    from gpuwm_ocean import cli
    got = {}

    def fake_fetch(date, data, **kw):
        got.update(kw)
        return {"date": date, "files": {}}

    monkeypatch.setattr(F, "fetch", fake_fetch)
    assert cli.main(["fetch", "--date", "2026-11-20", "--ocean-only", "--data", str(tmp_path)]) == 0
    assert got["woa_months"] is None and got["include_gfs"] is False
    assert cli.main(["fetch", "--date", "2026-11-20", "--ocean-only", "--woa-months", "all",
                     "--data", str(tmp_path)]) == 0
    assert got["woa_months"] == "all"
