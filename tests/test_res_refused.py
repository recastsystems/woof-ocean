# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""A resolution a release cannot run is refused by name, with one line (`grid.REFUSED_RES`). 0.25 degree was
refused while a near-bottom current on the Sumatra slope grew past 3 m/s after 10 days; with the sea floor
smoothed to the levels' hydrostatic consistency (rx0 0.10) it stays under 0.9 m/s for 15 days and 0.25 degree
runs. At 0.5 degree, at rx0 0.20, the same current grows along the whole Sumatra margin to 1.34 m/s by day 15
(ocean alone, 2026-11-08); rx0 0.10 there shoals the Mediterranean to 1,288 m and a deep-water limit (0.10
where the shallower column is 1,000 m or deeper) runs a 3.17 m/s current off New Guinea on day 2, so 0.5
degree is refused in 0.1.0 and 0.1.1."""
import pytest

from gpuwm_ocean import grid as G


def test_half_a_degree_is_refused_by_name_and_one_and_a_quarter_run():
    assert set(G.REFUSED_RES) == {0.5}
    with pytest.raises(SystemExit, match="0.5 degree is not in this release of gpuwm-ocean: .*Sumatra slope.*Use --res 1 or 0.25"):
        G.refuse_res(180.0 / 360)          # a 0.5 degree case's grid (360 rows)
    for res in (1.0, 0.25, 180.0 / 720):
        G.refuse_res(res)


def test_init_refuses_half_a_degree_before_any_download(tmp_path):
    from gpuwm_ocean.data.case import build_case
    with pytest.raises(SystemExit, match="0.5 degree is not in this release of gpuwm-ocean"):
        build_case("2026-11-08", "0.5", tmp_path / "data", tmp_path / "case")


def test_a_refused_resolution_stops_with_its_line(monkeypatch):
    monkeypatch.setattr(G, "REFUSED_RES", {0.5: "0.5 degree is not in this release: the reason."})
    with pytest.raises(SystemExit, match="the reason"):
        G.refuse_res(180.0 / 360)
    G.refuse_res(1.0)
