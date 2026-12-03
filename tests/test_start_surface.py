# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The day's OISST at the top of the start: one rule for both starts, the default for the RTOFS
start (``init --surface oisst``), with ``--surface rtofs`` keeping the analysis's own surface.
Without it the RTOFS start began 0.42 K (rms, 60S-60N) from OISST on 2026-11-08, as far from it as
holding OISST for five days."""
import numpy as np
import pytest

from gpuwm_ocean.data import case as C
from gpuwm_ocean.cli import build_parser


def test_the_top_level_takes_oisst_and_the_difference_decays_with_30_m():
    zc = np.array([0.5, 30.0, 300.0])[:, None, None] * np.ones((3, 1, 2))
    T = np.array([20.0, 18.0, 10.0])[:, None, None] * np.ones((3, 1, 2))
    wet = np.array([[True, False]])
    sst = np.array([[21.0, 25.0]])
    out, dT = C.oisst_surface(T, sst, zc, wet)
    assert out[0, 0, 0] == pytest.approx(20.0 + np.exp(-0.5 / 30.0))
    assert out[1, 0, 0] == pytest.approx(18.0 + np.exp(-1.0))
    assert out[2, 0, 0] == pytest.approx(10.0 + np.exp(-10.0))
    assert dT[0, 0] == pytest.approx(1.0)
    assert np.all(out[:, 0, 1] == 0.0) and dT[0, 1] == 0.0          # land stays zero
    assert C.SURFACE_EFOLD_M == 30.0


def test_the_floor_is_the_freezing_point_of_sea_water():
    zc = np.full((1, 1, 1), 0.5)
    out, _ = C.oisst_surface(np.full((1, 1, 1), -1.0), np.full((1, 1), -3.0), zc, np.ones((1, 1), bool))
    assert out[0, 0, 0] == pytest.approx(-1.85)


def test_init_takes_oisst_at_the_surface_by_default_and_rtofs_on_request():
    p = build_parser()
    a = p.parse_args(["init", "--date", "2026-11-08", "--res", "1", "--out", "x", "--start", "rtofs"])
    assert a.surface == "oisst"
    a = p.parse_args(["init", "--date", "2026-11-08", "--res", "1", "--out", "x", "--start", "rtofs",
                      "--surface", "rtofs"])
    assert a.surface == "rtofs"


def test_the_woa_start_has_no_analysis_surface_to_keep(tmp_path):
    pytest.importorskip("netCDF4")       # build_case opens netCDF4 before it reads the start
    with pytest.raises(SystemExit, match="surface"):
        C.build_case("2026-11-08", "1", tmp_path, tmp_path / "case", start="woa", surface="rtofs")
