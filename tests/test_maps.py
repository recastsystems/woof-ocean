# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""Maps come from gpuwm's Rust renderer through its CF door (no card needed): a state on a small
latitude-longitude grid gives its five maps, stamped with the valid time asked for, and the CF file
reads back with the values written."""
import numpy as np
import pytest


def _grid(ny=18, nx=36):
    lat = -85.0 + (np.arange(ny) + 0.5) * 170.0 / ny
    lon = (np.arange(nx) + 0.5) * 360.0 / nx
    mask = np.ones((ny, nx))
    mask[:, 5:9] = 0.0                                   # a continent
    return {"lat_t": lat, "lon_t": lon, "mask_t": mask}


def test_a_state_gives_five_rust_maps(tmp_path):
    pytest.importorskip("gpuwm")
    from gpuwm.rustwx import find_renderer
    if find_renderer() is None:
        pytest.skip("needs gpuwm's renderer (rw_wrfbatch)")
    from gpuwm.netcdf_bridge import Dataset
    from gpuwm_ocean.plots import state_maps, valid_time
    g = _grid()
    ny, nx = g["mask_t"].shape
    LAT = np.broadcast_to(g["lat_t"][:, None], (ny, nx))
    T = 28.0 * np.cos(np.deg2rad(LAT)) - 1.0
    conc = np.clip((np.abs(LAT) - 60.0) / 20.0, 0.0, 1.0)
    host = {"ocean": {"T": T[None], "u": np.full((1, ny, nx), 0.3), "v": np.zeros((1, ny, nx)),
                      "eta": 0.5 * np.sin(np.deg2rad(LAT))},
            "ice": {"ice_conc": conc, "ice_vol": 1.5 * conc}}
    valid = valid_time("2026-11-08", 2 * 86400.0)
    assert valid == "2026-11-10T00:00:00Z"
    pngs = state_maps(g, host, tmp_path / "end", "after 2 days", valid)
    assert len(pngs) == 5 and all(p.stat().st_size > 10000 for p in pngs)
    assert all("20261110_0000z" in p.name for p in pngs)
    with Dataset(str(tmp_path / "end.nc")) as ds:
        sst = np.asarray(ds.variables["SST"][0])
    lon = (g["lon_t"] + 180.0) % 360.0 - 180.0
    order = np.argsort(lon, kind="stable")
    wet = g["mask_t"][:, order] > 0.5
    assert np.isnan(sst[~wet]).all()                     # land is not drawn
    np.testing.assert_allclose(sst[wet], T[:, order][wet].astype(np.float32))
