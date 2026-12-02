# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
import struct

import numpy as np
import pytest

from gpuwm_ocean import grid as G
from gpuwm_ocean import mesh as M


@pytest.mark.parametrize("level", [2, 3, 4])
def test_icosahedral_mesh(level):
    m = M.icosahedral(level)
    n = 10 * 4 ** level + 2
    assert len(m["lat"]) == n
    assert abs(m["area"].sum() - 4 * np.pi) < 1e-9
    ne = m["n_edges_on_cell"]
    assert set(np.unique(ne)) == {5, 6} and int((ne == 5).sum()) == 12
    coc = m["cells_on_cell"]
    for i in range(0, n, max(1, n // 50)):
        for j in coc[i, :ne[i]]:
            assert i in coc[j, :ne[j]]      # neighbours are mutual
    assert (m["lat"] >= -np.pi / 2).all() and (m["lon"] >= 0).all() and (m["lon"] < 2 * np.pi).all()


def test_idealized_grid():
    g = G.idealized(36, 72, 12)
    assert g["mask_t"].shape == (36, 72)
    assert g["mask_t"][0].sum() == 0 and g["mask_t"][-1].sum() == 0
    wet = g["mask_t"] > 0.5
    assert 300.0 <= g["H"][wet].min() and g["H"][wet].max() <= 4500.0
    assert abs(g["dz_frac"].sum() - 1.0) < 1e-12
    s = G.idealized_ocean_state(g)
    assert s["T"].shape == (12, 36, 72) and (s["T"][:, ~wet] == 0).all()
    i = G.idealized_ice_state(g)
    assert (i["ice_conc"] <= 0.92 + 1e-12).all() and (i["ice_conc"][~wet] == 0).all()


def test_real_grid_reader_roundtrip(tmp_path):
    ny, nx, nz = 4, 8, 3
    rng = np.random.default_rng(0)
    parts = [G.GRID_MAGIC, struct.pack("<III", ny, nx, nz)]
    arrays = [rng.random(n) for n in (ny, nx, ny + 1, nx + 1, ny, ny, ny, ny)]
    arrays += [rng.random(ny * nx) for _ in range(7)]
    arrays += [rng.random(nz), rng.random(nz), rng.random(nz), rng.random(nz + 1)]
    for a in arrays:
        parts.append(a.astype("<f8").tobytes())
    parts += [b"FACE0001", np.ones(2 * ny * nx).astype("<f8").tobytes(),
              b"FDEP0001", np.zeros(2 * ny * nx).astype("<f8").tobytes(),
              b"FLEV0001", struct.pack("<II", 0, 0)]
    p = tmp_path / "grid.bin"
    p.write_bytes(b"".join(parts))
    g = G.load_real(p)
    assert (g["ny"], g["nx"], g["nz"]) == (ny, nx, nz)
    np.testing.assert_array_equal(g["area_t"].ravel(), arrays[8])
    np.testing.assert_array_equal(g["H"].ravel(), arrays[12])
    np.testing.assert_array_equal(g["dz_frac"], arrays[15])


def test_haney_rx0_smoothing():
    g = G.idealized(18, 36, 12)
    h_steep = g["H"].copy()
    wet = g["mask_t"] > 0.5
    ys, xs = np.nonzero(wet)
    h_steep[ys[len(ys) // 2], xs[len(xs) // 2]] = 5400.0
    h_smooth, iters, rx0 = G.smooth_bathymetry_haney(h_steep, g["mask_t"], rx0_max=0.20, max_iters=400)
    assert iters >= 1 and rx0 <= 0.20 + 1e-12
    assert (h_smooth[~wet] == 0.0).all()
    assert 100.0 <= h_smooth[wet].min() and h_smooth[wet].max() <= 5500.0


def test_coastal_runoff_spreading_conserves_mass():
    g = G.idealized(18, 36, 12)
    wet = g["mask_t"] > 0.5
    rmap1 = G.build_coastal_runoff_map(g["lat_t"], g["lon_t"], wet, k_spread=1)
    rmap16 = G.build_coastal_runoff_map(g["lat_t"], g["lon_t"], wet, k_spread=16)
    rng = np.random.default_rng(7)
    outflow = np.where(~wet, rng.uniform(0.0, 500.0, size=wet.shape), 0.0)
    r1 = G.spread_coastal_runoff(outflow, g["area_t"], rmap1)
    r16 = G.spread_coastal_runoff(outflow, g["area_t"], rmap16)
    land_mass = float(np.sum(outflow[~wet] * g["area_t"][~wet]))
    ocn_mass_16 = float(np.sum(r16[wet] * g["area_t"][wet]))
    assert abs(ocn_mass_16 - land_mass) / max(land_mass, 1.0) < 1e-14
    assert (r16[~wet] == 0.0).all()
    assert r16.max() < r1.max()
