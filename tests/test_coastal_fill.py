# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""A start never fills a sea from the far side of its coast.

The layout of every test: a strip of ocean (rows 0-1, the source's water at 10 C), a row of land
(row 2), and a shelf sea (rows 3-5) that the source holds as land except at its far east end
(row 5, columns 8-11, the sea's own water at 30 C). The shelf sea's western cells are two grid
steps from the ocean across the land and ten through their own water. A fill by neighbour means
over every cell, land included (the starts before), gave them the ocean's 10 C; a fill through
the model's water gives them the sea's own 30 C."""
import numpy as np
import pytest

from gpuwm_ocean.data import case as C
from gpuwm_ocean.data import rtofs as RT

NY, NX = 6, 12


def _layout():
    wet = np.ones((NY, NX), bool)
    wet[2] = False                                   # the coast between the two
    src = np.full((NY, NX), np.nan)
    src[0:2] = 10.0                                  # the ocean beyond the coast
    src[5, 8:] = 30.0                                # the shelf sea's own water
    return wet, src


def test_the_fill_moves_only_through_water_and_open_faces():
    from gpuwm_ocean.data import waterfill as W
    wet, src = _layout()
    east, north = W.faces(wet)
    out, reached = W.fill2(np.nan_to_num(src), np.isfinite(src), wet, east, north)
    assert np.allclose(out[3:], 30.0) and np.allclose(out[:2], 10.0)
    assert not np.isfinite(out[2]).any()             # land is never filled
    assert reached[3:].sum() == 3 * NX - 4
    # a closed face (the grid's own mask) holds water back as land does
    mask_u = np.ones((NY, NX))
    mask_u[3:, 3] = 0.0                              # no face between columns 3 and 4 in the shelf sea
    e2, n2 = W.faces(wet, mask_u, None)
    out2, _ = W.fill2(np.nan_to_num(src), np.isfinite(src), wet, e2, n2)
    assert np.allclose(out2[3:, 4:], 30.0)
    assert np.allclose(out2[3:, :4], 30.0)           # reached the other way round (periodic)


def test_the_rtofs_start_fills_a_shelf_sea_from_its_own_water():
    wet, src = _layout()
    n = NY * NX
    zb = RT.ZBins(RT.Binner(np.arange(n), np.ones(n), (NY, NX)))
    t = np.nan_to_num(src).ravel()
    zb.add(np.where(np.isfinite(src), 40.0, 0.0).ravel(), {"T": t, "S": t, "u": t, "v": t},
           np.isfinite(src).ravel())
    an = zb.result()
    an["area"] = np.ones((NY, NX))
    zc = np.zeros((2, NY, NX))
    zc[0], zc[1] = 5.0, 30.0
    out = RT.to_levels(an, 1, zc, wet)
    T = out["T"]
    assert np.allclose(T[:, :2], 10.0)
    assert np.allclose(T[:, 3:][:, wet[3:]], 30.0), T[0, 3]   # 10 C on 2b6493c: the ocean across the coast


def test_the_woa_start_fills_a_shelf_sea_from_its_own_water():
    wet, src = _layout()
    dep = np.array([0.0, 10.0, 20.0])
    field = np.stack([src, src, src])
    zc = np.zeros((2, NY, NX))
    zc[0], zc[1] = 2.0, 15.0
    T = C._levels(field, dep, zc, wet, 1)
    assert np.allclose(T[:, :2], 10.0)
    assert np.allclose(T[:, 3:], 30.0), T[0, 3]                # 10 C on 2b6493c


def test_a_deep_column_takes_its_own_sea_s_water_above_it_not_the_ocean_s_at_its_depth():
    """The shelf sea holds its own water to 10 m only; the ocean beyond has water at 20 m. A shelf
    column 20 m deep takes, at 20 m, the water above it in its own column (no water of the source
    at 20 m is reached through the model's water), not the ocean's 20 m water beyond the coast."""
    wet, src = _layout()
    dep = np.array([0.0, 10.0, 20.0])
    deep = src.copy()
    deep[3:] = np.nan                                # the sea has no water at 20 m
    deep[0:2] = 4.0
    field = np.stack([src, src, deep])
    zc = np.zeros((2, NY, NX))
    zc[0], zc[1] = 2.0, 20.0
    T = C._levels(field, dep, zc, wet, 1)
    assert np.allclose(T[1, :2], 4.0)
    assert np.allclose(T[1, 3:], 30.0)


@pytest.mark.parametrize("rep", [2])
def test_a_finer_grid_s_cells_in_a_source_land_cell_take_the_sea_beside_them(rep):
    """At 0.5 and 0.25 degree each model cell takes the WOA cell holding it; one in a WOA land cell
    takes the WOA water beside it in the same sea, not the land cell's value."""
    wet, src = _layout()
    wet_f = np.repeat(np.repeat(wet, rep, 0), rep, 1)
    dep = np.array([0.0, 10.0])
    field = np.stack([src, src])
    zc = np.zeros((2,) + wet_f.shape)
    zc[0], zc[1] = 2.0, 8.0
    T = C._levels(field, dep, zc, wet_f, rep)
    assert np.allclose(T[:, 3 * rep:][:, wet_f[3 * rep:]], 30.0)
