# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The step limit: a real 0.25 degree case defaults to a step under it, and a step over it is refused
by name (a 1,800 s step blew up on the 0.25 degree grid's narrowest rows within hours)."""
import numpy as np
import pytest

from gpuwm_ocean import grid as G
from gpuwm_ocean import model as M


def _grid(dx_min_m):
    ny, nx = 4, 8
    return {"ny": ny, "nx": nx, "mask_t": np.ones((ny, nx)), "dx_t": np.array([dx_min_m, 2e4, 3e4, 4e4]),
            "dy_t": np.full(ny, 3e4)}


def test_the_limit_is_half_a_courant_number_at_2_5_m_s_across_the_narrowest_wet_cell():
    assert M.step_limit(_grid(3929.0)) == pytest.approx(0.5 * 3929.0 / 2.5)
    g = _grid(1000.0); g["mask_t"][0] = 0.0  # a dry narrow row does not count
    assert M.narrowest_wet_cell(g) == 2e4


@pytest.mark.parametrize("limit,step", [(3287.0, 900.0), (786.0, 600.0), (500.0, 450.0), (31.0, 30.0)])
def test_the_default_comes_down_to_the_largest_offered_step_that_fits(limit, step):
    assert M.step_that_fits(min(900.0, limit)) == step


def test_a_step_over_the_limit_is_refused_by_name_before_any_card_work(monkeypatch):
    g = G.idealized(*G.GRIDS["idealized-5deg"][:3])
    big = 2.0 * M.step_limit(g)
    with pytest.raises(ValueError, match=r"over this ocean grid's step limit of .* s fits"):
        M.CoupledOceanIce(g, {}, {}, dt=big)


def test_the_polar_filter_widens_the_cell_the_limit_is_taken_over():
    g = _grid(3929.0)
    assert M.step_limit(g) == pytest.approx(786.0, abs=1.0)
    # at 1,800 s the filter smooths rows narrower than 10 km: the limit is taken over 10 km
    assert M.filter_width(g, 1800.0) == pytest.approx(10000.0)
    assert M.step_limit(g, 1800.0) == pytest.approx(2000.0)
    assert M.check_step(1800.0, g) == 1800.0
    # with the filter off the same step is refused by name
    with pytest.raises(ValueError, match="step limit of 786 s"):
        M.check_step(1800.0, g, polar_filter_dx_m=0.0)
    # at 600 s no row is narrower than its 3.3 km width: no filter, the plain limit
    assert M.filter_width(g, 600.0) == 0.0
