# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The sensitivity map's finite-difference check.

CPU: the judge, on the numbers of a refuted and a confirmed map, and the choice of the cells
that are checked. The refuted case is the 48-step map of the 5-degree grid (sst box 35-60 N,
300-350 E, after 1,440 spin-up steps): at 70.6 N, 292.5 E, outside the box, the tangent grows
by about a factor of 2 a step, and the adjoint's value there is decided by rounding. It has
been -0.1285 per kelvin of the column (the map's largest value) and -0.0073 (under a third
of the largest value in the box, 0.025), against finite differences of +7e-6 at every size.
GPU: the door refuses that map whenever the column's value can be seen on it, confirms the
6-step one, and confirms the 48-step one with the mixing held.
"""
import numpy as np
import pytest

from gpuwm_ocean.ad.sensitivity import CHECK_SIZES, OUTSIDE_VISIBLE, cells_to_check, judge_check


def test_judge_refutes_a_wrong_sign():
    fd = {e: 7.0e-6 * 0.1 for e in CHECK_SIZES}  # per unit size of 0.1 K
    j = judge_check(-0.1285 * 0.1, fd, floor=1.2e-12)
    assert j["outcome"] == "fails" and not j["holds"]


def test_judge_confirms_agreement_and_skips_the_floor():
    fd = {1e-2: 1.8247e-8, 1e-3: 1.8268e-8, 1e-4: 1.8263e-8, 1e-5: 1.836e-8}
    assert judge_check(1.8274e-8, fd, floor=1.2e-12)["holds"]
    tiny = judge_check(8.8e-14, {e: 8.7e-14 for e in CHECK_SIZES}, floor=1.2e-12)
    assert tiny["outcome"] == "below float64 floor"


def test_judge_needs_two_consecutive_sizes():
    fd = {1e-2: 2.0, 1e-3: 1.0, 1e-4: 3.0, 1e-5: 1.0}
    assert not judge_check(1.0, fd, floor=0.0)["holds"]


def _map_with_a_wrong_column(value):
    """A 36 x 72 map: 0.019 to 0.025 in a 5 x 10 box, ``value`` in one column outside it."""
    col = np.zeros((36, 72))
    col[25:30, 60:70] = np.linspace(0.019, 0.0254, 50).reshape(5, 10)
    col[33, 58] = value
    outside = np.ones_like(col, dtype=bool)
    outside[25:30, 60:70] = False
    return col, outside


def test_a_visible_value_outside_the_box_is_checked_though_fifty_are_larger():
    col, outside = _map_with_a_wrong_column(-0.00726)
    assert ((33, 58), False) not in cells_to_check(col, 3)            # not among the three largest
    picked = cells_to_check(col, 3, outside)
    assert picked[:3] == cells_to_check(col, 3) and all(not o for _, o in picked[:3])
    assert ((33, 58), True) in picked


def test_an_invisible_value_outside_the_box_is_not_checked():
    col, outside = _map_with_a_wrong_column(0.5 * OUTSIDE_VISIBLE * 0.0254)
    assert cells_to_check(col, 3, outside) == cells_to_check(col, 3)
    col[33, 58] = 1.8e-7                                               # the 6-step map's value there
    assert cells_to_check(col, 3, outside) == cells_to_check(col, 3)


def test_the_largest_value_is_checked_once_and_a_mask_of_another_shape_is_ignored():
    col, outside = _map_with_a_wrong_column(-0.1285)
    picked = cells_to_check(col, 3, outside)
    assert picked[0] == ((33, 58), False) and [c for c, _ in picked].count((33, 58)) == 1
    assert cells_to_check(col, 3, np.ones(10, dtype=bool)) == cells_to_check(col, 3)
    assert cells_to_check(np.zeros((4, 4)), 3, np.ones((4, 4), dtype=bool)) == []


@pytest.mark.gpu
def test_door_refutes_the_long_window_and_confirms_six_steps(tmp_path):
    from gpuwm_ocean.ad.sensitivity import sensitivity
    spec = {"grid": "idealized-5deg", "data_dir": str(tmp_path)}
    quiet = lambda *a: None  # noqa: E731
    long = sensitivity(spec, steps=48, spinup_steps=1440, out_dir=tmp_path / "s48", maps=False, log=quiet)
    col = np.load(tmp_path / "s48" / "gradient.npz")["ocean/T"].sum(axis=0)
    # the value in that column is decided by rounding; what must hold is that the door refuses
    # the map whenever the value can be seen on it
    if abs(col[33, 58]) >= OUTSIDE_VISIBLE * np.abs(col).max():
        assert long["check"]["outcome"] == "refuted", long["check"]
        assert any("[33, 58]" in o["what"] and not o["holds"] for o in long["check"]["items"]), long["check"]
    else:
        assert long["check"]["outcome"] in ("confirmed", "refuted"), long["check"]
    short = sensitivity(spec, steps=6, spinup_steps=1440, out_dir=tmp_path / "s6", maps=False, log=quiet)
    assert short["check"]["outcome"] == "confirmed", short["check"]
    held = sensitivity(spec, steps=48, spinup_steps=1440, out_dir=tmp_path / "s48h", maps=False, log=quiet,
                       mixing="held")
    assert held["check"]["outcome"] == "confirmed", held["check"]
    assert held["linearization"]["approximate"] is True
