# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The sensitivity map's title keeps its band and the size below which the map holds, whole.

On grid program 10 (a 16 GB sm_120 card) the held 6-step map's title ran "... summed over the levels of
each column [approximate: mixing=held, frazil=exact] (checked within 5..." and the renderer cut it before
the size. The renderer cuts at 1,480 px: 147 digits fit after its prefix, and the map adds the largest
magnitude (at most 30 characters). CPU only.
"""
import itertools

import pytest

from gpuwm_ocean.ad.sensitivity import RESPONSES, TITLE_CHARS, UNITS, map_title

LARGEST = " (largest magnitude -0.000983)"   # plots.gradient_map's suffix, at its longest
RENDERER_FITS = 147                           # digit-width characters after the renderer's prefix


def _check(band, below):
    return {"tolerance": band, "linear_below": below}


def test_the_held_door_map_title_is_whole():
    t = map_title("sst", 1.5, "ocean/T", True, {"mixing": "held", "frazil": "exact"}, _check(0.05, 1e-5), " K")
    assert "linear up to 1e-05 K" in t and "within 5%" in t and "approximate: mixing held" in t
    assert len(t + LARGEST) <= RENDERER_FITS


def test_the_exact_door_map_title_keeps_its_full_wording():
    t = map_title("sst", 0.75, "ocean/T", True, {"mixing": "exact", "frazil": "exact"}, _check(0.02, 1e-6), " K")
    assert t == "d(mean sst in the box after 0.75 h) / d(initial ocean/T), column sum (within 2%; linear up to 1e-06 K)"


@pytest.mark.parametrize("held", [{"mixing": "exact", "frazil": "exact"}, {"mixing": "held", "frazil": "exact"},
                                  {"mixing": "held", "frazil": "held"}])
def test_every_title_fits_and_carries_its_band_and_size(held):
    for resp, hours, (wrt, unit), band, below in itertools.product(
            RESPONSES, (0.75, 1.5, 12.5, 240, 1000.25), UNITS.items(), (0.02, 0.05), (1e-6, 1e-10)):
        t = map_title(resp, hours, wrt, True, held, _check(band, below), unit)
        assert len(t) <= TITLE_CHARS and len(t + LARGEST) <= RENDERER_FITS, t
        assert f"within {band:.0%}" in t and f"linear up to {below:.0e}{unit})" in t, t
        assert ("approximate" in t) == ("held" in held.values()), t
