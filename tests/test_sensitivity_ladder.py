# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The sensitivity door's check: switches counted on both sides and a switched size not judged; two consecutive clean
sizes within the band (2 % for an exact map, the release gate's first-order band; 5 % for a held map); below the four
fixed sizes, each smaller size admitted while the change it makes in J stays above RESOLVE_FACTOR x the floor
(gates.resolves, the criterion of gates.below_floor; NOT the Taylor remainder rule of the gate's G3 ladder); and the
size below which the linear map holds stated.

The numbers are the door's own on the real 1 degree case (3 steps exact, sst box 35-60 N 300-350 E, RTX 5090, 28 Nov
2026): along the gradient the adjoint says 0.0150285922 per unit size of 0.1 K. On the program-9 case the four fixed
sizes give central differences 0.0135937, 0.0146126, 0.0118065, 0.0150286 with 25 / 4 / 1 / 0 switches counted on both
sides; at 1e-6 and 1e-7 the forward's central differences are 0.01502859288 and 0.01502859184 (5008bce, the same J to
the last digit), within 4.2e-8 and 2.7e-8 of the adjoint.

Every test here judges against gpuwm's first-order band (gpuwm.ad.gates), so without gpuwm the module skips."""
import pytest

GA = pytest.importorskip("gpuwm.ad.gates", reason="needs gpuwm (the band is gpuwm.ad.gates.FIRST_ORDER_BAND)")

from gpuwm_ocean.ad.gates import RESOLVE_FACTOR, resolves
from gpuwm_ocean.ad.sensitivity import (CHECK_EXTENSION_SIZES, CHECK_SIZES, CHECK_TOLERANCE, exact_tolerance,
                                         judge_check, judge_extended)

AD = 0.015028592245702844
FD = {1e-2: 0.013593652464558598, 1e-3: 0.01461259897153873, 1e-4: 0.011806481670482963, 1e-5: 0.015028621841609613}
SWITCHED = {1e-2: 25, 1e-3: 4, 1e-4: 1, 1e-5: 0}
FD_SMALL = {1e-6: 0.015028592883161256, 1e-7: 0.015028591836191122}
FLOOR = 1.439789088021518e-12                         # the door's floor: 1e-13 x J (14.3979)
LINE = RESOLVE_FACTOR * FLOOR
EXACT = exact_tolerance()                             # the release gate's first-order band, 2 %


def extend_measured(sizes):
    """the forward below the fixed sizes: the measured central differences at 1e-6 and 1e-7, and the adjoint's value
    below them (the forward is linear there to 3e-8)"""
    fd = {e: FD_SMALL.get(e, AD) for e in sizes}
    return {"fd": fd, "dj_plus": {e: fd[e] * e for e in sizes}, "switches": {e: 0 for e in sizes}}


def door(ad, tolerance=EXACT, fd=FD, switched=SWITCHED, extend=extend_measured):
    return judge_extended(ad, fd, {e: fd[e] * e for e in fd}, FLOOR, extend=extend, switches=switched,
                          tolerance=tolerance)


def test_the_true_gradient_is_confirmed_on_the_exact_3_step_map_at_program_9():
    assert EXACT == 0.02
    fixed = judge_check(AD, FD, FLOOR, SWITCHED, EXACT)
    assert fixed["outcome"] == "fails"                 # 1e-5 is the only clean size: one, not two
    j = door(AD)
    assert j["outcome"] == "holds" and j["holds"]
    # 1e-6, 1e-7, 1e-8 change J by 1.5e-8, 1.5e-9, 1.5e-10 (over the line 1.44e-10); 1e-9 (1.5e-11) is not admitted
    assert j["ladder_extension"]["kept"] == [1e-6, 1e-7, 1e-8]
    # linear from 1e-5 of the 0.1 K scale down: above it the forecast switches
    assert j["linear_below"] == 1e-5


def test_one_kernel_adjoint_scaled_by_1_05_is_refuted():
    j = door(1.05 * AD)
    assert j["outcome"] == "fails" and not j["holds"]
    assert not GA.dot_test(1.0, 1.05, "float64")["holds"]       # and G2's per-kernel dot test fails it too


def test_wrong_gradients_are_refuted():
    for wrong in (1.03, 0.97, 1.06, 0.94, 1.5, 0.5, 2.0):
        j = door(wrong * AD)
        assert j["outcome"] == "fails" and not j["holds"], (wrong, j["outcome"])


def test_every_size_switched_is_not_judgeable():
    every = {e: 1 for e in CHECK_SIZES}
    j = judge_check(AD, {e: AD for e in CHECK_SIZES}, FLOOR, every, EXACT)
    assert j["outcome"] == "not judgeable" and not j["holds"] and "switch" in j["reason"]

    def extend_switching(sizes):
        return {"fd": {e: AD for e in sizes}, "dj_plus": {e: AD * e for e in sizes}, "switches": {e: 1 for e in sizes}}

    j = door(AD, fd={e: AD for e in CHECK_SIZES}, switched=every, extend=extend_switching)
    assert j["outcome"] == "not judgeable" and not j["holds"]


def test_a_size_under_the_line_is_not_admitted():
    # one just over the line and one just under, at 1e-6
    over, under = 1.01 * LINE / 1e-6, 0.99 * LINE / 1e-6
    assert resolves(1e-6, over, over, FLOOR) and not resolves(1e-6, under, under, FLOOR)
    fd_over = {e: over * (0.5 if e > 1e-5 else 1.0) for e in CHECK_SIZES}          # fixed sizes miss but 1e-5
    fd_under = {e: under * (0.5 if e > 1e-5 else 1.0) for e in CHECK_SIZES}
    smooth = lambda v: (lambda sizes: {"fd": {e: v for e in sizes}, "dj_plus": {e: v * e for e in sizes},  # noqa: E731
                                       "switches": {e: 0 for e in sizes}})
    j = door(over, fd=fd_over, switched={e: 0 for e in CHECK_SIZES}, extend=smooth(over))
    assert j["ladder_extension"]["kept"] == [1e-6] and j["holds"]
    j = door(under, fd=fd_under, switched={e: 0 for e in CHECK_SIZES}, extend=smooth(under))
    assert j["outcome"] == "not judgeable" and j["ladder_extension"]["kept"] == []


def test_the_held_band_is_5_percent():
    assert CHECK_TOLERANCE == 0.05
    fd = {e: AD * 1.035 for e in CHECK_SIZES}            # the held 6-step map misses by about 3.5 % by design
    assert judge_check(AD, fd, FLOOR, {e: 0 for e in CHECK_SIZES}, CHECK_TOLERANCE)["holds"]
    assert not judge_check(AD, fd, FLOOR, {e: 0 for e in CHECK_SIZES}, EXACT)["holds"]


def test_a_pass_is_never_extended():
    def extend(sizes):
        raise AssertionError("a value the fixed sizes hold is not extended")

    j = door(AD, fd={e: AD for e in CHECK_SIZES}, switched={e: 0 for e in CHECK_SIZES}, extend=extend)
    assert j["holds"] and "ladder_extension" not in j and j["linear_below"] == 1e-2
