# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""G3's ladder below 1e-7: a direction whose counted switches stop just above the fixed ladder's last size fails on
the fixed ladder and passes on the extended one; a wrong derivative fails on both.

The fixed ladder's numbers are the release gate's one-step group:all:random of 5008bce (real 1 degree, RTX 5090):
derivative 2267.9, counted KPP level changes at every size down to 1e-6 and none below, central / derivative 1.034,
0.999998, 1.000000 at 1e-6, 3e-7, 1e-7, remainder 4.5e-8 at 1e-7 falling as h^2; computed floor 2.0e-11. Below the
ladder the forward is the smooth one those last sizes show: J0 + D e + C2 e^2."""
import pytest

from gpuwm_ocean.ad import directions as D
from gpuwm_ocean.ad.gates import EXTENSION_SIZES, RESOLVE_FACTOR, classify, extension_kept

J0, DER, FLOOR = 14.397, 2267.9184025023183, 1.9831702881612442e-11
C2 = 4.5e-8 / 1e-14          # the remainder at 1e-7, as h^2
LADDER = list(D.SIZES)
# the receipt, per size from 1 to 1e-7
RATIOS = [-3.68103, 0.841562, 1.41978, 0.513939, -0.114166, 0.367908, 1.3766, 3.96377, -0.275645, -0.962644,
          -5.07705, -18.1351, 1.03418, 0.999998, 1.0]
REMAINDERS = [4.73e3, 858.0, 231.0, 18.6, 24.8, 4.69, 2.28, 4.09, 0.108, 5.19e-3, 3.22e-4, 1.10e-4, 1.51e-4,
              4.42e-7, 4.5e-8]
SWITCHES = [23697, 20445, 15749, 10392, 5151, 1813, 552, 181, 56, 20, 7, 2, 1, 0, 0]


def ladder():
    jp = [J0 + DER * e + r for e, r in zip(LADDER, REMAINDERS)]
    jm = [p - 2.0 * e * c * DER for p, e, c in zip(jp, LADDER, RATIOS)]
    return jp, jm


def below(sizes):
    jp = [J0 + DER * e + C2 * e * e for e in sizes]
    jm = [J0 - DER * e + C2 * e * e for e in sizes]
    return jp, jm


def needs_gpuwm():
    """classify judges with gpuwm.ad.gates.taylor_test"""
    pytest.importorskip("gpuwm.ad.gates", reason="needs gpuwm (classify judges with gpuwm.ad.gates)")


def run(derivative, extended):
    needs_gpuwm()
    jp, jm = ladder()

    def extend(ext):
        p, m = below(ext)
        return {"j_plus": p, "j_minus": m, "switches": [0] * len(ext), "plus": [derivative] * len(ext),
                "central": [derivative] * len(ext)}

    return classify(J0, jp, jm, LADDER, derivative, floor=FLOOR, switches=SWITCHES, held=False,
                    plus_derivatives=[derivative] * len(LADDER), central_derivatives=[derivative] * len(LADDER),
                    extend=extend if extended else None)


def test_the_extension_admits_sizes_only_while_the_remainder_resolves():
    # C2 e^2 against 100 x the floor (2.0e-9): 10^-7.5 gives 4.5e-9 (kept), 1e-8 gives 4.5e-10 (the end)
    assert C2 * EXTENSION_SIZES[0] ** 2 > RESOLVE_FACTOR * FLOOR > C2 * EXTENSION_SIZES[1] ** 2
    jp, _ = below(EXTENSION_SIZES)
    assert extension_kept(J0, EXTENSION_SIZES, jp, [DER] * len(EXTENSION_SIZES), FLOOR) == 1


def test_switches_down_to_1e6_fail_on_the_fixed_ladder_and_pass_on_the_extended_one():
    fixed, _ = run(DER, extended=False)
    assert fixed["outcome"] == "fail"
    ext, sw = run(DER, extended=True)
    assert ext["passed"], ext["reason"]
    assert ext["ladder_extension"]["outcome_on_the_fixed_ladder"] == "fail"
    assert ext["ladder_extension"]["kept"] == [EXTENSION_SIZES[0]]
    assert len(ext["sizes"]) == len(LADDER) + 1 and len(sw) == len(LADDER) + 1


def test_a_wrong_derivative_still_fails_on_the_extended_ladder():
    for wrong in (0.97 * DER, 1.03 * DER, 0.5 * DER, 2.0 * DER):
        ext, _ = run(wrong, extended=True)
        assert ext["outcome"] == "fail", (wrong / DER, ext["outcome"], ext["reason"])


def test_a_pass_on_the_fixed_ladder_is_not_extended():
    needs_gpuwm()
    jp, jm = below(LADDER)

    def extend(ext):
        raise AssertionError("a direction that passes is not extended")

    dct, _ = classify(J0, jp, jm, LADDER, DER, floor=FLOOR, switches=[0] * len(LADDER), held=False,
                      plus_derivatives=[DER] * len(LADDER), central_derivatives=[DER] * len(LADDER), extend=extend)
    assert dct["passed"] and "ladder_extension" not in dct
