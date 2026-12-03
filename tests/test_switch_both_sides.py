# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""G3 counts a size's switches on both sides: a KPP level change in the end state of base - e d alone is counted, and
its size is judged as switched; a wrong derivative still fails.

The receipt is the release gate's 6-step field:ocean/u:random of 5008bce (real 1 degree, RTX 5090): the + side counted
switches down to 1e-4 and none below, while the - side changes the KPP level of the Bay of Campeche column (20.5 N
93.5 W) at 3e-6, 1e-5 and 3e-5 (hbl 7.61 m -> 4.40 / 3.62 / 2.31 m at the window's end), which the + side count
never saw."""
import numpy as np
import pytest

from gpuwm_ocean.ad import directions as D
from gpuwm_ocean.ad.gates import classify

GRID = {"H": np.array([[100.0, 200.0]]), "dz_frac": np.array([0.1, 0.2, 0.3, 0.4]), "mask_t": np.ones((1, 2))}


def state(hbl, frazil=(0.0, 0.0)):
    return {"ocean": {"hbl": np.array([hbl], dtype=np.float64)}, "q_frazil": np.array([frazil], dtype=np.float64)}


def test_a_switch_on_the_minus_side_alone_is_counted():
    base = state([15.0, 30.5])
    plus = state([15.2, 30.6])           # both columns stay in their levels (edges 10 / 30 m and 20 / 60 m)
    minus = state([9.0, 30.4])           # column 0 crosses its 10 m edge on the - side only
    assert D.switch_counts(base, plus, GRID) == {"kpp_level_changes": 0, "frazil_on_off": 0}
    both = D.switch_counts_both(base, plus, minus, GRID)
    assert both["kpp_level_changes"] == 1 and both["frazil_on_off"] == 0
    assert both["plus"]["kpp_level_changes"] == 0 and both["minus"]["kpp_level_changes"] == 1
    # frazil switching on, on the - side alone, also counts
    both = D.switch_counts_both(base, plus, state([15.0, 30.5], (0.0, 0.3)), GRID)
    assert both["frazil_on_off"] == 1 and both["plus"]["frazil_on_off"] == 0


# the receipt, per size from 1 to 1e-7
SIZES = list(D.SIZES)
DER = -1.0614504573979104
FLOOR = 1.1268879083181477e-08
CENTRAL = [1.60835637035143, 2.1345903611237595, -30.609530179335707, -97.50399378093597, 74.83289140291163,
           65.95474764061306, -319.1269374137846, -1018.8016683809205, 33.19267089864297, -1.7186455646141547,
           -2.268349635414779, -3.3580485390943617, -1.0590611054794863, -1.064265586725348, -1.0949406714644283]
REMAINDERS = [10.094, 13.187, 4.5592, 1.7289, 0.97939, 0.51325, 0.64257, 0.65140, 6.1071e-4, 2.0217e-6, 2.0548e-7,
              2.6928e-8, 5.7017e-9, 6.932e-10, 3.2896e-10]
PLUS_SIDE = [2372, 1066, 464, 191, 71, 26, 12, 6, 2, 0, 0, 0, 0, 0, 0]
MINUS_SIDE = [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0]   # the Bay of Campeche column at 3e-5, 1e-5, 3e-6 (- only)
J0 = 9598.71


def receipt(derivative):
    pytest.importorskip("gpuwm.ad.gates", reason="needs gpuwm (classify judges with gpuwm.ad.gates)")
    jp =[J0 + e * DER + r for e, r in zip(SIZES, REMAINDERS)]
    jm = [p - 2.0 * e * c for p, e, c in zip(jp, SIZES, CENTRAL)]
    sw = [p + m for p, m in zip(PLUS_SIDE, MINUS_SIDE)]
    return classify(J0, jp, jm, SIZES, derivative, floor=FLOOR, switches=sw, held=False,
                    plus_derivatives=[derivative] * len(SIZES), central_derivatives=[derivative] * len(SIZES))


def test_the_receipts_minus_side_sizes_are_judged_as_switched():
    dct, sw = receipt(DER)
    for i, e in enumerate(SIZES):
        if 1e-5 / 3.2 < e < 3.2e-5:
            assert sw[i] > 0 and PLUS_SIDE[i] == 0, e     # counted only once the - side is read
    assert dct["switches"] == sw


def test_a_wrong_derivative_still_fails():
    # on the receipt
    dct, _ = receipt(1.03 * DER)
    assert dct["outcome"] == "fail", dct["reason"]
    # and with no switch on either side: a smooth forward, the derivative wrong by 3 %
    j0, d, c2 = 50.0, 2.0, 3.0
    jp = [j0 + d * e + c2 * e * e for e in SIZES]
    jm = [j0 - d * e + c2 * e * e for e in SIZES]
    zero = [D.switch_counts_both(state([15.0, 30.5]), state([15.0, 30.5]), state([15.0, 30.5]), GRID)["kpp_level_changes"]
            for _ in SIZES]
    assert not any(zero)
    dct, _ = classify(j0, jp, jm, SIZES, 1.03 * d, floor=1e-12, switches=zero, held=False,
                      plus_derivatives=[1.03 * d] * len(SIZES), central_derivatives=[1.03 * d] * len(SIZES))
    assert dct["outcome"] == "fail", dct["reason"]
    dct, _ = classify(j0, jp, jm, SIZES, d, floor=1e-12, switches=zero, held=False,
                      plus_derivatives=[d] * len(SIZES), central_derivatives=[d] * len(SIZES))
    assert dct["passed"]
