# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The G3 floor over longer windows: measured from the forward itself, and a direction whose change in J
never rises 100 x above it is not judgeable, while a wrong derivative still fails.

Numbers from the release gate's receipt of 1bdb032 on the real 1 degree case over 6 steps."""
import numpy as np

from gpuwm_ocean.ad import directions as D
from gpuwm_ocean.ad.gates import below_floor, measured_floor

SIZES = list(D.SIZES)
# field:ice/sig12:smooth, 6 steps: derivative and central differences of the receipt
SIG12_D = -9.69419774893667e-06
SIG12_C = [-9.244e-06, -9.6948e-06, -9.5823e-06, -1.00132e-05, -8.2679e-06, -6.7269e-06, -1.649e-05,
           -3.4511e-05, -7.3205e-05, 3.3329e-04, 2.2860e-03, 2.7487e-03, -8.335e-03, -4.833e-02, -1.3336e-01]


def test_measured_floor_has_no_linear_or_second_order_part():
    j0, d, c2 = 100.0, 3.0, 50.0
    h = D.FLOOR_SIZE
    J = lambda e: j0 + d * e + c2 * e * e  # noqa: E731
    exact = [J(h), J(2 * h), J(-h), J(-2 * h)]
    assert measured_floor(j0, [exact]) < 1e-15
    rng = np.random.default_rng(3)
    noisy = [[J(e) + 1e-8 * rng.standard_normal() for e in (h, 2 * h, -h, -2 * h)] for _ in range(400)]
    sigma = measured_floor(j0, noisy)
    # J0 itself carries no noise here: the second difference holds 1 + 4 = 5 parts of the 5 counted
    assert 0.8e-8 < sigma < 1.2e-8


def test_a_derivative_under_the_floor_is_not_judgeable():
    # at a floor of 1e-8 the shear stress's 6-step change is under 100 sigma at every size but 1 and 0.32
    assert below_floor(SIZES, SIG12_D, SIG12_C, 1e-8)
    # at 5e-9 the sizes 1, 0.32 and 0.1 resolve it: the classifier's own outcome stands
    assert not below_floor(SIZES, SIG12_D, SIG12_C, 5e-9)


def test_a_wrong_small_derivative_still_fails():
    # the forward changes J by 1e-2 per unit, the adjoint says 1e-6: the finite differences resolve
    # the sizes, so the fail is kept
    cen = [1e-2] * len(SIZES)
    assert not below_floor(SIZES, 1e-6, cen, 1e-8)
    # and a large derivative, as the random salinity's 3.3e3, is never under the floor
    assert not below_floor(SIZES, 3.26e3, [3.26e3] * len(SIZES), 3e-8)
