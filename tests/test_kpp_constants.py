# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The two KPP coefficients in the kernels are the expressions of Large, McWilliams and Doney
(1994), eqs. (20) and (23), evaluated from the paper's constants, not literals of unknown origin."""
import math
import re
from pathlib import Path

import pytest

import gpuwm_ocean

KERNELS = Path(gpuwm_ocean.__file__).resolve().parent / "kernels"     # the package's, checkout or wheel
KAPPA, EPS, RI_C, C_S, BETA_T, C_V, C_STAR = 0.4, 0.1, 0.3, 98.96, -0.2, 1.6, 10.0


def literal(src: str, name: str) -> float:
    m = re.search(r"const real " + name + r" = \(real\)([0-9.eE+-]+);", src)
    assert m, name
    return float(m.group(1))


@pytest.mark.parametrize("path", ["ocean_kpp.cu", "smooth/ocean_kpp.cu"])
def test_the_kpp_coefficients_are_the_papers_expressions(path):
    src = (KERNELS / path).read_text(encoding="utf-8")
    vt = C_V * math.sqrt(-BETA_T) / (RI_C * KAPPA ** 2) / math.sqrt(C_S * EPS)
    cs = C_STAR * KAPPA * (C_S * KAPPA * EPS) ** (1.0 / 3.0)
    assert literal(src, "VT_COEFF") == pytest.approx(vt, rel=1e-15)
    assert literal(src, "CS_NONLOCAL") == pytest.approx(cs, rel=1e-15)
    # the kernel's own kappa, epsilon and Ri_c are the ones used above
    assert literal(src, "VK") == KAPPA and literal(src, "EPS") == EPS and literal(src, "RIC") == RI_C
