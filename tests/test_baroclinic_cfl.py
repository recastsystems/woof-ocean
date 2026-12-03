# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""Regression test for the 2-D explicit baroclinic horizontal viscosity CFL cap."""
from pathlib import Path
import re

import gpuwm_ocean
from gpuwm_ocean import params as P

KERNELS = Path(gpuwm_ocean.__file__).resolve().parent / "kernels"     # the package's, checkout or wheel


def test_baroclinic_viscosity_cfl_cap_2d_stable():
    src = (KERNELS / "ocean_baroclinic_mom.cu").read_text(encoding="utf-8")
    uses = re.findall(r"Ah_[xy]\s*=\s*fmin\(Ah,\s*\(real\)OCN_VISC_CFL\s*\*", src)
    assert len(uses) == 4
    cap = float(re.search(r"#define OCN_VISC_CFL ([0-9.]+)", src).group(1))
    assert cap == P.PARAMETERS["visc_cfl"].default
    # 2D FTCS horizontal viscosity stability requires 4 * (rx + ry) <= 0.50 (i.e. rx + ry <= 0.125)
    assert cap <= 0.025 + 1e-12
    assert 4.0 * (cap + cap) <= 0.50
