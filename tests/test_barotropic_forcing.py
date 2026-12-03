# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""Regression test ensuring frozen explicit viscosity is excluded from barotropic forcing."""
from pathlib import Path

import gpuwm_ocean

KERNELS = Path(gpuwm_ocean.__file__).resolve().parent / "kernels"     # the package's, checkout or wheel


def test_barotropic_forcing_excludes_frozen_explicit_visc():
    src = (KERNELS / "ocean_baroclinic_mom.cu").read_text(encoding="utf-8")
    # (each level weighted by its open share over the face's: 1 on a face open across its width)
    assert "fu_int = fu_int + (wz_u[k] * dzk) * pgf;" in src
    assert "fv_int = fv_int + (wz_v[k] * dzk) * pgf;" in src
    assert "fu_int + dzk * (pgf + visc)" not in src
    assert "fv_int + dzk * (pgf + visc)" not in src
    # 3-D baroclinic RHS still retains horizontal viscosity
    assert "rhs[k] = u_rot + dt * (pgf + visc + sfc);" in src
    assert "rhs[k] = v_rot + dt * (pgf + visc + sfc);" in src
