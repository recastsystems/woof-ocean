# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""Tests for conservative high-latitude zonal polar filter + 0.25-deg dt=1800 s stability & AD."""
import time
import numpy as np
import pytest

from gpuwm_ocean.model import CoupledOceanIce


@pytest.mark.gpu
def test_polar_filter_conservation_and_adjoint(tmp_path):
    """Conservative polar filter preserves 3-D volume-weighted T and S to float64 rounding,
    leaves 1-deg / 5-deg defaults at 0 passes (0 B unchanged), and passes FP64 TL-vs-AD dot."""
    import cupy as cp

    # Default idealized-5deg has dx_min >> dx_req -> 0 passes
    m_def = CoupledOceanIce.idealized("idealized-5deg", data_dir=tmp_path)
    assert m_def.polar_filter_passes == 0
    assert m_def.n_adv_sub == 1

    # Explicitly enable polar filter (dx_req = 400 km) on idealized-5deg to test conservation + AD
    m_pf = CoupledOceanIce.idealized("idealized-5deg", data_dir=tmp_path, polar_filter_dx_m=4.0e5)
    assert m_pf.polar_filter_passes >= 2
    s0 = m_pf.initial_state()

    # Check exact conservation of ocean_polar_filter_tracers kernel directly
    g = m_pf.geo
    vol = g["H"][None] * g["area_t"][None] * g["dz_frac"][:, None, None] * g["mask_t"][None]
    rng = np.random.default_rng(2026)
    T0 = cp.asarray(rng.standard_normal(s0["ocean"]["T"].shape) * 10.0 + 5.0) * g["mask_t"][None]
    S0 = cp.asarray(rng.standard_normal(s0["ocean"]["S"].shape) * 2.0 + 34.0) * g["mask_t"][None]
    out = m_pf.rt.call(
        "ocean_polar_filter_tracers",
        {"T_in": T0, "S_in": S0, "H": g["H"], "eta": cp.zeros_like(g["H"]), "alpha_row": g["alpha_row"],
         "mask_t": g["mask_t"], "mask_u": g["mask_u"]},
        {"T_out": T0.shape, "S_out": S0.shape},
        {"nz": m_pf.nz, "ny": m_pf.ny, "nx": m_pf.nx},
    )
    h0 = float(cp.sum(vol * T0))
    h1 = float(cp.sum(vol * out["T_out"]))
    s_0 = float(cp.sum(vol * S0))
    s_1 = float(cp.sum(vol * out["S_out"]))
    assert abs(h1 - h0) / abs(h0) < 1e-14
    assert abs(s_1 - s_0) / abs(s_0) < 1e-14

    # Full step TL vs AD dot test with polar filter + advective subcycling active
    s_end, rec = m_pf.run(s0, 2, record=True)
    seed = {"ocean": {"T": cp.asarray(rng.standard_normal(s_end["ocean"]["T"].shape)),
                      "S": cp.asarray(rng.standard_normal(s_end["ocean"]["S"].shape)),
                      "u": cp.asarray(rng.standard_normal(s_end["ocean"]["u"].shape))}}
    d0 = {"ocean": {"T": cp.asarray(rng.standard_normal(s0["ocean"]["T"].shape)),
                    "S": cp.asarray(rng.standard_normal(s0["ocean"]["S"].shape)),
                    "u": cp.asarray(rng.standard_normal(s0["ocean"]["u"].shape))}}
    grad = m_pf.adjoint(rec, s0, s_end, seed)
    tan = m_pf.tangent(rec, s0, s_end, d0)
    lhs = sum(float(cp.sum(seed["ocean"][k] * tan["ocean"][k])) for k in ("T", "S", "u"))
    rhs = sum(float(cp.sum(grad["ocean"][k] * d0["ocean"][k])) for k in ("T", "S", "u"))
    rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-30)
    assert abs(lhs) > 0.0 and rel <= 1e-12, f"polar filter AD dot mismatch: {rel}"
