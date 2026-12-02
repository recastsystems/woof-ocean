# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""Remap weights from the shipped program (built by tools/build_programs.py): constants kept,
area integrals kept, and the cache is keyed by the inputs."""
import numpy as np
import pytest

from gpuwm_ocean import grid as G
from gpuwm_ocean import mesh as M
from gpuwm_ocean import remap as R


def _program_or_skip():
    try:
        return R.program("gpuwm-ocean-remap")
    except FileNotFoundError:
        pytest.skip("gpuwm-ocean-remap is not built (python tools/build_programs.py)")


def _dense(csr, n_rows, n_cols):
    rp, ci, w = csr
    a = np.zeros((n_rows, n_cols))
    for r in range(n_rows):
        for k in range(rp[r], rp[r + 1]):
            a[r, ci[k]] += w[k]
    return a


def test_remap_conserves_and_keeps_constants(tmp_path):
    _program_or_skip()
    g = G.idealized(18, 36, 4)
    m = M.icosahedral(2)
    b = R.build(g, m, ns=4, cache_dir=tmp_path)
    n_ocn, n_atm = 18 * 36, len(m["lat"])
    a2o = _dense(b["a2o"], n_ocn, n_atm)
    o2a = _dense(b["o2a"], n_atm, n_ocn)
    wet = g["mask_t"].ravel() > 0.5
    np.testing.assert_allclose(a2o[wet].sum(axis=1), 1.0, atol=1e-14)
    assert np.all(a2o[~wet] == 0)
    has = b["A_atm_wet"] > 0
    np.testing.assert_allclose(o2a[has].sum(axis=1), 1.0, atol=1e-13)
    f = np.cos(m["lat"]) + 0.3 * np.sin(2 * m["lon"])
    src = np.sum(b["A_atm_wet"] * f)
    dst = np.sum(b["A_ocn_wet"].ravel() * (a2o @ f))
    assert abs(src - dst) <= 1e-12 * abs(src)
    again = R.build(g, m, ns=4, cache_dir=tmp_path)
    np.testing.assert_array_equal(again["a2o"][2], b["a2o"][2])
    g2 = dict(g)
    g2["mask_t"] = g["mask_t"].copy()
    g2["mask_t"][9, 5] = 1.0 - g2["mask_t"][9, 5]
    assert R.geom_bytes(g2, m, 4) != R.geom_bytes(g, m, 4)
    assert len(list(tmp_path.glob("remap-*.bin"))) == 1
