# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""Regression test for signed-zero canonicalization in seaice_evp_stress."""
from pathlib import Path

KERNELS = Path(__file__).resolve().parents[1] / "gpuwm_ocean" / "kernels"


def test_seaice_evp_stress_canonicalizes_signed_zero():
    src = (KERNELS / "seaice_evp_stress.cu").read_text(encoding="utf-8")
    assert "sig11_out[idx] = (real)0.5 * (sig_p_new + sig_m_new) * m + (real)0.0;" in src
    assert "sig22_out[idx] = (real)0.5 * (sig_p_new - sig_m_new) * m + (real)0.0;" in src
    assert "sig12_out[idx] = sig12_new * m + (real)0.0;" in src
