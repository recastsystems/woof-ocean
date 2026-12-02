# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""A case built with ``init --ocean-only`` (no air slab in start.npz, for a host atmosphere)
loads and starts: the air group takes the stand-in slab's analytic start."""
import numpy as np
import pytest

pytestmark = pytest.mark.gpu


def test_an_ocean_only_start_loads(tmp_path):
    from gpuwm_ocean.model import CoupledOceanIce

    m = CoupledOceanIce.idealized("idealized-5deg", data_dir=tmp_path)
    s0 = m.to_host(m.initial_state())
    case = tmp_path / "case"
    case.mkdir()
    np.savez(case / "start.npz", **{f"ocean_{k}": v for k, v in s0["ocean"].items()},
             **{f"ice_{k}": v for k, v in s0["ice"].items()})
    m.case_dir = case
    s1 = m.to_host(m.initial_state())
    for g in ("ocean", "ice", "air"):
        for k in s0[g]:
            assert s0[g][k].tobytes() == s1[g][k].tobytes(), (g, k)
