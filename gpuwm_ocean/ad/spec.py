# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""A model described by a small JSON-able dict, so another process can build the same one."""
from __future__ import annotations


def build_model(spec: dict):
    from gpuwm_ocean.model import CoupledOceanIce
    kw = dict(spec.get("options", {}))
    if spec.get("case_dir"):
        return CoupledOceanIce.real(spec["case_dir"], atm_mesh=spec.get("atm_mesh"), **kw)
    return CoupledOceanIce.idealized(spec["grid"], data_dir=spec.get("data_dir"),
                                     atm_mesh=spec.get("atm_mesh"), **kw)
