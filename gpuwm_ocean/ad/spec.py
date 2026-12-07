# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""A model described by a small JSON-able dict, so another process can build the same one."""
from __future__ import annotations


def build_model(spec: dict, *, fast: bool | None = None, air: str | None = None):
    """The model ``spec`` describes. ``fast``: as ``CoupledOceanIce(fast=...)``; the derivative
    tools pass False, so their forward runs are the reference kernels the derivatives are of.
    ``air``: a real case's air (``"analysed"`` or ``"standin"``) over the spec's; the derivative
    tools pass ``"standin"``: their runs restart from saved states many times, and the stand-in
    air has no clock, so every restart sees the same air."""
    from gpuwm_ocean.model import CoupledOceanIce
    kw = dict(spec.get("options", {}))
    if fast is not None:
        kw["fast"] = fast
    if air is not None and spec.get("case_dir"):
        kw["air"] = air
    if not spec.get("case_dir"):
        kw.pop("air", None)          # the idealized grids have the stand-in air only
    if spec.get("case_dir"):
        return CoupledOceanIce.real(spec["case_dir"], atm_mesh=spec.get("atm_mesh"), **kw)
    return CoupledOceanIce.idealized(spec["grid"], data_dir=spec.get("data_dir"),
                                     atm_mesh=spec.get("atm_mesh"), **kw)
