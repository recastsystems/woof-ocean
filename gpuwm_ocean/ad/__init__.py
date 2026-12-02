# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""Tangent-linear and adjoint of the coupled model: the checks and the sensitivity door.

    from gpuwm_ocean.ad import adjoint_test, sensitivity
    receipt = adjoint_test({"grid": "idealized-5deg"}, windows=(1, 6))
    report = sensitivity({"grid": "idealized-5deg"}, steps=6, response="sst",
                         region=(35, 60, 300, 350))

The derivative kernels are generated from this package's forward kernels by gpuwm's
cuda-ad-gen and launched through ``gpuwm.ad``; this package loads neither until one of
these is called (a forward run never does).
"""
from __future__ import annotations

__all__ = ["adjoint_test", "sensitivity"]


def adjoint_test(spec: dict, **kw):
    from .gates import adjoint_test as _run
    return _run(spec, **kw)


def sensitivity(spec: dict, **kw):
    from .sensitivity import sensitivity as _run
    return _run(spec, **kw)
