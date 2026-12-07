# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""Experimental differentiable ocean and sea-ice model on the GPU.

A hydrostatic, Boussinesq ocean (terrain-following levels, linear free surface, no momentum
advection, K-profile mixing), elastic-viscous-plastic sea ice on a collocated grid with a
four-layer column, and bulk air-sea and air-ice fluxes with sampled conservative remapping,
driven by a single-level air slab relaxed to fixed targets. Written from published papers;
not bitwise to MOM6, CICE or any other model. Its tangent-linear and adjoint are generated
from its own kernels by gpuwm's cuda-ad-gen. Not judged against observations.

    from gpuwm_ocean import CoupledOceanIce
    m = CoupledOceanIce.idealized("idealized-5deg")
    s0 = m.initial_state()
    s1, rec = m.run(s0, 6, record=True)
    g = m.adjoint(rec, s0, s1, seed)          # seed: a state-shaped dict of d J / d s1

Documentation: docs/ocean.md and docs/adjoint.md in the source distribution.
"""
from __future__ import annotations

__version__ = "0.1.2"
__all__ = ["CoupledOceanIce", "__version__", "distribution_name"]


def distribution_name() -> str:
    """The name this package is installed under: what to give ``pip install``.

    Read from the installed distribution (or, in a source checkout, from pyproject.toml), so
    no message of the package spells the name itself.
    """
    try:
        from importlib.metadata import packages_distributions
        names = packages_distributions().get(__name__)
        if names:
            return names[0]
    except Exception:  # pragma: no cover - metadata of another installed package is broken
        pass
    try:
        import re
        from pathlib import Path
        text = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
        return re.search(r'^name = "([^"]+)"$', text, re.MULTILINE).group(1)
    except Exception:
        return __name__.replace("_", "-")


def __getattr__(name):
    if name == "CoupledOceanIce":
        from .model import CoupledOceanIce
        return CoupledOceanIce
    raise AttributeError(f"module 'gpuwm_ocean' has no attribute {name!r}")
