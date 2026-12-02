# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""Named model parameters and the opt-in smoothed kernel variants.

**Parameters.** Each tuning constant that changes the forecast is a named parameter with its
default stated here. A parameter is a compile-time constant of one kernel: the runtime passes
``-D<macro>=<value>`` to NVRTC only when the value differs from the default, so a model built
with every default compiles exactly the tokens of the kernels as released and its forecast is
byte for byte the same. The tangent-linear and adjoint kernels are compiled with the same
definitions, so they stay the derivative of the forward that ran.

The ``tuned`` column is the value a later revision of the source this model was written from
used with a seasonal analytic forcing. It is recorded, not recommended: no run in this package
apportions what each change does, and none is judged against observations.

**Smoothed variants** (``regularise=``). Three kernels have a smoothed copy whose switches are
continuous (``gpuwm_ocean/kernels/smooth/``). Naming a family in ``regularise`` makes the
tangent-linear and adjoint use the smoothed copy's derivative at the inputs the forecast
kernel really saw; the forecast itself is untouched (byte for byte). The derivative is then
that of a nearby smooth model, not of the forecast: this widens the range of perturbations the
gradient follows at the cost of being exact. With ``smooth_forward=True`` the forecast also
runs the smoothed copies, so forward and derivative are one (changed) model again.
``kpp`` alone (without ``smooth_forward``) is refused by name: see
:data:`DERIVATIVE_ALONE_REFUSED`.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Parameter:
    name: str
    macro: str
    default: float
    tuned: float
    unit: str
    kernel: str
    meaning: str


PARAMETERS: dict[str, Parameter] = {p.name: p for p in (
    Parameter("ice_strength_cp", "OCN_ICE_CP", 20.0, 15.0, "1",
              "seaice_evp_stress.cu",
              "concentration exponent C in the ice strength P = P* h exp(-C (1 - A)) (Hibler 1979)"),
    Parameter("lateral_melt_coef", "OCN_ICE_LATMELT", 1.67e-8, 2.5e-8, "K-1 s-1",
              "seaice_thermo_multilayer.cu",
              "lateral melt rate per kelvin of ocean warmth above freezing; the default is "
              "(pi / D_floe) 1.6e-6 with D_floe = 300 m (Maykut and Perovich 1987)"),
    Parameter("kpp_bg_viscosity", "OCN_KPP_NU_BG", 1.0e-4, 2.0e-4, "m2 s-1",
              "ocean_kpp.cu",
              "background vertical viscosity below and outside the KPP boundary layer"),
    Parameter("visc_cfl", "OCN_VISC_CFL", 0.025, 0.025, "1",
              "ocean_baroclinic_mom.cu",
              "cap on the horizontal viscosity: Ah <= visc_cfl dx^2 / dt (a stability limiter; "
              "it lowers Ah near the poles)"),
    Parameter("air_relax_T_days", "OCN_AIR_TAU_T_DAYS", 2.5, 0.5, "day",
              "slab_atm.cu",
              "how hard the stand-in atmosphere's air temperature is pulled to its target field"),
    Parameter("air_relax_q_days", "OCN_AIR_TAU_Q_DAYS", 2.0, 0.25, "day",
              "slab_atm.cu",
              "how hard the stand-in atmosphere's humidity is pulled to its target field"),
    Parameter("air_relax_uv_days", "OCN_AIR_TAU_UV_DAYS", 1.5, 0.25, "day",
              "slab_atm.cu",
              "how hard the stand-in atmosphere's wind is pulled to its target field"),
)}

#: smoothed-variant families: name -> (forward kernels it replaces, file in kernels/smooth/)
REGULARISE: dict[str, tuple[tuple[str, ...], str]] = {
    "kpp": (("ocean_kpp_mixing",), "ocean_kpp.cu"),
    # the limiter copy holds both tracer kernels; its vertical kernel is the forecast's unchanged
    "limiter": (("ocean_tracer_adv_horiz", "ocean_tracer_vert_mix"), "ocean_tracer_adv_diff.cu"),
    "ice_ramps": (("seaice_thermo_multilayer",), "seaice_thermo_multilayer.cu"),
}


def resolve(values: dict | None) -> dict[str, float]:
    """Every parameter's value: the defaults updated by ``values`` (names checked)."""
    out = {n: p.default for n, p in PARAMETERS.items()}
    for k, v in (values or {}).items():
        if k not in PARAMETERS:
            raise ValueError(f"unknown model parameter {k!r}; known: {', '.join(sorted(PARAMETERS))}")
        v = float(v)
        if not v > 0.0:
            raise ValueError(f"model parameter {k} must be positive, got {v!r}")
        out[k] = v
    return out


def tuned_values() -> dict[str, float]:
    """The later source revision's values for every parameter (see the module notes)."""
    return {n: p.tuned for n, p in PARAMETERS.items()}


def defines(values: dict[str, float]) -> list[str]:
    """NVRTC ``-D`` options for the parameters that differ from their defaults (sorted)."""
    opts = []
    for n in sorted(values):
        p = PARAMETERS[n]
        v = float(values[n])
        if v != p.default:
            opts.append(f"-D{p.macro}={v!r}")
    return opts


#: smoothed families refused for the derivative alone (they stay available with smooth_forward)
DERIVATIVE_ALONE_REFUSED = {
    "kpp": ("the smoothed KPP's derivative at the forecast's inputs is not the forecast's: its "
            "boundary-layer depth differs by up to 100 % there, and on the idealized 5-degree grid "
            "after 30 days the gradient it gives was off by factors of 0.6 to 3,755 over one step and "
            "changed sign over six; on the real 1-degree grid, 0.003 to 3.0 over one step. Use it only with "
            "smooth_forward=True (--smooth-forward), where forward and derivative are one model."),
}


def check_combination(regularise, smooth_forward: bool) -> None:
    """Refuse, by name, a smoothed family whose derivative alone misleads (see above)."""
    if smooth_forward:
        return
    for n in check_regularise(regularise):
        if n in DERIVATIVE_ALONE_REFUSED:
            raise ValueError(f"regularise={n!r} without smooth_forward is refused: {DERIVATIVE_ALONE_REFUSED[n]}")


def check_regularise(names) -> tuple[str, ...]:
    out = []
    for n in names or ():
        n = str(n).strip().replace("-", "_")
        if not n:
            continue
        if n not in REGULARISE:
            raise ValueError(f"unknown smoothed variant {n!r}; known: {', '.join(REGULARISE)}")
        if n not in out:
            out.append(n)
    return tuple(sorted(out))


def variant_kernels(names) -> set[str]:
    """Forward kernel names whose smoothed copy the named families select."""
    ks: set[str] = set()
    for n in check_regularise(names):
        ks.update(REGULARISE[n][0])
    return ks
