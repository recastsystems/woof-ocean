# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The coupling interface: an atmosphere model drives the ocean and sea ice through it.

Experimental, and stable from interface version 1: the names, units, signs and the
conservation statement below do not change without a new :data:`INTERFACE_VERSION`.

The atmosphere describes its cells once (centres and areas, any mesh: a latitude-longitude
grid, a Voronoi mesh), then each coupling step it

1. reads :meth:`OceanCoupler.surface` (the surface the air sees, on its own cells),
2. hands :meth:`OceanCoupler.step` its near-surface air and downward fluxes on its own cells
   (``imports``), and optionally its own open-water fluxes (``open_water``),
3. applies the returned ``exports``: the fluxes the surface really took, on its own cells.

All exchange goes through one conservative remap (:mod:`gpuwm_ocean.remap`): a sampled
overlap of the ocean grid and the atmosphere's cells. Atmosphere to ocean, rows are area
fractions (a constant stays constant); ocean to atmosphere, rows are shared area over the air
cell's wet area, so for every field F

    sum over ocean cells of A_o F_o  ==  sum over air cells of wet_area_m2 * F_air

to rounding in float64 (``tests/test_coupling.py`` checks heat, freshwater and salt). The
atmosphere must weight exports by ``wet_area_m2`` (the area of its cell the ocean grid
covers), not by the whole cell area.

Imports (atmosphere cells, shape ``(n_air,)``, float64):

==============  =========  ==================================================
``T_atm``       K          air temperature at the lowest level
``q_atm``       kg/kg      specific humidity at the lowest level
``u_atm``       m/s        eastward wind at the lowest level
``v_atm``       m/s        northward wind at the lowest level
``p_atm``       Pa         surface pressure
``swdn_atm``    W/m2       downward shortwave at the surface
``lwdn_atm``    W/m2       downward longwave at the surface
``precip_atm``  kg/m2/s    precipitation (snow where the air is below freezing)
==============  =========  ==================================================

Optional ``open_water`` (atmosphere cells, per unit area of open water; positive into the
ocean unless named ``_up``): ``tau_x``, ``tau_y`` (N/m2), ``q_sw_net``, ``q_ns_net`` (W/m2; the
non-solar part includes net longwave, sensible and latent heat), ``fw_net`` (kg/m2/s,
precipitation minus evaporation), ``sh_up``, ``lh_up`` (W/m2, upward; used only in the
composite exports). Without it the package's bulk formula (Large and Yeager) computes the
open-water fluxes from the imports. Over ice, the ice model always computes its own surface
energy balance from the imports.

Exports (atmosphere cells; means over the cell's wet area):

=================  =======  ===============================================
``T_sfc``          K        surface temperature (open water and ice by fraction)
``albedo``         1        surface albedo (open water and ice by fraction)
``sh_up``          W/m2     sensible heat to the air
``lh_up``          W/m2     latent heat to the air
``tau_x``          N/m2     stress the ocean took (open water and under ice)
``tau_y``          N/m2
``q_heat_ocean``   W/m2     net heat into the ocean (solar + non-solar + ice)
``fw_ocean``       kg/m2/s  freshwater into the ocean (incl. melt and freezing)
``salt_ocean``     psu m/s  salt flux into the ocean (brine)
``sst``            K        sea surface temperature
``ice_frac``       1        sea-ice concentration
``wet_area_m2``    m2       the area each air cell shares with the ocean grid
=================  =======  ===============================================

Derivatives (experimental): ``step(..., record=rec)`` with ``rec = coupler.recording()``, or
``run(state, forcing, steps, record=True)``, records coupled steps; :meth:`OceanCoupler.tangent`,
:meth:`OceanCoupler.adjoint` and :meth:`OceanCoupler.adjoint_checkpointed` differentiate them
with respect to the starting state and every step's imports and open-water fluxes, and return
the import gradients by name per step and by the caller's own array (docs/coupling.md).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import grid as G
from . import remap as R
from .model import AIR_REMAPPED, map_state, seed_arr, state_arrays
from .runtime import Recording

INTERFACE_VERSION = 1
#: Additions inside interface version 1 that change no existing name, unit or sign.
#: 1: :meth:`OceanCoupler.fields` (the ocean and ice on the air cells, ice thickness among
#: them), :func:`flat_state` and :func:`state_from_flat` (a state as named arrays, for a host
#: model's checkpoint and restart).
INTERFACE_REVISION = 2
IMPORTS = AIR_REMAPPED
OPEN_WATER = ("tau_x", "tau_y", "q_sw_net", "q_ns_net", "fw_net", "sh_up", "lh_up")
EXPORTS = ("T_sfc", "albedo", "sh_up", "lh_up", "tau_x", "tau_y", "q_heat_ocean", "fw_ocean",
           "salt_ocean", "sst", "ice_frac", "wet_area_m2")
_OPEN_WATER_TO_BULK = {"tau_x": "tau_x_ao", "tau_y": "tau_y_ao", "q_sw_net": "q_sw_ocn",
                       "q_ns_net": "q_ns_ocn", "fw_net": "fw_ocn", "sh_up": "sh_up", "lh_up": "lh_up"}
#: Optional over-ice atmosphere-tile fluxes (interface revision 2, per unit area of ice):
#: net downward surface flux q_sfc_net at reference skin tsfc_ref, positive sensitivity
#: dq_dt = -dQ/dT, upward sublimation, downward rain and snow onto ice, sensible and latent
#: heat upward, ice albedo, and optional wind stress (tau_x, tau_y).
OVER_ICE = ("q_sfc_net", "dq_dt", "tsfc_ref", "sublim", "rain", "snow", "sh_up", "lh_up", "albedo")
OVER_ICE_OPTIONAL = ("tau_x", "tau_y")
_OVER_ICE_TO_ICE = {
    "q_sfc_net": "q_sfc_ice_in", "dq_dt": "dq_dt_ice_in", "tsfc_ref": "tsfc_ref_in",
    "sublim": "sublim_ice_in", "rain": "rain_ice_in", "snow": "snow_ice_in",
    "sh_up": "sh_ice_in", "lh_up": "lh_ice_in", "albedo": "alb_ice_in",
    "tau_x": "tau_x_ai", "tau_y": "tau_y_ai",
}


class CoupledRecording(Recording):
    """The operations of one or more recorded coupled steps (a :class:`Recording`), and for
    each step (``steps[i]``) what it read and made: ``start`` and ``end`` (states),
    ``imports`` and ``open_water`` (the arrays the operations read, by name, on the air
    cells), ``callers`` (the arrays the caller passed, by name) and ``exports``.

    The steps of one recording form one run: each step starts from the previous step's end.
    """

    def __init__(self):
        super().__init__()
        self.steps: list[dict] = []

    @property
    def start(self) -> dict:
        return self.steps[0]["start"]

    @property
    def end(self) -> dict:
        return self.steps[-1]["end"]


class CoupledGradient:
    """Gradients from :meth:`OceanCoupler.adjoint` and :meth:`OceanCoupler.adjoint_checkpointed`.

    ``start`` has the state layout; ``imports``, ``open_water`` and ``over_ice`` are one dict per
    step (name -> gradient on the air cells); :meth:`of` looks up the gradient with respect to an
    array the caller passed in, in its own shape.
    """

    def __init__(self, start, imports, open_water, callers, over_ice=None):
        self.start, self.imports, self.open_water = start, imports, open_water
        self.over_ice = [{} for _ in imports] if over_ice is None else over_ice
        self._callers = callers  # per step: {"imports"|"open_water"|"over_ice": {name: caller's array}}

    def of(self, array):
        """The gradient with respect to an array the caller passed as an import, open-water or
        over-ice field: summed over every step and name it was passed as, in its own shape (a NumPy
        array if a NumPy array was passed). KeyError if it was never passed."""
        total, found = None, False
        for i, c in enumerate(self._callers):
            for kind, grads in (("imports", self.imports[i]), ("open_water", self.open_water[i]),
                                ("over_ice", self.over_ice[i])):
                for name, a in c.get(kind, {}).items():
                    if a is array:
                        found = True
                        total = grads[name].copy() if total is None else total + grads[name]
        if not found:
            raise KeyError("that array was not passed to a recorded step")
        out = total.reshape(np.shape(array))
        return out.get() if isinstance(array, np.ndarray) else out


class CoupledTangent:
    """Tangents from :meth:`OceanCoupler.tangent`: ``end`` (state layout) and ``exports``
    (one dict per step, export name -> tangent on the air cells)."""

    def __init__(self, end, exports):
        self.end, self.exports = end, exports


def _forcing_at(forcing, i, state):
    f = forcing(i, state) if callable(forcing) else forcing[i]
    if isinstance(f, tuple):
        if len(f) == 3:
            imports, open_water, over_ice = f
        else:
            imports, open_water = f
            over_ice = None
    else:
        imports, open_water, over_ice = f, None, None
    return imports, open_water, over_ice


def _per_step(x, n, what):
    """A per-step argument as a list of n dicts or None (from a list, or a dict by step)."""
    if x is None:
        return [None] * n
    if isinstance(x, dict) and all(isinstance(k, int) for k in x):
        bad = [k for k in x if not 0 <= k < n]
        if bad:
            raise ValueError(f"{what}: steps {bad} are not in the recording's {n} steps")
        return [x.get(i) for i in range(n)]
    x = list(x)
    if len(x) != n:
        raise ValueError(f"{what}: {len(x)} entries for {n} recorded steps")
    return x


def flat_state(state: dict) -> dict:
    """A state as named arrays, ``"<group>/<name>"`` (``"ocean/T"``, ``"ice/ice_conc"``,
    ``"air/T_atm"``, ``"q_frazil"``), in the fixed order of the state. The arrays are the
    state's own (no copy). A host model keeps these in its checkpoint."""
    return {(k if g == "q_frazil" else f"{g}/{k}"): a for g, k, a in state_arrays(state)}


def state_from_flat(model, flat: dict) -> dict:
    """The state :func:`flat_state` gave, from its named arrays (any array module; put on
    the model's card as float64). Every name must be present with the shape of the model's
    own state; a missing or misshapen array raises ValueError naming it."""
    cp = model.cp
    template = model.initial_state()
    missing = [n for n in flat_state(template) if n not in flat]
    if missing:
        raise ValueError(f"state_from_flat: missing {missing[:4]}{' ...' if len(missing) > 4 else ''}")

    def take(g, k, ref):
        name = k if g == "q_frazil" else f"{g}/{k}"
        a = cp.asarray(flat[name], dtype=np.float64)
        if a.shape != ref.shape:
            raise ValueError(f"state_from_flat: {name} has shape {a.shape}, the model's is {ref.shape}")
        return cp.ascontiguousarray(a)

    return map_state(template, take)


def air_cells(lat_deg, lon_deg, area_m2, name: str = "atmosphere") -> dict:
    """An atmosphere's cells from their centres (degrees) and areas (m2), flattened."""
    lat = np.deg2rad(np.asarray(lat_deg, dtype=np.float64).ravel())
    lon = np.deg2rad(np.asarray(lon_deg, dtype=np.float64).ravel()) % (2.0 * np.pi)
    area = np.asarray(area_m2, dtype=np.float64).ravel() / G.R_EARTH ** 2
    if not (lat.shape == lon.shape == area.shape):
        raise ValueError("lat, lon and area must have the same number of cells")
    return {"name": name, "lat": lat, "lon": lon, "area": area}


def latlon_cells(dlat: float, dlon: float | None = None) -> dict:
    """A regular latitude-longitude grid's cells (cell centres, exact spherical areas)."""
    dlon = dlat if dlon is None else dlon
    lat_e = np.arange(-90.0, 90.0 + 1e-9, dlat)
    lon_e = np.arange(0.0, 360.0 + 1e-9, dlon)
    latc, lonc = 0.5 * (lat_e[1:] + lat_e[:-1]), 0.5 * (lon_e[1:] + lon_e[:-1])
    band = np.sin(np.deg2rad(lat_e[1:])) - np.sin(np.deg2rad(lat_e[:-1]))
    area = G.R_EARTH ** 2 * np.deg2rad(dlon) * band[:, None] * np.ones(lonc.size)[None, :]
    la, lo = np.meshgrid(latc, lonc, indexing="ij")
    return air_cells(la, lo, area, name=f"latlon-{dlat:g}x{dlon:g}")


class OceanCoupler:
    """Couples :class:`gpuwm_ocean.model.CoupledOceanIce` to an atmosphere's cells.

    The model's own stand-in atmosphere is not stepped: the caller's atmosphere replaces it.
    Every exchange is an operation like any other, so recorded coupled steps (``record``)
    have a tangent-linear and an adjoint (:meth:`tangent`, :meth:`adjoint`,
    :meth:`adjoint_checkpointed`).
    """

    def __init__(self, model, cells: dict, *, ns: int | None = None, cache_dir=None):
        cp = model.cp
        self.model, self.cells = model, cells
        if cache_dir is None:
            base = getattr(model, "case_dir", None)
            cache_dir = (Path(base) if base is not None else G.default_dir()) / "remap"
        bundle = R.build(model.grid, cells, ns=ns, cache_dir=cache_dir)
        self.audit = bundle.get("audit")
        self.n_air = int(bundle["n_atm"])
        self.a2o = (cp.asarray(bundle["a2o"][0].astype(np.int32)), cp.asarray(bundle["a2o"][1].astype(np.int32)),
                    cp.asarray(bundle["a2o"][2].astype(np.float64)))
        self.o2a = (cp.asarray(bundle["o2a"][0].astype(np.int32)), cp.asarray(bundle["o2a"][1].astype(np.int32)),
                    cp.asarray(bundle["o2a"][2].astype(np.float64)))
        self.wet_area_m2 = cp.asarray(bundle["A_atm_wet"])
        self.ocean_area_m2 = cp.asarray(np.asarray(bundle["A_ocn_wet"]).reshape(model.ny, model.nx))

    # -- remaps ----------------------------------------------------------------------
    def to_ocean(self, x):
        """An air-cell field on the ocean grid (area fractions; constants kept)."""
        m = self.model
        return m._remap(x, self.a2o, m.ny * m.nx, (m.ny, m.nx))

    def to_air(self, x):
        """An ocean-grid field on the air cells (wet-area means; integrals kept)."""
        return self.model._remap(x, self.o2a, self.n_air, (self.n_air,))

    # -- the exchange ------------------------------------------------------------------
    def surface(self, state: dict) -> dict:
        """What the air sees before a step: ``sst`` (K), ``ice_frac``, ``wet_area_m2``."""
        m = self.model
        sst_k = m.rt.lincomb([(1.0, m.rt.level(state["ocean"]["T"])), (273.15, m.geo["mask_t"])])
        return {"sst": self.to_air(sst_k), "ice_frac": self.to_air(state["ice"]["ice_conc"]),
                "wet_area_m2": self.wet_area_m2}

    def step(self, state: dict, imports: dict, open_water: dict | None = None,
             over_ice: dict | None = None, *,
             record: CoupledRecording | None = None) -> tuple[dict, dict]:
        """One step of the ocean and sea ice driven by ``imports`` (see the module notes).

        Returns (new state, exports). The state's ``air`` entry is carried through unchanged.
        ``record``: a :class:`CoupledRecording` (from :meth:`recording`) that this step is
        appended to, for :meth:`tangent` and :meth:`adjoint`; the step must start from the
        recording's last end state. Recording changes no result.
        """
        m = self.model
        missing = [k for k in IMPORTS if k not in imports]
        if missing:
            raise KeyError(f"OceanCoupler.step: imports lack {missing}")
        if open_water is not None:
            missing = [k for k in OPEN_WATER if k not in open_water]
            if missing:
                raise KeyError(f"OceanCoupler.step: open_water lacks {missing}")
        if over_ice is not None:
            missing = [k for k in OVER_ICE if k not in over_ice]
            if missing:
                raise KeyError(f"OceanCoupler.step: over_ice lacks {missing}")
        if record is None:
            return self._step(state, imports, open_water, over_ice, None)
        if not isinstance(record, CoupledRecording):
            raise TypeError("record must be a CoupledRecording (OceanCoupler.recording())")
        if record.steps:
            # a recording is one run: the gradient on its start is only right if the steps chain
            prev = record.steps[-1]["end"]
            if any(a is not b for (_g, _k, a), (_h, _l, b) in zip(state_arrays(state), state_arrays(prev))):
                raise ValueError("record: this step does not start from the recording's last end state")
        if m.rt.recording is not None and m.rt.recording is not record:
            raise RuntimeError("record: another recording is active on this model")
        m.rt.recording = record
        try:
            return self._step(state, imports, open_water, over_ice, record)
        finally:
            m.rt.recording = None

    def _step(self, state, imports, open_water, over_ice, record):
        m = self.model
        # recorded: each import is a copy the recording owns, so the operations read one array
        # per step and name, which the caller cannot change afterwards
        own = record is not None
        imp = {k: self._air_field(imports[k], k, own) for k in IMPORTS}
        air_o = {k: self.to_ocean(imp[k]) for k in IMPORTS}
        ow, owa = None, {}
        if open_water is not None:
            owa = {k: self._air_field(open_water[k], k, own) for k in OPEN_WATER}
            ow = {_OPEN_WATER_TO_BULK[k]: self.to_ocean(owa[k]) for k in OPEN_WATER}
        oi, oia = None, {}
        if over_ice is not None:
            oi_keys = list(OVER_ICE) + [k for k in OVER_ICE_OPTIONAL if k in over_ice]
            oia = {k: self._air_field(over_ice[k], k, own) for k in oi_keys}
            oi = {_OVER_ICE_TO_ICE[k]: self.to_ocean(oia[k]) for k in oi_keys}
        oc_new, ice_new, q_frazil, mg = m.surface_step(state, air_o, ow, oi)
        heat = m.rt.lincomb([(1.0, mg["q_sw_tot"]), (1.0, mg["q_ns_tot"])])
        sst_k = m.rt.lincomb([(1.0, m.rt.level(oc_new["T"])), (273.15, m.geo["mask_t"])])
        ex = {"T_sfc": mg["T_sfc_comp"], "albedo": mg["albedo_comp"], "sh_up": mg["sh_comp"],
              "lh_up": mg["lh_comp"], "tau_x": mg["taux_comp"], "tau_y": mg["tauy_comp"],
              "q_heat_ocean": heat, "fw_ocean": mg["fw_tot"], "salt_ocean": mg["salt_flx"],
              "sst": sst_k, "ice_frac": ice_new["ice_conc"]}
        exports = {k: self.to_air(v) for k, v in ex.items()}
        exports["wet_area_m2"] = self.wet_area_m2
        new = {"ocean": oc_new, "ice": ice_new, "air": state["air"], "q_frazil": q_frazil}
        self.last_ocean_fields = {**ex, "q_sfc_ice": mg["q_sfc_ice"], "ice_conc_thermo": mg["ice_conc_thermo"], "fw_io": mg["fw_io"]}
        if record is not None:
            record.steps.append({
                "start": state, "end": new, "imports": imp, "open_water": owa, "over_ice": oia,
                "exports": exports,
                "callers": {"imports": {k: imports[k] for k in IMPORTS},
                            "open_water": ({k: open_water[k] for k in OPEN_WATER} if open_water is not None else {}),
                            "over_ice": ({k: over_ice[k] for k in oia} if over_ice is not None else {})}})
        return new, exports

    def _air_field(self, x, name, own=False):
        cp = self.model.cp
        a = cp.asarray(x, dtype=np.float64).reshape(-1)
        if a.size != self.n_air:
            raise ValueError(f"{name}: {a.size} values for {self.n_air} air cells")
        return a.copy() if own else cp.ascontiguousarray(a)

    # -- runs and derivatives -------------------------------------------------------------
    @staticmethod
    def recording() -> CoupledRecording:
        """A new, empty recording for :meth:`step`'s ``record``."""
        return CoupledRecording()

    def run(self, state: dict, forcing, steps: int, *, record: bool = False, every=None):
        """``steps`` coupled steps from ``state``. ``forcing`` gives step i's imports: a
        sequence (``forcing[i]``) or a callable ``forcing(i, state)``, each entry ``imports``
        or ``(imports, open_water)``. With ``record`` the steps are kept for the derivatives
        (a :class:`CoupledRecording`, returned second; None otherwise). ``every(i, state,
        exports)`` is called after each step."""
        rec = CoupledRecording() if record else None
        for i in range(steps):
            imports, open_water, over_ice = _forcing_at(forcing, i, state)
            state, ex = self.step(state, imports, open_water, over_ice, record=rec)
            if every is not None:
                every(i + 1, state, ex)
        return state, rec

    def _export_seeds(self, step, seeds):
        if not seeds:
            return []
        bad = [k for k in seeds if k not in EXPORTS or k == "wet_area_m2"]
        if bad:
            raise KeyError(f"export seeds {bad}: not differentiable exports")
        return [(step["exports"][k], self.model.cp.asarray(v, dtype=np.float64).reshape(-1))
                for k, v in seeds.items() if v is not None]

    def adjoint(self, rec: CoupledRecording, seed: dict | None = None, seed_exports=None, *,
                scatter: str = "atomic", mixing: str = "exact", frazil: str = "exact") -> CoupledGradient:
        """Gradient of J = sum(seed * end state) + sum over steps i of sum(seed_exports[i] *
        exports of step i), with respect to the start and to every step's imports and
        open-water fluxes.

        ``seed``: state layout (missing entries zero). ``seed_exports``: one dict per step
        (export name -> seed on the air cells, or None), or a dict {step index: dict}.
        ``mixing``/``frazil``: as in :meth:`CoupledOceanIce.adjoint`.
        """
        m, cp = self.model, self.model.cp
        if not rec.steps:
            raise ValueError("the recording holds no step")
        n = len(rec.steps)
        seeds = [(arr, seed_arr(seed, g, k)) for g, k, arr in state_arrays(rec.end)
                 if seed_arr(seed, g, k) is not None]
        for st, se in zip(rec.steps, _per_step(seed_exports, n, "seed_exports")):
            seeds += self._export_seeds(st, se)
        grads = m.rt.adjoint(rec, seeds, scatter=scatter, mixing=mixing, frazil=frazil)
        get = lambda a: grads.get(id(a), cp.zeros_like(a))  # noqa: E731
        start = map_state(rec.start, lambda g, k, a: get(a))
        imports = [{k: get(a) for k, a in st["imports"].items()} for st in rec.steps]
        open_water = [{k: get(a) for k, a in st["open_water"].items()} for st in rec.steps]
        over_ice = [{k: get(a) for k, a in st.get("over_ice", {}).items()} for st in rec.steps]
        return CoupledGradient(start, imports, open_water, [st["callers"] for st in rec.steps], over_ice)

    def tangent(self, rec: CoupledRecording, direction: dict | None = None, d_imports=None,
                d_open_water=None, d_over_ice=None, *, mixing: str = "exact", frazil: str = "exact") -> CoupledTangent:
        """Tangent-linear response of the end state and of every step's exports to a
        ``direction`` in the start (state layout) and per-step directions in the imports and
        open-water fluxes (one dict per step, or {step index: dict}; name -> direction)."""
        m, cp = self.model, self.model.cp
        if not rec.steps:
            raise ValueError("the recording holds no step")
        n = len(rec.steps)
        tans = [(arr, seed_arr(direction, g, k)) for g, k, arr in state_arrays(rec.start)
                if seed_arr(direction, g, k) is not None]
        for kind, d in (("imports", d_imports), ("open_water", d_open_water), ("over_ice", d_over_ice)):
            for st, dd in zip(rec.steps, _per_step(d, n, "d_" + kind)):
                for k, v in (dd or {}).items():
                    if k not in st.get(kind, {}):
                        raise KeyError(f"d_{kind}: {k!r} was not an input of that step")
                    tans.append((st[kind][k], cp.asarray(v, dtype=np.float64).reshape(-1)))
        t = m.rt.tangent(rec, tans, mixing=mixing, frazil=frazil)
        get = lambda a: t.get(id(a), cp.zeros_like(a))  # noqa: E731
        end = map_state(rec.end, lambda g, k, a: get(a))
        exports = [{k: get(a) for k, a in st["exports"].items() if k != "wet_area_m2"} for st in rec.steps]
        return CoupledTangent(end, exports)

    def adjoint_checkpointed(self, start: dict, forcing, steps: int, *, slots: int, seed_fn=None,
                             seed_exports_fn=None, scatter: str = "atomic", mixing: str = "exact",
                             frazil: str = "exact") -> tuple[CoupledGradient, dict]:
        """:meth:`adjoint` over ``steps`` coupled steps keeping at most ``slots`` stored states
        (``gpuwm.ad.revolve``: fewest forward steps for the slots); each step is recorded and
        reversed on its own. ``forcing``: as in :meth:`run`; asked again for a step, it must
        give the same imports. ``seed_fn(end_state)`` gives the seed on the last state,
        ``seed_exports_fn(i, exports)`` the seeds on step i's exports (or None). With
        ``scatter="deterministic"`` the result equals :meth:`adjoint` of the whole recorded
        run byte for byte. Returns (gradient, stats)."""
        from gpuwm.ad import revolve
        acts = revolve.schedule(steps, slots)
        store: dict[int, dict] = {}
        cur = {"state": self.model.copy_state(start)}
        adj = {"g": None}
        per = {"imports": [None] * steps, "open_water": [None] * steps,
               "over_ice": [None] * steps, "callers": [None] * steps}
        advances = {"n": 0}

        def save(slot, step):
            store[slot] = self.model.copy_state(cur["state"])

        def load(slot, step):
            cur["state"] = self.model.copy_state(store[slot])

        def advance(step):
            imports, open_water, over_ice = _forcing_at(forcing, step, cur["state"])
            cur["state"], _ = self.step(cur["state"], imports, open_water, over_ice)
            advances["n"] += 1

        def reverse(step):
            s0 = cur["state"]
            imports, open_water, over_ice = _forcing_at(forcing, step, s0)
            rec = CoupledRecording()
            s1, ex = self.step(s0, imports, open_water, over_ice, record=rec)
            if adj["g"] is None:
                seed = seed_fn(s1) if seed_fn is not None else None
            else:
                seed = adj["g"]
            se = seed_exports_fn(step, ex) if seed_exports_fn is not None else None
            g = self.adjoint(rec, seed, [se], scatter=scatter, mixing=mixing, frazil=frazil)
            adj["g"] = g.start
            per["imports"][step], per["open_water"][step] = g.imports[0], g.open_water[0]
            per["over_ice"][step] = g.over_ice[0]
            per["callers"][step] = rec.steps[0]["callers"]
            cur["state"] = None

        revolve.run_schedule(acts, save=save, load=load, advance=advance, reverse=reverse)
        g = CoupledGradient(adj["g"], per["imports"], per["open_water"], per["callers"], per["over_ice"])
        return g, {"steps": steps, "slots": slots, "forward_steps": advances["n"],
                   "optimal": revolve.optimal_advances(steps, slots)}

    # -- what a host model shows and keeps (interface revision 1) -------------------------
    def fields(self, state: dict) -> dict:
        """The ocean and ice as the air cells see them (wet-area means), for a host model's
        surface and output: ``sst`` (K), ``ice_frac`` (1), ``ice_thick`` (m, mean thickness of
        the ice where there is ice: the remapped ice volume over the remapped concentration,
        0 where the concentration is below 1e-3), ``ssh`` (m), ``u``, ``v`` (m/s, top level)
        and ``hbl`` (m, boundary-layer depth), plus ``wet_area_m2``. Reads the state only."""
        m, cp = self.model, self.model.cp
        rt = m.rt
        oc, ice = state["ocean"], state["ice"]
        conc = self.to_air(ice["ice_conc"])
        vol = self.to_air(ice["ice_vol"])
        thick = cp.where(conc > 1.0e-3, vol / cp.maximum(conc, 1.0e-3), 0.0)
        sst_k = rt.lincomb([(1.0, rt.level(oc["T"])), (273.15, m.geo["mask_t"])])
        return {"sst": self.to_air(sst_k), "ice_frac": conc, "ice_thick": thick,
                "ssh": self.to_air(oc["eta"]), "u": self.to_air(rt.level(oc["u"])),
                "v": self.to_air(rt.level(oc["v"])), "hbl": self.to_air(oc["hbl"]),
                "wet_area_m2": self.wet_area_m2}

    def ice_surface_fields(self, state: dict) -> dict:
        """Ice-tile surface state on the air cells (interface revision 2): ice skin temperature
        ``tsfc_ice`` (K, ice-fraction weighted mean where ice exists, else 273.15 K), mean snow
        depth ``snow_depth`` (m over ice), and 4-layer ice temperatures ``T_ice_k`` (K, shape
        ``(n_ice, n_air)``)."""
        m, cp = self.model, self.model.cp
        ice = state["ice"]
        conc = self.to_air(ice["ice_conc"])
        has = conc > 1.0e-3
        safe = cp.maximum(conc, 1.0e-3)
        tsfc_w = self.to_air(ice["ice_conc"] * ice["tsfc"])
        tsfc = cp.where(has, tsfc_w / safe, 273.15)
        snow_vol = self.to_air(ice["snow_vol"])
        snow_d = cp.where(has, cp.maximum(snow_vol, 0.0) / safe, 0.0)
        n_ice = int(ice["T_ice"].shape[0])
        t_layers = cp.stack([
            cp.where(has, self.to_air(ice["ice_conc"] * (ice["T_ice"][k] + 273.15)) / safe, 271.35)
            for k in range(n_ice)
        ], axis=0)
        return {"tsfc_ice": tsfc, "snow_depth": snow_d, "T_ice_k": t_layers}

    # -- budgets ---------------------------------------------------------------------------
    def integral_ocean(self, f) -> float:
        """Area integral of an ocean-grid field over the wet ocean (A_o from the remap)."""
        cp = self.model.cp
        return float(cp.sum(self.ocean_area_m2 * f * self.model.geo["mask_t"]))

    def integral_air(self, f) -> float:
        """Area integral of an air-cell field over the wet part of the air cells."""
        cp = self.model.cp
        return float(cp.sum(self.wet_area_m2 * f))
