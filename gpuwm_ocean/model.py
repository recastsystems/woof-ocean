# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The coupled ocean, sea-ice and air-slab model, its adjoint and its tangent-linear.

One step (``dt``, default 1,800 s on the idealized grids, 900 s on real ones, or the largest
offered step under the grid's step limit where 900 s is over it: 600 s at 0.25 degree; a ``dt``
over the limit is refused by name, see :func:`step_limit`):

1. the slab's air temperature, humidity, wind, pressure, radiation and precipitation are
   remapped to the ocean grid;
2. bulk air-sea and air-ice fluxes (Large and Yeager);
3. the ice-ocean merge, once before the ice step for the basal heat flux;
4. sea ice: ``n_evp`` elastic-viscous-plastic subcycles (stress, then momentum; the ice-ocean
   stress is their mean), transport with the area cap, then thermodynamics;
5. the merge again with the new ice, giving the ocean's surface forcing and the composite
   surface fields for the air;
6. ocean (river runoff, when on, joins the surface freshwater flux: experimental, off by
   default, :mod:`gpuwm_ocean.rivers`): equation of state, KPP mixing, baroclinic momentum, ``n_bt_sub`` barotropic
   substeps, reconciliation, horizontal then vertical tracer transport (frazil formed here
   feeds the ice next step);
7. the composite surface fields are remapped to the slab, which takes one step.

State: ``{"ocean": {T, S, u, v, eta, ubt, vbt, hbl}, "ice": {ice_conc, ice_vol, snow_vol,
tsfc, T_ice, u_ice, v_ice, sig11, sig22, sig12}, "air": {T_atm, q_atm, u_atm, v_atm, p_atm,
swdn_atm, lwdn_atm, precip_atm}, "q_frazil": ...}``. ``hbl`` is diagnosed each step (its input
value is not used). Everything is float64.

The air (``air=``):

- ``"analysed"``, the default of a real case built with its air table (``air.npz``, see
  :mod:`gpuwm_ocean.data.air`): the near-surface air of NOAA GFS every 6 hours, prescribed (the
  ocean does not change it), read at the model's clock (:meth:`CoupledOceanIce.set_time`;
  :meth:`CoupledOceanIce.run` advances it);
- ``"standin"``: the single-level air slab relaxed to fixed targets (the start day's air on a real
  case), the only air of the idealized grids and the air the derivative tools (adjoint-test,
  sensitivity) run; ``p_atm``, ``swdn_atm``, ``lwdn_atm``, ``precip_atm`` are held fixed through
  a run.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from . import grid as G
from . import mesh as M
from . import remap as R
from .runtime import Recording, Runtime

#: unit change from the bulk formula's air-ice transfer coefficient (W m-2 K-1) to m s-1
CH_ICE_SCALE = 1.0 / (1.225 * 1004.5)
AIR_REMAPPED = ("T_atm", "q_atm", "u_atm", "v_atm", "p_atm", "swdn_atm", "lwdn_atm", "precip_atm")
SURFACE_PAIRS = (("T_sfc_atm", "T_sfc_comp"), ("albedo_atm", "albedo_comp"), ("sh_atm", "sh_comp"),
                 ("lh_atm", "lh_comp"), ("taux_atm", "taux_comp"), ("tauy_atm", "tauy_comp"))
OCEAN_KEYS = ("T", "S", "u", "v", "eta", "ubt", "vbt", "hbl")
ICE_KEYS = ("ice_conc", "ice_vol", "snow_vol", "tsfc", "T_ice", "u_ice", "v_ice", "sig11", "sig22", "sig12")
AIR_KEYS = ("T_atm", "q_atm", "u_atm", "v_atm", "p_atm", "swdn_atm", "lwdn_atm", "precip_atm")
AIR_PROGNOSTIC = ("T_atm", "q_atm", "u_atm", "v_atm")


#: the largest current the step limit allows for (m/s): the 0.25 degree real case reached 2.7 m/s
#: on its narrowest rows before a 1,800 s step blew up there
STEP_LIMIT_CURRENT = 2.5
#: steps offered when a default must come down (each divides an hour)
STEPS_THAT_FIT = (900.0, 600.0, 450.0, 400.0, 360.0, 300.0, 240.0, 225.0, 200.0, 180.0, 150.0, 120.0,
                  100.0, 90.0, 75.0, 60.0, 50.0, 45.0, 40.0, 36.0, 30.0)


def narrowest_wet_cell(grid: dict) -> float:
    """The narrowest wet cell side of a grid (m)."""
    ny, nx = int(grid["ny"]), int(grid["nx"])
    wet = grid["mask_t"] > 0.5
    dx = np.broadcast_to(np.asarray(grid["dx_t"])[:, None], (ny, nx))[wet]
    dy = np.broadcast_to(np.asarray(grid["dy_t"])[:, None], (ny, nx))[wet]
    return float(min(dx.min(), dy.min()))


def filter_width(grid: dict, dt: float, polar_filter_dx_m: float | None = None) -> float:
    """The width (m) the high-latitude polar filter smooths narrow rows to at step ``dt``, or 0
    when it does not act (no wet row narrower than it, or ``polar_filter_dx_m = 0``)."""
    dx_req = min(2.5 * float(dt) / 0.45, 12000.0) if polar_filter_dx_m is None else float(polar_filter_dx_m)
    return dx_req if dx_req > 0.0 and narrowest_wet_cell(grid) < dx_req else 0.0


def step_limit(grid: dict, dt: float | None = None, polar_filter_dx_m: float | None = None) -> float:
    """The grid's step limit (s): a Courant number of 0.5 for a ``STEP_LIMIT_CURRENT`` current
    across the narrowest wet cell, or across the polar filter's width where the filter acts at
    step ``dt``."""
    dx = narrowest_wet_cell(grid)
    if dt is not None:
        dx = max(dx, filter_width(grid, dt, polar_filter_dx_m))
    return 0.5 * dx / STEP_LIMIT_CURRENT


def step_that_fits(limit: float) -> float:
    """The largest of :data:`STEPS_THAT_FIT` at or under ``limit``."""
    for s in STEPS_THAT_FIT:
        if s <= limit:
            return s
    raise ValueError(f"no offered step fits a step limit of {limit:.1f} s")


def check_step(dt: float, grid: dict, polar_filter_dx_m: float | None = None) -> float:
    """``dt`` (s), or a ValueError naming the grid's step limit and the step that fits."""
    dt, limit = float(dt), step_limit(grid, dt, polar_filter_dx_m)
    if dt > limit:
        raise ValueError(
            f"dt = {dt:g} s is over this ocean grid's step limit of {limit:.0f} s (a Courant number of 0.5 "
            f"for a {STEP_LIMIT_CURRENT:g} m/s current across its narrowest wet cell, "
            f"{narrowest_wet_cell(grid):.0f} m); dt = {step_that_fits(limit):g} s fits")
    return dt


def state_arrays(state: dict):
    """(group, name, array) for every array of a state, in a fixed order."""
    for g, keys in (("ocean", OCEAN_KEYS), ("ice", ICE_KEYS), ("air", AIR_KEYS)):
        for k in keys:
            yield g, k, state[g][k]
    yield "q_frazil", "q_frazil", state["q_frazil"]


class CoupledOceanIce:
    """An experimental differentiable ocean and sea-ice model driven by a stand-in atmosphere
    (a single-level air slab relaxed to fixed target fields; not an atmosphere model).

    Build with :meth:`idealized` or :meth:`real`.
    """

    def __init__(self, grid: dict, mesh: dict, remap: dict, *, dt: float = 1800.0,
                 n_bt_sub: int = 12, n_evp: int = 20, n_ice: int = 4, Ah: float = 5000.0,
                 kappa_h: float = 500.0, cd_bot: float = 2.5e-3, u_tide: float = 0.05,
                 r_bt: float = 1.0e-5, strict: bool = False, air_targets: dict | None = None,
                 params: dict | None = None, regularise=(), smooth_forward: bool = False,
                 polar_filter_dx_m: float | None = None, runoff=None, runoff_date=None,
                 fast: bool | None = None, air_table=None):
        """``params``: named model parameters (:data:`gpuwm_ocean.params.PARAMETERS`; every
        default is the released value). ``regularise``: smoothed-variant families whose
        derivative the tangent-linear and adjoint use (forecast untouched);
        ``smooth_forward=True`` also runs them in the forecast (the forecast changes).
        ``runoff``: river runoff (:mod:`gpuwm_ocean.rivers`), off by default (None): a river
        table's name (``"dai2017"``) or path, or a case's ``runoff.npz``; ``runoff_date`` the
        date its monthly values are taken at (:meth:`set_date` moves it; default 15 January).
        ``fast``: whether unrecorded runs take the fast forward path
        (:mod:`gpuwm_ocean.fast_forward`). None (the default): the ``GPUWM_OCEAN_FAST``
        environment switch when it is set, else the fast path, unless ``strict`` or
        ``smooth_forward`` select the reference kernels; False: the reference kernels, the
        forward of 0.1.0; True with ``strict`` or ``smooth_forward``: refused by name.
        ``air_table``: an air table (``air.npz`` path) for the analysed air; None: the stand-in
        slab (:meth:`real` chooses for a real case). The other options are experimental opt-ins;
        see docs/options.md."""
        from . import fast_forward as F
        # refused before any card work
        self.fast = F.requested(fast, strict=strict, smooth=bool(smooth_forward and regularise))
        self.dt = check_step(dt, grid, polar_filter_dx_m)
        self.dt_limit = step_limit(grid, self.dt, polar_filter_dx_m)
        self.runoff_monthly, self.runoff_table = _runoff_fields(grid, runoff)
        import cupy as cp
        from . import params as P
        self.cp = cp
        self.grid, self.mesh = grid, mesh
        self.ny, self.nx, self.nz = int(grid["ny"]), int(grid["nx"]), int(grid["nz"])
        self.n_ice = int(n_ice)
        self.dt = float(dt)
        self.n_evp = int(n_evp)
        self.Ah, self.kappa_h, self.cd_bot, self.u_tide, self.r_bt = map(float, (Ah, kappa_h, cd_bot, u_tide, r_bt))
        # barotropic substeps: at least the gravity-wave limit (Courant number 0.65)
        wet = grid["mask_t"] > 0.5
        dx = np.broadcast_to(np.asarray(grid["dx_t"])[:, None], (self.ny, self.nx))[wet]
        dy = np.broadcast_to(np.asarray(grid["dy_t"])[:, None], (self.ny, self.nx))[wet]
        c = np.sqrt(G.GRAVITY * np.maximum(grid["H"][wet], 1.0))
        n_cfl = int(np.ceil(self.dt * float(np.max(c * np.sqrt(dx ** -2.0 + dy ** -2.0))) / 0.65))
        self.n_bt_sub = max(int(n_bt_sub), n_cfl, 1)
        # High-latitude zonal polar filter + horizontal advection subcycling:
        # Activates only when narrow high-latitude cells have dx_t < dx_req = 2.5 * dt / 0.45
        # (e.g. 0.25 deg at dt = 1,800 s, dx_min = 3.9 km < 10.0 km); 0 passes on 1 deg / 5 deg (0 B unchanged).
        dx_min_wet = float(np.min(dx)) if dx.size else 1.0e9
        dx_req = min(2.5 * self.dt / 0.45, 12000.0) if polar_filter_dx_m is None else float(polar_filter_dx_m)
        dx_t_arr = np.asarray(grid["dx_t"], dtype=np.float64)
        if dx_req > 0.0 and dx_min_wet < dx_req:
            ratio = np.clip(dx_t_arr / dx_req, 0.0, 1.0)
            alpha_row = np.where(dx_t_arr < dx_req, 0.22 * (1.0 - ratio * ratio), 0.0)
            self.polar_filter_passes = int(min(8, max(2, np.ceil((dx_req / max(dx_min_wet, 1.0)) ** 1.5))))
            self.n_adv_sub = 1
            self.polar_filter_dx_m = float(dx_req)
            self.dx_eff_min_m = float(max(dx_min_wet, dx_req))
        else:
            alpha_row = np.zeros(self.ny, dtype=np.float64)
            self.polar_filter_passes = 0
            self.n_adv_sub = 1
            self.polar_filter_dx_m = 0.0
            self.dx_eff_min_m = dx_min_wet
        self.alpha_row_host = alpha_row
        self.params = P.resolve(params)
        self.rt = Runtime(self.nz, strict=strict, defines=P.defines(self.params), regularise=regularise,
                          smooth_forward=smooth_forward)

        f64 = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=np.float64))  # noqa: E731
        self.geo = {k: f64(grid[k]) for k in ("H", "dz_frac", "dx_t", "dy_t", "dx_v", "area_t", "f_cor",
                                                "mask_t", "mask_u", "mask_v")}
        # the open share of each face's width (sub-grid straits; a grid without it is all 1)
        for k in ("face_u", "face_v"):
            self.geo[k] = f64(grid[k] if k in grid else np.ones((self.ny, self.nx)))
        # and on each level: a narrowed face's section is open only as deep as its water goes (the
        # Bosporus face at 1 degree spans 265 m of terrain-following levels, the strait 35 m), so
        # the water below its sill neither moves through it nor drives its current
        for k in ("u", "v"):
            self.geo["face_z_" + k] = f64(G.face_levels(grid, k))
        # a narrowed face's losses (1/m): the Borda-Carnot head (1 - share)^2 / 2 over the face's
        # length, and the friction along the strait at its own depth, cd_bot x (the strait's share
        # of the face's length / its section's mean depth: strait_kf_u, strait_kf_v from the grid)
        dx_u = np.broadcast_to(np.asarray(grid["dx_t"], dtype=np.float64)[:, None], (self.ny, self.nx))
        dyt = np.asarray(grid["dy_t"], dtype=np.float64)
        dy_v = np.broadcast_to((0.5 * (dyt + np.concatenate([dyt[1:], dyt[-1:]])))[:, None], (self.ny, self.nx))
        for k, dl in (("u", dx_u), ("v", dy_v)):
            share = np.asarray(grid.get("face_" + k, np.ones((self.ny, self.nx))), dtype=np.float64)
            kf = np.asarray(grid.get("strait_kf_" + k, np.zeros((self.ny, self.nx))), dtype=np.float64)
            self.geo["strait_k_" + k] = f64((1.0 - share) ** 2 / (2.0 * dl) + self.cd_bot * kf)
        self.geo["alpha_row"] = f64(self.alpha_row_host)
        self.remap_info = {k: remap[k] for k in ("n_atm", "ny", "nx", "ns")}
        self.remap_audit = remap.get("audit")
        self.a2o = tuple(cp.asarray(x) for x in remap["a2o"])
        self.o2a = tuple(cp.asarray(x) for x in remap["o2a"])
        self.a2o = (self.a2o[0].astype(np.int32), self.a2o[1].astype(np.int32), self.a2o[2].astype(np.float64))
        self.o2a = (self.o2a[0].astype(np.int32), self.o2a[1].astype(np.int32), self.o2a[2].astype(np.float64))
        self.n_atm = int(remap["n_atm"])
        area_m2 = np.asarray(mesh["area"]) * G.R_EARTH ** 2
        self.wet_frac = f64(np.clip(np.asarray(remap["A_atm_wet"]) / np.maximum(area_m2, 1.0), 0.0, 1.0))
        self.cells_on_cell = cp.asarray(np.ascontiguousarray(mesh["cells_on_cell"], dtype=np.int32))
        self.n_edges_on_cell = cp.asarray(np.ascontiguousarray(mesh["n_edges_on_cell"], dtype=np.int32))
        self.max_edges = int(mesh["cells_on_cell"].shape[1])
        lat, lon = np.asarray(mesh["lat"]), np.asarray(mesh["lon"])
        if air_targets is None:
            lat_deg = np.rad2deg(lat)
            air_targets = {
                "T": 299.0 - 44.0 * np.sin(lat) ** 2,
                "q": 0.016 * np.cos(lat) ** 2.2 + 0.0008,
                "u": -6.0 * np.cos(np.deg2rad(3.0 * lat_deg)) * np.exp(-((lat_deg / 65.0) ** 4)),
                "v": -1.5 * np.sin(np.deg2rad(2.0 * lat_deg)) * np.cos(2.0 * lon),
            }
        self.air_targets = {k: f64(v) for k, v in air_targets.items()}
        self.zero2d = cp.zeros((self.ny, self.nx), dtype=np.float64)
        self.runoff_on = self.runoff_monthly is not None
        self.runoff_date = None
        if self.runoff_on:
            self.set_date(runoff_date or "2026-01-15")
        # the air: analysed (a table read at the model's clock) or the stand-in slab
        self.time_s = 0.0
        self.air_table = None
        self.air_mode = "standin"
        if air_table is not None:
            from .data.air import AirTable
            tab = AirTable(cp, air_table)
            if any(tab.fields[k].shape[1] != self.n_atm for k in tab.fields):
                raise ValueError(f"{air_table}: an air table for {tab.fields['T_atm'].shape[1]} cells; "
                                 f"this model's air mesh has {self.n_atm}")
            self.air_table, self.air_mode = tab, "analysed"

    def set_time(self, seconds: float) -> None:
        """Set the model's clock (s from the case's start): the time the analysed air is read at
        by the next :meth:`run` (which advances it). A run continued in a new process sets it to
        the time its state is from. Nothing to do with the stand-in air (it has no clock)."""
        t = float(seconds)
        if self.air_table is not None:
            self.air_table.where(t)      # refused by name outside the table
        self.time_s = t

    def set_date(self, when) -> None:
        """Take the river runoff at ``when`` (a date, datetime or ISO text): each month's value
        holds at mid-month, linear in time between them. Nothing to do with runoff off."""
        if not self.runoff_on:
            return
        from . import rivers
        field = rivers.at_date(self.runoff_monthly, when) * np.asarray(self.grid["mask_t"])
        self.runoff_date = str(when)
        self.runoff_field = self.cp.asarray(np.ascontiguousarray(field, dtype=np.float64))

    # -- construction ------------------------------------------------------------
    @classmethod
    def idealized(cls, name: str = "idealized-5deg", *, data_dir=None, atm_mesh=None, **kw):
        ny, nx, nz, level = G.GRIDS[name]
        grid = G.idealized(ny, nx, nz)
        mesh = M.from_mpas_file(atm_mesh) if atm_mesh else M.icosahedral(level)
        cache = Path(data_dir or G.default_dir()) / "remap"
        model = cls(grid, mesh, R.build(grid, mesh, cache_dir=cache), **kw)
        model.grid_name = name
        return model

    @classmethod
    def real(cls, case_dir, *, atm_mesh=None, air: str | None = None, **kw):
        """A real-Earth case written by ``gpuwm-ocean init`` (``grid.bin``, ``start.npz``).

        ``air``: ``"analysed"`` (the case's air table, ``air.npz``), ``"standin"`` (the slab
        relaxed to the start day's air), or None (the default): analysed when the case has its
        air table, else the stand-in."""
        case_dir = Path(case_dir)
        if air not in (None, "analysed", "standin"):
            raise ValueError(f"air must be 'analysed' or 'standin', got {air!r}")
        table = case_dir / "air.npz"
        if air == "analysed" and not table.exists():
            raise ValueError(f"{case_dir} has no analysed air (air.npz): build it with gpuwm-ocean init --days N")
        if air != "standin" and table.exists():
            kw["air_table"] = table
        grid = G.load_real(case_dir / "grid.bin")
        G.refuse_res(180.0 / int(grid["ny"]))     # a case built before the refusal is refused too
        meta = np.load(case_dir / "start.npz")
        level = int(meta["mesh_level"]) if "mesh_level" in meta else 5
        mesh = M.from_mpas_file(atm_mesh) if atm_mesh else M.icosahedral(level)
        # 900 s where it fits the grid's step limit (1 and 0.5 degree), else the largest offered
        # step that does (600 s on the 0.25 degree cases init builds)
        kw.setdefault("dt", step_that_fits(min(900.0, step_limit(grid))))
        check_step(kw["dt"], grid, kw.get("polar_filter_dx_m"))  # before the remapping weights are built
        kw.setdefault("n_evp", 30)
        kw.setdefault("Ah", 400.0)
        kw.setdefault("kappa_h", 120.0)
        # river runoff: as the case was built (``init --runoff``: its runoff.npz), unless named here
        # (a table's name or path; False or "off" for none)
        if kw.get("runoff", "case") == "case":
            kw["runoff"] = case_dir / "runoff.npz" if (case_dir / "runoff.npz").exists() else None
        if kw.get("runoff") is not None and kw.get("runoff_date") is None and (case_dir / "case.json").exists():
            import json
            kw["runoff_date"] = json.loads((case_dir / "case.json").read_text()).get("date")
        # an ocean-only case (``init --ocean-only``, for a host atmosphere) has no air slab: the
        # slab's analytic stand-in targets are kept for the state's shape; the host's imports
        # drive the ocean through the coupling interface
        targets = ({"T": meta["air_T_atm"], "q": meta["air_q_atm"], "u": meta["air_u_atm"], "v": meta["air_v_atm"]}
                   if "air_T_atm" in meta.files else None)
        model = cls(grid, mesh, R.build(grid, mesh, cache_dir=case_dir / "remap"), air_targets=targets, **kw)
        model.case_dir = case_dir
        model.grid_name = None
        return model

    def config(self) -> dict:
        from . import params as P
        changed = {k: v for k, v in self.params.items() if v != P.PARAMETERS[k].default}
        return {"grid": G.describe(self.grid), "air_mesh": self.mesh["name"], "air_cells": self.n_atm,
                "air": _air_name(self), "air_table": _air_table_summary(self),
                "dt_s": self.dt, "n_bt_sub": self.n_bt_sub, "n_adv_sub": self.n_adv_sub, "polar_filter_passes": self.polar_filter_passes, "polar_filter_dx_m": self.polar_filter_dx_m, "dx_eff_min_m": self.dx_eff_min_m, "n_evp": self.n_evp, "n_ice_layers": self.n_ice,
                "Ah": self.Ah, "kappa_h": self.kappa_h, "precision": "float64",
                "numerics": "strict" if self.rt.strict else "default",
                "params": self.params, "params_changed": changed,
                "regularise": list(self.rt.regularise), "smooth_forward": self.rt.smooth_forward,
                "runoff": ({"table": self.runoff_table, "date": self.runoff_date,
                            "m3_s": float(np.sum(self.runoff_field.get() * np.asarray(self.grid["area_t"])))}
                           if self.runoff_on else None),
                # the forward an unrecorded run takes (recorded runs always take the reference kernels)
                "forward": _forward_name(self)}

    # -- states ------------------------------------------------------------------
    def initial_state(self, day_of_year: float = 15.0) -> dict:
        """The analytic start of the idealized grids (or the case start for a real model)."""
        cp = self.cp
        if getattr(self, "case_dir", None) is not None:
            d = np.load(Path(self.case_dir) / "start.npz")
            ocean = {k: d[f"ocean_{k}"] for k in OCEAN_KEYS}
            ice = {k: d[f"ice_{k}"] for k in ICE_KEYS}
            if all(f"air_{k}" in d.files for k in AIR_KEYS):
                air = {k: d[f"air_{k}"] for k in AIR_KEYS}
            else:  # an ocean-only case: the stand-in slab's analytic start
                air = self.standin_air(day_of_year)
        else:
            ocean = G.idealized_ocean_state(self.grid)
            ice = G.idealized_ice_state(self.grid, self.n_ice)
            air = self.standin_air(day_of_year)
        if self.air_table is not None:       # the analysed air at the start; the clock back to it
            self.time_s = 0.0
            air = {k: v.get() for k, v in self.air_table.at(0.0).items()}
        f64 = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=np.float64))  # noqa: E731
        return {"ocean": {k: f64(v) for k, v in ocean.items()}, "ice": {k: f64(v) for k, v in ice.items()},
                "air": {k: f64(v) for k, v in air.items()}, "q_frazil": self.cp.zeros((self.ny, self.nx))}

    def standin_air(self, day_of_year: float = 15.0) -> dict:
        """The stand-in air slab's analytic start on the air mesh (host arrays)."""
        lat, lon = np.asarray(self.mesh["lat"]), np.asarray(self.mesh["lon"])
        lat_deg = np.rad2deg(lat)
        decl = np.deg2rad(-23.44 * np.cos(2.0 * np.pi * (day_of_year + 10.0) / 365.0))
        cosz = np.clip(np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * 0.55, 0.0, 1.0)
        air = {
            "T_atm": 299.5 - 45.0 * np.sin(lat) ** 2 + 2.0 * np.cos(2.0 * lon) * np.cos(lat),
            "q_atm": 0.0155 * np.cos(lat) ** 2.2 + 0.0008,
            "u_atm": -6.0 * np.cos(np.deg2rad(3.0 * lat_deg)) * np.exp(-((lat_deg / 65.0) ** 4)) + np.sin(lon),
            "v_atm": -1.5 * np.sin(np.deg2rad(2.0 * lat_deg)) * np.cos(2.0 * lon),
            "p_atm": 101325.0 - 900.0 * np.cos(np.deg2rad(2.0 * lat_deg)),
            "swdn_atm": 15.0 + 340.0 * cosz,
            "lwdn_atm": 210.0 + 185.0 * np.cos(lat) ** 1.3,
            "precip_atm": 1.5e-5 * np.exp(-((lat_deg / 15.0) ** 2))
            + 3.0e-5 * np.exp(-(((np.abs(lat_deg) - 52.0) / 14.0) ** 2)),
        }
        return air

    @staticmethod
    def copy_state(state: dict) -> dict:
        return {"ocean": {k: v.copy() for k, v in state["ocean"].items()},
                "ice": {k: v.copy() for k, v in state["ice"].items()},
                "air": {k: v.copy() for k, v in state["air"].items()},
                "q_frazil": state["q_frazil"].copy()}

    @staticmethod
    def to_host(state: dict) -> dict:
        return {g: ({k: v.get() for k, v in state[g].items()} if g != "q_frazil" else state[g].get())
                for g in ("ocean", "ice", "air", "q_frazil")}

    def from_host(self, state: dict) -> dict:
        cp = self.cp
        return {g: ({k: cp.asarray(v) for k, v in state[g].items()} if g != "q_frazil" else cp.asarray(state[g]))
                for g in ("ocean", "ice", "air", "q_frazil")}

    # -- components ----------------------------------------------------------------
    def _remap(self, x, mat, n_rows, shape):
        rp, ci, w = mat
        return self.rt.call("coupler_remap_csr", {"x_in": x, "weights": w, "row_ptr": rp, "col_idx": ci},
                            {"y_out": shape}, {"n_rows": n_rows})["y_out"]

    def _bulk(self, air_o, sst, u_o, v_o, ice):
        s2 = (self.ny, self.nx)
        names = ("tau_x_ao", "tau_y_ao", "sh_ocn", "lh_ocn", "evap_ocn", "q_sw_ocn", "q_ns_ocn", "fw_ocn",
                 "tau_x_ai", "tau_y_ai", "ch_ice", "snowfall")
        ins = {"T_atm": air_o["T_atm"], "q_atm": air_o["q_atm"], "u_atm": air_o["u_atm"],
               "v_atm": air_o["v_atm"], "p_atm": air_o["p_atm"], "swdn": air_o["swdn_atm"],
               "lwdn": air_o["lwdn_atm"], "precip": air_o["precip_atm"], "sst_c": sst, "u_ocn": u_o,
               "v_ocn": v_o, "tsfc_ice": ice["tsfc"], "u_ice": ice["u_ice"], "v_ice": ice["v_ice"],
               "mask_t": self.geo["mask_t"]}
        return self.rt.call("coupler_bulk_ly04", ins, {n: s2 for n in names}, {"n": self.ny * self.nx})

    def _merge(self, ice, ice_diag, sst, sss, u_o, v_o, bulk, sh_up, lh_up):
        s2 = (self.ny, self.nx)
        z = self.zero2d
        d = ice_diag or {}
        ins = {"ice_conc": ice["ice_conc"], "tsfc_ice": ice["tsfc"], "u_ice": ice["u_ice"], "v_ice": ice["v_ice"],
               "albedo_ice": d.get("albedo_ice", z), "sh_ice": d.get("sh_ice", z), "lh_ice": d.get("lh_ice", z),
               "tau_x_io": d.get("tau_x_io", z), "tau_y_io": d.get("tau_y_io", z), "fw_io": d.get("fw_io", z),
               "salt_io": d.get("salt_io", z), "q_ocn_excess": d.get("q_ocn_excess", z),
               "sst_c": sst, "sss_psu": sss, "u_ocn": u_o, "v_ocn": v_o,
               "tau_x_ao": bulk["tau_x_ao"], "tau_y_ao": bulk["tau_y_ao"], "sh_ocn": sh_up, "lh_ocn": lh_up,
               "q_sw_ocn": bulk["q_sw_ocn"], "q_ns_ocn": bulk["q_ns_ocn"], "fw_ocn": bulk["fw_ocn"],
               "mask_t": self.geo["mask_t"]}
        names = ("tau_x_ocn", "tau_y_ocn", "q_sw_tot", "q_ns_tot", "fw_tot", "salt_flx", "q_io", "T_sfc_comp",
                 "albedo_comp", "sh_comp", "lh_comp", "taux_comp", "tauy_comp")
        return self.rt.call("coupler_ice_ocean_merge", ins, {n: s2 for n in names}, {"n": self.ny * self.nx})

    def _ice(self, ice, f, over_ice=None):
        rt, g = self.rt, self.geo
        ny, nx, s2 = self.ny, self.nx, (self.ny, self.nx)
        dt_e, T_e = self.dt / self.n_evp, 0.36 * self.dt
        u, v = ice["u_ice"], ice["v_ice"]
        s11, s22, s12 = ice["sig11"], ice["sig22"], ice["sig12"]
        taus_x, taus_y = [], []
        for _ in range(self.n_evp):
            o = rt.call("seaice_evp_stress",
                        {"u_ice": u, "v_ice": v, "ice_conc": ice["ice_conc"], "ice_vol": ice["ice_vol"],
                         "sig11_in": s11, "sig22_in": s22, "sig12_in": s12,
                         "dx_t": g["dx_t"], "dy_t": g["dy_t"], "mask_t": g["mask_t"]},
                        {"sig11_out": s2, "sig22_out": s2, "sig12_out": s2},
                        {"dt_e": dt_e, "T_e": T_e, "ny": ny, "nx": nx})
            s11, s22, s12 = o["sig11_out"], o["sig22_out"], o["sig12_out"]
            o = rt.call("seaice_evp_momentum",
                        {"u_ice_in": u, "v_ice_in": v, "sig11": s11, "sig22": s22, "sig12": s12,
                         "ice_conc": ice["ice_conc"], "ice_vol": ice["ice_vol"], "snow_vol": ice["snow_vol"],
                         "tau_x_ai": f["tau_x_ai"], "tau_y_ai": f["tau_y_ai"], "u_ocn": f["u_ocn"],
                         "v_ocn": f["v_ocn"], "eta": f["eta"], "dx_t": g["dx_t"], "dy_t": g["dy_t"],
                         "f_cor": g["f_cor"], "mask_t": g["mask_t"]},
                        {"u_ice_out": s2, "v_ice_out": s2, "tau_x_io": s2, "tau_y_io": s2},
                        {"dt_e": dt_e, "dt_full": self.dt, "ny": ny, "nx": nx})
            u, v = o["u_ice_out"], o["v_ice_out"]
            taus_x.append(o["tau_x_io"])
            taus_y.append(o["tau_y_io"])
        c = 1.0 / self.n_evp
        tau_x_io = rt.lincomb([(c, t) for t in taus_x])
        tau_y_io = rt.lincomb([(c, t) for t in taus_y])
        s3i = (self.n_ice, ny, nx)
        a = rt.call("seaice_advect_ridge",
                    {"ice_conc_in": ice["ice_conc"], "ice_vol_in": ice["ice_vol"], "snow_vol_in": ice["snow_vol"],
                     "T_ice_in": ice["T_ice"], "u_ice": u, "v_ice": v, "dx_t": g["dx_t"], "dy_t": g["dy_t"],
                     "area_t": g["area_t"], "mask_t": g["mask_t"]},
                    {"ice_conc_out": s2, "ice_vol_out": s2, "snow_vol_out": s2, "T_ice_out": s3i},
                    {"dt": self.dt, "ny": ny, "nx": nx, "n_ice": self.n_ice})
        z = self.zero2d
        oi = over_ice or {}
        use_prescribed = 1 if over_ice is not None else 0
        th = rt.call("seaice_thermo_multilayer",
                     {"ice_conc_in": a["ice_conc_out"], "ice_vol_in": a["ice_vol_out"],
                      "snow_vol_in": a["snow_vol_out"], "tsfc_in": ice["tsfc"], "T_ice_in": a["T_ice_out"],
                      "sst_ocn": f["sst"], "sss_ocn": f["sss"], "q_io": f["q_io"], "q_frazil": f["q_frazil"],
                      "T_atm": f["T_atm"], "q_atm": f["q_atm"], "p_atm": f["p_atm"], "ch_ice": f["ch_ice"],
                      "swdn": f["swdn"], "lwdn": f["lwdn"], "snowfall": f["snowfall"],
                      "q_sfc_ice_in": oi.get("q_sfc_ice_in", z),
                      "dq_dt_ice_in": oi.get("dq_dt_ice_in", z),
                      "tsfc_ref_in": oi.get("tsfc_ref_in", z),
                      "sublim_ice_in": oi.get("sublim_ice_in", z),
                      "rain_ice_in": oi.get("rain_ice_in", z),
                      "snow_ice_in": oi.get("snow_ice_in", z),
                      "sh_ice_in": oi.get("sh_ice_in", z),
                      "lh_ice_in": oi.get("lh_ice_in", z),
                      "alb_ice_in": oi.get("alb_ice_in", z),
                      "mask_t": g["mask_t"]},
                     {"ice_conc_out": s2, "ice_vol_out": s2, "snow_vol_out": s2, "tsfc_out": s2, "T_ice_out": s3i,
                      "albedo_ice": s2, "sh_ice": s2, "lh_ice": s2, "fw_io": s2, "salt_io": s2,
                      "q_ocn_excess": s2, "q_sfc_ice_out": s2},
                     {"dt": self.dt, "ny": ny, "nx": nx, "n_ice": self.n_ice,
                      "use_prescribed_sfc": use_prescribed})
        new = {"ice_conc": th["ice_conc_out"], "ice_vol": th["ice_vol_out"], "snow_vol": th["snow_vol_out"],
               "tsfc": th["tsfc_out"], "T_ice": th["T_ice_out"], "u_ice": u, "v_ice": v,
               "sig11": s11, "sig22": s22, "sig12": s12}
        diag = {k: th[k] for k in ("albedo_ice", "sh_ice", "lh_ice", "fw_io", "salt_io", "q_ocn_excess",
                                   "q_sfc_ice_out")}
        diag["tau_x_io"], diag["tau_y_io"] = tau_x_io, tau_y_io
        diag["ice_conc_thermo"] = a["ice_conc_out"]
        return new, diag

    def _ocean(self, oc, f):
        rt, g = self.rt, self.geo
        nz, ny, nx = self.nz, self.ny, self.nx
        s3, s2 = (nz, ny, nx), (ny, nx)
        dims = {"nz": nz, "ny": ny, "nx": nx}
        if self.runoff_on:
            # the rivers join the surface freshwater flux (a volume flux: it raises the sea level and
            # enters through the top of the column with no salt, at the step's SST) and so move water
            # through the straits like precipitation does; the boundary layer feels their buoyancy
            f = {**f, "fw": rt.lincomb([(1.0, f["fw"]), (G.RHO0, self.runoff_field)])}
        e = rt.call("ocean_eos_hydrostatic",
                    {"T": oc["T"], "S": oc["S"], "H": g["H"], "dz_frac": g["dz_frac"], "mask_t": g["mask_t"]},
                    {"rho": s3, "drho_dT": s3, "drho_dS": s3, "phi_p": s3},
                    {**dims, "rho0": G.RHO0, "grav": G.GRAVITY})
        k = rt.call("ocean_kpp_mixing",
                    {"T": oc["T"], "S": oc["S"], "u": oc["u"], "v": oc["v"], "rho": e["rho"],
                     "drho_dT": e["drho_dT"], "drho_dS": e["drho_dS"], "tau_x": f["tau_x"], "tau_y": f["tau_y"],
                     "q_sw": f["q_sw"], "q_ns": f["q_ns"], "fw": f["fw"], "salt_flx": f["salt_flx"],
                     "H": g["H"], "dz_frac": g["dz_frac"], "f_cor": g["f_cor"], "mask_t": g["mask_t"]},
                    {"Kv": s3, "Kt": s3, "hbl": s2, "ghat_T": s3, "ghat_S": s3},
                    {**dims, "rho0": G.RHO0, "cp0": G.CP0, "grav": G.GRAVITY})
        m = rt.call("ocean_baroclinic_mom",
                    {"u_in": oc["u"], "v_in": oc["v"], "phi_p": e["phi_p"], "Kv": k["Kv"], "tau_x": f["tau_x"],
                     "tau_y": f["tau_y"], "H": g["H"], "dz_frac": g["dz_frac"], "dx_t": g["dx_t"],
                     "dy_t": g["dy_t"], "dx_v": g["dx_v"], "f_cor": g["f_cor"], "mask_u": g["mask_u"],
                     "mask_v": g["mask_v"], "face_u": g["face_u"], "face_v": g["face_v"],
                     "face_z_u": g["face_z_u"], "face_z_v": g["face_z_v"],
                     "strait_k_u": g["strait_k_u"], "strait_k_v": g["strait_k_v"]},
                    {"u_out": s3, "v_out": s3, "fu_bt": s2, "fv_bt": s2},
                    {**dims, "dt": self.dt, "rho0": G.RHO0, "Ah": self.Ah, "cd_bot": self.cd_bot,
                     "u_tide": self.u_tide})
        eta, ubt, vbt = oc["eta"], oc["ubt"], oc["vbt"]
        dt_bt = self.dt / self.n_bt_sub
        ubts, vbts = [], []  # the transports each sea-level substep took
        for _ in range(self.n_bt_sub):
            ubts.append(ubt)
            vbts.append(vbt)
            eta = rt.call("ocean_bt_step_eta",
                          {"eta_in": eta, "ubt": ubt, "vbt": vbt, "dy_t": g["dy_t"], "dx_v": g["dx_v"],
                           "face_u": g["face_u"], "face_v": g["face_v"],
                           "area_t": g["area_t"], "mask_t": g["mask_t"], "fw": f["fw"]},
                          {"eta_out": s2}, {"ny": ny, "nx": nx, "dt_bt": dt_bt, "rho0": G.RHO0})["eta_out"]
            o = rt.call("ocean_bt_step_uv",
                        {"ubt_in": ubt, "vbt_in": vbt, "eta": eta, "fu_bt": m["fu_bt"], "fv_bt": m["fv_bt"],
                         "H": g["H"], "dx_t": g["dx_t"], "dy_t": g["dy_t"], "f_cor": g["f_cor"],
                         "mask_u": g["mask_u"], "mask_v": g["mask_v"], "face_u": g["face_u"], "face_v": g["face_v"],
                         "strait_k_u": g["strait_k_u"], "strait_k_v": g["strait_k_v"]},
                        {"ubt_out": s2, "vbt_out": s2},
                        {"ny": ny, "nx": nx, "dt_bt": dt_bt, "grav": G.GRAVITY, "r_bt": self.r_bt})
            ubt, vbt = o["ubt_out"], o["vbt_out"]
        u_bc, v_bc = m["u_out"], m["v_out"]
        for _ in range(self.polar_filter_passes):
            pfv = rt.call("ocean_polar_filter_vel",
                          {"u_in": u_bc, "v_in": v_bc, "alpha_row": g["alpha_row"],
                           "mask_u": g["mask_u"], "mask_v": g["mask_v"]},
                          {"u_out": s3, "v_out": s3}, dims)
            u_bc, v_bc = pfv["u_out"], pfv["v_out"]
        r = rt.call("ocean_bt_reconcile",
                    {"u_in": u_bc, "v_in": v_bc, "ubt": ubt, "vbt": vbt, "H": g["H"],
                     "dz_frac": g["dz_frac"], "mask_u": g["mask_u"], "mask_v": g["mask_v"],
                     "face_u": g["face_u"], "face_v": g["face_v"], "face_z_u": g["face_z_u"],
                     "face_z_v": g["face_z_v"]},
                    {"u_out": s3, "v_out": s3}, dims)
        # the tracer step moves volume with the mean of those transports, so each column's volume
        # change is its sea-level change and heat and salt are conserved (z* levels)
        c_bt = 1.0 / self.n_bt_sub
        ubt_mean = rt.lincomb([(c_bt, x) for x in ubts])
        vbt_mean = rt.lincomb([(c_bt, x) for x in vbts])
        u_adv, v_adv = r["u_out"], r["v_out"]
        h = rt.call("ocean_tracer_adv_horiz",
                    {"T_in": oc["T"], "S_in": oc["S"], "u": u_adv, "v": v_adv, "eta_old": oc["eta"],
                     "eta_new": eta, "ubt_mean": ubt_mean, "vbt_mean": vbt_mean, "H": g["H"],
                     "dz_frac": g["dz_frac"], "dx_t": g["dx_t"], "dy_t": g["dy_t"], "dx_v": g["dx_v"],
                     "area_t": g["area_t"], "mask_t": g["mask_t"], "mask_u": g["mask_u"], "mask_v": g["mask_v"],
                     "face_u": g["face_u"], "face_v": g["face_v"], "face_z_u": g["face_z_u"],
                     "face_z_v": g["face_z_v"], "fw": f["fw"]},
                    {"T_mid": s3, "S_mid": s3, "w": s3},
                    {**dims, "dt": self.dt, "kappa_h": self.kappa_h, "rho0": G.RHO0})
        T_mid, S_mid, w_mid = h["T_mid"], h["S_mid"], h["w"]
        vm = rt.call("ocean_tracer_vert_mix",
                     {"T_mid": T_mid, "S_mid": S_mid, "w": w_mid, "eta": eta, "Kt": k["Kt"],
                      "ghat_T": k["ghat_T"],
                      "ghat_S": k["ghat_S"], "q_sw": f["q_sw"], "q_ns": f["q_ns"], "fw": f["fw"],
                      "T_fw": f["T_fw"], "salt_flx": f["salt_flx"], "H": g["H"], "dz_frac": g["dz_frac"], "mask_t": g["mask_t"]},
                     {"T_out": s3, "S_out": s3, "q_frazil": s2},
                     {**dims, "dt": self.dt, "rho0": G.RHO0, "cp0": G.CP0})
        T_out, S_out = vm["T_out"], vm["S_out"]
        for _ in range(self.polar_filter_passes):
            pft = rt.call("ocean_polar_filter_tracers",
                          {"T_in": T_out, "S_in": S_out, "H": g["H"], "eta": eta, "alpha_row": g["alpha_row"],
                           "mask_t": g["mask_t"], "mask_u": g["mask_u"]},
                          {"T_out": s3, "S_out": s3}, dims)
            T_out, S_out = pft["T_out"], pft["S_out"]
        new = {"T": T_out, "S": S_out, "u": u_adv, "v": v_adv, "eta": eta, "ubt": ubt,
               "vbt": vbt, "hbl": k["hbl"]}
        return new, vm["q_frazil"]

    def _air(self, air, sfc):
        t = self.air_targets
        o = self.rt.call("slab_atm_step",
                         {"T_atm_in": air["T_atm"], "q_atm_in": air["q_atm"], "u_atm_in": air["u_atm"],
                          "v_atm_in": air["v_atm"], "T_sfc_atm": sfc["T_sfc_atm"], "albedo_atm": sfc["albedo_atm"],
                          "sh_atm": sfc["sh_atm"], "lh_atm": sfc["lh_atm"], "taux_atm": sfc["taux_atm"],
                          "tauy_atm": sfc["tauy_atm"], "swdn_atm": air["swdn_atm"], "lwdn_atm": air["lwdn_atm"],
                          "T_eq_atm": t["T"], "q_eq_atm": t["q"], "u_eq_atm": t["u"], "v_eq_atm": t["v"],
                          "wet_frac_atm": self.wet_frac, "cells_on_cell": self.cells_on_cell,
                          "n_edges_on_cell": self.n_edges_on_cell},
                         {"T_atm_out": (self.n_atm,), "q_atm_out": (self.n_atm,), "u_atm_out": (self.n_atm,),
                          "v_atm_out": (self.n_atm,)},
                         {"dt": self.dt, "n_cells": self.n_atm, "max_edges": self.max_edges})
        new = dict(air)
        new.update({"T_atm": o["T_atm_out"], "q_atm": o["q_atm_out"], "u_atm": o["u_atm_out"],
                    "v_atm": o["v_atm_out"]})
        return new

    # -- one step and runs --------------------------------------------------------------
    def surface_step(self, state: dict, air_o: dict, open_water: dict | None = None,
                     over_ice: dict | None = None):
        """The ocean and sea-ice part of one step, given the air on the ocean grid.

        ``air_o``: the eight fields of :data:`AIR_REMAPPED` on the ocean grid. ``open_water``
        (optional, ocean grid): fluxes over open water that replace the bulk formula's
        (``tau_x_ao``, ``tau_y_ao``, ``q_sw_ocn``, ``q_ns_ocn``, ``fw_ocn`` into the ocean, and
        ``sh_up``, ``lh_up`` upward, used only in the composite fields); the ice is always
        driven by ``air_o``. Returns (ocean, ice, q_frazil, merged fields).
        """
        rt = self.rt
        oc, ice = state["ocean"], state["ice"]
        sst, sss = rt.level(oc["T"]), rt.level(oc["S"])
        u_o, v_o = rt.level(oc["u"]), rt.level(oc["v"])
        bulk = self._bulk(air_o, sst, u_o, v_o, ice)
        sh_up = rt.lincomb([(-1.0, bulk["sh_ocn"])])
        lh_up = rt.lincomb([(-1.0, bulk["lh_ocn"])])
        ch_ice = rt.lincomb([(CH_ICE_SCALE, bulk["ch_ice"])])
        if open_water is not None:
            bulk = dict(bulk)
            for k in ("tau_x_ao", "tau_y_ao", "q_sw_ocn", "q_ns_ocn", "fw_ocn"):
                bulk[k] = open_water[k]
            sh_up, lh_up = open_water["sh_up"], open_water["lh_up"]
        pre = self._merge(ice, None, sst, sss, u_o, v_o, bulk, sh_up, lh_up)
        tau_x_ai = over_ice["tau_x_ai"] if (over_ice is not None and "tau_x_ai" in over_ice) else bulk["tau_x_ai"]
        tau_y_ai = over_ice["tau_y_ai"] if (over_ice is not None and "tau_y_ai" in over_ice) else bulk["tau_y_ai"]
        f_ice = {"tau_x_ai": tau_x_ai, "tau_y_ai": tau_y_ai, "u_ocn": u_o, "v_ocn": v_o,
                 "eta": oc["eta"], "sst": sst, "sss": sss, "q_io": pre["q_io"], "q_frazil": state["q_frazil"],
                 "T_atm": air_o["T_atm"], "q_atm": air_o["q_atm"], "p_atm": air_o["p_atm"], "ch_ice": ch_ice,
                 "swdn": air_o["swdn_atm"], "lwdn": air_o["lwdn_atm"], "snowfall": bulk["snowfall"]}
        ice_new, ice_diag = self._ice(ice, f_ice, over_ice=over_ice)
        mg = dict(self._merge(ice_new, ice_diag, sst, sss, u_o, v_o, bulk, sh_up, lh_up))
        mg["q_sfc_ice"] = ice_diag["q_sfc_ice_out"]
        mg["ice_conc_thermo"] = ice_diag["ice_conc_thermo"]
        mg["fw_io"] = ice_diag["fw_io"]
        # the ocean pays the basal heat the ice was given (the pre-step q_io), not one
        # recomputed on the post-step ice cover
        mg = dict(mg)
        mg["q_ns_tot"] = rt.lincomb([(1.0, mg["q_ns_tot"]), (1.0, mg["q_io"]), (-1.0, pre["q_io"])])
        mg["q_io"] = pre["q_io"]
        # fw is a volume flux: the surface water enters or leaves at the SST of the step's start
        f_oc = {"tau_x": mg["tau_x_ocn"], "tau_y": mg["tau_y_ocn"], "q_sw": mg["q_sw_tot"],
                "q_ns": mg["q_ns_tot"], "fw": mg["fw_tot"], "salt_flx": mg["salt_flx"], "T_fw": sst}
        oc_new, q_frazil = self._ocean(oc, f_oc)
        return oc_new, ice_new, q_frazil, mg

    def step(self, state: dict) -> tuple[dict, dict]:
        """One coupled step with the stand-in atmosphere. Returns (new state, fluxes the ocean
        received)."""
        ny, nx = self.ny, self.nx
        air = state["air"]
        air_o = {k: self._remap(air[k], self.a2o, ny * nx, (ny, nx)) for k in AIR_REMAPPED}
        oc_new, ice_new, q_frazil, mg = self.surface_step(state, air_o)
        f_oc = {"tau_x": mg["tau_x_ocn"], "tau_y": mg["tau_y_ocn"], "q_sw": mg["q_sw_tot"],
                "q_ns": mg["q_ns_tot"], "fw": mg["fw_tot"], "salt_flx": mg["salt_flx"]}
        sfc = {ka: self._remap(mg[kc], self.o2a, self.n_atm, (self.n_atm,)) for ka, kc in SURFACE_PAIRS}
        air_new = self._air(air, sfc)
        return {"ocean": oc_new, "ice": ice_new, "air": air_new, "q_frazil": q_frazil}, f_oc

    def prepare(self) -> dict | None:
        """Make the fast forward path ready now instead of inside the first run: compile its
        kernels (or load them from CuPy's kernel cache, which keeps them across processes) and
        capture its CUDA graphs. Returns ``{"seconds": ..., "compiled": n}`` (n: kernel modules
        compiled now rather than loaded from the cache), or None when unrecorded runs take the
        reference kernels (they compile each kernel at its first launch)."""
        if not self.fast:
            return None
        from . import fast_forward as F
        cp = self.cp
        before = F.cache_entries()
        cp.cuda.Device().synchronize()
        t0 = time.perf_counter()
        if getattr(self, "_fast", None) is None:
            self._fast = F.FastForward(self)
        self._fast._ensure_graphs(bool(self.runoff_on))
        cp.cuda.Device().synchronize()
        after = F.cache_entries()
        compiled = len(after - before) if (before is not None and after is not None) else None
        return {"seconds": time.perf_counter() - t0, "compiled": compiled, "cache": F.cache_dir()}

    def run(self, state: dict, steps: int, *, record: bool = False, every=None, fast: bool | None = None):
        """``steps`` steps from ``state``. With ``record`` the operations are kept for the
        adjoint and tangent-linear (returned second; None otherwise). ``every(i, state, fluxes)``
        is called after each step. ``fast`` (None: the model's ``fast``, by default the fast
        forward path, :mod:`gpuwm_ocean.fast_forward`; False: the reference kernels); a recorded
        run always runs the reference kernels, the ones the derivatives are of. On the fast path
        ``every`` is handed the run's own buffers."""
        use_fast = self.fast if fast is None else bool(fast)
        tab = self.air_table
        t0 = self.time_s
        if tab is not None and steps > 0:
            t_end = t0 + steps * self.dt
            if t_end > tab.end_s + 1e-6:
                raise ValueError(
                    f"the analysed air covers {tab.end_s / 86400.0:g} days of this case and the run would end at day "
                    f"{t_end / 86400.0:g}: build the case with more days (gpuwm-ocean init --days N), or run the "
                    "stand-in air (air='standin', --air standin)")
        if use_fast and not record:
            from . import fast_forward as F
            if self.rt.strict:
                raise ValueError(F.STRICT_REFUSAL)
            if self.rt.smooth_forward:
                raise ValueError(F.SMOOTH_REFUSAL)
            if getattr(self, "_fast", None) is None:
                self._fast = F.FastForward(self)
            before = None
            if tab is not None:
                tab.forget()           # the run loads its buffers from ``state`` first
                # the analysed air of each step's start, written into the run's own buffers
                def before(i, cur):
                    tab.fill(t0 + i * self.dt, cur["air"], keep=True)
            out = self._fast.run(state, steps, every=every, before=before)
            if tab is not None and steps > 0:
                tab.fill(t0 + steps * self.dt, out["air"])
                self.time_s = t0 + steps * self.dt
            return out, None
        rec = Recording() if record else None
        self.rt.recording = rec
        try:
            for i in range(steps):
                if tab is not None:      # new arrays: a recorded step keeps the ones it read
                    state = {**state, "air": tab.at(t0 + i * self.dt)}
                state, fl = self.step(state)
                if every is not None:
                    every(i + 1, state, fl)
        finally:
            self.rt.recording = None
        if tab is not None and steps > 0:
            state = {**state, "air": tab.at(t0 + steps * self.dt)}
            self.time_s = t0 + steps * self.dt
        return state, rec

    # -- derivatives ---------------------------------------------------------------------
    def adjoint(self, recording: Recording, start: dict, end: dict, seed: dict, *,
                scatter: str = "atomic", mixing: str = "exact", frazil: str = "exact") -> dict:
        """Gradient of J = sum(seed * end state) with respect to ``start`` (same layout).

        ``seed`` has the layout of a state; missing entries are zero. Entries of ``start``
        that the recording never read (``hbl``) get zero. ``mixing="held"`` and
        ``frazil="held"`` are the approximate linearizations of docs/adjoint.md (off by
        default; the adjoint is then the exact transpose of the held tangent-linear).
        """
        cp = self.cp
        seeds = [(arr, seed_arr(seed, g, k)) for g, k, arr in state_arrays(end) if seed_arr(seed, g, k) is not None]
        grads = self.rt.adjoint(recording, seeds, scatter=scatter, mixing=mixing, frazil=frazil)
        return map_state(start, lambda g, k, a: grads.get(id(a), cp.zeros_like(a)))

    def tangent(self, recording: Recording, start: dict, end: dict, direction: dict, *,
                mixing: str = "exact", frazil: str = "exact") -> dict:
        """Tangent-linear response of ``end`` to a ``direction`` in ``start`` (``mixing``,
        ``frazil``: as in :meth:`adjoint`)."""
        cp = self.cp
        tans = [(arr, seed_arr(direction, g, k)) for g, k, arr in state_arrays(start)
                if seed_arr(direction, g, k) is not None]
        t = self.rt.tangent(recording, tans, mixing=mixing, frazil=frazil)
        return map_state(end, lambda g, k, a: t.get(id(a), cp.zeros_like(a)))

    def adjoint_checkpointed(self, start: dict, steps: int, seed_fn, *, slots: int,
                             scatter: str = "atomic", mixing: str = "exact",
                             frazil: str = "exact") -> tuple[dict, dict]:
        """Gradient over ``steps`` steps keeping at most ``slots`` stored states.

        The schedule is ``gpuwm.ad.revolve.schedule`` (fewest forward steps for the slots).
        ``seed_fn(end_state)`` gives the seed at the last step. Returns (gradient, stats).
        """
        from gpuwm.ad import revolve
        acts = revolve.schedule(steps, slots)
        store: dict[int, dict] = {}
        cur = {"state": self.copy_state(start), "step": 0}
        adj = {"g": None}
        advances = {"n": 0}

        def save(slot, step):
            store[slot] = self.copy_state(cur["state"])

        def load(slot, step):
            cur["state"] = self.copy_state(store[slot])
            cur["step"] = step

        def advance(step):
            # the reference kernels: the recorded steps' own, so the recomputed states are the stored ones
            cur["state"], _ = self.run(cur["state"], 1, fast=False)
            cur["step"] = step + 1
            advances["n"] += 1

        def reverse(step):
            s0 = cur["state"]
            s1, rec = self.run(s0, 1, record=True)
            seed = seed_fn(s1) if adj["g"] is None else adj["g"]
            adj["g"] = self.adjoint(rec, s0, s1, seed, scatter=scatter, mixing=mixing, frazil=frazil)
            cur["state"] = None

        revolve.run_schedule(acts, save=save, load=load, advance=advance, reverse=reverse)
        return adj["g"], {"steps": steps, "slots": slots, "forward_steps": advances["n"],
                          "optimal": revolve.optimal_advances(steps, slots)}


def _runoff_fields(grid: dict, runoff):
    """(monthly fields (12, ny, nx) in m/s, table name) for a ``runoff`` option, or (None, None)."""
    if runoff is None or runoff is False or (isinstance(runoff, str) and runoff.lower() in ("off", "none", "")):
        return None, None
    p = Path(str(runoff))
    if p.suffix == ".npz":
        z = np.load(p)
        monthly = np.asarray(z["monthly"], dtype=np.float64)
        if monthly.shape != (12, int(grid["ny"]), int(grid["nx"])):
            raise ValueError(f"{p}: runoff fields of shape {monthly.shape} do not fit this grid")
        return monthly, str(z["table"]) if "table" in z.files else p.name
    from . import rivers
    return rivers.place(grid, rivers.load_table(runoff))["monthly"], str(runoff)


def seed_arr(seed: dict, group: str, key: str):
    if seed is None:
        return None
    if group == "q_frazil":
        return seed.get("q_frazil")
    return seed.get(group, {}).get(key)


def map_state(state: dict, fn) -> dict:
    out = {"ocean": {}, "ice": {}, "air": {}}
    for g, k, a in state_arrays(state):
        if g == "q_frazil":
            out["q_frazil"] = fn(g, k, a)
        else:
            out[g][k] = fn(g, k, a)
    return out


def budgets(model: CoupledOceanIce, state: dict) -> dict:
    """Ocean heat (J) and salt (psu m3) content, ice volume (m3) and area (m2), sea level volume."""
    cp = model.cp
    g = model.geo
    oc, ice = state["ocean"], state["ice"]
    dz = (g["H"] + oc["eta"])[None] * g["dz_frac"][:, None, None]  # z* levels
    vol = dz * g["area_t"][None] * g["mask_t"][None]
    out = {
        "heat_J": float(cp.sum(vol * oc["T"]) * G.RHO0 * G.CP0),
        "salt_psu_m3": float(cp.sum(vol * oc["S"])),
        "eta_volume_m3": float(cp.sum(oc["eta"] * g["area_t"] * g["mask_t"])),
        "ice_volume_m3": float(cp.sum(ice["ice_vol"] * g["area_t"] * g["mask_t"])),
        "ice_area_m2": float(cp.sum(ice["ice_conc"] * g["area_t"] * g["mask_t"])),
        "sst_mean_C": float(cp.sum(oc["T"][0] * g["area_t"] * g["mask_t"]) / cp.sum(g["area_t"] * g["mask_t"])),
        "max_speed_m_s": float(cp.max(cp.sqrt(oc["u"][0] ** 2 + oc["v"][0] ** 2))),
        "finite": bool(all(bool(cp.isfinite(a).all()) for _g, _k, a in state_arrays(state))),
    }
    if model.runoff_on:  # the rivers' inflow (m3/s) at the model's runoff date
        out["runoff_m3_s"] = float(cp.sum(model.runoff_field * g["area_t"]))
    return out


def _air_name(model) -> str:
    if model.air_table is not None:
        return ("analysed: NOAA GFS near-surface air every 6 hours, prescribed (2 m temperature and humidity, "
                "10 m wind and surface pressure linear in time; 6-hour mean downward short and long wave and "
                "precipitation), read at the model's clock")
    return "stand-in: a single-level slab relaxed to fixed target fields, not an atmosphere model"


def _air_table_summary(model):
    tab = model.air_table
    if tab is None:
        return None
    kinds: dict[str, int] = {}
    for s in tab.source:
        kinds[s.split(" ", 1)[0]] = kinds.get(s.split(" ", 1)[0], 0) + 1
    first = next((s for s in tab.source if not s.startswith(("analysis", "analysed"))), None)
    return {"records": int(tab.t.size), "days": tab.end_s / 86400.0, "kinds": kinds,
            "first_record_not_analysed": first}


def _forward_name(model) -> str:
    """The forward a model's unrecorded runs take, and what selected the reference kernels."""
    from . import fast_forward as F
    if model.fast:
        return F.FORWARD_FAST
    if model.rt.strict:
        return F.FORWARD_REFERENCE + " (selected by strict numerics)"
    if model.rt.smooth_forward:
        return F.FORWARD_REFERENCE + " (selected by the smoothed model)"
    return F.FORWARD_REFERENCE


def timed_run(model: CoupledOceanIce, state: dict, steps: int):
    cp = model.cp
    cp.cuda.Device().synchronize()
    t0 = time.perf_counter()
    out, _ = model.run(state, steps)
    cp.cuda.Device().synchronize()
    return out, time.perf_counter() - t0
