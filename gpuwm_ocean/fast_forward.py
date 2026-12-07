# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The fast forward path: the default forward of a model's unrecorded runs since 0.1.1 (``run``
and ``real`` take it). ``GPUWM_OCEAN_FAST=0`` in the environment, or
``CoupledOceanIce(..., fast=False)``, runs the reference kernels instead, the forward of 0.1.0
(docs/options.md).

One step is the step of :meth:`gpuwm_ocean.model.CoupledOceanIce.step`, with the ocean and
sea-ice kernels replaced by the fused float64 kernels of ``kernels/fast/ocean_fast.cu`` and the
whole step run from fixed buffers as two CUDA graphs that alternate (state A to state B, then B
to A): no array is made during a run and Python launches one graph per step. The coupler, the
equation of state, the ice transport and thermodynamics, the barotropic reconciliation and the
air slab are the reference kernels, launched with the arguments the runtime gives them. Every
operation is float64. The fused kernels order their float64 operations differently from the
reference kernels, so the forecast differs from theirs at round-off (docs/options.md gives the
measured size).

The reference kernels run instead:
- with strict numerics (``strict=True``, ``--strict``), which selects them by itself: it is the
  proof mode; ``GPUWM_OCEAN_FAST=1`` or ``fast=True`` with it is refused by name;
- with the smoothed model (``smooth_forward=True``), which selects them by itself: the smoothed
  kernels are variants of the reference kernels; asking for the fast path with it is refused by
  name;
- in recorded runs (``run(..., record=True)``) and every forward run of the derivative tools: the
  tangent-linear and adjoint are those of the reference kernels;
- in the coupling interface (:mod:`gpuwm_ocean.coupling`): a host atmosphere's steps run the
  reference kernels.

During a run the arrays handed to ``every(i, state, fluxes)`` are the run's own buffers: read
them (or copy what is kept) before the callback returns; the next step overwrites them. A field
of the state changed in place inside ``every`` (the air's held pressure, radiation and
precipitation included) is what the next step starts from, as with the reference kernels.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from . import grid as G

#: the environment switch
ENV = "GPUWM_OCEAN_FAST"
_ON = frozenset(("1", "on", "true", "yes"))
_OFF = frozenset(("0", "off", "false", "no"))
KERNEL_FILE = Path(__file__).resolve().parent / "kernels" / "fast" / "ocean_fast.cu"

STRICT_REFUSAL = (f"{ENV}=1 (the fast forward path) is refused with strict numerics: its fused kernels "
                  "order their float64 operations differently from the reference kernels, so the run would "
                  f"not be the strict proof run. --strict runs the reference kernels by itself: unset {ENV} "
                  "or drop --strict.")
SMOOTH_REFUSAL = (f"{ENV}=1 (the fast forward path) is refused with the smoothed model (--smooth-forward): "
                  "the smoothed kernels are variants of the reference kernels. --smooth-forward runs them by "
                  f"itself: unset {ENV} or drop --smooth-forward.")
STRICT_NOTE = ("--strict runs the reference kernels (the forward of 0.1.0), not the fast forward path, "
               "the default: the proof mode keeps their order of operations")
SMOOTH_NOTE = ("--smooth-forward runs the reference kernels' smoothed variants, not the fast forward path, "
               "the default")
DEFAULT_NOTE = (f"forward: the fast forward path (fused float64 kernels, CUDA graphs), the default; {ENV}=0 "
                "runs the reference kernels")
ON_NOTE = f"forward: the fast forward path (fused float64 kernels, CUDA graphs), the default, as {ENV}=1 asks"
OFF_NOTE = (f"forward: the reference kernels (the forward of 0.1.0), as {ENV}=0 asks; unset it for the fast "
            "forward path, the default")
NOT_FOR_DERIVATIVES = ("the fast forward path (the default forward) is not used here: the tangent-linear and "
                       "adjoint are those of the reference kernels, so every forward run of the derivative checks "
                       "runs the reference kernels")
#: the forward a model's unrecorded runs take, as its config() names it
FORWARD_FAST = "fast forward path: fused float64 kernels, CUDA graphs"
FORWARD_REFERENCE = "reference kernels"

FAST_KERNELS = (
    "ocean_fast_bulk_post",
    "ocean_fast_qns_fix",
    "ocean_fast_add_runoff",
    "seaice_evp_prep_fast",
    "seaice_evp_stress_fast",
    "seaice_evp_momentum_accum_fast",
    "ocean_bt_step_eta_accum_fast",
    "ocean_bt_step_uv_fast",
    "ocean_baroclinic_mom_u_fast",
    "ocean_baroclinic_mom_v_fast",
    "ocean_kpp_mixing_fast",
    "ocean_tracer_face_mean_fast",
    "ocean_tracer_face_flux_fast",
    "ocean_tracer_div_w_fast",
    "ocean_tracer_vert_mix_fast",
    "ocean_polar_filter_vel_band_fast",
    "ocean_polar_filter_tracers_band_fast",
    "ocean_polar_copy_band_fast",
)


def asked(fast=None):
    """What was asked for: ``fast`` when it is given, else the environment switch: True for
    ``1``, ``on``, ``true``, ``yes``; False for ``0``, ``off``, ``false``, ``no``; None when it
    is unset or empty (the default). Anything else is refused."""
    if fast is not None:
        return bool(fast)
    raw = os.environ.get(ENV, "").strip().lower()
    if raw == "":
        return None
    if raw in _ON:
        return True
    if raw in _OFF:
        return False
    raise ValueError(f"{ENV}={os.environ[ENV]!r}: use 0 for the reference kernels, 1 or unset for the fast "
                     "forward path (the default)")


def requested(fast=None, *, strict: bool = False, smooth: bool = False) -> bool:
    """Whether a model's unrecorded runs take the fast forward path: what was asked for
    (:func:`asked`), else the default, which is the fast path unless ``strict`` numerics or the
    smoothed model (``smooth``) select the reference kernels. Asking for the fast path with
    either is refused by name (ValueError)."""
    a = asked(fast)
    if a is None:
        return not (strict or smooth)
    if a and strict:
        raise ValueError(STRICT_REFUSAL)
    if a and smooth:
        raise ValueError(SMOOTH_REFUSAL)
    return a


def forward_line(*, strict: bool = False, smooth: bool = False) -> str:
    """The one line ``run`` and ``real`` print on stderr naming the forward they take (call
    after :func:`requested` has accepted the request)."""
    if strict:
        return STRICT_NOTE
    if smooth:
        return SMOOTH_NOTE
    a = asked()
    if a is None:
        return DEFAULT_NOTE
    return ON_NOTE if a else OFF_NOTE


def first_run_line(report: dict) -> str | None:
    """The line saying a run compiled the fast path's kernels (``CoupledOceanIce.prepare``'s
    report), or None when every kernel came from the cache."""
    n = report.get("compiled")
    if not n:
        return None
    return (f"fast forward path: first run of these kernels on this card: compiled {n} kernel modules and "
            f"captured the step's CUDA graphs in {report['seconds']:.1f} s; CuPy's kernel cache keeps the "
            "compiled kernels, so later runs skip the compile")


def cache_dir() -> str | None:
    """CuPy's kernel cache folder (``CUPY_CACHE_DIR``, by default ``~/.cupy/kernel_cache``), or
    None when CuPy keeps compiled kernels in memory only (``CUPY_CACHE_IN_MEMORY=1``)."""
    if os.environ.get("CUPY_CACHE_IN_MEMORY", "0") not in ("", "0"):
        return None
    try:
        from cupy.cuda import compiler
        backend = getattr(compiler, "_kernel_cache_backend", None)   # CuPy 14: the disk backend
        d = getattr(backend, "_cache_dir", None)
        if d:
            return str(d)
        if hasattr(compiler, "get_cache_dir"):                       # earlier CuPy
            return str(compiler.get_cache_dir())
    except Exception:
        pass
    return os.environ.get("CUPY_CACHE_DIR") or str(Path.home() / ".cupy" / "kernel_cache")


def cache_entries() -> set | None:
    """The names in CuPy's kernel cache folder (None when there is none to read)."""
    d = cache_dir()
    if d is None:
        return None
    try:
        return {e.name for e in os.scandir(d)}
    except FileNotFoundError:
        return set()
    except OSError:
        return None


def env_on() -> bool:
    """Whether the environment leaves the fast path on: the switch unset (the default) or asking
    for it (an unreadable value: no)."""
    raw = os.environ.get(ENV, "").strip().lower()
    return raw == "" or raw in _ON


def polar_bands(alpha_row_host) -> list[tuple[int, int]]:
    """(first row, row count) of each run of rows the polar filter acts on (alpha_row > 0)."""
    active = np.nonzero(np.asarray(alpha_row_host) > 0.0)[0]
    if active.size == 0:
        return []
    bands: list[tuple[int, int]] = []
    start = prev = int(active[0])
    for idx in active[1:]:
        i = int(idx)
        if i != prev + 1:
            bands.append((start, prev - start + 1))
            start = i
        prev = i
    bands.append((start, prev - start + 1))
    return bands


def compile_module(cp, options):
    """The fast kernels compiled with the model's own NVRTC options (its parameters' -D)."""
    mod = cp.RawModule(code=KERNEL_FILE.read_text(encoding="utf-8"), options=tuple(options),
                       name_expressions=list(FAST_KERNELS))
    mod.compile()
    return mod


class FastForward:
    """The fast forward path of one :class:`gpuwm_ocean.model.CoupledOceanIce`."""

    def __init__(self, model) -> None:
        self.model = model
        self.cp = cp = model.cp
        ny, nx, nz, n_ice, n_atm = model.ny, model.nx, model.nz, model.n_ice, model.n_atm
        self.ny, self.nx, self.nz, self.n_ice, self.n_atm = ny, nx, nz, n_ice, n_atm
        mod = compile_module(cp, model.rt.options)
        self._fns = {name: mod.get_function(name) for name in FAST_KERNELS}

        # the grid's fixed reciprocals and Coriolis factors (float64, made once)
        grid = model.grid
        dx_t = np.asarray(grid["dx_t"], dtype=np.float64)
        dy_t = np.asarray(grid["dy_t"], dtype=np.float64)
        f_cor = np.asarray(grid["f_cor"], dtype=np.float64)
        area_t = np.asarray(grid["area_t"], dtype=np.float64)
        dt_e = model.dt / model.n_evp
        T_e = 0.36 * model.dt
        dmin_cell = np.minimum(dx_t, dy_t)
        delta_cfl = 4.0 * (27500.0 / 917.0) * (dt_e * dt_e) / (T_e * dmin_cell * dmin_cell)
        dt_bt = model.dt / model.n_bt_sub
        dy_t_jp1 = np.concatenate([dy_t[1:], dy_t[-1:]])
        f_cor_jp1 = np.concatenate([f_cor[1:], f_cor[-1:]])
        a_u = f_cor * dt_bt
        a_v = 0.5 * (f_cor + f_cor_jp1) * dt_bt
        f64 = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=np.float64))  # noqa: E731
        self._inv2dx_t = f64(0.5 / dx_t)
        self._inv2dy_t = f64(0.5 / dy_t)
        self._inv_dx2_t = f64(1.0 / (dx_t * dx_t))
        self._inv_dy2_t = f64(1.0 / (dy_t * dy_t))
        self._delta_min_row = f64(np.maximum(2.0e-9, delta_cfl))
        self._nu_lap_row = f64(0.01 * (dmin_cell * dmin_cell) / model.dt)
        self._inv_area_t = f64(1.0 / area_t)
        self._inv_dx_t = f64(1.0 / dx_t)
        self._inv_dy_v = f64(1.0 / (0.5 * (dy_t + dy_t_jp1)))
        self._a_u_row = f64(a_u)
        self._inv_cor_u_row = f64(1.0 / (1.0 + 0.5 * a_u * a_u))
        self._a_v_row = f64(a_v)
        self._inv_cor_v_row = f64(1.0 / (1.0 + 0.5 * a_v * a_v))
        self._bands = polar_bands(model.alpha_row_host) if model.polar_filter_passes > 0 else []

        # launch shapes of the fast kernels: 32 x 4 threads, 32 along a row
        self._b2 = (32, 4, 1)
        self._g2 = ((nx + 31) // 32, (ny + 3) // 4, 1)
        self._b1 = (128, 1, 1)
        self._g1 = ((ny * nx + 127) // 128, 1, 1)
        self._aux = cp.cuda.Stream(non_blocking=True)
        self._capture = cp.cuda.Stream(non_blocking=True)

        s2, s3, s3i, sa = (ny, nx), (nz, ny, nx), (n_ice, ny, nx), (n_atm,)

        def z(shape):
            return cp.zeros(shape, dtype=np.float64)

        # the air's held fields, shared by both states, and their remap to the ocean grid
        self._air_held = {k: z(sa) for k in ("p_atm", "swdn_atm", "lwdn_atm", "precip_atm")}
        self._air_held_o = {k: z(s2) for k in self._air_held}
        self._runoff = z(s2)

        def state():
            return {"ocean": {"T": z(s3), "S": z(s3), "u": z(s3), "v": z(s3),
                              "eta": z(s2), "ubt": z(s2), "vbt": z(s2), "hbl": z(s2)},
                    "ice": {"ice_conc": z(s2), "ice_vol": z(s2), "snow_vol": z(s2), "tsfc": z(s2),
                            "T_ice": z(s3i), "u_ice": z(s2), "v_ice": z(s2),
                            "sig11": z(s2), "sig22": z(s2), "sig12": z(s2)},
                    "air": {"T_atm": z(sa), "q_atm": z(sa), "u_atm": z(sa), "v_atm": z(sa),
                            **self._air_held},
                    "q_frazil": z(s2)}

        self._A, self._B = state(), state()
        self._air_o = {k: z(s2) for k in ("T_atm", "q_atm", "u_atm", "v_atm")}
        self._bulk = {k: z(s2) for k in ("tau_x_ao", "tau_y_ao", "sh_ocn", "lh_ocn", "evap_ocn", "q_sw_ocn",
                                         "q_ns_ocn", "fw_ocn", "tau_x_ai", "tau_y_ai", "ch_ice", "snowfall")}
        self._sh_up, self._lh_up, self._ch_ice = z(s2), z(s2), z(s2)
        merged = ("tau_x_ocn", "tau_y_ocn", "q_sw_tot", "q_ns_tot", "fw_tot", "salt_flx", "q_io",
                  "T_sfc_comp", "albedo_comp", "sh_comp", "lh_comp", "taux_comp", "tauy_comp")
        self._pre = {k: z(s2) for k in merged}
        self._mg = {k: z(s2) for k in merged}
        self._fw_runoff = z(s2)
        # sea ice
        self._evp_P, self._evp_meff, self._evp_wice, self._evp_fx, self._evp_fy = (z(s2) for _ in range(5))
        self._evp_s11, self._evp_s22, self._evp_s12 = [z(s2), z(s2)], [z(s2), z(s2)], [z(s2), z(s2)]
        self._evp_u, self._evp_v = [z(s2), z(s2)], [z(s2), z(s2)]
        self._tau_x_io, self._tau_y_io = z(s2), z(s2)
        self._adv = {"ice_conc_out": z(s2), "ice_vol_out": z(s2), "snow_vol_out": z(s2), "T_ice_out": z(s3i)}
        self._th = {k: z(s2) for k in ("albedo_ice", "sh_ice", "lh_ice", "fw_io", "salt_io", "q_ocn_excess",
                                       "q_sfc_ice_out")}
        # ocean
        self._rho, self._drho_dT, self._drho_dS, self._phi_p = z(s3), z(s3), z(s3), z(s3)
        self._Kv, self._Kt, self._ghat_T, self._ghat_S = z(s3), z(s3), z(s3), z(s3)
        self._u_bc, self._v_bc = z(s3), z(s3)
        self._u_pf, self._v_pf = (z(s3), z(s3)) if self._bands else (None, None)
        self._fu_bt, self._fv_bt = z(s2), z(s2)
        self._bt_eta, self._bt_ubt, self._bt_vbt = [z(s2), z(s2)], [z(s2), z(s2)], [z(s2), z(s2)]
        self._ubt_mean, self._vbt_mean = z(s2), z(s2)
        self._ub_col, self._vb_col = z(s2), z(s2)
        self._T_mid, self._S_mid, self._w_mid = z(s3), z(s3), z(s3)
        self._T_pf, self._S_pf = (z(s3), z(s3)) if self._bands else (None, None)
        self._sfc = {k: z(sa) for k in ("T_sfc_atm", "albedo_atm", "sh_atm", "lh_atm", "taux_atm", "tauy_atm")}
        self._graphs = None
        self._graphs_runoff = None

    # -- the reference kernels, with the arguments the runtime gives them -------------------
    def _default(self, name: str, arrays: dict, scalars: dict) -> None:
        from .runtime import ROW_KERNELS
        rt = self.model.rt
        sc = dict(scalars)
        if name in ROW_KERNELS:
            sc.setdefault("j_offset", 0)
            sc.setdefault("j_end", int(sc["ny"]))
        grid, block = rt.launch_shape(name, sc)
        rt.function(name)(grid, block, tuple(rt._launch_args(name, arrays, sc)))

    # -- one step, from state ``a`` into state ``b`` ---------------------------------------------
    def _emit_step(self, a: dict, b: dict, runoff_on: bool) -> None:
        m, cp = self.model, self.cp
        g = m.geo
        ny, nx, nz, n_ice, n_atm = self.ny, self.nx, self.nz, self.n_ice, self.n_atm
        i32, f64 = np.int32, np.float64
        g2, b2, g1, b1 = self._g2, self._b2, self._g1, self._b1
        n2 = ny * nx
        oc, ice, air = a["ocean"], a["ice"], a["air"]
        oc_n, ice_n, air_n = b["ocean"], b["ice"], b["air"]
        fn, bk, pre, mg = self._fns, self._bulk, self._pre, self._mg
        dims = {"nz": nz, "ny": ny, "nx": nx}

        # 1. the air on the ocean grid, every field each step as the reference step does (a held
        # field changed in place inside ``every`` reaches the next step)
        rp, ci, w = m.a2o
        for k in ("T_atm", "q_atm", "u_atm", "v_atm"):
            self._default("coupler_remap_csr", {"x_in": air[k], "weights": w, "row_ptr": rp, "col_idx": ci,
                                                "y_out": self._air_o[k]}, {"n_rows": n2})
        for k in self._air_held:
            self._default("coupler_remap_csr", {"x_in": self._air_held[k], "weights": w, "row_ptr": rp,
                                                "col_idx": ci, "y_out": self._air_held_o[k]}, {"n_rows": n2})
        sst, sss, u_o, v_o = oc["T"][0], oc["S"][0], oc["u"][0], oc["v"][0]
        air_o = {**self._air_o, **self._air_held_o}

        # 2. bulk fluxes; the upward heat fluxes and the air-ice transfer coefficient
        self._default("coupler_bulk_ly04",
                      {"T_atm": air_o["T_atm"], "q_atm": air_o["q_atm"], "u_atm": air_o["u_atm"],
                       "v_atm": air_o["v_atm"], "p_atm": air_o["p_atm"], "swdn": air_o["swdn_atm"],
                       "lwdn": air_o["lwdn_atm"], "precip": air_o["precip_atm"], "sst_c": sst, "u_ocn": u_o,
                       "v_ocn": v_o, "tsfc_ice": ice["tsfc"], "u_ice": ice["u_ice"], "v_ice": ice["v_ice"],
                       "mask_t": g["mask_t"], **bk}, {"n": n2})
        from .model import CH_ICE_SCALE
        fn["ocean_fast_bulk_post"](g1, b1, (bk["sh_ocn"], bk["lh_ocn"], bk["ch_ice"], self._sh_up, self._lh_up,
                                            self._ch_ice, f64(CH_ICE_SCALE), i32(n2)))

        # 3. the equation of state on the second stream, beside the merge and the ice
        main = cp.cuda.get_current_stream()
        fork, eos_done = cp.cuda.Event(disable_timing=True), cp.cuda.Event(disable_timing=True)
        fork.record(main)
        self._aux.wait_event(fork)
        with self._aux:
            self._default("ocean_eos_hydrostatic",
                          {"T": oc["T"], "S": oc["S"], "H": g["H"], "dz_frac": g["dz_frac"], "mask_t": g["mask_t"],
                           "rho": self._rho, "drho_dT": self._drho_dT, "drho_dS": self._drho_dS,
                           "phi_p": self._phi_p}, {**dims, "rho0": G.RHO0, "grav": G.GRAVITY})
            eos_done.record(self._aux)
        z2 = m.zero2d

        def merge(ice_now, diag, out):
            self._default("coupler_ice_ocean_merge",
                          {"ice_conc": ice_now["ice_conc"], "tsfc_ice": ice_now["tsfc"], "u_ice": ice_now["u_ice"],
                           "v_ice": ice_now["v_ice"], "albedo_ice": diag.get("albedo_ice", z2),
                           "sh_ice": diag.get("sh_ice", z2), "lh_ice": diag.get("lh_ice", z2),
                           "tau_x_io": diag.get("tau_x_io", z2), "tau_y_io": diag.get("tau_y_io", z2),
                           "fw_io": diag.get("fw_io", z2), "salt_io": diag.get("salt_io", z2),
                           "q_ocn_excess": diag.get("q_ocn_excess", z2), "sst_c": sst, "sss_psu": sss,
                           "u_ocn": u_o, "v_ocn": v_o, "tau_x_ao": bk["tau_x_ao"], "tau_y_ao": bk["tau_y_ao"],
                           "sh_ocn": self._sh_up, "lh_ocn": self._lh_up, "q_sw_ocn": bk["q_sw_ocn"],
                           "q_ns_ocn": bk["q_ns_ocn"], "fw_ocn": bk["fw_ocn"], "mask_t": g["mask_t"], **out},
                          {"n": n2})

        merge(ice, {}, pre)   # the basal heat flux the ice is given

        # 4. sea ice: the EVP subcycles (the ice-ocean stress mean accumulated as they run),
        # then transport and thermodynamics
        fn["seaice_evp_prep_fast"](g2, b2, (ice["ice_conc"], ice["ice_vol"], ice["snow_vol"], bk["tau_x_ai"],
                                            bk["tau_y_ai"], oc["eta"], g["dx_t"], g["dy_t"], g["mask_t"],
                                            self._evp_P, self._evp_meff, self._evp_wice, self._evp_fx,
                                            self._evp_fy, i32(ny), i32(nx)))
        n_evp = m.n_evp
        dt_e = m.dt / n_evp
        alpha_e = dt_e / (0.36 * m.dt)
        u, v = ice["u_ice"], ice["v_ice"]
        s11, s22, s12 = ice["sig11"], ice["sig22"], ice["sig12"]
        for sub in range(n_evp):
            last, slot = sub == n_evp - 1, sub & 1
            n11 = ice_n["sig11"] if last else self._evp_s11[slot]
            n22 = ice_n["sig22"] if last else self._evp_s22[slot]
            n12 = ice_n["sig12"] if last else self._evp_s12[slot]
            un = ice_n["u_ice"] if last else self._evp_u[slot]
            vn = ice_n["v_ice"] if last else self._evp_v[slot]
            fn["seaice_evp_stress_fast"](g2, b2, (u, v, self._evp_P, s11, s22, s12, self._inv2dx_t, self._inv2dy_t,
                                                  self._delta_min_row, g["mask_t"], n11, n22, n12,
                                                  f64(alpha_e), f64(1.0 / (1.0 + alpha_e)), i32(ny), i32(nx)))
            fn["seaice_evp_momentum_accum_fast"](
                g2, b2, (u, v, n11, n22, n12, ice["ice_conc"], self._evp_meff, self._evp_wice, self._evp_fx,
                         self._evp_fy, u_o, v_o, self._inv2dx_t, self._inv2dy_t, self._inv_dx2_t, self._inv_dy2_t,
                         self._nu_lap_row, g["f_cor"], g["mask_t"], un, vn, self._tau_x_io, self._tau_y_io,
                         f64(1.0 / dt_e), f64(1.0 / n_evp), i32(1 if sub == 0 else 0), i32(ny), i32(nx)))
            u, v, s11, s22, s12 = un, vn, n11, n22, n12
        adv = self._adv
        self._default("seaice_advect_ridge",
                      {"ice_conc_in": ice["ice_conc"], "ice_vol_in": ice["ice_vol"], "snow_vol_in": ice["snow_vol"],
                       "T_ice_in": ice["T_ice"], "u_ice": ice_n["u_ice"], "v_ice": ice_n["v_ice"],
                       "dx_t": g["dx_t"], "dy_t": g["dy_t"], "area_t": g["area_t"], "mask_t": g["mask_t"], **adv},
                      {"dt": m.dt, "ny": ny, "nx": nx, "n_ice": n_ice})
        th = self._th
        self._default("seaice_thermo_multilayer",
                      {"ice_conc_in": adv["ice_conc_out"], "ice_vol_in": adv["ice_vol_out"],
                       "snow_vol_in": adv["snow_vol_out"], "tsfc_in": ice["tsfc"], "T_ice_in": adv["T_ice_out"],
                       "sst_ocn": sst, "sss_ocn": sss, "q_io": pre["q_io"], "q_frazil": a["q_frazil"],
                       "T_atm": air_o["T_atm"], "q_atm": air_o["q_atm"], "p_atm": air_o["p_atm"],
                       "ch_ice": self._ch_ice, "swdn": air_o["swdn_atm"], "lwdn": air_o["lwdn_atm"],
                       "snowfall": bk["snowfall"], "q_sfc_ice_in": z2, "dq_dt_ice_in": z2, "tsfc_ref_in": z2,
                       "sublim_ice_in": z2, "rain_ice_in": z2, "snow_ice_in": z2, "sh_ice_in": z2,
                       "lh_ice_in": z2, "alb_ice_in": z2, "mask_t": g["mask_t"],
                       "ice_conc_out": ice_n["ice_conc"], "ice_vol_out": ice_n["ice_vol"],
                       "snow_vol_out": ice_n["snow_vol"], "tsfc_out": ice_n["tsfc"], "T_ice_out": ice_n["T_ice"],
                       **th},
                      {"dt": m.dt, "ny": ny, "nx": nx, "n_ice": n_ice, "use_prescribed_sfc": 0})

        # 5. the merge with the new ice; the ocean pays the basal heat it gave (the pre-step q_io)
        merge(ice_n, {**th, "tau_x_io": self._tau_x_io, "tau_y_io": self._tau_y_io}, mg)
        fn["ocean_fast_qns_fix"](g1, b1, (mg["q_ns_tot"], mg["q_io"], pre["q_io"], i32(n2)))
        if runoff_on:
            fn["ocean_fast_add_runoff"](g1, b1, (mg["fw_tot"], self._runoff, self._fw_runoff, f64(G.RHO0), i32(n2)))
            fw = self._fw_runoff
        else:
            fw = mg["fw_tot"]

        # 6. the ocean: KPP after the equation of state; u and v momentum on the two streams
        main.wait_event(eos_done)
        fn["ocean_kpp_mixing_fast"](g2, b2, (oc["T"], oc["S"], oc["u"], oc["v"], self._rho, self._drho_dT,
                                             self._drho_dS, mg["tau_x_ocn"], mg["tau_y_ocn"], mg["q_sw_tot"],
                                             mg["q_ns_tot"], fw, mg["salt_flx"], g["H"], g["dz_frac"], g["f_cor"],
                                             g["mask_t"], self._Kv, self._Kt, oc_n["hbl"], self._ghat_T,
                                             self._ghat_S, i32(nz), i32(ny), i32(nx), f64(G.RHO0), f64(G.CP0),
                                             f64(G.GRAVITY)))
        fork2, v_done = cp.cuda.Event(disable_timing=True), cp.cuda.Event(disable_timing=True)
        fork2.record(main)
        self._aux.wait_event(fork2)
        with self._aux:
            fn["ocean_baroclinic_mom_v_fast"](
                g2, b2, (oc["u"], oc["v"], self._phi_p, self._Kv, mg["tau_y_ocn"], g["H"], g["dz_frac"], g["dy_t"],
                         g["dx_v"], g["f_cor"], g["mask_v"], g["face_v"], g["face_z_u"], g["face_z_v"],
                         g["strait_k_v"], self._v_bc, self._fv_bt, i32(nz), i32(ny), i32(nx), f64(m.dt),
                         f64(G.RHO0), f64(m.Ah), f64(m.cd_bot), f64(m.u_tide)))
            v_done.record(self._aux)
        fn["ocean_baroclinic_mom_u_fast"](
            g2, b2, (oc["u"], oc["v"], self._phi_p, self._Kv, mg["tau_x_ocn"], g["H"], g["dz_frac"], g["dx_t"],
                     g["dy_t"], g["f_cor"], g["mask_u"], g["face_u"], g["face_z_u"], g["face_z_v"], g["strait_k_u"],
                     self._u_bc, self._fu_bt, i32(nz), i32(ny), i32(nx), f64(m.dt), f64(G.RHO0), f64(m.Ah),
                     f64(m.cd_bot), f64(m.u_tide)))
        main.wait_event(v_done)

        # the barotropic substeps; the transport means the tracers move with accumulate as they run
        n_bt = m.n_bt_sub
        dt_bt = m.dt / n_bt
        eta, ubt, vbt = oc["eta"], oc["ubt"], oc["vbt"]
        for sub in range(n_bt):
            last, slot = sub == n_bt - 1, sub & 1
            eta_n = oc_n["eta"] if last else self._bt_eta[slot]
            ubt_n = oc_n["ubt"] if last else self._bt_ubt[slot]
            vbt_n = oc_n["vbt"] if last else self._bt_vbt[slot]
            fn["ocean_bt_step_eta_accum_fast"](
                g2, b2, (eta, ubt, vbt, g["dy_t"], g["dx_v"], g["face_u"], g["face_v"], self._inv_area_t,
                         g["mask_t"], fw, eta_n, self._ubt_mean, self._vbt_mean, f64(dt_bt), f64(dt_bt / G.RHO0),
                         f64(1.0 / n_bt), i32(1 if sub == 0 else 0), i32(ny), i32(nx)))
            fn["ocean_bt_step_uv_fast"](
                g2, b2, (ubt, vbt, eta_n, self._fu_bt, self._fv_bt, g["H"], self._inv_dx_t, self._inv_dy_v,
                         self._a_u_row, self._inv_cor_u_row, self._a_v_row, self._inv_cor_v_row, g["mask_u"],
                         g["mask_v"], g["face_u"], g["face_v"], g["strait_k_u"], g["strait_k_v"], ubt_n, vbt_n,
                         f64(dt_bt), f64(G.GRAVITY), f64(1.0 / (1.0 + dt_bt * m.r_bt)), i32(ny), i32(nx)))
            eta, ubt, vbt = eta_n, ubt_n, vbt_n

        # the polar filter on the baroclinic velocity, on the filtered rows only
        if self._bands:
            self._filter(m.polar_filter_passes, "ocean_polar_filter_vel_band_fast", (self._u_bc, self._v_bc),
                         (self._u_pf, self._v_pf), lambda src, dst: (src[0], src[1], g["alpha_row"], g["mask_u"],
                                                                     g["mask_v"], dst[0], dst[1]))
        self._default("ocean_bt_reconcile",
                      {"u_in": self._u_bc, "v_in": self._v_bc, "ubt": oc_n["ubt"], "vbt": oc_n["vbt"], "H": g["H"],
                       "dz_frac": g["dz_frac"], "mask_u": g["mask_u"], "mask_v": g["mask_v"],
                       "face_u": g["face_u"], "face_v": g["face_v"], "face_z_u": g["face_z_u"],
                       "face_z_v": g["face_z_v"], "u_out": oc_n["u"], "v_out": oc_n["v"]}, dims)

        # horizontal tracer transport in face-flux form (into arrays this step no longer reads),
        # then the vertical step
        vol_u, fT_u, fS_u = self._rho, self._drho_dT, self._drho_dS
        vol_v, fT_v, fS_v = self._phi_p, self._u_bc, self._v_bc
        fn["ocean_tracer_face_mean_fast"](g2, b2, (oc_n["u"], oc_n["v"], g["dz_frac"], g["mask_u"], g["mask_v"],
                                                   g["face_u"], g["face_v"], g["face_z_u"], g["face_z_v"],
                                                   self._ub_col, self._vb_col, i32(nz), i32(ny), i32(nx)))
        fn["ocean_tracer_face_flux_fast"](
            (g2[0], g2[1], nz), b2, (oc["T"], oc["S"], oc_n["u"], oc_n["v"], self._ub_col, self._vb_col,
                                     self._ubt_mean, self._vbt_mean, g["H"], g["dz_frac"], g["dx_t"], g["dy_t"],
                                     g["dx_v"], g["mask_t"], g["mask_u"], g["mask_v"], g["face_z_u"], g["face_z_v"],
                                     vol_u, fT_u, fS_u, vol_v, fT_v, fS_v, i32(nz), i32(ny), i32(nx), f64(m.dt),
                                     f64(m.kappa_h)))
        fn["ocean_tracer_div_w_fast"](g2, b2, (oc["T"], oc["S"], vol_u, fT_u, fS_u, vol_v, fT_v, fS_v, oc["eta"],
                                               oc_n["eta"], g["H"], g["dz_frac"], g["area_t"], g["mask_t"], fw,
                                               self._T_mid, self._S_mid, self._w_mid, i32(nz), i32(ny), i32(nx),
                                               f64(m.dt), f64(G.RHO0)))
        fn["ocean_tracer_vert_mix_fast"](g2, b2, (self._T_mid, self._S_mid, self._w_mid, oc_n["eta"], self._Kt,
                                                  self._ghat_T, self._ghat_S, mg["q_sw_tot"], mg["q_ns_tot"], fw, sst,
                                                  mg["salt_flx"], g["H"], g["dz_frac"], g["mask_t"], oc_n["T"],
                                                  oc_n["S"], b["q_frazil"], i32(nz), i32(ny), i32(nx), f64(m.dt),
                                                  f64(G.RHO0), f64(G.CP0)))
        if self._bands:
            self._filter(m.polar_filter_passes, "ocean_polar_filter_tracers_band_fast", (oc_n["T"], oc_n["S"]),
                         (self._T_pf, self._S_pf), lambda src, dst: (src[0], src[1], g["H"], oc_n["eta"],
                                                                     g["alpha_row"], g["mask_t"], g["mask_u"],
                                                                     dst[0], dst[1]))

        # 7. the composite surface to the air mesh, and the air slab's step
        rp, ci, w = m.o2a
        from .model import SURFACE_PAIRS
        for ka, kc in SURFACE_PAIRS:
            self._default("coupler_remap_csr", {"x_in": mg[kc], "weights": w, "row_ptr": rp, "col_idx": ci,
                                                "y_out": self._sfc[ka]}, {"n_rows": n_atm})
        t = m.air_targets
        self._default("slab_atm_step",
                      {"T_atm_in": air["T_atm"], "q_atm_in": air["q_atm"], "u_atm_in": air["u_atm"],
                       "v_atm_in": air["v_atm"], **self._sfc, "swdn_atm": air["swdn_atm"],
                       "lwdn_atm": air["lwdn_atm"], "T_eq_atm": t["T"], "q_eq_atm": t["q"], "u_eq_atm": t["u"],
                       "v_eq_atm": t["v"], "wet_frac_atm": m.wet_frac, "cells_on_cell": m.cells_on_cell,
                       "n_edges_on_cell": m.n_edges_on_cell, "T_atm_out": air_n["T_atm"],
                       "q_atm_out": air_n["q_atm"], "u_atm_out": air_n["u_atm"], "v_atm_out": air_n["v_atm"]},
                      {"dt": m.dt, "n_cells": n_atm, "max_edges": m.max_edges})

    def _filter(self, passes: int, kernel: str, a: tuple, b: tuple, args) -> None:
        """``passes`` passes of a band filter, alternating between ``a`` and ``b``; the result
        ends in ``a`` (rows outside the bands are never touched)."""
        fn = self._fns[kernel]
        i32 = np.int32
        nz, ny, nx = self.nz, self.ny, self.nx
        for p in range(passes):
            src, dst = (a, b) if p % 2 == 0 else (b, a)
            for j0, jc in self._bands:
                fn(((nx + 31) // 32, (jc + 3) // 4, 1), self._b2,
                   (*args(src, dst), i32(nz), i32(ny), i32(nx), i32(j0), i32(jc)))
        if passes % 2 == 1:
            for j0, jc in self._bands:
                self._fns["ocean_polar_copy_band_fast"](((nx + 31) // 32, (jc + 3) // 4, 1), self._b2,
                                                        (b[0], b[1], a[0], a[1], i32(nz), i32(ny), i32(nx),
                                                         i32(j0), i32(jc)))

    # -- graphs and runs -----------------------------------------------------------------------
    def _ensure_graphs(self, runoff_on: bool) -> None:
        if self._graphs is not None and self._graphs_runoff == runoff_on:
            return
        cp, s = self.cp, self._capture
        cp.cuda.Device().synchronize()
        with s:
            # one step outside capture first: compiles and loads everything, so the capture
            # records launches only (every kernel of the step writes each cell of its outputs,
            # land included, so what this step leaves in the buffers is never read)
            self._emit_step(self._A, self._B, runoff_on)
            s.synchronize()
            s.begin_capture()
            self._emit_step(self._A, self._B, runoff_on)
            ab = s.end_capture()
            s.begin_capture()
            self._emit_step(self._B, self._A, runoff_on)
            ba = s.end_capture()
        s.synchronize()
        self._graphs, self._graphs_runoff = (ab, ba), runoff_on

    def _load(self, state: dict) -> None:
        A = self._A
        for k in A["ocean"]:
            A["ocean"][k][...] = state["ocean"][k]
        for k in A["ice"]:
            A["ice"][k][...] = state["ice"][k]
        for k in ("T_atm", "q_atm", "u_atm", "v_atm"):
            A["air"][k][...] = state["air"][k]
        for k in self._air_held:
            self._air_held[k][...] = state["air"][k]
        A["q_frazil"][...] = state["q_frazil"]

    def fluxes(self) -> dict:
        """The surface fluxes the ocean took in the last step (the run's buffers)."""
        mg = self._mg
        return {"tau_x": mg["tau_x_ocn"], "tau_y": mg["tau_y_ocn"], "q_sw": mg["q_sw_tot"],
                "q_ns": mg["q_ns_tot"], "fw": mg["fw_tot"], "salt_flx": mg["salt_flx"]}

    def run(self, state: dict, steps: int, *, every=None, before=None) -> dict:
        """``steps`` steps from ``state`` (not changed); returns a new state. ``before(i, cur)``
        is called before step ``i`` (from 0) with the buffers that step reads (the analysed air
        is written into them there)."""
        if steps <= 0:
            return state
        m = self.model
        runoff_on = bool(m.runoff_on)
        self._ensure_graphs(runoff_on)
        self._load(state)
        runoff_seen = None
        stream = self.cp.cuda.get_current_stream()
        ab, ba = self._graphs
        cur = self._A
        for i in range(steps):
            if before is not None:
                before(i, cur)
            if runoff_on and m.runoff_field is not runoff_seen:
                # the rivers' flow as the model holds it now (set_date moves it between steps)
                self._runoff[...] = m.runoff_field
                runoff_seen = m.runoff_field
            if i % 2 == 0:
                ab.launch(stream)
                cur = self._B
            else:
                ba.launch(stream)
                cur = self._A
            if every is not None:
                every(i + 1, cur, self.fluxes())
        return m.copy_state(cur)
