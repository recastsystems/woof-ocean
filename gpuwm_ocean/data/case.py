# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""Build a real-Earth case: the grid and the starting state, from the files ``fetch`` wrote.

Grid (``grid.bin``): ``gpuwm-ocean-bathy`` from ETOPO 2022 and the OISST wet mask of the day,
at 1, 0.5 or 0.25 degrees, 30 terrain-following levels.

Start (``start.npz``):
- ocean temperature and salinity: WOA23 for the month (0 to 1,500 m) and the annual mean below,
  on the model's levels, the wet cells WOA has no water for filled through the model's own water
  (from WOA's water in the same sea, never across land: :mod:`.waterfill`); the OISST anomaly against the
  WOA surface value added with an e-folding depth of 30 m; floor -1.85 C;
- the ocean at rest (u = v = eta = 0), boundary-layer depth 20 m;
- or, with ``start="rtofs"`` (``init --start rtofs``, after ``fetch --analysis rtofs``), the
  ocean analysis of the day: temperature, salinity, currents, sea level and sea ice (cover and
  thickness) from NOAA's global RTOFS 00 UTC nowcast (:mod:`gpuwm_ocean.data.rtofs`),
  conservative in the horizontal and linear in depth between its layers;
- ice concentration from OISST (cells under 0.15 set to none). OISST gives no thickness, snow
  or ice temperature, so these are ASSUMED: 1.5 m of ice and 0.15 m of snow in the north,
  0.8 m and 0.05 m in the south, surface temperature min(GFS 2 m temperature, 271 K) and
  layer temperatures linear from the surface to -1.8 C;
- the air on an icosahedral mesh (10,242 cells), two ways:

  - ``air.npz``, the analysed air through the run (``air_days`` days, default 30; the default
    air of a run): NOAA GFS 2 m temperature and humidity, 10 m wind and surface pressure every 6
    hours and the 6-hour means of downward short and long wave and precipitation, from each
    day's own 00 UTC cycle (a day with no cycle yet takes the newest cycle's forecast):
    :mod:`gpuwm_ocean.data.air`;
  - the stand-in slab's air in ``start.npz``: GFS 2 m temperature and specific humidity, 10 m
    wind and surface pressure at f006, and the means of the four 6-hourly averages f006 to
    f024 of downward short and long wave and precipitation. The slab relaxes to this same state
    for the whole run (a fixed day, no diurnal or seasonal cycle).

Reads netCDF with netCDF4 (the ``[real]`` extra) and GRIB2 through gpuwm's own GRIB2 reader
(:mod:`gpuwm_ocean.data.grib`); no pygrib.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .. import grid as G
from .. import mesh as M
from ..remap import program
from . import waterfill as W

RES = {"1": 60, "0.5": 30, "0.25": 15}
#: the sea floor's slope limit rx0 by resolution (gpuwm-ocean-bathy's own defaults): at 0.25 degree 0.10, the
#: deepest of the 30 stretched levels then at rx1 2.1 (at 0.20, rx1 4.2, a near-bottom current on the Sumatra slope
#: grew past 3 m/s from day 10); at 1 and 0.5 degree 0.20 (0.10 shoals the deep basins behind held sills there: the
#: eastern Mediterranean to 909 m at 1 degree); on the shelves 0.35 at every resolution (grid program 8)
RX0_DEFAULT = G.RX0_OFF_SHELF


def _alone(a: np.ndarray, lonely: np.ndarray, wet: np.ndarray) -> np.ndarray:
    """Cells of ``lonely`` (wet cells whose water holds none of the source's: a lake or a basin the
    source has no water in) take the mean of the field over the other wet cells at that level."""
    have = wet & np.isfinite(a) & ~lonely
    return np.where(lonely, a[have].mean() if have.any() else 0.0, a)


#: e-folding depth (m) of the observed-SST blend into the top of a start's profile
SURFACE_EFOLD_M = 30.0


def oisst_surface(T: np.ndarray, sst: np.ndarray, zc: np.ndarray, wet: np.ndarray):
    """The day's observed SST blended into the top of a temperature profile: the difference at
    the top level, decaying as exp(-z / 30 m) below it (the rule of both starts). Returns the new
    temperature and the top-level difference (OISST less the profile)."""
    dT = (sst - T[0]) * wet
    return np.maximum(T + dT[None] * np.exp(-zc / SURFACE_EFOLD_M), -1.85) * wet[None], dT


def _woa(path: Path, var: str):
    import netCDF4
    with netCDF4.Dataset(str(path)) as d:
        d.set_auto_maskandscale(True)
        a = np.ma.filled(d.variables[var][0].astype(np.float64), np.nan)
        dep = np.asarray(d.variables["depth"][:], dtype=np.float64)
    return np.roll(a, 180, axis=2), dep    # longitudes -179.5.. -> 0.5..


def _levels(field, dep, zc, wet, rep, east=None, north=None, report=None):
    """WOA's standard depths (``field``: depths, 180, 360) on the model's cells and levels. Each
    depth goes to the model's grid (each model cell takes the WOA cell holding it); a wet cell
    WOA has no water for at that depth takes WOA's water at that depth nearest it through the
    model's water (:mod:`.waterfill`: in the same sea or through the straits the model opens, never
    across land), or else the value above it in its own column; linear in depth to the model's
    levels."""
    nd = len(dep)
    ny, nx = wet.shape
    if east is None:
        east, north = W.faces(wet)
    zbot = zc[-1]
    filled = np.empty((nd, ny, nx))
    lonely = np.zeros((ny, nx), dtype=bool)
    for k in range(nd):
        f = field[k]
        if rep > 1:
            f = np.repeat(np.repeat(f, rep, axis=0), rep, axis=1)
        ok = np.isfinite(f) & wet
        need = wet if k == 0 else wet & (dep[k - 1] <= zbot)      # the columns that read this depth
        v, _ = W.fill2(np.nan_to_num(f), ok, need, east, north, wet)
        if k == 0:
            lonely = wet & ~np.isfinite(v)
        else:
            v = np.where(np.isfinite(v), v, filled[k - 1])
        filled[k] = _alone(v, lonely & need, wet) if lonely.any() else v
    if report is not None:
        report["cells_without_source_water_in_their_sea"] = int(lonely.sum())
    filled = np.where(np.isfinite(filled), filled, 0.0)
    i1 = np.clip(np.searchsorted(dep, zc), 1, nd - 1)
    i0 = i1 - 1
    w = np.clip((zc - dep[i0]) / (dep[i1] - dep[i0]), 0.0, 1.0)
    v0 = np.take_along_axis(filled, i0, axis=0)
    v1 = np.take_along_axis(filled, i1, axis=0)
    return np.where(wet[None], v0 * (1.0 - w) + v1 * w, 0.0)


def _gfs(path: Path, short: str, step_type=None):
    """One GFS 1 degree field (rows 90N..90S, columns 0..359E) by its short name; ``step_type="avg"``
    asks for a time average (the radiation and precipitation means), which the short name's table
    entry carries (:data:`gpuwm_ocean.data.grib.GFS_FIELDS`)."""
    from . import grib
    if step_type == "avg" and grib.GFS_FIELDS[short][5] != 8:
        raise KeyError(f"{Path(path).name}: {short} is not a time average")
    return grib.field(path, short)


def _bilinear(a, lat_deg, lon_deg):
    """GFS 1-degree field (rows 90N..90S, columns 0..359E) at points."""
    fy = 90.0 - lat_deg
    j0 = np.clip(np.floor(fy).astype(int), 0, 179)
    wy = fy - j0
    lon = np.mod(lon_deg, 360.0)
    i0 = np.floor(lon).astype(int) % 360
    i1 = (i0 + 1) % 360
    wx = lon - np.floor(lon)
    return ((1 - wy) * ((1 - wx) * a[j0, i0] + wx * a[j0, i1])
            + wy * ((1 - wx) * a[j0 + 1, i0] + wx * a[j0 + 1, i1]))


def _rtofs_start(src: Path, g: dict, f: int, zc: np.ndarray, wet: np.ndarray, north: np.ndarray, log):
    """The model's start from the converted RTOFS analysis (see :mod:`gpuwm_ocean.data.rtofs`)."""
    from . import rtofs as RT
    an = RT.load(src)
    ny, nx = wet.shape
    fe, fn = W.faces(wet, g["mask_u"], g["mask_v"])     # open faces (``north`` is the hemisphere here)
    lev = RT.to_levels(an, f, zc, wet, faces=(fe, fn))
    # a wet column no water of the analysis reaches through the model's water (to_levels leaves it NaN)
    lonely = wet & ~np.isfinite(lev["T"][0])

    def fill3(a, at_rest=False):
        out = np.empty_like(a)
        for k in range(a.shape[0]):
            out[k] = a[k] if not lonely.any() else (np.where(lonely, 0.0, a[k]) if at_rest
                                                    else _alone(a[k], lonely, wet))
        return np.where(wet[None], np.nan_to_num(out), 0.0)

    T, S = fill3(lev["T"]), fill3(lev["S"])
    uc, vc = fill3(lev["u"], True), fill3(lev["v"], True)
    H, dzf = g["H"], np.asarray(g["dz_frac"])
    mu, mv = g["mask_u"] > 0.5, g["mask_v"] > 0.5
    u = 0.5 * (uc + np.roll(uc, -1, axis=2)) * mu[None]
    jp = np.minimum(np.arange(ny) + 1, ny - 1)
    v = 0.5 * (vc + vc[:, jp, :]) * mv[None]
    Hu = 0.5 * (H + np.roll(H, -1, axis=1))
    Hv = 0.5 * (H + H[jp, :])
    ubt = Hu * np.tensordot(dzf, u, axes=1) * mu
    vbt = Hv * np.tensordot(dzf, v, axes=1) * mv
    A = an["area"]
    ssh, _ = RT.block(np.asarray(an["ssh"], dtype=np.float64), A, f)
    eta, _ = W.fill2(np.nan_to_num(ssh), np.isfinite(ssh) & wet, wet, fe, fn)
    eta = np.where(wet & np.isfinite(eta), eta, 0.0)
    area = g["area_t"] * wet
    eta = (eta - (eta * area).sum() / area.sum()) * wet      # the model's mean sea level is zero
    c, _ = RT.block(np.asarray(an["ice_conc"], dtype=np.float64), A, f)
    th, _ = RT.block(np.asarray(an["ice_thick"], dtype=np.float64),
                     A * np.nan_to_num(np.asarray(an["ice_conc"], dtype=np.float64)), f)
    conc = np.clip(np.where(wet, np.nan_to_num(c), 0.0), 0.0, 1.0)
    ice_source = "RTOFS sea ice"
    if "nsidc_ok" in an:
        # the observed concentration (NSIDC G02202 v6) where it has a value; RTOFS's elsewhere
        ok = an["nsidc_ok"].astype(np.float64)
        nc, nw = RT.block(np.where(ok > 0, np.asarray(an["nsidc_conc"], dtype=np.float64), np.nan), np.ones_like(ok), f)
        conc = np.where(wet & (nw > 0), np.clip(np.nan_to_num(nc), 0.0, 1.0), conc)
        ice_source = "NOAA/NSIDC G02202 v6 concentration, RTOFS thickness"
    conc[conc < 0.15] = 0.0
    hi = np.where(np.isfinite(th) & (th > 0), th, np.where(north, 1.5, 0.8))
    rep = {"T_surface_range_C": [float(T[0][wet].min()), float(T[0][wet].max())],
           "max_speed_m_s": float(np.sqrt(uc[0] ** 2 + vc[0] ** 2)[wet].max()),
           "eta_range_m": [float(eta[wet].min()), float(eta[wet].max())],
           "cells_filled_from_neighbours_at_their_depth": lev["filled_fraction"],
           "cells_without_source_water_in_their_sea": int(lonely.sum()),
           "ice_source": ice_source}
    log(f"rtofs start: {rep}")
    return T, S, u, v, eta, ubt, vbt, conc, hi, rep


def build_case(
    date: str,
    res: str,
    data_dir,
    out_dir,
    *,
    mesh_level: int = 5,
    include_air: bool = True,
    rx0_max: float | None = None,
    polar_cap_lat: float = 82.0,
    h_min: float | None = None,
    start: str = "woa",
    surface: str = "oisst",
    air_days: float = 30.0,
    log=print,
) -> dict:
    from ..grid import refuse_res
    if res in RES:
        refuse_res(float(res))                 # before any download or file is read
    import netCDF4
    if res not in RES:
        raise SystemExit("res must be 1, 0.5 or 0.25")
    if rx0_max is None:
        rx0_max = RX0_DEFAULT[res]
    start_kind = start  # the name 'start' is reused below for the state written to start.npz
    if start_kind not in ("woa", "rtofs"):
        raise SystemExit("start must be woa (climatology under the day's OISST) or rtofs (the day's analysis)")
    if surface not in ("oisst", "rtofs") or (surface == "rtofs" and start_kind != "rtofs"):
        raise SystemExit("surface must be oisst (the day's OISST blended into the top of the start, the default) "
                         "or, with --start rtofs only, rtofs (the analysis's own surface)")
    h_min = G.H_MIN_M if h_min is None else float(h_min)
    if not h_min > 0.0:
        raise SystemExit(f"h_min must be a depth above 0 m, got {h_min:g}")
    ymd = date.replace("-", "")
    root, out = Path(data_dir), Path(out_dir)
    src, fixed = root / "dated" / ymd, root / "fixed"
    out.mkdir(parents=True, exist_ok=True)
    month = int(date[5:7])
    rep: dict = {"date": date, "res_deg": float(res), "sources": json.loads((src / "manifest.json").read_text())}

    # OISST (0.25 degree): wet mask, SST and ice on the model grid
    with netCDF4.Dataset(str(src / "oisst.nc")) as o:
        o.set_auto_maskandscale(True)
        sst = np.ma.filled(o.variables["sst"][0, 0].astype(np.float64), np.nan)
        ice = np.ma.filled(o.variables["ice"][0, 0].astype(np.float64), np.nan)
    wet025 = np.isfinite(sst)
    f = {"1": 4, "0.5": 2, "0.25": 1}[res]
    ny, nx = 720 // f, 1440 // f

    def agg(a, valid):
        a4 = np.where(valid, a, 0.0).reshape(ny, f, nx, f)
        n4 = valid.reshape(ny, f, nx, f).sum(axis=(1, 3))
        return a4.sum(axis=(1, 3)) / np.maximum(n4, 1), n4

    sst_g, nwet = agg(np.nan_to_num(sst), wet025)
    ice_g, _ = agg(np.nan_to_num(ice), wet025)
    oisst_mask = (nwet >= max(1, (f * f) // 2)).astype(np.uint8)

    # grid by gpuwm-ocean-bathy
    with tempfile.TemporaryDirectory(prefix="gpuwm-ocean-case-") as td:
        with netCDF4.Dataset(str(fixed / "ETOPO_2022_v1_60s_N90W180_bed.nc")) as e:
            lat_e = np.asarray(e.variables["lat"][:])
            z = np.asarray(e.variables["z"][:], dtype=np.float32)
        if lat_e[0] < lat_e[-1]:
            z = z[::-1]
        if z.shape != (10800, 21600):
            raise SystemExit(f"unexpected ETOPO shape {z.shape}")
        raw = Path(td) / "etopo_ns.f32"
        z.astype("<f4").tofile(raw)
        del z
        mfile = Path(td) / "oisst_mask.u8"
        oisst_mask.tofile(mfile)
        subprocess.run([str(program("gpuwm-ocean-bathy")), "--res", res, "--etopo-f32", str(raw),
                        "--oisst-mask", str(mfile), "--rx0-max", f"{float(rx0_max):g}",
                        "--polar-cap-lat", f"{float(polar_cap_lat):g}", "--h-min", f"{h_min:g}",
                        "--straits", str(Path(__file__).resolve().parent / "straits.tsv"),
                        "--out-bin", str(out / "grid.bin"),
                        "--out-json", str(out / "bathy.json")], check=True, stdout=subprocess.DEVNULL)
    g = G.load_real(out / "grid.bin")
    rep["grid"] = json.loads((out / "bathy.json").read_text())
    log(f"grid: {G.describe(g)}")
    nz = int(g["nz"])
    wet = g["mask_t"] > 0.5
    zf = np.concatenate([[0.0], np.cumsum(g["dz_frac"])])
    zc = (0.5 * (zf[:-1] + zf[1:]))[:, None, None] * g["H"][None]

    # WOA23 -> levels
    tm, dm = _woa(fixed / f"woa23_decav91C0_t{month:02d}_01.nc", "t_an")
    ta, da = _woa(fixed / "woa23_decav91C0_t00_01.nc", "t_an")
    sm, _ = _woa(fixed / f"woa23_decav91C0_s{month:02d}_01.nc", "s_an")
    sa, _ = _woa(fixed / "woa23_decav91C0_s00_01.nc", "s_an")
    deep = da > dm[-1]
    rfac = {"1": 1, "0.5": 2, "0.25": 4}[res]
    fe, fn = W.faces(wet, g["mask_u"], g["mask_v"])     # the open faces between wet cells
    fill_rep: dict = {}
    T = _levels(np.concatenate([tm, ta[deep]]), np.concatenate([dm, da[deep]]), zc, wet, rfac, fe, fn, fill_rep)
    S = _levels(np.concatenate([sm, sa[deep]]), np.concatenate([dm, da[deep]]), zc, wet, rfac, fe, fn)
    # OISST at the wet cells it has no water in (the model opens straits): through the model's
    # water; a cell none reaches keeps its start's own surface
    sst_f, _ = W.fill2(sst_g, (nwet > 0) & wet, wet, fe, fn)
    rep["start_fill"] = {"rule": "through the model's own water at each depth, never across land",
                         "woa_cells_without_source_water_in_their_sea": fill_rep[
                             "cells_without_source_water_in_their_sea"],
                         "oisst_cells_without_oisst_water_in_their_sea": int((wet & ~np.isfinite(sst_f)).sum())}
    S = S * wet[None]

    # ice (thickness, snow and temperatures assumed)
    lat2 = np.broadcast_to(g["lat_t"][:, None], (ny, nx))
    conc = np.clip(np.where(wet, ice_g, 0.0), 0.0, 1.0)
    conc[conc < 0.15] = 0.0
    north = lat2 > 0
    hi, hs = np.where(north, 1.5, 0.8), np.where(north, 0.15, 0.05)
    u3 = v3 = None
    eta0 = ubt0 = vbt0 = np.zeros((ny, nx))
    if start_kind == "rtofs":
        T, S, u3, v3, eta0, ubt0, vbt0, conc, hi, rrep = _rtofs_start(src, g, f, zc, wet, north, log)
        rep["rtofs"] = rrep
    # the day's observed SST at the top of the start (both starts; --surface rtofs keeps RTOFS's own)
    rep["surface"] = surface
    if surface == "oisst":
        T, dT = oisst_surface(T, np.where(np.isfinite(sst_f), sst_f, T[0]), zc, wet)
        rep[f"oisst_minus_{start_kind}_surface_rms_C"] = float(np.sqrt(np.mean(dT[wet] ** 2)))

    if include_air:
        # GFS -> mesh cells and ocean grid (standalone air slab mode)
        mesh = M.icosahedral(mesh_level)
        latc, lonc = np.rad2deg(mesh["lat"]), np.rad2deg(mesh["lon"])
        f6 = src / "gfs.t00z.pgrb2.1p00.f006"
        fields = {"T_atm": _gfs(f6, "2t"), "q_atm": _gfs(f6, "2sh"), "u_atm": _gfs(f6, "10u"),
                  "v_atm": _gfs(f6, "10v"), "p_atm": _gfs(f6, "sp")}
        fs = [src / f"gfs.t00z.pgrb2.1p00.f{h:03d}" for h in (6, 12, 18, 24)]
        fields["swdn_atm"] = np.mean([_gfs(p, "sdswrf", "avg") for p in fs], axis=0)
        fields["lwdn_atm"] = np.mean([_gfs(p, "sdlwrf", "avg") for p in fs], axis=0)
        fields["precip_atm"] = np.mean([_gfs(p, "prate", "avg") for p in fs], axis=0)
        air = {k: _bilinear(v, latc, lonc) for k, v in fields.items()}
        LAT, LON = np.meshgrid(g["lat_t"], g["lon_t"], indexing="ij")
        t2 = _bilinear(fields["T_atm"], LAT, LON)
        tsfc = np.where(conc > 0, np.minimum(t2, 271.0), 271.35) * wet + (1 - wet) * 273.15
        tsfc_desc = "min(GFS 2 m T, 271 K)"
        mesh_name = mesh["name"]
    else:
        # Ocean+sea-ice only case for coupling to an external atmosphere (no GFS air needed)
        air = None
        tsfc = np.where(conc > 0, np.where(north, 266.15, 270.15), 271.35) * wet + (1 - wet) * 273.15
        tsfc_desc = "assumed 266.15 K north / 270.15 K south over ice (overridden by coupled atmosphere)"
        mesh_name = "external-atmosphere"
    n_ice = 4
    T_ice = np.zeros((n_ice, ny, nx))
    for k in range(n_ice):
        fr = (k + 0.5) / n_ice
        T_ice[k] = np.where(conc > 0, (tsfc - 273.15) * (1 - fr) - 1.8 * fr, -1.8) * wet
    z2 = np.zeros((ny, nx))
    start = {f"ocean_{k}": v for k, v in {"T": T, "S": S,
                                           "u": np.zeros_like(T) if u3 is None else u3,
                                           "v": np.zeros_like(T) if v3 is None else v3,
                                           "eta": eta0, "ubt": ubt0, "vbt": vbt0, "hbl": 20.0 * wet}.items()}
    start.update({f"ice_{k}": v for k, v in {"ice_conc": conc, "ice_vol": conc * hi, "snow_vol": conc * hs,
                                             "tsfc": tsfc, "T_ice": T_ice, "u_ice": z2, "v_ice": z2,
                                             "sig11": z2, "sig22": z2, "sig12": z2}.items()})
    if air is not None:
        start.update({f"air_{k}": v for k, v in air.items()})
        start["mesh_level"] = np.asarray(mesh_level)
    np.savez(out / "start.npz", **start)
    (out / "air.npz").unlink(missing_ok=True)
    if air is not None and air_days > 0:
        from . import air as A
        plan = A.fetch(date, air_days, root, log=log)
        rep["air"] = A.write_case_air(out, plan, root, mesh)
        log(f"air: {json.dumps(rep['air'])}")
    area = g["area_t"]
    rep.update({"wet_cells": int(wet.sum()), "nz": nz, "mesh": mesh_name,
                "include_air": bool(include_air),
                "rx0_max": float(rx0_max), "polar_cap_lat": float(polar_cap_lat), "h_min_m": h_min,
                "ice_area_1e12_m2": float((conc * area).sum() / 1e12),
                "nh_ice_extent_1e12_m2": float((area * (wet & north & (conc >= 0.15))).sum() / 1e12),
                "sh_ice_extent_1e12_m2": float((area * (wet & (~north) & (conc >= 0.15))).sum() / 1e12),
                "sst_range_C": [float(T[0][wet].min()), float(T[0][wet].max())],
                "air_T_range_K": ([float(air["T_atm"].min()), float(air["T_atm"].max())] if air is not None else None),
                "start": start_kind,
                "assumed": ({"ocean_interior_TS": "WOA23 monthly climatology (0-1500 m) + annual below (not a dated 3-D analysis)",
                             "surface_sst_blend": "daily OISST v2.1 anomaly blended with 30 m e-folding depth",
                             "ocean_velocity_and_ssh": "started from rest (u = v = ubt = vbt = eta = 0, hbl = 20 m)",
                             "ice_concentration": "daily OISST v2.1 ice fraction (>= 0.15 mask)",
                             "ice_thickness_m": {"north": 1.5, "south": 0.8}} if start_kind == "woa" else
                            {"ocean_TS_velocity_ssh": "NOAA global RTOFS 00 UTC nowcast of the day (an analysis)",
                             "ice_concentration_and_thickness": "NOAA/NSIDC G02202 v6 concentration of the day "
                                                                "where it has a value, else RTOFS (>= 0.15 mask); "
                                                                "RTOFS thickness, assumed 1.5 / 0.8 m where RTOFS has none",
                             "boundary_layer_depth_m": 20.0}) | {
                            "snow_m": {"north": 0.15, "south": 0.05},
                            "ice_surface_temperature": tsfc_desc,
                            "ice_layer_temperature": "linear from the surface to -1.8 C"}})
    (out / "case.json").write_text(json.dumps(rep, indent=2))
    return rep
