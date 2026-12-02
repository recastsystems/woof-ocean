# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""Ocean grids and starting states.

``idealized(ny, nx, nz)``: a latitude-longitude C grid from 82 S to 82 N with walls at both
ends, rectangular continents, an analytic sea floor (300 to 4,500 m) and terrain-following
levels (each layer a fixed fraction of the local depth). With its analytic start (ocean at
rest, zonal temperature and salinity, polar ice) it is a test case, not the Earth.

``load_real(path)``: a real-Earth grid written by ``gpuwm-ocean init`` (bathymetry from
ETOPO 2022 and the OISST wet mask, see ``gpuwm_ocean.data``). Its first 8 bytes name the grid
program that built it (``RGRD`` and ``GRID_PROGRAM`` in four digits); a grid from an older grid
program is refused by name, with the ``gpuwm-ocean init`` line that rebuilds it.
"""
from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np

R_EARTH = 6371000.0
OMEGA = 7.292115e-5
GRAVITY = 9.80665
RHO0 = 1026.0
CP0 = 3996.0

GRIDS = {
    # name: (ny, nx, nz, atmosphere mesh level)
    "idealized-5deg": (36, 72, 12, 4),
    "idealized-1deg": (180, 360, 20, 5),
}


def idealized(ny: int = 36, nx: int = 72, nz: int = 12, lat_min: float = -82.0,
              lat_max: float = 82.0) -> dict:
    dlat = (lat_max - lat_min) / ny
    dlon = 360.0 / nx
    lat_t = lat_min + (np.arange(ny, dtype=np.float64) + 0.5) * dlat
    lon_t = (np.arange(nx, dtype=np.float64) + 0.5) * dlon
    lat_edges = lat_min + np.arange(ny + 1, dtype=np.float64) * dlat
    lon_edges = np.arange(nx + 1, dtype=np.float64) * dlon
    dlat_r, dlon_r = math.radians(dlat), math.radians(dlon)
    cos_t = np.cos(np.deg2rad(lat_t))
    cos_v = np.cos(np.deg2rad(lat_edges[1:]))
    dx_t = R_EARTH * cos_t * dlon_r
    dy_t = np.full(ny, R_EARTH * dlat_r)
    dx_v = R_EARTH * cos_v * dlon_r
    s_e = np.sin(np.deg2rad(lat_edges))
    area_t = np.broadcast_to((R_EARTH ** 2 * dlon_r * (s_e[1:] - s_e[:-1]))[:, None], (ny, nx)).copy()
    f_cor = 2.0 * OMEGA * np.sin(np.deg2rad(lat_t))

    LAT, LON = np.meshgrid(lat_t, lon_t, indexing="ij")
    land = np.zeros((ny, nx), dtype=bool)
    land |= (LAT < -68.0) | ((LAT < -63.0) & (LON > 295.0) & (LON < 305.0))
    sa0 = 282.0 + 0.35 * np.clip(LAT + 52.0, 0.0, 60.0)
    sa1 = 295.0 + 0.65 * np.clip(LAT + 52.0, 0.0, 45.0)
    land |= (LAT > -54.0) & (LAT < 11.0) & (LON > sa0) & (LON < sa1)
    na0 = 235.0 - 0.55 * np.clip(LAT - 25.0, 0.0, 45.0)
    na1 = 285.0 + 0.35 * np.clip(LAT - 25.0, 0.0, 35.0)
    land |= (LAT >= 15.0) & (LAT < 68.0) & (LON > na0) & (LON < na1)
    land |= (LAT >= 8.0) & (LAT < 20.0) & (LON > 265.0) & (LON < 282.0)
    land |= (LAT > 60.0) & (LAT < 78.0) & (LON > 312.0) & (LON < 342.0)
    land |= (LAT > -34.0) & (LAT < 35.0) & (LON > 12.0) & (LON < 48.0)
    land |= (LAT > 5.0) & (LAT < 35.0) & ((LON > 346.0) | (LON < 15.0))
    land |= (LAT >= 35.0) & (LAT < 70.0) & ((LON > 352.0) | (LON < 142.0))
    land |= (LAT >= 12.0) & (LAT < 35.0) & (LON > 68.0) & (LON < 122.0)
    land |= (LAT > -38.0) & (LAT < -12.0) & (LON > 114.0) & (LON < 153.0)
    land[0, :] = True
    land[-1, :] = True
    mask_t = (~land).astype(np.float64)
    mask_u = mask_t * np.roll(mask_t, -1, axis=1)
    mask_v = np.zeros_like(mask_t)
    mask_v[:-1, :] = mask_t[:-1, :] * mask_t[1:, :]

    s = np.linspace(0.0, 1.0, nz + 1)
    z_frac = 0.08 * s + 0.92 * s ** 2.4
    z_frac /= z_frac[-1]
    dz_frac = np.diff(z_frac)
    ridge = 900.0 * np.exp(-(((LON - 330.0) / 12.0) ** 2)) + 600.0 * np.exp(-(((LON - 245.0) / 14.0) ** 2))
    H = np.where(mask_t > 0.5, np.clip(4000.0 - ridge + 300.0 * np.sin(np.deg2rad(3.0 * LAT)), 300.0, 4500.0), 0.0)
    near = (np.roll(mask_t, 1, axis=1) + np.roll(mask_t, -1, axis=1)
            + np.roll(mask_t, 1, axis=0) + np.roll(mask_t, -1, axis=0))
    H = np.where((mask_t > 0.5) & (near < 3.5), np.minimum(H, 600.0), H)
    z_edges = z_frac * 4000.0
    return {
        "kind": "idealized", "ny": ny, "nx": nx, "nz": nz,
        "lat_t": lat_t, "lon_t": lon_t, "lat_edges": lat_edges, "lon_edges": lon_edges,
        "dx_t": dx_t, "dy_t": dy_t, "dx_v": dx_v, "area_t": area_t, "f_cor": f_cor,
        "mask_t": mask_t, "mask_u": mask_u, "mask_v": mask_v, "H": H, "dz_frac": dz_frac,
        "z_center": 0.5 * (z_edges[:-1] + z_edges[1:]), "z_edges": z_edges,
    }


def idealized_ocean_state(grid: dict) -> dict:
    """Ocean at rest with zonal temperature and salinity profiles."""
    ny, nx, nz = grid["ny"], grid["nx"], grid["nz"]
    lat = grid["lat_t"][:, None]
    m = grid["mask_t"]
    z = grid["z_center"][:, None, None]
    t_sfc = np.clip(28.5 * np.cos(np.deg2rad(lat)) ** 1.6 - 1.7, -1.75, 29.0)
    T = (1.5 + (t_sfc[None] - 1.5) * np.exp(-z / 550.0)) * m[None]
    s_sfc = 34.8 + 1.2 * np.cos(np.deg2rad(2.0 * lat)) - 1.2 * (np.abs(lat) / 90.0) ** 2
    S = (34.7 + (s_sfc[None] - 34.7) * np.exp(-z / 600.0)) * m[None]
    z3 = np.zeros((nz, ny, nx))
    z2 = np.zeros((ny, nx))
    return {"T": np.broadcast_to(T, (nz, ny, nx)).copy(), "S": np.broadcast_to(S, (nz, ny, nx)).copy(),
            "u": z3.copy(), "v": z3.copy(), "eta": z2.copy(), "ubt": z2.copy(), "vbt": z2.copy(),
            "hbl": 40.0 * m}


def idealized_ice_state(grid: dict, n_ice: int = 4) -> dict:
    """Ice poleward of 62 degrees, 0.5 to 2.3 m thick."""
    ny, nx = grid["ny"], grid["nx"]
    lat = np.broadcast_to(grid["lat_t"][:, None], (ny, nx))
    m = grid["mask_t"]
    polar = np.clip((np.abs(lat) - 62.0) / 14.0, 0.0, 1.0)
    conc = 0.92 * polar * m
    hi = np.where(conc > 1e-4, 0.5 + 1.8 * polar, 0.0)
    hs = np.where(conc > 1e-4, 0.05 + 0.25 * polar, 0.0)
    tsfc = np.where(conc > 1e-4, 271.35 - 12.0 * polar, 271.35) * m + (1.0 - m) * 273.15
    T_ice = np.zeros((n_ice, ny, nx))
    for k in range(n_ice):
        fr = (k + 0.5) / n_ice
        T_ice[k] = np.where(conc > 1e-4, (tsfc - 273.15) * (1.0 - fr) - 1.8 * fr, -1.8) * m
    z = np.zeros((ny, nx))
    return {"ice_conc": conc, "ice_vol": conc * hi, "snow_vol": conc * hs, "tsfc": tsfc, "T_ice": T_ice,
            "u_ice": z.copy(), "v_ice": z.copy(), "sig11": z.copy(), "sig22": z.copy(), "sig12": z.copy()}


#: the grid program (``gpuwm-ocean-bathy``) this release builds and reads; raised with every change
#: to the grid it makes (rust/bathy GRID_PROGRAM agrees). 1: before 0.1.0's seas-and-sills grid;
#: 2: the Mediterranean, Black and Red Seas joined at their sills, enclosed basins keep their sills;
#: 3: each face carries the open share of its width at straits narrower than a cell (FACE0001);
#: 4: surveyed straits (data/straits.tsv) override ETOPO, and the friction along a narrowed strait
#:    at its own depth (FDEP0001);
#: 5: a narrowed strait is open only as deep as its water goes: its open share on each level (FLEV0001);
#: 6: the shallowest column is :data:`H_MIN_M` (was 100 m), so shallow seas and shelves keep their depth;
#: 7: on the shelves (a pair of neighbours whose shallower column is under 200 m) the slope limit is 0.35,
#:    so a shallow sea beside deep water keeps its depth instead of taking the slope ladder;
#: 8: off the shelves the slope limit is by resolution (:data:`RX0_OFF_SHELF`: 0.10 at 0.25 degree, so the
#:    deepest levels stay hydrostatically consistent on steep slopes), the smoothing runs to convergence,
#:    every basin the grid and the source both enclose keeps its sill (the Sulu Sea at 0.25 degree), a sill
#:    held on the shelf spreads the shelf limit to its neighbours, a joined strait section is open at
#:    least 10 m deep, and a face with no 60 s water joining its two cells is open only where a joined
#:    sea's passage crosses it, and only down to that sea's sill (grid program 7 kept every such face
#:    touching a joined sea's cell open at its full depth: at 1 degree a second Gibraltar at 36.5 N, 326 m
#:    deep under the 283 m sill, through which the Mediterranean drained 0.1 Sv and never settled);
#: 9: a strait's only passage (the one open face between two seas) that the face rule left open across its
#:    width over a sill shallower than both its cells takes its joined water's width level by level and is
#:    closed below the sill: at 0.25 degree Gibraltar's face over the Camarinal Sill was a wall-to-wall
#:    section 317 m deep, 8.8 km2 against the 3.0 km2 of water that joins its cells, and the strait carried
#:    twice the published exchange; at 1 degree the Strait of Hormuz. And the strait table's ``faces`` rows,
#:    which burn nothing and give the constricted faces their path crosses the strait's section: at 0.25
#:    degree the Dover Strait's two faces round Cap Gris-Nez (its section 0.67 km2, now 1.09; ETOPO's 1.21).
#: 10: a shallow sea behind its only connection keeps its own depth: the slope limit is not held across a
#:    face that is the only way into water of mean depth under 200 m and steps down into it beyond the pair's
#:    limit, and that face is open level by level only as deep as its shallower column. Before it the
#:    smoothing climbed from the deep side up into the whole sea: at 1 degree the Sea of Azov (8-11 m in
#:    ETOPO) was 338-566 m deep behind the Kerch face, held as Black Sea water.
GRID_PROGRAM = 10
#: the slope limit rx0 off the shelves by resolution (rust/bathy RX0_DEEP and RX0_DEEP_025 agree; on the
#: shelves, where the shallower of two neighbours is under :data:`SHELF_M`, it is :data:`RX0_SHELF` at every
#: resolution)
RX0_OFF_SHELF = {"1": 0.20, "0.5": 0.20, "0.25": 0.10}
SHELF_M = 200.0
RX0_SHELF = 0.35
#: the shallowest wet column of a real grid (m; ``init --h-min``, rust/bathy H_MIN_M agrees). It was 100 m
#: before grid program 6: 86 % of the Persian Gulf's 1 degree cells (real mean depth about 35 m) sat on it.
H_MIN_M = 10.0
GRID_MAGIC = b"RGRD%04d" % GRID_PROGRAM


def _rebuild_line(case_dir: Path) -> str:
    """The ``gpuwm-ocean init`` line that rebuilds the case in ``case_dir`` (from its case.json)."""
    import json
    date, res, extra = "YYYY-MM-DD", "1", ""
    try:
        rep = json.loads((case_dir / "case.json").read_text())
        date = str(rep.get("date", date))
        res = f"{float(rep.get('res_deg', 1.0)):g}"
        if rep.get("include_air") is False:
            extra += " --ocean-only"
        if rep.get("start", "woa") != "woa" or "rtofs" in rep:
            extra += " --start rtofs"
    except (OSError, ValueError, TypeError):
        pass
    return f"gpuwm-ocean init --date {date} --res {res}{extra} --out {case_dir}"


def check_grid_program(path) -> None:
    """A SystemExit naming the rebuild when ``path`` (a grid.bin or its case folder) was built by
    another grid program than this release's; nothing when it is this release's."""
    path = Path(path)
    if path.is_dir():
        path = path / "grid.bin"
    with open(path, "rb") as f:
        head = f.read(8)
    if head == GRID_MAGIC:
        return
    if len(head) != 8 or not head.startswith(b"RGRD") or not head[4:].isdigit():
        raise ValueError(f"{path}: not a gpuwm-ocean grid file (RGRD)")
    n = int(head[4:])
    if n < GRID_PROGRAM:
        raise SystemExit(
            f"{path}: this grid was built by an older gpuwm-ocean grid program ({n}; this release's is "
            f"{GRID_PROGRAM}: the Mediterranean, Black and Red Seas are now in the 1 degree grid, joined at "
            f"their sills, the Sulu Sea keeps its sill, straits narrower than a cell carry their own "
            f"surveyed cross-section and friction, open only as deep as their water goes, and shallow seas and "
            f"shelves keep their own depth down to {H_MIN_M:g} m instead of a 100 m floor and are not "
            f"deepened by the slope limit beside deep water, off the shelves the sea floor is smoothed "
            f"by resolution so the deepest levels stay consistent on steep slopes (rx0 0.10 at 0.25 degree), "
            f"and a face is open only where water joins its two cells or a sea's passage crosses it, never "
            f"below that sea's sill, and a strait's only passage over a sill is closed below it (Gibraltar "
            f"at 0.25 degree), and a shallow sea behind its only connection keeps its own depth (the Sea "
            f"of Azov at 1 degree)), so its sea floor, its "
            f"straits and its start are not this release's. Rebuild the case: {_rebuild_line(path.parent)}")
    raise SystemExit(f"{path}: this grid was built by a newer gpuwm-ocean grid program ({n}; this "
                     f"release reads {GRID_PROGRAM}). Upgrade gpuwm-ocean, or rebuild the case with "
                     f"this one: {_rebuild_line(path.parent)}")


#: resolutions this release refuses, by name (degrees -> the one line it says)
REFUSED_RES: dict = {0.5: (
    "0.5 degree is not in gpuwm-ocean 0.1.0: below 500 m on the steep Sumatra slope a current grows along "
    "the whole margin (about 1,500 km of it at 1 to 1.34 m/s by day 15 of a run from the 2026-11-08 RTOFS "
    "start, still growing about 0.1 m/s a day; the slope limit that stops it at 0.25 degree shoals the "
    "Mediterranean at 0.5); it comes in 0.1.1. Use --res 1 or 0.25.")}


def refuse_res(res_deg: float) -> None:
    """A SystemExit naming why this release does not run ``res_deg`` degrees, if it does not."""
    for r, why in REFUSED_RES.items():
        if abs(float(res_deg) - r) < 1e-9:
            raise SystemExit(why)


def load_real(path) -> dict:
    """A real-Earth grid written by ``gpuwm-ocean init``; one from another grid program is refused
    by name (``check_grid_program``)."""
    check_grid_program(path)
    with open(path, "rb") as f:
        f.read(8)
        ny, nx, nz = struct.unpack("<III", f.read(12))

        def r(n):
            return np.frombuffer(f.read(n * 8), dtype=np.float64).copy()
        lat_t, lon_t = r(ny), r(nx)
        lat_edges, lon_edges = r(ny + 1), r(nx + 1)
        dx_t, dy_t, dx_v, f_cor = r(ny), r(ny), r(ny), r(ny)
        two = [r(ny * nx).reshape(ny, nx) for _ in range(7)]
        dz_frac, _dz_ref, z_center, z_edges = r(nz), r(nz), r(nz), r(nz + 1)
        # the open share of each face's width at straits narrower than a cell (gpuwm-ocean-bathy;
        # a grid written before it has none, and every face is open across its width)
        # every grid of this grid program carries both blocks (check_grid_program refused older ones):
        # the open share of each face, and a narrowed face's strait: its share of the face's length
        # over its section's mean depth (1/m), for the friction along it (0 elsewhere)
        if f.read(8) != b"FACE0001":
            raise ValueError(f"{path}: grid program {GRID_PROGRAM} grid without its FACE0001 block")
        face_u, face_v = r(ny * nx).reshape(ny, nx), r(ny * nx).reshape(ny, nx)
        if f.read(8) != b"FDEP0001":
            raise ValueError(f"{path}: grid program {GRID_PROGRAM} grid without its FDEP0001 block")
        kf_u, kf_v = r(ny * nx).reshape(ny, nx), r(ny * nx).reshape(ny, nx)
        # a narrowed face's open share on each level (the section's width at each level's depth,
        # zero below its deepest point); a face the block does not list is open at its share on
        # every level
        face_lev = []
        if f.read(8) != b"FLEV0001":
            raise ValueError(f"{path}: grid program {GRID_PROGRAM} grid without its FLEV0001 block")
        counts = struct.unpack("<II", f.read(8))
        cells = [np.frombuffer(f.read(4 * n), dtype="<u4").astype(np.int64) for n in counts]
        for face, c in zip((face_u, face_v), cells):
            lev = r(c.size * nz).reshape(c.size, nz).T.copy() if c.size else np.zeros((nz, 0))
            # the face's share is its levels' depth mean, summed in level order
            s = np.zeros(c.size)
            for k in range(nz):
                s = s + dz_frac[k] * lev[k]
            face.reshape(ny * nx)[c] = s
            face_lev.append({"cells": c, "levels": lev})
    area_t, mask_t, mask_u, mask_v, H, _H_raw, _elev = two
    # an open face must have water: the kernels divide by its share (a grid whose open face had levels
    # of no water went non-finite on its first step)
    for k, face, mask in (("u", face_u, mask_u), ("v", face_v, mask_v)):
        bad = (mask > 0.5) & ~(face > 0.0)
        if bad.any():
            j, i = (int(x[0]) for x in np.nonzero(bad))
            raise ValueError(f"{path}: {int(bad.sum())} open {k} faces have no open share (first at "
                             f"{lat_t[j]:.3f} N {lon_t[i]:.3f} E); rebuild the grid with gpuwm-ocean init")
    return {"kind": "real", "ny": ny, "nx": nx, "nz": nz, "lat_t": lat_t, "lon_t": lon_t,
            "lat_edges": lat_edges, "lon_edges": lon_edges, "dx_t": dx_t, "dy_t": dy_t,
            "dx_v": dx_v, "f_cor": f_cor, "area_t": area_t, "mask_t": mask_t, "mask_u": mask_u,
            "mask_v": mask_v, "H": H, "dz_frac": dz_frac, "z_center": z_center, "z_edges": z_edges,
            "face_u": face_u, "face_v": face_v, "strait_kf_u": kf_u, "strait_kf_v": kf_v,
            "face_lev_u": face_lev[0], "face_lev_v": face_lev[1]}


def face_levels(grid: dict, k: str) -> np.ndarray:
    """The open share of each ``k`` ("u" or "v") face's width on each level, (nz, ny, nx): a
    narrowed face's from the grid's level block (``face_lev_u``, ``face_lev_v``: the section's
    width at each level's depth, zero below its deepest point), every other face its share
    (``face_u``, ``face_v``; 1 on a grid without them) on every level."""
    nz, ny, nx = int(grid["nz"]), int(grid["ny"]), int(grid["nx"])
    face = np.asarray(grid.get("face_" + k, np.ones((ny, nx))), dtype=np.float64)
    out = np.broadcast_to(face, (nz, ny, nx)).copy()
    lev = grid.get("face_lev_" + k)
    if lev is not None and len(lev["cells"]):
        out.reshape(nz, ny * nx)[:, lev["cells"]] = lev["levels"]
    return out


def describe(grid: dict) -> dict:
    m = grid["mask_t"] > 0.5
    return {"kind": grid["kind"], "ny": int(grid["ny"]), "nx": int(grid["nx"]), "nz": int(grid["nz"]),
            "wet_cells": int(m.sum()), "depth_m": [float(grid["H"][m].min()), float(grid["H"][m].max())],
            "lat_range": [float(grid["lat_edges"][0]), float(grid["lat_edges"][-1])]}


def default_dir() -> Path:
    import os
    return Path(os.environ.get("GPUWM_OCEAN_DATA", Path.home() / ".cache" / "gpuwm-ocean"))


def smooth_bathymetry_haney(
    H: np.ndarray,
    mask_t: np.ndarray,
    *,
    rx0_max: float = 0.20,
    max_iters: int = 400,
    h_min: float = 100.0,
    h_max: float = 5500.0,
) -> tuple[np.ndarray, int, float]:
    """Beckmann-Haidvogel (1993) Haney slope conditioning ``rx0 = |dH| / (H1 + H2) <= rx0_max``.

    Modifies only wet cells touching an edge that exceeds ``rx0_max``; dry cells stay zero.
    """
    wet = np.asarray(mask_t) > 0.5
    h = np.where(wet, np.clip(np.asarray(H, dtype=np.float64), h_min, h_max), 0.0)
    iters = 0
    rx0_final = 0.0
    for it in range(1, int(max_iters) + 1):
        iters = it
        h_e = np.roll(h, -1, axis=1)
        wet_u = wet & np.roll(wet, -1, axis=1)
        r_u = np.where(wet_u, np.abs(h_e - h) / np.maximum(h_e + h, 1.0), 0.0)

        h_n = np.empty_like(h)
        h_n[:-1] = h[1:]
        h_n[-1] = h[-1]
        wet_v = np.zeros_like(wet)
        wet_v[:-1] = wet[:-1] & wet[1:]
        r_v = np.where(wet_v, np.abs(h_n - h) / np.maximum(h_n + h, 1.0), 0.0)

        rx0_final = float(max(float(r_u.max(initial=0.0)), float(r_v.max(initial=0.0))))
        if rx0_final <= rx0_max:
            break
        bad_u = wet_u & (r_u > rx0_max)
        bad_v = wet_v & (r_v > rx0_max)
        dh = np.zeros_like(h)
        flux_u = np.where(bad_u, 0.2 * (h_e - h), 0.0)
        dh += flux_u - np.roll(flux_u, 1, axis=1)
        flux_v = np.where(bad_v, 0.2 * (h_n - h), 0.0)
        dh[:-1] += flux_v[:-1]
        dh[1:] -= flux_v[:-1]
        h = np.where(wet, np.clip(h + dh, h_min, h_max), 0.0)
    return h, iters, rx0_final


def build_coastal_runoff_map(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    ocean_mask: np.ndarray,
    *,
    k_spread: int = 64,
) -> dict[str, np.ndarray]:
    """Precompute a conservative land-to-coastal-ocean runoff spreading map.

    Each land column routes its runoff evenly in mass across the ``k_spread`` nearest ocean
    columns (3-D unit-sphere chord distance). Spreading over a coastal plume prevents single-cell
    freshwater impulses on shallow shelves from driving salinity below the 0.1 psu floor while
    conserving total water mass to float64 rounding.
    """
    lat = np.asarray(lat_deg, dtype=np.float64)
    lon = np.asarray(lon_deg, dtype=np.float64)
    mask = np.asarray(ocean_mask, dtype=bool)
    if lat.ndim == 1 and lon.ndim == 1:
        la2, lo2 = np.meshgrid(lat, lon, indexing="ij")
    else:
        la2, lo2 = lat, lon
    own_idx = np.nonzero(mask.ravel())[0].astype(np.int64)
    land_idx = np.nonzero((~mask).ravel())[0].astype(np.int64)
    if own_idx.size == 0 or land_idx.size == 0:
        return {"land_idx": land_idx, "dst_idx": np.zeros((land_idx.size, 0), dtype=np.int64),
                "shape": np.asarray(mask.shape, dtype=np.int64)}
    k = min(int(k_spread), int(own_idx.size))

    def _xyz(a_deg: np.ndarray, b_deg: np.ndarray) -> np.ndarray:
        a, b = np.deg2rad(a_deg), np.deg2rad(b_deg)
        return np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], axis=-1)

    own_xyz = _xyz(la2.ravel()[own_idx], lo2.ravel()[own_idx])
    land_xyz = _xyz(la2.ravel()[land_idx], lo2.ravel()[land_idx])
    try:
        from scipy.spatial import cKDTree
        _, near = cKDTree(own_xyz).query(land_xyz, k=k)
        near = np.asarray(near, dtype=np.int64).reshape(land_idx.size, k)
    except ImportError:
        near = np.empty((land_idx.size, k), dtype=np.int64)
        for i0 in range(0, land_idx.size, 256):
            blk = land_xyz[i0:i0 + 256]
            # maximize dot product == minimize chord distance on unit sphere
            dots = blk @ own_xyz.T
            idx_part = np.argpartition(-dots, kth=k - 1, axis=1)[:, :k]
            near[i0:i0 + blk.shape[0]] = idx_part
    return {"land_idx": land_idx, "dst_idx": own_idx[near].astype(np.int64),
            "shape": np.asarray(mask.shape, dtype=np.int64)}


def spread_coastal_runoff(
    outflow_kg_m2: np.ndarray,
    area_m2: np.ndarray,
    runoff_map: dict[str, np.ndarray],
) -> np.ndarray:
    """Conservatively route land ``outflow_kg_m2`` onto coastal ocean columns in float64."""
    out = np.asarray(outflow_kg_m2, dtype=np.float64).ravel()
    area = np.asarray(area_m2, dtype=np.float64).ravel()
    shape = tuple(int(s) for s in runoff_map["shape"])
    land_idx = runoff_map["land_idx"]
    dst_idx = runoff_map["dst_idx"]
    routed_mass = np.zeros(out.size, dtype=np.float64)
    if land_idx.size > 0 and dst_idx.shape[1] > 0:
        k = dst_idx.shape[1]
        mass_share = np.maximum(out[land_idx], 0.0) * area[land_idx] / float(k)
        for j in range(k):
            np.add.at(routed_mass, dst_idx[:, j], mass_share)
    return (routed_mass / np.maximum(area, 1.0)).reshape(shape)
