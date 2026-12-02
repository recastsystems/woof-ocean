# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""River runoff into the ocean (experimental, off by default).

A river table has one row per river: its name, its mouth (latitude, longitude) and its mean flow
at the mouth for each calendar month (m3/s), with the row's source. The package ships one,
``dai2017`` (``gpuwm_ocean/data/rivers-dai2017.tsv``: the 921 rivers of the Dai and Trenberth
Global River Flow and Continental Discharge Dataset that have flows, NSF NCAR GDEX d551000,
CC BY 4.0; 894 of them reach the sea, 26,800 km3/yr at their mouths, about 72 % of the world's
continental discharge, 37,300 km3/yr in Dai and Trenberth 2002; the rest, from coasts no gauged
river drains, is not in it. The other 27 are tributaries the source lists with their confluence
as their mouth, marked in the table's ``joins`` column and left out, since the larger river's
mouth flow holds them). A table of your own with the same columns is named by its path.

Placement on an ocean grid (:func:`place`), the stated rule:

1. the river's mouth goes to the nearest wet cell centre (great-circle distance); a river whose
   mouth is more than ``MAX_MOUTH_KM`` from every wet cell (a sea the grid does not hold) is
   left out and listed in the placement's ``dropped``;
2. its water is spread over the wet cells joined by water (open faces) to that cell, taken in
   order of distance from it: every one within ``SPREAD_KM``, then the next nearest until the
   river adds no more than ``CAP_M_S`` (1e-5 m/s, 0.86 m a day) to any cell in its largest month;
3. every cell of a river gets the same rate (m/s): the river's flow over the cells' total area.

In the model (``runoff=`` on :class:`gpuwm_ocean.model.CoupledOceanIce`, or a case built with
``gpuwm-ocean init --runoff NAME``) the rate joins the surface freshwater flux, which is a volume
flux: the sea level rises, the water enters through the top of the column with no salt (the sea
is diluted) at the step's sea-surface temperature (the table gives no river temperatures), it
leaves an enclosed sea through its strait, and the KPP boundary layer sees its buoyancy. The monthly values are interpolated linearly in time between mid-month points.
"""
from __future__ import annotations

import datetime as _dt
import heapq
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
#: the river tables this package ships
TABLES = {"dai2017": DATA / "rivers-dai2017.tsv"}
MAX_MOUTH_KM = 400.0
SPREAD_KM = 100.0
CAP_M_S = 1.0e-5
R_EARTH_KM = 6371.0
_MONTHS = tuple(f"q{m:02d}_m3s" for m in range(1, 13))
#: mid-month day of year (non-leap) at which each month's value holds
_MID = np.array([16.0, 45.5, 75.0, 105.5, 136.0, 166.5, 197.0, 228.0, 258.5, 289.0, 319.5, 350.0])


def resolve(name) -> Path:
    """The table file a ``--runoff`` name or path means (a ValueError names the known tables)."""
    if name in TABLES:
        return TABLES[name]
    p = Path(str(name))
    if p.suffix and p.exists():
        return p
    raise ValueError(f"unknown river table {name!r}: give one of {', '.join(sorted(TABLES))} or the path "
                     f"of a table with the columns name, mouth_lat, mouth_lon, {_MONTHS[0]} ... {_MONTHS[-1]}")


def load_table(name) -> list[dict]:
    """The rows of a river table (``#`` lines are its notes; the first other line its header)."""
    path = resolve(name)
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    head = lines[0].split("\t")
    need = ("name", "mouth_lat", "mouth_lon", *_MONTHS)
    miss = [c for c in need if c not in head]
    if miss:
        raise ValueError(f"{path}: river table without the column(s) {', '.join(miss)}")
    col = {c: head.index(c) for c in head}
    rows = []
    for n, ln in enumerate(lines[1:], start=2):
        c = ln.split("\t")
        if "joins" in col and len(c) > col["joins"] and c[col["joins"]].strip():
            continue                     # a tributary the larger listed river's mouth flow holds
        q = np.array([float(c[col[m]]) for m in _MONTHS])
        if not (np.isfinite(q).all() and (q >= 0.0).all()):
            raise ValueError(f"{path}: row {n} ({c[col['name']]}): monthly flows must be finite and >= 0")
        rows.append({"name": c[col["name"]], "lat": float(c[col["mouth_lat"]]), "lon": float(c[col["mouth_lon"]]),
                     "q": q, "source": c[col["source"]] if "source" in col else str(path.name)})
    return rows


def _xyz(lat_deg, lon_deg):
    a, b = np.deg2rad(lat_deg), np.deg2rad(lon_deg)
    return np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], axis=-1)


def _km(p, q):
    return R_EARTH_KM * 2.0 * np.arcsin(np.clip(0.5 * np.linalg.norm(p - q, axis=-1), 0.0, 1.0))


def place(grid: dict, rows: list[dict], *, max_mouth_km: float = MAX_MOUTH_KM, spread_km: float = SPREAD_KM,
          cap_m_s: float = CAP_M_S) -> dict:
    """The rivers of ``rows`` on ``grid`` by the rule in the module notes.

    Returns ``monthly`` (12, ny, nx) fresh water in m/s for each calendar month, and the
    placement: each river's cells and distance (``placed``) and the rivers left out (``dropped``).
    """
    ny, nx = int(grid["ny"]), int(grid["nx"])
    wet = np.asarray(grid["mask_t"]) > 0.5
    mu, mv = np.asarray(grid["mask_u"]) > 0.5, np.asarray(grid["mask_v"]) > 0.5
    area = np.broadcast_to(np.asarray(grid["area_t"], dtype=np.float64), (ny, nx))
    LAT, LON = np.meshgrid(np.asarray(grid["lat_t"]), np.asarray(grid["lon_t"]), indexing="ij")
    xyz = _xyz(LAT, LON)
    wet_idx = np.flatnonzero(wet)
    wet_xyz = xyz.reshape(-1, 3)[wet_idx]
    monthly = np.zeros((12, ny, nx))
    placed, dropped = [], []
    for r in rows:
        if not r["q"].any():
            continue
        p = _xyz(r["lat"], r["lon"])
        dist = _km(wet_xyz, p[None])
        k0 = int(np.argmin(dist))
        if dist[k0] > max_mouth_km:
            dropped.append({"name": r["name"], "lat": r["lat"], "lon": r["lon"], "nearest_wet_km": float(dist[k0]),
                            "annual_km3": float(r["q"].mean() * 365.25 * 86400e-9)})
            continue
        seed = int(wet_idx[k0])
        need = float(r["q"].max()) / cap_m_s       # m2 the largest month needs
        sj, si = divmod(seed, nx)
        heap, seen, cells, got = [(0.0, seed)], {seed}, [], 0.0
        while heap:
            dkm, c = heapq.heappop(heap)
            if dkm > spread_km and got >= need:
                break
            cells.append(c)
            got += float(area.flat[c])
            j, i = divmod(c, nx)
            nb = []
            if mu[j, i]:
                nb.append(j * nx + (i + 1) % nx)
            if mu[j, (i - 1) % nx]:
                nb.append(j * nx + (i - 1) % nx)
            if j + 1 < ny and mv[j, i]:
                nb.append((j + 1) * nx + i)
            if j > 0 and mv[j - 1, i]:
                nb.append((j - 1) * nx + i)
            for n in nb:
                if n not in seen and wet.flat[n]:
                    seen.add(n)
                    heapq.heappush(heap, (float(_km(xyz.reshape(-1, 3)[n], xyz[sj, si])), n))
        tot = sum(float(area.flat[c]) for c in cells)
        for c in cells:
            monthly.reshape(12, -1)[:, c] += r["q"] / tot
        placed.append({"name": r["name"], "source": r["source"], "lat": r["lat"], "lon": r["lon"],
                       "mouth_km": float(dist[k0]), "cells": [int(c) for c in cells],
                       "area_km2": tot * 1e-6, "annual_km3": float(r["q"].mean() * 365.25 * 86400e-9),
                       "max_rate_m_s": float(r["q"].max() / tot)})
    return {"monthly": monthly, "placed": placed, "dropped": dropped,
            "rule": {"max_mouth_km": max_mouth_km, "spread_km": spread_km, "cap_m_s": cap_m_s}}


def at_date(monthly: np.ndarray, when) -> np.ndarray:
    """The field (ny, nx) at ``when`` (a date, datetime or 'YYYY-MM-DD...'), linear in time
    between mid-month values (the calendar wraps from December to January)."""
    if isinstance(when, str):
        when = _dt.datetime.fromisoformat(when.replace("Z", "+00:00")[:19])
    if isinstance(when, _dt.date) and not isinstance(when, _dt.datetime):
        when = _dt.datetime(when.year, when.month, when.day)
    start = _dt.datetime(when.year, 1, 1, tzinfo=when.tzinfo)
    doy = (when - start).total_seconds() / 86400.0 + 1.0      # 1.0 at 00 UTC on 1 January
    doy = min(doy, 365.0)
    mid = np.concatenate([[_MID[-1] - 365.0], _MID, [_MID[0] + 365.0]])
    vals = np.concatenate([monthly[-1:], monthly, monthly[:1]])
    k = int(np.searchsorted(mid, doy, side="right")) - 1
    w = (doy - mid[k]) / (mid[k + 1] - mid[k])
    return (1.0 - w) * vals[k] + w * vals[k + 1]


def summary(placement: dict) -> dict:
    """The placement as JSON (no fields)."""
    return {"rule": placement["rule"], "rivers_placed": len(placement["placed"]),
            "rivers_dropped": len(placement["dropped"]),
            "annual_km3_placed": float(sum(r["annual_km3"] for r in placement["placed"])),
            "annual_km3_dropped": float(sum(r["annual_km3"] for r in placement["dropped"])),
            "placed": [{k: v for k, v in r.items() if k != "cells"} | {"n_cells": len(r["cells"])}
                       for r in placement["placed"]],
            "dropped": placement["dropped"]}


def write_case(case_dir, grid: dict, name) -> dict:
    """Place the table ``name`` on a case's grid and write ``runoff.npz`` and ``runoff.json``."""
    case_dir = Path(case_dir)
    pl = place(grid, load_table(name))
    np.savez(case_dir / "runoff.npz", monthly=pl["monthly"], table=str(name))
    s = summary(pl) | {"table": str(name), "file": str(resolve(name).name)}
    (case_dir / "runoff.json").write_text(json.dumps(s, indent=1))
    return s
