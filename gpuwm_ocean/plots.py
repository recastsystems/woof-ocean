# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""Maps of a state and of a gradient, drawn by the project's Rust renderer.

The fields are written as a CF NetCDF file on the ocean grid's latitude and longitude axes (by
gpuwm's Rust classic-NetCDF writer), beside a products table that gives each field its title,
units and colour scale, and are drawn by gpuwm's renderer (``rw_wrfbatch``) through its CF door:
the same as ``gpuwm render --cf FILE.nc --variable NAME --cf-table TABLE.json``, which can redraw
any of them. Both ship in the gpuwm wheel this package depends on; no other plotting library is
used, and without the renderer the maps are refused by name.

A state gives five maps (sea-surface temperature, surface current speed, sea-ice concentration,
sea-ice thickness, sea-surface height); a gradient gives the globe and a close view of the response
box, on a scale symmetric about zero. Each map is stamped with its valid time: a real case's date
plus the simulated time, or, on the idealized grids (which have no date), 2000-01-15 plus the
simulated time (the stand-in air's day 15).

Each batch of maps (a state's five, a gradient's globe and box) prints one line on stderr; the
renderer's own lines are held back unless :data:`VERBOSE` (``--verbose``), and shown when it
fails.
"""
from __future__ import annotations

import contextlib
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

#: the idealized grids' stamp (they have no date): the stand-in air's day 15
IDEALIZED_EPOCH = "2000-01-15T00:00:00Z"

#: whether the renderer's own lines are shown (``--verbose``): its record of each map (a JSON line
#: on stdout), the device it drew on (a line on stderr for each map) and the renderer it found.
#: Off by default: each batch of maps then prints one summary line on stderr instead, and the
#: renderer's lines are shown only when it fails.
VERBOSE = False


@contextlib.contextmanager
def _renderer_output():
    """Hold what the renderer and its finder write to stdout and stderr (file descriptors 1 and
    2, which the renderer's process inherits) unless :data:`VERBOSE`; yields a function that
    returns the held text."""
    if VERBOSE:
        yield lambda: ""
        return
    sys.stdout.flush()
    sys.stderr.flush()
    with tempfile.TemporaryFile() as held:
        saved = os.dup(1), os.dup(2)
        try:
            os.dup2(held.fileno(), 1)
            os.dup2(held.fileno(), 2)

            def text():
                sys.stdout.flush()
                sys.stderr.flush()
                held.seek(0)
                return held.read().decode("utf-8", "replace")
            yield text
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(saved[0], 1)
            os.dup2(saved[1], 2)
            os.close(saved[0])
            os.close(saved[1])


def _summary(pngs: list, out: Path, t0: float, names) -> None:
    """The one line a batch of maps prints (stderr)."""
    print(f"maps: {len(pngs)} drawn under {out} in {time.perf_counter() - t0:.1f} s ({', '.join(names)})",
          file=sys.stderr, flush=True)

#: the state's products: CF variable -> (title, units, scale). A scale is ten increasing level
#: edges, or {"half_range": h} for a scale symmetric about zero. Ice under 15 % (the ice edge's
#: usual threshold) is left undrawn.
STATE_PRODUCTS = {
    "SST": ("Sea-surface temperature", "degC", {"levels": [-2, 2, 6, 10, 14, 18, 22, 26, 29, 32]}),
    "SPEED": ("Surface current speed", "m s-1", {"levels": [0, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3]}),
    "ICECONC": ("Sea-ice concentration", "1", {"levels": [0.15, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]}),
    "ICETHICK": ("Sea-ice thickness", "m", {"levels": [0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6]}),
    "SSH": ("Sea-surface height", "m", {"half_range": 1.5}),
}
STANDARD_NAMES = {"SST": ["sea_surface_temperature"], "ICECONC": ["sea_ice_area_fraction"],
                  "SSH": ["sea_surface_height_above_geoid"]}


def renderer():
    """gpuwm's Rust renderer, or a SystemExit that says why the maps cannot be drawn."""
    try:
        from gpuwm.rustwx import find_renderer
        exe = find_renderer()
    except (ImportError, OSError) as exc:
        raise SystemExit(f"maps are drawn by gpuwm's Rust renderer, which could not be loaded ({exc}); "
                         "run without maps") from exc
    if exe is None:
        raise SystemExit("maps are drawn by gpuwm's Rust renderer (rw_wrfbatch, in the gpuwm wheel), and none "
                         "was found in this environment; run without maps")
    return exe


def valid_time(start: str | None, seconds: float) -> str:
    """ISO UTC valid time: ``start`` (a date or ISO time; None for the idealized grids) plus
    ``seconds``."""
    s = (start or IDEALIZED_EPOCH).replace("Z", "")
    t0 = datetime.fromisoformat(s if "T" in s else s + "T00:00:00").replace(tzinfo=timezone.utc)
    return (t0 + timedelta(seconds=float(seconds))).strftime("%Y-%m-%dT%H:%M:%SZ")


def _row(name: str, title: str, units: str, scale: dict) -> dict:
    row = {"names": [name], "standard_names": STANDARD_NAMES.get(name, []), "product": name.lower(),
           "title": title, "default_units": units, "display_units": units, "unit_factors": {units: 1.0}}
    if "half_range" in scale:
        row["recipe"] = "temperature_difference"     # the renderer's scale symmetric about zero
    row.update(scale)
    return row


def write_cf(grid: dict, fields: dict, path: Path, valid: str) -> Path:
    """The 2-D ``fields`` (name -> array on the ocean grid; land and NaN left undrawn) as a CF
    NetCDF file on 1-D latitude and longitude axes, longitudes in -180 to 180."""
    from gpuwm.io.nc_writer_bridge import ClassicSchema
    wet = np.asarray(grid["mask_t"]) > 0.5
    lat = np.asarray(grid["lat_t"], dtype=np.float64)
    lon = (np.asarray(grid["lon_t"], dtype=np.float64) + 180.0) % 360.0 - 180.0
    order = np.argsort(lon, kind="stable")
    s = ClassicSchema()
    y, x, t = s.def_dim("lat", lat.size), s.def_dim("lon", lon.size), s.def_dim("time", 1)
    s.put_global_attr("Conventions", "CF-1.8")
    s.put_global_attr("source", "gpuwm-ocean")
    tv = s.def_var("time", "f8", (t,))
    s.put_var_attr(tv, "standard_name", "time")
    s.put_var_attr(tv, "units", "seconds since " + valid.replace("T", " ").replace("Z", ""))
    la, lo = s.def_var("lat", "f4", (y,)), s.def_var("lon", "f4", (x,))
    for v, sn, u in ((la, "latitude", "degrees_north"), (lo, "longitude", "degrees_east")):
        s.put_var_attr(v, "standard_name", sn)
        s.put_var_attr(v, "units", u)
    ids = {}
    for name in fields:
        ids[name] = s.def_var(name, "f4", (t, y, x))
        s.put_var_attr(ids[name], "coordinates", "lat lon")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with s.create(path) as w:
        w.write_var(tv, np.zeros(1))
        w.write_var(la, lat.astype(np.float32))
        w.write_var(lo, lon[order].astype(np.float32))
        for name, a in fields.items():
            a = np.where(wet, np.asarray(a, dtype=np.float64), np.nan)[:, order]
            w.write_var(ids[name], np.ascontiguousarray(a[None].astype(np.float32)))
    return path


def render(nc: Path, rows: list[dict], out_dir: Path, valid: str, bounds=None) -> list[Path]:
    """Draw each row's field of ``nc`` with gpuwm's renderer; returns the PNG files."""
    from gpuwm.rustwx import run_cf_renderer
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table = out_dir / "cf-products.json"
    table.write_text(json.dumps(rows, indent=1) + "\n")
    pngs = []
    with _renderer_output() as held:
        exe = renderer()
        for row in rows:
            name = row["names"][0]
            dest = out_dir / name.lower()
            rc = run_cf_renderer(exe, Path(nc), variable=name, out_dir=dest, valid=valid, table=table,
                                 bounds=bounds, size=(1600, 900))
            if rc != 0:
                said = held()
                raise RuntimeError(f"gpuwm's renderer failed on {name} of {nc} (exit {rc})"
                                   + (f"; it said:\n{said.rstrip()}" if said.strip() else ""))
            pngs += sorted(dest.rglob("*.png"))
    return pngs


def state_maps(grid: dict, host_state: dict, out: Path, title: str, valid: str) -> list[Path]:
    """Five maps of a state: ``out``.nc and the PNGs under ``out``/. ``title`` is added to each map's
    title (the renderer prints the valid time)."""
    oc, ice = host_state["ocean"], host_state["ice"]
    conc = np.asarray(ice["ice_conc"])
    ice_on = conc >= 0.15
    fields = {"SST": oc["T"][0], "SPEED": np.hypot(oc["u"][0], oc["v"][0]), "ICECONC": np.where(ice_on, conc, np.nan),
              "ICETHICK": np.where(ice_on, ice["ice_vol"] / np.maximum(conc, 1e-6), np.nan),
              "SSH": oc["eta"]}
    wet = np.asarray(grid["mask_t"]) > 0.5
    # a field with nothing to draw (no ice anywhere) has no map
    fields = {k: v for k, v in fields.items() if np.isfinite(np.where(wet, v, np.nan)).any()}
    out = Path(out)
    t0 = time.perf_counter()
    nc = write_cf(grid, fields, out.with_suffix(".nc"), valid)
    rows = [_row(n, f"{STATE_PRODUCTS[n][0]}, {title}", STATE_PRODUCTS[n][1], STATE_PRODUCTS[n][2]) for n in fields]
    pngs = render(nc, rows, out, valid)
    _summary(pngs, out, t0, [n.lower() for n in fields])
    return pngs


def gradient_map(grid: dict, field: np.ndarray, out: Path, title: str, region=None,
                 valid: str = IDEALIZED_EPOCH) -> list[Path]:
    """A gradient on a scale symmetric about zero: the globe, and a close view of the response box
    (``region`` = lat0, lat1, lon0, lon1) when given. The half range is the 99th percentile of the
    non-zero magnitudes (a few switch cells can be far larger); the largest is in the title."""
    wet = np.asarray(grid["mask_t"]) > 0.5
    f = np.where(wet, field, np.nan)
    nz = np.abs(f[np.isfinite(f) & (f != 0)])
    lim = float(np.percentile(nz, 99)) if nz.size else 1.0
    big = float(nz.max()) if nz.size else 0.0
    out = Path(out)
    t0 = time.perf_counter()
    nc = write_cf(grid, {"GRADIENT": f}, out.with_suffix(".nc"), valid)
    row = _row("GRADIENT", f"{title} (largest magnitude {big:.3g})", "1", {"half_range": lim if lim > 0 else 1.0})
    pngs = render(nc, [row], out / "globe", valid)
    names = ["gradient: globe"]
    if region is not None:
        la0, la1, lo0, lo1 = (float(v) for v in region)
        w, e = ((lo0 - 15.0 + 180.0) % 360.0) - 180.0, ((lo1 + 15.0 + 180.0) % 360.0) - 180.0
        if e <= w:
            e += 360.0
        bounds = f"{w:g},{e:g},{max(-90.0, la0 - 12.0):g},{min(90.0, la1 + 12.0):g}"
        pngs += render(nc, [row], out / "box", valid, bounds=bounds)
        names.append("response box")
    _summary(pngs, out, t0, names)
    return pngs
