# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""An ocean analysis start from NOAA's Real-Time Ocean Forecast System (global RTOFS).

The 00 UTC nowcast of the start day (``rtofs_glo.t00z.n00.archv``: temperature, salinity, layer
thickness and currents on RTOFS's 1/12 degree grid and its 41 hybrid layers), its sea-surface
height (``rtofs_glo_2ds_n000_diag.nc``) and its sea ice (``rtofs_glo_2ds_n000_ice.nc``), from the
NOAA Open Data Dissemination bucket ``noaa-nws-rtofs-pds`` (US government data; no login).

``convert`` puts it on the 0.25 degree grid of OISST, conservatively: each source cell goes to
the 0.25 degree cell holding its centre, weighted by its area, and a layer's temperature,
salinity and currents by its area times its thickness (so a layer's heat, salt and momentum
content are kept). ``gpuwm_ocean.data.case`` takes it from there to the model's grid and levels.
Currents are turned from RTOFS's grid directions to east and north, and are the layer velocity
plus the barotropic one.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

import numpy as np

BUCKET = "https://noaa-nws-rtofs-pds.s3.amazonaws.com/rtofs.{ymd}/{name}"
FILES = ("rtofs_glo.t00z.n00.archv.b", "rtofs_glo_2ds_n000_diag.nc", "rtofs_glo_2ds_n000_ice.nc",
         "rtofs_glo.t00z.n00.archv.a.tgz")
ONEM = 9806.0          # RTOFS pressure units per metre (thickness and sea level are stored as g x m)
HUGE = 1.0e20          # RTOFS marks land with 2^100
R_EARTH = 6371000.0
NY, NX, RES = 720, 1440, 0.25
OUT = "rtofs_0p25"     # the converted analysis folder beside the source files
#: the converted folder's layout; a folder of another layout is converted again
FORMAT = "zbins-1"
#: the fixed depth bins (m) the layers are remapped to before the model's levels: 5 m to 100 m,
#: 25 m to 500 m, 50 m to 1,500 m, 100 m to 3,000 m, 250 m to 6,500 m (water below is not used;
#: the model's sea floor is at most 5,500 m)
Z_EDGES = np.concatenate([np.arange(0.0, 100.0, 5.0), np.arange(100.0, 500.0, 25.0),
                          np.arange(500.0, 1500.0, 50.0), np.arange(1500.0, 3000.0, 100.0),
                          np.arange(3000.0, 6750.0, 250.0)])
#: NOAA/NSIDC Climate Data Record of Passive Microwave Sea Ice Concentration, Version 6 (G02202),
#: daily 25 km polar stereographic files: public HTTPS, no login; cite Meier et al. (2026),
#: doi:10.7265/b18j-z797 (the full citation is in NOTICE).
NSIDC = ("https://noaadata.apps.nsidc.org/NOAA/G02202_V6/{hemi}/daily/{year}/"
         "sic_ps{tag}25_{ymd}_{sensor}_v06r00.nc")
NSIDC_SENSORS = ("am2", "f17", "f18", "n07")


def read_b(path: Path):
    """The records of an RTOFS archive's ``.b`` file, in order: [(field, layer)], and idm, jdm."""
    lines = Path(path).read_text().splitlines()
    dims, recs = {}, []
    for ln in lines:
        if "'idm" in ln or "'jdm" in ln:
            dims[ln.split("'")[1].strip()] = int(ln.split()[0])
        elif "=" in ln and not ln.lstrip().startswith(("'",)) and len(ln.split("=")[1].split()) >= 5 \
                and "'" not in ln:
            name = ln.split("=")[0].strip()
            k = int(ln.split("=")[1].split()[2])
            recs.append((name, k))
    return recs, dims["idm"], dims["jdm"]


def target_index(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """The 0.25 degree OISST cell (row from 90 S, column from 0 E) holding each point, flat."""
    j = np.clip(np.floor((lat + 90.0) / RES).astype(np.int64), 0, NY - 1)
    i = np.floor(np.mod(lon, 360.0) / RES).astype(np.int64) % NX
    return (j * NX + i).astype(np.int64)


def _unit(lat, lon):
    la, lo = np.deg2rad(lat), np.deg2rad(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)


def cell_geometry(lat: np.ndarray, lon: np.ndarray):
    """Area (m2) of each cell of a curvilinear grid periodic in its first (last-axis) index, from
    its neighbours' centres, and the
    direction of its first index (the angle from east, radians), for turning grid-relative
    velocities to east and north."""
    p = _unit(lat.astype(np.float64), lon.astype(np.float64))
    di = 0.5 * (np.roll(p, -1, axis=1) - np.roll(p, 1, axis=1))   # the grid is periodic in its first index
    dj = np.gradient(p, axis=0)
    area = np.linalg.norm(np.cross(di, dj), axis=-1) * R_EARTH ** 2
    la, lo = np.deg2rad(lat), np.deg2rad(lon)
    east = np.stack([-np.sin(lo), np.cos(lo), np.zeros_like(lo)], axis=-1)
    north = np.stack([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)], axis=-1)
    angle = np.arctan2((di * north).sum(-1), (di * east).sum(-1))
    return area, angle


def rotate(u, v, angle):
    """Grid-relative (u along the first index) to east and north."""
    c, s = np.cos(angle), np.sin(angle)
    return u * c - v * s, u * s + v * c


class Binner:
    """Area-weighted sums of source cells into the 0.25 degree cells holding them (``shape``: the
    target grid, OISST's 0.25 degree grid unless a test gives another)."""

    def __init__(self, idx: np.ndarray, area: np.ndarray, shape: tuple | None = None):
        self.idx, self.area = idx, area
        self.shape = (NY, NX) if shape is None else tuple(shape)
        self.n = int(np.prod(self.shape))

    def sum(self, w: np.ndarray, ok: np.ndarray) -> np.ndarray:
        return np.bincount(self.idx[ok], weights=w[ok], minlength=self.n).reshape(self.shape)


class ZBins:
    """RTOFS's layers, cell by cell, remapped conservatively onto the fixed depth bins
    :data:`Z_EDGES` and summed into the target cells: per bin, the water volume and the
    volume-weighted fields. So every target cell is an average over the source water at the same
    depth. (Averaging layer by layer instead, with the layers' mean thicknesses as their depths,
    puts the water of a cell's deep part at the depth of the cell's mean layer thickness: in a
    cell that is half shelf and half slope, deep water comes up to half its depth, and the model's
    water deeper than the cell's mean depth took the deepest layer's water all the way down. The
    1 degree start of 2026-11-08 had 697 such columns, and the density contrasts at the coasts
    drove vertical velocities of 1e-3 m/s there.)

    Add the layers top to bottom with :meth:`add`; :meth:`result` gives the converted fields."""

    def __init__(self, binner: Binner, edges=None, names=("T", "S", "u", "v")):
        self.b = binner
        self.e = np.asarray(Z_EDGES if edges is None else edges, dtype=np.float64)
        nb = self.e.size - 1
        self.top = None
        self.vol = np.zeros((nb, binner.n))
        self.acc = {k: np.zeros((nb, binner.n)) for k in names}

    def add(self, thk: np.ndarray, vals: dict, ok: np.ndarray):
        """The next layer down: thickness ``thk`` (m) and the fields ``vals`` (name -> array) of
        each source cell; cells where ``ok`` is false hold no water in this layer."""
        h = np.where(ok, np.nan_to_num(np.asarray(thk, dtype=np.float64)), 0.0)
        top = np.zeros_like(h) if self.top is None else self.top
        bot = top + h
        sel = np.nonzero((h > 0.0) & (top < self.e[-1]))[0]
        if sel.size:
            nb = self.e.size - 1
            t, bt = top[sel], np.minimum(bot[sel], self.e[-1])
            # every (cell, bin) pair the layer overlaps, flattened: one sum per field per layer
            b0 = np.clip(np.searchsorted(self.e, t, side="right") - 1, 0, nb - 1)
            b1 = np.clip(np.searchsorted(self.e, bt, side="left") - 1, 0, nb - 1)
            cnt = b1 - b0 + 1
            cell = np.repeat(np.arange(sel.size), cnt)
            b = np.repeat(b0, cnt) + (np.arange(cell.size) - np.repeat(np.cumsum(cnt) - cnt, cnt))
            ov = np.minimum(bt[cell], self.e[b + 1]) - np.maximum(t[cell], self.e[b])
            m = ov > 0.0
            cell, b, ov = cell[m], b[m], ov[m]
            w = self.b.area[sel][cell] * ov
            lo, hi = int(b.min()), int(b.max()) + 1          # only the bins this layer touches
            key = (b - lo) * self.b.n + self.b.idx[sel][cell]
            size = (hi - lo) * self.b.n
            self.vol[lo:hi] += np.bincount(key, weights=w, minlength=size).reshape(hi - lo, self.b.n)
            for k in self.acc:
                v = np.asarray(vals[k], dtype=np.float64)[sel][cell]
                self.acc[k][lo:hi] += np.bincount(key, weights=w * v, minlength=size).reshape(hi - lo, self.b.n)
        self.top = bot

    def result(self) -> dict:
        """``vol`` (bins, target shape; m3 of water), and each field's volume mean (NaN where a
        bin has no water), plus ``zedges``."""
        shp = (self.e.size - 1,) + self.b.shape
        has = self.vol > 0.0
        out = {"vol": self.vol.reshape(shp), "zedges": self.e.copy()}
        for k, a in self.acc.items():
            out[k] = np.where(has, a / np.where(has, self.vol, 1.0), np.nan).reshape(shp)
        return out


def _records(tgz: Path, n: int):
    """Each record of the ``.a`` inside the archive, as float32 with land as NaN, streamed (the
    archive is 5.7 GB and the ``.a`` 13 GB: neither is unpacked to disk)."""
    npad = ((n + 4095) // 4096) * 4096
    proc = subprocess.Popen(["tar", "-xzOf", str(tgz)], stdout=subprocess.PIPE)
    try:
        while True:
            buf = proc.stdout.read(4 * npad)
            if not buf:
                break
            if len(buf) < 4 * npad:
                raise ValueError(f"{tgz.name}: a short record ({len(buf)} bytes)")
            a = np.frombuffer(buf, dtype=">f4", count=n).astype(np.float32)
            a[np.abs(a) > HUGE] = np.nan
            yield a
    finally:
        proc.stdout.close()
        proc.wait()


def _layers_to_bins(src: Path, recs, n: int, idx, area, angle, shape, log):
    """The layers of the archive in ``src`` onto the depth bins, by ``gpuwm-ocean-zbins`` (Rust;
    the same sums as :class:`ZBins`, in one pass over the stream from ``tar``): writes ``vol``,
    ``T``, ``S``, ``u``, ``v`` and ``zedges`` into ``src/OUT``; returns the source cells with a
    sea level and the wet area of each target cell."""
    import tempfile
    from ..remap import program
    out = Path(src) / OUT
    nt = int(np.prod(shape))
    nb = Z_EDGES.size - 1
    with tempfile.TemporaryDirectory(prefix="gpuwm-ocean-zbins-", dir=out) as td:
        td = Path(td)
        np.ascontiguousarray(idx, dtype="<i8").tofile(td / "idx")
        np.ascontiguousarray(area, dtype="<f8").tofile(td / "area")
        np.ascontiguousarray(angle, dtype="<f8").tofile(td / "angle")
        np.ascontiguousarray(Z_EDGES, dtype="<f8").tofile(td / "edges")
        (td / "recs").write_text("".join(f"{name} {k}" + chr(10) for name, k in recs))
        tar = subprocess.Popen(["tar", "-xzOf", str(Path(src) / "rtofs_glo.t00z.n00.archv.a.tgz")],
                               stdout=subprocess.PIPE)
        try:
            run = subprocess.run([str(program("gpuwm-ocean-zbins")), "--n", str(n), "--targets", str(nt),
                                  "--idx", str(td / "idx"), "--area", str(td / "area"), "--angle", str(td / "angle"),
                                  "--edges", str(td / "edges"), "--recs", str(td / "recs"), "--out", str(td)],
                                 stdin=tar.stdout, capture_output=True, text=True)
        finally:
            tar.stdout.close()
            tar.wait()
        if run.returncode != 0 or tar.returncode != 0:
            raise SystemExit(f"rtofs: gpuwm-ocean-zbins failed (rc {run.returncode}, tar rc {tar.returncode}): "
                             f"{run.stderr.strip()[-500:]}")
        log(f"rtofs: {run.stdout.strip()}")
        shp = (nb,) + tuple(shape)
        np.save(out / "vol.npy", np.fromfile(td / "vol.f64", dtype="<f8").reshape(shp).astype(np.float32))
        for k in ("T", "S", "u", "v"):
            np.save(out / f"{k}.npy", np.fromfile(td / f"{k}.f32", dtype="<f4").reshape(shp))
        np.save(out / "zedges.npy", Z_EDGES.copy())
        wet = np.fromfile(td / "wet.u8", dtype=np.uint8).astype(bool)
        a_wet = np.fromfile(td / "area_wet.f64", dtype="<f8").reshape(shape)
    if wet.size != n:
        raise SystemExit("rtofs: the archive held no sea-level record")
    return wet, a_wet


def _say(msg):
    print(msg, flush=True)


def convert(src: Path, log=_say) -> dict:
    """RTOFS files in ``src`` to ``src/rtofs_0p25/`` (``.npy``): per fixed depth bin ``vol`` (m3
    of water), ``T`` (C), ``S`` (psu), ``u`` and ``v`` (m/s, east and north), and ``zedges``; and
    ``ssh`` (m), ``ice_conc``, ``ice_thick`` (m, over the ice), ``wet`` (ocean fraction of the
    cell's area, by RTOFS's mask), ``area`` (m2 of RTOFS ocean in the cell)."""
    import netCDF4
    src = Path(src)
    out = src / OUT
    out.mkdir(exist_ok=True)
    recs, idm, jdm = read_b(src / "rtofs_glo.t00z.n00.archv.b")
    n = idm * jdm
    with netCDF4.Dataset(str(src / "rtofs_glo_2ds_n000_ice.nc")) as d:
        d.set_auto_maskandscale(True)
        lat = np.asarray(d["Latitude"][:], dtype=np.float64)
        lon = np.asarray(d["Longitude"][:], dtype=np.float64)
        conc = np.ma.filled(d["ice_coverage"][0].astype(np.float64), np.nan).ravel()
        thick = np.ma.filled(d["ice_thickness"][0].astype(np.float64), np.nan).ravel()
    area, angle = cell_geometry(lat, lon)
    idx = target_index(lat, lon).ravel()
    del lat, lon
    area, angle = area.ravel(), angle.ravel()
    b = Binner(idx, area)
    with netCDF4.Dataset(str(src / "rtofs_glo_2ds_n000_diag.nc")) as d:
        d.set_auto_maskandscale(True)
        ssh = np.ma.filled(d["ssh"][0].astype(np.float64), np.nan).ravel()

    nl = max(k for f, k in recs if f == "temp")
    wet, a_wet = _layers_to_bins(src, recs, n, idx, area, angle, b.shape, log)
    log(f"rtofs: {nl} layers on {Z_EDGES.size - 1} depth bins")
    okw = wet & np.isfinite(ssh)
    sa = b.sum(area, okw)
    np.save(out / "ssh.npy", (b.sum(area * ssh, okw) / np.where(sa > 0, sa, np.nan)).astype(np.float32))
    oki = wet & np.isfinite(conc)
    ci = b.sum(area * np.nan_to_num(conc), oki)
    np.save(out / "ice_conc.npy", (ci / np.maximum(b.sum(area, oki), 1.0)).astype(np.float32))
    okt = oki & (np.nan_to_num(conc) > 0) & np.isfinite(thick)
    # ice_thickness in the RTOFS file is the volume per cell area (it falls with the cover); over the ice it is that over the cover
    np.save(out / "ice_thick.npy", (b.sum(area * thick, okt) / np.maximum(ci, 1e-6)).astype(np.float32))
    cell = b.sum(area, np.ones_like(wet))
    np.save(out / "wet.npy", (a_wet / np.maximum(cell, 1.0)).astype(np.float32))
    np.save(out / "area.npy", a_wet.astype(np.float64))
    meta = {"format": FORMAT, "layers": nl, "idm": idm, "jdm": jdm,
            "grid": "0.25 degree OISST cells, rows from 90 S; fixed depth bins zedges.npy",
            "remap": "first-order conservative: each source cell's layers onto the fixed depth bins, "
                     "then source cells binned by centre, weighted by area x the water in the bin"}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    log(f"rtofs: converted {nl} layers to {out}")
    return meta


def polar_stereo_latlon(x, y, *, south: bool):
    """Latitude and longitude (degrees) of NSIDC 25 km polar stereographic grid points (x, y in
    m): the inverse projection on the Hughes 1980 ellipsoid, true scale at 70 degrees (Map
    Projections: A Working Manual, USGS Professional Paper 1395, 1987, eqs. 21-39, 7-9, 3-5)."""
    import math
    a, e = 6378273.0, 0.081816153
    phi_c = math.radians(70.0)
    lon0 = 0.0 if south else math.radians(-45.0)
    X, Y = np.meshgrid(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
    rho = np.hypot(X, Y)
    mc = math.cos(phi_c) / math.sqrt(1.0 - (e * math.sin(phi_c)) ** 2)
    tc = math.tan(math.pi / 4.0 - phi_c / 2.0) / (((1.0 - e * math.sin(phi_c)) / (1.0 + e * math.sin(phi_c))) ** (e / 2.0))
    chi = math.pi / 2.0 - 2.0 * np.arctan(rho * tc / (a * mc))
    e2, e4, e6, e8 = e ** 2, e ** 4, e ** 6, e ** 8
    phi = (chi + (e2 / 2 + 5 * e4 / 24 + e6 / 12 + 13 * e8 / 360) * np.sin(2 * chi)
           + (7 * e4 / 48 + 29 * e6 / 240 + 811 * e8 / 11520) * np.sin(4 * chi)
           + (7 * e6 / 120 + 81 * e8 / 1120) * np.sin(6 * chi) + (4279 * e8 / 161280) * np.sin(8 * chi))
    if south:
        lat, lon = -np.rad2deg(phi), np.rad2deg(lon0 + np.arctan2(X, Y))
    else:
        lat, lon = np.rad2deg(phi), np.rad2deg(lon0 + np.arctan2(X, -Y))
    return lat, np.mod(lon, 360.0)


def nsidc_to_0p25(paths: dict, out: Path, log=_say) -> bool:
    """NSIDC G02202 v6 concentration (``paths``: {"south": file, "north": file}) on the 0.25
    degree grid: the mean of the 25 km cells whose centres fall in a cell (the pole hole counts
    as full ice); ``nsidc_conc.npy`` and ``nsidc_ok.npy`` in ``out``."""
    import netCDF4
    conc, ok = np.zeros(NY * NX), np.zeros(NY * NX, bool)
    for hemi, path in paths.items():
        if path is None or not Path(path).is_file():
            continue
        with netCDF4.Dataset(str(path)) as d:
            d.set_auto_maskandscale(False)
            x, y = np.asarray(d["x"][:]), np.asarray(d["y"][:])
            raw = np.asarray(d["cdr_seaice_conc"][0], dtype=np.uint8)
        valid = (raw <= 100) | (raw == 251)                       # 251: the pole hole, full ice
        val = np.where(raw == 251, 1.0, raw.astype(np.float64) * 0.01)
        lat, lon = polar_stereo_latlon(x, y, south=(hemi == "south"))
        idx = target_index(lat, lon).ravel()
        m = valid.ravel()
        n = np.bincount(idx[m], minlength=NY * NX)
        s = np.bincount(idx[m], weights=val.ravel()[m], minlength=NY * NX)
        has = n > 0
        conc[has] = s[has] / n[has]
        ok |= has
    if not ok.any():
        return False
    np.save(Path(out) / "nsidc_conc.npy", conc.reshape(NY, NX).astype(np.float32))
    np.save(Path(out) / "nsidc_ok.npy", ok.reshape(NY, NX))
    log(f"nsidc: {int(ok.sum())} cells of 0.25 degree with an observed concentration")
    return True


def fetch(date: str, dated: Path, *, keep_archive: bool = False, log=_say) -> dict:
    """Download the start day's RTOFS nowcast into ``dated/rtofs`` and convert it; the 5.7 GB
    archive is removed after the conversion unless ``keep_archive``."""
    from .fetch import _get, _sha256
    ymd = date.replace("-", "")
    src = Path(dated) / "rtofs"
    src.mkdir(parents=True, exist_ok=True)
    rec = {"source": "NOAA global RTOFS nowcast n00 (noaa-nws-rtofs-pds)", "files": {}}
    if not _converted(src / OUT):    # none yet, or one of an older layout: (re)convert
        for name in FILES:
            p = src / name
            url = BUCKET.format(ymd=ymd, name=name)
            if not p.exists():
                _get(url, p, log)
            rec["files"][name] = {"url": url, "sha256": _sha256(p), "bytes": p.stat().st_size}
        convert(src, log)
        if not keep_archive:
            (src / FILES[-1]).unlink()
        (src / "manifest.json").write_text(json.dumps(rec, indent=2))
    else:
        rec = json.loads((src / "manifest.json").read_text())
    if not (src / OUT / "nsidc_ok.npy").exists():
        # the observed ice concentration of the day; one request at a time, the sensors tried in
        # order (a missing one answers 404); without it the start keeps RTOFS's own ice cover
        import datetime as _dt
        import urllib.error
        d = _dt.date.fromisoformat(date)
        paths = {}
        for hemi, tag in (("south", "s"), ("north", "n")):
            p = src / f"sic_ps{tag}25_{ymd}.nc"
            if not p.exists():
                for sensor in NSIDC_SENSORS:
                    url = NSIDC.format(hemi=hemi, year=d.year, tag=tag, ymd=ymd, sensor=sensor)
                    try:
                        _get(url, p, log)
                        rec["files"][p.name] = {"url": url, "sha256": _sha256(p), "bytes": p.stat().st_size}
                        break
                    except urllib.error.HTTPError as exc:
                        if exc.code != 404:
                            raise
            paths[hemi] = p if p.exists() else None
        rec["nsidc"] = nsidc_to_0p25(paths, src / OUT, log)
        (src / "manifest.json").write_text(json.dumps(rec, indent=2))
    return rec


def _converted(d: Path) -> bool:
    """A converted analysis of the current layout is in ``d``."""
    try:
        return json.loads((Path(d) / "meta.json").read_text()).get("format") == FORMAT
    except (OSError, ValueError):
        return False


def load(dated: Path) -> dict:
    """The converted analysis (memory-mapped depth bins)."""
    d = Path(dated) / "rtofs" / OUT
    if not (d / "meta.json").exists():
        raise SystemExit(f"no converted RTOFS analysis in {d}: run 'gpuwm-ocean fetch --analysis rtofs' first")
    if not _converted(d):
        raise SystemExit(f"the RTOFS analysis in {d} was converted by an older gpuwm-ocean (layer by layer, "
                         f"which moves deep water up in coastal cells): run 'gpuwm-ocean fetch --analysis rtofs' "
                         f"again to convert it at fixed depths")
    out = {k: np.load(d / f"{k}.npy", mmap_mode="r") for k in ("vol", "T", "S", "u", "v")}
    out["zedges"] = np.load(d / "zedges.npy")
    out.update({k: np.load(d / f"{k}.npy") for k in ("ssh", "ice_conc", "ice_thick", "wet", "area")})
    if (d / "nsidc_ok.npy").exists():
        out["nsidc_conc"], out["nsidc_ok"] = np.load(d / "nsidc_conc.npy"), np.load(d / "nsidc_ok.npy")
    return out


def block(a: np.ndarray, w: np.ndarray, f: int):
    """Weighted means of a (NY, NX) field over f x f blocks, and the summed weights."""
    ny, nx = a.shape[0] // f, a.shape[1] // f
    ok = np.isfinite(a) & (w > 0)
    s = np.where(ok, a * w, 0.0).reshape(ny, f, nx, f).sum(axis=(1, 3))
    ws = np.where(ok, w, 0.0).reshape(ny, f, nx, f).sum(axis=(1, 3))
    return np.where(ws > 0, s / np.where(ws > 0, ws, 1.0), np.nan), ws


def to_levels(an: dict, f: int, zc: np.ndarray, wet: np.ndarray | None = None, faces=None):
    """The analysis on an f x f coarsening of the 0.25 degree grid and the model's level depths
    ``zc`` (nz, ny, nx). Horizontal: conservative at each fixed depth (the water at that depth in
    the coarse cell). Where a model column is deeper than the analysis's water in it (or the
    analysis has no ocean in it), each depth takes the analysis's water at that depth nearest it
    through the model's water (:mod:`.waterfill`: across the open faces ``faces`` = (east, north)
    between wet cells, every pair of wet neighbours if not given), so from the same sea or
    through the straits the model opens, never across land; a depth no water reaches takes the
    nearest in its column. A column
    none of the analysis's water reaches at all is NaN. Vertical: linear in depth between the
    bins' middles, the nearest bin beyond them. Also returns ``filled_fraction``: the share of the
    model's wet cells (levels x columns) whose value came from neighbours."""
    e = np.asarray(an["zedges"], dtype=np.float64)
    zm = 0.5 * (e[:-1] + e[1:])
    nb = zm.size
    ny, nx = zc.shape[1:]
    wet = np.ones((ny, nx), dtype=bool) if wet is None else np.asarray(wet, dtype=bool)
    zbot = zc[-1]
    from . import waterfill as W
    east, north = W.faces(wet) if faces is None else faces
    vols = [np.asarray(an["vol"][b], dtype=np.float64) for b in range(nb)]
    has = np.array([block(np.ones_like(v), v, f)[1] > 0.0 for v in vols])      # analysis water per bin
    # the bins a column reads: down to the one past its deepest level's middle
    need = wet[None] & (np.concatenate([[-1.0], zm[:-1]])[:, None, None] <= zbot[None])
    names = ("T", "S", "u", "v")
    # held in float32, the precision the converted analysis is stored in
    Ls = {name: np.full((nb, ny, nx), np.nan, dtype=np.float32) for name in names}
    for b in range(nb):
        if not need[b].any():
            continue
        fb = np.stack([block(np.asarray(an[name][b], dtype=np.float64), vols[b], f)[0] for name in names])
        ok = np.isfinite(fb).all(axis=0) & has[b]
        if ok.any():
            filled, _ = W.fill(np.nan_to_num(fb), ok & wet, need[b], east, north, wet)
            for i, name in enumerate(names):
                Ls[name][b] = filled[i]
    out = {}
    i1 = np.clip(np.searchsorted(zm, zc), 1, nb - 1)
    i0 = i1 - 1
    w = np.clip((zc - zm[i0]) / (zm[i1] - zm[i0]), 0.0, 1.0)
    for name in names:
        L = Ls.pop(name)
        for b in range(1, nb):    # a depth no water reached: the one above (in the column)
            L[b] = np.where(np.isfinite(L[b]), L[b], L[b - 1])
        for b in range(nb - 2, -1, -1):
            L[b] = np.where(np.isfinite(L[b]), L[b], L[b + 1])
        v0 = np.take_along_axis(L, i0, axis=0).astype(np.float64)
        v1 = np.take_along_axis(L, i1, axis=0).astype(np.float64)
        out[name] = v0 * (1.0 - w) + v1 * w
        del L
    # which model cells' values came from neighbours: no analysis water in the bin of their depth
    ib = np.clip(np.searchsorted(e, zc, side="right") - 1, 0, nb - 1)
    from_nb = ~np.take_along_axis(has, ib, axis=0) & wet[None]
    out["filled_fraction"] = float(from_nb.sum() / max(int(wet.sum()) * zc.shape[0], 1))
    return out
