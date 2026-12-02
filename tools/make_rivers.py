# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""Rebuild ``gpuwm_ocean/data/rivers-dai2017.tsv`` from its public source.

    python tools/make_rivers.py SOURCE.nc [--out gpuwm_ocean/data/rivers-dai2017.tsv]

SOURCE.nc is ``coastal-stns-Vol-monthly.updated-May2019.nc`` of the Dai and Trenberth Global
River Flow and Continental Discharge Dataset (NSF NCAR GDEX d551000, doi:10.5065/D6V69H1T;
Creative Commons Attribution 4.0 International), fetched from
https://osdf-director.osg-htc.org/ncar/gdex/d551000/coastal-stns-Vol-monthly.updated-May2019.nc
(sha256 below). It holds the monthly flow at the farthest downstream gauge of the world's 925
largest rivers that reach the sea, each river's mouth position and the ratio of the flow at its
mouth to the flow at its gauge (Dai and Trenberth 2002; Dai et al. 2009; Dai 2016, 2021).

Each row of the table is one river: its mouth, and for each calendar month the mean flow at the
mouth (m3/s): the gauge's monthly flow averaged over the latest 30 years with a value for that
month (all of them where there are fewer), times the mouth-to-gauge ratio. A developer tool:
users never run it; the table ships in the wheel with its attribution (THIRD-PARTY-NOTICES.md).
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

SOURCE_NAME = "coastal-stns-Vol-monthly.updated-May2019.nc"
SOURCE_SHA256 = "793849e6aa60d1f6bdb480c345515fb2453d903c0a30599241b3d752f53715ab"
SOURCE_URL = "https://osdf-director.osg-htc.org/ncar/gdex/d551000/" + SOURCE_NAME
YEARS = 30
COLUMNS = ("name", "country", "ocean", "mouth_lat", "mouth_lon",
           *(f"q{m:02d}_m3s" for m in range(1, 13)), "annual_km3", "years", "source", "joins")
#: a listed river whose "mouth" is its confluence with a larger listed river (see tributaries())
JOIN_KM = 100.0
#: ... and at least this far from that river's mouth (a neighbouring mouth on the same coast is
#: not a confluence: the Pearl beside the Mississippi, the Delaware beside the Susquehanna)
APART_KM = 100.0


def _xyz(lat, lon):
    a, b = np.deg2rad(lat), np.deg2rad(lon)
    return np.array([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)])


def _seg_km(p, a, b):
    """Great-circle distance (km) from point p to the arc a-b (unit vectors)."""
    n = np.cross(a, b)
    nn = np.linalg.norm(n)
    ang = lambda u, v: np.arctan2(np.linalg.norm(np.cross(u, v)), np.dot(u, v))  # noqa: E731
    if nn > 1e-12:
        n = n / nn
        q = p - np.dot(p, n) * n
        if np.linalg.norm(q) > 1e-12:
            q = q / np.linalg.norm(q)
            if abs(ang(a, q) + ang(q, b) - ang(a, b)) < 1e-9:
                return 6371.0 * ang(p, q)
    return 6371.0 * min(ang(p, a), ang(p, b))


def tributaries(rows: list[dict]) -> None:
    """Mark (``joins``) the rows that are tributaries of a larger listed river: the source lists
    some rivers with their confluence as their "mouth" (the Tapajos and the Xingu, which join the
    Amazon below its gauge at Obidos), and the larger river's mouth flow (its gauge flow times its
    mouth-to-gauge ratio) already holds them. A row joins a larger river B when its mouth lies
    within JOIN_KM of the arc from B's gauge to B's mouth and at least APART_KM from B's mouth, and
    its flow fits in what B's ratio adds to B's gauge flow (B's mouth flow less its gauge flow, less
    the tributaries already given to B, largest first)."""
    order = sorted(range(len(rows)), key=lambda k: -rows[k]["annual_km3"])
    room = {k: rows[k]["annual_km3"] * (1.0 - 1.0 / rows[k]["ratio"]) for k in order}
    for a in order:
        ra = rows[a]
        pa = _xyz(ra["mouth_lat"], ra["mouth_lon"])
        for b in order:
            rb = rows[b]
            if rb["annual_km3"] <= ra["annual_km3"]:
                break
            if rb.get("joins") or room[b] < ra["annual_km3"]:
                continue
            mb = _xyz(rb["mouth_lat"], rb["mouth_lon"])
            d = _seg_km(pa, _xyz(rb["stn_lat"], rb["stn_lon"]), mb)
            if d <= JOIN_KM and _seg_km(pa, mb, mb) >= APART_KM:
                ra["joins"] = rb["name"]
                room[b] -= ra["annual_km3"]
                break


def _text(a) -> list[str]:
    # the source's names are Latin-1 bytes (B\xe9nou\xe9); written out as UTF-8
    raw = np.ma.filled(a, b"\x00")
    return [b"".join(row).split(b"\x00")[0].decode("latin-1").strip().replace("\t", " ") for row in raw]


def build(path: Path) -> tuple[list[dict], dict]:
    import netCDF4
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if sha != SOURCE_SHA256:
        raise SystemExit(f"make_rivers: {path} has sha256 {sha}, not the {SOURCE_NAME} this table names "
                         f"({SOURCE_SHA256}); fetch it again from {SOURCE_URL}")
    d = netCDF4.Dataset(path)
    t = np.asarray(d["time"][:])
    flow = np.ma.filled(d["FLOW"][:].astype(np.float64), np.nan)
    flow[flow < 0.0] = np.nan
    ratio = np.ma.filled(d["ratio_m2s"][:].astype(np.float64), np.nan)
    lat, lon = np.asarray(d["lat_mou"][:], np.float64), np.asarray(d["lon_mou"][:], np.float64)
    slat, slon = np.asarray(d["lat"][:], np.float64), np.asarray(d["lon"][:], np.float64)
    names, ctry, ocn = _text(d["riv_name"][:]), _text(d["ct_name"][:]), _text(d["ocn_name"][:])
    ids = np.asarray(d["id"][:])
    year, month = t // 100, t % 100
    rows = []
    for s in range(flow.shape[1]):
        q, yrs = [], []
        for m in range(1, 13):
            sel = (month == m) & np.isfinite(flow[:, s])
            v, y = flow[sel, s], year[sel]
            if v.size == 0:
                q.append(np.nan)
                continue
            keep = np.argsort(y)[-YEARS:]
            q.append(float(v[keep].mean()))
            yrs += [int(y[keep].min()), int(y[keep].max())]
        q = np.asarray(q)
        r = ratio[s] if np.isfinite(ratio[s]) and ratio[s] > 0 else 1.0
        if np.isnan(q).all():
            continue
        # a month with no value at all takes the river's mean over its other months
        q = np.where(np.isnan(q), np.nanmean(q), q) * r
        days = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
        rows.append({"name": names[s] or f"river {ids[s]}", "country": ctry[s], "ocean": ocn[s],
                     "mouth_lat": float(lat[s]), "mouth_lon": float(lon[s]), "q": q,
                     "annual_km3": float((q * days).sum() * 86400.0 * 1e-9),
                     "years": f"{min(yrs)}-{max(yrs)}", "source": f"dai2017:{int(ids[s])}",
                     "stn_lat": float(slat[s]), "stn_lon": float(slon[s]), "ratio": float(r), "joins": ""})
    rows.sort(key=lambda r: -r["annual_km3"])
    tributaries(rows)
    return rows, {"sha256": sha}


def write(rows: list[dict], out: Path) -> None:
    head = [
        "# River discharge at the river mouth, one row per river: a monthly climatology (m3/s) for each",
        "# calendar month. Read by gpuwm_ocean.rivers (gpuwm-ocean init --runoff dai2017). Rebuilt by",
        "# tools/make_rivers.py from the source below; values are not edited by hand.",
        "# Source: Dai, A. (2017, updated 2019). Dai and Trenberth Global River Flow and Continental",
        "#   Discharge Dataset. NSF NCAR Geoscience Data Exchange, d551000, doi:10.5065/D6V69H1T,",
        f"#   file {SOURCE_NAME} (sha256 {SOURCE_SHA256}),",
        f"#   {SOURCE_URL}",
        "#   Dai, A. and K. E. Trenberth (2002), J. Hydrometeor., 3, 660-687; Dai, A., T. Qian, K. E. Trenberth",
        "#   and J. D. Milliman (2009), J. Climate, 22, 2773-2792; Dai, A. (2016), in Terrestrial Water Cycle and",
        "#   Climate Change, AGU Geophys. Monogr. 221, 17-37; Dai, A. (2021), Hydrol. Sci. J.",
        "# Licence: Creative Commons Attribution 4.0 International (https://creativecommons.org/licenses/by/4.0/).",
        "#   Changed from the source: the gauge's monthly flow averaged over the latest 30 years with a value",
        "#   for each month, times the source's mouth-to-gauge ratio; a month with no value takes the river's",
        "#   mean over its other months. No other change.",
        "# joins: a river the source lists with its confluence as its mouth, named here with the larger",
        "#   listed river it joins (whose mouth flow already holds it; tools/make_rivers.py tributaries()).",
        "#   gpuwm_ocean.rivers leaves these rows out.",
        "\t".join(COLUMNS),
    ]
    lines = head[:]
    for r in rows:
        cells = [r["name"], r["country"], r["ocean"], f"{r['mouth_lat']:.2f}", f"{r['mouth_lon']:.2f}",
                 *(f"{v:.1f}" for v in r["q"]), f"{r['annual_km3']:.3f}", r["years"], r["source"], r["joins"]]
        lines.append("\t".join(cells))
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("source", type=Path)
    ap.add_argument("--out", type=Path,
                    default=Path(__file__).resolve().parents[1] / "gpuwm_ocean" / "data" / "rivers-dai2017.tsv")
    a = ap.parse_args(argv)
    rows, info = build(a.source)
    write(rows, a.out)
    tot = sum(r["annual_km3"] for r in rows if not r["joins"])
    trib = [r for r in rows if r["joins"]]
    print(f"make_rivers: {len(rows)} rivers, {len(trib)} of them tributaries of a larger listed river "
          f"({sum(r['annual_km3'] for r in trib):.0f} km3/yr); {tot:.0f} km3/yr at the other mouths; written to {a.out}")
    for r in trib:
        print(f"  {r['name']} joins {r['joins']}: {r['annual_km3']:.1f} km3/yr")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
