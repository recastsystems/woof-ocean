# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""Download the public NOAA data a real-Earth case is built from. Nothing is bundled.

- ETOPO 2022 60 arc-second bed elevation (NOAA NCEI), doi:10.25921/fd45-gt74;
- World Ocean Atlas 2023 temperature and salinity, 1 degree, 1991-2020 climatology, the
  month of the start and the annual mean (NOAA NCEI; Locarnini et al. 2024, Reagan et al. 2024);
- NOAA OISST v2.1 daily sea-surface temperature and ice concentration for the start day
  (Huang et al. 2021, doi:10.1175/JCLI-D-20-0166.1); the final file when there is one,
  otherwise the preliminary one;
- GFS 1-degree forecasts f006 to f024 of the 00 UTC cycle of the start day, from the NOAA Open
  Data Dissemination bucket ``noaa-gfs-bdp-pds``;
- with ``analysis="rtofs"`` (``--analysis rtofs``), NOAA's global RTOFS 00 UTC nowcast of the
  start day from the bucket ``noaa-nws-rtofs-pds`` (about 6 GB, converted and then removed; see
  :mod:`gpuwm_ocean.data.rtofs`).

NOAA data are US government works; cite the source and imply no endorsement. The fixed
files (ETOPO, WOA23) are checked against the sha256 below; dated files (OISST, GFS) have their
sha256 recorded in ``manifest.json`` beside them.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import http.client
import json
from pathlib import Path
import shutil
import time
import urllib.error
import urllib.request

ETOPO = ("https://www.ngdc.noaa.gov/thredds/fileServer/global/ETOPO2022/60s/60s_bed_elev_netcdf/"
         "ETOPO_2022_v1_60s_N90W180_bed.nc")
WOA = "https://www.ncei.noaa.gov/data/oceans/woa/WOA23/DATA/{var}/netcdf/decav91C0/1.00/woa23_decav91C0_{v}{mm:02d}_01.nc"
OISST = ("https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr/"
         "{ym}/oisst-avhrr-v02r01.{ymd}{suffix}.nc")
GFS = "https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{ymd}/00/atmos/gfs.t00z.pgrb2.1p00.f{h:03d}"

#: sha256 of the fixed files, read from the files fetched on 25 Nov 2026
PINNED: dict[str, str] = {}
PINS_FILE = Path(__file__).with_name("pins.json")
if PINS_FILE.exists():
    PINNED.update(json.loads(PINS_FILE.read_text()))

USER_AGENT = "gpuwm-ocean-fetch"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _get(url: str, dest: Path, log=print, attempts: int = 8) -> None:
    """Download with retries on server errors and dropped transfers (NCEI's file servers answer
    503 at times, and drop long transfers). A retry resumes from the bytes already received
    when the server honours the range; otherwise it starts again."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.unlink(missing_ok=True)
    for i in range(attempts):
        have = tmp.stat().st_size if tmp.exists() else 0
        headers = {"User-Agent": USER_AGENT}
        if have:
            headers["Range"] = f"bytes={have}-"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                resumed = have > 0 and r.status == 206
                with open(tmp, "ab" if resumed else "wb") as f:
                    shutil.copyfileobj(r, f, length=1 << 20)
                # http.client ends a body cut short without an error: compare with the length
                # the server announced, and resume when bytes are missing
                want = r.headers.get("Content-Length")
                got = tmp.stat().st_size - (have if resumed else 0)
                if want is not None and got != int(want):
                    raise ConnectionError(f"short transfer: {got:,} of {int(want):,} bytes")
            break
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and have:  # the part file already holds the whole file
                break
            if exc.code < 500 or i == attempts - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException, ValueError):
            # ValueError: a chunked transfer cut mid-chunk (http.client reads an empty size)
            if i == attempts - 1:
                raise
        log(f"retrying {url} ({i + 1}; {tmp.stat().st_size if tmp.exists() else 0:,} bytes kept)")
        time.sleep(10 * (i + 1))
    tmp.replace(dest)
    log(f"fetched {dest.name} ({dest.stat().st_size:,} bytes)")


def fetch(date: str, data_dir, *, include_gfs: bool = True, analysis: str | None = None, log=print) -> dict:
    """Fetch public NOAA inputs for 00 UTC on ``date`` (YYYY-MM-DD) into ``data_dir``.

    With ``include_gfs=False`` (``--ocean-only``), downloads only ETOPO 2022, WOA23
    climatology and daily OISST v2.1 — skipping the GFS GRIB files needed only by
    the standalone air slab so a coupled atmosphere model can drive the ocean directly."""
    d = dt.date.fromisoformat(date)
    root = Path(data_dir)
    fixed, dated = root / "fixed", root / "dated" / d.strftime("%Y%m%d")
    fixed.mkdir(parents=True, exist_ok=True)
    dated.mkdir(parents=True, exist_ok=True)
    manifest = {"date": date, "files": {}}

    want = {"ETOPO_2022_v1_60s_N90W180_bed.nc": ETOPO}
    for var, v in (("temperature", "t"), ("salinity", "s")):
        for mm in (d.month, 0):
            url = WOA.format(var=var, v=v, mm=mm)
            want[url.rsplit("/", 1)[1]] = url
    for name, url in want.items():
        p = fixed / name
        if not p.exists():
            _get(url, p, log)
        h = _sha256(p)
        if name in PINNED and PINNED[name] != h:
            raise SystemExit(f"fetch: {name} sha256 {h} is not the pinned {PINNED[name]}; "
                             "the file changed at its source or the download is damaged")
        manifest["files"][f"fixed/{name}"] = {"url": url, "sha256": h, "pinned": name in PINNED}

    ym, ymd = d.strftime("%Y%m"), d.strftime("%Y%m%d")
    oisst = dated / "oisst.nc"
    if not oisst.exists():
        for suffix in ("", "_preliminary"):
            url = OISST.format(ym=ym, ymd=ymd, suffix=suffix)
            try:
                _get(url, oisst, log)
                manifest["oisst_kind"] = "final" if not suffix else "preliminary"
                manifest["oisst_url"] = url
                break
            except urllib.error.HTTPError as exc:
                if exc.code != 404:
                    raise
        else:
            raise SystemExit(f"fetch: no OISST v2.1 file for {date}")
    else:
        # the file is kept from an earlier fetch: keep what that fetch recorded about it (NOAA
        # replaces a day's preliminary file by a final one about two weeks later; the kept
        # file is whichever was there then)
        try:
            old = json.loads((dated / "manifest.json").read_text())
        except (OSError, ValueError):
            old = {}
        for k in ("oisst_kind", "oisst_url"):
            if k in old:
                manifest[k] = old[k]
    manifest["files"]["dated/oisst.nc"] = {"sha256": _sha256(oisst)}
    manifest["include_gfs"] = bool(include_gfs)
    if include_gfs:
        for h in (6, 12, 18, 24):
            p = dated / f"gfs.t00z.pgrb2.1p00.f{h:03d}"
            url = GFS.format(ymd=ymd, h=h)
            if not p.exists():
                _get(url, p, log)
            manifest["files"][f"dated/{p.name}"] = {"url": url, "sha256": _sha256(p)}
    if analysis == "rtofs":
        from .rtofs import fetch as fetch_rtofs
        manifest["analysis"] = fetch_rtofs(date, dated, log=log)
    elif analysis is not None:
        raise SystemExit(f"fetch: unknown analysis {analysis!r} (offered: rtofs)")
    (dated / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest
