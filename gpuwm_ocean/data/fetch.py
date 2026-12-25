# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""Download the public NOAA data a real-Earth case is built from. Nothing is bundled.

- ETOPO 2022 60 arc-second bed elevation (NOAA NCEI), doi:10.25921/fd45-gt74;
- World Ocean Atlas 2023 temperature and salinity, 1 degree, 1991-2020 climatology, the
  month of the start and the annual mean (NOAA NCEI; Locarnini et al. 2024, Reagan et al. 2024);
  with ``--ocean-only`` also the salinity of all twelve months, which gpuwm-global's ocean start
  (``gpuwm-global ocean build-init``, on the tripolar grids) reads for its surface-salinity targets
  (``woa_months``, below);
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
import urllib.parse
import urllib.request

ETOPO = ("https://www.ngdc.noaa.gov/thredds/fileServer/global/ETOPO2022/60s/60s_bed_elev_netcdf/"
         "ETOPO_2022_v1_60s_N90W180_bed.nc")
WOA = "https://www.ncei.noaa.gov/data/oceans/woa/WOA23/DATA/{var}/netcdf/decav91C0/1.00/woa23_decav91C0_{v}{mm:02d}_01.nc"
OISST = ("https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr/"
         "{ym}/oisst-avhrr-v02r01.{ymd}{suffix}.nc")
GFS = "https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{ymd}/00/atmos/gfs.t00z.pgrb2.1p00.f{h:03d}"

#: which WOA23 months a fetch brings, besides ETOPO: "start" is the start's month and the annual
#: mean of temperature and salinity (what this package's own ``init`` reads); "salinity" adds the
#: salinity of all twelve months (about 53 MB each), which gpuwm-global's ocean start on the
#: tripolar grids reads for its monthly surface-salinity targets; "all" adds the temperature of all
#: twelve months too, which gpuwm-global's start on its regular 1 degree grid reads (its targets and
#: sponge rows). ``--ocean-only`` (a host atmosphere drives the ocean) defaults to "salinity".
#: THE BREAKAGE THIS PREVENTS (recast-woof-ocean 0.1.2 with gpuwm-global 0.5.2, 16 Dec 2026): the
#: coupled-ocean steps of gpuwm-hex's guide fetched with --ocean-only and then stopped in
#: gpuwm-global's build-init at woa23_decav91C0_s01_01.nc, the first month not fetched.
WOA_MONTHS = ("start", "salinity", "all")


def woa_names(month: int, months: str = "start") -> list[tuple[str, str]]:
    """``(file name, url)`` of the WOA23 files a fetch for a start in ``month`` brings."""
    if months not in WOA_MONTHS:
        raise SystemExit(f"fetch: unknown WOA23 months {months!r} (offered: {', '.join(WOA_MONTHS)})")
    want = {"temperature": {month, 0}, "salinity": {month, 0}}
    if months in ("salinity", "all"):
        want["salinity"] |= set(range(1, 13))
    if months == "all":
        want["temperature"] |= set(range(1, 13))
    out = []
    for var, v in (("temperature", "t"), ("salinity", "s")):
        # the start's month first, then the annual mean, then the other months in order
        for mm in [month, 0] + sorted(want[var] - {month, 0}):
            url = WOA.format(var=var, v=v, mm=mm)
            out.append((url.rsplit("/", 1)[1], url))
    return out


#: sha256 of the fixed files, read from the files fetched on 25 Nov 2026 (ETOPO, the annual
#: means and November) and on 18 Dec 2026 (the other months)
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


def say(*parts) -> None:
    """A line of ``fetch``'s progress, written at once (not held in a buffer when stdout is a
    file or a pipe)."""
    print(*parts, flush=True)


#: when NOAA posts a day's files, read from the servers' own file times on 6 Dec 2026: OISST v2.1's
#: preliminary file of a day appears the next day at about 14:30 UTC and its final file about 15
#: days after the day (at about 17:15 UTC); the 00 UTC GFS cycle's f006 to f024 are in the bucket by
#: about 03:45 UTC of the day
OISST_PRELIMINARY_AFTER = (1, "14:30")
OISST_FINAL_AFTER_DAYS = 15
GFS_READY_UTC = "03:45"


def _host(url: str) -> str:
    return urllib.parse.urlsplit(url).netloc


def _why(exc: BaseException) -> str:
    if isinstance(exc, urllib.error.HTTPError):
        return f"HTTP {exc.code}"
    if isinstance(exc, urllib.error.URLError):
        return f"{type(exc.reason).__name__}: {exc.reason}"
    return f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__


def _get(url: str, dest: Path, log=say, attempts: int = 8) -> None:
    """Download with retries on server errors and dropped transfers (NCEI's file servers answer
    503 at times, and drop long transfers). A retry resumes from the bytes already received
    when the server honours the range; otherwise it starts again. Each attempt that fails says
    which server it is waiting on, why, and when it tries again."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.unlink(missing_ok=True)
    host = _host(url)
    log(f"fetching {url.rsplit('/', 1)[-1]} from {host}")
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
            why = _why(exc)
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException, ValueError) as exc:
            # ValueError: a chunked transfer cut mid-chunk (http.client reads an empty size)
            if i == attempts - 1:
                raise
            why = _why(exc)
        wait = 10 * (i + 1)
        log(f"waiting on {host}: try {i + 1} of {attempts} for {dest.name} failed ({why}); "
            f"{tmp.stat().st_size if tmp.exists() else 0:,} bytes kept; trying again in {wait} s")
        time.sleep(wait)
    tmp.replace(dest)
    log(f"fetched {dest.name} ({dest.stat().st_size:,} bytes)")


def oisst_expected(date: dt.date) -> str:
    """When NOAA normally posts the preliminary OISST v2.1 file of ``date`` (UTC)."""
    days, hhmm = OISST_PRELIMINARY_AFTER
    return f"{(date + dt.timedelta(days=days)).isoformat()} about {hhmm} UTC"


def no_oisst_message(date: dt.date, today: dt.date | None = None) -> str:
    """Why there is no OISST file for ``date``, and when there normally is one."""
    today = today or dt.datetime.now(dt.timezone.utc).date()
    when = (f"NOAA normally posts a day's preliminary OISST v2.1 file the next day at about "
            f"{OISST_PRELIMINARY_AFTER[1]} UTC (for {date.isoformat()}: {oisst_expected(date)}) and the final "
            f"file about {OISST_FINAL_AFTER_DAYS} days after the day")
    if date >= today - dt.timedelta(days=OISST_PRELIMINARY_AFTER[0] + 1):
        return f"fetch: no OISST v2.1 file for {date.isoformat()} yet: {when}"
    return (f"fetch: no OISST v2.1 file for {date.isoformat()} on NOAA's server, final or preliminary ({when}; "
            "a day this old should have one: try again later, or choose another day)")


def no_gfs_message(date: dt.date, url: str, code: int) -> str:
    return (f"fetch: no GFS file at {url} (HTTP {code}): the 00 UTC cycle of {date.isoformat()} is normally in "
            f"NOAA's bucket by about {GFS_READY_UTC} UTC that day; for an ocean-only case, --ocean-only skips GFS")


def fetch(date: str, data_dir, *, include_gfs: bool = True, analysis: str | None = None,
          woa_months: str | None = None, log=say) -> dict:
    """Fetch public NOAA inputs for 00 UTC on ``date`` (YYYY-MM-DD) into ``data_dir``.

    With ``include_gfs=False`` (``--ocean-only``), downloads only ETOPO 2022, WOA23
    climatology and daily OISST v2.1 — skipping the GFS GRIB files needed only by
    the standalone air slab so a coupled atmosphere model can drive the ocean directly.
    ``woa_months`` (``--woa-months``) says which WOA23 months come (``WOA_MONTHS``); by default
    the start's month and the annual mean, and with ``--ocean-only`` the salinity of every month
    too, which gpuwm-global's tripolar ocean start reads.

    The day's files come first, so a day NOAA has not posted yet is refused (saying when it
    normally appears) before the large fixed files are downloaded. The last line gives the
    totals."""
    t_start = time.perf_counter()
    d = dt.date.fromisoformat(date)
    woa_months = woa_months or ("start" if include_gfs else "salinity")
    woa = woa_names(d.month, woa_months)
    root = Path(data_dir)
    fixed, dated = root / "fixed", root / "dated" / d.strftime("%Y%m%d")
    fixed.mkdir(parents=True, exist_ok=True)
    dated.mkdir(parents=True, exist_ok=True)
    manifest = {"date": date, "files": {}}
    got = {"n": 0, "bytes": 0}

    def get(url, p):
        _get(url, p, log)
        got["n"] += 1
        got["bytes"] += p.stat().st_size

    ym, ymd = d.strftime("%Y%m"), d.strftime("%Y%m%d")
    oisst = dated / "oisst.nc"
    if not oisst.exists():
        for suffix in ("", "_preliminary"):
            url = OISST.format(ym=ym, ymd=ymd, suffix=suffix)
            try:
                get(url, oisst)
                manifest["oisst_kind"] = "final" if not suffix else "preliminary"
                manifest["oisst_url"] = url
                break
            except urllib.error.HTTPError as exc:
                if exc.code != 404:
                    raise
        else:
            raise SystemExit(no_oisst_message(d))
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
    manifest["woa_months"] = woa_months
    if include_gfs:
        for h in (6, 12, 18, 24):
            p = dated / f"gfs.t00z.pgrb2.1p00.f{h:03d}"
            url = GFS.format(ymd=ymd, h=h)
            if not p.exists():
                try:
                    get(url, p)
                except urllib.error.HTTPError as exc:
                    if exc.code in (403, 404):   # the bucket answers 403 or 404 for a key it does not hold
                        raise SystemExit(no_gfs_message(d, url, exc.code)) from None
                    raise
            manifest["files"][f"dated/{p.name}"] = {"url": url, "sha256": _sha256(p)}

    want = {"ETOPO_2022_v1_60s_N90W180_bed.nc": ETOPO, **dict(woa)}
    for name, url in want.items():
        p = fixed / name
        if not p.exists():
            get(url, p)
        h = _sha256(p)
        if name in PINNED and PINNED[name] != h:
            raise SystemExit(f"fetch: {name} sha256 {h} is not the pinned {PINNED[name]}; "
                             "the file changed at its source or the download is damaged")
        manifest["files"][f"fixed/{name}"] = {"url": url, "sha256": h, "pinned": name in PINNED}

    if analysis == "rtofs":
        from .rtofs import fetch as fetch_rtofs
        manifest["analysis"] = fetch_rtofs(date, dated, log=log)
    elif analysis is not None:
        raise SystemExit(f"fetch: unknown analysis {analysis!r} (offered: rtofs)")
    (dated / "manifest.json").write_text(json.dumps(manifest, indent=2))
    files = manifest["files"]
    log(f"fetch: {date}: {len(files)} files in {root}; {got['n']} downloaded now ({got['bytes']:,} bytes), "
        f"{len(files) - got['n']} already there; {time.perf_counter() - t_start:.0f} s")
    return manifest
