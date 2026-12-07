# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The analysed air that drives a real case through its run: NOAA GFS, every 6 hours.

A forced ocean and sea-ice model takes its surface fluxes from a prescribed near-surface
atmosphere through bulk formulae (Large and Yeager 2004, 2009; the forced ocean-ice protocol of
Griffies et al. 2009). The air is not changed by the ocean: the analysed near-surface air
already holds the real atmosphere's answer to the real sea, and the atmosphere above it carries
the heat and water away. A relaxed air slab that also takes the model's own fluxes counts the
surface's effect twice and lets the air hold what the sea gives it: on the real 1 degree month
of 0.1.1 the slab's air grew moister and its wind fell, the turbulent heat loss collapsed and the
sea surface warmed by 2.6 K in 30 days (docs/ocean.md, "The air").

The table (:data:`FIELDS`) names each air field, the GRIB record it is read from and how it is
held in time:

- ``state`` fields (2 m temperature and specific humidity, 10 m wind, surface pressure) are
  instantaneous values every 6 hours, linear in time between them;
- ``mean`` fields (downward short and long wave at the surface, precipitation) are the 6-hour
  means GFS writes, held over their 6 hours.

Which forecast gives each 6 hours (:func:`plan`): the hours 6 to 24 of the 00 UTC cycle of the
same day (the analysed day: the shortest forecasts that carry the 6-hour means), and the 00 UTC
analysis of the start day for the first instant. A day with no cycle yet (a forecast: the run
goes past today) takes the newest 00 UTC cycle's forecast at its lead, out to GFS's last hour
(384 h); past that the last forecast hour is held, and the plan says so for each record.

Only the eight records are downloaded from each GRIB file, by byte range from the ``.idx``
inventory NOAA publishes beside it (about 0.6 MB a file, not 44 MB).
"""
from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import hashlib
import json
from pathlib import Path
import urllib.error
import urllib.request

import numpy as np

from .fetch import GFS, USER_AGENT

#: (air field, GRIB inventory name, short name of :data:`gpuwm_ocean.data.grib.GFS_FIELDS`, kind)
FIELDS = (
    ("T_atm", "TMP:2 m above ground", "2t", "state"),
    ("q_atm", "SPFH:2 m above ground", "2sh", "state"),
    ("u_atm", "UGRD:10 m above ground", "10u", "state"),
    ("v_atm", "VGRD:10 m above ground", "10v", "state"),
    ("p_atm", "PRES:surface", "sp", "state"),
    ("swdn_atm", "DSWRF:surface", "sdswrf", "mean"),
    ("lwdn_atm", "DLWRF:surface", "sdlwrf", "mean"),
    ("precip_atm", "PRATE:surface", "prate", "mean"),
)
STATE = tuple(f[0] for f in FIELDS if f[3] == "state")
MEAN = tuple(f[0] for f in FIELDS if f[3] == "mean")
#: GFS's last forecast hour
LAST_LEAD = 384
RECORD_S = 6 * 3600.0


def _day(date) -> dt.date:
    return date if isinstance(date, dt.date) else dt.date.fromisoformat(str(date)[:10])


def _url(cycle: dt.date, lead: int) -> str:
    return GFS.format(ymd=cycle.strftime("%Y%m%d"), h=lead)


def _exists(url: str) -> bool:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status == 200
    except urllib.error.HTTPError as exc:
        if exc.code in (403, 404):
            return False
        raise


def plan(date, days: float, *, exists=None) -> list[dict]:
    """The 6-hourly records a run of ``days`` days from 00 UTC of ``date`` needs: for each, its
    time (s from the start), the cycle and lead it is read from, and whether it is the analysed
    day's own short forecast (``analysed``), a later day's forecast (``forecast``) or the last
    forecast hour held (``held``). ``exists(url)`` says whether an inventory is published (the
    network by default)."""
    probe = exists or (lambda u: _exists(u + ".idx"))
    seen: dict[str, bool] = {}

    def exists(u):
        if u not in seen:
            seen[u] = bool(probe(u))
        return seen[u]
    d0 = _day(date)
    n = int(np.ceil(float(days) * 4.0 - 1e-9))
    out = [{"k": 0, "t_s": 0.0, "cycle": d0.isoformat(), "lead": 0, "source": "analysis"}]
    newest = None            # the newest cycle with every hour out to LAST_LEAD (found once, if needed)
    for k in range(1, n + 1):
        day, part = divmod(k - 1, 4)
        cyc = d0 + dt.timedelta(days=day)
        lead = 6 * (part + 1)
        if exists(_url(cyc, 24)):
            out.append({"k": k, "t_s": k * RECORD_S, "cycle": cyc.isoformat(), "lead": lead, "source": "analysed"})
            continue
        if newest is None:
            c, oldest = cyc, cyc - dt.timedelta(days=3)
            while c >= oldest and not exists(_url(c, LAST_LEAD)):
                c -= dt.timedelta(days=1)
            if c < oldest:
                raise SystemExit(f"air: no GFS 00 UTC cycle with forecasts to {LAST_LEAD} h was found from "
                                 f"{cyc.isoformat()} back to {oldest.isoformat()}")
            newest = c
        lead = int(round((k * RECORD_S - (newest - d0).days * 86400.0) / 3600.0))
        src = "forecast"
        if lead > LAST_LEAD:
            lead, src = LAST_LEAD, "held"
        out.append({"k": k, "t_s": k * RECORD_S, "cycle": newest.isoformat(), "lead": lead, "source": src})
    return out


def _wanted(lead: int) -> list[str]:
    """The inventory lines (without their numbers and offsets) one record reads."""
    if lead == 0:
        return [f"{g}:anl:" for _, g, _, kind in FIELDS if kind == "state"]
    out = []
    for _, g, _, kind in FIELDS:
        out.append(f"{g}:{lead} hour fcst:" if kind == "state" else f"{g}:{lead - 6}-{lead} hour ave fcst:")
    return out


def _ranges(idx_text: str, wanted: list[str]) -> list[tuple[int, int | None]]:
    """Byte ranges (first, last inclusive or None for the end) of the wanted records, adjacent
    records merged into one range."""
    lines = [ln.split(":", 3) for ln in idx_text.strip().splitlines()]
    offs = [int(p[1]) for p in lines]
    rows = []
    for w in wanted:
        hits = [i for i, p in enumerate(lines) if len(p) == 4 and p[3] == w]
        if len(hits) != 1:
            raise SystemExit(f"air: the GFS inventory has {len(hits)} records '{w}' (one expected)")
        rows.append(hits[0])
    rows.sort()
    out: list[list] = []
    for i in rows:
        lo, hi = offs[i], (offs[i + 1] - 1 if i + 1 < len(offs) else None)
        if out and out[-1][1] is not None and out[-1][1] + 1 == lo:
            out[-1][1] = hi
        else:
            out.append([lo, hi])
    return [tuple(r) for r in out]


def _get_bytes(url: str, rng=None, attempts: int = 6) -> bytes:
    import time
    hdr = {"User-Agent": USER_AGENT}
    if rng is not None:
        hdr["Range"] = f"bytes={rng[0]}-" + ("" if rng[1] is None else str(rng[1]))
    for i in range(attempts):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=120) as r:
                data = r.read()
                want = r.headers.get("Content-Length")
                if want is not None and len(data) != int(want):
                    raise ConnectionError("short transfer")
                return data
        except urllib.error.HTTPError as exc:
            if exc.code < 500 or i == attempts - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            if i == attempts - 1:
                raise
        time.sleep(5 * (i + 1))
    raise RuntimeError("unreachable")


def record_path(data_dir, cycle: str, lead: int) -> Path:
    return Path(data_dir) / "air" / cycle.replace("-", "") / f"gfs.t00z.pgrb2.1p00.f{lead:03d}.air.grib2"


def fetch_record(data_dir, cycle: str, lead: int) -> Path:
    """One record's eight GRIB messages (byte ranges of the published file), kept under
    ``data_dir/air/<cycle>/``."""
    p = record_path(data_dir, cycle, lead)
    if p.exists():
        return p
    url = _url(_day(cycle), lead)
    idx = _get_bytes(url + ".idx").decode()
    data = b"".join(_get_bytes(url, r) for r in _ranges(idx, _wanted(lead)))
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(p)
    return p


def _say(msg: str) -> None:
    print(msg, flush=True)


def fetch(date, days: float, data_dir, *, log=_say, workers: int = 8) -> dict:
    """Download the records a run of ``days`` days from ``date`` needs; returns the plan with
    each record's file and sha256 (written to ``data_dir/air/plan-<date>-<days>d.json``)."""
    recs = plan(date, days)
    need = {(r["cycle"], r["lead"]) for r in recs}
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        paths = dict(zip(sorted(need), ex.map(lambda cl: fetch_record(data_dir, *cl), sorted(need))))
    for r in recs:
        p = paths[(r["cycle"], r["lead"])]
        r["file"] = str(p.relative_to(Path(data_dir)))
        r["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    kinds = {s: sum(1 for r in recs if r["source"] == s) for s in ("analysis", "analysed", "forecast", "held")}
    log(f"air: {len(recs)} records of GFS air for {float(days):g} days from {_day(date).isoformat()} "
        f"({', '.join(f'{v} {k}' for k, v in kinds.items() if v)})")
    out = {"date": _day(date).isoformat(), "days": float(days), "records": recs, "kinds": kinds}
    (Path(data_dir) / "air" / f"plan-{_day(date).isoformat()}-{float(days):g}d.json").write_text(json.dumps(out, indent=1))
    return out


def _read(path: Path, lead: int) -> dict:
    """The fields one record holds (GFS 1 degree grid, rows 90N..90S), decoded by gpuwm's own GRIB2
    reader (:mod:`gpuwm_ocean.data.grib`): the state fields at the time, the means as time averages."""
    from . import grib
    want = STATE if lead == 0 else STATE + MEAN
    short = {name: s for name, _g, s, _k in FIELDS}
    got = grib.read(path, [short[k] for k in want])
    miss = [k for k in want if short[k] not in got]
    if miss:
        raise SystemExit(f"air: {path.name} lacks {', '.join(miss)}")
    return {k: got[short[k]] for k in want}


def build_table(plan_: dict, data_dir, lat_deg: np.ndarray, lon_deg: np.ndarray) -> dict:
    """The air table on the air mesh's cells: ``t_s`` (records), each state field (records,
    cells) and each mean field (records, cells; a record's mean is the 6 hours that end at it,
    and record 0 takes record 1's)."""
    from .case import _bilinear
    recs = plan_["records"]
    n = len(recs)
    tab = {"t_s": np.array([r["t_s"] for r in recs], dtype=np.float64)}
    for k in STATE + MEAN:
        tab[k] = np.zeros((n, lat_deg.size), dtype=np.float64)
    for i, r in enumerate(recs):
        f = _read(Path(data_dir) / r["file"], r["lead"])
        for k, v in f.items():
            tab[k][i] = _bilinear(v, lat_deg, lon_deg)
    if n > 1:
        for k in MEAN:
            tab[k][0] = tab[k][1]
    tab["source"] = np.array([f'{r["source"]} {r["cycle"]} f{r["lead"]:03d}' for r in recs])
    return tab


def write_case_air(case_dir, plan_: dict, data_dir, mesh: dict) -> dict:
    """``air.npz`` in a case folder: the air table on the case's air mesh."""
    lat, lon = np.rad2deg(np.asarray(mesh["lat"])), np.rad2deg(np.asarray(mesh["lon"]))
    tab = build_table(plan_, data_dir, lat, lon)
    np.savez(Path(case_dir) / "air.npz", **tab)
    return {"records": int(tab["t_s"].size), "days": float(tab["t_s"][-1] / 86400.0), "kinds": plan_["kinds"],
            "first_forecast_record": next((str(s) for s in tab["source"] if not str(s).startswith(("analysis", "analysed"))),
                                          None)}


class AirTable:
    """A case's air table on the card, read at any time of the run (linear in time for the state
    fields, held over each 6 hours for the means)."""

    def __init__(self, cp, path) -> None:
        z = np.load(path)
        self.cp = cp
        self.t = np.asarray(z["t_s"], dtype=np.float64)
        self.end_s = float(self.t[-1])
        self.source = [str(s) for s in z["source"]] if "source" in z.files else []
        self.fields = {k: cp.asarray(np.ascontiguousarray(z[k], dtype=np.float64)) for k in STATE + MEAN}
        # on the card: the five state fields in one launch, each rounded as the separate operations
        # round, and a mean copied only when its 6 hours change. The round-to-nearest intrinsics are
        # never contracted, whatever the compile options: a --fmad=false request is dropped by
        # gpuwm's compile hook outside strict numerics, so with the flag alone the air (and the run)
        # depended on whether gpuwm had been imported before this kernel was first compiled
        self._lerp = None
        if hasattr(cp, "ElementwiseKernel"):
            n = len(STATE)
            self._lerp = cp.ElementwiseKernel(
                ", ".join([f"float64 a{i}, float64 b{i}" for i in range(n)] + ["float64 w"]),
                ", ".join(f"float64 o{i}" for i in range(n)),
                " ".join(f"o{i} = __dadd_rn(a{i}, __dmul_rn(w, __dsub_rn(b{i}, a{i})));" for i in range(n)),
                "gpuwm_ocean_air_lerp_rn")
        self._held: dict = {}

    def where(self, t: float) -> tuple[int, float, int]:
        """(record before, weight of the record after, record whose 6-hour mean holds) at ``t``."""
        t = float(t)
        if t < -1e-6 or t > self.end_s + 1e-6:
            raise ValueError(f"the air table covers 0 to {self.end_s / 86400.0:g} days; time {t / 86400.0:g} days "
                             "is outside it")
        k = int(np.clip(np.searchsorted(self.t, t, side="right") - 1, 0, max(self.t.size - 2, 0)))
        if self.t.size == 1:
            return 0, 0.0, 0
        w = (t - self.t[k]) / (self.t[k + 1] - self.t[k])
        w = min(max(w, 0.0), 1.0)
        return k, w, k + 1

    def fill(self, t: float, out: dict, *, keep: bool = False) -> None:
        """Write the air at time ``t`` into ``out`` (field -> array on the air mesh) in place.
        ``keep``: ``out`` is a run's own buffers, written every step; a mean field is then
        written only when its 6 hours change (nothing else writes those buffers)."""
        k, w, m = self.where(t)
        f = self.fields
        if w == 0.0:
            for name in STATE:
                out[name][...] = f[name][k]
        elif self._lerp is not None:
            args = [x for name in STATE for x in (f[name][k], f[name][k + 1])]
            self._lerp(*args, w, *(out[name] for name in STATE))
        else:
            for name in STATE:
                out[name][...] = f[name][k] + w * (f[name][k + 1] - f[name][k])
        for name in MEAN:
            if keep:
                key = id(out[name])
                held = self._held.get(key)
                if held is not None and held[0] == m and held[1] is out[name]:
                    continue
                self._held[key] = (m, out[name])
            out[name][...] = f[name][m]

    def forget(self) -> None:
        """Forget which 6 hours each run buffer holds (a run reloads its buffers)."""
        self._held.clear()

    def at(self, t: float) -> dict:
        """The air at time ``t``, in new arrays."""
        cp = self.cp
        out = {k: cp.empty(self.fields[k].shape[1], dtype=np.float64) for k in STATE + MEAN}
        self.fill(t, out)
        return out
