# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The real grid keeps the seas ETOPO joins to the ocean, at their sills.

Before: the 0.25 degree grid had no Mediterranean (Gibraltar is under half a cell wet, so the flood
fill from the central Pacific removed the Med as a lake; the Black Sea and the Sea of Marmara went
with it), and the 1 degree grid had no Mediterranean, Black Sea or Red Sea. Now a sea cut off at
the grid's resolution is joined back through its deepest 60 arc-second passage when ETOPO joins it
below sea level, and the smoothing does not deepen that passage's sill, nor the sill of a basin the
grid and ETOPO both enclose (the Sulu Sea at 1 degree).

Needs ETOPO 2022 60 s (``fixed/ETOPO_2022_v1_60s_N90W180_bed.nc`` under ``GPUWM_OCEAN_DATA``) and a
day's OISST (``dated/*/oisst.nc``), as ``gpuwm-ocean init`` fetches them, and the
``gpuwm-ocean-bathy`` program; skipped without them. The OISST wet mask is needed as in init:
ETOPO alone counts the bed below sea level under the Greenland and Antarctic ice as water.
"""
import heapq
import json
import os
import subprocess
from collections import deque
from pathlib import Path

import numpy as np
import pytest

from gpuwm_ocean import grid as G


def _data() -> tuple[Path, Path]:
    for d in (os.environ.get("GPUWM_OCEAN_DATA"), str(G.default_dir()) if hasattr(G, "default_dir") else None):
        if d:
            p = Path(d) / "fixed" / "ETOPO_2022_v1_60s_N90W180_bed.nc"
            o = sorted((Path(d) / "dated").glob("*/oisst.nc"))
            if p.is_file() and o:
                return p, o[-1]
    pytest.skip("ETOPO 2022 60 s or a day's OISST not found (GPUWM_OCEAN_DATA)")


def _program() -> Path:
    from gpuwm_ocean.remap import program
    try:
        return program("gpuwm-ocean-bathy")
    except FileNotFoundError:
        pytest.skip("gpuwm-ocean-bathy is not built")


@pytest.fixture(scope="module")
def etopo_f32(tmp_path_factory):
    netCDF4 = pytest.importorskip("netCDF4")
    src, oisst = _data()
    out = tmp_path_factory.mktemp("etopo") / "etopo_ns.f32"
    with netCDF4.Dataset(str(oisst)) as o:
        o.set_auto_maskandscale(True)
        wet025 = np.isfinite(np.ma.filled(o.variables["sst"][0, 0].astype(np.float64), np.nan))
    for res, f in (("1", 4), ("0.25", 1)):            # the mask as gpuwm-ocean init makes it
        n = wet025.reshape(720 // f, f, 1440 // f, f).sum(axis=(1, 3))
        (n >= max(1, (f * f) // 2)).astype(np.uint8).tofile(out.parent / f"oisst_mask_{res}.u8")
    with netCDF4.Dataset(str(src)) as e:
        lat = np.asarray(e.variables["lat"][:])
        z = np.asarray(e.variables["z"][:], dtype=np.float32)
    if lat[0] < lat[-1]:
        z = z[::-1]
    z.astype("<f4").tofile(out)
    return out


def _grid(etopo_f32, res, tmp_path):
    out, rep = tmp_path / f"grid-{res}.bin", tmp_path / f"bathy-{res}.json"
    import gpuwm_ocean.data as D
    subprocess.run([str(_program()), "--res", res, "--etopo-f32", str(etopo_f32),
                    "--straits", str(Path(D.__file__).resolve().parent / "straits.tsv"),
                    "--oisst-mask", str(etopo_f32.parent / f"oisst_mask_{res}.u8"), "--out-bin", str(out),
                    "--out-json", str(rep)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert out.read_bytes()[:8] == G.GRID_MAGIC          # the grid program's number is stamped
    r = json.loads(rep.read_text())
    assert r["grid_program"] == G.GRID_PROGRAM
    return G.load_real(out), r


def _spill(h, wet, seed):
    """The largest, over wet 4-connected paths from seed, of the smallest depth on the path."""
    ny, nx = h.shape
    s = np.full(h.shape, -1.0)
    s[seed] = h[seed]
    done = np.zeros(h.shape, bool)
    q = [(-h[seed], seed[0], seed[1])]
    while q:
        v, j, i = heapq.heappop(q)
        if done[j, i]:
            continue
        done[j, i] = True
        for a, b in ((j, (i - 1) % nx), (j, (i + 1) % nx), (j - 1, i), (j + 1, i)):
            if 0 <= a < ny and wet[a, b] and not done[a, b]:
                w = min(-v, h[a, b])
                if w > s[a, b]:
                    s[a, b] = w
                    heapq.heappush(q, (-w, a, b))
    return s


def _box(g, lat0, lat1, lon0, lon1):
    lat = np.asarray(g["lat_t"])[:, None]
    lon = np.asarray(g["lon_t"])[None, :] % 360.0
    inlon = (lon >= lon0 % 360) & (lon <= lon1 % 360) if lon0 % 360 <= lon1 % 360 else (lon >= lon0 % 360) | (lon <= lon1 % 360)
    return (g["mask_t"] > 0.5) & (lat >= lat0) & (lat <= lat1) & inlon


@pytest.mark.parametrize("res,med_cells", [("1", 100), ("0.25", 1500)])
def test_the_seas_behind_narrow_straits_are_in_the_grid_at_their_sills(etopo_f32, tmp_path, res, med_cells):
    g, rep = _grid(etopo_f32, res, tmp_path)
    wet = g["mask_t"] > 0.5
    H = np.asarray(g["H"])
    ny, nx = H.shape
    # every wet cell is joined to the central Pacific
    seed = (ny // 2, nx // 2)
    seen = np.zeros_like(wet)
    seen[seed] = True
    dq = deque([seed])
    while dq:
        j, i = dq.popleft()
        for a, b in ((j, (i - 1) % nx), (j, (i + 1) % nx), (j - 1, i), (j + 1, i)):
            if 0 <= a < ny and wet[a, b] and not seen[a, b]:
                seen[a, b] = True
                dq.append((a, b))
    assert seen.sum() == wet.sum()
    # the Mediterranean is in (eastern basin and western basin), joined at Gibraltar's sill
    east, west = _box(g, 31, 38, 15, 30), _box(g, 36, 43, 1, 9)
    assert east.sum() + west.sum() >= med_cells, (east.sum(), west.sum())
    med = [s for s in rep["seas_joined"] if abs(s["sill_lat"] - 35.9) < 0.3 and abs(s["sill_lon"] - 354.3) < 0.5]
    assert med, rep["seas_joined"]
    sill = med[0]["sill_m"]
    assert 250.0 < sill < 320.0, sill                         # Camarinal sill in ETOPO 60 s: 283 m
    s = _spill(H, wet, seed)
    k = np.unravel_index(np.argmax(np.where(east, H, -1.0)), H.shape)
    assert H[k] > 2500.0                                      # the eastern Med's deep water is kept
    assert 100.0 <= s[k] <= 1.05 * sill + 10.0, s[k]          # and lies under Gibraltar's sill
    # the Black Sea at both: at 0.25 degree only through the strait table's Bosporus (land in
    # ETOPO 60 s)
    assert _box(g, 41, 46, 29, 40).sum() >= (20 if res == "1" else 400)
    # Bab-el-Mandeb's faces take the table's surveyed section (ETOPO 60 s has a 49 m sill there,
    # the Hanish Sill is 137 m): at 1 degree its narrowed faces keep over 5 % of their width
    if res == "1":
        lat, lon = np.asarray(g["lat_t"]), np.asarray(g["lon_t"]) % 360
        bab = [min(g["face_u"][j, i], g["face_v"][j, i]) for j in range(ny) for i in range(nx)
               if 12.0 < lat[j] < 14.0 and 42.0 < lon[i] < 44.0 and g["mask_t"][j, i] > 0.5]
        assert min(bab) > 0.05, bab
    if res == "1":
        assert _box(g, 14, 27, 34, 42).sum() >= 20            # the Red Sea (Bab-el-Mandeb)
        assert _box(g, 41, 46, 29, 40).sum() >= 20            # the Black Sea (in one cell with the Bosporus)
        # a strait narrower than its face carries its own cross-section: Gibraltar's faces at 1
        # degree keep under 15 % of their width (ETOPO's Camarinal section against a 1 degree
        # face 283 m deep); a face across the Isthmus of Panama, land in every 60 s column between
        # two wet cells, is closed
        lat, lon = np.asarray(g["lat_t"]), np.asarray(g["lon_t"]) % 360
        gib = [g["face_u"][j, i] for j in range(ny) for i in range(nx)
               if 35.0 < lat[j] < 37.0 and 353.0 < lon[i] < 355.0 and g["mask_u"][j, i] > 0.5]
        assert gib and min(gib) < 0.15, gib
        jp, ip = int(np.argmin(np.abs(lat - 8.5))), int(np.argmin(np.abs(lon - 281.5)))
        assert g["mask_v"][jp, ip] < 0.5 or g["face_v"][jp, ip] == 0.0   # 8.5 N -> 9.5 N at 78.5 W
    # the Sulu Sea keeps its sill: ETOPO 453 m, about 700 m in the 1 degree cell means; plain smoothing
    # made it 1,612 m and the start's 10 C deep Sulu water met the Celebes Sea's 3.6 C water at depth
    # (a near-bottom current of 3 to 4 m/s on days 1 and 2 of a coupled run)
    sulu = _box(g, 7, 10, 119, 122.5)
    k = np.unravel_index(np.argmax(np.where(sulu, H, -1.0)), H.shape)
    assert H[k] > 1200.0, H[k]
    # at 0.25 degree too: the cell means give 260 m, ETOPO 282-453 m; the basin was dropped from the
    # sill keeping because the grid's sill was the shallower, and the smoothing took it to 512 m
    # (at rx0 0.10, a 7 m/s gravity current into the Celebes Sea)
    assert s[k] < (800.0 if res == "1" else 400.0), s[k]
    # the sea floor meets its slope limit: at 0.25 degree 0.10, so the deepest levels' rx1 (21.2 x rx0
    # with the 30 stretched levels) is at most about 2.1 (at 0.20, rx1 4.2, a near-bottom current on the
    # Sumatra slope grew past 3 m/s from day 10); at 1 degree 0.20 (0.10 took the eastern Mediterranean
    # to 909 m, under the 2,500 m asserted above); on the shelves (the shallower neighbour under 200 m)
    # 0.35 at both (grid program 8: by resolution and shelf-aware; rx0_final is each pair's rx0 over its
    # own limit, expressed at rx0_max)
    assert rep["rx0_max"] == (0.20 if res == "1" else 0.10), rep["rx0_max"]
    assert rep["rx0_shelf"] == 0.35 and rep["shelf_depth_m"] == 200.0, rep
    assert rep["rx0_final"] <= (0.204 if res == "1" else 0.102) + 1e-9, rep["rx0_final"]


def test_gibraltar_is_one_strait_closed_below_its_sill(etopo_f32, tmp_path):
    # Grid program 7 kept every face touching a joined sea's cell open, one 60 s cell at the face's full depth,
    # when no 60 s water joined its two cells. At 1 degree the face at 36.5 N between 6.5 W and 5.5 W has the
    # Atlantic's coastal water west of Tarifa in both cells but none joining the Gulf of Cadiz to the
    # Mediterranean north of 36 N; open over its 326 m it was a second Gibraltar under the 283 m Camarinal
    # sill, and the Mediterranean's water below the sill drained through it (0.1 Sv out, every day)
    g, rep = _grid(etopo_f32, "1", tmp_path)
    lat, lon = np.asarray(g["lat_t"]), np.asarray(g["lon_t"]) % 360
    H = np.asarray(g["H"])
    zf = np.concatenate([[0.0], np.cumsum(np.asarray(g["dz_frac"]))])
    i = int(np.argmin(np.abs(lon - 353.5)))
    j35, j36 = int(np.argmin(np.abs(lat - 35.5))), int(np.argmin(np.abs(lat - 36.5)))
    assert g["mask_u"][j36, i] < 0.5 and g["face_u"][j36, i] == 0.0
    sill = [s for s in rep["seas_joined"] if abs(s["sill_lat"] - 35.9) < 0.3 and abs(s["sill_lon"] - 354.3) < 0.5][0]["sill_m"]
    fz = G.face_levels(g, "u")
    # the one open face from the Atlantic into the Mediterranean is closed on every level below the sill
    assert g["mask_u"][j35, i] > 0.5 and 0.03 < g["face_u"][j35, i] < 0.15
    hf = 0.5 * (H[j35, i] + H[j35, i + 1])
    assert (fz[zf[:-1] * hf > sill + 10.0, j35, i] == 0.0).all()
    # no face anywhere keeps the old floor (one 60 s cell of its width on every level, with no level block):
    # every narrowed open face is open level by level, closed below its water or its sea's sill
    nx = int(g["nx"])
    for k in ("u", "v"):
        lev = {int(c) for c in g["face_lev_" + k]["cells"]}
        narrowed = np.nonzero(((np.asarray(g["face_" + k]) < 1.0) & (np.asarray(g["mask_" + k]) > 0.5)).ravel())[0]
        floor = [(k, float(lat[c // nx]), float(lon[c % nx])) for c in narrowed if int(c) not in lev]
        assert not floor, floor


def test_gibraltar_at_a_quarter_degree_is_its_sill_section_closed_below_the_sill(etopo_f32, tmp_path):
    # Grid program 8 left the 0.25 degree face at 5.75 W (35.875 N) open across its width: every 60 s column
    # between its two cells is at least half wet, so it was a wall-to-wall section at its cells' mean depth,
    # 27.8 km x 317 m = 8.8 km2, open below the Camarinal Sill (283 m in ETOPO 60 s), where the water that
    # joins its two cells is 3.0 km2; the strait carried 1.47 / 1.61 Sv in / out (published 0.81 / 0.78). It is
    # the strait's only passage, so it now takes its joined water's width level by level, closed below the sill
    g, rep = _grid(etopo_f32, "0.25", tmp_path)
    lat, lon = np.asarray(g["lat_t"]), np.asarray(g["lon_t"]) % 360
    H = np.asarray(g["H"])
    zf = np.concatenate([[0.0], np.cumsum(np.asarray(g["dz_frac"]))])
    j, i = int(np.argmin(np.abs(lat - 35.875))), int(np.argmin(np.abs(lon - 354.125)))
    assert g["mask_u"][j, i] > 0.5 and 0.25 < g["face_u"][j, i] < 0.45, g["face_u"][j, i]
    fz = G.face_levels(g, "u")
    hf = 0.5 * (H[j, i] + H[j, i + 1])
    assert hf > 300.0 and (fz[zf[:-1] * hf > 290.0, j, i] == 0.0).all(), fz[:, j, i]
    assert fz[0, j, i] > fz[-2, j, i] > 0.0            # wider at the surface than near the sill
    # the rule touches only a strait's only passage: one face at 0.25 degree, all Gibraltar's
    assert rep["strait_faces"]["sill_faces"] == 1


def test_the_dover_strait_at_a_quarter_degree_has_its_section(etopo_f32, tmp_path):
    # At 0.25 degree the Dover Strait crosses a cell corner aslant and Cap Gris-Nez stands in the corner cell
    # (50.875 N 1.625 E): the face rule took the cape as a strait on both of that cell's open faces, 0.36 and 0.25
    # of their widths, so the strait's section in the grid (the faces across 51.0 N from 1.25 E to 1.75 E) was
    # 0.67 km2 against ETOPO's 1.21 km2 (32.3 km x 37.6 m on the narrowest line), and a storm surge went through it
    # at 3.03 m/s in the coupled run of 2026-11-08 (day 10). The strait table's Dover row (kind `faces`) gives the
    # two faces the strait's width and burns nothing
    g, rep = _grid(etopo_f32, "0.25", tmp_path)
    lat, lon = np.asarray(g["lat_t"]), np.asarray(g["lon_t"]) % 360
    H = np.asarray(g["H"])
    j = int(np.argmin(np.abs(lat - 50.875)))
    i1, i2 = int(np.argmin(np.abs(lon - 1.375))), int(np.argmin(np.abs(lon - 1.625)))
    assert g["mask_u"][j, i1] > 0.5 and g["face_u"][j, i1] > 0.99, g["face_u"][j, i1]
    assert g["mask_v"][j, i2] > 0.5 and g["face_v"][j, i2] > 0.99, g["face_v"][j, i2]
    dxv = np.asarray(g["dx_v"])
    section = sum(g["face_v"][j, i] * g["mask_v"][j, i] * dxv[j] * 0.5 * (H[j, i] + H[j + 1, i]) for i in (i1, i2))
    assert section > 1.0e6, section                    # m2: the two faces across 51.0 N
    # the 60 s depths are the source's: the cells' depths are those of a grid without the row
    assert 20.0 < H[j, i2] < 35.0 and 30.0 < H[j, i1] < 45.0, (H[j, i1], H[j, i2])


def test_shallow_seas_keep_their_own_depth(etopo_f32, tmp_path):
    # Before grid program 6 every column was at least 100 m deep: at 1 degree 19 of the Persian Gulf's 22
    # cells sat on that floor (mean 107.5 m; 53 m on the 10 m floor, 38 m in ETOPO's raw cell means),
    # every Yellow Sea cell (100 m against 46 m), and the North Sea averaged 149 m against 113 m. A column
    # that deep holds that much more heat: the coupled Gulf cooled 1.4 K in 14 November days against
    # OISST's 3.0 K.
    g, rep = _grid(etopo_f32, "1", tmp_path)
    wet = g["mask_t"] > 0.5
    H = np.asarray(g["H"])
    area = np.asarray(g["area_t"])

    def mean(m):
        return float((H * area * m).sum() / (area * m).sum())
    gulf = _box(g, 23.8, 30.6, 47.8, 56.3)
    assert gulf.sum() >= 15
    assert mean(gulf) < 60.0, mean(gulf)
    assert mean(_box(g, 33, 41, 117.5, 127)) < 60.0         # the Yellow Sea
    assert mean(_box(g, 51, 61, -4, 9)) < 125.0              # the North Sea
    assert mean(_box(g, -17.5, -10, 135, 142)) < 70.0        # the Gulf of Carpentaria
    assert H[wet].min() < 100.0 and rep["H_min_m"] < 100.0
    assert G.H_MIN_M <= H[wet].min()
    assert (gulf & (H <= G.H_MIN_M + 1e-6)).sum() <= 1
    assert rep["rx0_final"] <= 0.20 * 1.02 + 1e-9          # the slope limit is still met everywhere


def test_the_slope_ladder_stays_out_of_the_shallow_seas(etopo_f32, tmp_path):
    # Grid program 6 limited every pair of neighbours to rx0 0.20: between the Persian Gulf (ETOPO's raw cell
    # means 38 m) and the Gulf of Oman, 3,000 m two cells away, the 1.5x ladder climbed into the Gulf (52.9 m;
    # 31 m -> 161 m beside Hormuz) and the coupled Gulf stayed 0.66 K over OISST at day 10. On the shelves
    # (the shallower neighbour under 200 m) the limit is now 0.35.
    g, rep = _grid(etopo_f32, "1", tmp_path)
    H = np.asarray(g["H"])
    area = np.asarray(g["area_t"])

    def mean(m):
        return float((H * area * m).sum() / (area * m).sum())
    assert mean(_box(g, 23.8, 30.6, 47.8, 56.3)) < 47.0      # the Persian Gulf: 52.9 m before
    assert mean(_box(g, 66, 73, 180, 200)) < 72.0           # the Chukchi Sea: 81.5 m before
    assert rep["rx0_shelf"] == 0.35 and rep["shelf_depth_m"] == 200.0 and rep["rx0_max"] == 0.20
    assert rep["rx0_final"] <= 0.20 * 1.02 + 1e-9           # every pair meets its own limit


def test_a_shallow_sea_behind_its_only_connection_keeps_its_depth(etopo_f32, tmp_path):
    # grid program 10. The Sea of Azov is 8-11 m deep in ETOPO's 1 degree cell means and joins the Black Sea by
    # one face, Kerch. Grid program 9's slope limit climbed from the 900 m Black Sea cell south of Kerch up into the
    # whole sea, across Kerch and the faces the grid closes over Crimea and Taman: 338-566 m (median 377 m), so a
    # 14 m sea was held as hundreds of metres of Black Sea water.
    g, rep = _grid(etopo_f32, "1", tmp_path)
    azov = _box(g, 45.25, 47.5, 34.8, 39.5)
    H = np.asarray(g["H"])[azov]
    assert azov.sum() >= 4, azov.sum()
    assert np.median(H) < 20.0 and H.max() < 40.0, H
    assert rep["shallow_seas_kept"] >= 1
    # the Black Sea beside it is not shoaled to meet the sea: its cell south of Kerch keeps over 900 m
    j = int(np.argmin(np.abs(np.asarray(g["lat_t"]) - 44.5)))
    i = int(np.argmin(np.abs(np.asarray(g["lon_t"]) % 360.0 - 36.5)))
    assert g["H"][j, i] > 900.0, g["H"][j, i]
