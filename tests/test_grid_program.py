# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""A grid built by an older grid program is refused by name, with the init line that rebuilds it.

The grid program changed in 0.1.0 (the Mediterranean, Black and Red Seas joined at their sills, enclosed
basins keep their sills): a case built before it has another sea floor and another start, so the model,
the gradient check, the sensitivity map and the coupling interface refuse it rather than run it.
"""
import json
import struct

import numpy as np
import pytest

from gpuwm_ocean import grid as G


def _bathy_source() -> str:
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "rust" / "bathy" / "src" / "main.rs"
    if not p.is_file():
        pytest.skip("needs a source checkout (rust/ beside tests/)")
    return p.read_text(encoding="utf-8")


def _case(tmp, magic, rep=None):
    ny, nx, nz = 4, 8, 3
    rng = np.random.default_rng(0)
    parts = [magic, struct.pack("<III", ny, nx, nz)]
    arrays = [rng.random(n) for n in (ny, nx, ny + 1, nx + 1, ny, ny, ny, ny)]
    arrays += [rng.random(ny * nx) for _ in range(7)]
    arrays += [rng.random(nz), rng.random(nz), rng.random(nz), rng.random(nz + 1)]
    parts += [a.astype("<f8").tobytes() for a in arrays]
    if magic == G.GRID_MAGIC:      # this release's grids end with the face shares
        parts += [b"FACE0001", np.ones(2 * ny * nx).astype("<f8").tobytes(),
                  b"FDEP0001", np.zeros(2 * ny * nx).astype("<f8").tobytes(),
                  b"FLEV0001", struct.pack("<II", 0, 0)]
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "grid.bin").write_bytes(b"".join(parts))
    if rep is not None:
        (tmp / "case.json").write_text(json.dumps(rep))
    return tmp


def test_this_release_writes_and_reads_its_grid_program():
    assert G.GRID_PROGRAM >= 8 and G.GRID_MAGIC == b"RGRD%04d" % G.GRID_PROGRAM


def test_the_grid_program_and_its_floor_agree_between_rust_and_python():
    import inspect
    import re
    from pathlib import Path
    from gpuwm_ocean.cli import build_parser
    from gpuwm_ocean.data.case import build_case
    src = _bathy_source()
    assert int(re.search(r"const GRID_PROGRAM: u32 = (\d+);", src).group(1)) == G.GRID_PROGRAM
    assert float(re.search(r"const H_MIN_M: f64 = ([0-9.]+);", src).group(1)) == G.H_MIN_M
    assert re.search(r"let mut h_min = H_MIN_M;", src)
    # the floor is the shallow seas' own depth, not the 100 m it was before grid program 6
    assert G.H_MIN_M <= 20.0
    assert inspect.signature(build_case).parameters["h_min"].default is None   # None: G.H_MIN_M
    init = build_parser()._subparsers._group_actions[0].choices["init"]
    assert init.parse_args(["--date", "2026-11-08", "--res", "1", "--out", "x"]).h_min is None
    assert init.parse_args(["--date", "2026-11-08", "--res", "1", "--out", "x", "--h-min", "100"]).h_min == 100.0


def test_the_slope_limits_agree_between_rust_and_python():
    # grid program 8: off the shelves by resolution (0.10 at 0.25 degree, 0.20 at 1 and 0.5), on the shelves
    # (the shallower neighbour under 200 m) 0.35 at every resolution; init's default is the program's
    import inspect
    import re
    from pathlib import Path
    from gpuwm_ocean.cli import build_parser
    from gpuwm_ocean.data import case as C
    src = _bathy_source()
    num = lambda name: float(re.search(rf"const {name}: f64 = ([0-9.]+);", src).group(1))  # noqa: E731
    assert G.RX0_OFF_SHELF == {"1": num("RX0_DEEP"), "0.5": num("RX0_DEEP"), "0.25": num("RX0_DEEP_025")}
    assert G.RX0_OFF_SHELF == {"1": 0.20, "0.5": 0.20, "0.25": 0.10}
    assert (G.SHELF_M, G.RX0_SHELF) == (num("SHELF_M"), num("RX0_SHELF")) == (200.0, 0.35)
    assert C.RX0_DEFAULT is G.RX0_OFF_SHELF
    assert inspect.signature(C.build_case).parameters["rx0_max"].default is None
    init = build_parser()._subparsers._group_actions[0].choices["init"]
    assert init.parse_args(["--date", "2026-11-08", "--res", "0.25", "--out", "x"]).rx0_max is None


def test_an_older_grid_is_refused_with_the_init_line(tmp_path):
    case = _case(tmp_path / "old", b"RGRD0001", {"date": "2026-11-08", "res_deg": 1.0,
                                                  "include_air": False, "start": "rtofs"})
    with pytest.raises(SystemExit) as e:
        G.load_real(case / "grid.bin")
    msg = str(e.value)
    assert "older gpuwm-ocean grid program" in msg
    assert f"gpuwm-ocean init --date 2026-11-08 --res 1 --ocean-only --start rtofs --out {case}" in msg
    with pytest.raises(SystemExit, match="Rebuild the case: gpuwm-ocean init"):
        G.check_grid_program(case)


def test_a_seas_and_sills_grid_without_face_shares_is_refused(tmp_path):
    # 337c2d6's grids (RGRD0002): the seas joined, every strait a full cell wide
    case = _case(tmp_path / "g2", b"RGRD0002", {"date": "2026-11-08", "res_deg": 1.0, "include_air": False,
                                                 "start": "rtofs"})
    with pytest.raises(SystemExit, match=r"older gpuwm-ocean grid program \(2;"):
        G.load_real(case / "grid.bin")


def test_a_grid_without_the_surveyed_straits_is_refused(tmp_path):
    # d082bb8's grids (RGRD0003): face shares from ETOPO alone, no friction factor
    case = _case(tmp_path / "g3", b"RGRD0003", {"date": "2026-11-08", "res_deg": 1.0})
    with pytest.raises(SystemExit, match=r"older gpuwm-ocean grid program \(3;"):
        G.load_real(case / "grid.bin")


def test_a_grid_without_the_open_share_by_depth_is_refused(tmp_path):
    # 05e972b's grids (RGRD0004): a narrowed face open over the full depth of its two cells
    case = _case(tmp_path / "g4", b"RGRD0004", {"date": "2026-11-08", "res_deg": 1.0})
    with pytest.raises(SystemExit, match=r"older gpuwm-ocean grid program \(4;"):
        G.load_real(case / "grid.bin")


def test_a_grid_with_the_100_m_floor_is_refused(tmp_path):
    # c5c2128's grids (RGRD0005): every column at least 100 m deep, so 86 % of the Persian Gulf's 1 degree
    # cells (38 m in ETOPO's raw cell means) and every shallow shelf sat on the floor
    case = _case(tmp_path / "g5", b"RGRD0005", {"date": "2026-11-08", "res_deg": 1.0, "include_air": False,
                                                 "start": "rtofs"})
    with pytest.raises(SystemExit, match=r"older gpuwm-ocean grid program \(5;") as e:
        G.load_real(case / "grid.bin")
    assert "shallow seas and shelves keep their own depth" in str(e.value)
    assert f"--ocean-only --start rtofs --out {case}" in str(e.value)


def test_a_grid_with_one_slope_limit_everywhere_is_refused(tmp_path):
    # e30db99's grids (RGRD0006): the 10 m floor, but the slope limit 0.20 on the shelves too, so the ladder
    # between the Persian Gulf and the Gulf of Oman climbed into the Gulf (52.9 m in the grid, 38 m in ETOPO)
    case = _case(tmp_path / "g6", b"RGRD0006", {"date": "2026-11-08", "res_deg": 1.0, "include_air": False,
                                                 "start": "rtofs"})
    with pytest.raises(SystemExit, match=r"older gpuwm-ocean grid program \(6;") as e:
        G.load_real(case / "grid.bin")
    assert "not deepened by the slope limit" in str(e.value)


def test_a_grid_with_one_slope_limit_at_every_resolution_is_refused(tmp_path):
    # e4186cf's grids (RGRD0007): the shelf limit, but rx0 0.20 off the shelves at 0.25 degree too (a near-bottom
    # current on the Sumatra slope passed 3 m/s by day 11), the Sulu Sea's sill not kept at 0.25 degree, and
    # joined strait sections as thin as their 60 s water (a 0.125 m section under ice ran at 5.7 m/s)
    case = _case(tmp_path / "g7", b"RGRD0007", {"date": "2026-11-08", "res_deg": 0.25, "include_air": False,
                                                 "start": "rtofs"})
    with pytest.raises(SystemExit, match=r"older gpuwm-ocean grid program \(7;") as e:
        G.load_real(case / "grid.bin")
    assert "rx0 0.10 at 0.25 degree" in str(e.value)
    assert f"--res 0.25 --ocean-only --start rtofs --out {case}" in str(e.value)


def test_a_grid_with_the_second_gibraltar_is_refused(tmp_path):
    # e4186cf's grids (RGRD0007): a face touching a joined sea's cell with no 60 s water joining its two cells
    # kept one 60 s cell open over its full depth (at 1 degree a channel beside Gibraltar, 326 m deep under
    # the 283 m sill, through which the Mediterranean's deep water drained 0.1 Sv)
    case = _case(tmp_path / "g7", b"RGRD0007", {"date": "2026-11-08", "res_deg": 1.0, "include_air": False,
                                                 "start": "rtofs"})
    with pytest.raises(SystemExit, match=r"older gpuwm-ocean grid program \(7;") as e:
        G.load_real(case / "grid.bin")
    assert "never below that sea's sill" in str(e.value)


def test_a_grid_with_gibraltar_open_below_its_sill_is_refused(tmp_path):
    # 5008bce's grids (RGRD0008): a strait's only passage left open across its width over a sill kept the wall-
    # to-wall section of its cells' mean depth (at 0.25 degree Gibraltar's face over the Camarinal Sill, 8.8 km2
    # 317 m deep against 3.0 km2 of joined water closed below 283 m; twice the published exchange)
    case = _case(tmp_path / "g8", b"RGRD0008", {"date": "2026-11-08", "res_deg": 0.25, "include_air": False,
                                                 "start": "rtofs"})
    with pytest.raises(SystemExit, match=r"older gpuwm-ocean grid program \(8;") as e:
        G.load_real(case / "grid.bin")
    assert "a strait's only passage over a sill is closed below it" in str(e.value)
    assert f"--res 0.25 --ocean-only --start rtofs --out {case}" in str(e.value)


def test_a_grid_with_a_deepened_shallow_sea_is_refused(tmp_path):
    # 99f39a4's grids (RGRD0009): the slope limit climbed from deep water up into a shallow sea through its only
    # connection (at 1 degree the Sea of Azov, 8-11 m in ETOPO, 338-566 m deep behind the Kerch face)
    case = _case(tmp_path / "g9", b"RGRD0009", {"date": "2026-11-08", "res_deg": 1.0, "include_air": False,
                                                 "start": "woa"})
    with pytest.raises(SystemExit, match=r"older gpuwm-ocean grid program \(9;") as e:
        G.load_real(case / "grid.bin")
    assert "a shallow sea behind its only connection keeps its own depth" in str(e.value)
    assert f"--res 1 --ocean-only --out {case}" in str(e.value)


def test_an_older_woa_case_without_start_key(tmp_path):
    # the cases built before init wrote "start" (the climatology start, with the air slab)
    case = _case(tmp_path / "old", b"RGRD0001", {"date": "2026-11-08", "res_deg": 0.5})
    with pytest.raises(SystemExit, match=r"init --date 2026-11-08 --res 0\.5 --out "):
        G.load_real(case / "grid.bin")


def test_a_newer_grid_is_refused_and_a_current_one_read(tmp_path):
    newer = _case(tmp_path / "new", b"RGRD%04d" % (G.GRID_PROGRAM + 1))
    with pytest.raises(SystemExit, match="newer gpuwm-ocean grid program"):
        G.load_real(newer / "grid.bin")
    cur = _case(tmp_path / "cur", G.GRID_MAGIC)
    assert G.load_real(cur / "grid.bin")["nz"] == 3
    with pytest.raises(ValueError, match="not a gpuwm-ocean grid"):
        _case(tmp_path / "junk", b"NOTAGRID")
        G.load_real(tmp_path / "junk" / "grid.bin")


@pytest.mark.parametrize("cmd", [["run", "--days", "1", "--out", "OUT"],
                                 ["adjoint-test", "--windows", "1"],
                                 ["sensitivity", "--steps", "1", "--out", "OUT"]])
def test_the_doors_refuse_an_older_case_before_the_card(tmp_path, cmd, capsys):
    from gpuwm_ocean.cli import main
    case = _case(tmp_path / "old", b"RGRD0001", {"date": "2026-11-08", "res_deg": 1.0})
    argv = [c.replace("OUT", str(tmp_path / "out")) for c in cmd] + ["--case", str(case)]
    with pytest.raises(SystemExit, match="Rebuild the case: gpuwm-ocean init --date 2026-11-08 --res 1 --out"):
        main(argv)


def test_the_coupling_interface_refuses_an_older_case(tmp_path):
    # CoupledOceanIce.real is what gpuwm-global --coupled-ocean calls
    model = pytest.importorskip("gpuwm_ocean.model")
    case = _case(tmp_path / "old", b"RGRD0001", {"date": "2026-11-08", "res_deg": 1.0, "include_air": False})
    with pytest.raises(SystemExit, match="--ocean-only --out"):
        model.CoupledOceanIce.real(case)
