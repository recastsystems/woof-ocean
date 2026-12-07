# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The analysed air of a real case (no card, no network): which GFS forecast gives each 6 hours,
the byte ranges read from NOAA's inventory, the table read in time, and a forecast run of a case
without its analysed air refused by name."""
import datetime as dt

import numpy as np
import pytest

from gpuwm_ocean import cli
from gpuwm_ocean.data import air as A


def _published(newest_full: dt.date, newest_partial: dt.date | None = None):
    """A stand-in for NOAA's bucket: every 00 UTC cycle up to ``newest_full`` has all its hours;
    ``newest_partial`` (if given) has only its first day."""
    def exists(url):
        ymd = url.split("gfs.")[1][:8]
        d = dt.date(int(ymd[:4]), int(ymd[4:6]), int(ymd[6:]))
        lead = int(url.rsplit(".f", 1)[1])
        if d <= newest_full:
            return True
        return newest_partial is not None and d == newest_partial and lead <= 24
    return exists


def test_past_days_read_their_own_cycle():
    p = A.plan("2025-11-08", 2, exists=_published(dt.date(2026, 1, 1)))
    assert [r["t_s"] for r in p] == [6 * 3600.0 * k for k in range(9)]
    assert p[0] == {"k": 0, "t_s": 0.0, "cycle": "2025-11-08", "lead": 0, "source": "analysis"}
    assert [(r["cycle"], r["lead"], r["source"]) for r in p[1:]] == [
        ("2025-11-08", 6, "analysed"), ("2025-11-08", 12, "analysed"), ("2025-11-08", 18, "analysed"),
        ("2025-11-08", 24, "analysed"), ("2025-11-09", 6, "analysed"), ("2025-11-09", 12, "analysed"),
        ("2025-11-09", 18, "analysed"), ("2025-11-09", 24, "analysed")]


def test_days_not_yet_analysed_take_the_newest_forecast_then_hold_its_last_hour():
    # cycles to 2026-12-05 are complete; 2026-12-06 has only its first day out
    p = A.plan("2026-11-08", 30, exists=_published(dt.date(2026, 12, 5), dt.date(2026, 12, 6)))
    by_t = {r["t_s"]: r for r in p}
    assert len(p) == 121
    # 2026-12-06 has its first day: the analysed day's own cycle
    day28 = by_t[(28 * 4 + 1) * 6 * 3600.0]
    assert (day28["cycle"], day28["lead"], day28["source"]) == ("2026-12-06", 6, "analysed")
    # 2026-12-07 does not: the newest cycle with every hour (2026-12-05) at its lead
    day29 = by_t[(29 * 4 + 1) * 6 * 3600.0]
    assert (day29["cycle"], day29["lead"], day29["source"]) == ("2026-12-05", 54, "forecast")
    assert p[-1]["cycle"] == "2026-12-05" and p[-1]["lead"] == 72 and p[-1]["source"] == "forecast"
    # a run that starts on the newest cycle's day goes past 384 h and holds the last hour
    q = A.plan("2026-12-05", 20, exists=_published(dt.date(2026, 12, 5)))
    assert q[64]["lead"] == 384 and q[64]["source"] == "forecast"
    assert all(r["lead"] == 384 and r["source"] == "held" for r in q[65:])
    assert len(q) == 81


IDX = """1:0:d=2025110800:PRMSL:mean sea level:6 hour fcst:
2:100:d=2025110800:PRES:surface:6 hour fcst:
3:250:d=2025110800:TMP:2 m above ground:6 hour fcst:
4:400:d=2025110800:SPFH:2 m above ground:6 hour fcst:
5:520:d=2025110800:UGRD:10 m above ground:6 hour fcst:
6:640:d=2025110800:VGRD:10 m above ground:6 hour fcst:
7:760:d=2025110800:PRATE:surface:6 hour fcst:
8:800:d=2025110800:PRATE:surface:0-6 hour ave fcst:
9:900:d=2025110800:DSWRF:surface:0-6 hour ave fcst:
10:1000:d=2025110800:DLWRF:surface:0-6 hour ave fcst:
11:1100:d=2025110800:USWRF:surface:0-6 hour ave fcst:
"""


def test_only_the_eight_records_are_read_adjacent_ones_in_one_range():
    r = A._ranges(IDX, A._wanted(6))
    # PRES..VGRD (with TMP, SPFH, UGRD) in one range, the mean precipitation, then the two radiation records
    assert r == [(100, 759), (800, 1099)]
    with pytest.raises(SystemExit, match="TMP:2 m above ground:anl:"):
        A._ranges(IDX, A._wanted(0))


def _table(tmp_path, cells=5):
    t = np.array([0.0, 21600.0, 43200.0])
    tab = {"t_s": t, "source": np.array(["analysis", "analysed a f006", "analysed a f012"])}
    for i, k in enumerate(A.STATE + A.MEAN):
        tab[k] = np.stack([np.full(cells, 10.0 * i + r) for r in range(3)])
    tab["swdn_atm"][0] = -1.0                     # record 0's mean is never read
    p = tmp_path / "air.npz"
    np.savez(p, **tab)
    return p


def test_the_table_is_linear_in_time_for_the_state_and_holds_each_mean(tmp_path):
    tab = A.AirTable(np, _table(tmp_path))
    a = tab.at(0.0)
    assert (a["T_atm"] == 0.0).all() and (a["swdn_atm"] == tab.fields["swdn_atm"][1]).all()
    a = tab.at(5400.0)                            # a quarter of the first 6 hours
    assert np.allclose(a["T_atm"], 0.25) and np.allclose(a["q_atm"], 10.25)
    assert (a["swdn_atm"] == tab.fields["swdn_atm"][1]).all()   # the mean of the 6 hours that end at record 1
    a = tab.at(21600.0)
    assert (a["T_atm"] == 1.0).all() and (a["swdn_atm"] == tab.fields["swdn_atm"][2]).all()
    a = tab.at(43200.0)
    assert (a["T_atm"] == 2.0).all() and (a["swdn_atm"] == tab.fields["swdn_atm"][2]).all()
    with pytest.raises(ValueError, match="covers 0 to 0.5 days"):
        tab.at(43200.0 + 900.0)


def _case_without_air(tmp_path):
    from gpuwm_ocean.grid import GRID_MAGIC
    case = tmp_path / "case"
    case.mkdir()
    (case / "grid.bin").write_bytes(GRID_MAGIC + b"\0" * 8)
    np.savez(case / "start.npz", air_T_atm=np.zeros(3))
    return case


def test_a_case_without_its_analysed_air_is_refused_by_name(tmp_path, capsys):
    case = _case_without_air(tmp_path)
    for cmd in (["run", "--case", str(case), "--days", "1", "--out", str(tmp_path / "o")],):
        with pytest.raises(SystemExit) as e:
            cli.main(cmd)
        assert e.value.code == 2
        err = capsys.readouterr().err
        assert "has no analysed air" in err and "--air standin" in err and "init" in err
    assert not (tmp_path / "o").exists()


def test_the_derivative_tools_refuse_the_analysed_air_by_name(tmp_path, capsys):
    case = _case_without_air(tmp_path)
    for cmd in (["adjoint-test", "--case", str(case), "--air", "analysed"],
                ["sensitivity", "--case", str(case), "--steps", "2", "--out", str(tmp_path / "s"), "--air", "analysed"]):
        with pytest.raises(SystemExit) as e:
            cli.main(cmd)
        assert e.value.code == 2
        assert "runs the stand-in air" in capsys.readouterr().err
