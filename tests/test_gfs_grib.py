# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""GFS GRIB2 is read through gpuwm's own GRIB2 reader, never pygrib: the message picker takes a
parameter under one product template (GFS carries PRATE both at the time and as a mean), the extra
for real cases does not ask for pygrib, and on a real GFS file (a fetched data folder named by
GPUWM_OCEAN_DATA, or GPUWM_OCEAN_TEST_GFS naming one 1 degree file) every field the air needs is
read with pygrib unimportable, north first, in its physical range."""
import os
from pathlib import Path
import sys
import tomllib

import numpy as np
import pytest

from gpuwm_ocean.data import grib

ROOT = Path(__file__).resolve().parents[1]


def _section(number: int, body: bytes) -> bytes:
    return (5 + len(body)).to_bytes(4, "big") + bytes([number]) + body


def _message(discipline: int, template: int, category: int, parameter: int, edition: int = 2) -> bytes:
    """A GRIB2 message of sections 0, 1, 4 and 8, enough for the picker (which reads no data)."""
    s1 = _section(1, bytes(16))
    s4 = _section(4, (0).to_bytes(2, "big") + template.to_bytes(2, "big") + bytes([category, parameter]) + bytes(20))
    body = s1 + s4 + b"7777"
    total = 16 + len(body)
    return b"GRIB" + bytes(2) + bytes([discipline, edition]) + total.to_bytes(8, "big") + body


def test_the_picker_takes_one_parameter_under_one_template():
    inst = _message(0, 0, 1, 7)          # PRATE at the time
    mean = _message(0, 8, 1, 7)          # PRATE, a 6-hour mean
    tmp = _message(0, 0, 0, 0)           # TMP
    other = _message(10, 0, 1, 7)        # the same numbers in another discipline (oceanography)
    blob = b"junk GRIB not a message" + inst + mean + tmp + other + b"GRIB\x00\x00"
    assert grib.messages(blob, 0, 1, 7, 8) == mean
    assert grib.messages(blob, 0, 1, 7, 0) == inst
    assert grib.messages(blob, 0, 0, 0, 0) == tmp
    assert grib.messages(blob, 0, 0, 0, 8) == b""
    assert grib.messages(blob, 10, 1, 7, 0) == other
    assert grib.messages(_message(0, 0, 1, 7, edition=1), 0, 1, 7, 0) == b""


def test_every_air_field_has_a_table_entry_and_the_means_are_time_averages():
    from gpuwm_ocean.data import air as A
    for name, _inv, short, kind in A.FIELDS:
        assert short in grib.GFS_FIELDS, name
        assert grib.GFS_FIELDS[short][5] == (8 if kind == "mean" else 0), name


@pytest.mark.skipif(not (ROOT / "pyproject.toml").is_file(), reason="needs pyproject.toml beside the tests")
def test_the_real_extra_does_not_ask_for_pygrib():
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text())
    extras = meta["project"]["optional-dependencies"]
    assert not any("pygrib" in req for reqs in extras.values() for req in reqs)
    assert not any("pygrib" in req for req in meta["project"].get("dependencies", []))


def test_no_package_file_imports_pygrib():
    import gpuwm_ocean
    files = list(Path(gpuwm_ocean.__file__).resolve().parent.rglob("*.py"))     # the package as imported
    assert len(files) > 20
    for p in files:
        text = p.read_text(encoding="utf-8")
        assert "import pygrib" not in text, p


def _gfs_file():
    named = os.environ.get("GPUWM_OCEAN_TEST_GFS")
    if named:
        return Path(named)
    data = os.environ.get("GPUWM_OCEAN_DATA")
    if data:
        found = sorted(Path(data).glob("dated/*/gfs.t00z.pgrb2.1p00.f006"))
        if found:
            return found[0]
    pytest.skip("set GPUWM_OCEAN_DATA to a fetched data folder (or GPUWM_OCEAN_TEST_GFS to a GFS 1 degree file)")


def test_a_real_gfs_file_reads_every_air_field_without_pygrib(monkeypatch):
    path = _gfs_file()
    monkeypatch.setitem(sys.modules, "pygrib", None)      # any import of pygrib fails
    from gpuwm_ocean.data import air as A
    from gpuwm_ocean.data.case import _gfs
    got = A._read(path, 6)
    assert set(got) == set(A.STATE + A.MEAN)
    for k, v in got.items():
        assert v.shape == (181, 360) and v.dtype == np.float64 and np.isfinite(v).all(), k
    t = got["T_atm"]
    assert 180.0 < t.min() and t.max() < 340.0
    assert t[0].mean() < t[90].mean() and t[-1].mean() < t[90].mean()   # poles colder than the equator
    assert 4.5e4 < got["p_atm"].min() and got["p_atm"].max() < 1.1e5
    assert got["swdn_atm"].min() >= 0.0 and got["precip_atm"].min() >= 0.0
    np.testing.assert_array_equal(_gfs(path, "2t"), t)
    np.testing.assert_array_equal(_gfs(path, "prate", "avg"), got["precip_atm"])
    with pytest.raises(KeyError, match="not a time average"):
        _gfs(path, "2t", "avg")


def test_north_is_row_zero_on_a_real_gfs_file():
    """GFS writes the 1 degree grid from 90N; the reader's row 0 is 90N (the surface pressure on
    Antarctica's high plateau is the low one)."""
    path = _gfs_file()
    p = grib.field(path, "sp")
    assert p[-1].mean() < 8.0e4 < p[0].mean()


def test_a_read_only_data_folder_is_read_and_left_as_it_was(tmp_path):
    """The reader's scratch goes to the system temporary folder, never beside the file."""
    src = _gfs_file()
    folder = tmp_path / "ro"
    folder.mkdir()
    f = folder / src.name
    f.write_bytes(src.read_bytes())
    folder.chmod(0o555)
    try:
        before = sorted(p.name for p in folder.iterdir())
        assert grib.field(f, "2t").shape == (181, 360)
        assert sorted(p.name for p in folder.iterdir()) == before
    finally:
        folder.chmod(0o755)
