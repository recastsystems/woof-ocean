# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The RTOFS analysis start: the archive's record list, the conservative binning, the turn of
grid-relative currents to east and north, and the layers-to-levels step."""
import numpy as np
import pytest

from gpuwm_ocean.data import rtofs as RT

B = """0.281c NAVGEM wind; A=20;Smag=.05;
   22    'iversn' = hycom version number x10
 4500    'idm   ' = longitudinal array size
 3298    'jdm   ' = latitudinal  array size
field       time step  model day  k  dens        min              max
srfhgt   =   66193920  45968.000  0  0.000  -1.9609882E+01   1.6009956E+01
u_btrop  =   66193920  45968.000  0  0.000  -9.8071063E-01   1.2478254E+00
u-vel.   =   66193920  45968.000  1 17.000  -2.7539644E+00   2.4310944E+00
thknss   =   66193920  45968.000  1 17.000   9.8060000E+03   9.8060000E+03
temp     =   66193920  45968.000  2 18.000  -2.1774807E+00   3.3006409E+01
"""


def test_the_record_list_is_read_from_the_b_file(tmp_path):
    p = tmp_path / "x.b"
    p.write_text(B)
    recs, idm, jdm = RT.read_b(p)
    assert (idm, jdm) == (4500, 3298)
    assert recs == [("srfhgt", 0), ("u_btrop", 0), ("u-vel.", 1), ("thknss", 1), ("temp", 2)]


def test_binning_keeps_the_area_integral():
    rng = np.random.default_rng(1)
    lat = rng.uniform(-80, 80, 5000)
    lon = rng.uniform(0, 360, 5000)
    area = rng.uniform(1e6, 2e6, 5000)
    val = rng.normal(15, 5, 5000)
    b = RT.Binner(RT.target_index(lat, lon), area)
    ok = np.ones(5000, bool)
    s, a = b.sum(area * val, ok), b.sum(area, ok)
    assert s.sum() == pytest.approx((area * val).sum(), rel=1e-12)
    assert a.sum() == pytest.approx(area.sum(), rel=1e-12)


def test_a_regular_grid_has_no_turn_and_true_areas():
    lat, lon = np.meshgrid(np.arange(-60, 60.01, 0.5), np.arange(0, 360, 0.5), indexing="ij")
    area, angle = RT.cell_geometry(lat, lon)
    assert np.abs(angle[1:-1]).max() < 1e-9
    j = 120  # the equator
    want = (np.deg2rad(0.5) * RT.R_EARTH) ** 2
    assert area[j, 10] == pytest.approx(want, rel=1e-4)


def test_a_grid_turned_by_30_degrees_turns_its_currents_back():
    ue, vn = RT.rotate(np.array([1.0]), np.array([0.0]), np.array([np.deg2rad(30.0)]))
    assert ue[0] == pytest.approx(np.cos(np.deg2rad(30.0)))
    assert vn[0] == pytest.approx(np.sin(np.deg2rad(30.0)))


def _zbins(shape, layers):
    """``layers``: [(thickness, T)] the same in every source cell, one source cell per target cell."""
    n = int(np.prod(shape))
    zb = RT.ZBins(RT.Binner(np.arange(n), np.ones(n), shape))
    for h, t in layers:
        a = np.full(n, float(t))
        zb.add(np.full(n, float(h)), {"T": a, "S": a, "u": a, "v": a}, np.ones(n, bool))
    an = zb.result()
    an["area"] = np.ones(shape)
    return an


def test_layers_go_to_fixed_depths_conservatively_and_levels_are_linear_between_bin_middles():
    an = _zbins((8, 8), [(10.0, 20.0), (20.0, 10.0), (0.0, -99.0)])   # an empty bottom layer
    e = an["zedges"]
    assert e[0] == 0.0 and e[1] == 5.0
    # water 0-30 m: bins 0-5 ... 25-30 full, 30-35 empty; the 10-30 m layer is 10 C in its bins
    assert np.allclose(an["vol"][:6], 5.0) and np.all(an["vol"][6:] == 0.0)
    assert np.allclose(an["T"][:2], 20.0) and np.allclose(an["T"][2:6], 10.0)
    zc = np.zeros((4, 2, 2))
    zc[0], zc[1], zc[2], zc[3] = 2.0, 5.0, 12.5, 100.0
    out = RT.to_levels(an, 4, zc)
    assert out["T"][0, 0, 0] == pytest.approx(20.0)
    assert out["T"][1, 0, 0] == pytest.approx(20.0)
    assert out["T"][2, 0, 0] == pytest.approx(10.0)          # 12.5 m is in the 10 C layer
    assert out["T"][3, 0, 0] == pytest.approx(10.0)          # below all water: the deepest there is


def test_a_layer_is_shared_between_the_bins_it_spans_by_its_overlap():
    an = _zbins((4, 4), [(7.0, 20.0), (6.0, 10.0)])           # 0-7 m and 7-13 m
    assert an["vol"][1][0, 0] == pytest.approx(5.0)
    assert an["T"][1][0, 0] == pytest.approx((2.0 * 20.0 + 3.0 * 10.0) / 5.0)   # 5-10 m: 2 m and 3 m
    assert an["vol"][2][0, 0] == pytest.approx(3.0) and an["T"][2][0, 0] == pytest.approx(10.0)


def test_convert_end_to_end_on_a_small_curvilinear_grid(tmp_path, monkeypatch):
    """The whole conversion on a 24 x 36 grid with two layers, read from an archive built here
    (onto a 7.5 degree target grid, so the test holds kilobytes, not the 0.25 degree grid's 2 GB)."""
    netCDF4 = pytest.importorskip("netCDF4")
    monkeypatch.setattr(RT, "NY", 24)
    monkeypatch.setattr(RT, "NX", 48)
    monkeypatch.setattr(RT, "RES", 7.5)
    import io, tarfile
    jdm, idm = 24, 36
    lat, lon = np.meshgrid(np.linspace(-60, 60, jdm), np.linspace(0, 350, idm), indexing="ij")
    for name, extra in (("rtofs_glo_2ds_n000_ice.nc", ("ice_coverage", "ice_thickness")),
                        ("rtofs_glo_2ds_n000_diag.nc", ("ssh",))):
        with netCDF4.Dataset(str(tmp_path / name), "w") as d:
            d.createDimension("MT", 1); d.createDimension("Y", jdm); d.createDimension("X", idm)
            d.createVariable("Latitude", "f4", ("Y", "X"))[:] = lat
            d.createVariable("Longitude", "f4", ("Y", "X"))[:] = lon
            for v in extra:
                d.createVariable(v, "f4", ("MT", "Y", "X"))[:] = 0.5
    recs = [("srfhgt", 0), ("u_btrop", 0), ("v_btrop", 0)]
    for k in (1, 2):
        recs += [("u-vel.", k), ("v-vel.", k), ("thknss", k), ("temp", k), ("salin", k)]
    head = f"x\n {idm}    'idm   ' = l\n {jdm}    'jdm   ' = l\nfield\n"
    lines = [f"{n:<8} =   1  1.000 {k:2d} 17.000  0.0E+00   1.0E+00" for n, k in recs]
    (tmp_path / "rtofs_glo.t00z.n00.archv.b").write_text(head + "\n".join(lines) + "\n")
    n = idm * jdm
    npad = ((n + 4095) // 4096) * 4096
    vals = {"srfhgt": 1.0, "u_btrop": 0.1, "v_btrop": 0.0, "u-vel.": 0.2, "v-vel.": 0.0, "temp": 10.0, "salin": 35.0}
    buf = io.BytesIO()
    for name, k in recs:
        a = np.zeros(npad, ">f4")
        a[:n] = (k * 10.0 * RT.ONEM) if name == "thknss" else vals[name] + (k if name == "temp" else 0.0)
        a[:idm] = 2.0 ** 100          # the first row is land
        buf.write(a.tobytes())
    raw = buf.getvalue()
    with tarfile.open(tmp_path / "rtofs_glo.t00z.n00.archv.a.tgz", "w:gz") as tf:
        ti = tarfile.TarInfo("rtofs_glo.t00z.n00.archv.a"); ti.size = len(raw)
        tf.addfile(ti, io.BytesIO(raw))
    meta = RT.convert(tmp_path, log=lambda m: None)
    assert meta["layers"] == 2 and meta["format"] == RT.FORMAT
    d = tmp_path / RT.OUT
    assert RT._converted(d)
    T = np.load(d / "T.npy"); vol = np.load(d / "vol.npy"); u = np.load(d / "u.npy")
    ok = np.isfinite(T[0])
    assert ok.any()
    # layer 1 is 0-10 m (11 C), layer 2 10-30 m (12 C): bins of 5 m
    assert np.allclose(T[0][ok], 11.0) and np.allclose(T[1][ok], 11.0)
    assert all(np.allclose(T[b][ok], 12.0) for b in range(2, 6))
    assert not np.isfinite(T[6]).any() and not vol[6].any()
    assert np.allclose(vol[0][ok] / vol[5][ok], 1.0, rtol=1e-6)
    assert np.allclose(u[0][ok], 0.3, atol=1e-6)          # layer plus barotropic, east on a regular grid


def test_an_older_conversion_is_refused_by_load_and_converted_again_by_fetch(tmp_path):
    d = tmp_path / "rtofs" / RT.OUT
    d.mkdir(parents=True)
    (d / "meta.json").write_text('{"layers": 41}')
    assert not RT._converted(d)
    with pytest.raises(SystemExit, match="older"):
        RT.load(tmp_path)


def test_a_coastal_cell_takes_its_deep_water_at_its_own_depth_and_deep_model_water_from_neighbours():
    """The 1 degree start of 2026-11-08: averaged layer by layer, a coastal 1 degree cell that is
    half 50 m shelf and half 2,000 m slope had its slope water raised to the depth of the mean
    layer thickness (8.9 C at 250 m where all the water at 250 m is 10 C), and a model column
    deeper than the analysis's water held the deepest layer to its floor (15 C at 750 m beside
    4 C). Here each depth is averaged over the water at that depth, and depths the analysis has
    no water at take their neighbours' value at the same depth."""
    shape = (4, 8)                       # two 1 degree cells (f = 4) of 4 x 4 source cells each
    n = 32
    jj, ii = np.unravel_index(np.arange(n), shape)
    left, shelf = ii < 4, (ii < 4) & (jj < 2)
    # three layers in every source cell: left cell, shelf half 0-50 m at 25 C only; slope half
    # 0-50 m 25 C, 50-500 m 10 C, 500-2,000 m 4 C. Right cell: 0-100 m 20 C, 100-200 m 15 C.
    h = np.where(left[None], np.where(shelf[None], [[50.0], [0.0], [0.0]], [[50.0], [450.0], [1500.0]]),
                 [[100.0], [100.0], [0.0]])
    t = np.where(left[None], [[25.0], [10.0], [4.0]], [[20.0], [15.0], [-99.0]])
    zc = np.zeros((5, 1, 2))
    zc[:, 0, :] = np.array([25.0, 150.0, 250.0, 750.0, 950.0])[:, None]   # both model columns 1,000 m deep
    wet = np.ones((1, 2), bool)
    zb = RT.ZBins(RT.Binner(np.arange(n), np.ones(n), shape))
    for k in range(3):
        zb.add(h[k], {"T": t[k], "S": t[k], "u": t[k], "v": t[k]}, h[k] > 0)
    an = zb.result()
    an["area"] = np.ones(shape)
    out = RT.to_levels(an, 4, zc, wet)
    T = out["T"][:, 0]
    assert T[0, 0] == pytest.approx(25.0)
    assert T[2, 0] == pytest.approx(10.0)          # 250 m in the coastal cell: the slope water there
    assert T[3, 0] == pytest.approx(4.0)
    assert T[1, 1] == pytest.approx(15.0)
    assert T[3, 1] == pytest.approx(4.0)           # below the right cell's 200 m: its neighbour at 750 m
    assert T[4, 1] == pytest.approx(4.0)
    assert 0.0 < out["filled_fraction"] < 1.0


def test_the_nsidc_grid_inverse_projection_puts_the_pole_and_a_known_corner_right():
    lat, lon = RT.polar_stereo_latlon(np.array([0.0]), np.array([0.0]), south=True)
    assert lat[0, 0] == pytest.approx(-90.0)
    lat, lon = RT.polar_stereo_latlon(np.array([0.0]), np.array([0.0]), south=False)
    assert lat[0, 0] == pytest.approx(90.0)
    # NSIDC's north grid: the corner at x = -3,850 km, y = 5,850 km is near 30.98 N, 168.35 E
    lat, lon = RT.polar_stereo_latlon(np.array([-3850000.0]), np.array([5850000.0]), south=False)
    assert lat[0, 0] == pytest.approx(30.98, abs=0.05)
    assert lon[0, 0] == pytest.approx(168.35, abs=0.05)


def test_the_program_gives_the_python_reference_sums_on_random_layers(tmp_path, monkeypatch):
    """gpuwm-ocean-zbins (Rust, the conversion's path) against the Python reference ZBins on an
    archive of four layers of random thickness (0 to 900 m, so layers span many bins), random
    temperature, salinity and currents, a turned grid and land: the same volumes and means."""
    netCDF4 = pytest.importorskip("netCDF4")
    import io, tarfile
    monkeypatch.setattr(RT, "NY", 24)
    monkeypatch.setattr(RT, "NX", 48)
    monkeypatch.setattr(RT, "RES", 7.5)
    rng = np.random.default_rng(7)
    jdm, idm = 30, 40
    lat, lon = np.meshgrid(np.linspace(-70, 70, jdm), np.linspace(0, 351, idm), indexing="ij")
    lon = lon + 3.0 * np.sin(np.deg2rad(lat))[:, :] * 0.0 + 0.5 * lat / 70.0   # a slightly turned grid
    for name, extra in (("rtofs_glo_2ds_n000_ice.nc", ("ice_coverage", "ice_thickness")),
                        ("rtofs_glo_2ds_n000_diag.nc", ("ssh",))):
        with netCDF4.Dataset(str(tmp_path / name), "w") as d:
            d.createDimension("MT", 1); d.createDimension("Y", jdm); d.createDimension("X", idm)
            d.createVariable("Latitude", "f4", ("Y", "X"))[:] = lat
            d.createVariable("Longitude", "f4", ("Y", "X"))[:] = lon
            for v in extra:
                d.createVariable(v, "f4", ("MT", "Y", "X"))[:] = 0.5
    nl = 4
    recs = [("srfhgt", 0), ("u_btrop", 0), ("v_btrop", 0)]
    for k in range(1, nl + 1):
        recs += [("u-vel.", k), ("v-vel.", k), ("k.e.", k), ("thknss", k), ("temp", k), ("salin", k)]
    head = f"x\n {idm}    'idm   ' = l\n {jdm}    'jdm   ' = l\nfield\n"
    lines = [f"{n:<8} =   1  1.000 {k:2d} 17.000  0.0E+00   1.0E+00" for n, k in recs]
    (tmp_path / "rtofs_glo.t00z.n00.archv.b").write_text(head + "\n".join(lines) + "\n")
    n = idm * jdm
    npad = ((n + 4095) // 4096) * 4096
    land = rng.random(n) < 0.15
    fields = {}
    buf = io.BytesIO()
    for name, k in recs:
        a = np.zeros(npad, ">f4")
        v = {"thknss": rng.random(n) * 900.0 * RT.ONEM * (rng.random(n) < 0.8), "temp": 2 + 25 * rng.random(n),
             "salin": 33 + 3 * rng.random(n)}.get(name, rng.normal(0.0, 0.3, n))
        v = v.astype(np.float32)
        a[:n] = v
        a[:n][land] = 2.0 ** 100
        buf.write(a.tobytes())
        fields[(name, k)] = np.where(land, np.nan, v)
    raw = buf.getvalue()
    with tarfile.open(tmp_path / "rtofs_glo.t00z.n00.archv.a.tgz", "w:gz") as tf:
        ti = tarfile.TarInfo("rtofs_glo.t00z.n00.archv.a"); ti.size = len(raw)
        tf.addfile(ti, io.BytesIO(raw))
    RT.convert(tmp_path, log=lambda m: None)
    d = tmp_path / RT.OUT
    got = {k: np.load(d / f"{k}.npy") for k in ("vol", "T", "S", "u", "v")}
    # the Python reference on the same cells
    area, angle = RT.cell_geometry(lat, lon)
    idx = RT.target_index(lat, lon).ravel()
    zb = RT.ZBins(RT.Binner(idx, area.ravel()))
    wet = ~land
    for k in range(1, nl + 1):
        f = lambda nm: fields[(nm, k)]  # noqa: E731
        ue, vn = RT.rotate(np.nan_to_num(f("u-vel.")).astype(np.float64) + np.nan_to_num(fields[("u_btrop", 0)]),
                           np.nan_to_num(f("v-vel.")).astype(np.float64) + np.nan_to_num(fields[("v_btrop", 0)]),
                           angle.ravel())
        ok = wet & np.isfinite(f("temp")) & np.isfinite(f("salin"))
        zb.add(np.nan_to_num(f("thknss")).astype(np.float64) / RT.ONEM,
               {"T": f("temp"), "S": f("salin"), "u": ue, "v": vn}, ok)
    ref = zb.result()
    assert got["vol"].any() and (got["vol"] > 0).sum() > 100
    np.testing.assert_allclose(got["vol"], ref["vol"], rtol=2e-6)   # vol is stored in float32
    for k in ("T", "S", "u", "v"):
        assert np.array_equal(np.isnan(got[k]), np.isnan(ref[k]))
        np.testing.assert_allclose(got[k][np.isfinite(got[k])], ref[k][np.isfinite(ref[k])], rtol=1e-5, atol=1e-5)
