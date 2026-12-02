# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""A strait narrower than its face carries the water of its real cross-section.

The grid gives each face the open share of its width (``face_u``, ``face_v``; gpuwm-ocean-bathy
sets it from the 60 arc-second source where a strait is narrower than the face, 1 elsewhere).
The sea level and the tracers move water through a face in proportion to it, the same water in
both, so a uniform tracer stays uniform and the volume and salt are conserved. Before, every
wet face carried its full width: Gibraltar at 1 degree was a 111 km wide channel.

A narrowed face is also open level by level (``face_z_u``, ``face_z_v``: the section's width at
each level's depth, zero below its deepest point). Before, its section was a full-depth rectangle
of the two cells: the Bosporus face at 1 degree spans 265 m of terrain-following levels and the
strait is 35 m deep, so the dense Marmara water on 14 levels below the sill pressed through it
and the strait flowed one way; now no water moves, and no pressure drives the strait, below
its sill."""
import numpy as np
import pytest

pytestmark = pytest.mark.gpu


def _setup(cp, ny=4, nx=6, nz=6):
    d = 50.0e3
    f = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=np.float64))  # noqa: E731
    mask_t = np.ones((ny, nx))
    mask_u = np.ones((ny, nx))
    mask_v = np.ones((ny, nx))
    mask_v[-1] = 0.0
    zf = np.linspace(0.0, 1.0, nz + 1) ** 1.5
    g = {"H": f(np.full((ny, nx), 800.0)), "dz_frac": f(np.diff(zf)), "dx_t": f(np.full(ny, d)),
         "dy_t": f(np.full(ny, d)), "dx_v": f(np.full(ny, d)), "area_t": f(np.full((ny, nx), d * d)),
         "mask_t": f(mask_t), "mask_u": f(mask_u), "mask_v": f(mask_v)}
    return f, g


def _eta(rt, f, g, ubt, vbt, face_u, face_v, dt):
    ny, nx = ubt.shape
    z = np.zeros((ny, nx))
    return rt.call("ocean_bt_step_eta",
                   {"eta_in": f(z), "ubt": f(ubt), "vbt": f(vbt), "dy_t": g["dy_t"], "dx_v": g["dx_v"],
                    "face_u": f(face_u), "face_v": f(face_v), "area_t": g["area_t"], "mask_t": g["mask_t"], "fw": f(z)},
                   {"eta_out": (ny, nx)}, {"ny": ny, "nx": nx, "dt_bt": dt, "rho0": 1026.0})["eta_out"]


def test_the_sea_level_moves_the_water_of_the_open_width():
    cp = pytest.importorskip("cupy")
    from gpuwm_ocean.runtime import Runtime
    f, g = _setup(cp)
    ny, nx = 4, 6
    rt = Runtime(6)
    ubt = np.zeros((ny, nx))
    ubt[1, 2] = 0.1 * 800.0                       # a transport per metre of width through one face
    vbt = np.zeros((ny, nx))
    ones = np.ones((ny, nx))
    narrow = ones.copy()
    narrow[1, 2] = 0.12                           # the strait: 12 % of the face's width
    e1 = cp.asnumpy(_eta(rt, f, g, ubt, vbt, ones, ones, 30.0))
    e2 = cp.asnumpy(_eta(rt, f, g, ubt, vbt, narrow, ones, 30.0))
    assert e1[1, 3] > 0.0 and e1[1, 2] < 0.0
    assert e2[1, 3] == pytest.approx(0.12 * e1[1, 3], rel=1e-13)
    assert e2[1, 2] == pytest.approx(0.12 * e1[1, 2], rel=1e-13)
    assert abs(e2.sum()) < 1e-15 * abs(e2).sum() + 1e-300      # volume conserved


def test_the_tracers_move_the_same_water_a_uniform_tracer_stays_uniform():
    cp = pytest.importorskip("cupy")
    from gpuwm_ocean.runtime import Runtime
    f, g = _setup(cp)
    nz, ny, nx = 6, 4, 6
    rt = Runtime(nz)
    rng = np.random.default_rng(3)
    ubt = rng.normal(0.0, 0.05, (ny, nx)) * 800.0
    vbt = rng.normal(0.0, 0.05, (ny, nx)) * 800.0
    vbt[-1] = 0.0
    face_u = np.where(rng.random((ny, nx)) < 0.4, rng.uniform(0.02, 0.5, (ny, nx)), 1.0)
    face_v = np.where(rng.random((ny, nx)) < 0.4, rng.uniform(0.02, 0.5, (ny, nx)), 1.0)
    dt = 600.0
    eta_new = _eta(rt, f, g, ubt, vbt, face_u, face_v, dt)
    # level currents whose depth mean is the barotropic velocity, with a baroclinic part
    dzf = cp.asnumpy(g["dz_frac"])
    k = (np.arange(nz) + 0.5) / nz
    shape = (0.3 * np.cos(np.pi * k) - (0.3 * np.cos(np.pi * k) * dzf).sum())[:, None, None]
    u = ubt[None] / 800.0 + shape * np.ones((1, ny, nx))
    v = vbt[None] / 800.0 + shape * np.ones((1, ny, nx))
    v[:, -1] = 0.0
    T = np.full((nz, ny, nx), 3.0)
    S = np.full((nz, ny, nx), 35.0)
    z2 = np.zeros((ny, nx))
    h = rt.call("ocean_tracer_adv_horiz",
                {"T_in": f(T), "S_in": f(S), "u": f(u), "v": f(v), "eta_old": f(z2), "eta_new": eta_new,
                 "ubt_mean": f(ubt), "vbt_mean": f(vbt), "face_u": f(face_u), "face_v": f(face_v),
                 "face_z_u": f(np.broadcast_to(face_u, (nz, ny, nx))), "face_z_v": f(np.broadcast_to(face_v, (nz, ny, nx))),
                 "fw": f(z2),
                 **{kk: g[kk] for kk in ("H", "dz_frac", "dx_t", "dy_t", "dx_v", "area_t", "mask_t", "mask_u",
                                          "mask_v")}},
                {"T_mid": T.shape, "S_mid": T.shape, "w": T.shape}, {"nz": nz, "ny": ny, "nx": nx, "dt": dt,
                                                                      "kappa_h": 0.0, "rho0": 1026.0})
    w = cp.asnumpy(h["w"])
    # the vertical velocity closes each column on the sea level's own volume change: w at the
    # floor (the last interface the horizontal stage leaves) is zero to rounding
    T_mid = cp.asnumpy(h["T_mid"])
    S_mid = cp.asnumpy(h["S_mid"])
    assert np.isfinite(T_mid).all() and np.isfinite(w).all()
    # the content each level holds after the horizontal stage over its new volume: a uniform
    # tracer moved by the same water as the sea level comes back uniform once the vertical step
    # moves the rest of each level's volume change
    z3 = cp.zeros(T.shape)
    vm = rt.call("ocean_tracer_vert_mix",
                 {"T_mid": h["T_mid"], "S_mid": h["S_mid"], "w": h["w"], "eta": eta_new, "Kt": z3, "ghat_T": z3,
                  "ghat_S": z3, "q_sw": f(z2), "q_ns": f(z2), "fw": f(z2), "T_fw": f(z2), "salt_flx": f(z2), "H": g["H"],
                  "dz_frac": g["dz_frac"], "mask_t": g["mask_t"]},
                 {"T_out": T.shape, "S_out": T.shape, "q_frazil": (ny, nx)},
                 {"nz": nz, "ny": ny, "nx": nx, "dt": dt, "rho0": 1026.0, "cp0": 3996.0})
    T1, S1 = cp.asnumpy(vm["T_out"]), cp.asnumpy(vm["S_out"])
    assert np.abs(T1 - 3.0).max() < 1e-12, np.abs(T1 - 3.0).max()
    assert np.abs(S1 - 35.0).max() < 1e-11, np.abs(S1 - 35.0).max()
    del T_mid, S_mid


def _sill_levels(rng, nz, ny, nx, dzf, p=0.4):
    """Random narrowed faces, each open at a width that narrows with depth down to a random level
    and closed below it, the rest open across their width; with each face's share, the depth mean
    of its levels (summed in level order, as the grid loader does)."""
    lev = np.ones((nz, ny, nx))
    for j in range(ny):
        for i in range(nx):
            if rng.random() < p:
                kb = int(rng.integers(1, nz))
                lev[:, j, i] = np.where(np.arange(nz) < kb, np.sort(rng.uniform(0.02, 0.5, nz))[::-1], 0.0)
    share = np.zeros((ny, nx))
    for k in range(nz):
        share = share + dzf[k] * lev[k]
    return lev, share


def _reconcile(rt, f, g, u_in, v_in, ubt, vbt, fu, fv, zu, zv):
    nz, ny, nx = u_in.shape
    return rt.call("ocean_bt_reconcile",
                   {"u_in": f(u_in), "v_in": f(v_in), "ubt": f(ubt), "vbt": f(vbt), "H": g["H"],
                    "dz_frac": g["dz_frac"], "mask_u": g["mask_u"], "mask_v": g["mask_v"], "face_u": f(fu),
                    "face_v": f(fv), "face_z_u": f(zu), "face_z_v": f(zv)},
                   {"u_out": (nz, ny, nx), "v_out": (nz, ny, nx)}, {"nz": nz, "ny": ny, "nx": nx})


def _horiz(rt, f, g, T, S, u, v, eta_new, ubt, vbt, fu, fv, zu, zv, dt, kappa_h):
    nz, ny, nx = T.shape
    z2 = np.zeros((ny, nx))
    return rt.call("ocean_tracer_adv_horiz",
                   {"T_in": f(T), "S_in": f(S), "u": u, "v": v, "eta_old": f(z2), "eta_new": eta_new,
                    "ubt_mean": f(ubt), "vbt_mean": f(vbt), "face_u": f(fu), "face_v": f(fv), "face_z_u": f(zu),
                    "face_z_v": f(zv), "fw": f(z2), **{kk: g[kk] for kk in ("H", "dz_frac", "dx_t", "dy_t", "dx_v", "area_t",
                                                                "mask_t", "mask_u", "mask_v")}},
                   {"T_mid": T.shape, "S_mid": T.shape, "w": T.shape},
                   {"nz": nz, "ny": ny, "nx": nx, "dt": dt, "kappa_h": kappa_h, "rho0": 1026.0})


def test_a_face_closed_below_its_sill_carries_no_water_there():
    cp = pytest.importorskip("cupy")
    from gpuwm_ocean.runtime import Runtime
    nz, ny, nx = 6, 4, 6
    f, g = _setup(cp, ny, nx, nz)
    rt = Runtime(nz)
    dzf = cp.asnumpy(g["dz_frac"])
    # one strait, the face between (1, 2) and (1, 3): 10 % of its width open on the top three
    # levels, closed below; a current on every level, two layers
    zu = np.ones((nz, ny, nx))
    zu[:, 1, 2] = [0.1, 0.1, 0.1, 0.0, 0.0, 0.0]
    zv = np.ones((nz, ny, nx))
    fu = np.ones((ny, nx))
    fu[1, 2] = sum(dzf[k] * zu[k, 1, 2] for k in range(nz))
    fv = np.ones((ny, nx))
    u_in = np.zeros((nz, ny, nx))
    u_in[:, 1, 2] = [0.6, 0.4, -0.2, -0.5, -0.5, -0.5]
    ubt = np.zeros((ny, nx))
    ubt[1, 2] = 0.05 * 800.0
    z3 = np.zeros((nz, ny, nx))
    r = _reconcile(rt, f, g, u_in, z3, ubt, np.zeros((ny, nx)), fu, fv, zu, zv)
    u = cp.asnumpy(r["u_out"])
    # the closed levels have no current; the open section's mean is the barotropic velocity
    assert (u[3:, 1, 2] == 0.0).all(), u[:, 1, 2]
    mean = sum((zu[k, 1, 2] / fu[1, 2]) * dzf[k] * u[k, 1, 2] for k in range(nz))
    assert mean == pytest.approx(ubt[1, 2] / 800.0, rel=1e-13)
    eta = _eta(rt, f, g, ubt, np.zeros((ny, nx)), fu, fv, 600.0)
    T = np.zeros((nz, ny, nx))
    T[:, 1, 2] = 1.0
    h = _horiz(rt, f, g, T, np.full(T.shape, 35.0), r["u_out"], r["v_out"], eta, ubt, np.zeros((ny, nx)),
               fu, fv, zu, zv, 600.0, 500.0)
    T_mid = cp.asnumpy(h["T_mid"])
    # neither the current nor diffusion moves the west cell's tracer below the sill
    assert (T_mid[:3, 1, 3] > 0.0).all(), T_mid[:, 1, 3]
    assert (T_mid[3:, 1, 3] == 0.0).all(), T_mid[:, 1, 3]


def test_a_uniform_tracer_stays_uniform_through_shares_that_vary_with_depth():
    cp = pytest.importorskip("cupy")
    from gpuwm_ocean.runtime import Runtime
    nz, ny, nx = 6, 4, 6
    f, g = _setup(cp, ny, nx, nz)
    rt = Runtime(nz)
    dzf = cp.asnumpy(g["dz_frac"])
    rng = np.random.default_rng(11)
    zu, fu = _sill_levels(rng, nz, ny, nx, dzf)
    zv, fv = _sill_levels(rng, nz, ny, nx, dzf)
    ubt = rng.normal(0.0, 0.05, (ny, nx)) * 800.0
    vbt = rng.normal(0.0, 0.05, (ny, nx)) * 800.0
    vbt[-1] = 0.0
    u_in = rng.normal(0.0, 0.3, (nz, ny, nx))
    v_in = rng.normal(0.0, 0.3, (nz, ny, nx))
    r = _reconcile(rt, f, g, u_in, v_in, ubt, vbt, fu, fv, zu, zv)
    u, v = cp.asnumpy(r["u_out"]), cp.asnumpy(r["v_out"])
    assert (u[zu == 0.0] == 0.0).all() and (v[(zv == 0.0) & (cp.asnumpy(g["mask_v"]) > 0.5)[None]] == 0.0).all()
    mean_u = sum((zu[k] / fu) * dzf[k] * u[k] for k in range(nz))
    assert np.abs(mean_u - ubt / 800.0).max() < 1e-13
    dt = 600.0
    eta_new = _eta(rt, f, g, ubt, vbt, fu, fv, dt)
    h = _horiz(rt, f, g, np.full((nz, ny, nx), 3.0), np.full((nz, ny, nx), 35.0), r["u_out"], r["v_out"],
               eta_new, ubt, vbt, fu, fv, zu, zv, dt, 0.0)
    z3 = cp.zeros((nz, ny, nx))
    z2 = f(np.zeros((ny, nx)))
    vm = rt.call("ocean_tracer_vert_mix",
                 {"T_mid": h["T_mid"], "S_mid": h["S_mid"], "w": h["w"], "eta": eta_new, "Kt": z3, "ghat_T": z3,
                  "ghat_S": z3, "q_sw": z2, "q_ns": z2, "fw": z2, "T_fw": z2, "salt_flx": z2, "H": g["H"],
                  "dz_frac": g["dz_frac"], "mask_t": g["mask_t"]},
                 {"T_out": (nz, ny, nx), "S_out": (nz, ny, nx), "q_frazil": (ny, nx)},
                 {"nz": nz, "ny": ny, "nx": nx, "dt": dt, "rho0": 1026.0, "cp0": 3996.0})
    T1, S1 = cp.asnumpy(vm["T_out"]), cp.asnumpy(vm["S_out"])
    assert np.abs(T1 - 3.0).max() < 1e-12, np.abs(T1 - 3.0).max()
    assert np.abs(S1 - 35.0).max() < 1e-11, np.abs(S1 - 35.0).max()


def test_dense_water_below_the_sill_does_not_drive_the_strait():
    cp = pytest.importorskip("cupy")
    from gpuwm_ocean.runtime import Runtime
    nz, ny, nx, H, kb = 10, 4, 6, 500.0, 4
    f = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=np.float64))  # noqa: E731
    rt = Runtime(nz)
    dzf = np.full(nz, 0.1)
    d = 50.0e3
    # the east half is denser below 200 m only (the strait's sill): the Marmara side of the Bosporus
    q = np.zeros((nz, ny, nx))
    q[kb:, :, 3:] = 9.81 * 2.0
    dz = dzf[:, None, None] * H
    phi = np.empty_like(q)
    phi[0] = 0.5 * q[0] * dz[0]
    for k in range(1, nz):
        phi[k] = phi[k - 1] + 0.5 * (q[k - 1] * dz[k - 1] + q[k] * dz[k])
    mask_v = np.ones((ny, nx))
    mask_v[-1] = 0.0
    z3, z2 = np.zeros((nz, ny, nx)), np.zeros((ny, nx))

    def step(zu):
        fu = np.ones((ny, nx))
        fu[1, 2] = sum(dzf[k] * zu[k, 1, 2] for k in range(nz))
        o = rt.call("ocean_baroclinic_mom",
                    {"u_in": f(z3), "v_in": f(z3), "phi_p": f(phi), "Kv": f(z3), "tau_x": f(z2), "tau_y": f(z2),
                     "H": f(np.full((ny, nx), H)), "dz_frac": f(dzf), "dx_t": f(np.full(ny, d)),
                     "dy_t": f(np.full(ny, d)), "dx_v": f(np.full(ny, d)), "f_cor": f(np.zeros(ny)),
                     "mask_u": f(np.ones((ny, nx))), "mask_v": f(mask_v), "face_u": f(fu), "face_v": f(np.ones((ny, nx))),
                     "face_z_u": f(zu), "face_z_v": f(np.ones((nz, ny, nx))), "strait_k_u": f(z2), "strait_k_v": f(z2)},
                    {"u_out": (nz, ny, nx), "v_out": (nz, ny, nx), "fu_bt": (ny, nx), "fv_bt": (ny, nx)},
                    {"nz": nz, "ny": ny, "nx": nx, "dt": 600.0, "rho0": 1026.0, "Ah": 0.0, "cd_bot": 0.0,
                     "u_tide": 0.0})
        return cp.asnumpy(o["u_out"])[:, 1, 2], float(o["fu_bt"][1, 2])

    # the strait open on the levels above its sill, 5 % of the face's width
    zs = np.ones((nz, ny, nx))
    zs[:, 1, 2] = np.where(np.arange(nz) < kb, 0.05, 0.0)
    u_sill, f_sill = step(zs)
    # the same share as a full-depth rectangle (the section before): the deep water drives it
    zr = np.ones((nz, ny, nx))
    zr[:, 1, 2] = sum(dzf[k] * zs[k, 1, 2] for k in range(nz))
    u_rect, f_rect = step(zr)
    assert abs(f_rect) > 1e-3 and (np.abs(u_rect[kb:]) > 0.0).all()
    assert f_sill == 0.0 and (u_sill == 0.0).all(), (f_sill, u_sill)
