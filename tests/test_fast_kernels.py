# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""Each fast kernel (kernels/fast/ocean_fast.cu) against the default kernel it replaces, on the
fields a recorded default step really gave it: the 5-degree test grid after a 2-day spin-up, or
the real case named by GPUWM_OCEAN_TEST_CASE (the release gate's cards stage runs this file on its
real case too). The fast kernels order their float64 operations differently, so they agree to
round-off (a bound relative to the field's largest value), and exactly on land.

The 5-degree grid has no narrowed strait, no shelf column and, after its spin-up, no water cold
enough to freeze, so the branches for those are also checked on the same recorded fields with
some inputs changed to reach them (the default kernel is run again on the changed inputs): a
strait on some faces, 8 m columns, water below freezing, stress left in open water.

Where a column is ill-conditioned (KPP over a boundary layer thinner than the top level of a
shelf column) a reordered float64 sum moves an output by far more than 1e-11 of the field's
largest value. There the bound also takes, cell by cell, the default kernel's own change when each
word of its state inputs is moved by DELTA of itself, up or down at random (as round-off moves
them, so the cancellations are as ill-conditioned as they are): a reordering of the arithmetic may
move a cell as much as a change of its inputs a few tens of units in the last place would, and no
more. On the real 1 degree case of 2026-11-08 the worst ghat cell needs 0.12 of that change."""
import os

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

#: worst difference allowed, relative to the field's largest value (round-off of a reordered
#: float64 computation is about 1e-15 of it; the bound leaves room for a sum of many terms)
REL = 1e-11
#: the relative change of each word of a kernel's state inputs whose effect on each output cell
#: bounds the reordering's there (about 45 units in the last place)
DELTA = 1e-14


def _model(tmp, **kw):
    from gpuwm_ocean.model import CoupledOceanIce
    case = os.environ.get("GPUWM_OCEAN_TEST_CASE")
    if case:
        return CoupledOceanIce.real(case, fast=False, **kw)
    return CoupledOceanIce.idealized("idealized-5deg", data_dir=tmp, fast=False, **kw)


def _recorded(tmp, spinup=96, **kw):
    from gpuwm_ocean.fast_forward import FastForward
    m = _model(tmp, **kw)
    s, _ = m.run(m.initial_state(), spinup)
    end, rec = m.run(s, 1, record=True)
    return m, rec, FastForward(m)


@pytest.fixture(scope="module")
def step(tmp_path_factory):
    return _recorded(tmp_path_factory.mktemp("fastk"))


def ops(rec, name):
    return [op for op in rec.ops if op.kind == "kernel" and op.name == name]


def lincomb_of(rec, first_term):
    """The recorded lincomb whose first term is ``first_term`` (by identity)."""
    for op in rec.ops:
        if op.kind == "lincomb" and op.terms and op.terms[0][1] is first_term:
            return op
    raise LookupError("no lincomb starts with that array")


def close(ref, got, what, mask2=None, rel=REL, env=None):
    """``got`` within ``rel`` of ``ref``'s largest value, plus ``env`` cell by cell when given (the
    default kernel's own change under a DELTA change of its inputs); equal on land."""
    r, g = ref.get(), got.get()
    assert np.isfinite(g).all(), what
    scale = max(float(np.max(np.abs(r))), 1e-300)
    d = np.abs(r - g)
    bound = rel * scale + (0.0 if env is None else env.get())
    over = d > bound
    assert not over.any(), (f"{what}: {int(over.sum())} cells over the bound; worst {float(np.max(d - bound)):.3e} "
                            f"over it (field max {scale:.3e}, {rel:g} of it {rel * scale:.3e})")
    if mask2 is not None:
        land = np.broadcast_to(~mask2, r.shape)
        assert np.array_equal(r[land], g[land]), f"{what}: land differs"
    return float(np.max(d)) / scale


def rerun(m, op, **replace):
    """The default kernel of the recorded ``op`` run again on its recorded inputs, those named
    in ``replace`` replaced: (its outputs, the inputs it was given)."""
    ins = {n: x for n, x in op.arrays.items() if n not in op.outs}
    ins.update(replace)
    return m.rt.call(op.name, ins, {n: op.arrays[n].shape for n in op.outs}, op.scalars), ins


def envelope(m, op, ins, state_inputs, delta=DELTA):
    """Cell by cell, the most the default kernel's outputs move when each word of the inputs
    ``state_inputs`` of ``ins`` is scaled by 1 + delta or 1 - delta (a fixed random choice per
    word), and when every choice is flipped."""
    import cupy as cp
    base = m.rt.call(op.name, ins, {n: op.arrays[n].shape for n in op.outs}, op.scalars)
    env = {n: cp.zeros_like(x) for n, x in base.items()}
    rng = cp.random.RandomState(20261205)
    signs = {n: cp.where(rng.random_sample(ins[n].shape) < 0.5, -1.0, 1.0) for n in state_inputs}
    for flip in (1.0, -1.0):
        moved = m.rt.call(op.name, {n: (x * (1.0 + flip * delta * signs[n]) if n in state_inputs else x)
                                    for n, x in ins.items()},
                          {n: op.arrays[n].shape for n in op.outs}, op.scalars)
        for n in env:
            env[n] = cp.maximum(env[n], cp.abs(moved[n] - base[n]))
    return env


#: the state inputs of the KPP kernel (the grid's arrays are not scaled)
KPP_STATE = ("T", "S", "u", "v", "rho", "drho_dT", "drho_dS", "tau_x", "tau_y", "q_sw", "q_ns", "fw", "salt_flx")


def some_wet(mask2, every=3):
    """Every ``every``-th wet cell along each row (a cupy bool array of the mask's shape)."""
    import cupy as cp
    cols = cp.arange(mask2.shape[-1])[None, :] % every == 0
    return (cp.asarray(mask2) > 0.5) & cols


def _grid_args(fast):
    m = fast.model
    i32 = np.int32
    return m, m.geo, i32(m.nz), i32(m.ny), i32(m.nx), np.asarray(m.grid["mask_t"]) > 0.5


def kpp_fast(fast, a):
    import cupy as cp
    from gpuwm_ocean import grid as G
    m = fast.model
    out = {k: cp.zeros_like(a["T"] if k != "hbl" else a["H"]) for k in ("Kv", "Kt", "hbl", "ghat_T", "ghat_S")}
    fast._fns["ocean_kpp_mixing_fast"](fast._g2, fast._b2, (
        a["T"], a["S"], a["u"], a["v"], a["rho"], a["drho_dT"], a["drho_dS"], a["tau_x"], a["tau_y"], a["q_sw"],
        a["q_ns"], a["fw"], a["salt_flx"], a["H"], a["dz_frac"], a["f_cor"], a["mask_t"], out["Kv"], out["Kt"],
        out["hbl"], out["ghat_T"], out["ghat_S"], np.int32(m.nz), np.int32(m.ny), np.int32(m.nx),
        np.float64(G.RHO0), np.float64(G.CP0), np.float64(G.GRAVITY)))
    return out


def test_kpp(step):
    m, rec, fast = step
    _, g, nz, ny, nx, wet = _grid_args(fast)
    op = ops(rec, "ocean_kpp_mixing")[0]
    ins = {n: x for n, x in op.arrays.items() if n not in op.outs}
    env = envelope(m, op, ins, KPP_STATE)
    out = kpp_fast(fast, op.arrays)
    for k in out:
        close(op.arrays[k], out[k], f"kpp {k}", wet, env=env[k])


def test_kpp_in_shelf_columns_thinner_than_a_metre_a_level(step):
    """Every third wet column made 8 m deep: its level pairs are centimetres apart, so N^2 is taken
    over the thin-layer span (DZ_MIX_MIN), and its boundary layer may be thinner than its top level."""
    import cupy as cp
    m, rec, fast = step
    wet = np.asarray(m.grid["mask_t"]) > 0.5
    op = ops(rec, "ocean_kpp_mixing")[0]
    sel = some_wet(op.arrays["mask_t"])
    H = cp.where(sel, 8.0, op.arrays["H"])
    ref, ins = rerun(m, op, H=H)
    dzf = cp.asnumpy(op.arrays["dz_frac"]).ravel()
    zc = np.cumsum(dzf) - 0.5 * dzf
    assert int(sel.sum()) > 0 and 8.0 * (zc[1] - zc[0]) < 1.0   # the thin-layer branch is reached
    env = envelope(m, op, ins, KPP_STATE)
    out = kpp_fast(fast, ins)
    for k in out:
        close(ref[k], out[k], f"kpp {k} (8 m columns)", wet, env=env[k])


def test_baroclinic_momentum(step):
    m, rec, fast = step
    op = ops(rec, "ocean_baroclinic_mom")[0]
    u, v, fu, fv = mom_fast(fast, op.arrays)
    a = op.arrays
    close(a["u_out"], u, "u")
    close(a["v_out"], v, "v")
    close(a["fu_bt"], fu, "fu_bt")
    close(a["fv_bt"], fv, "fv_bt")


def straits(a, share=0.3, k=1.0e-5):
    """Every third wet face of each direction narrowed to ``share`` of its width, with a strait
    loss coefficient ``k`` (1/m): the inputs of a step with straits there."""
    import cupy as cp
    out = {}
    for d in ("u", "v"):
        sel = some_wet(a["mask_" + d])
        out["face_" + d] = cp.where(sel, share, a["face_" + d])
        out["strait_k_" + d] = cp.where(sel, k, a["strait_k_" + d])
    return out


def test_baroclinic_momentum_through_straits(step):
    m, rec, fast = step
    op = ops(rec, "ocean_baroclinic_mom")[0]
    ref, ins = rerun(m, op, **straits(op.arrays))
    assert int((ins["strait_k_u"] > 0).sum()) > 0 and int((ins["strait_k_v"] > 0).sum()) > 0
    u, v, fu, fv = mom_fast(fast, ins)
    close(ref["u_out"], u, "u (straits)")
    close(ref["v_out"], v, "v (straits)")
    close(ref["fu_bt"], fu, "fu_bt (straits)")
    close(ref["fv_bt"], fv, "fv_bt (straits)")


def mom_fast(fast, a):
    import cupy as cp
    from gpuwm_ocean import grid as G
    m = fast.model
    _, g, nz, ny, nx, wet = _grid_args(fast)
    f64 = np.float64
    u, v = cp.zeros_like(a["u_in"]), cp.zeros_like(a["v_in"])
    fu, fv = cp.zeros_like(a["H"]), cp.zeros_like(a["H"])
    common = (f64(m.dt), f64(G.RHO0), f64(m.Ah), f64(m.cd_bot), f64(m.u_tide))
    fast._fns["ocean_baroclinic_mom_u_fast"](fast._g2, fast._b2, (
        a["u_in"], a["v_in"], a["phi_p"], a["Kv"], a["tau_x"], a["H"], a["dz_frac"], a["dx_t"], a["dy_t"],
        a["f_cor"], a["mask_u"], a["face_u"], a["face_z_u"], a["face_z_v"], a["strait_k_u"], u, fu, nz, ny, nx,
        *common))
    fast._fns["ocean_baroclinic_mom_v_fast"](fast._g2, fast._b2, (
        a["u_in"], a["v_in"], a["phi_p"], a["Kv"], a["tau_y"], a["H"], a["dz_frac"], a["dy_t"], a["dx_v"],
        a["f_cor"], a["mask_v"], a["face_v"], a["face_z_u"], a["face_z_v"], a["strait_k_v"], v, fv, nz, ny, nx,
        *common))
    return u, v, fu, fv


def test_tracer_horizontal(step):
    import cupy as cp
    from gpuwm_ocean import grid as G
    m, rec, fast = step
    _, g, nz, ny, nx, wet = _grid_args(fast)
    op = ops(rec, "ocean_tracer_adv_horiz")[0]
    a, f64 = op.arrays, np.float64
    ub, vb = cp.zeros((m.ny, m.nx)), cp.zeros((m.ny, m.nx))
    flux = [cp.zeros_like(a["T_in"]) for _ in range(6)]
    T, S, w = (cp.zeros_like(a[k]) for k in ("T_mid", "S_mid", "w"))
    fast._fns["ocean_tracer_face_mean_fast"](fast._g2, fast._b2, (
        a["u"], a["v"], a["dz_frac"], a["mask_u"], a["mask_v"], a["face_u"], a["face_v"], a["face_z_u"],
        a["face_z_v"], ub, vb, nz, ny, nx))
    fast._fns["ocean_tracer_face_flux_fast"]((fast._g2[0], fast._g2[1], m.nz), fast._b2, (
        a["T_in"], a["S_in"], a["u"], a["v"], ub, vb, a["ubt_mean"], a["vbt_mean"], a["H"], a["dz_frac"], a["dx_t"],
        a["dy_t"], a["dx_v"], a["mask_t"], a["mask_u"], a["mask_v"], a["face_z_u"], a["face_z_v"], *flux, nz, ny, nx,
        f64(m.dt), f64(m.kappa_h)))
    fast._fns["ocean_tracer_div_w_fast"](fast._g2, fast._b2, (
        a["T_in"], a["S_in"], *flux, a["eta_old"], a["eta_new"], a["H"], a["dz_frac"], a["area_t"], a["mask_t"],
        a["fw"], T, S, w, nz, ny, nx, f64(m.dt), f64(G.RHO0)))
    close(a["T_mid"], T, "T_mid", wet)
    close(a["S_mid"], S, "S_mid", wet)
    close(a["w"], w, "w", wet)


def vert_mix_fast(fast, a):
    import cupy as cp
    from gpuwm_ocean import grid as G
    m = fast.model
    _, g, nz, ny, nx, wet = _grid_args(fast)
    f64 = np.float64
    T, S, q = cp.zeros_like(a["T_mid"]), cp.zeros_like(a["S_mid"]), cp.zeros_like(a["H"])
    fast._fns["ocean_tracer_vert_mix_fast"](fast._g2, fast._b2, (
        a["T_mid"], a["S_mid"], a["w"], a["eta"], a["Kt"], a["ghat_T"], a["ghat_S"], a["q_sw"], a["q_ns"], a["fw"],
        a["T_fw"], a["salt_flx"], a["H"], a["dz_frac"], a["mask_t"], T, S, q, nz, ny, nx, f64(m.dt), f64(G.RHO0),
        f64(G.CP0)))
    return T, S, q


def test_tracer_vertical(step):
    m, rec, fast = step
    wet = np.asarray(m.grid["mask_t"]) > 0.5
    op = ops(rec, "ocean_tracer_vert_mix")[0]
    a = op.arrays
    T, S, q = vert_mix_fast(fast, a)
    close(a["T_out"], T, "T_out", wet)
    close(a["S_out"], S, "S_out", wet)
    close(a["q_frazil"], q, "q_frazil", wet)


def test_tracer_vertical_with_water_below_freezing(step):
    """The top two levels of every third wet column at -3 C (freezing is about -1.9 C at 35 psu):
    frazil forms there, and the heat it gives the ice is the default's."""
    m, rec, fast = step
    import cupy as cp
    wet = np.asarray(m.grid["mask_t"]) > 0.5
    op = ops(rec, "ocean_tracer_vert_mix")[0]
    sel = some_wet(op.arrays["mask_t"])
    T_mid = op.arrays["T_mid"].copy()
    T_mid[0:2] = cp.where(sel[None], -3.0, T_mid[0:2])
    ref, ins = rerun(m, op, T_mid=T_mid)
    assert int((ref["q_frazil"][sel] > 1.0).sum()) >= int(sel.sum()) // 2   # frazil forms
    T, S, q = vert_mix_fast(fast, ins)
    close(ref["T_out"], T, "T_out (frazil)", wet)
    close(ref["S_out"], S, "S_out (frazil)", wet)
    close(ref["q_frazil"], q, "q_frazil (frazil)", wet)


def test_sea_ice_evp_subcycles_and_stress_mean(step):
    """All n_evp subcycles from the step's ice, against the default's last subcycle and the
    ice-ocean stress mean the coupling takes."""
    import cupy as cp
    m, rec, fast = step
    _, g, nz, ny, nx, wet = _grid_args(fast)
    st, mo = ops(rec, "seaice_evp_stress"), ops(rec, "seaice_evp_momentum")
    assert len(st) == len(mo) == m.n_evp
    s0, m0 = st[0].arrays, mo[0].arrays
    f64, i32 = np.float64, np.int32
    z = lambda: cp.zeros((m.ny, m.nx))  # noqa: E731
    P, meff, wice, fx, fy = z(), z(), z(), z(), z()
    fast._fns["seaice_evp_prep_fast"](fast._g2, fast._b2, (
        m0["ice_conc"], m0["ice_vol"], m0["snow_vol"], m0["tau_x_ai"], m0["tau_y_ai"], m0["eta"], m0["dx_t"],
        m0["dy_t"], m0["mask_t"], P, meff, wice, fx, fy, ny, nx))
    dt_e = m.dt / m.n_evp
    alpha = dt_e / (0.36 * m.dt)
    u, v, s11, s22, s12 = s0["u_ice"], s0["v_ice"], s0["sig11_in"], s0["sig22_in"], s0["sig12_in"]
    tx, ty = z(), z()
    for sub in range(m.n_evp):
        n11, n22, n12, un, vn = z(), z(), z(), z(), z()
        fast._fns["seaice_evp_stress_fast"](fast._g2, fast._b2, (
            u, v, P, s11, s22, s12, fast._inv2dx_t, fast._inv2dy_t, fast._delta_min_row, m0["mask_t"], n11, n22, n12,
            f64(alpha), f64(1.0 / (1.0 + alpha)), ny, nx))
        fast._fns["seaice_evp_momentum_accum_fast"](fast._g2, fast._b2, (
            u, v, n11, n22, n12, m0["ice_conc"], meff, wice, fx, fy, m0["u_ocn"], m0["v_ocn"], fast._inv2dx_t,
            fast._inv2dy_t, fast._inv_dx2_t, fast._inv_dy2_t, fast._nu_lap_row, m0["f_cor"], m0["mask_t"], un, vn,
            tx, ty, f64(1.0 / dt_e), f64(1.0 / m.n_evp), i32(1 if sub == 0 else 0), ny, nx))
        if sub == 0:   # one subcycle, against the default's first
            close(st[0].arrays["sig11_out"], n11, "sig11 (first subcycle)", wet)
            close(mo[0].arrays["u_ice_out"], un, "u_ice (first subcycle)", wet)
        u, v, s11, s22, s12 = un, vn, n11, n22, n12
    last_s, last_m = st[-1].arrays, mo[-1].arrays
    for k, got in (("sig11_out", s11), ("sig22_out", s22), ("sig12_out", s12)):
        close(last_s[k], got, k, wet)
    close(last_m["u_ice_out"], u, "u_ice", wet)
    close(last_m["v_ice_out"], v, "v_ice", wet)
    mean_x = lincomb_of(rec, mo[0].arrays["tau_x_io"]).out
    mean_y = lincomb_of(rec, mo[0].arrays["tau_y_io"]).out
    close(mean_x, tx, "tau_x_io mean", wet)
    close(mean_y, ty, "tau_y_io mean", wet)


def test_barotropic_substeps_and_transport_means(step):
    import cupy as cp
    from gpuwm_ocean import grid as G
    m, rec, fast = step
    _, g, nz, ny, nx, wet = _grid_args(fast)
    eo, uo = ops(rec, "ocean_bt_step_eta"), ops(rec, "ocean_bt_step_uv")
    assert len(eo) == len(uo) == m.n_bt_sub
    e0, u0 = eo[0].arrays, uo[0].arrays
    f64, i32 = np.float64, np.int32
    z = lambda: cp.zeros((m.ny, m.nx))  # noqa: E731
    dt_bt = m.dt / m.n_bt_sub
    eta, ubt, vbt = e0["eta_in"], e0["ubt"], e0["vbt"]
    um, vm = z(), z()
    for sub in range(m.n_bt_sub):
        en, un, vn = z(), z(), z()
        fast._fns["ocean_bt_step_eta_accum_fast"](fast._g2, fast._b2, (
            eta, ubt, vbt, e0["dy_t"], e0["dx_v"], e0["face_u"], e0["face_v"], fast._inv_area_t, e0["mask_t"], e0["fw"],
            en, um, vm, f64(dt_bt), f64(dt_bt / G.RHO0), f64(1.0 / m.n_bt_sub), i32(1 if sub == 0 else 0), ny, nx))
        fast._fns["ocean_bt_step_uv_fast"](fast._g2, fast._b2, (
            ubt, vbt, en, u0["fu_bt"], u0["fv_bt"], u0["H"], fast._inv_dx_t, fast._inv_dy_v, fast._a_u_row,
            fast._inv_cor_u_row, fast._a_v_row, fast._inv_cor_v_row, u0["mask_u"], u0["mask_v"], u0["face_u"],
            u0["face_v"], u0["strait_k_u"], u0["strait_k_v"], un, vn, f64(dt_bt), f64(G.GRAVITY),
            f64(1.0 / (1.0 + dt_bt * m.r_bt)), ny, nx))
        if sub == 0:
            close(eo[0].arrays["eta_out"], en, "eta (first substep)", wet)
            close(uo[0].arrays["ubt_out"], un, "ubt (first substep)")
        eta, ubt, vbt = en, un, vn
    close(eo[-1].arrays["eta_out"], eta, "eta", wet)
    close(uo[-1].arrays["ubt_out"], ubt, "ubt")
    close(uo[-1].arrays["vbt_out"], vbt, "vbt")
    close(lincomb_of(rec, e0["ubt"]).out, um, "ubt mean")
    close(lincomb_of(rec, e0["vbt"]).out, vm, "vbt mean")


def test_barotropic_velocity_through_straits(step):
    """One sea-level substep's velocity update with straits on some faces (the loss grows with
    the speed through the strait), against the default's on the same inputs."""
    import cupy as cp
    from gpuwm_ocean import grid as G
    m, rec, fast = step
    op = ops(rec, "ocean_bt_step_uv")[0]
    a = op.arrays
    ref, ins = rerun(m, op, **straits(a))
    assert int((ins["strait_k_u"] > 0).sum()) > 0 and int((ins["strait_k_v"] > 0).sum()) > 0
    f64, ny, nx = np.float64, np.int32(m.ny), np.int32(m.nx)
    dt_bt = m.dt / m.n_bt_sub
    un, vn = cp.zeros_like(a["ubt_in"]), cp.zeros_like(a["vbt_in"])
    fast._fns["ocean_bt_step_uv_fast"](fast._g2, fast._b2, (
        ins["ubt_in"], ins["vbt_in"], ins["eta"], ins["fu_bt"], ins["fv_bt"], ins["H"], fast._inv_dx_t,
        fast._inv_dy_v, fast._a_u_row, fast._inv_cor_u_row, fast._a_v_row, fast._inv_cor_v_row, ins["mask_u"],
        ins["mask_v"], ins["face_u"], ins["face_v"], ins["strait_k_u"], ins["strait_k_v"], un, vn, f64(dt_bt),
        f64(G.GRAVITY), f64(1.0 / (1.0 + dt_bt * m.r_bt)), ny, nx))
    close(ref["ubt_out"], un, "ubt (straits)")
    close(ref["vbt_out"], vn, "vbt (straits)")


def test_sea_ice_stress_decays_in_open_water(step):
    """Stress left in cells whose ice is gone (no ice volume, so P = 0: the ice there has just
    melted or moved away) relaxes towards zero, as the default's does. Every third wet cell's ice
    is taken away, its stress kept at a set value."""
    import cupy as cp
    m, rec, fast = step
    wet = np.asarray(m.grid["mask_t"]) > 0.5
    st, mo = ops(rec, "seaice_evp_stress"), ops(rec, "seaice_evp_momentum")
    s0, m0 = st[0].arrays, mo[0].arrays
    gone = some_wet(s0["mask_t"])
    no_ice = {k: cp.where(gone, 0.0, s0[k]) for k in ("ice_conc", "ice_vol")}
    left = {k + "_in": cp.where(gone, v, s0[k + "_in"]) for k, v in (("sig11", 40.0), ("sig22", -25.0),
                                                                     ("sig12", 10.0))}
    ref, ins = rerun(m, st[0], **no_ice, **left)
    f64, ny, nx = np.float64, np.int32(m.ny), np.int32(m.nx)
    z = lambda: cp.zeros((m.ny, m.nx))  # noqa: E731
    P, meff, wice, fx, fy = z(), z(), z(), z(), z()
    fast._fns["seaice_evp_prep_fast"](fast._g2, fast._b2, (
        no_ice["ice_conc"], no_ice["ice_vol"], m0["snow_vol"], m0["tau_x_ai"], m0["tau_y_ai"], m0["eta"],
        m0["dx_t"], m0["dy_t"], m0["mask_t"], P, meff, wice, fx, fy, ny, nx))
    assert int(gone.sum()) > 0 and bool(cp.all(P[gone] == 0.0))     # the open-water branch
    dt_e = m.dt / m.n_evp
    alpha = dt_e / (0.36 * m.dt)
    n11, n22, n12 = z(), z(), z()
    fast._fns["seaice_evp_stress_fast"](fast._g2, fast._b2, (
        ins["u_ice"], ins["v_ice"], P, ins["sig11_in"], ins["sig22_in"], ins["sig12_in"], fast._inv2dx_t,
        fast._inv2dy_t, fast._delta_min_row, ins["mask_t"], n11, n22, n12, f64(alpha), f64(1.0 / (1.0 + alpha)),
        ny, nx))
    assert bool(cp.all(cp.abs(ref["sig11_out"][gone]) < 40.0))      # it relaxes
    close(ref["sig11_out"], n11, "sig11 (ice gone)", wet)
    close(ref["sig22_out"], n22, "sig22 (ice gone)", wet)
    close(ref["sig12_out"], n12, "sig12 (ice gone)", wet)


@pytest.mark.parametrize("passes_wanted", [2, 3])
def test_polar_filters(tmp_path, passes_wanted):
    """The band filters over the filtered rows, an even and an odd number of passes (an odd
    number ends in the second buffer and is copied back), against the default filters' last pass."""
    import cupy as cp
    from gpuwm_ocean import grid as G
    from gpuwm_ocean.model import narrowest_wet_cell
    grid = G.idealized(*G.GRIDS["idealized-5deg"][:3])
    # passes = ceil((filter width / narrowest wet cell) ** 1.5), at least 2
    dx = narrowest_wet_cell(grid) * (passes_wanted - 0.5) ** (2.0 / 3.0)
    from gpuwm_ocean.model import CoupledOceanIce
    from gpuwm_ocean.fast_forward import FastForward
    m = CoupledOceanIce.idealized("idealized-5deg", data_dir=tmp_path, polar_filter_dx_m=dx, fast=False)
    assert m.polar_filter_passes == passes_wanted
    s, _ = m.run(m.initial_state(), 48)
    _, rec = m.run(s, 1, record=True)
    fast = FastForward(m)
    assert fast._bands
    wet = np.asarray(m.grid["mask_t"]) > 0.5
    for kind, names, extra in (("vel", ("u", "v"), ("alpha_row", "mask_u", "mask_v")),
                               ("tracers", ("T", "S"), ("H", "eta", "alpha_row", "mask_t", "mask_u"))):
        steps_ = ops(rec, f"ocean_polar_filter_{kind}")
        assert len(steps_) == passes_wanted
        first, last = steps_[0].arrays, steps_[-1].arrays
        # the filter's input already holds the default's copy outside the filtered rows: the
        # band kernels never write there
        a = tuple(first[n + "_in"].copy() for n in names)
        b = tuple(cp.zeros_like(x) for x in a)
        fast._filter(passes_wanted, f"ocean_polar_filter_{kind}_band_fast", a, b,
                     lambda src, dst: (src[0], src[1], *(first[k] for k in extra), dst[0], dst[1]))
        for n, got in zip(names, a):
            close(last[n + "_out"], got, f"{kind} {n} after {passes_wanted} passes",
                  wet if kind == "tracers" else None)


def test_coupling_array_operations(step):
    """The sign flips and the air-ice scale are the default's to the bit; the ocean's basal heat
    correction too (a sum and a difference, nothing to contract)."""
    import cupy as cp
    from gpuwm_ocean.model import CH_ICE_SCALE
    m, rec, fast = step
    n = np.int32(m.ny * m.nx)
    bulk = ops(rec, "coupler_bulk_ly04")[0].arrays
    sh, lh, ch = (cp.zeros_like(bulk["sh_ocn"]) for _ in range(3))
    fast._fns["ocean_fast_bulk_post"](fast._g1, fast._b1, (bulk["sh_ocn"], bulk["lh_ocn"], bulk["ch_ice"], sh, lh, ch,
                                                           np.float64(CH_ICE_SCALE), n))
    for got, src in ((sh, bulk["sh_ocn"]), (lh, bulk["lh_ocn"]), (ch, bulk["ch_ice"])):
        ref = lincomb_of(rec, src).out
        assert ref.get().tobytes() == got.get().tobytes()
    merges = ops(rec, "coupler_ice_ocean_merge")
    pre, post = merges[0].arrays, merges[1].arrays
    q = post["q_ns_tot"].copy()
    fast._fns["ocean_fast_qns_fix"](fast._g1, fast._b1, (q, post["q_io"], pre["q_io"], n))
    assert lincomb_of(rec, post["q_ns_tot"]).out.get().tobytes() == q.get().tobytes()


def test_runoff_sum(tmp_path):
    """The rivers joining the freshwater flux: the default's sum to round-off (the multiply and
    add may contract into one)."""
    import cupy as cp
    from gpuwm_ocean import grid as G
    m, rec, fast = _recorded(tmp_path, spinup=4, runoff="dai2017")
    post = ops(rec, "coupler_ice_ocean_merge")[1].arrays
    ref = lincomb_of(rec, post["fw_tot"]).out
    got = cp.zeros_like(ref)
    fast._fns["ocean_fast_add_runoff"](fast._g1, fast._b1, (post["fw_tot"], m.runoff_field, got, np.float64(G.RHO0),
                                                            np.int32(m.ny * m.nx)))
    close(ref, got, "fw with rivers", rel=1e-15)
