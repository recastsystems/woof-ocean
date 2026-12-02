# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The pressure gradient on terrain-following levels over steep sea floor (Haney 1991; Beckmann
and Haidvogel 1993). An ocean at rest whose density is a function of depth only has no pressure
gradient at constant depth; on levels that follow the sea floor the two large terms of the
gradient must cancel. The old one-sided correction left about 1e-5 m/s2 at 0.25 degree over the
real sea floor (rms w 1.4e-4 m/s at 120 m after a day from rest); the columns' pressures at one
depth, from each column's density linear between its level centres, cancel to rounding for a
uniform stratification and to a small fraction of the old error for a thermocline."""
import numpy as np
import pytest

pytestmark = pytest.mark.gpu

GRAV, RHO0 = 9.80665, 1026.0


def _grid(dx_deg):
    """A 24 x 32 patch on the equator with a steep seamount and a shelf, limited to rx0 = 0.2
    like the real grids, and 30 stretched terrain-following levels."""
    from gpuwm_ocean import grid as G
    ny, nx, nz = 24, 32, 30
    dx = G.R_EARTH * np.deg2rad(dx_deg)
    J, I = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    r2 = ((I - 15.5) ** 2 + (J - 11.5) ** 2) / 2.5 ** 2
    H = 5000.0 - 4800.0 * np.exp(-r2) - 3000.0 * (J > 18)
    mask = np.ones((ny, nx))
    mask[0], mask[-1] = 0.0, 0.0
    H, _, rx0 = G.smooth_bathymetry_haney(H, mask, rx0_max=0.20)
    s = np.linspace(0.0, 1.0, nz + 1)
    zf = 0.08 * s + 0.92 * s ** 2.4
    dzf = np.diff(zf / zf[-1])
    mask_u = mask * np.roll(mask, -1, axis=1)
    mask_v = np.zeros_like(mask)
    mask_v[:-1] = mask[:-1] * mask[1:]
    return {"ny": ny, "nx": nx, "nz": nz, "dx": dx, "H": np.where(mask > 0, H, 0.0), "dzf": dzf,
            "mask": mask, "mask_u": mask_u, "mask_v": mask_v, "rx0": rx0}


def _phi(q, H, dzf):
    """ocean_eos_hydrostatic's integral of q = g drho: constant to the first centre, trapezoid on."""
    dz = dzf[:, None, None] * H[None]
    phi = np.empty_like(q)
    phi[0] = 0.5 * q[0] * dz[0]
    for k in range(1, q.shape[0]):
        phi[k] = phi[k - 1] + 0.5 * (q[k - 1] * dz[k - 1] + q[k] * dz[k])
    return phi


def _step(gr, phi, dt=600.0):
    cp = pytest.importorskip("cupy")
    from gpuwm_ocean.runtime import Runtime
    ny, nx, nz = gr["ny"], gr["nx"], gr["nz"]
    rt = Runtime(nz)
    z3 = cp.zeros((nz, ny, nx))
    z2 = cp.zeros((ny, nx))
    a = lambda v: cp.asarray(np.ascontiguousarray(v, dtype=np.float64))  # noqa: E731
    out = rt.call("ocean_baroclinic_mom",
                  {"u_in": z3, "v_in": z3, "phi_p": a(phi), "Kv": z3, "tau_x": z2, "tau_y": z2, "H": a(gr["H"]),
                   "dz_frac": a(gr["dzf"]), "dx_t": a(np.full(ny, gr["dx"])), "dy_t": a(np.full(ny, gr["dx"])),
                   "dx_v": a(np.full(ny, gr["dx"])), "f_cor": a(np.zeros(ny)), "mask_u": a(gr["mask_u"]),
                   "mask_v": a(gr["mask_v"]), "face_u": a(np.ones((ny, nx))), "face_v": a(np.ones((ny, nx))),
                   "face_z_u": a(np.ones((nz, ny, nx))), "face_z_v": a(np.ones((nz, ny, nx))),
                   "strait_k_u": a(np.zeros((ny, nx))), "strait_k_v": a(np.zeros((ny, nx)))},
                  {"u_out": (nz, ny, nx), "v_out": (nz, ny, nx), "fu_bt": (ny, nx), "fv_bt": (ny, nx)},
                  {"nz": nz, "ny": ny, "nx": nx, "dt": dt, "rho0": RHO0, "Ah": 0.0, "cd_bot": 0.0, "u_tide": 0.0})
    # the gradient's acceleration (m/s2): one step from rest with no other force
    return {k: np.asarray(out[k].get()) / dt for k in ("u_out", "v_out")}


def _zc(gr):
    zf = np.concatenate([[0.0], np.cumsum(gr["dzf"])])
    return (0.5 * (zf[:-1] + zf[1:]))[:, None, None] * gr["H"][None]


def test_a_uniform_stratification_over_a_steep_sea_floor_has_no_pressure_gradient():
    gr = _grid(0.25)
    assert gr["rx0"] <= 0.2 + 1e-9
    q = GRAV * 0.002 * _zc(gr)                       # density anomaly linear in depth: uniform N^2
    acc = _step(gr, _phi(q, gr["H"], gr["dzf"]))
    worst = max(float(np.abs(acc["u_out"]).max()), float(np.abs(acc["v_out"]).max()))
    # the old correction gives 1.1e-4 m/s2 here; now 6e-18
    assert worst < 1e-13, worst


def test_the_seamount_with_a_thermocline_keeps_its_spurious_gradient_small():
    from gpuwm_ocean import grid as G  # noqa: F401
    gr = _grid(1.0)
    zc = _zc(gr)
    T = 2.0 + 24.0 * np.exp(-zc / 600.0)          # the seamount test's exponential thermocline
    S = np.full_like(T, 35.0)
    cp = pytest.importorskip("cupy")
    from gpuwm_ocean.runtime import Runtime
    nz, ny, nx = gr["nz"], gr["ny"], gr["nx"]
    a = lambda v: cp.asarray(np.ascontiguousarray(v, dtype=np.float64))  # noqa: E731
    e = Runtime(nz).call("ocean_eos_hydrostatic",
                         {"T": a(T), "S": a(S), "H": a(gr["H"]), "dz_frac": a(gr["dzf"]), "mask_t": a(gr["mask"])},
                         {"rho": (nz, ny, nx), "drho_dT": (nz, ny, nx), "drho_dS": (nz, ny, nx), "phi_p": (nz, ny, nx)},
                         {"nz": nz, "ny": ny, "nx": nx, "rho0": RHO0, "grav": GRAV})
    acc = _step(gr, e["phi_p"].get())
    rms = float(np.sqrt(np.mean(acc["u_out"][:, gr["mask_u"] > 0] ** 2)))
    worst = max(float(np.abs(acc["u_out"]).max()), float(np.abs(acc["v_out"]).max()))
    # the old correction: rms 3.3e-7, worst 3.2e-6 m/s2; now 1.5e-8 and 1.6e-7
    assert rms < 4.0e-8 and worst < 5.0e-7, (rms, worst)


def test_the_5_degree_test_grid_keeps_its_currents_at_its_steep_coastal_steps():
    """The 5 degree test grid steps from 4,000 m to 600 m at its coasts (far steeper than rx0 0.2),
    so the faces' deep levels lie far below the shallow columns' last centres. Carried there by the
    end quadratic, a cubic reconstruction drove a 27 m/s current within two days. Below the
    shallower column's last centre the horizontal density difference there is now held: 3.9 m/s
    (the old correction 2.6)."""
    pytest.importorskip("cupy")
    from gpuwm_ocean.model import CoupledOceanIce, budgets
    m = CoupledOceanIce.idealized("idealized-5deg")
    end, _ = m.run(m.initial_state(), 96)
    b = budgets(m, end)
    assert b["finite"] and b["max_speed_m_s"] < 5.0, b["max_speed_m_s"]
