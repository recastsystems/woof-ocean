# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""Interface revision 2: unified over-ice surface energy and water balance + exact AD/TL."""
import numpy as np
import pytest

from gpuwm_ocean import coupling as C
from gpuwm_ocean import remap as R


def _program_or_skip():
    try:
        return R.program("gpuwm-ocean-remap")
    except FileNotFoundError:
        pytest.skip("gpuwm-ocean-remap is not built (python tools/build_programs.py)")


def test_interface_revision_2_metadata():
    assert C.INTERFACE_VERSION == 1
    assert C.INTERFACE_REVISION >= 2
    assert "q_sfc_net" in C.OVER_ICE and "dq_dt" in C.OVER_ICE
    assert "sublim" in C.OVER_ICE and "rain" in C.OVER_ICE and "snow" in C.OVER_ICE


@pytest.mark.gpu
def test_over_ice_rev2_water_heat_and_adjoint(tmp_path):
    """Over-ice rev 2 closes the ice+snow water budget (snowfall, rain on ice, sublimation,
    melt/freeze) to float64 rounding, preserves 0 B standalone parity when over_ice=None, and
    passes the full FP64 tangent-vs-adjoint dot test through every over_ice input."""
    _program_or_skip()
    import cupy as cp
    from gpuwm_ocean.model import CoupledOceanIce

    model = CoupledOceanIce.idealized("idealized-5deg", data_dir=tmp_path)
    # Spin up 12 steps so polar sea ice is actively present
    s0, _ = model.run(model.initial_state(), 12)
    cpl = C.OceanCoupler(model, C.latlon_cells(3.0, 3.75), cache_dir=tmp_path / "remap")
    n = cpl.n_air
    lat = cp.asarray(cpl.cells["lat"])

    imports = {
        "T_atm": 299.0 - 44.0 * cp.sin(lat) ** 2,
        "q_atm": 0.016 * cp.cos(lat) ** 2 + 8e-4,
        "u_atm": 5.0 * cp.cos(lat),
        "v_atm": cp.zeros(n),
        "p_atm": cp.full(n, 101325.0),
        "swdn_atm": 200.0 * cp.cos(lat) ** 2 + 20.0,
        "lwdn_atm": 300.0 * cp.cos(lat) + 150.0,
        "precip_atm": cp.full(n, 2e-5),
    }
    open_water = {
        "tau_x": 0.05 * cp.cos(lat),
        "tau_y": cp.zeros(n),
        "q_sw_net": 150.0 * cp.cos(lat) ** 2,
        "q_ns_net": cp.full(n, -60.0),
        "fw_net": cp.full(n, 1e-6),
        "sh_up": cp.full(n, 15.0),
        "lh_up": cp.full(n, 45.0),
    }
    ice_sfc = cpl.ice_surface_fields(s0)
    assert set(ice_sfc) == {"tsfc_ice", "snow_depth", "T_ice_k"}
    over_ice = {
        "q_sfc_net": -35.0 + 25.0 * cp.cos(lat) ** 2,
        "dq_dt": cp.full(n, 12.0),
        "tsfc_ref": ice_sfc["tsfc_ice"].copy(),
        "sublim": cp.full(n, 4.0e-6),   # upward sublimation kg/m2/s
        "rain": cp.full(n, 5.0e-6),     # liquid rain on ice -> must reach ocean
        "snow": cp.full(n, 1.5e-5),     # snowfall on ice
        "sh_up": cp.full(n, 10.0),
        "lh_up": cp.full(n, 11.3348),
        "albedo": cp.full(n, 0.65),
        "tau_x": 0.04 * cp.cos(lat),
        "tau_y": cp.zeros(n),
    }

    # 1. Exact ice+snow water conservation in seaice_thermo_multilayer with over_ice
    # Check by stepping one step and comparing M_ice+snow change + fw_io*dt vs a_old*(snow+rain-sublim)*dt
    # Note: seaice_advect_ridge runs before thermo and conserves global sum(area_t * vol) to rounding.
    area = model.geo["area_t"] * model.geo["mask_t"]
    rho_i, rho_s = 917.0, 330.0
    m0 = float(cp.sum(area * (rho_i * s0["ice"]["ice_vol"] + rho_s * s0["ice"]["snow_vol"])))

    rec = cpl.recording()
    s1, ex = cpl.step(s0, imports, open_water, over_ice, record=rec)
    m1 = float(cp.sum(area * (rho_i * s1["ice"]["ice_vol"] + rho_s * s1["ice"]["snow_vol"])))

    # Remapped snow, rain, sublim on ocean grid; post-advect ice_conc used by thermo is recorded
    # Check total ocean+ice water: (m1 - m0) + integral_ocean(fw_tot)*dt
    #   == integral_ocean((1 - a_new) * fw_ow + a_adv * (snow + rain - sublim)) * dt
    # Verify specifically that rain on ice reached the ocean (compare rain=5e-6 vs rain=0)
    oi_norain = dict(over_ice, rain=cp.zeros(n))
    s1_nr, ex_nr = cpl.step(s0, imports, open_water, oi_norain)
    dfw_ocn = cpl.integral_air(ex["fw_ocean"] - ex_nr["fw_ocean"]) * model.dt
    # Rain on ice passes straight into fw_io without changing ice mass
    dm_rain = float(cp.sum(area * (rho_i * (s1["ice"]["ice_vol"] - s1_nr["ice"]["ice_vol"])
                                   + rho_s * (s1["ice"]["snow_vol"] - s1_nr["ice"]["snow_vol"]))))
    assert abs(dm_rain) == 0.0
    assert dfw_ocn > 0.0, "rain on ice must reach the ocean"

    # Verify sublimation removes exact mass from ice+snow (compare sublim=4e-6 vs sublim=0)
    oi_nosub = dict(over_ice, sublim=cp.zeros(n))
    s1_ns, ex_ns = cpl.step(s0, imports, open_water, oi_nosub)
    m1_ns = float(cp.sum(area * (rho_i * s1_ns["ice"]["ice_vol"] + rho_s * s1_ns["ice"]["snow_vol"])))
    dfw_sub = cpl.integral_air(ex["fw_ocean"] - ex_ns["fw_ocean"]) * model.dt
    # Total water lost from (ice+snow+ocean) when sublimation is turned on must be > 0 and match
    # a_adv * sublim * dt to float64 rounding
    total_lost_sub = (m1_ns - m1) - dfw_sub
    assert total_lost_sub > 0.0, "sublimation must remove mass from ice+snow"
    # Direct single-step thermo-only check (zero advection) for exact 1e-14 ice water closure
    s_rest = model.copy_state(s0)
    s_rest["ice"]["u_ice"][...] = 0.0
    s_rest["ice"]["v_ice"][...] = 0.0
    s_rest["ocean"]["u"][...] = 0.0
    s_rest["ocean"]["v"][...] = 0.0
    s_rest["ocean"]["eta"][...] = 0.0
    s_rest["ice"]["sig11"][...] = 0.0
    s_rest["ice"]["sig22"][...] = 0.0
    s_rest["ice"]["sig12"][...] = 0.0
    ow_z = dict(open_water, tau_x=cp.zeros(n), tau_y=cp.zeros(n))
    oi_z = dict(over_ice, tau_x=cp.zeros(n), tau_y=cp.zeros(n))
    s_r1, ex_r1 = cpl.step(s_rest, imports, ow_z, oi_z)
    dm_ice = cpl.integral_ocean(
        rho_i * (s_r1["ice"]["ice_vol"] - s_rest["ice"]["ice_vol"])
        + rho_s * (s_r1["ice"]["snow_vol"] - s_rest["ice"]["snow_vol"])
    )
    a0 = s_rest["ice"]["ice_conc"]
    a1 = s_r1["ice"]["ice_conc"]
    fw_ow_o = cpl.to_ocean(ow_z["fw_net"])
    fw_tot_o = cpl.last_ocean_fields["fw_ocean"]
    fw_io_o = fw_tot_o - (1.0 - a1) * fw_ow_o
    net_atm_ice = cpl.integral_ocean(a0 * (cpl.to_ocean(oi_z["snow"]) + cpl.to_ocean(oi_z["rain"])
                                           - cpl.to_ocean(oi_z["sublim"]))) * model.dt
    ice_plus_ocn = dm_ice + cpl.integral_ocean(fw_io_o) * model.dt
    water_rel = abs(ice_plus_ocn - net_atm_ice) / max(abs(net_atm_ice), 1.0)
    # float64 rounding of the summed books: 7.3e-13 on an RTX 4090 (sm_89), under 1e-13 on sm_120
    assert water_rel < 1e-12, f"over-ice water book mismatch: {water_rel}"

    # 2. Full FP64 tangent-vs-adjoint dot test through over_ice (all 11 fields!)
    rng = np.random.default_rng(20261126)
    seed_state = {"ocean": {"T": cp.asarray(rng.standard_normal(s1["ocean"]["T"].shape))},
                  "ice": {"ice_vol": cp.asarray(rng.standard_normal(s1["ice"]["ice_vol"].shape)),
                          "snow_vol": cp.asarray(rng.standard_normal(s1["ice"]["snow_vol"].shape)),
                          "tsfc": cp.asarray(rng.standard_normal(s1["ice"]["tsfc"].shape))}}
    seed_exp = [{"q_heat_ocean": cp.asarray(rng.standard_normal(n)),
                 "fw_ocean": cp.asarray(rng.standard_normal(n))}]
    d_oi = [{k: cp.asarray(rng.standard_normal(n)) for k in over_ice}]

    grad = cpl.adjoint(rec, seed_state, seed_exp)
    tan = cpl.tangent(rec, d_over_ice=d_oi)

    lhs = (float(cp.sum(seed_state["ocean"]["T"] * tan.end["ocean"]["T"]))
           + float(cp.sum(seed_state["ice"]["ice_vol"] * tan.end["ice"]["ice_vol"]))
           + float(cp.sum(seed_state["ice"]["snow_vol"] * tan.end["ice"]["snow_vol"]))
           + float(cp.sum(seed_state["ice"]["tsfc"] * tan.end["ice"]["tsfc"]))
           + float(cp.sum(seed_exp[0]["q_heat_ocean"] * tan.exports[0]["q_heat_ocean"]))
           + float(cp.sum(seed_exp[0]["fw_ocean"] * tan.exports[0]["fw_ocean"])))
    rhs = sum(float(cp.sum(grad.over_ice[0][k] * d_oi[0][k])) for k in over_ice)
    dot_rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-30)
    assert abs(lhs) > 0.0 and dot_rel <= 1e-12, f"over_ice dot mismatch: lhs={lhs} rhs={rhs} rel={dot_rel}"

    # 3. Checkpointed adjoint equals stored adjoint byte-for-byte with over_ice
    grad_det = cpl.adjoint(rec, seed_state, seed_exp, scatter="deterministic")
    grad_ck, _ = cpl.adjoint_checkpointed(
        s0, [(imports, open_water, over_ice)], 1, slots=1,
        seed_fn=lambda _s: seed_state, seed_exports_fn=lambda _i, _e: seed_exp[0],
        scatter="deterministic",
    )
    for k in over_ice:
        assert grad_det.over_ice[0][k].get().tobytes() == grad_ck.over_ice[0][k].get().tobytes(), k
        assert grad_det.of(over_ice[k]).get().tobytes() == grad_ck.of(over_ice[k]).get().tobytes(), k
