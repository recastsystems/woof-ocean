# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
import numpy as np

from gpuwm_ocean import grid as G
from gpuwm_ocean.ad import directions as D


def _state():
    g = G.idealized(18, 36, 4)
    oc = G.idealized_ocean_state(g)
    ice = G.idealized_ice_state(g)
    air = {k: np.full(162, 1.0) for k in ("T_atm", "q_atm", "u_atm", "v_atm", "p_atm", "swdn_atm",
                                           "lwdn_atm", "precip_atm")}
    qf = np.zeros((18, 36))
    qf[5, 5] = 2.0
    return g, {"ocean": oc, "ice": ice, "air": air, "q_frazil": qf}


def test_directions_respect_their_support():
    g, s = _state()
    wet = g["mask_t"] > 0.5
    d = D.direction(s, g["mask_t"], D.GROUPS["all"], "random", seed=3)
    assert (d["ocean"]["T"][:, ~wet] == 0).all()
    assert np.count_nonzero(d["q_frazil"]) == 1 and d["q_frazil"][5, 5] != 0    # only where positive
    assert (d["ice"]["ice_conc"][s["ice"]["ice_conc"] <= 0.05] == 0).all()
    assert (d["ocean"]["hbl"] == 0).all()
    sm = D.direction(s, g["mask_t"], [("ocean", "T")], "smooth", seed=3)
    assert np.count_nonzero(sm["ocean"]["T"]) > 0 and np.count_nonzero(sm["ice"]["ice_vol"]) == 0


def test_clamped_amounts_move_only_where_positive():
    # the polar night has exactly zero shortwave; fmax(0, sw) in the ice thermodynamics is a
    # kink there, so a negative perturbation would test the clamp and not the derivative
    g, s = _state()
    s["air"]["swdn_atm"][:40] = 0.0
    s["air"]["precip_atm"][100:] = 0.0
    d = D.direction(s, g["mask_t"], D.GROUPS["air"], "random", seed=5)
    assert (d["air"]["swdn_atm"][:40] == 0).all() and np.count_nonzero(d["air"]["swdn_atm"][40:]) == 122
    assert (d["air"]["precip_atm"][100:] == 0).all()
    assert np.count_nonzero(d["air"]["T_atm"]) == 162
    w = D.weights(s, g["mask_t"])
    assert np.count_nonzero(w["air"]["swdn_atm"]) == 162      # the response weights are not restricted


def test_no_size_carries_an_amount_across_its_clamp():
    g, s = _state()
    s["q_frazil"][5, 5] = 1e-7                                 # a tiny frazil flux
    s["air"]["precip_atm"][:] = 1e-9
    for kind in ("random", "smooth"):
        d = D.direction(s, g["mask_t"], D.GROUPS["all"], kind, seed=11)
        for e in (1.0, -1.0):
            x = D.axpy(s, d, e)
            assert (x["q_frazil"][5, 5] > 0) and (x["air"]["precip_atm"] > 0).all()
            conc = x["ice"]["ice_conc"][s["ice"]["ice_conc"] > 0.05]
            assert ((conc > 0) & (conc < 1)).all()


def test_norm_weights_are_positive_where_defined():
    g, s = _state()
    nw = D.norm_weights(s, g["mask_t"])
    wet = g["mask_t"] > 0.5
    assert (nw["ocean"]["T"][:, wet] == 1.0 / 0.1 ** 2).all() and (nw["ocean"]["T"][:, ~wet] == 0).all()
    assert (nw["ocean"]["hbl"] == 0).all()
    assert all((v >= 0).all() for v in nw["air"].values())
    sq = D.dot(D.mul(s, nw), s)
    assert sq > 0 and np.isclose(sq, D.abs_dot(s, D.mul(s, nw)))


def test_sizes_are_fixed_and_span_enough():
    assert len(D.SIZES) >= 8 and np.log10(D.SIZES[0] / D.SIZES[-1]) >= 4
    assert len(D.QUICK_SIZES) >= 8 and np.log10(D.QUICK_SIZES[0] / D.QUICK_SIZES[-1]) >= 4


def test_weights_give_hbl_no_weight():
    g, s = _state()
    w = D.weights(s, g["mask_t"])
    assert (w["ocean"]["hbl"] == 0).all()
    assert np.count_nonzero(w["air"]["T_atm"]) == 162
