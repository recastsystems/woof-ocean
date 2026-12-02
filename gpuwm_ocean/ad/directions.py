# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""Perturbation directions, response weights and the switch counts of the Taylor tests.

Everything here is NumPy on host arrays (``CoupledOceanIce.to_host`` layout) so the
finite-difference worker, which never imports ``gpuwm.ad``, uses the very same numbers.
"""
from __future__ import annotations

import numpy as np

#: size of a unit perturbation of each field (eps = 1)
SCALE = {
    ("ocean", "T"): 0.1, ("ocean", "S"): 0.05, ("ocean", "u"): 0.01, ("ocean", "v"): 0.01,
    ("ocean", "eta"): 0.01, ("ocean", "ubt"): 0.005, ("ocean", "vbt"): 0.005,
    ("ice", "ice_conc"): 0.01, ("ice", "ice_vol"): 0.02, ("ice", "snow_vol"): 0.005,
    ("ice", "tsfc"): 0.2, ("ice", "T_ice"): 0.2, ("ice", "u_ice"): 0.01, ("ice", "v_ice"): 0.01,
    ("ice", "sig11"): None, ("ice", "sig22"): None, ("ice", "sig12"): None,
    ("air", "T_atm"): 0.2, ("air", "q_atm"): 1e-4, ("air", "u_atm"): 0.2, ("air", "v_atm"): 0.2,
    ("air", "p_atm"): 20.0, ("air", "swdn_atm"): 5.0, ("air", "lwdn_atm"): 5.0, ("air", "precip_atm"): 1e-6,
    ("q_frazil", "q_frazil"): 0.1,
}
#: hbl is diagnosed each step: its input is never read, so its gradient is zero by design
HELD = {("ocean", "hbl")}
GROUPS = {
    "ocean": [k for k in SCALE if k[0] == "ocean"],
    "ice": [k for k in SCALE if k[0] in ("ice", "q_frazil")],
    "air": [k for k in SCALE if k[0] == "air"],
}
GROUPS["all"] = GROUPS["ocean"] + GROUPS["ice"] + GROUPS["air"]
#: Taylor sizes fixed before any run: 1 down to 1e-7 in half decades (15 sizes, 7 decades)
SIZES = tuple(10.0 ** (-k / 2.0) for k in range(0, 15))
QUICK_SIZES = tuple(10.0 ** (-k) for k in range(0, 9))
#: the size at which the finite-difference process measures the forward's own floor of J: it also
#: runs +-FLOOR_SIZE and +-2 FLOOR_SIZE along each direction; J(2h) - 2 J(h) + J(0) has no linear
#: term, and at this size no second-order one that a gate direction carries, so what is left is the
#: run-to-run rounding difference that any change of the input bits makes (gates.measured_floor)
FLOOR_SIZE = 1e-9


def get(state, g, k):
    return state["q_frazil"] if g == "q_frazil" else state[g][k]


def zeros_like_state(state):
    out = {"ocean": {}, "ice": {}, "air": {}}
    for g in ("ocean", "ice", "air"):
        for k, v in state[g].items():
            out[g][k] = np.zeros_like(v)
    out["q_frazil"] = np.zeros_like(state["q_frazil"])
    return out


def _put(state, g, k, a):
    if g == "q_frazil":
        state["q_frazil"] = a
    else:
        state[g][k] = a


#: amounts the forward clamps at zero on input (``fmax(0, x)`` in the sea-ice thermodynamics,
#: the EVP and the frazil merge). A negative amount is outside the model's domain and the clamp
#: is a kink at zero, so a direction moves them only where they are positive. A real case has
#: many exact zeros: no sunlight in the polar night, no precipitation in dry cells.
AMOUNTS = {("air", "swdn_atm"), ("air", "lwdn_atm"), ("air", "precip_atm"), ("air", "q_atm"),
           ("ice", "ice_vol"), ("ice", "snow_vol"), ("q_frazil", "q_frazil")}


def _support(host_state, mask_t, g, k, *, amounts: bool = True):
    """Where a field may be perturbed: wet ocean cells, ice where there is ice, and the clamped
    amounts (``AMOUNTS``) only where they are positive."""
    a = get(host_state, g, k)
    pos = (a > 0.0) if (amounts and (g, k) in AMOUNTS) else True
    if g == "air":
        return np.ones_like(a, dtype=bool) & pos
    m = np.broadcast_to(mask_t > 0.5, a.shape[-2:])
    if g == "ocean":
        return np.broadcast_to(m, a.shape)
    if g == "q_frazil":
        return m & pos
    conc = host_state["ice"]["ice_conc"]
    return np.broadcast_to(m & (conc > 0.05), a.shape) & pos


def direction(host_state, mask_t, keys, kind: str, seed: int = 0):
    """A state-shaped direction over the fields ``keys``; ``kind`` "random" (white noise) or
    "smooth" (a large-scale pattern of a few waves)."""
    rng = np.random.default_rng(seed)
    d = zeros_like_state(host_state)
    for g, k in keys:
        a = get(host_state, g, k)
        sup = _support(host_state, mask_t, g, k)
        s = SCALE[(g, k)]
        if s is None:   # stresses: 1 % of their rms where there is ice
            r = a[sup]
            s = 0.01 * float(np.sqrt(np.mean(r ** 2))) if r.size and np.any(r) else 0.0
        if kind == "random":
            x = rng.standard_normal(a.shape)
        else:
            idx = np.indices(a.shape)
            ph = rng.uniform(0, 2 * np.pi, size=3)
            x = (np.sin(2 * np.pi * idx[-1] / max(a.shape[-1], 1) * 2 + ph[0])
                 * np.cos(2 * np.pi * idx[-2 if a.ndim > 1 else -1] / max(a.shape[-2 if a.ndim > 1 else -1], 1) * 1.5 + ph[1]))
            if a.ndim == 3:
                x = x * (1.0 + 0.5 * np.cos(np.pi * idx[0] / max(a.shape[0], 1) + ph[2]))
        v = np.where(sup, x * s, 0.0)
        if (g, k) in AMOUNTS or (g, k) == ("ice", "ice_conc"):
            # no tested size (at most 1) may carry an amount across its clamp: |d| <= a / 2
            # (and <= (1 - a) / 2 for the concentration, clamped at 1). A frazil flux of 1e-7
            # W/m2 moved by 0.1 W/m2 would otherwise test fmax(0, q) and not the derivative.
            room = 0.5 * np.minimum(a, 1.0 - a) if (g, k) == ("ice", "ice_conc") else 0.5 * a
            v = np.sign(v) * np.minimum(np.abs(v), np.maximum(room, 0.0))
        _put(d, g, k, v)
    return d


def weights(host_state, mask_t, seed: int = 1):
    """Fixed random response weights over every prognostic field, each scaled by 1/scale so
    no field dominates J by its units."""
    rng = np.random.default_rng(seed)
    w = zeros_like_state(host_state)
    for (g, k), s in SCALE.items():
        a = get(host_state, g, k)
        if s is None:
            r = a[np.abs(a) > 0]
            s = float(np.sqrt(np.mean(r ** 2))) if r.size else 1.0
        sup = (_support(host_state, mask_t, g, k, amounts=False) if g != "q_frazil"
               else np.broadcast_to(mask_t > 0.5, a.shape))
        _put(w, g, k, np.where(sup, rng.standard_normal(a.shape) / s, 0.0) / max(a.size, 1) ** 0.5)
    w["ocean"]["hbl"] = np.zeros_like(host_state["ocean"]["hbl"])
    return w


def norm_weights(host_state, mask_t):
    """Positive diagonal weights 1/scale^2 on every prognostic field where it is defined (the
    norm of the sum-of-squares dot test); zero for hbl, which is never read."""
    w = zeros_like_state(host_state)
    for (g, k), s in SCALE.items():
        a = get(host_state, g, k)
        if s is None:
            r = a[np.abs(a) > 0]
            s = float(np.sqrt(np.mean(r ** 2))) if r.size else 1.0
        sup = (_support(host_state, mask_t, g, k, amounts=False) if g != "q_frazil"
               else np.broadcast_to(mask_t > 0.5, a.shape))
        _put(w, g, k, np.where(sup, 1.0 / (s * s), 0.0))
    w["ocean"]["hbl"] = np.zeros_like(host_state["ocean"]["hbl"])
    return w


def mul(a, b):
    """Element-wise product of two states."""
    out = zeros_like_state(a)
    for g in ("ocean", "ice", "air"):
        for k in a[g]:
            out[g][k] = a[g][k] * b[g][k]
    out["q_frazil"] = a["q_frazil"] * b["q_frazil"]
    return out


def abs_dot(a, b) -> float:
    """sum |a * b|: the magnitude of the terms of dot(a, b)."""
    s = 0.0
    for g in ("ocean", "ice", "air"):
        for k in a[g]:
            s += float(np.sum(np.abs(a[g][k] * b[g][k])))
    return s + float(np.sum(np.abs(a["q_frazil"] * b["q_frazil"])))


def axpy(state, d, eps):
    out = zeros_like_state(state)
    for g in ("ocean", "ice", "air"):
        for k in state[g]:
            out[g][k] = state[g][k] + eps * d[g][k]
    out["q_frazil"] = state["q_frazil"] + eps * d["q_frazil"]
    return out


def dot(a, b) -> float:
    s = 0.0
    for g in ("ocean", "ice", "air"):
        for k in a[g]:
            s += float(np.sum(a[g][k] * b[g][k]))
    return s + float(np.sum(a["q_frazil"] * b["q_frazil"]))


def weighted_terms(state, w):
    parts = []
    for g in ("ocean", "ice", "air"):
        for k in state[g]:
            parts.append((state[g][k] * w[g][k]).ravel())
    parts.append((state["q_frazil"] * w["q_frazil"]).ravel())
    return np.concatenate(parts)


def kpp_level(state, grid):
    """Index of the level holding the boundary-layer base in each wet column."""
    H = grid["H"]
    zf = np.concatenate([[0.0], np.cumsum(grid["dz_frac"])])
    edges = zf[:, None, None] * H[None]
    return np.sum(state["ocean"]["hbl"][None] > edges, axis=0)


def switch_counts(base, other, grid):
    """Discrete switches between two end states: KPP boundary-layer levels and frazil on/off."""
    wet = grid["mask_t"] > 0.5
    lev = int(np.count_nonzero((kpp_level(base, grid) != kpp_level(other, grid)) & wet))
    frz = int(np.count_nonzero(((base["q_frazil"] > 0) != (other["q_frazil"] > 0)) & wet))
    return {"kpp_level_changes": lev, "frazil_on_off": frz}


def switch_counts_both(base, plus, minus, grid):
    """The switches of one finite-difference size, counted on both sides: the end states of
    base + e d and base - e d each against the base's. The totals are the two sides' sums, so a
    size counts as switched when either side switched (a switch on the - side alone moves the
    central difference as much as one on the + side); each side's counts are kept beside them."""
    p, m = switch_counts(base, plus, grid), switch_counts(base, minus, grid)
    return {"kpp_level_changes": p["kpp_level_changes"] + m["kpp_level_changes"],
            "frazil_on_off": p["frazil_on_off"] + m["frazil_on_off"], "plus": p, "minus": m}
