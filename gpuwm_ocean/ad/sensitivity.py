# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""Gradient of a scalar response of the end state with respect to the starting state.

Responses (area-weighted means over a latitude-longitude box at the end of the window):
``sst`` (top-level ocean temperature), ``sss``, ``ice_conc``, ``air_T`` (slab air
temperature, mean over the mesh cells in the box), ``ocean_heat`` (heat content of the box,
J). The gradient is returned for every field of the starting state; maps show it for the
field named by ``wrt``.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np

from .spec import build_model

RESPONSES = ("sst", "sss", "ice_conc", "air_T", "ocean_heat")
#: sizes of the map's finite-difference check, in units of the field's scale (directions.SCALE)
CHECK_SIZES = (1e-2, 1e-3, 1e-4, 1e-5)
#: a checked value of an approximate map (``--mixing held`` / ``--frazil held``) holds when the
#: central difference is within this of the adjoint value at two consecutive clean sizes above the
#: float64 floor: the held map misses the forecast by about 3.5 % by design
CHECK_TOLERANCE = 0.05


def exact_tolerance() -> float:
    """The band of an exact map's check: the release gate's own first-order band
    (``gpuwm.ad.gates.FIRST_ORDER_BAND``, 2 %), so a kernel adjoint wrong by 5 % is refuted."""
    from gpuwm.ad import gates as GA
    return float(GA.FIRST_ORDER_BAND)
#: a response change below this fraction of max(|J|, 1) is too near float64 rounding (about
#: 2e-16 of J) to judge; the change is summed from difference fields, so it does not cancel
CHECK_FLOOR = 1e-13
#: the longest window whose maps have held the check in the recorded runs (docs/adjoint.md)
CHECKED_WINDOW_STEPS = 6
#: a value outside the response box is checked when it reaches this fraction of the map's
#: largest value: large enough to be seen on the map. (A wrong value there need not be among
#: the map's largest: over 48 steps one column outside the box has held -0.007 against a
#: largest value of 0.025 in the box, with finite differences of +7e-6.)
OUTSIDE_VISIBLE = 0.01
#: the unit of each mapped field, for the plain-words size below which the map holds
#: the longest map title (characters) this module hands the renderer. The renderer cuts a title at
#: 1,480 px of its 1,600 px map: after its "gpuwm-ocean | " prefix 147 digits fit (measured; prose is
#: narrower), and ``plots.gradient_map`` adds " (largest magnitude -0.000983)", at most 30 more
TITLE_CHARS = 117
UNITS = {"ocean/T": " K", "ocean/S": " psu", "ocean/u": " m/s", "ocean/v": " m/s", "air/T_atm": " K",
         "ice/ice_conc": "", "ice/ice_vol": " m3/m2"}


def judge_check(ad: float, fd: dict, floor: float, switches: dict | None = None,
                tolerance: float = CHECK_TOLERANCE) -> dict:
    """Judge one checked value: ``ad`` the adjoint's predicted change per unit size, ``fd`` the
    central difference per unit size at each size, ``floor`` the smallest predicted change of
    the response that float64 can resolve, ``switches`` the counted switches at each size (KPP
    level changes and frazil on or off, both sides: ``directions.switch_counts_both``). A size
    that crossed a counted switch is not judged; the value holds when two consecutive clean sizes
    are within the band. When every size above the floor crossed a switch the value is "not
    judgeable": the forecast switches at every size tried, so the check can neither confirm nor
    refute it."""
    rows = []
    for e in sorted(fd, reverse=True):
        sw = int((switches or {}).get(e, 0))
        above = abs(ad) * e * 2.0 > floor or abs(fd[e]) * e * 2.0 > floor
        judged = above and sw == 0
        rel = abs(fd[e] - ad) / abs(ad) if ad != 0.0 else (0.0 if fd[e] == 0.0 else float("inf"))
        rows.append({"size": e, "fd": fd[e], "relative_difference": rel, "switches": sw, "judged": judged,
                     "within": judged and rel <= tolerance})
    if not any(r["judged"] for r in rows):
        if any(r["switches"] for r in rows):
            return {"outcome": "not judgeable", "holds": False, "sizes": rows,
                    "reason": "every size above the float64 floor crossed a counted switch"}
        return {"outcome": "below float64 floor", "holds": True, "sizes": rows}
    run = best = 0
    for r in rows:
        run = run + 1 if r["within"] else 0
        best = max(best, run)
    ok = best >= 2
    return {"outcome": "holds" if ok else "fails", "holds": ok, "sizes": rows,
            "linear_below": linear_below(rows)}


def linear_below(rows) -> float | None:
    """The largest checked size at and below which every size is clean (no counted switch) and within
    the band, with at least two such sizes: below it the linear map describes the forecast's change
    for this direction; above it the forecast itself switches or bends. None when there is no such run."""
    best = None
    n = 0
    for r in sorted(rows, key=lambda r: r["size"]):
        if r["within"]:
            n += 1
            if n >= 2:
                best = r["size"]
        else:
            break
    return best


#: sizes below the fixed ones, tried in this order for a value the fixed sizes do not hold. They are admitted by
#: the change each makes in J (``gates.resolves``), NOT by the release gate's Taylor remainder rule
#: (``gates.extension_kept``): a first-order check needs a resolvable change, and the remainder of a right
#: gradient is the tiny second-order term, which that rule would refuse. Do not unify the two.
CHECK_EXTENSION_SIZES = (1e-6, 1e-7, 1e-8, 1e-9)


def judge_extended(ad: float, fd: dict, dj_plus: dict, floor: float, extend=None, switches: dict | None = None,
                   tolerance: float = CHECK_TOLERANCE) -> dict:
    """:func:`judge_check` on the fixed sizes; a value they hold keeps that verdict. When they do not,
    the check goes below them (docs/adjoint.md, the sensitivity door): it is run again at
    :data:`CHECK_EXTENSION_SIZES` (``extend(sizes)`` returns ``{"fd": {e: central per unit size},
    "dj_plus": {e: J(x + e d) - J(x)}, "switches": {e: n}}``), and each of those sizes joins, in order,
    while the change it makes in J, by the adjoint or by the finite difference, stays above
    ``gates.RESOLVE_FACTOR`` x ``floor`` (``gates.resolves``, the criterion of ``gates.below_floor``:
    a size whose change is that far above the floor can judge the band). All the sizes are judged by
    the same :func:`judge_check`. A value no smaller size can resolve is "not judgeable".
    ``dj_plus``: J(x + e d) - J(x) at each fixed size; the one-sided remainders are recorded."""
    from .gates import RESOLVE_FACTOR, resolves
    j = judge_check(ad, fd, floor, switches, tolerance)
    if j["holds"] or extend is None or j["outcome"] == "below float64 floor":
        return j
    line = RESOLVE_FACTOR * floor
    info = {"outcome_on_the_fixed_sizes": j["outcome"], "fixed_sizes": j["sizes"],
            "tried": list(CHECK_EXTENSION_SIZES), "resolve_line": line,
            "remainders_fixed": {str(e): abs(dj_plus[e] - e * ad) for e in fd if e in dj_plus}}
    ext = extend(CHECK_EXTENSION_SIZES)
    kept = []
    for e in CHECK_EXTENSION_SIZES:
        if not resolves(e, ad, ext["fd"][e], floor):
            break
        kept.append(e)
    info["remainders_extension"] = {str(e): abs(ext["dj_plus"][e] - e * ad) for e in CHECK_EXTENSION_SIZES}
    if not kept:
        return {"outcome": "not judgeable", "holds": False, "sizes": j["sizes"], "linear_below": None,
                "reason": "the fixed sizes do not hold it and no smaller size changes J above the floor line",
                "ladder_extension": {**info, "kept": []}}
    sw2 = {**(switches or {}), **{e: ext.get("switches", {}).get(e, 0) for e in kept}}
    j2 = judge_check(ad, {**fd, **{e: ext["fd"][e] for e in kept}}, floor, sw2, tolerance)
    j2["ladder_extension"] = {**info, "kept": kept}
    return j2


def cells_to_check(col: np.ndarray, n_cells: int, outside=None) -> list[tuple[tuple, bool]]:
    """The cells of a map whose values are checked one by one: the ``n_cells`` largest, and the
    ``n_cells`` largest outside the response box (``outside``: a mask shaped like ``col``)
    among those that reach ``OUTSIDE_VISIBLE`` of the map's largest value. Each entry is
    ``(cell, is_outside)``; zero values are left out."""
    mag = np.abs(col)
    picked: list[tuple[tuple, bool]] = []
    for flat in np.argsort(mag, axis=None)[::-1][:n_cells]:
        cell = tuple(int(c) for c in np.unravel_index(int(flat), col.shape))
        if mag[cell] > 0.0:
            picked.append((cell, False))
    if outside is not None and mag.size and np.asarray(outside).shape == col.shape:
        out = np.where(np.asarray(outside, dtype=bool), mag, 0.0)
        seen = {c for c, _ in picked}
        for flat in np.argsort(out, axis=None)[::-1][:n_cells]:
            cell = tuple(int(c) for c in np.unravel_index(int(flat), col.shape))
            if out[cell] >= OUTSIDE_VISIBLE * float(mag.max()) and out[cell] > 0.0 and cell not in seen:
                picked.append((cell, True))
    return picked


def _check(model, start, steps, seed, grad, wrt, n_cells, log, outside=None):
    """Central finite differences of the forward model against the adjoint: for the ``n_cells``
    largest values of the map, for the largest visible values outside the response box
    (:func:`cells_to_check`), and along the mapped field's whole gradient."""
    import cupy as cp
    from . import directions as D
    gname, key = wrt.split("/")
    host0 = model.to_host(start)
    a0 = D.get(host0, gname, key)
    g = grad["q_frazil"] if gname == "q_frazil" else grad[gname][key]
    scale = D.SCALE.get((gname, key))
    if scale is None:
        nz = a0[np.abs(a0) > 0]
        scale = 0.01 * float(np.sqrt(np.mean(nz ** 2))) if nz.size else 1.0

    end0, _ = model.run(model.from_host(host0), steps)
    end0_host = model.to_host(end0)

    def response_change(dirn, e, plus=None, switched=None):
        """the central difference per unit size; ``plus`` (a dict) also gets J(x + e d) - J(x), and
        ``switched`` the counted switches of both end states against the base (switch_counts_both)"""
        ends = []
        for sgn in (1.0, -1.0):
            h = {k: ({kk: vv.copy() for kk, vv in v.items()} if isinstance(v, dict) else v.copy())
                 for k, v in host0.items()}
            D._put(h, gname, key, D.get(h, gname, key) + sgn * e * dirn)
            end, _ = model.run(model.from_host(h), steps)
            ends.append(end)
        dj = djp = 0.0
        for gg in ("ocean", "ice", "air"):
            for kk, w in seed[gg].items():
                dj += float(cp.sum(w * (ends[0][gg][kk] - ends[1][gg][kk])))
                djp += float(cp.sum(w * (ends[0][gg][kk] - end0[gg][kk])))
        if plus is not None:
            plus[e] = djp
        if switched is not None:
            s = D.switch_counts_both(end0_host, model.to_host(ends[0]), model.to_host(ends[1]), model.grid)
            switched[e] = s["kpp_level_changes"] + s["frazil_on_off"]
        return dj / (2.0 * e)

    def item(what, dirn, ad):
        dj_plus, sw = {}, {}
        fd = {e: response_change(dirn, e, dj_plus, sw) for e in CHECK_SIZES}

        def extend(sizes):
            more, sw2 = {}, {}
            return {"fd": {e: response_change(dirn, e, more, sw2) for e in sizes}, "dj_plus": more, "switches": sw2}

        return {"what": what, "ad": ad, "fd": fd, "dj_plus": dj_plus, "switches": sw, "extend": extend}

    items = []
    col = g.sum(axis=0) if g.ndim == 3 else g
    for cell, is_outside in cells_to_check(col, n_cells, outside):
        dirn = np.zeros_like(a0)
        if g.ndim == 3:
            dirn[(slice(None),) + cell] = scale
        else:
            dirn[cell] = scale
        if (gname, key) in D.AMOUNTS:
            dirn = np.minimum(dirn, 0.5 * np.maximum(a0, 0.0) / max(CHECK_SIZES))
        ad = float(np.sum(g * dirn))
        items.append(item(f"cell {[int(c) for c in cell]}" + (" (outside the response box)" if is_outside else ""),
                          dirn, ad))
    gmax = float(np.max(np.abs(g)))
    if gmax > 0.0:
        dirn = g / gmax * scale
        if (gname, key) in D.AMOUNTS:
            dirn = np.sign(dirn) * np.minimum(np.abs(dirn), 0.5 * np.maximum(a0, 0.0) / max(CHECK_SIZES))
        items.append(item("along the gradient", dirn, float(np.sum(g * dirn))))
    return items, scale


def check_map(model, start, steps, seed, grad, wrt, J, *, n_cells: int = 3, log=print, outside=None,
              tolerance: float | None = None) -> dict:
    """The finite-difference check of a sensitivity map (see :func:`judge_check`).
    ``outside``: the cells of the map that lie outside the response box, when it has one."""
    items, scale = _check(model, start, steps, seed, grad, wrt, n_cells, log, outside)
    floor = CHECK_FLOOR * max(abs(J), 1.0)
    tolerance = exact_tolerance() if tolerance is None else tolerance
    out = []
    for it in items:
        j = judge_extended(it["ad"], it["fd"], it["dj_plus"], floor, extend=it["extend"], switches=it["switches"],
                           tolerance=tolerance)
        out.append({"what": it["what"], "adjoint": it["ad"], **j})
    judged = [o for o in out if o["outcome"] != "below float64 floor"]
    if any(o["outcome"] == "fails" for o in out):
        outcome = "refuted"
    elif any(o["outcome"] == "not judgeable" for o in out):
        outcome = "not judgeable"
    elif judged:
        outcome = "confirmed"
    else:
        outcome = "not judged"
    sizes = sorted({s["size"] for o in out for s in o["sizes"]}, reverse=True)
    # the perturbation below which the linear map holds: the smallest of the checked values' own
    # sizes (in units of the field's scale, and in the field's unit), when every judged value has one
    lb = [o.get("linear_below") for o in out if o["outcome"] != "below float64 floor"]
    below = min(lb) if lb and all(x is not None for x in lb) else None
    return {"field": wrt, "unit_size": scale, "sizes_in_units": list(CHECK_SIZES), "sizes_judged_in_units": sizes,
            "tolerance": tolerance, "floor": floor, "items": out, "outcome": outcome,
            "linear_below_in_units": below, "linear_below": below * scale if below is not None else None}


def linear_words(check: dict, unit: str = "") -> str:
    """The check's answer in plain words: the perturbation size below which the linear map holds, and
    the range of sizes judged."""
    s = check.get("sizes_judged_in_units") or check["sizes_in_units"]
    lo, hi = min(s) * check["unit_size"], max(s) * check["unit_size"]
    judged = f"judged at perturbations of {lo:.0e} to {hi:.0e}{unit}"
    if check.get("linear_below") is None:
        return f"no perturbation size was found below which the linear map holds for every checked value ({judged})"
    return (f"linear within {check['tolerance']:.0%} for perturbations up to {check['linear_below']:.0e}{unit} "
            f"({judged}); above that the forecast itself switches")


def sizes_label(check: dict, unit: str = "") -> str:
    """The check's band and the size below which the map holds, short enough to stay inside the map's title
    (the range of sizes judged is in sensitivity.json and the printed line)."""
    lab = f"within {check['tolerance']:.0%}"
    if check.get("linear_below") is not None:
        lab += f"; linear up to {check['linear_below']:.0e}{unit}"
    return lab


def map_title(response: str, hours: float, wrt: str, column: bool, lin: dict, check: dict,
              unit: str = "") -> str:
    """The map's title: what the map is, whether it is approximate, and the check's band and the size below
    which it holds, in at most TITLE_CHARS characters so the renderer never cuts it. The band and the size
    always stay; the description shortens first (the full wording is in sensitivity.json)."""
    held = [k for k in ("mixing", "frazil") if lin.get(k) == "held"]
    tail = f" ({sizes_label(check, unit)})"
    full = f"d(mean {response} in the box after {hours:g} h) / d(initial {wrt})"
    short = f"d(mean {response} after {hours:g} h)/d(initial {wrt})"
    col = ", column sum" if column else ""
    which = f" [approximate: {' and '.join(held)} held]" if held else ""
    approx = " [approximate]" if held else ""
    for head in (full + col + which, short + col + which, short + col + approx, short + approx):
        if len(head + tail) <= TITLE_CHARS:
            return head + tail
    return short + approx + tail


def _inbox(model, region) -> np.ndarray:
    """The ocean-grid cells whose centres lie in the response box."""
    la0, la1, lo0, lo1 = region
    g = model.grid
    LAT, LON = np.meshgrid(g["lat_t"], g["lon_t"], indexing="ij")
    return (LAT >= la0) & (LAT <= la1) & (np.mod(LON - lo0, 360.0) <= np.mod(lo1 - lo0, 360.0))


def _seed(model, end, response, region):
    cp = model.cp
    la0, la1, lo0, lo1 = region
    g = model.grid
    inbox = _inbox(model, region)
    seed = {"ocean": {}, "ice": {}, "air": {}}
    if response == "air_T":
        lat, lon = np.rad2deg(model.mesh["lat"]), np.rad2deg(model.mesh["lon"])
        cells = (lat >= la0) & (lat <= la1) & (np.mod(lon - lo0, 360.0) <= np.mod(lo1 - lo0, 360.0))
        if not cells.any():
            raise SystemExit("no air-slab cell centre in the response box")
        w = np.where(cells, model.mesh["area"], 0.0)
        seed["air"]["T_atm"] = cp.asarray(w / w.sum())
        return seed, int(cells.sum())
    a = np.where(inbox & (g["mask_t"] > 0.5), g["area_t"], 0.0)
    if not a.any():
        raise SystemExit("no wet ocean cell in the response box")
    if response == "ocean_heat":
        from ..grid import CP0, RHO0
        dz = g["H"][None] * g["dz_frac"][:, None, None]
        seed["ocean"]["T"] = cp.asarray(RHO0 * CP0 * dz * a[None])
        return seed, int((a > 0).sum())
    w = a / a.sum()
    if response in ("sst", "sss"):
        full = np.zeros((model.nz, model.ny, model.nx))
        full[0] = w
        seed["ocean"]["T" if response == "sst" else "S"] = cp.asarray(full)
    elif response == "ice_conc":
        seed["ice"]["ice_conc"] = cp.asarray(w)
    else:
        raise SystemExit(f"response must be one of {RESPONSES}")
    return seed, int((a > 0).sum())


def sensitivity(spec: dict, *, steps: int, response: str = "sst", region=(35.0, 60.0, 300.0, 350.0),
                wrt: str = "ocean/T", spinup_steps: int = 0, out_dir=None, scatter: str = "atomic",
                maps: bool = True, check_cells: int = 3, mixing: str = "exact", frazil: str = "exact",
                slots: int | None = None, log=print) -> dict:
    """The gradient, and its check: central finite differences of the forward model at the
    ``check_cells`` largest values of the map, at the largest values outside the response box
    that can be seen on the map, and along the whole gradient of ``wrt``. The
    report's ``check.outcome`` is "confirmed", "refuted" or "not judged" (every change under
    the float64 floor). A refuted map is not drawn: the gradient there does not describe the
    model's response to any perturbation the check could make. ``mixing``/``frazil`` "held":
    the approximate linearizations of docs/adjoint.md (the same check judges their maps).
    ``slots``: keep at most that many states and recompute the rest (the checkpointed
    adjoint), for windows whose whole recording does not fit on the card."""
    import cupy as cp
    from ..runtime import check_mode
    if response not in RESPONSES:
        raise SystemExit(f"response must be one of {RESPONSES}")
    lin = {"mixing": check_mode("mixing", mixing), "frazil": check_mode("frazil", frazil)}
    approx = "held" in lin.values()
    if steps > CHECKED_WINDOW_STEPS and not approx:
        log(f"sensitivity: {steps} steps is longer than the {CHECKED_WINDOW_STEPS}-step windows whose maps "
            "have held the finite-difference check; over longer windows the tangent-linear model grows "
            "much faster than the model's own response (docs/adjoint.md), and the check below decides")
    model = build_model(spec, fast=False, air="standin")   # the forward the derivatives are of
    out = Path(out_dir or ".")
    out.mkdir(parents=True, exist_ok=True)
    s = model.initial_state()
    if spinup_steps:
        s, _ = model.run(s, spinup_steps)
    t0 = time.perf_counter()
    end, rec = model.run(s, steps, record=not slots)
    cp.cuda.Device().synchronize()
    t_fwd = time.perf_counter() - t0
    seed, ncell = _seed(model, end, response, region)

    def adjoint():
        if slots:
            g, _stats = model.adjoint_checkpointed(s, steps, lambda s1: seed, slots=slots, scatter=scatter, **lin)
            return g
        return model.adjoint(rec, s, end, seed, scatter=scatter, **lin)
    J = 0.0
    for gname in ("ocean", "ice", "air"):
        for k, w in seed[gname].items():
            J += float(cp.sum(w * end[gname][k]))
    t0 = time.perf_counter()
    grad = adjoint()
    cp.cuda.Device().synchronize()
    t_ad = time.perf_counter() - t0
    host = model.to_host(grad)
    np.savez(out / "gradient.npz", **{f"{g}/{k}": v for g in ("ocean", "ice", "air") for k, v in host[g].items()},
             q_frazil=host["q_frazil"])
    # warm timings: the first adjoint above also compiled the derivative kernels
    t0 = time.perf_counter()
    adjoint()
    cp.cuda.Device().synchronize()
    t_ad_warm = time.perf_counter() - t0
    t0 = time.perf_counter()
    model.run(s, steps)
    cp.cuda.Device().synchronize()
    t_plain = time.perf_counter() - t0
    gname, key = wrt.split("/")
    t0 = time.perf_counter()
    # a map on the ocean grid is also checked outside the response box (not the air mesh's)
    outside = None if gname == "air" else ~_inbox(model, region)
    check = check_map(model, s, steps, seed, host, wrt, J, n_cells=check_cells, log=log, outside=outside,
                      tolerance=CHECK_TOLERANCE if approx else exact_tolerance())
    t_check = time.perf_counter() - t0
    field = host["q_frazil"] if gname == "q_frazil" else host[gname][key]
    field2 = field.sum(axis=0) if field.ndim == 3 else field
    rep = {"what": "gpuwm-ocean sensitivity", "config": model.config(), "steps": steps, "spinup_steps": spinup_steps,
           "linearization": {**lin, "approximate": approx}, "checkpoint_slots": slots,
           "response": response, "region_lat_lat_lon_lon": list(region), "cells_in_response": ncell,
           "J": J, "wrt": wrt, "forward_s": t_plain, "forward_recorded_s": t_fwd,
           "adjoint_first_s_with_compile": t_ad, "adjoint_s": t_ad_warm,
           "backward_over_forward": t_ad_warm / t_plain if t_plain > 0 else None, "scatter": scatter,
           "gradient_sum": float(field.sum()), "gradient_abs_max": float(np.max(np.abs(field))),
           "peak_tape_nodes": dict(model.rt.peak_nodes), "check": check, "check_s": t_check}
    unit = UNITS.get(wrt, "")
    rep["linear_map_holds"] = linear_words(check, unit)
    if check["outcome"] == "refuted":
        bad = [o["what"] for o in check["items"] if not o["holds"]]
        log(f"sensitivity: REFUTED. Finite differences of the forward model do not match the adjoint at "
            f"{bad} (sensitivity.json, 'check'). No map is drawn. Use a shorter window "
            f"(at most {CHECKED_WINDOW_STEPS} steps have held)"
            + (", or --mixing held (approximate)." if not approx else "."))
        maps = False
    elif check["outcome"] == "not judgeable":
        bad = [o["what"] for o in check["items"] if o["outcome"] == "not judgeable"]
        log(f"sensitivity: NOT JUDGEABLE at {bad}: "
            + "; ".join(sorted({o.get("reason", "") for o in check["items"] if o["outcome"] == "not judgeable"}))
            + " (sensitivity.json, 'check'). No map is drawn.")
        maps = False
    elif check["outcome"] == "not judged":
        log("sensitivity: the finite-difference check could not judge this map: every change it made "
            "was under the float64 floor")
    if maps and gname != "air":
        from ..plots import gradient_map, valid_time
        from ..cli import case_date
        hours = steps * model.dt / 3600.0
        ps = gradient_map(model.grid, field2, out / f"dJ_d_{gname}_{key}",
                          map_title(response, hours, wrt, field.ndim == 3, lin, check, unit),
                          region, valid=valid_time(case_date(model), spinup_steps * model.dt))
        rep["map"] = [str(p) for p in ps]
    (out / "sensitivity.json").write_text(json.dumps(rep, indent=2))
    log(json.dumps({**{k: rep[k] for k in ("J", "adjoint_s", "forward_recorded_s", "gradient_abs_max")},
                    "check": check["outcome"], "linear_below": check.get("linear_below")}))
    log(f"sensitivity: {rep['linear_map_holds']}.")
    return rep
