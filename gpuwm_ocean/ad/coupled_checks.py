# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""Checks of the derivatives of coupled steps (:class:`gpuwm_ocean.coupling.OceanCoupler`).

:func:`coupled_check` drives a model through the coupling interface with imports made up on
the atmosphere's cells (open-water fluxes on every other step), records the run through the
public calls (``OceanCoupler.run(..., record=True)``), and reports:

- forward: a recorded run against an unrecorded one, bytes differing (state and exports);
- dot test over 1 step and over the whole window, for each linearization asked for:
  <TL d, w> against <d, AD w>, d over the starting ocean and ice and every step's imports and
  open-water fluxes, w over the end state and every step's exports; in the random-weight
  form and in the squared form (w = TL d / scale^2, every left-side term positive);
- Taylor (exact linearization, 1 step): the central difference of J = <w, F> over the tangent
  at sizes 1 to 1e-9 of the direction;
- the adjoint repeated (deterministic scatter): bytes differing; a zero seed: non-zero words
  (the dot tests use the atomic scatter, the default);
- the checkpointed adjoint through the coupler against the adjoint of the whole recorded run
  (deterministic scatter): bytes differing, start and every step's import gradients;
- import gradients by name and by the caller's own array (passed reshaped and as NumPy).

The test suite (tests/test_coupling.py) runs it on the idealized grid; the same function runs
on real cases (``GPUWM_OCEAN_TEST_CASE``).
"""
from __future__ import annotations

import time

import numpy as np

from . import directions as D

IMPORT_SCALE = {"T_atm": 0.2, "q_atm": 1e-4, "u_atm": 0.2, "v_atm": 0.2, "p_atm": 20.0, "swdn_atm": 5.0,
                "lwdn_atm": 5.0, "precip_atm": 1e-6}
OPEN_WATER_SCALE = {"tau_x": 5e-3, "tau_y": 5e-3, "q_sw_net": 5.0, "q_ns_net": 5.0, "fw_net": 1e-7,
                    "sh_up": 1.0, "lh_up": 1.0}
#: imports the forward clamps at zero: a direction never takes them past half their value
CLAMPED = ("q_atm", "swdn_atm", "lwdn_atm", "precip_atm")


def made_up_forcing(cpl, steps: int, *, open_water_every: int = 2, caller_shape=None, numpy_name=None):
    """One imports dict per step on the coupler's air cells (distinct arrays every step), and
    ``open_water`` on steps divisible by ``open_water_every``. Step 0's imports are passed in
    ``caller_shape`` if given, and ``numpy_name`` as a NumPy array, as a caller might."""
    cp = cpl.model.cp
    n = cpl.n_air
    lat, lon = cp.asarray(cpl.cells["lat"]), cp.asarray(cpl.cells["lon"])
    out = []
    for i in range(steps):
        ph = 0.3 * i
        imp = {"T_atm": 299.0 - 44.0 * cp.sin(lat) ** 2 + 2.0 * cp.cos(3 * lon + ph),
               "q_atm": 0.016 * cp.cos(lat) ** 2 + 8e-4, "u_atm": 5.0 * cp.cos(lat) + cp.sin(2 * lon + ph),
               "v_atm": 2.0 * cp.sin(lon) * cp.cos(lat), "p_atm": cp.full(n, 101325.0) + 100.0 * cp.cos(lon),
               "swdn_atm": 200.0 * cp.cos(lat) ** 2 + 20.0, "lwdn_atm": 300.0 * cp.cos(lat) + 150.0,
               "precip_atm": cp.full(n, 2e-5)}
        if i == 0 and caller_shape is not None:
            imp = {k: v.reshape(caller_shape) for k, v in imp.items()}
        if i == 0 and numpy_name is not None:
            imp[numpy_name] = cp.asnumpy(imp[numpy_name])
        ow = None
        if open_water_every and i % open_water_every == 0:
            ow = {"tau_x": 0.05 * cp.cos(lat), "tau_y": 0.01 * cp.sin(lon), "q_sw_net": 150.0 * cp.cos(lat) ** 2,
                  "q_ns_net": cp.full(n, -60.0), "fw_net": cp.full(n, 1e-6), "sh_up": cp.full(n, 15.0),
                  "lh_up": cp.full(n, 45.0)}
        out.append((imp, ow) if ow is not None else imp)
    return out


def _flat(cp, x):
    return cp.asarray(x, dtype=np.float64).reshape(-1)


def _bytes_differing(cp, a, b) -> int:
    a, b = cp.ascontiguousarray(cp.asarray(a)), cp.ascontiguousarray(cp.asarray(b))
    return int(cp.count_nonzero(a.view(cp.uint8) != b.view(cp.uint8)))


def _state_items(state):
    for g in ("ocean", "ice"):
        for k, a in state[g].items():
            yield (g, k), a
    yield ("q_frazil", "q_frazil"), state["q_frazil"]


def _grad_items(g):
    """(key, array) of a CoupledGradient: start ocean, ice, q_frazil; every step's inputs."""
    yield from ((("start",) + k, a) for k, a in _state_items(g.start))
    for i, d in enumerate(g.imports):
        for k, a in d.items():
            yield ("imports", i, k), a
    for i, d in enumerate(g.open_water):
        for k, a in d.items():
            yield ("open_water", i, k), a


def coupled_check(model, cpl, start, *, steps: int = 4, linearizations=("exact", "held"),
                  taylor: bool = True, checkpoints: bool = True, checkpoint_linearizations=None,
                  checkpoint_slots=None, repeat: bool = True, seed: int = 3, caller_shape=None,
                  log=print) -> dict:
    """The checks listed in the module notes, for ``steps`` coupled steps from ``start``.
    ``linearizations``: "exact" and/or "held" (mixing and frazil held); the checkpoint check
    runs for ``checkpoint_linearizations`` (default: all) with ``checkpoint_slots`` (default
    2 and ``steps``). ``repeat=False`` skips the repeated deterministic adjoint (the gradients
    by the caller's array then come from the atomic one). Returns a receipt."""
    from ..coupling import EXPORTS
    cp = model.cp
    t_all = time.time()
    res = {"steps": steps, "air_cells": cpl.n_air, "air": cpl.cells.get("name"), "grid": model.grid.get("name"),
           "linearizations": list(linearizations)}
    forcing = made_up_forcing(cpl, steps, caller_shape=caller_shape, numpy_name="p_atm")
    rng = np.random.default_rng(seed)
    host0 = model.to_host(start)
    mask = np.asarray(model.grid["mask_t"])
    dstate = D.direction(host0, mask, D.GROUPS["ocean"] + D.GROUPS["ice"], "random", seed=seed + 2)
    d_start = model.from_host(dstate)
    for g in ("air",):
        d_start[g] = {}

    def input_dirs(n_steps):
        d_imp, d_ow = [], []
        for i in range(n_steps):
            f = forcing[i]
            imp, ow = (f if isinstance(f, tuple) else (f, None))
            di = {}
            for k, v in imp.items():
                x = cp.asarray(rng.standard_normal(cpl.n_air)) * IMPORT_SCALE[k]
                if k in CLAMPED:
                    x = cp.sign(x) * cp.minimum(cp.abs(x), 0.5 * _flat(cp, v))
                di[k] = x
            d_imp.append(di)
            d_ow.append({k: cp.asarray(rng.standard_normal(cpl.n_air)) * OPEN_WATER_SCALE[k] for k in ow}
                        if ow is not None else {})
        return d_imp, d_ow

    def outs(rec):
        """(array, rms) of every output: end ocean, ice, q_frazil; every step's exports."""
        o = [a for _k, a in _state_items(rec.end)]
        for st in rec.steps:
            o += [st["exports"][k] for k in EXPORTS if k != "wet_area_m2"]
        return [(a, float(cp.sqrt(cp.mean(a * a))) + 1e-30) for a in o]

    def split_seeds(rec, ws):
        """ws (one per outs()) as (state-layout seed, per-step export seeds)."""
        ws = list(ws)
        seed_state = {"ocean": {}, "ice": {}, "air": {}}
        for (g, k), _a in _state_items(rec.end):
            w = ws.pop(0)
            if g == "q_frazil":
                seed_state["q_frazil"] = w
            else:
                seed_state[g][k] = w
        seed_ex = []
        for _st in rec.steps:
            seed_ex.append({k: ws.pop(0) for k in EXPORTS if k != "wet_area_m2"})
        return seed_state, seed_ex

    def tl_outs(rec, tl):
        o = [a for _k, a in _state_items(tl.end)]
        for d in tl.exports:
            o += [d[k] for k in EXPORTS if k != "wet_area_m2"]
        return o

    def rhs_terms(g, d_imp, d_ow):
        """(sum, summed magnitude of the elementwise terms) of <d, AD w>."""
        pairs = []
        for (_s, grp, k), a in ((k, a) for k, a in _grad_items(g) if k[0] == "start"):
            pairs.append((a, d_start["q_frazil"] if grp == "q_frazil" else d_start[grp][k]))
        for i in range(len(g.imports)):
            pairs += [(a, d_imp[i][k]) for k, a in g.imports[i].items()]
            pairs += [(a, d_ow[i][k]) for k, a in g.open_water[i].items()]
        return (sum(float(cp.sum(a * d)) for a, d in pairs),
                sum(float(cp.sum(cp.abs(a * d))) for a, d in pairs))

    # ---- forward: recorded against not recorded
    t0 = time.time()
    end_r, rec = cpl.run(model.copy_state(start), forcing, steps, record=True)
    ex_plain = []
    end_p, _ = cpl.run(model.copy_state(start), forcing, steps, every=lambda i, s, e: ex_plain.append(e))
    fb = sum(_bytes_differing(cp, a, b) for (_k, a), (_l, b) in zip(_state_items(end_r), _state_items(end_p)))
    fb += sum(_bytes_differing(cp, st["exports"][k], e[k]) for st, e in zip(rec.steps, ex_plain) for k in e)
    res["forward_recorded_vs_not_bytes"] = fb
    res["forward_s"] = time.time() - t0
    log(f"coupled check: forward recorded vs not {fb} bytes; {len(rec)} operations over {steps} steps")

    # ---- dot tests over 1 step and the whole window
    d_imp_all, d_ow_all = input_dirs(steps)
    res["dot"] = {}
    for lin in linearizations:
        kw = {"mixing": lin, "frazil": lin}
        for n in sorted({1, steps}):
            r_n = rec
            if n != steps:
                _e, r_n = cpl.run(model.copy_state(start), forcing, n, record=True)
            d_imp, d_ow = d_imp_all[:n], d_ow_all[:n]
            tl = cpl.tangent(r_n, d_start, d_imp, d_ow, **kw)
            o = outs(r_n)
            tlo = tl_outs(r_n, tl)
            row = {}
            for form in ("random", "squared"):
                if form == "random":
                    ws = [cp.asarray(rng.standard_normal(a.shape)) / s for a, s in o]
                else:
                    ws = [t / (s * s) for t, (_a, s) in zip(tlo, o)]
                lhs = sum(float(cp.sum(t * w)) for t, w in zip(tlo, ws))
                seed_state, seed_ex = split_seeds(r_n, ws)
                g = cpl.adjoint(r_n, seed_state, seed_ex, scatter="atomic", **kw)
                rhs, mag = rhs_terms(g, d_imp, d_ow)
                mag = mag or 1e-300
                row[form] = {"lhs": lhs, "rhs": rhs, "relative": abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-300),
                             "relative_to_terms": abs(lhs - rhs) / mag, "both_nonzero": lhs != 0.0 and rhs != 0.0}
                if form == "random" and lin == linearizations[0] and n == 1:
                    res["_taylor_inputs"] = (ws, lhs)
            res["dot"][f"{lin}:{n}"] = row
            log(f"coupled check: dot {lin} {n} step(s): random {row['random']['relative']:.2e} "
                f"({row['random']['relative_to_terms']:.2e} of the terms), squared {row['squared']['relative']:.2e}")

    # ---- Taylor through the coupler (first linearization, 1 step)
    if taylor:
        ws, lhs = res.pop("_taylor_inputs")
        _e, r1 = cpl.run(model.copy_state(start), forcing, 1, record=True)
        o_shapes = [a for a, _s in outs(r1)]

        def J(h):
            st = model.from_host(D.axpy(host0, dstate, h))
            f = forcing[0]
            imp, ow = (f if isinstance(f, tuple) else (f, None))
            imp = {k: _flat(cp, v) + h * d_imp_all[0][k] for k, v in imp.items()}
            if ow is not None:
                ow = {k: _flat(cp, v) + h * d_ow_all[0][k] for k, v in ow.items()}
            s1, ex = cpl.step(st, imp, ow)
            vals = [a for _k, a in _state_items(s1)] + [ex[k] for k in EXPORTS if k != "wet_area_m2"]
            assert len(vals) == len(o_shapes)
            return sum(float(cp.sum(a * w)) for a, w in zip(vals, ws))

        tay = []
        for k in range(0, 10):
            h = 10.0 ** (-k)
            tay.append({"size": h, "ratio": (J(h) - J(-h)) / (2.0 * h) / lhs})
        res["taylor_1_step"] = {"linearization": linearizations[0], "tl": lhs, "sizes": tay,
                                "closest_to_1": min(abs(t["ratio"] - 1.0) for t in tay)}
        log("coupled check: taylor " + ", ".join(f"{t['size']:.0e}: {t['ratio']:.7f}" for t in tay))
    res.pop("_taylor_inputs", None)

    # ---- repeat, zero in, by name and by the caller's array
    o = outs(rec)
    ws = [cp.asarray(rng.standard_normal(a.shape)) / s for a, s in o]
    seed_state, seed_ex = split_seeds(rec, ws)
    lin0 = {"mixing": linearizations[0], "frazil": linearizations[0]}
    if repeat:
        ga = cpl.adjoint(rec, seed_state, seed_ex, scatter="deterministic", **lin0)
        gb = cpl.adjoint(rec, seed_state, seed_ex, scatter="deterministic", **lin0)
        res["adjoint_repeat_bytes"] = sum(_bytes_differing(cp, a, b)
                                          for (_k, a), (_l, b) in zip(_grad_items(ga), _grad_items(gb)))
    else:
        ga = cpl.adjoint(rec, seed_state, seed_ex, scatter="atomic", **lin0)
    zs, zx = split_seeds(rec, [cp.zeros_like(w) for w in ws])
    gz = cpl.adjoint(rec, zs, zx, scatter="deterministic", **lin0)
    res["zero_seed_nonzero_words"] = sum(int(cp.count_nonzero(a)) for _k, a in _grad_items(gz))
    by_name = {}
    f0 = forcing[0]
    imp0 = f0[0] if isinstance(f0, tuple) else f0
    for k, arr in imp0.items():
        got = ga.of(arr)
        want = ga.imports[0][k]
        same = _bytes_differing(cp, _flat(cp, got), want) == 0
        by_name[k] = {"shape_kept": tuple(np.shape(got)) == tuple(np.shape(arr)),
                      "numpy_returned": isinstance(got, np.ndarray) == isinstance(arr, np.ndarray),
                      "equal_to_by_name": same, "nonzero": bool(cp.any(want))}
    res["import_gradient_by_caller_array"] = by_name
    log(f"coupled check: repeat {res.get('adjoint_repeat_bytes')} B, zero seed {res['zero_seed_nonzero_words']} "
        f"words, by caller's array {all(v['equal_to_by_name'] and v['shape_kept'] for v in by_name.values())}")

    # ---- checkpointed adjoint through the coupler against the whole recorded run
    if checkpoints and steps > 1:
        res["checkpoints"] = {}
        for lin in (checkpoint_linearizations or linearizations):
            kw = {"mixing": lin, "frazil": lin}
            full = cpl.adjoint(rec, seed_state, seed_ex, scatter="deterministic", **kw)
            for slots in (checkpoint_slots or sorted({min(2, steps), steps})):
                gc, stats = cpl.adjoint_checkpointed(model.copy_state(start), forcing, steps, slots=slots,
                                                     seed_fn=lambda s1: seed_state,
                                                     seed_exports_fn=lambda i, ex: seed_ex[i],
                                                     scatter="deterministic", **kw)
                b = sum(_bytes_differing(cp, a, c) for (_k, a), (_l, c) in zip(_grad_items(full), _grad_items(gc)))
                nb = sum(1 for _ in _grad_items(gc))
                res["checkpoints"][f"{lin}:{slots}"] = {**stats, "bytes_differing_from_full": b, "arrays": nb,
                                                        "by_caller_array_equal": all(
                                                            _bytes_differing(cp, _flat(cp, gc.of(arr)),
                                                                             _flat(cp, full.of(arr))) == 0
                                                            for arr in imp0.values())}
                log(f"coupled check: checkpoints {lin} slots {slots}: {b} bytes from the whole run "
                    f"({stats['forward_steps']} forward steps, optimal {stats['optimal']})")
    res["seconds"] = time.time() - t_all
    return res


def verdict(res: dict, *, dot_tol: float = 1e-12, taylor_tol: float = 1e-4) -> dict:
    """Pass or fail of each check in a :func:`coupled_check` receipt."""
    # judged over one step, as the stand-alone model's G2 is; longer windows are recorded (on
    # the real grids the exact linearization's float64 conditioning grows with the window:
    # docs/adjoint.md), and must still have both sides non-zero
    dots = res["dot"]
    one = {k: r for k, r in dots.items() if k.endswith(":1")}
    v = {"forward_recorded_vs_not": res["forward_recorded_vs_not_bytes"] == 0,
         "dot_squared": all(r["squared"]["relative"] <= dot_tol for r in one.values())
         and all(r["squared"]["both_nonzero"] for r in dots.values()),
         # the random-weight form is recorded (it cancels across ~1e7 terms of both signs on
         # the real grids), as the stand-alone G2 records it; both sides must be non-zero
         "dot_random_both_nonzero": all(r["random"]["both_nonzero"] for r in dots.values()),
         "repeat": res.get("adjoint_repeat_bytes", 0) == 0, "zero_in_zero_out": res["zero_seed_nonzero_words"] == 0,
         "by_caller_array": all(x["equal_to_by_name"] and x["shape_kept"] and x["numpy_returned"]
                                for x in res["import_gradient_by_caller_array"].values())}
    if "taylor_1_step" in res:
        v["taylor"] = res["taylor_1_step"]["closest_to_1"] <= taylor_tol
    if "checkpoints" in res:
        v["checkpoints"] = all(c["bytes_differing_from_full"] == 0 and c["forward_steps"] == c["optimal"]
                               and c["by_caller_array_equal"] for c in res["checkpoints"].values())
    v["all"] = all(v.values())
    v["dot_longer_windows"] = {k: r["squared"]["relative"] for k, r in dots.items() if not k.endswith(":1")}
    return v
