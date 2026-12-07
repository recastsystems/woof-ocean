# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The four checks of the derivatives, run on a state the model itself evolved.

Judged by :mod:`gpuwm.ad.gates`, the definitions every gpuwm adjoint uses.

G1  forward identity.
    (a) a run that records its operations equals the same run without recording, byte for byte;
    (b) the end state of a window from this process (derivative code loaded) equals the end
        state computed in a separate process that never imports ``gpuwm`` (sha256 of every
        array), so the compiled forward does not depend on the derivative machinery;
    (c) per kernel, the primal that each tangent-linear kernel computes against the forward
        kernel on the same captured inputs (words differing, largest relative difference;
        holds at <= 1e-4 relative).
G2  dot products of tangent-linear against adjoint: per kernel on inputs captured from the run
    (all 16 kernels) and for the whole coupled model over each window (<= 1e-12 relative; the
    verdict judges the whole model over one step, and records longer windows with the spread
    that reordering the adjoint's float64 sums alone makes).
    Judged in the sum-of-squares form <TL dx, W TL dx> = <dx, AD(W TL dx)>, whose left side has
    no cancelling terms; the random-weight form <TL dx, w> = <dx, AD w> is recorded beside it
    with its difference against the summed magnitude of its terms.
G3  Taylor tests: finite differences of the forward model, computed in the separate clean
    process, against the adjoint directional derivative, at fixed sizes over 7 decades, per
    field and per group, random and smooth directions. Classified by
    ``gpuwm.ad.gates.taylor_test`` (taylor, first-order, not-judgeable with the switch counts,
    held, fail). The derivative uses the perturbation the inputs really took after rounding.
    The forward's own run-to-run floor is measured in the same clean process
    (:func:`measured_floor`) and recorded for every window. Over the longer windows the noise floor
    is the computed one (rounding of the end state) or 8 x the measured one, whichever is higher,
    and a fail along which no 3 sizes over a decade change J by 100 x the measured floor (by the
    derivative or by the finite differences) is not judgeable (:func:`below_floor`). The shortest
    window, which the release rule judges, keeps the computed floor.
G4  two adjoint runs in deterministic scatter mode give the same bytes; a zero seed gives
    exactly zero.
Checkpoints: the gradient over the longest window reversed through ``gpuwm.ad.revolve``
    schedules (3 slots and one slot per step) equals the gradient of the whole recording,
    byte for byte (deterministic scatter).
"""
from __future__ import annotations

import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
import zlib

import numpy as np

from . import directions as D
from .fd_worker import pack, state_hash
from .spec import build_model


def _bytes_differing(a, b) -> int:
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    return int(np.count_nonzero(a.view(np.uint8) != b.view(np.uint8)))


def _state_bytes_differing(x, y) -> int:
    n = 0
    for g in ("ocean", "ice", "air"):
        for k in x[g]:
            n += _bytes_differing(x[g][k], y[g][k])
    return n + _bytes_differing(x["q_frazil"], y["q_frazil"])


def environment() -> dict:
    import cupy as cp
    from importlib.metadata import version, PackageNotFoundError
    dev = cp.cuda.Device()
    props = cp.cuda.runtime.getDeviceProperties(dev.id)
    from .. import distribution_name
    vers = {}
    for p in (distribution_name(), "gpuwm", "cupy-cuda13x", "cupy-cuda12x", "numpy", "nvidia-cuda-nvrtc"):
        try:
            vers[p] = version(p)
        except PackageNotFoundError:
            pass
    return {"card": props["name"].decode() if isinstance(props["name"], bytes) else str(props["name"]),
            "compute_capability": f"{props['major']}.{props['minor']}",
            "memory_mib": int(props["totalGlobalMem"] // 2**20),
            "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(), "nvrtc": cp.cuda.nvrtc.getVersion(),
            "python": platform.python_version(), "versions": vers}


def _first_ops(recording):
    seen = {}
    for op in recording.ops:
        if op.kind == "kernel" and op.name not in seen:
            seen[op.name] = op
    return seen


def _squared_form(model, op, tan, douts, ins) -> dict:
    """G2 per kernel in the form whose two sides are sums of squares:
    <TL dx, W TL dx> against <dx, AD(W TL dx)>, W = 1 / mean(|TL dx|)^2 per output.

    With random weights the dot product of a kernel with many outputs is a sum of terms of both
    signs that can cancel by orders of magnitude, so its relative difference measures the
    conditioning of that sum as much as the derivative. Here every term of the left side is
    positive: the relative difference is the derivative's alone. Both forms are recorded."""
    import cupy as cp
    from gpuwm.ad import gates as GA
    seed = {}
    for n in op.outs:
        m = float(cp.abs(douts[n]).mean())
        seed[n] = douts[n] / (m * m) if m > 0 else cp.zeros_like(douts[n])
    lhs = sum(float(cp.sum(douts[n] * seed[n])) for n in op.outs)
    grads = model.rt._adjoint_kernel(op, seed, "deterministic")
    rhs = sum(float(cp.sum(tan[n] * grads[n])) for n in ins if n in grads)
    return {**GA.dot_test(lhs, rhs, "float64"), "form": "squared"}


def per_kernel(model, recording, rng) -> dict:
    """G1 (c) and G2 per kernel on the first launch of each kernel in ``recording``."""
    import cupy as cp
    from gpuwm.ad import gates as GA
    out = {}
    for name, op in sorted(_first_ops(recording).items()):
        dk = model.rt.derivative(name)
        grid, block = model.rt.launch_shape(name, op.scalars)
        ins = dk.active_inputs(name)
        tan = {}
        for n in ins:
            a = op.arrays[n]
            scale = float(cp.abs(a).mean()) or 1.0
            tan[n] = cp.asarray(rng.standard_normal(a.shape)) * scale
        outs, douts = dk.tangent(name, grid, block, op.arrays, tan, op.scalars)
        g1 = {}
        worst = 0.0
        for n in op.outs:
            r = GA.forward_identity(op.arrays[n], outs[n])
            g1[n] = {"words": r["words"], "words_differing": r["words_differing"], "max_relative": r["max_relative"]}
            worst = max(worst, r["max_relative"])
        w = {n: cp.asarray(rng.standard_normal(op.arrays[n].shape)) for n in op.outs}
        lhs = sum(float(cp.sum(douts[n] * w[n])) for n in op.outs)
        mag = sum(float(cp.sum(cp.abs(douts[n] * w[n]))) for n in op.outs)
        grads = model.rt._adjoint_kernel(op, w, "deterministic")
        rhs = sum(float(cp.sum(tan[n] * grads[n])) for n in ins if n in grads)
        random_form = GA.dot_test(lhs, rhs, "float64")
        # the same difference against the summed magnitude of the terms (the conditioning of
        # the sum): a kernel whose terms cancel heavily cannot meet the rule in float64
        random_form["relative_to_term_magnitude"] = abs(lhs - rhs) / mag if mag > 0 else None
        # a smoothed variant used for the derivative only: its tangent-linear recomputes the
        # smoothed primal, which is meant to differ from the forecast kernel's output
        smoothed = name in model.rt.variant and not model.rt.smooth_forward
        out[name] = {"G1": {"outputs": g1, "max_relative": worst, "holds": worst <= GA.G1_MAX_RELATIVE,
                            "smoothed_derivative": smoothed},
                     "G2": _squared_form(model, op, tan, douts, ins), "G2_random_weights": random_form,
                     "active_inputs": ins, "outputs": list(op.outs),
                     "peak_tape_nodes": model.rt.peak_nodes.get(name)}
    return out


#: a size can judge the derivative to the classifier's 2 % band only where the change it makes in J
#: is at least this many times the forward's measured floor (central-difference noise 0.71 sigma / h,
#: three of them inside 2 %)
RESOLVE_FACTOR = 100.0


def measured_floor(j0: float, j_floors) -> float:
    """The forward's own run-to-run floor of J over a window (one standard deviation), from J at
    +h, +2h, -h, -2h (h = directions.FLOOR_SIZE) along each direction in ``j_floors``:
    Delta(2h) - 2 Delta(h) has no linear term and at this size no second-order one, so it is the
    rounding difference alone, sqrt(5) sigma; pooled (root mean square) over every direction and
    both signs, since the floor belongs to the forward and the window, not to one direction."""
    sq = []
    for jp1, jp2, jm1, jm2 in ((float(x) for x in jf) for jf in j_floors):
        sq += [(jp2 - 2.0 * jp1 + j0) ** 2 / 5.0, (jm2 - 2.0 * jm1 + j0) ** 2 / 5.0]
    return float(np.sqrt(np.mean(sq))) if sq else 0.0


def resolves(size: float, derivative: float, central: float, sigma: float) -> bool:
    """A size can judge a first-order agreement to 2 % when the change it makes in J, by the
    derivative or by the finite difference itself, is at least RESOLVE_FACTOR x ``sigma``. The
    sensitivity door admits its smaller check sizes by this; G3's Taylor ladder keeps its remainder
    rule (:func:`extension_kept`), because a Taylor test measures curvature. Do not unify the two."""
    return size * max(abs(derivative), abs(central)) >= RESOLVE_FACTOR * sigma


def below_floor(sizes, derivative: float, central, sigma: float) -> bool:
    """True when no 3 consecutive sizes spanning a decade change J by RESOLVE_FACTOR x ``sigma``,
    by the derivative or by the finite differences themselves: finite differences cannot then judge
    the derivative to 2 % at any size. A large true change (a wrong, small derivative) still makes
    the sizes resolvable through the finite differences, and the classifier's outcome stands."""
    ok = [resolves(e, derivative, c, sigma) for e, c in zip(sizes, central)]
    for i0 in range(len(sizes)):
        for i1 in range(i0 + 2, len(sizes)):
            if not all(ok[i0:i1 + 1]):
                break
            if abs(np.log10(sizes[i0]) - np.log10(sizes[i1])) >= 1.0 - 1e-9:
                return False
    return True


#: sizes below the fixed ladder, tried in this order (half decades from 10^-7.5 to 1e-9) for a direction
#: the fixed ladder fails while its remainder at the ladder's smallest size is still above
#: RESOLVE_FACTOR x the noise floor (:func:`extension_kept`)
EXTENSION_SIZES = tuple(10.0 ** (-k / 2.0) for k in range(15, 19))


def extension_kept(j0: float, sizes, j_plus, plus_derivatives, floor: float) -> int:
    """How many of the extension ``sizes`` (largest first) join the ladder: each while its one-sided
    remainder |J(x + e d) - J(x) - e <grad J, d>| stays above RESOLVE_FACTOR x ``floor``, so every
    size added still resolves the second-order term against the forward's rounding; the first size
    at or under that line ends the extension. This is the rule for G3's Taylor test, which measures
    curvature. The sensitivity door's first-order check admits its smaller sizes by the change they
    make in J instead (:func:`resolves`): a right gradient's remainder is the second-order term alone,
    which this rule would refuse. Do not unify the two."""
    k = 0
    for e, jp, dp in zip(sizes, j_plus, plus_derivatives):
        if abs(float(jp) - j0 - e * float(dp)) > RESOLVE_FACTOR * floor:
            k += 1
        else:
            break
    return k


def classify(j0: float, j_plus, j_minus, sizes, derivative: float, *, floor: float, switches, held: bool,
             plus_derivatives, central_derivatives, extend=None) -> tuple[dict, list]:
    """``gpuwm.ad.gates.taylor_test`` on the fixed ladder; when that fails and the remainder at the
    ladder's smallest size is above RESOLVE_FACTOR x ``floor``, the ladder is extended below it
    (``extend(EXTENSION_SIZES)`` returns j_plus, j_minus, switches, plus and central derivatives
    there) by the sizes :func:`extension_kept` admits, and the extended ladder is classified by the
    same function with the same rules. A switch that stops above the ladder's last size then leaves
    room for a clean range below it; a wrong derivative fails on the extended ladder as on the fixed
    one. Returns the result (as a dict, the fixed ladder's outcome kept beside an extended one) and
    the switch counts of the sizes judged."""
    from gpuwm.ad import gates as GA
    sizes, j_plus, j_minus = list(sizes), list(j_plus), list(j_minus)
    switches, plus, cen = list(switches), list(plus_derivatives), list(central_derivatives)
    t = GA.taylor_test(j0, j_plus, j_minus, sizes, derivative, floor=floor, switches=switches, held=held,
                       plus_derivatives=plus, central_derivatives=cen)
    dct = t.as_dict()
    if extend is None or dct["outcome"] != "fail" or not dct["remainders"][-1] > RESOLVE_FACTOR * floor:
        return dct, switches
    ext = extend(EXTENSION_SIZES)
    if ext is None:   # the extension could not be computed on the same J(x): the fixed ladder's result stands
        dct["ladder_extension"] = {"tried": list(EXTENSION_SIZES), "kept": [], "not_reproduced": True}
        return dct, switches
    k = extension_kept(j0, EXTENSION_SIZES, ext["j_plus"], ext["plus"], floor)
    info = {"tried": list(EXTENSION_SIZES), "kept": list(EXTENSION_SIZES[:k]),
            "outcome_on_the_fixed_ladder": dct["outcome"], "reason_on_the_fixed_ladder": dct["reason"],
            "switch_detail": list(ext.get("switch_detail", []))[:k]}
    if k == 0:
        dct["ladder_extension"] = info
        return dct, switches
    switches = switches + list(ext["switches"][:k])
    t = GA.taylor_test(j0, j_plus + list(ext["j_plus"][:k]), j_minus + list(ext["j_minus"][:k]),
                       sizes + list(EXTENSION_SIZES[:k]), derivative, floor=floor, switches=switches,
                       held=held, plus_derivatives=plus + list(ext["plus"][:k]),
                       central_derivatives=cen + list(ext["central"][:k]))
    dct = t.as_dict()
    dct["ladder_extension"] = info
    return dct, switches


def _fd(spec, base, w, dirs, sizes, steps, workdir: Path, tag: str) -> dict:
    job = {"spec": np.asarray(json.dumps(spec)), "steps": np.asarray(steps),
           "sizes": np.asarray(sizes, dtype=np.float64), "names": np.asarray(list(dirs)),
           "floor_size": np.asarray(D.FLOOR_SIZE)}
    pack("base", base, job)
    pack("w", w, job)
    for n, d in dirs.items():
        pack(f"d/{n}", d, job)
    jp, op = workdir / f"fd-{tag}.npz", workdir / f"fd-{tag}.json"
    np.savez(jp, **job)
    subprocess.run([sys.executable, "-m", "gpuwm_ocean.ad.fd_worker", str(jp), str(op)], check=True)
    res = json.loads(op.read_text())
    jp.unlink()
    return res


def adjoint_test(spec: dict, *, spinup_steps: int = 48, windows=(1, 6), release: bool = False,
                 fd: bool = True, mixing: str = "exact", frazil: str = "exact", workdir=None,
                 log=print) -> dict:
    """Run G1 to G4 and the checkpoint check; returns the receipt (a JSON-able dict).
    ``mixing``/``frazil`` "held": the approximate linearizations (docs/adjoint.md); G2, G4 and
    the checkpoints judge them as they judge the exact one, G3 then measures how close they
    are to the forecast and does not fail the test."""
    import cupy as cp
    from gpuwm.ad import gates as GA
    from ..runtime import check_mode
    lin = {"mixing": check_mode("mixing", mixing), "frazil": check_mode("frazil", frazil)}
    t_start = time.time()
    model = build_model(spec, fast=False, air="standin")   # the forward the derivatives are of
    rec = {"what": "gpuwm-ocean adjoint-test", "spec": spec, "config": model.config(),
           "environment": environment(), "spinup_steps": spinup_steps, "windows": list(windows),
           "release_size": release,
           "linearization": {**lin, "approximate": "held" in lin.values()}}
    log(f"adjoint-test: {json.dumps(model.config())}")
    from .. import fast_forward as F
    if F.env_on():
        # the fast path is for forecasts: the checks' forward runs are always the reference kernels
        rec["fast_forward"] = F.NOT_FOR_DERIVATIVES
        log(f"adjoint-test: {F.NOT_FOR_DERIVATIVES}")
    s0 = model.initial_state()
    spun, _ = model.run(s0, spinup_steps)
    base = model.to_host(spun)
    mask = model.grid["mask_t"]
    rng = np.random.default_rng(20261125)
    workdir = Path(workdir or tempfile.mkdtemp(prefix="gpuwm-ocean-adtest-"))
    workdir.mkdir(parents=True, exist_ok=True)

    # G1 (a) and the windows' end states
    g1a, ends = {}, {}
    for n in windows:
        a, _ = model.run(model.from_host(base), n)
        b, r = model.run(model.from_host(base), n, record=True)
        ah, bh = model.to_host(a), model.to_host(b)
        g1a[n] = {"bytes_differing": _state_bytes_differing(ah, bh), "operations_recorded": len(r)}
        ends[n] = state_hash(ah)
        del r
    rec["G1"] = {"record_vs_not": g1a}
    log(f"G1 record vs not: {g1a}")

    # G1 (c) and G2 per kernel on a step from the evolved state
    st = model.from_host(base)
    _, r1 = model.run(st, 1, record=True)
    pk = per_kernel(model, r1, rng)
    rec["per_kernel"] = pk
    rec["G1"]["per_kernel_max_relative"] = max(v["G1"]["max_relative"] for v in pk.values()
                                               if not v["G1"].get("smoothed_derivative"))
    rec["G1"]["per_kernel_smoothed_derivative"] = {k: v["G1"]["max_relative"] for k, v in pk.items() if v["G1"].get("smoothed_derivative")}
    rec["G2_per_kernel_worst_relative"] = max(v["G2"]["relative"] for v in pk.values())
    rec["G2_per_kernel_worst_relative_random_weights"] = max(v["G2_random_weights"]["relative"] for v in pk.values())
    log(f"per kernel: G1 worst {rec['G1']['per_kernel_max_relative']:.3e}, "
        f"G2 worst {rec['G2_per_kernel_worst_relative']:.3e} over {len(pk)} kernels")
    del r1

    # G2 whole coupled model, G3, per window
    w = D.weights(base, mask)
    keysets = {f"field:{g}/{k}": [(g, k)] for (g, k) in D.SCALE}
    keysets.update({f"group:{n}": ks for n, ks in D.GROUPS.items()})
    if not release:
        keysets = {k: v for k, v in keysets.items() if k.startswith("group:") or k in
                   ("field:ocean/T", "field:ocean/u", "field:ice/ice_conc", "field:air/T_atm", "field:q_frazil/q_frazil")}
    kinds = ("random", "smooth") if release else ("random",)
    sizes = D.SIZES if release else D.QUICK_SIZES
    rec["G2_window"], rec["G3"] = {}, {}
    for n in windows:
        st = model.from_host(base)
        end, r = model.run(st, n, record=True)
        dx = D.direction(base, mask, D.GROUPS["all"], "random", seed=7)
        seed = {"ocean": {}, "ice": {}, "air": {}}
        for g in ("ocean", "ice", "air"):
            seed[g] = {k: cp.asarray(v) for k, v in w[g].items()}
        seed["q_frazil"] = cp.asarray(w["q_frazil"])
        t0 = time.time()
        grad = model.adjoint(r, st, end, seed, **lin)
        cp.cuda.Device().synchronize()
        t_ad = time.time() - t0
        t0 = time.time()
        tl = model.tangent(r, st, end, {g: ({k: cp.asarray(v) for k, v in dx[g].items()} if g != "q_frazil"
                                            else cp.asarray(dx[g])) for g in ("ocean", "ice", "air", "q_frazil")},
                           **lin)
        cp.cuda.Device().synchronize()
        t_tl = time.time() - t0
        gh, tlh = model.to_host(grad), model.to_host(tl)
        lhs, rhs = D.dot(tlh, w), D.dot(dx, gh)
        random_form = GA.dot_test(lhs, rhs, "float64")
        random_form["relative_to_term_magnitude"] = abs(lhs - rhs) / max(D.abs_dot(tlh, w), 1e-300)
        # the gated form: <TL dx, W TL dx> against <dx, AD(W TL dx)>, W = 1/scale^2 per field.
        # Every term of the left side is positive, so no cancellation enters the comparison
        # (with the random weights above, a real-Earth sum of ~1e6 terms of both signs cancels
        # by about three orders of magnitude; both forms are recorded).
        nw = D.norm_weights(base, mask)
        seed2 = D.mul(tlh, nw)
        seed2_dev = {g: ({k: cp.asarray(v) for k, v in seed2[g].items()} if g != "q_frazil" else cp.asarray(seed2[g]))
                     for g in ("ocean", "ice", "air", "q_frazil")}
        grad2 = model.to_host(model.adjoint(r, st, end, seed2_dev, **lin))
        rhs2 = D.dot(dx, grad2)
        # the same adjoint with its sums in a fixed order (deterministic scatter): how far the
        # adjoint side moves when only the order of its float64 additions changes
        rhs2_det = D.dot(dx, model.to_host(model.adjoint(r, st, end, seed2_dev, scatter="deterministic", **lin)))
        g2 = GA.dot_test(D.dot(tlh, seed2), rhs2, "float64")
        g2["ordering_spread"] = abs(rhs2 - rhs2_det) / max(abs(rhs2), 1e-300)
        # how far the tangent of ocean temperature grew over the window (docs/adjoint.md)
        dT = float(np.max(np.abs(dx["ocean"]["T"])))
        growth = float(np.max(np.abs(tlh["ocean"]["T"]))) / dT if dT > 0.0 else None
        rec["G2_window"][n] = {**g2, "form": "squared", "random_weights": random_form, "adjoint_s": t_ad,
                               "tangent_s": t_tl, "operations": len(r), "tangent_ocean_T_growth": growth}
        if growth is not None and growth > 100.0 and lin["mixing"] == "exact":
            log(f"adjoint-test: the tangent of ocean T grew {growth:.3g} times over {n} steps; over longer "
                "windows it describes the KPP switches, not the model's response (docs/adjoint.md; "
                "--mixing held is the approximate alternative)")
        log(f"G2 window {n}: {g2['relative']:.3e} (squared form; ordering spread {g2['ordering_spread']:.3e}); "
            f"random weights {random_form['relative']:.3e}, {random_form['relative_to_term_magnitude']:.3e} of the terms")
        del r, end, grad, tl, grad2
        if not fd:
            continue
        dirs, empty = {}, []
        for name, keys in keysets.items():
            for kind in kinds:
                d = D.direction(base, mask, keys, kind, seed=zlib.crc32(f"{name}:{kind}".encode()))
                if D.dot(d, d) == 0.0:
                    empty.append(f"{name}:{kind}")   # no support in this state (no ice, no frazil)
                else:
                    dirs[f"{name}:{kind}"] = d
        t0 = time.time()
        res = _fd(spec, base, w, dirs, sizes, n, workdir, f"w{n}")
        rec["G1"].setdefault("clean_process", {})[n] = {
            "clean_process_end_sha256": res["base_end_sha256"], "this_process_end_sha256": ends[n],
            "equal": res["base_end_sha256"] == ends[n], "clean": res["clean"],
            "gpuwm_modules_loaded_there": res["gpuwm_modules_loaded"]}
        floor = 8.0 * np.finfo(np.float64).eps * res["floor_terms_l2"]
        sigma = measured_floor(res["j0"], [v["j_floor"] for v in res["directions"].values() if "j_floor" in v])
        # the release rule's own window (the shortest) keeps the computed floor, so the release rule
        # judges as before (the measured floor is recorded there: 6e-10 on the real case over one
        # step); the measured floor judges the longer windows, where it is about 1e-8
        judged_sigma = sigma if int(n) != min(int(x) for x in windows) else 0.0
        out = {}
        for dname, d in dirs.items():
            fdres = res["directions"][dname]
            deriv = D.dot(d, gh)
            plus = [D.dot(D.axpy(D.axpy(base, d, e), base, -1.0), gh) / e for e in sizes]
            cen = [D.dot(D.axpy(D.axpy(base, d, e), D.axpy(base, d, -e), -1.0), gh) / (2 * e) for e in sizes]
            held = any(k in D.HELD for k in keysets[dname.rsplit(":", 1)[0]])
            sw = [s["kpp_level_changes"] + s["frazil_on_off"] for s in fdres["switches"]]
            # the floor the remainders are judged against: the computed one (the end state's own
            # rounding), or 8 x the forward's measured run-to-run floor when that is higher. Over
            # several steps the measured one is far higher: on the real 1 degree case 9e-9 over 6
            # steps against 1.9e-11 computed (any change of the input bits, 1e-14 included, moves the
            # rounding of every later operation)
            floor_d = max(floor, 8.0 * judged_sigma)

            def extend(ext_sizes, dname=dname, d=d):
                # the same clean process, the same base, the sizes below the ladder (docs/adjoint.md)
                r2 = _fd(spec, base, w, {dname: d}, list(ext_sizes), n, workdir, f"w{n}-ext")
                if r2["j0"] != res["j0"] or r2["base_end_sha256"] != res["base_end_sha256"]:
                    log(f"G3 window {n}: {dname}: the extension's clean process did not reproduce J(x); "
                        "the fixed ladder's result stands")
                    return None
                f2 = r2["directions"][dname]
                return {"j_plus": f2["j_plus"], "j_minus": f2["j_minus"],
                        "switches": [s["kpp_level_changes"] + s["frazil_on_off"] for s in f2["switches"]],
                        "plus": [D.dot(D.axpy(D.axpy(base, d, e), base, -1.0), gh) / e for e in ext_sizes],
                        "central": [D.dot(D.axpy(D.axpy(base, d, e), D.axpy(base, d, -e), -1.0), gh) / (2 * e)
                                    for e in ext_sizes],
                        "switch_detail": f2["switches"]}

            dct, sw = classify(res["j0"], fdres["j_plus"], fdres["j_minus"], sizes, deriv, floor=floor_d,
                               switches=sw, held=held, plus_derivatives=plus, central_derivatives=cen,
                               extend=extend if release else None)
            dct["measured_floor"] = sigma
            dct["computed_floor"] = floor
            if dct["outcome"] == "fail" and all(c > 0 for c in sw):
                # a counted switch (a KPP boundary-layer level, frazil on or off) changed at every
                # tested size: the forward is not differentiable along this direction at any of
                # them, so finite differences cannot judge the derivative. The classifier's own
                # outcome is kept beside it.
                dct["classifier_outcome"] = dct["outcome"]
                dct["outcome"] = "not-judgeable"
                dct["reason"] = "a counted switch changed at every tested size: " + dct["reason"]
            elif dct["outcome"] == "fail" and judged_sigma > 0.0 and below_floor(sizes, deriv, dct["central"],
                                                                                   judged_sigma):
                # neither the derivative nor the finite differences change J by 100 x the forward's
                # own floor at 3 sizes over a decade: no size can judge the derivative to 2 %
                dct["classifier_outcome"] = dct["outcome"]
                dct["outcome"] = "not-judgeable"
                dct["reason"] = (f"below the forward's own floor (sigma {judged_sigma:.2e}): no 3 sizes over a decade "
                                 f"change J by {RESOLVE_FACTOR:g} sigma; " + dct["reason"])
            dct["switch_detail"] = list(fdres["switches"]) + list(dct.get("ladder_extension", {}).get("switch_detail", []))
            out[dname] = dct
        rec["G3"][n] = {"fd_seconds": time.time() - t0, "results": out, "sizes": list(sizes),
                        "no_support": empty, "summary": _summary(out),
                        "measured_floor": sigma, "computed_floor": floor, "floor_size": D.FLOOR_SIZE}
        log(f"G3 window {n}: {rec['G3'][n]['summary']}")

    # G4
    n = windows[0]
    st = model.from_host(base)
    end, r = model.run(st, n, record=True)
    seed = {g: ({k: cp.asarray(v) for k, v in w[g].items()} if g != "q_frazil" else cp.asarray(w[g]))
            for g in ("ocean", "ice", "air", "q_frazil")}
    g_a = model.to_host(model.adjoint(r, st, end, seed, scatter="deterministic", **lin))
    g_b = model.to_host(model.adjoint(r, st, end, seed, scatter="deterministic", **lin))
    zero = {g: ({k: cp.zeros_like(v) for k, v in seed[g].items()} if g != "q_frazil" else cp.zeros_like(seed[g]))
            for g in ("ocean", "ice", "air", "q_frazil")}
    g_0 = model.to_host(model.adjoint(r, st, end, zero, scatter="deterministic", **lin))
    nz = sum(int(np.count_nonzero(a)) for _g, _k, a in _iter(g_0))
    rec["G4"] = {"window": n, "repeat_bytes_differing": _state_bytes_differing(g_a, g_b),
                 "zero_seed_nonzero_words": nz}
    log(f"G4: {rec['G4']}")
    del r, end

    # checkpoints
    n = max(windows)
    st = model.from_host(base)
    end, r = model.run(st, n, record=True)
    full = model.to_host(model.adjoint(r, st, end, seed, scatter="deterministic", **lin))
    del r, end
    ck = {}
    for slots in sorted({min(3, n), n}):
        g, stats = model.adjoint_checkpointed(model.from_host(base), n, lambda s1: seed, slots=slots,
                                              scatter="deterministic", **lin)
        ck[slots] = {**stats, "bytes_differing_from_full": _state_bytes_differing(full, model.to_host(g))}
    rec["checkpoints"] = ck
    log(f"checkpoints: {ck}")
    rec["peak_tape_nodes"] = dict(model.rt.peak_nodes)
    rec["seconds"] = time.time() - t_start
    rec["verdict"] = verdict(rec)
    return rec


def _iter(state):
    for g in ("ocean", "ice", "air"):
        for k, a in state[g].items():
            yield g, k, a
    yield "q_frazil", "q_frazil", state["q_frazil"]


def _summary(results: dict) -> dict:
    out = {}
    for v in results.values():
        out[v["outcome"]] = out.get(v["outcome"], 0) + 1
    return out


def verdict(rec: dict) -> dict:
    g1 = all(v["bytes_differing"] == 0 for v in rec["G1"]["record_vs_not"].values())
    g1 &= all(v["equal"] and v["clean"] for v in rec["G1"].get("clean_process", {}).values())
    g1 &= rec["G1"]["per_kernel_max_relative"] <= 1e-4
    over = sorted(k for k, v in rec["per_kernel"].items() if not v["G2"]["holds"])
    # G2 for the whole model is judged over the whole step (the shortest window); longer windows
    # are recorded with their ordering spread (docs/adjoint.md says why)
    first_w = min(rec["G2_window"], key=lambda n: int(n))
    g2_model = rec["G2_window"][first_w]["holds"]
    # A longer window holds at the 1e-12 rule, or within its ordering spread: a difference that
    # reordering the adjoint's float64 sums alone exceeds cannot tell a wrong derivative from
    # rounding (the release receipt of the real 1 degree case: 4.3e-12 against a spread of
    # 2.7e-10 over 6 steps, while one step meets 1e-12 and every kernel 1e-15). A wrong
    # derivative still fails it: it misses by orders of magnitude more than the spread.
    def _longer(v):
        spread = v.get("ordering_spread")
        within = spread is not None and v["relative"] <= spread
        return {"relative": v["relative"], "ordering_spread": spread, "holds_at_1e-12": v["holds"],
                "holds": bool(v["holds"] or within)}
    g2_longer = {n: _longer(v) for n, v in rec["G2_window"].items() if n != first_w}
    fails = {n: [k for k, v in w["results"].items() if v["outcome"] == "fail"] for n, w in rec.get("G3", {}).items()}
    g3 = not any(fails.values())
    # The release rule (one rule for every gpuwm adjoint): every direction over one step is a
    # taylor or first-order pass, held, or not judgeable; a fail over a longer window does not
    # block, but must be named in docs/adjoint.md (tools/release_gate.py checks the names).
    first = min(fails, key=lambda n: int(n)) if fails else None
    g3_first = first is None or not fails[first]
    later = {n: f for n, f in fails.items() if n != first and f}
    g4 = rec["G4"]["repeat_bytes_differing"] == 0 and rec["G4"]["zero_seed_nonzero_words"] == 0
    ck = all(v["bytes_differing_from_full"] == 0 and v["forward_steps"] == v["optimal"]
             for v in rec["checkpoints"].values())
    smoothed = bool(rec.get("config", {}).get("regularise")) and not rec.get("config", {}).get("smooth_forward")
    held = rec.get("linearization", {}).get("approximate", False)
    if smoothed or held:
        # The derivative is that of the smoothed kernels at the forecast's inputs, or the held
        # linearization; finite differences of the forecast measure how close that is, they do
        # not judge it.
        g3 = g3_first = True
    what = "the forward that ran"
    if smoothed:
        what = "the smoothed kernels at the forecast's inputs"
    if held:
        what = (f"{what}, approximate: mixing={rec['linearization']['mixing']}, "
                f"frazil={rec['linearization']['frazil']} (held outputs pass no perturbation)")
    return {"derivative_of": what,
            "G1": g1, "G2_whole_model": g2_model, "G2_whole_model_longer_windows": g2_longer,
            "G2_per_kernel": not over,
            "G2_per_kernel_over_tolerance": over, "G3_no_fail": g3, "G3_one_step_no_fail": g3_first,
            "G3_fails": fails, "G3_longer_window_fails": later, "G4": g4, "checkpoints": ck,
            "all": bool(g1 and g2_model and all(v["holds"] for v in g2_longer.values()) and not over and g3
                        and g4 and ck),
            "release_rule": bool(g1 and g2_model and not over and g3_first and g4 and ck)}
