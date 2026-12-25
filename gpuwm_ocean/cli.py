# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""gpuwm-ocean: the command line.

    gpuwm-ocean run --grid idealized-5deg --days 2 --out run5 --maps
    gpuwm-ocean adjoint-test --grid idealized-5deg --json receipt.json
    gpuwm-ocean sensitivity --grid idealized-5deg --steps 6 --response sst:35,60,300,350 --out sens
    gpuwm-ocean fetch --date 2026-11-08
    gpuwm-ocean init --date 2026-11-08 --res 1 --out case1
    gpuwm-ocean run --case case1 --days 1 --out run1 --maps
    gpuwm-ocean real --date 2025-11-08 --days 30 --out month1      (fetch, build, run, maps)
    gpuwm-ocean run --restart month1/restart.npz --days 30 --out month2   (continue a run, to the byte)
    gpuwm-ocean doctor                                             (can a run start here?)

The air of a real case: the analysed air (NOAA GFS every 6 hours through the run, prescribed;
fetch and init take it for --days days, default 30), the default since 0.1.2; --air standin runs
the single-level slab relaxed to the start day's air instead (the air of 0.1.1, of the idealized
grids and of adjoint-test and sensitivity).

The forward: run and real take the fast forward path (fused float64 kernels and CUDA graphs),
the default since 0.1.1 (docs/options.md); one line on stderr names the forward a run takes:
    GPUWM_OCEAN_FAST=0        (environment) run and real take the reference kernels, the
                              forward of 0.1.0; the forecast differs from the default at round-off
    --strict, --smooth-forward
                              take the reference kernels by themselves (one line on stderr
                              says so); GPUWM_OCEAN_FAST=1 with either is refused by name

Experimental opt-ins (all off by default):
    --param NAME=VALUE        a named model parameter (gpuwm-ocean params lists them)
    --tuned                   every parameter at its 'tuned' value (see docs/options.md)
    --regularise limiter,ice_ramps
                              the tangent-linear and adjoint use the smoothed kernels'
                              derivative; the forecast is untouched (kpp only with
                              --smooth-forward: refused alone, docs/options.md says why)
    --smooth-forward          the forecast runs the smoothed kernels too (it changes)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

FP32_REFUSAL = ("float32 is refused: its salt budget does not close. gpuwm-ocean runs in float64 only. In "
                "float32 the vertical tracer solve gains salt (a year on the idealized 1-degree grid gained "
                "8.5 times the surface salt flux); the later source's salinity-anomaly solve and column fixer "
                "cut the vertical-step drift to 0.43 % of the surface salt flux, but its horizontal step still "
                "loses salt at the same size, so the budget still does not close. float64 closes the vertical "
                "heat and salt budgets to round-off.")


NO_CUPY = ("gpuwm-ocean runs on a CUDA card through CuPy, and CuPy is not installed. Install the card "
           "extra (CUDA 13; docs/install.md):")
NO_CARD = "gpuwm-ocean runs on a CUDA card, and none can be used here"


def _need_card() -> None:
    """Stop before any work when the model cannot run here: no CuPy, or no usable CUDA card."""
    try:
        import cupy
    except ImportError:
        from . import distribution_name
        print(f'{NO_CUPY} pip install "{distribution_name()}[gpu-cu13]"', file=sys.stderr)
        raise SystemExit(2) from None
    try:
        n = cupy.cuda.runtime.getDeviceCount()
    except Exception as exc:  # the driver or the CUDA runtime is missing or too old
        print(f"{NO_CARD}: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    if n < 1:
        print(f"{NO_CARD}: the CUDA runtime reports no device.", file=sys.stderr)
        raise SystemExit(2)


def _spec(args) -> dict:
    spec = {"options": {}}
    if getattr(args, "case", None):
        spec["case_dir"] = str(Path(args.case).resolve())
    else:
        spec["grid"] = args.grid or "idealized-5deg"
        if args.data:
            spec["data_dir"] = str(Path(args.data).resolve())
    if getattr(args, "atm_mesh", None):
        spec["atm_mesh"] = str(Path(args.atm_mesh).resolve())
    if getattr(args, "strict", False):
        spec["options"]["strict"] = True
    if getattr(args, "case", None) and getattr(args, "air", None):
        spec["options"]["air"] = args.air
    params = {}
    if getattr(args, "tuned", False):
        from .params import tuned_values
        params.update(tuned_values())
    for item in getattr(args, "param", None) or ():
        name, eq, value = item.partition("=")
        if not eq:
            raise SystemExit(f"--param wants NAME=VALUE, got {item!r}")
        params[name.strip()] = float(value)
    if params:
        from .params import resolve
        try:
            resolve(params)
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
        spec["options"]["params"] = params
    reg = getattr(args, "regularise", None)
    if reg:
        from .params import check_regularise
        try:
            spec["options"]["regularise"] = list(check_regularise(reg.split(",")))
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
    if getattr(args, "smooth_forward", False):
        if not reg:
            raise SystemExit("--smooth-forward needs --regularise (which kernels to smooth)")
        spec["options"]["smooth_forward"] = True
    runoff = getattr(args, "runoff", None)
    if runoff:
        # "off" turns a case's runoff off; a table's name or path turns it on (rivers.py)
        if runoff.lower() != "off":
            from .rivers import resolve
            try:
                resolve(runoff)
            except ValueError as exc:
                raise SystemExit(f"--runoff: {exc}") from None
        spec["options"]["runoff"] = runoff
    if reg:
        from .params import check_combination
        try:
            check_combination(spec["options"]["regularise"], spec["options"].get("smooth_forward", False))
        except ValueError as exc:
            raise SystemExit(f"--regularise: {exc}") from None
    return spec


def _add_model_args(p):
    g = p.add_mutually_exclusive_group()
    g.add_argument("--grid", default=None, choices=("idealized-5deg", "idealized-1deg"),
                   help="an idealized test grid (default idealized-5deg)")
    g.add_argument("--case", help="a real-Earth case folder made by 'gpuwm-ocean init'")
    p.add_argument("--data", help="folder for cached remapping weights (default ~/.cache/gpuwm-ocean "
                                  "or $GPUWM_OCEAN_DATA)")
    p.add_argument("--atm-mesh", help="an MPAS-format grid file for the air slab instead of the built-in "
                                      "icosahedral mesh (needs netCDF4)")
    p.add_argument("--strict", action="store_true",
                   help="strict numerics (no contraction, IEEE divide and square root): a proof mode")
    p.add_argument("--air", choices=("analysed", "standin"), default=None,
                   help="a real case's air: analysed (the default where the case has it: NOAA GFS every 6 hours "
                        "through the run) or standin (a slab relaxed to the start day's air)")
    p.add_argument("--precision", default="fp64", help="fp64 (the only precision offered; fp32 is refused by name)")
    o = p.add_argument_group("experimental opt-ins (off by default)")
    o.add_argument("--param", action="append", metavar="NAME=VALUE",
                   help="set a named model parameter (repeatable; 'gpuwm-ocean params' lists them)")
    o.add_argument("--tuned", action="store_true",
                   help="every named parameter at its 'tuned' value (--param still overrides)")
    o.add_argument("--regularise", metavar="FAMILIES",
                   help="comma list of kpp, limiter, ice_ramps: the derivative uses the smoothed kernels")
    o.add_argument("--smooth-forward", action="store_true",
                   help="also run the smoothed kernels in the forecast (the forecast changes)")
    o.add_argument("--runoff", metavar="TABLE",
                   help="river runoff from a river table (dai2017, or a table's path), or 'off'; "
                        "default: as the case was built (init --runoff); the forecast changes")


def _check_case(args):
    """A case built by an older grid program is refused by name before anything else."""
    if getattr(args, "case", None):
        from .grid import check_grid_program
        check_grid_program(Path(args.case))


#: why a forecast run of a case without its analysed air is refused
STANDIN_REFUSAL = (
    "{case} has no analysed air (air.npz; a case built by 0.1.1, or by init --days 0), so this run would take "
    "the stand-in air, which warms the sea: its air slab keeps the heat and water the sea gives it and its "
    "wind falls by half, so the sea's latent heat loss falls by half (a 1 degree month from 2025-11-08 ended "
    "2.6 K warmer than NOAA's analysis). Build the case again (gpuwm-ocean init, which takes the analysed air for "
    "--days days), or run the stand-in by name: --air standin.")


def _check_air(args):
    """A forecast run of a real case with the slab's air only by name (``--air standin``); the
    derivative tools run the stand-in air and refuse --air analysed by name. Before card work."""
    case = getattr(args, "case", None)
    if not case:
        if getattr(args, "air", None) == "analysed":
            print("--air analysed needs a real case (--case): the idealized grids have the stand-in air only",
                  file=sys.stderr)
            raise SystemExit(2)
        return
    if getattr(args, "derivative", False):
        if args.air == "analysed":
            print(f"{args.cmd} runs the stand-in air (its runs restart from saved states, and the stand-in has no "
                  "clock); --air analysed is refused here", file=sys.stderr)
            raise SystemExit(2)
        return
    if args.air is None and not (Path(case) / "air.npz").exists():
        import numpy as np
        with np.load(Path(case) / "start.npz") as z:
            has_air = "air_T_atm" in z.files
        if has_air:
            print(STANDIN_REFUSAL.format(case=case), file=sys.stderr)
            raise SystemExit(2)


def _check_air_days(model, steps: int):
    """The run must end inside the case's analysed air (refused by name, before the run)."""
    tab = getattr(model, "air_table", None)
    t0 = float(getattr(model, "time_s", 0.0) or 0.0)      # a continued run starts at its restart's clock
    if tab is not None and t0 + steps * model.dt > tab.end_s + 1e-6:
        print(f"the case's analysed air covers {tab.end_s / 86400.0:g} days and this run would end at day "
              f"{(t0 + steps * model.dt) / 86400.0:g}: build the case with more (gpuwm-ocean init --days N, or "
              "real --air-days N), or run the stand-in air (--air standin)", file=sys.stderr)
        raise SystemExit(2)


def _check_precision(args):
    if args.precision.lower() not in ("fp64", "float64"):
        print(FP32_REFUSAL, file=sys.stderr)
        raise SystemExit(2)


def _check_fast(args):
    """Before any card work: GPUWM_OCEAN_FAST must be readable, and asking for the fast forward
    path with --strict or --smooth-forward is refused by name."""
    from . import fast_forward as F
    try:
        a = F.asked()
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2) from None
    strict = getattr(args, "strict", False)
    smooth = getattr(args, "smooth_forward", False)
    if a and strict:
        print(F.STRICT_REFUSAL, file=sys.stderr)
        raise SystemExit(2)
    if a and smooth:
        print(F.SMOOTH_REFUSAL, file=sys.stderr)
        raise SystemExit(2)


def _say_forward(args) -> None:
    """One line on stderr naming the forward ``run`` and ``real`` take, whatever selected it."""
    from . import fast_forward as F
    print(F.forward_line(strict=getattr(args, "strict", False), smooth=getattr(args, "smooth_forward", False)),
          file=sys.stderr, flush=True)


def _set_verbose(args) -> None:
    if getattr(args, "verbose", False):
        from . import plots
        plots.VERBOSE = True


def _prepare(model) -> float:
    """Make the fast forward path ready before the clock starts; say so when it compiled its
    kernels (a first run on this card). Returns the seconds it took (0 for the reference kernels)."""
    from . import fast_forward as F
    rep = model.prepare()
    if rep is None:
        return 0.0
    line = F.first_run_line(rep)
    if line:
        print(line, file=sys.stderr, flush=True)
    return rep["seconds"]


def case_date(model):
    """The real case's date (``case.json``), or None on the idealized grids."""
    case = getattr(model, "case_dir", None)
    if case is None or not (Path(case) / "case.json").exists():
        return None
    return json.loads((Path(case) / "case.json").read_text()).get("date")


def _restart_source(args):
    """The record of ``--restart`` (refused by name when it is not a restart this release reads),
    with --case or --grid taken from it when neither is given; None without --restart."""
    if not getattr(args, "restart", None):
        return None
    from . import restart as RS
    try:
        meta = RS.read_meta(args.restart)
    except RS.RestartRefused as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2) from None
    if getattr(args, "air", None) is None and meta["air"].get("mode") == "standin" and meta["grid"].get("case_dir"):
        args.air = "standin"          # a real case run on the slab is continued on the slab
    if not args.case and not args.grid:
        g = meta["grid"]
        if g.get("case_dir"):
            if not (Path(g["case_dir"]) / "grid.bin").exists():
                print(f"--restart {args.restart}: its case folder {g['case_dir']} is not there; give the "
                      "case with --case", file=sys.stderr)
                raise SystemExit(2)
            args.case = g["case_dir"]
        elif g.get("name"):
            args.grid = g["name"]
    return meta


def cmd_run(args) -> int:
    _check_precision(args)
    _check_fast(args)
    meta0 = _restart_source(args)
    _check_case(args)
    _check_air(args)
    _need_card()
    _say_forward(args)
    _set_verbose(args)
    from .ad.spec import build_model
    from .ad.fd_worker import state_hash
    from .model import budgets
    from . import restart as RS
    model = build_model(_spec(args))
    date = case_date(model)
    step0 = 0
    if meta0 is not None:
        try:
            s0, meta0 = RS.load(args.restart, model)
        except RS.RestartRefused as exc:
            print(str(exc), file=sys.stderr)
            return 2
        step0 = int(meta0["clock"]["step"])
        date = meta0["clock"]["start"]
    else:
        s0 = model.initial_state()
    steps = args.steps if args.steps is not None else int(round(args.days * 86400.0 / model.dt))
    _check_air_days(model, steps)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    b0 = budgets(model, s0)
    cp = model.cp
    log = []

    per_day = max(1, int(round(86400.0 / model.dt)))

    def every(i, st, fl):
        n = step0 + i   # the step counted from the start of the run's first part
        if args.every and n % args.every == 0:
            b = budgets(model, st)
            b["step"] = n
            log.append(b)
            print(json.dumps(b), flush=True)
        if model.runoff_on and date and n % per_day == 0:
            from .plots import valid_time
            model.set_date(valid_time(date, n * model.dt))   # the rivers' flow of the new day

    setup_s = _prepare(model)
    cp.cuda.Device().synchronize()
    t0 = time.perf_counter()
    end, _ = model.run(s0, steps, every=every if (args.every or (model.runoff_on and date)) else None)
    cp.cuda.Device().synchronize()
    wall = time.perf_counter() - t0
    host = model.to_host(end)
    rep = {"what": "gpuwm-ocean run", "config": model.config(), "steps": steps,
           "simulated_days": steps * model.dt / 86400.0, "wall_s": wall, "setup_s": setup_s,
           "start_step": step0, "end_step": step0 + steps,
           "start": b0, "end": budgets(model, end), "log": log, "end_state_sha256": state_hash(host)}
    if meta0 is not None:
        rep["restart_from"] = {"file": str(Path(args.restart).resolve()), "step": step0,
                               "valid": meta0["clock"]["valid"], "state_sha256": meta0["state_sha256"]}
    if args.maps:
        from .plots import state_maps, valid_time
        d0, d1 = step0 * model.dt / 86400.0, (step0 + steps) * model.dt / 86400.0
        t_start = "start" if step0 == 0 else f"day {d0:g}, from a restart"
        t_end = (f"after {d1:g} day{'' if d1 == 1 else 's'}" if step0 == 0 else f"day {d1:g}")
        rep["maps"] = [str(p) for p in state_maps(model.grid, model.to_host(s0), out / "start", t_start,
                                                  valid_time(date, step0 * model.dt))]
        rep["maps"] += [str(p) for p in state_maps(model.grid, host, out / "end", t_end,
                                                   valid_time(date, (step0 + steps) * model.dt))]
    if args.save:
        import numpy as np
        # the names of a case's start.npz (docs/grids-and-start.md), and the frazil heat
        np.savez(out / "end_state.npz", **RS.start_arrays(host))
    if not args.no_restart:
        rep["restart"] = str(RS.write(out / "restart.npz", model, host, step=step0 + steps, start=date))
    (out / "run.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps({k: rep[k] for k in ("steps", "wall_s", "end_state_sha256", "restart") if k in rep}))
    print(json.dumps(rep["end"]))
    return 0 if rep["end"]["finite"] else 1


def cmd_adjoint_test(args) -> int:
    _check_precision(args)
    _check_case(args)
    args.derivative = True
    _check_air(args)
    _need_card()
    from .ad.gates import adjoint_test
    windows = tuple(int(x) for x in args.windows.split(","))
    spinup = args.spinup_steps
    if spinup is None:  # the spin-ups of the recorded results (docs/adjoint.md)
        spinup = 96 if getattr(args, "case", None) else 1440
    rec = adjoint_test(_spec(args), spinup_steps=spinup, windows=windows, release=args.release,
                       fd=not args.no_fd, mixing=args.mixing, frazil=args.frazil, workdir=args.workdir,
                       log=lambda *a: print(*a, flush=True))
    text = json.dumps(rec, indent=1, default=str)
    if args.json:
        Path(args.json).write_text(text)
    print(json.dumps(rec["verdict"]))
    v = rec["verdict"]
    failed = [k for k in ("G1", "G2_whole_model", "G2_per_kernel", "G4", "checkpoints") if not v[k]]
    if not v["G3_no_fail"]:
        failed.append(f"G3 {({n: f for n, f in v['G3_fails'].items() if f})}")
    if failed:
        print("adjoint-test: failed: " + "; ".join(failed), file=sys.stderr)
    return 1 if failed else 0


def cmd_sensitivity(args) -> int:
    _check_precision(args)
    _check_case(args)
    args.derivative = True
    _check_air(args)
    _need_card()
    _set_verbose(args)
    from .ad.sensitivity import sensitivity
    resp, _, box = args.response.partition(":")
    region = tuple(float(x) for x in box.split(",")) if box else (35.0, 60.0, 300.0, 350.0)
    if len(region) != 4:
        raise SystemExit("--response NAME[:lat0,lat1,lon0,lon1]")
    rep = sensitivity(_spec(args), steps=args.steps, response=resp, region=region, wrt=args.wrt,
                      spinup_steps=args.spinup_steps, out_dir=args.out, scatter=args.scatter,
                      maps=not args.no_maps, check_cells=args.check_cells, mixing=args.mixing,
                      frazil=args.frazil, slots=args.slots)
    # 3: the finite-difference check refuted the map, or could not judge a value its fixed sizes fail
    # (sensitivity.json says where); no map is drawn then
    return 3 if rep["check"]["outcome"] in ("refuted", "not judgeable") else 0


def cmd_params(args) -> int:
    from .params import PARAMETERS, REGULARISE
    rows = [{"name": p.name, "default": p.default, "tuned": p.tuned, "unit": p.unit, "kernel": p.kernel,
             "meaning": p.meaning} for p in PARAMETERS.values()]
    if args.json:
        print(json.dumps({"parameters": rows, "regularise": {k: list(v[0]) for k, v in REGULARISE.items()}},
                         indent=1))
        return 0
    for r in rows:
        print(f"{r['name']:<20} default {r['default']:<9g} tuned {r['tuned']:<9g} {r['unit']:<9} {r['meaning']}")
    fams = ", ".join(k + " (" + "/".join(v[0]) + ")" for k, v in REGULARISE.items())
    print("smoothed variants (--regularise): " + fams)
    return 0


def cmd_real(args) -> int:
    """Fetch the public inputs, build the case, run it, draw maps along the way."""
    _check_precision(args)
    _check_fast(args)
    _need_card()          # before a gigabyte of downloads, not after
    _say_forward(args)
    _set_verbose(args)
    from .grid import refuse_res
    refuse_res(float(args.res))
    from .data.fetch import fetch
    from .data.case import build_case
    from .grid import default_dir
    from .ad.spec import build_model
    from .ad.fd_worker import state_hash
    from .model import budgets
    from .plots import state_maps, valid_time
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = Path(args.data or (default_dir() / "data"))
    t0 = time.perf_counter()
    m = fetch(args.date, data)
    standin = args.air == "standin"
    air_days = max(float(args.days), float(args.air_days or 0.0))
    if not standin:
        from .data import air as A
        A.fetch(args.date, air_days, data)
    t_fetch = time.perf_counter() - t0
    case = out / "case"
    if not (case / "start.npz").exists() or (not standin and _air_days(case) < air_days):
        build_case(args.date, args.res, data, case, air_days=0.0 if standin else air_days)
    t_case = time.perf_counter() - t0 - t_fetch
    args.case = str(case)
    model = build_model(_spec(args))
    steps_per_day = int(round(86400.0 / model.dt))
    steps = int(round(args.days * steps_per_day))
    _check_air_days(model, steps)
    every_maps = int(round(args.maps_every * steps_per_day)) if args.maps_every else steps
    cp = model.cp
    s0 = model.initial_state()
    maps = [str(p) for p in state_maps(model.grid, model.to_host(s0), out / "day000", "start",
                                       valid_time(args.date, 0.0))]
    log = [dict(budgets(model, s0), day=0.0)]

    def every(i, st, fl):
        if i % steps_per_day == 0 and model.runoff_on:
            model.set_date(valid_time(args.date, i * model.dt))   # the rivers' flow of the new day
        if i % steps_per_day == 0:
            b = budgets(model, st)
            b["day"] = i / steps_per_day
            log.append(b)
            print(json.dumps({k: b[k] for k in ("day", "sst_mean_C", "ice_area_m2", "max_speed_m_s", "finite")}),
                  flush=True)
        if i % every_maps == 0 or i == steps:
            d = i * model.dt / 86400.0
            maps.extend(str(p) for p in state_maps(model.grid, model.to_host(st), out / f"day{int(round(d)):03d}",
                                                   f"day {d:g}", valid_time(args.date, i * model.dt)))

    setup_s = _prepare(model)
    cp.cuda.Device().synchronize()
    t1 = time.perf_counter()
    end, _ = model.run(s0, steps, every=every)
    cp.cuda.Device().synchronize()
    wall = time.perf_counter() - t1
    host = model.to_host(end)
    rep = {"what": "gpuwm-ocean real", "date": args.date, "res_deg": float(args.res), "days": args.days,
           "steps": steps, "config": model.config(), "fetch_s": t_fetch, "case_s": t_case, "setup_s": setup_s,
           "run_wall_s": wall, "inputs": {"files": len(m["files"]), "oisst": m.get("oisst_kind")}, "log": log,
           "maps": maps, "end_state_sha256": state_hash(host)}
    if not args.no_restart:
        from . import restart as RS
        rep["restart"] = str(RS.write(out / "restart.npz", model, host, step=steps, start=args.date))
    (out / "real.json").write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps({"steps": steps, "run_wall_s": round(wall, 2), "maps": maps,
                      **({"restart": rep["restart"]} if "restart" in rep else {})}))
    return 0 if log[-1]["finite"] else 1


def _air_days(case: Path) -> float:
    """Days of analysed air a case holds (0 without its air table)."""
    import numpy as np
    p = Path(case) / "air.npz"
    if not p.exists():
        return 0.0
    with np.load(p) as z:
        return float(z["t_s"][-1]) / 86400.0


def cmd_fetch(args) -> int:
    from .data.fetch import fetch
    from .grid import default_dir
    data = args.data or (default_dir() / "data")
    m = fetch(args.date, data, include_gfs=not args.ocean_only, analysis=args.analysis, woa_months=args.woa_months)
    out = {"date": m["date"], "files": len(m["files"]), "oisst": m.get("oisst_kind")}
    if not args.ocean_only and args.days > 0:
        from .data import air as A
        out["air"] = A.fetch(args.date, args.days, data)["kinds"]
    print(json.dumps(out))
    return 0


def cmd_init(args) -> int:
    from .data.case import build_case
    from .grid import default_dir
    rep = build_case(args.date, args.res, args.data or (default_dir() / "data"), args.out,
                     include_air=not args.ocean_only, rx0_max=args.rx0_max, start=args.start,
                     surface=args.surface,
                     polar_cap_lat=args.polar_cap_lat, h_min=args.h_min, air_days=args.days)
    if args.runoff:
        from . import rivers
        from .grid import load_real
        try:
            rivers.resolve(args.runoff)
        except ValueError as exc:
            raise SystemExit(f"--runoff: {exc}") from None
        r = rivers.write_case(args.out, load_real(Path(args.out) / "grid.bin"), args.runoff)
        rep["runoff"] = {k: r[k] for k in ("table", "rivers_placed", "rivers_dropped", "annual_km3_placed",
                                           "annual_km3_dropped")}
        (Path(args.out) / "case.json").write_text(json.dumps(rep, indent=2))
        print(json.dumps({"runoff": rep["runoff"]}))
    print(json.dumps({k: rep[k] for k in ("date", "res_deg", "wet_cells", "nz", "mesh", "ice_area_1e12_m2")}))
    return 0


def cmd_doctor(args) -> int:
    from .doctor import main as doctor_main
    return doctor_main(args)


def build_parser() -> argparse.ArgumentParser:
    from . import __version__
    ap = argparse.ArgumentParser(prog="gpuwm-ocean", description=(
        "Experimental differentiable ocean and sea-ice model on the GPU (float64). A real case is driven by "
        "NOAA GFS analysed air through its run; the idealized grids by a single-level air slab. Not a "
        "forecast model."))
    ap.add_argument("--version", action="version", version=f"gpuwm-ocean {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    from .bench import add_parsers as _bench_parsers
    _bench_parsers(sub)          # bench and report (docs/benchmarks.md)

    p = sub.add_parser("run", help="run the coupled model")
    _add_model_args(p)
    t = p.add_mutually_exclusive_group(required=True)
    t.add_argument("--days", type=float)
    t.add_argument("--steps", type=int)
    p.add_argument("--out", required=True)
    p.add_argument("--maps", action="store_true",
                   help="draw start and end maps (SST, current speed, ice concentration and thickness, sea level) "
                        "with gpuwm's Rust renderer")
    p.add_argument("--save", action="store_true",
                   help="also write the end state as end_state.npz, under the names of a case's start.npz "
                        "(docs/grids-and-start.md)")
    p.add_argument("--every", type=int, default=0,
                   help="print budgets every N steps (counted from the start of the run's first part)")
    p.add_argument("--restart", metavar="FILE",
                   help="continue from a restart file (restart.npz, which run and real write): --days or --steps "
                        "more; the case or grid is the restart's unless --case or --grid is given")
    p.add_argument("--no-restart", action="store_true", help="do not write restart.npz")
    p.add_argument("--verbose", action="store_true",
                   help="show the renderer's own lines for each map (by default one line for each batch)")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("adjoint-test", help="check the tangent-linear and adjoint (G1 to G4, checkpoints)")
    _add_model_args(p)
    p.add_argument("--windows", default="1,6", help="window lengths in steps (default 1,6)")
    p.add_argument("--spinup-steps", type=int, default=None,
                   help="steps run from the start before the checks (default 1440 on an idealized grid, "
                        "96 on a real case: the spin-ups of the results in docs/adjoint.md)")
    p.add_argument("--release", action="store_true",
                   help="the release-cut size: every field, random and smooth directions, 15 sizes")
    p.add_argument("--no-fd", action="store_true", help="skip the finite-difference (Taylor) tests")
    p.add_argument("--mixing", default="exact", choices=("exact", "held"),
                   help="KPP mixing in the derivative: exact (default) or held (approximate: the "
                        "mixing coefficients and boundary-layer depth held at the run's values)")
    p.add_argument("--frazil", default="exact", choices=("exact", "held"),
                   help="frazil heat in the derivative: exact (default) or held (approximate)")
    p.add_argument("--workdir")
    p.add_argument("--json", help="write the receipt here")
    p.set_defaults(fn=cmd_adjoint_test)

    p = sub.add_parser("sensitivity", help="gradient of a response with respect to the starting state")
    _add_model_args(p)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--response", default="sst:35,60,300,350",
                   help="sst|sss|ice_conc|air_T|ocean_heat[:lat0,lat1,lon0,lon1] (default sst:35,60,300,350)")
    p.add_argument("--wrt", default="ocean/T", help="field to map, group/name (default ocean/T)")
    p.add_argument("--spinup-steps", type=int, default=0)
    p.add_argument("--scatter", default="atomic", choices=("atomic", "deterministic"))
    p.add_argument("--check-cells", type=int, default=3,
                   help="largest map values checked by finite differences of the forward model, beside "
                        "the check along the whole gradient (default 3); a refuted map is not drawn and "
                        "the command exits 3")
    p.add_argument("--mixing", default="exact", choices=("exact", "held"),
                   help="KPP mixing in the derivative: exact (default) or held (approximate: the "
                        "mixing coefficients and boundary-layer depth held at the run's values)")
    p.add_argument("--frazil", default="exact", choices=("exact", "held"),
                   help="frazil heat in the derivative: exact (default) or held (approximate)")
    p.add_argument("--slots", type=int, default=None,
                   help="keep at most this many states and recompute the rest (checkpointed adjoint), "
                        "for windows whose recording does not fit on the card (default: record all)")
    p.add_argument("--no-maps", action="store_true")
    p.add_argument("--verbose", action="store_true",
                   help="show the renderer's own lines for each map (by default one line for each batch)")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_sensitivity)

    p = sub.add_parser("real", help="one command: fetch the public inputs, build a real-Earth case, run, draw maps")
    _add_model_args(p)
    p.add_argument("--date", required=True, help="start day, YYYY-MM-DD (00 UTC)")
    p.add_argument("--res", default="1", choices=("1", "0.5", "0.25"))
    p.add_argument("--days", type=float, default=30.0)
    p.add_argument("--air-days", type=float, default=None,
                   help="days of analysed air the case holds (default --days); more lets run --restart continue "
                        "the run past --days")
    p.add_argument("--maps-every", type=float, default=10.0, help="days between maps (default 10)")
    p.add_argument("--out", required=True)
    p.add_argument("--no-restart", action="store_true",
                   help="do not write restart.npz (gpuwm-ocean run --restart continues from it)")
    p.add_argument("--verbose", action="store_true",
                   help="show the renderer's own lines for each map (by default one line for each batch)")
    p.set_defaults(fn=cmd_real)

    p = sub.add_parser("doctor", help="can a run start here: the card, driver, versions, kernels, card memory "
                                      "against each grid's need, the data folder, the forward a run would take")
    p.add_argument("--json", action="store_true", help="the items as JSON")
    p.add_argument("--data", help="the data folder fetch uses (default ~/.cache/gpuwm-ocean/data)")
    p.set_defaults(fn=cmd_doctor)

    p = sub.add_parser("params", help="list the named model parameters and smoothed variants")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_params)

    p = sub.add_parser("fetch", help="download the public NOAA data a real-Earth case needs")
    p.add_argument("--date", required=True, help="start day, YYYY-MM-DD (00 UTC)")
    p.add_argument("--data", help="data folder (default ~/.cache/gpuwm-ocean/data)")
    p.add_argument("--ocean-only", action="store_true",
                   help="download ETOPO 2022, WOA23 and OISST v2.1 only (skip GFS slab files for coupled runs); "
                        "WOA23 then includes the salinity of all twelve months, which gpuwm-global's tripolar "
                        "ocean start reads")
    p.add_argument("--woa-months", choices=("start", "salinity", "all"), default=None,
                   help="which WOA23 months to fetch: start (the start's month and the annual mean, the default), "
                        "salinity (also every month's salinity, about 53 MB each: gpuwm-global's tripolar ocean "
                        "start; the default with --ocean-only) or all (also every month's temperature: "
                        "gpuwm-global's 1 degree ocean start)")
    p.add_argument("--days", type=float, default=30.0,
                   help="also fetch the analysed air for this many days from the start (default 30; 0 for none): "
                        "the GFS 00 UTC cycle of each day, or the newest cycle's forecast for days not yet analysed")
    p.add_argument("--analysis", choices=("rtofs",), default=None,
                   help="also fetch an ocean analysis of the day: rtofs, NOAA's global RTOFS nowcast "
                        "(about 6 GB, converted and removed), for 'init --start rtofs'")
    p.set_defaults(fn=cmd_fetch)

    p = sub.add_parser("init", help="build a real-Earth case (grid and start) from fetched data")
    p.add_argument("--date", required=True)
    p.add_argument("--res", required=True, choices=("1", "0.5", "0.25"))
    p.add_argument("--data", help="data folder used by fetch")
    p.add_argument("--out", required=True)
    p.add_argument("--ocean-only", action="store_true",
                   help="build ocean + sea-ice start without the GFS air (for a host atmosphere that drives the ocean "
                        "through the coupling interface)")
    p.add_argument("--rx0-max", type=float, default=None,
                   help="slope limit rx0 = |dH| / (H1 + H2) of the sea floor (default 0.10 at 0.25 degree, 0.20 at 1 and 0.5 degree)")
    p.add_argument("--polar-cap-lat", type=float, default=82.0,
                   help="close polar cap poleward of this latitude in degrees (default 82.0)")
    p.add_argument("--h-min", type=float, default=None, metavar="M",
                   help="the shallowest wet column in metres (default 10; 100 before grid program 6)")
    p.add_argument("--runoff", metavar="TABLE",
                   help="experimental, off by default: river runoff into the ocean from a river table "
                        "(dai2017: the Dai and Trenberth river mouths, CC BY 4.0; or a table's path), placed "
                        "on this grid into runoff.npz; runs of the case then have it (run --runoff off removes it)")
    p.add_argument("--days", type=float, default=30.0,
                   help="days of analysed air the case holds (default 30; its runs may be as long; 0: none, the "
                        "case then runs the stand-in air only, by name)")
    p.add_argument("--start", choices=("woa", "rtofs"), default="woa",
                   help="woa (default): WOA23 climatology under the day's OISST, at rest; rtofs: the day's "
                        "RTOFS ocean analysis (temperature, salinity, currents, sea level, sea ice)")
    p.add_argument("--surface", choices=("oisst", "rtofs"), default="oisst",
                   help="oisst (default): the day's OISST blended into the top of the start (30 m e-folding, "
                        "the same rule for both starts); rtofs: with --start rtofs, keep the analysis's own "
                        "surface (an independent day-0 check against OISST)")
    p.set_defaults(fn=cmd_init)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
