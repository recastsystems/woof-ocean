# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The benchmark recipes and their receipts (docs/benchmarks.md).

    gpuwm-ocean bench --list
    gpuwm-ocean bench forward-1deg-30d --out b1      (fetch, build the case, run; each timed apart)
    gpuwm-ocean report b1/receipt.json               (the figures, read from the receipt)

A recipe is a JSON file in ``gpuwm_ocean/recipes/`` (or any path): a real case (date,
resolution, start, air) and what to run on it, a forward run of so many days or the adjoint
test. ``bench`` runs it with the package's defaults (the switches in force are written down, not
set) and writes ``receipt.json``: the cards, the steps, the time of every stage, the figures a
paper quotes (warm step, simulated years per day, forecast-and-output minutes, peak card memory,
output bytes) and the package's version and source. ``report`` prints those figures from the
receipt; it computes nothing of its own.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
import time

RECIPE_DIR = Path(__file__).resolve().parent / "recipes"
#: the receipt's format
SCHEMA = "gpuwm-ocean.bench.v1"
#: the year of "simulated years per day"
DAYS_PER_YEAR = 365.25
KINDS = ("forward", "adjoint-test")
RESOLUTIONS = ("1", "0.25")
AIRS = ("analysed", "standin")
STARTS = ("woa", "rtofs")

#: the keys a recipe may hold (anything else is refused: a misspelt key would be ignored)
_TOP = {"name", "kind", "title", "case", "run", "adjoint"}
_CASE = {"date", "res", "start", "air"}
_RUN = {"days", "warmup_steps", "output_every_days", "end_state"}
_ADJ = {"spinup_steps", "windows", "release"}
#: the surface fields a forward run writes at each output time (float32, 2-D)
OUTPUT_FIELDS = (("sst", "ocean", "T", 0), ("sss", "ocean", "S", 0), ("u", "ocean", "u", 0),
                 ("v", "ocean", "v", 0), ("eta", "ocean", "eta", None), ("hbl", "ocean", "hbl", None),
                 ("ice_conc", "ice", "ice_conc", None), ("ice_vol", "ice", "ice_vol", None))


# -- recipes -----------------------------------------------------------------------
def recipe_names() -> list[str]:
    """The recipes this package ships, by name."""
    return sorted(p.stem for p in RECIPE_DIR.glob("*.json"))


def load_recipe(name_or_path) -> dict:
    """A shipped recipe by name, or a recipe file by path; checked (:func:`check_recipe`)."""
    p = Path(name_or_path)
    if not (p.suffix == ".json" and p.is_file()):
        p = RECIPE_DIR / f"{name_or_path}.json"
        if not p.is_file():
            raise ValueError(f"no recipe {name_or_path!r}: the shipped recipes are {', '.join(recipe_names())} "
                             "(or give a recipe file's path)")
    recipe = json.loads(p.read_text(encoding="utf-8"))
    check_recipe(recipe)
    return recipe


def check_recipe(r: dict) -> None:
    """Refuse a recipe that would not run as written (ValueError naming what is wrong)."""
    def unknown(have, allowed, where):
        extra = sorted(set(have) - allowed)
        if extra:
            raise ValueError(f"recipe {r.get('name')!r}: unknown key(s) in {where}: {extra}")

    unknown(r, _TOP, "the recipe")
    for k in ("name", "kind", "title", "case"):
        if k not in r:
            raise ValueError(f"recipe {r.get('name')!r}: {k!r} is missing")
    if r["kind"] not in KINDS:
        raise ValueError(f"recipe {r['name']!r}: kind must be one of {KINDS}, got {r['kind']!r}")
    c = r["case"]
    unknown(c, _CASE, "case")
    try:
        _dt.date.fromisoformat(c.get("date", ""))
    except ValueError:
        raise ValueError(f"recipe {r['name']!r}: case.date must be YYYY-MM-DD, got {c.get('date')!r}") from None
    if c.get("res") not in RESOLUTIONS:
        raise ValueError(f"recipe {r['name']!r}: case.res must be one of {RESOLUTIONS}, got {c.get('res')!r}")
    if c.get("start", "woa") not in STARTS:
        raise ValueError(f"recipe {r['name']!r}: case.start must be one of {STARTS}")
    if c.get("air", "analysed") not in AIRS:
        raise ValueError(f"recipe {r['name']!r}: case.air must be one of {AIRS}")
    if r["kind"] == "forward":
        if "run" not in r or "adjoint" in r:
            raise ValueError(f"recipe {r['name']!r}: a forward recipe has 'run' and no 'adjoint'")
        unknown(r["run"], _RUN, "run")
        days = r["run"].get("days")
        if not (isinstance(days, (int, float)) and days > 0):
            raise ValueError(f"recipe {r['name']!r}: run.days must be a number of days above 0")
        w = r["run"].get("warmup_steps", 12)
        if not (isinstance(w, int) and w >= 1):
            raise ValueError(f"recipe {r['name']!r}: run.warmup_steps must be a whole number of steps, 1 or more")
        o = r["run"].get("output_every_days", 1)
        if not (isinstance(o, (int, float)) and o >= 0):
            raise ValueError(f"recipe {r['name']!r}: run.output_every_days must be 0 (none) or more")
    else:
        if "adjoint" not in r or "run" in r:
            raise ValueError(f"recipe {r['name']!r}: an adjoint-test recipe has 'adjoint' and no 'run'")
        unknown(r["adjoint"], _ADJ, "adjoint")
        if c.get("air", "standin") != "standin":
            raise ValueError(f"recipe {r['name']!r}: adjoint-test runs the stand-in air (case.air 'standin')")
        win = r["adjoint"].get("windows", [1, 6])
        if not (isinstance(win, list) and win and all(isinstance(x, int) and x > 0 for x in win)):
            raise ValueError(f"recipe {r['name']!r}: adjoint.windows must be a list of step counts")


def describe_case(r: dict) -> str:
    c = r["case"]
    res = "1 degree" if c["res"] == "1" else f"{c['res']} degree"
    air = c.get("air", "analysed" if r["kind"] == "forward" else "standin")
    return f"{res} real case of {c['date']} ({c.get('start', 'woa')} start, {air} air)"


# -- small figures ---------------------------------------------------------------
def sypd(simulated_s: float, wall_s: float) -> float:
    """Simulated years per day of wall time (a year of 365.25 days)."""
    return (simulated_s / 86400.0 / DAYS_PER_YEAR) / (wall_s / 86400.0)


def package_identity() -> dict:
    """The package's name and version, the commit when it runs from a git checkout, and the
    sha256 of its own files (the same for every install of one build)."""
    from . import __version__, distribution_name
    pkg = Path(__file__).resolve().parent
    h = hashlib.sha256()
    n = 0
    for p in sorted(pkg.rglob("*")):
        rel = p.relative_to(pkg)
        if not p.is_file() or {"__pycache__", "libexec"} & set(rel.parts) or p.suffix in (".pyc", ".so"):
            continue
        h.update(rel.as_posix().encode() + b"\0")
        h.update(p.read_bytes())
        n += 1
    ident = {"name": distribution_name(), "version": __version__, "package_files": n,
             "package_files_sha256": h.hexdigest(), "commit": None, "checkout_changed": None}
    if (pkg.parent / ".git").exists():
        try:
            ident["commit"] = subprocess.run(["git", "-C", str(pkg.parent), "rev-parse", "HEAD"], text=True,
                                             capture_output=True, timeout=20).stdout.strip() or None
            st = subprocess.run(["git", "-C", str(pkg.parent), "status", "--porcelain", "--untracked-files=no"],
                                text=True, capture_output=True, timeout=20).stdout
            ident["checkout_changed"] = bool(st.strip())
        except (OSError, subprocess.SubprocessError):
            pass
    return ident


def switches_in_force() -> dict:
    """The package's environment switches as set for this run (unset ones are left out)."""
    keep = ("GPUWM_", "CUPY_")
    return {k: v for k, v in sorted(os.environ.items()) if k.startswith(keep)}


def software() -> dict:
    out = {"python": platform.python_version()}
    try:
        import numpy
        out["numpy"] = numpy.__version__
    except ImportError:  # pragma: no cover
        pass
    try:
        from importlib.metadata import version
        out["gpuwm"] = version("gpuwm")
    except Exception:
        out["gpuwm"] = None
    try:
        import cupy as cp
        out["cupy"] = cp.__version__
        out["cuda_runtime"] = cp.cuda.runtime.runtimeGetVersion()
        out["cuda_driver"] = cp.cuda.runtime.driverGetVersion()
    except Exception:
        pass
    return out


def cards() -> list[dict]:
    """The card the run is on (the current device), as the driver names it."""
    import cupy as cp
    dev = cp.cuda.Device()
    p = cp.cuda.runtime.getDeviceProperties(dev.id)
    name = p["name"].decode() if isinstance(p["name"], bytes) else str(p["name"])
    return [{"index": int(dev.id), "name": name, "memory_mib": int(p["totalGlobalMem"]) // 2 ** 20,
             "compute_capability": f"{p['major']}.{p['minor']}", "sm": f"sm_{p['major']}{p['minor']}",
             "visible_cards": int(cp.cuda.runtime.getDeviceCount())}]


class MemoryWatch:
    """The card's memory in use (all processes) and the CuPy pool this process holds, sampled
    in a thread every ``every`` seconds between :meth:`start` and :meth:`stop`; :meth:`sample`
    takes one reading at once."""

    def __init__(self, every: float = 0.25) -> None:
        import cupy as cp
        self.cp, self.every = cp, every
        self.dev = cp.cuda.Device().id
        self.peak_used = 0
        self.peak_pool = 0
        self._stop = threading.Event()
        self._thread = None

    def sample(self) -> int:
        cp = self.cp
        with cp.cuda.Device(self.dev):
            free, total = cp.cuda.runtime.memGetInfo()
        used = int(total - free)
        self.peak_used = max(self.peak_used, used)
        self.peak_pool = max(self.peak_pool, int(cp.get_default_memory_pool().total_bytes()))
        return used

    def _loop(self) -> None:
        while not self._stop.wait(self.every):
            self.sample()

    def start(self) -> None:
        self.sample()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self.sample()


def _mib(b: int) -> float:
    return round(b / 2 ** 20, 1)


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _tree_bytes(path: Path) -> tuple[int, int]:
    files = [p for p in Path(path).rglob("*") if p.is_file()]
    return len(files), sum(p.stat().st_size for p in files)


# -- the stages ---------------------------------------------------------------------
def prepare(recipe: dict, out: Path, *, data=None, air_days: float = 0.0, log=print) -> dict:
    """Fetch the public inputs and build the case under ``out/case`` (each timed apart). A case
    already there that holds the air the run needs is used again (``init_reused``)."""
    from .cli import _air_days
    from .data.case import build_case
    from .data.fetch import fetch
    from .grid import default_dir
    c = recipe["case"]
    standin = c.get("air", "analysed" if recipe["kind"] == "forward" else "standin") == "standin"
    data = Path(data or (default_dir() / "data"))
    case = out / "case"
    t0 = time.perf_counter()
    fetch(c["date"], data, analysis="rtofs" if c.get("start") == "rtofs" else None, log=log)
    if not standin:
        from .data import air as A
        A.fetch(c["date"], air_days, data, log=log)
    t_fetch = time.perf_counter() - t0
    reused = (case / "start.npz").exists() and (standin or _air_days(case) >= air_days)
    t1 = time.perf_counter()
    if not reused:
        build_case(c["date"], c["res"], data, case, start=c.get("start", "woa"),
                   air_days=0.0 if standin else air_days, log=log)
    return {"fetch_s": t_fetch, "init_s": time.perf_counter() - t1, "init_reused": bool(reused)}


def _spec(case) -> dict:
    """The model of a case folder, or of an idealized test grid named instead (a smoke test of
    the door: ``--case idealized-5deg``)."""
    from .grid import GRIDS
    if str(case) in GRIDS:
        return {"grid": str(case), "options": {}}
    return {"case_dir": str(Path(case).resolve()), "options": {}}


def _write_output(model, state, path: Path) -> int:
    import numpy as np
    arrays = {}
    for name, group, key, level in OUTPUT_FIELDS:
        a = state[group][key]
        a = a[level] if level is not None else a
        arrays[name] = a.get().astype(np.float32)
    np.savez(path, **arrays)
    return path.stat().st_size


def run_forward(recipe: dict, out: Path, case: Path, *, days: float, air: str | None, log=print) -> dict:
    """The forward run of a recipe on ``case``: the model built, ``warmup_steps`` steps timed
    apart (the first run compiles the fast path's kernels and captures its graphs), then the rest
    of the forecast timed, writing the surface fields every ``output_every_days`` and the end
    state. The warm-up steps are part of the forecast: the end state is that of one run of all
    its steps."""
    import numpy as np
    from .ad.fd_worker import state_hash
    from .ad.spec import build_model
    from .cli import _check_air_days
    from .model import budgets
    from .plots import valid_time
    rc = recipe["run"]
    spec = _spec(case)
    if air and "case_dir" in spec:
        spec["options"]["air"] = air
    watch = MemoryWatch()
    before_mib = _mib(watch.sample())
    t0 = time.perf_counter()
    model = build_model(spec)
    cp = model.cp
    steps = int(round(days * 86400.0 / model.dt))
    _check_air_days(model, steps)
    warm = int(rc.get("warmup_steps", 12))
    if steps <= warm:
        raise ValueError(f"{days:g} days is {steps} steps of {model.dt:g} s: no longer than the warm-up of {warm} "
                         "steps, so no step would be timed warm")
    per_day = max(1, int(round(86400.0 / model.dt)))
    o_days = float(rc.get("output_every_days", 1))
    o_every = int(round(o_days * per_day)) if o_days > 0 else 0
    date = recipe["case"]["date"]
    outdir = out / "output"
    outdir.mkdir(parents=True, exist_ok=True)
    s0 = model.initial_state()
    cp.cuda.Device().synchronize()
    t_build = time.perf_counter() - t0
    acc = {"output_s": 0.0, "files": 0, "bytes": 0}

    def every(i, st, fl, offset=0):
        k = i + offset
        if model.runoff_on and k % per_day == 0:
            model.set_date(valid_time(date, k * model.dt))     # the rivers' flow of the new day
        if o_every and k % o_every == 0:
            cp.cuda.Device().synchronize()          # the steps queued so far are the forecast's time
            ta = time.perf_counter()
            acc["bytes"] += _write_output(model, st, outdir / f"day{int(round(k * model.dt / 86400.0)):04d}.npz")
            acc["files"] += 1
            watch.sample()
            acc["output_s"] += time.perf_counter() - ta

    log(f"bench: {steps} steps of {model.dt:g} s, warm-up {warm} steps, forward: {model.config()['forward']}")
    t1 = time.perf_counter()
    s_w, _ = model.run(s0, warm, every=every)
    cp.cuda.Device().synchronize()
    t_warm = time.perf_counter() - t1
    watch.start()        # after the warm-up: no sampling while the fast path captures its graphs
    out_before = acc["output_s"]
    t2 = time.perf_counter()
    end, _ = model.run(s_w, steps - warm, every=lambda i, st, fl: every(i, st, fl, offset=warm))
    cp.cuda.Device().synchronize()
    t_steps = time.perf_counter() - t2
    out_in_steps = acc["output_s"] - out_before     # output written between the timed steps
    watch.stop()
    t3 = time.perf_counter()
    host = model.to_host(end)
    if rc.get("end_state", True):
        p = out / "end_state.npz"
        np.savez(p, **{f"{g}/{k}": v for g in ("ocean", "ice", "air") for k, v in host[g].items()},
                 q_frazil=host["q_frazil"])
        acc["files"] += 1
        acc["bytes"] += p.stat().st_size
    acc["output_s"] += time.perf_counter() - t3
    t_all = time.perf_counter() - t0
    timed = steps - warm
    step_wall = t_steps - out_in_steps
    end_b = budgets(model, end)
    cfg = model.config()
    figures = {
        "steps": steps, "warmup_steps": warm, "timed_steps": timed, "dt_s": model.dt,
        "mean_dt_s": (steps * model.dt) / steps, "simulated_days": steps * model.dt / 86400.0,
        "warm_step_ms": 1000.0 * step_wall / timed,
        "sypd_warm": sypd(timed * model.dt, step_wall),
        "forecast_and_output_min": t_all / 60.0,
        "sypd_forecast_and_output": sypd(steps * model.dt, t_all),
        "model_build_s": t_build, "warmup_s": t_warm, "steps_s": t_steps, "output_s": acc["output_s"],
        "output_in_steps_s": out_in_steps,
        "output_files": acc["files"], "output_bytes": acc["bytes"],
        "peak_device_used_mib": _mib(watch.peak_used), "device_used_before_mib": before_mib,
        "peak_pool_mib": _mib(watch.peak_pool),
        "forward": cfg["forward"], "numerics": cfg["numerics"], "air": cfg["air"],
        "finite": bool(end_b["finite"]),
    }
    return {"figures": figures, "config": cfg, "end": end_b, "end_state_sha256": state_hash(host)}


def run_adjoint(recipe: dict, out: Path, case: Path, *, log=print) -> dict:
    """The adjoint test of a recipe on ``case``, timed, its peak card memory watched; its own
    receipt is written beside (``adjoint-test.json``)."""
    from .ad.gates import adjoint_test
    a = recipe["adjoint"]
    spec = _spec(case)
    watch = MemoryWatch(every=1.0)
    before_mib = _mib(watch.sample())
    watch.start()
    t0 = time.perf_counter()
    rec = adjoint_test(spec, spinup_steps=int(a.get("spinup_steps", 96)), windows=tuple(a.get("windows", [1, 6])),
                       release=bool(a.get("release", True)), workdir=str(out / "work"), log=log)
    wall = time.perf_counter() - t0
    watch.stop()
    (out / "adjoint-test.json").write_text(json.dumps(rec, indent=1, default=str))
    v = rec["verdict"]
    failed = [k for k in ("G1", "G2_whole_model", "G2_per_kernel", "G4", "checkpoints") if not v.get(k)]
    if not v.get("G3_no_fail", True):
        failed.append("G3")
    figures = {"adjoint_test_min": wall / 60.0, "spinup_steps": int(a.get("spinup_steps", 96)),
               "windows": list(a.get("windows", [1, 6])), "release": bool(a.get("release", True)),
               "all": bool(v.get("all")), "release_rule": bool(v.get("release_rule")), "failed": failed,
               "peak_device_used_mib": _mib(watch.peak_used), "device_used_before_mib": before_mib,
               "peak_pool_mib": _mib(watch.peak_pool), "forward": "reference kernels (the derivatives' forward)",
               "numerics": "strict" if os.environ.get("GPUWM_NUMERICS", "") == "strict" else "default"}
    return {"figures": figures, "verdict": v}


def bench(recipe_ref, out, *, data=None, case=None, days=None, air=None, log=print) -> dict:
    """Run a recipe and write ``out/receipt.json`` (returned)."""
    recipe = load_recipe(recipe_ref)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    overrides = {}
    run_days = None
    if recipe["kind"] == "forward":
        run_days = float(recipe["run"]["days"])
        if days is not None:
            overrides["days"] = [run_days, float(days)]
            run_days = float(days)
        if air is not None and air != recipe["case"].get("air", "analysed"):
            if air not in AIRS:
                raise ValueError(f"--air must be one of {AIRS}")
            overrides["air"] = [recipe["case"].get("air", "analysed"), air]
            recipe = json.loads(json.dumps(recipe))
            recipe["case"]["air"] = air
    elif days is not None or air is not None:
        raise ValueError("--days and --air are for forward recipes; adjoint-test runs as its recipe says")
    started = _now()
    if case is None:
        prep = prepare(recipe, out, data=data, air_days=run_days or 0.0, log=log)
        case_dir = out / "case"
        prep["case"] = "built by bench (case/)"
    else:
        case_dir = Path(case)
        prep = {"fetch_s": None, "init_s": None, "init_reused": True, "case": "given (--case)"}
    case_json = json.loads((case_dir / "case.json").read_text()) if (case_dir / "case.json").exists() else {}
    if recipe["kind"] == "forward":
        body = run_forward(recipe, out, case_dir, days=run_days, air=recipe["case"].get("air", "analysed"), log=log)
    else:
        body = run_adjoint(recipe, out, case_dir, log=log)
    card = cards()
    from .grid import GRIDS
    what = f"the {case} test grid (stand-in air)" if str(case) in GRIDS else describe_case(recipe)
    figures = {"recipe": recipe["name"], "kind": recipe["kind"], "case": what,
               "cards": len(card), "layout": f"{len(card)} card, the whole grid on it",
               "card": card[0]["name"], "card_memory_mib": card[0]["memory_mib"],
               "compute_capability": card[0]["compute_capability"],
               "fetch_s": prep["fetch_s"], "init_s": prep["init_s"], "init_reused": prep["init_reused"],
               **body["figures"]}
    ident = package_identity()
    figures.update({"package": ident["name"], "version": ident["version"], "commit": ident["commit"],
                    "package_files_sha256": ident["package_files_sha256"], "switches": switches_in_force(),
                    "overrides": overrides})
    receipt = {"schema": SCHEMA, "what": "gpuwm-ocean bench", "started_utc": started, "ended_utc": _now(),
               "recipe": recipe, "overrides": overrides, "prepare": prep,
               "case": {k: case_json.get(k) for k in ("date", "res_deg", "wet_cells", "nz", "mesh", "start")},
               "cards": card, "software": software(), "package": ident, "switches": switches_in_force(),
               "figures": figures, **{k: v for k, v in body.items() if k != "figures"}}
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2, default=str))
    return receipt


# -- the report ---------------------------------------------------------------------
def _f(x, fmt="{:,.2f}"):
    return "-" if x is None else fmt.format(x)


def report_lines(receipt: dict) -> list[str]:
    """The figures of a receipt as lines of text (nothing is computed here: every number is
    the receipt's own)."""
    if receipt.get("schema") != SCHEMA:
        raise ValueError(f"not a gpuwm-ocean bench receipt (schema {receipt.get('schema')!r}, want {SCHEMA!r})")
    f = receipt["figures"]
    sw = ", ".join(f"{k}={v}" for k, v in f["switches"].items()) or "none set"
    ov = ", ".join(f"{k} {a} -> {b}" for k, (a, b) in f["overrides"].items()) or "none"
    commit = f["commit"] or "not a git checkout"
    lines = [
        f"recipe: {f['recipe']} ({f['kind']}): {f['case']}",
        f"package: {f['package']} {f['version']}, commit {commit}, package files sha256 {f['package_files_sha256']}",
        f"cards: {f['cards']} x {f['card']} ({f['card_memory_mib']:,} MiB, compute capability "
        f"{f['compute_capability']}); layout: {f['layout']}",
        f"forward: {f['forward']}; numerics {f['numerics']}; switches set: {sw}; overrides of the recipe: {ov}",
        f"prepare: fetch {_f(f['fetch_s'], '{:,.1f}')} s, build the case {_f(f['init_s'], '{:,.1f}')} s"
        + (" (an existing case used)" if f["init_reused"] else ""),
    ]
    if f["kind"] == "forward":
        lines += [
            f"steps: {f['steps']:,} (warm-up {f['warmup_steps']}, timed {f['timed_steps']:,}); dt {f['dt_s']:g} s, "
            f"mean dt {f['mean_dt_s']:g} s; {f['simulated_days']:g} simulated days; air: {f['air']}",
            f"warm step: {_f(f['warm_step_ms'], '{:,.3f}')} ms; simulated years per day (warm steps): "
            f"{_f(f['sypd_warm'], '{:,.1f}')}",
            f"forecast and output: {f['forecast_and_output_min']:,.2f} min (model built {f['model_build_s']:,.1f} s, "
            f"warm-up {f['warmup_s']:,.1f} s, steps {f['steps_s']:,.1f} s, output written {f['output_s']:,.1f} s); "
            f"simulated years per day (forecast and output): {f['sypd_forecast_and_output']:,.1f}",
            f"output: {f['output_files']:,} files, {f['output_bytes']:,} bytes",
            f"peak card memory: {f['peak_device_used_mib']:,.0f} MiB in use on the card (all processes; "
            f"{f['device_used_before_mib']:,.0f} MiB before the model was built); the model's arrays "
            f"(CuPy pool) {f['peak_pool_mib']:,.0f} MiB",
            f"end state finite: {f['finite']}",
        ]
    else:
        lines += [
            f"adjoint test: spin-up {f['spinup_steps']} steps, windows {f['windows']}, release size {f['release']}; "
            f"{f['adjoint_test_min']:,.1f} min; all checks {f['all']}, release rule {f['release_rule']}"
            + (f"; failed: {', '.join(f['failed'])}" if f["failed"] else ""),
            f"peak card memory: {f['peak_device_used_mib']:,.0f} MiB in use on the card (all processes; "
            f"{f['device_used_before_mib']:,.0f} MiB before); the model's arrays (CuPy pool) "
            f"{f['peak_pool_mib']:,.0f} MiB",
        ]
    lines.append(f"run: {receipt['started_utc']} to {receipt['ended_utc']}")
    return lines


#: the columns of ``report --markdown`` (one row a receipt)
TABLE = (("recipe", "recipe", "{}"), ("card", "card", "{}"), ("cc", "compute_capability", "{}"),
         ("steps", "steps", "{:,}"), ("dt s", "dt_s", "{:g}"), ("warm step ms", "warm_step_ms", "{:,.3f}"),
         ("SYPD warm", "sypd_warm", "{:,.1f}"), ("forecast+output min", "forecast_and_output_min", "{:,.2f}"),
         ("SYPD whole", "sypd_forecast_and_output", "{:,.1f}"), ("adjoint test min", "adjoint_test_min", "{:,.1f}"),
         ("peak MiB", "peak_device_used_mib", "{:,.0f}"), ("output bytes", "output_bytes", "{:,}"),
         ("version", "version", "{}"), ("commit", "commit", "{:.10}"))


def report_table(receipts: list[dict]) -> list[str]:
    head = "| " + " | ".join(c for c, _, _ in TABLE) + " |"
    rows = [head, "|" + "---|" * len(TABLE)]
    for r in receipts:
        f = r["figures"]
        rows.append("| " + " | ".join("-" if f.get(k) is None else fmt.format(f[k]) for _, k, fmt in TABLE) + " |")
    return rows


# -- the command line ------------------------------------------------------------------
def cmd_bench(args) -> int:
    if args.list or not args.recipe:
        for n in recipe_names():
            r = load_recipe(n)
            what = f"{r['run']['days']:g} days" if r["kind"] == "forward" else "adjoint test"
            print(f"{n:<26} {describe_case(r)}, {what}: {r['title']}")
        return 0
    if not args.out:
        raise SystemExit("bench needs --out DIR")
    from .cli import _check_fast, _need_card
    try:
        load_recipe(args.recipe)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    _check_fast(args)
    _need_card()
    try:
        rec = bench(args.recipe, args.out, data=args.data, case=args.case, days=args.days, air=args.air,
                    log=lambda *a, **k: print(*a, flush=True))
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print("\n".join(report_lines(rec)))
    f = rec["figures"]
    ok = f.get("finite", True) and (f["kind"] != "adjoint-test" or not f["failed"])
    return 0 if ok else 1


def cmd_report(args) -> int:
    recs = []
    for p in args.receipts:
        try:
            r = json.loads(Path(p).read_text(encoding="utf-8"))
            report_lines(r)
        except (OSError, ValueError, KeyError) as exc:
            print(f"{p}: {exc}", file=sys.stderr)
            return 2
        recs.append(r)
    if args.json:
        print(json.dumps([r["figures"] for r in recs], indent=1))
    elif args.markdown:
        print("\n".join(report_table(recs)))
    else:
        for i, r in enumerate(recs):
            if i:
                print()
            print("\n".join(report_lines(r)))
    return 0


def add_parsers(sub) -> None:
    p = sub.add_parser("bench", help="run a benchmark recipe (fetch, build the case, run; each timed) and write "
                                     "its receipt (docs/benchmarks.md)")
    p.add_argument("recipe", nargs="?", help="a shipped recipe's name (--list shows them) or a recipe file's path")
    p.add_argument("--list", action="store_true", help="list the shipped recipes")
    p.add_argument("--out", help="folder for the case, the output and receipt.json")
    p.add_argument("--data", help="data folder (default ~/.cache/gpuwm-ocean/data, as fetch)")
    p.add_argument("--case", help="use this built case instead of fetching and building one")
    p.add_argument("--days", type=float, help="run this many days instead of the recipe's (written in the receipt)")
    p.add_argument("--air", choices=AIRS, help="the case's air instead of the recipe's (written in the receipt)")
    p.set_defaults(fn=cmd_bench)
    p = sub.add_parser("report", help="print a benchmark receipt's figures (docs/benchmarks.md)")
    p.add_argument("receipts", nargs="+", help="receipt.json files written by bench")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--json", action="store_true", help="the figures as JSON")
    g.add_argument("--markdown", action="store_true", help="one table row a receipt")
    p.set_defaults(fn=cmd_report)
