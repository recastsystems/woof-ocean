# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""``gpuwm-ocean doctor``: can a run start here, and what would it take?

One line per item, in the form of ``gpuwm doctor`` (``ok``, ``info``, ``SHORT``, ``MISSING``,
``FAIL``, then what to do after ``->``); ``--json`` gives the same items as JSON. It reports the
card (name, driver, compute capability, memory free and in all), the CuPy, gpuwm and package
versions, whether the kernels compile on this card, the card memory each grid's commands are
measured to need against the memory free now, the data folder (the fixed files, the days
fetched, the cached remapping weights), the map renderer, CuPy's kernel cache and the forward a
run would take. It exits 1, naming the reason on its last line, when a run could not start here
(no CuPy, no card, kernels that do not compile, an unreadable ``GPUWM_OCEAN_FAST``, or too little
free card memory for the smallest run); otherwise 0.

Nothing here runs the model, downloads anything or writes outside CuPy's kernel cache.
"""
from __future__ import annotations

import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys

#: card memory (MiB) each command is measured to need: the largest memory of the command's
#: process seen on the card (measured on a 16 GB and a 32 GB sm_120 card, gpuwm 3.0.11; the
#: reference kernels' rows with GPUWM_OCEAN_FAST=0). (label, fast forward, reference kernels)
NEEDS = (
    ("idealized-5deg: run --days 2 (the README's first command)", 500, 510),
    ("idealized-5deg: adjoint-test", 3300, 3300),
    ("idealized-5deg: sensitivity --steps 6", 2700, 2700),
    ("real 1 degree: run --case / real", 1150, 1870),
    ("real 0.25 degree: run --case / real", 12000, 16000),
    ("real 1 degree: adjoint-test --release", 23400, 23400),
)
#: the row a run needs at the least: below it, no run can start
SMALLEST = 0
REQUIRED_PYTHON = (3, 11)


def _item(status: str, name: str, detail: str, fix: str = "") -> dict:
    return {"status": status, "name": name, "detail": detail, **({"fix": fix} if fix else {})}


def _version(dist: str) -> str | None:
    try:
        from importlib.metadata import version
        return version(dist)
    except Exception:
        return None


def _cupy_version() -> str | None:
    for dist in ("cupy-cuda13x", "cupy-cuda12x", "cupy"):
        v = _version(dist)
        if v:
            return f"{dist} {v}"
    return None


def _driver_release() -> str | None:
    """The driver's own release number (nvidia-smi), when nvidia-smi is there."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=20)
        line = out.stdout.strip().splitlines()
        return line[0].strip() if out.returncode == 0 and line else None
    except Exception:
        return None


def _cuda_version(v: int) -> str:
    return f"{v // 1000}.{(v % 1000) // 10}"


def check_card(items: list, stops: list) -> dict | None:
    """CuPy, the card, its memory and a kernel compile. Returns the card's facts, or None."""
    from . import distribution_name
    cv = _cupy_version()
    try:
        import cupy as cp
    except ImportError:
        items.append(_item("MISSING", "cupy (CUDA through Python)", "not installed",
                           f'pip install "{distribution_name()}[gpu-cu13]"'))
        stops.append("CuPy is not installed")
        return None
    items.append(_item("ok", "cupy (CUDA through Python)", cv or f"cupy {cp.__version__}"))
    try:
        n = cp.cuda.runtime.getDeviceCount()
    except Exception as exc:
        items.append(_item("FAIL", "card", f"the CUDA runtime cannot see a card: {type(exc).__name__}: {exc}",
                           "install or update the NVIDIA driver"))
        stops.append("no usable CUDA card")
        return None
    if n < 1:
        items.append(_item("FAIL", "card", "the CUDA runtime reports no device"))
        stops.append("no CUDA card")
        return None
    dev = cp.cuda.Device()
    props = cp.cuda.runtime.getDeviceProperties(dev.id)
    name = props["name"].decode() if isinstance(props["name"], bytes) else str(props["name"])
    cc = f"{props['major']}.{props['minor']}"
    free, total = cp.cuda.runtime.memGetInfo()
    drv = _driver_release()
    card = {"name": name, "compute_capability": cc, "sm": f"sm_{props['major']}{props['minor']}",
            "free_mib": free // 2**20, "total_mib": total // 2**20, "driver": drv,
            "driver_cuda": _cuda_version(cp.cuda.runtime.driverGetVersion()),
            "runtime_cuda": _cuda_version(cp.cuda.runtime.runtimeGetVersion()), "devices": n}
    items.append(_item("ok", "card", f"{name} (device {dev.id} of {n}), compute capability {cc} "
                                     f"({card['sm']}), {card['total_mib']:,} MiB, {card['free_mib']:,} MiB free now"))
    items.append(_item("ok", "driver", (f"{drv}, " if drv else "") + f"CUDA {card['driver_cuda']} (the driver); "
                                       f"CUDA {card['runtime_cuda']} (CuPy's runtime)"))
    try:
        from .runtime import Runtime
        Runtime(12).function("coupler_remap_csr")
        items.append(_item("ok", "kernels", f"a forward kernel compiles for {card['sm']} (NVRTC through CuPy)"))
    except Exception as exc:
        items.append(_item("FAIL", "kernels", f"a forward kernel does not compile for {card['sm']}: "
                                              f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}",
                           "update CuPy and the NVIDIA driver for this card"))
        stops.append(f"the kernels do not compile for {card['sm']}")
    return card


def check_memory(items: list, stops: list, card: dict | None, fast: bool | None) -> None:
    if card is None:
        return
    free = card["free_mib"]
    for i, (label, need_fast, need_ref) in enumerate(NEEDS):
        need = need_fast if fast in (True, None) else need_ref
        fits = need <= free
        status = "ok" if fits else "SHORT"
        detail = f"needs about {need:,} MiB, {free:,} MiB free"
        if not fits:
            detail += (" (other processes hold the rest of the card)" if need <= card["total_mib"]
                       else f" (more than this card's {card['total_mib']:,} MiB)")
        items.append(_item(status, f"memory: {label}", detail))
        if i == SMALLEST and not fits:
            stops.append(f"{free:,} MiB of card memory free, and the smallest run needs about {need:,} MiB")


def check_data(items: list, data: Path, remap_dir: Path) -> None:
    """The fetch folder (fixed files, days fetched) and the idealized grids' remapping weights."""
    from .data.fetch import PINNED
    fixed = data / "fixed"
    if not data.exists():
        items.append(_item("info", "data folder", f"{data}: not made yet ('gpuwm-ocean fetch' makes it; the "
                                                  "idealized grids need no data)"))
    else:
        have = sorted(p.name for p in fixed.glob("*.nc")) if fixed.is_dir() else []
        etopo = "ETOPO_2022_v1_60s_N90W180_bed.nc" in have
        woa = [n for n in have if n.startswith("woa23_")]
        size = sum(p.stat().st_size for p in fixed.glob("*.nc")) if fixed.is_dir() else 0
        items.append(_item("ok" if etopo and woa else "info", "data: fixed files",
                           f"{fixed}: ETOPO 2022 {'present' if etopo else 'not fetched'}, {len(woa)} WOA23 files "
                           f"({size / 2**20:,.0f} MiB; {len([n for n in have if n in PINNED])} with a pinned "
                           "sha256)"))
        days = []
        for d in sorted((data / "dated").glob("*")) if (data / "dated").is_dir() else []:
            try:
                m = json.loads((d / "manifest.json").read_text())
            except (OSError, ValueError):
                m = {}
            gfs = len(list(d.glob("gfs.t00z.pgrb2.1p00.f*")))
            days.append(f"{d.name} (OISST {m.get('oisst_kind', 'not recorded')}, {gfs} GFS files)")
        items.append(_item("info", "data: days fetched",
                           ", ".join(days) if days else "none ('gpuwm-ocean fetch --date YYYY-MM-DD')"))
    remap = list(remap_dir.glob("remap-*.bin")) if remap_dir.is_dir() else []
    items.append(_item("info", "data: remapping weights", f"{len(remap)} cached for the idealized grids in "
                                                         f"{remap_dir} (a real case keeps its own)"))


def check_renderer(items: list) -> None:
    import contextlib
    import io
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            from gpuwm.rustwx import find_renderer
            exe = find_renderer()
    except Exception as exc:
        items.append(_item("MISSING", "maps (gpuwm's Rust renderer)", f"cannot be loaded: {exc}",
                           "reinstall gpuwm; runs without --maps are not affected"))
        return
    if exe is None:
        items.append(_item("MISSING", "maps (gpuwm's Rust renderer)", "rw_wrfbatch not found in this environment",
                           "reinstall gpuwm; runs without --maps are not affected"))
    else:
        items.append(_item("ok", "maps (gpuwm's Rust renderer)", str(exe)))


def doctor(data_dir=None) -> tuple[list, list]:
    """(items, reasons a run could not start)."""
    from . import __version__, distribution_name
    from . import fast_forward as F
    from .grid import default_dir
    items: list = []
    stops: list = []
    py = sys.version_info
    items.append(_item("ok" if py[:2] >= REQUIRED_PYTHON else "FAIL", "python",
                       f"{platform.python_version()} (>= {REQUIRED_PYTHON[0]}.{REQUIRED_PYTHON[1]})"))
    if py[:2] < REQUIRED_PYTHON:
        stops.append(f"Python {platform.python_version()} is older than 3.11")
    items.append(_item("ok", distribution_name(), f"{__version__} (gpuwm_ocean at {Path(__file__).resolve().parent})"))
    gv = _version("gpuwm")
    if gv is None:
        items.append(_item("MISSING", "gpuwm", "not installed", f'pip install "{distribution_name()}[gpu-cu13]"'))
        stops.append("gpuwm is not installed")
    else:
        parts = tuple(int(x) for x in gv.split(".")[:3] if x.isdigit())
        good = (3, 0, 8) <= parts < (3, 1)
        items.append(_item("ok" if good else "FAIL", "gpuwm", f"{gv} (needs >=3.0.8,<3.1)",
                           "" if good else 'pip install "gpuwm>=3.0.8,<3.1"'))
        if not good:
            stops.append(f"gpuwm {gv} is outside >=3.0.8,<3.1")
    try:
        fast = F.requested()
        items.append(_item("ok", "forward", F.forward_line().removeprefix("forward: ")))
    except ValueError as exc:
        fast = None
        items.append(_item("FAIL", "forward", str(exc)))
        stops.append(f"{F.ENV} is unreadable")
    card = check_card(items, stops)
    check_memory(items, stops, card, fast)
    d = F.cache_dir()
    if d is None:
        items.append(_item("info", "kernel cache", "in memory only (CUPY_CACHE_IN_MEMORY): every run compiles"))
    else:
        n = len(F.cache_entries() or ())
        items.append(_item("ok", "kernel cache", f"{d}: {n} compiled kernel files kept across runs"))
    check_renderer(items)
    try:
        from .remap import program
        program("gpuwm-ocean-remap")
        items.append(_item("ok", "programs", "gpuwm-ocean-remap and gpuwm-ocean-bathy found"
                           if _has_program("gpuwm-ocean-bathy") else "gpuwm-ocean-remap found"))
    except FileNotFoundError as exc:
        items.append(_item("FAIL", "programs", str(exc)))
        stops.append("gpuwm-ocean-remap (it builds the remapping weights every run needs) is missing")
    check_data(items, Path(data_dir) if data_dir else default_dir() / "data", default_dir() / "remap")
    return items, stops


def _has_program(name: str) -> bool:
    from .remap import program
    try:
        program(name)
        return True
    except FileNotFoundError:
        return False


def main(args) -> int:
    from . import __version__
    items, stops = doctor(getattr(args, "data", None))
    if args.json:
        print(json.dumps({"gpuwm_ocean": __version__, "items": items, "run_can_start": not stops,
                          "stops": stops}, indent=1))
    else:
        print(f"gpuwm-ocean doctor ({__version__})")
        w = max(len(i["status"]) for i in items)
        for i in items:
            line = f"  {i['status']:<{w}}  {i['name']}: {i['detail']}"
            if i.get("fix"):
                line += f"  -> {i['fix']}"
            print(line)
        if stops:
            print("gpuwm-ocean doctor: a run cannot start here: " + "; ".join(stops), file=sys.stderr)
        else:
            print("gpuwm-ocean doctor: a run can start here")
    return 1 if stops else 0
