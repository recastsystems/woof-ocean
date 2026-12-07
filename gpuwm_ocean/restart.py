# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""Restart files: a run continued from one is the run that was never stopped, to the byte.

``gpuwm-ocean run`` and ``gpuwm-ocean real`` write ``restart.npz`` beside their record, and
``gpuwm-ocean run --restart FILE`` continues from it. A restart file holds everything the next
step reads:

- every array of the state: the ocean (``T``, ``S``, ``u``, ``v``, ``eta``, ``ubt``, ``vbt``,
  ``hbl``), the sea ice (``ice_conc`` to ``sig12``), the air slab (its four prognostic fields
  and the four it holds: pressure, radiation, precipitation) and the frazil heat the last
  ocean step formed for the next ice step (``q_frazil``), under the names of a case's
  ``start.npz`` (``ocean_T``, ..., ``air_precip_atm``) and ``q_frazil``;
- the air slab's relaxation targets (``target_T``, ``target_q``, ``target_u``, ``target_v``),
  kept apart from the air's state: a case's ``start.npz`` uses its air fields for both, and a
  restart's air has moved away from its targets;
- the clock (the steps run since the start, the step length, the start date, the valid time),
  the river runoff's date when runoff is on, the forward that wrote it and the air it ran on
  (the analysed air of a real case, read at the clock, or the stand-in slab). A restart of a run
  on the analysed air sets the model's clock to the restart's on loading, so the continued run
  reads the air of its own days.

A restart is read only by the model that wrote it. Refused by name, before any step:

- another format or another release of the package (the state's meaning and the model's step
  may change between releases; the file says which release wrote it);
- another grid (its arrays' sha256), another air mesh or other remapping weights;
- another forward: a restart written by the fast forward path (the default) is continued by
  the fast forward path, one written by the reference kernels (``GPUWM_OCEAN_FAST=0``) by
  the reference kernels, one written with strict numerics with ``--strict``. The two forwards
  differ at round-off, so a run that switched forward would equal neither uninterrupted run;
- another model: a different step length, named parameter, smoothed variant or river
  runoff;
- the other air: a restart of a run on the analysed air is continued on the analysed air, one on
  the stand-in slab on the stand-in slab (a continued run on the other air would equal neither);
- a file whose arrays do not match the sha256 written beside them (a damaged copy).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

FORMAT = "gpuwm-ocean restart"
FORMAT_VERSION = 1
TARGET_KEYS = ("T", "q", "u", "v")
#: the model settings a restart must be continued with (each changes the next step)
MODEL_KEYS = ("dt_s", "n_bt_sub", "n_evp", "n_ice_layers", "Ah", "kappa_h", "cd_bot", "u_tide", "r_bt",
              "polar_filter_passes", "polar_filter_dx_m", "params", "regularise", "smooth_forward", "runoff_table")


AIR_WORDS = {"analysed": "analysed air", "standin": "stand-in air slab"}


class RestartRefused(ValueError):
    """A restart file this model cannot continue exactly; the message says why and what to do."""


def _sha_arrays(items) -> str:
    h = hashlib.sha256()
    for name, a in items:
        a = np.ascontiguousarray(a)
        h.update(f"{name}|{a.dtype.str}|{a.shape}".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def grid_sha256(grid: dict) -> str:
    """sha256 of every array and number of a grid (its shape, mask, depths, faces and levels)."""
    items = []
    for k in sorted(grid):
        v = grid[k]
        if isinstance(v, np.ndarray) or np.isscalar(v):
            items.append((k, np.asarray(v)))
    return _sha_arrays(items)


def air_sha256(model) -> tuple[str, str]:
    """(sha256 of the air mesh, sha256 of the remapping weights both ways)."""
    mesh = model.mesh
    mesh_sha = _sha_arrays([(k, np.asarray(mesh[k])) for k in ("lat", "lon", "area", "cells_on_cell",
                                                                 "n_edges_on_cell") if k in mesh])
    remap = []
    for way, mat in (("a2o", model.a2o), ("o2a", model.o2a)):
        for i, a in enumerate(mat):
            remap.append((f"{way}{i}", a.get()))
    return mesh_sha, _sha_arrays(remap)


def air_mode(model) -> str:
    """The air ``model`` runs on: ``analysed`` (a real case's air table, read at the clock) or ``standin``."""
    return "analysed" if getattr(model, "air_table", None) is not None else "standin"


def model_settings(model) -> dict:
    """The settings of ``model`` that a restart must be continued with."""
    return {"dt_s": float(model.dt), "n_bt_sub": int(model.n_bt_sub), "n_evp": int(model.n_evp),
            "n_ice_layers": int(model.n_ice), "Ah": float(model.Ah), "kappa_h": float(model.kappa_h),
            "cd_bot": float(model.cd_bot), "u_tide": float(model.u_tide), "r_bt": float(model.r_bt),
            "polar_filter_passes": int(model.polar_filter_passes),
            "polar_filter_dx_m": float(model.polar_filter_dx_m),
            "params": {k: float(v) for k, v in sorted(model.params.items())},
            "regularise": sorted(model.rt.regularise), "smooth_forward": bool(model.rt.smooth_forward),
            "runoff_table": model.runoff_table if model.runoff_on else None}


def forward_of(model) -> dict:
    """The forward ``model``'s unrecorded runs take: its name, whether it is the fast path, and
    the numerics its kernels were compiled with."""
    from .model import _forward_name
    return {"name": _forward_name(model), "fast": bool(model.fast),
            "numerics": "strict" if model.rt.strict else "default"}


def start_arrays(host_state: dict) -> dict:
    """A host state under the names of a case's ``start.npz`` (``ocean_T``, ...), plus ``q_frazil``."""
    from .model import AIR_KEYS, ICE_KEYS, OCEAN_KEYS
    out = {}
    for g, keys in (("ocean", OCEAN_KEYS), ("ice", ICE_KEYS), ("air", AIR_KEYS)):
        for k in keys:
            out[f"{g}_{k}"] = np.ascontiguousarray(host_state[g][k], dtype=np.float64)
    out["q_frazil"] = np.ascontiguousarray(host_state["q_frazil"], dtype=np.float64)
    return out


def _state_from_arrays(z) -> dict:
    from .model import AIR_KEYS, ICE_KEYS, OCEAN_KEYS
    return {"ocean": {k: np.array(z[f"ocean_{k}"]) for k in OCEAN_KEYS},
            "ice": {k: np.array(z[f"ice_{k}"]) for k in ICE_KEYS},
            "air": {k: np.array(z[f"air_{k}"]) for k in AIR_KEYS},
            "q_frazil": np.array(z["q_frazil"])}


def write(path, model, state: dict, *, step: int, start: str | None = None) -> Path:
    """Write a restart of ``state`` (on the card or on the host) after ``step`` steps from the
    start dated ``start`` (a real case's date; None on the idealized grids). Returns the path."""
    from . import __version__
    from .ad.fd_worker import state_hash
    from .plots import valid_time
    host = state if isinstance(state["q_frazil"], np.ndarray) else model.to_host(state)
    mesh_sha, remap_sha = air_sha256(model)
    meta = {
        "format": FORMAT, "format_version": FORMAT_VERSION, "version": __version__,
        "grid": {"kind": model.grid.get("kind"), "ny": model.ny, "nx": model.nx, "nz": model.nz,
                 "sha256": grid_sha256(model.grid), "name": getattr(model, "grid_name", None),
                 "case_dir": str(Path(model.case_dir).resolve()) if getattr(model, "case_dir", None) else None},
        "air": {"mesh": model.mesh["name"], "cells": int(model.n_atm), "mesh_sha256": mesh_sha,
                "remap_sha256": remap_sha, "mode": air_mode(model)},
        "clock": {"step": int(step), "dt_s": float(model.dt), "seconds": float(step) * float(model.dt),
                  "start": start, "valid": valid_time(start, float(step) * float(model.dt))},
        "forward": forward_of(model),
        "model": model_settings(model),
        "runoff_date": model.runoff_date if model.runoff_on else None,
        "state_sha256": state_hash(host),
    }
    arrays = start_arrays(host)
    for k in TARGET_KEYS:
        arrays[f"target_{k}"] = np.ascontiguousarray(model.air_targets[k].get(), dtype=np.float64)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as f:
        np.savez(f, meta=np.array(json.dumps(meta, sort_keys=True)), **arrays)
    os.replace(tmp, path)
    return path


def read_meta(path) -> dict:
    """The record of a restart file (no arrays); a file that is not a restart of this format
    and release is refused by name."""
    from . import __version__
    path = Path(path)
    if not path.is_file():
        raise RestartRefused(f"--restart {path}: no such file")
    try:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"])) if "meta" in z.files else None
    except (OSError, ValueError) as exc:
        raise RestartRefused(f"--restart {path}: not a readable NumPy file ({exc})") from None
    if not isinstance(meta, dict) or meta.get("format") != FORMAT:
        raise RestartRefused(f"--restart {path}: not a gpuwm-ocean restart file (a case's start.npz or a "
                             "run's end_state.npz is a start, not a restart: build a case with it, "
                             "docs/grids-and-start.md, 'A different start')")
    if meta.get("format_version") != FORMAT_VERSION:
        raise RestartRefused(f"--restart {path}: restart format {meta.get('format_version')}, and this "
                             f"release reads format {FORMAT_VERSION}")
    if meta.get("version") != __version__:
        raise RestartRefused(
            f"--restart {path}: written by gpuwm-ocean {meta.get('version')}, and this is {__version__}. A "
            "restart is continued only by the release that wrote it (the state's meaning and the model's "
            f"step can change between releases): continue it with gpuwm-ocean {meta.get('version')}, or "
            f"start the run again from its case with {__version__}")
    return meta


def _short(fw: dict) -> str:
    if fw["fast"]:
        return "the fast forward path"
    return "the reference kernels" + (" with strict numerics" if fw["numerics"] == "strict" else "")


def check(meta: dict, model, path="restart") -> None:
    """A RestartRefused naming every way ``model`` differs from the model that wrote ``meta``
    (on another grid, only the grid and the air mesh: the rest follows from the grid)."""
    why = []
    g = meta["grid"]
    if (g["ny"], g["nx"], g["nz"]) != (model.ny, model.nx, model.nz):
        why.append(f"another grid: the restart's is {g['ny']} x {g['nx']} x {g['nz']}"
                   + (f" ({g['name']})" if g.get("name") else "") + f", this run's "
                   f"{model.ny} x {model.nx} x {model.nz}")
    elif g["sha256"] != grid_sha256(model.grid):
        why.append("another grid: the same shape, but its depths, masks or faces differ (a case rebuilt from "
                   "other data or by another grid program, or a grid computed on another system)")
    a = meta["air"]
    if a["cells"] != model.n_atm or a["mesh"] != model.mesh["name"]:
        why.append(f"another air mesh: the restart's is {a['mesh']} ({a['cells']} cells), this run's "
                   f"{model.mesh['name']} ({model.n_atm} cells)")
    if why:
        raise RestartRefused(f"--restart {path}: refused: " + "; ".join(why))
    mesh_sha, remap_sha = air_sha256(model)
    if a["mesh_sha256"] != mesh_sha:
        why.append("another air mesh: the same size, other cells")
    elif a["remap_sha256"] != remap_sha:
        why.append("other air-ocean remapping weights (weights built on another system differ in their "
                   "last bits)")
    fw, now = meta["forward"], forward_of(model)
    if (fw["fast"], fw["numerics"]) != (now["fast"], now["numerics"]):
        how = ("unset GPUWM_OCEAN_FAST and drop --strict" if fw["fast"] else
               "add --strict" if fw["numerics"] == "strict" else "set GPUWM_OCEAN_FAST=0 and drop --strict")
        why.append(f"another forward: the restart was written by {_short(fw)}, and this run would take "
                   f"{_short(now)}. The two differ at round-off, so the continued run would equal neither "
                   f"uninterrupted run; continue with the forward that wrote it ({how})")
    was, now_air = a.get("mode", "standin"), air_mode(model)
    if was != now_air:
        why.append(f"the other air: the restart ran on the {AIR_WORDS[was]}, and this run would take the "
                   f"{AIR_WORDS[now_air]}; continue it on the air that wrote it (--air {was})")
    m, mm = meta["model"], model_settings(model)
    diff = [k for k in MODEL_KEYS if m.get(k) != mm.get(k)]
    if diff:
        why.append("another model: " + ", ".join(f"{k} {m.get(k)!r} in the restart, {mm.get(k)!r} here"
                                                  for k in diff))
    if why:
        raise RestartRefused(f"--restart {path}: refused: " + "; ".join(why))


def _shapes(model, host: dict, targets: dict):
    """(name, array, the shape this model gives it) for every array of a restart."""
    s2, s3, s3i, sa = ((model.ny, model.nx), (model.nz, model.ny, model.nx), (model.n_ice, model.ny, model.nx),
                       (model.n_atm,))
    for k, a in host["ocean"].items():
        yield f"ocean_{k}", a, s3 if k in ("T", "S", "u", "v") else s2
    for k, a in host["ice"].items():
        yield f"ice_{k}", a, s3i if k == "T_ice" else s2
    for k, a in host["air"].items():
        yield f"air_{k}", a, sa
    yield "q_frazil", host["q_frazil"], s2
    for k, a in targets.items():
        yield f"target_{k}", a, sa


def load(path, model) -> tuple[dict, dict]:
    """(state on the card, record) of a restart file ``model`` can continue exactly; anything
    else is refused by name (RestartRefused). Sets the model's air targets (in place) and its
    river runoff date to the restart's."""
    from .ad.fd_worker import state_hash
    meta = read_meta(path)
    check(meta, model, path)
    with np.load(path, allow_pickle=False) as z:
        host = _state_from_arrays(z)
        targets = {k: np.array(z[f"target_{k}"]) for k in TARGET_KEYS}
    if state_hash(host) != meta["state_sha256"]:
        raise RestartRefused(f"--restart {path}: refused: its arrays do not match the sha256 written beside "
                             "them (a damaged or edited copy)")
    for name, a, want in _shapes(model, host, targets):
        if a.shape != want:
            raise RestartRefused(f"--restart {path}: refused: {name} has shape {a.shape}, this model's is {want}")
    cp = model.cp
    for k in TARGET_KEYS:
        # in place: the fast forward path's graphs hold these arrays
        model.air_targets[k][...] = cp.asarray(np.ascontiguousarray(targets[k], dtype=np.float64))
    if model.runoff_on and meta.get("runoff_date"):
        model.set_date(meta["runoff_date"])
    if air_mode(model) == "analysed":
        # the clock of the restart: the continued run reads the analysed air of its own days
        # (refused by name when the case's air does not reach it)
        try:
            model.set_time(float(meta["clock"]["seconds"]))
        except ValueError as exc:
            raise RestartRefused(f"--restart {path}: refused: {exc}") from None
    return model.from_host(host), meta
