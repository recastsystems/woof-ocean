# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""Remapping weights between the ocean grid and the air-slab mesh.

The weights are a sampled overlap: each wet ocean cell is cut into ns x ns equal-area
sub-samples, each sub-sample is given to the nearest mesh cell centre (that is, to the mesh
cell's Voronoi region), and the counts give the shared areas. Ocean-from-air rows are the
area fractions (each sums to 1, so constants are kept); air-from-ocean rows are the shared
area over the air cell's wet area, so area integrals are kept. The geometry is sampled, not
the exact polygon overlap of Jones (1999).

The weights are built by the ``gpuwm-ocean-remap`` program (Rust, ``rust/remap``), shipped in
the wheel's ``gpuwm_ocean/libexec``; it also writes both transposes and an audit of
constant preservation, integral conservation and the transpose identity.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

import numpy as np

from .grid import R_EARTH

LIBEXEC = Path(__file__).resolve().parent / "libexec"


def program_file(name: str, windows: bool | None = None) -> str:
    """The file name of a shipped program on this platform (``.exe`` on Windows)."""
    if windows is None:
        windows = os.name == "nt"
    return name + ".exe" if windows and not name.endswith(".exe") else name


def program(name: str) -> Path:
    """A shipped program (``gpuwm-ocean-remap``, ``gpuwm-ocean-bathy``, ``gpuwm-ocean-zbins``)."""
    exe = program_file(name)
    for d in (os.environ.get("GPUWM_OCEAN_LIBEXEC"), str(LIBEXEC)):
        if d:
            p = Path(d) / exe
            if p.is_file():
                return p
    p = shutil.which(name)
    if p:
        return Path(p)
    raise FileNotFoundError(
        f"{exe} is not installed. It ships in the platform wheel's gpuwm_ocean/libexec (Linux x86-64 "
        f"and Windows x86-64 wheels are published); from a source checkout or on another platform, "
        f"build it with Rust's cargo: python tools/build_programs.py")


def geom_bytes(grid: dict, mesh: dict, ns: int) -> bytes:
    parts = [b"CGEOM001",
             struct.pack("<IIIId", len(mesh["lat"]), int(grid["ny"]), int(grid["nx"]), int(ns), R_EARTH)]
    for a in (mesh["lat"], mesh["lon"], mesh["area"], grid["lat_edges"], grid["lon_edges"],
              np.asarray(grid["area_t"]).ravel(), np.asarray(grid["mask_t"]).ravel()):
        parts.append(np.ascontiguousarray(a, dtype="<f8").tobytes())
    return b"".join(parts)


def load_bundle(path: Path) -> dict:
    with open(path, "rb") as f:
        if f.read(8) != b"CRMP0001":
            raise ValueError(f"{path}: not a CRMP0001 remap file")
        n_atm, ny, nx, ns = struct.unpack("<IIII", f.read(16))
        n_ocn = ny * nx
        a_phys = np.frombuffer(f.read(n_atm * 8), dtype="<f8").copy()
        a_atm_wet = np.frombuffer(f.read(n_atm * 8), dtype="<f8").copy()
        a_ocn_wet = np.frombuffer(f.read(n_ocn * 8), dtype="<f8").copy()

        def csr():
            nr, _nc, nnz = struct.unpack("<III", f.read(12))
            rp = np.frombuffer(f.read((nr + 1) * 4), dtype="<i4").copy()
            ci = np.frombuffer(f.read(nnz * 4), dtype="<i4").copy()
            w = np.frombuffer(f.read(nnz * 8), dtype="<f8").copy()
            return rp, ci, w
        a2o, o2a = csr(), csr()
    return {"n_atm": n_atm, "ny": ny, "nx": nx, "ns": ns, "A_atm_phys": a_phys, "A_atm_wet": a_atm_wet,
            "A_ocn_wet": a_ocn_wet.reshape(ny, nx), "a2o": a2o, "o2a": o2a}


def build(grid: dict, mesh: dict, ns: int | None = None, cache_dir: Path | None = None) -> dict:
    """Remap weights for ``grid`` and ``mesh``.

    With ``cache_dir`` the result is kept as ``remap-<sha256 of the inputs>.bin`` there, so a
    changed grid, mask or mesh never reads an old file.
    """
    if ns is None:
        ns = 16 if grid["ny"] * grid["nx"] <= 4096 else 8
    data = geom_bytes(grid, mesh, ns)
    cache = None
    if cache_dir is not None:
        cache = Path(cache_dir) / f"remap-{hashlib.sha256(data).hexdigest()[:24]}.bin"
        if cache.exists():
            bundle = load_bundle(cache)
            audit_path = Path(str(cache) + ".audit.json")
            if audit_path.exists():
                bundle["audit"] = json.loads(audit_path.read_text())
            return bundle
    exe = program("gpuwm-ocean-remap")
    with tempfile.TemporaryDirectory(prefix="gpuwm-ocean-remap-") as td:
        geom, out, audit = Path(td) / "geom.bin", Path(td) / "remap.bin", Path(td) / "audit.json"
        geom.write_bytes(data)
        subprocess.run([str(exe), "--geom", str(geom), "--out-bin", str(out), "--audit-json", str(audit)],
                       check=True, stdout=subprocess.DEVNULL)
        bundle = load_bundle(out)
        bundle["audit"] = json.loads(audit.read_text())
        if cache is not None:
            Path(cache).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(out, cache)
            Path(str(cache) + ".audit.json").write_text(json.dumps(bundle["audit"], indent=2))
    return bundle
