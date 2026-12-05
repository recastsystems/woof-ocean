# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
# Exact against held linearization: adjoint values against central finite differences of the
# forward, over several windows, for the README's response (mean SST in 35-60 N, 300-350 E).
# usage: python held_fd.py (--grid NAME | --case DIR) --spinup N --steps 6,12,24,48 --out res.json
import argparse
import json
import time

import numpy as np
import cupy as cp

from gpuwm_ocean.ad import directions as D
import importlib
S = importlib.import_module("gpuwm_ocean.ad.sensitivity")
from gpuwm_ocean.model import CoupledOceanIce

ap = argparse.ArgumentParser()
ap.add_argument("--grid")
ap.add_argument("--case")
ap.add_argument("--spinup", type=int, required=True)
ap.add_argument("--steps", default="6,12,24,48")
ap.add_argument("--point", default="70.6,292.5")
ap.add_argument("--slots", type=int, default=None, help="checkpointed adjoint keeping this many states")
ap.add_argument("--out", required=True)
a = ap.parse_args()
# the reference kernels: the forward the recorded tangent-linear and adjoint are of
m = CoupledOceanIce.real(a.case, fast=False) if a.case else CoupledOceanIce.idealized(a.grid, fast=False)
s0, _ = m.run(m.initial_state(), a.spinup)
host0 = m.to_host(s0)
mask = np.asarray(m.grid["mask_t"])
lat_t, lon_t = np.asarray(m.grid["lat_t"]), np.asarray(m.grid["lon_t"])
plat, plon = (float(x) for x in a.point.split(","))
LAT, LON = np.meshgrid(lat_t, lon_t, indexing="ij")
dist = (LAT - plat) ** 2 + (((LON - plon + 180.0) % 360.0) - 180.0) ** 2
dist = np.where(mask > 0.5, dist, np.inf)
pcell = np.unravel_index(int(np.argmin(dist)), dist.shape)
scale = D.SCALE[("ocean", "T")]
smooth = D.direction(host0, mask, [("ocean", "T")], "smooth", seed=11)["ocean"]["T"]
smooth = smooth / max(float(np.max(np.abs(smooth))), 1e-300) * scale
res = {"case": a.case or a.grid, "spinup": a.spinup, "point": [plat, plon],
       "point_cell": [int(c) for c in pcell], "point_cell_latlon": [float(LAT[pcell]), float(LON[pcell])],
       "unit_size_K": scale, "sizes_in_units": list(S.CHECK_SIZES), "windows": {}}
for n in (int(x) for x in a.steps.split(",")):
    t0 = time.time()
    st = m.copy_state(s0)
    end, rec = m.run(st, n, record=not a.slots)
    seed, _ = S._seed(m, end, "sst", (35.0, 60.0, 300.0, 350.0))
    J = sum(float(cp.sum(w * end[g][k])) for g in ("ocean", "ice", "air") for k, w in seed[g].items())
    floor = S.CHECK_FLOOR * max(abs(J), 1.0)
    grads = {}
    def adj(mixing, frazil):
        if a.slots:
            g, _ = m.adjoint_checkpointed(st, n, lambda s1: seed, slots=a.slots, scatter="atomic",
                                          mixing=mixing, frazil=frazil)
            return g
        return m.adjoint(rec, st, end, seed, scatter="atomic", mixing=mixing, frazil=frazil)
    for mode in ("exact", "held"):
        grads[mode] = cp.asnumpy(adj(mode, "exact")["ocean"]["T"])
        if mode == "held":
            grads["held+frazil"] = cp.asnumpy(adj("held", "held")["ocean"]["T"])
    del rec
    dirs = {}
    col = np.zeros_like(host0["ocean"]["T"])
    col[(slice(None),) + pcell] = scale
    dirs["README point column"] = col
    dirs["smooth, whole ocean"] = smooth
    for mode in ("exact", "held"):
        gg = grads[mode]
        c2 = gg.sum(axis=0)
        for r, flat in enumerate(np.argsort(np.abs(c2), axis=None)[::-1][:2]):
            cell = np.unravel_index(int(flat), c2.shape)
            d = np.zeros_like(gg)
            d[(slice(None),) + cell] = scale
            dirs[f"{mode} map's #{r + 1} cell {[int(x) for x in cell]}"] = d
        gmax = float(np.max(np.abs(gg)))
        if gmax > 0:
            dirs[f"along the {mode} gradient"] = gg / gmax * scale

    def fd(d, e):
        ends = []
        for sg in (1.0, -1.0):
            h = {k: ({kk: vv.copy() for kk, vv in v.items()} if isinstance(v, dict) else v.copy()) for k, v in host0.items()}
            h["ocean"]["T"] = h["ocean"]["T"] + sg * e * d
            e1, _ = m.run(m.from_host(h), n)
            ends.append(e1)
        dj = sum(float(cp.sum(w * (ends[0][g][k] - ends[1][g][k]))) for g in ("ocean", "ice", "air")
                 for k, w in seed[g].items())
        return dj / (2.0 * e)

    rows = {}
    for name, d in dirs.items():
        f = {e: fd(d, e) for e in S.CHECK_SIZES}
        row = {"fd": {str(e): v for e, v in f.items()}}
        for mode, gg in grads.items():
            ad = float(np.sum(gg * d))
            j = S.judge_check(ad, f, floor)
            row[mode] = {"adjoint": ad, "outcome": j["outcome"],
                         "ratio_fd_over_ad": {str(e): (f[e] / ad if ad else None) for e in S.CHECK_SIZES}}
        rows[name] = row
        print(n, name, {mode: (row[mode]["outcome"], round(row[mode]["adjoint"], 12)) for mode in grads},
              "fd", {e: f"{v:.4e}" for e, v in f.items()}, flush=True)
    res["windows"][n] = {"J": J, "floor": floor, "rows": rows, "seconds": time.time() - t0,
                         "gradient_abs_max": {k: float(np.max(np.abs(v))) for k, v in grads.items()}}
    open(a.out, "w").write(json.dumps(res, indent=1))
print("DONE", a.out)
