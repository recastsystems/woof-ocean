# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""Finite differences of the forward model in a process that never loads the derivative code.

    python -m gpuwm_ocean.ad.fd_worker JOB.npz OUT.json

The job holds the model spec, the base state, the response weights, a list of directions and
the perturbation sizes. For each direction and size the worker runs the forward model from
base + size * direction and from base - size * direction for ``steps`` steps and writes J
(the weighted sum of the end state) and the switch counts of both sides against the base run. At the end it checks
that neither ``gpuwm.ad`` nor ``gpuwm`` was imported and records the result, so the reference
is the forward model alone, compiled without gpuwm's compile hook.
"""
from __future__ import annotations

import hashlib
import json
import sys

import numpy as np


def _unpack(npz, prefix):
    st = {"ocean": {}, "ice": {}, "air": {}}
    for key in npz.files:
        if not key.startswith(prefix + "/"):
            continue
        rest = key[len(prefix) + 1:]
        if rest == "q_frazil":
            st["q_frazil"] = npz[key]
        else:
            g, k = rest.split("/", 1)
            st[g][k] = npz[key]
    return st


def pack(prefix, state, out: dict):
    for g in ("ocean", "ice", "air"):
        for k, v in state[g].items():
            out[f"{prefix}/{g}/{k}"] = np.asarray(v)
    out[f"{prefix}/q_frazil"] = np.asarray(state["q_frazil"])


def state_hash(host_state) -> str:
    h = hashlib.sha256()
    for g in ("ocean", "ice", "air"):
        for k in sorted(host_state[g]):
            h.update(f"{g}/{k}".encode())
            h.update(np.ascontiguousarray(host_state[g][k]).tobytes())
    h.update(np.ascontiguousarray(host_state["q_frazil"]).tobytes())
    return h.hexdigest()


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    job_path, out_path = argv
    from gpuwm_ocean.ad import directions as D
    from gpuwm_ocean.ad.spec import build_model
    job = np.load(job_path, allow_pickle=False)
    spec = json.loads(str(job["spec"]))
    model = build_model(spec, fast=False, air="standin")   # the forward the derivatives are of
    base = _unpack(job, "base")
    w = _unpack(job, "w")
    steps = int(job["steps"])
    sizes = [float(s) for s in job["sizes"]]
    names = [str(n) for n in job["names"]]
    # the forward's own floor along each direction: J at +-h and +-2h (h = FLOOR_SIZE)
    fsize = float(job["floor_size"]) if "floor_size" in job.files else None

    def run(host):
        end, _ = model.run(model.from_host(host), steps)
        return model.to_host(end)

    end0 = run(base)
    j0 = float(np.sum(D.weighted_terms(end0, w)))
    res = {"j0": j0, "floor_terms_l2": float(np.sqrt(np.sum(D.weighted_terms(end0, w) ** 2))),
           "base_end_sha256": state_hash(end0), "directions": {}}
    for n in names:
        d = _unpack(job, f"d/{n}")
        jp, jm, sw = [], [], []
        for e in sizes:
            ep, em = run(D.axpy(base, d, e)), run(D.axpy(base, d, -e))
            jp.append(float(np.sum(D.weighted_terms(ep, w))))
            jm.append(float(np.sum(D.weighted_terms(em, w))))
            sw.append(D.switch_counts_both(end0, ep, em, model.grid))
        res["directions"][n] = {"j_plus": jp, "j_minus": jm, "switches": sw}
        if fsize:
            res["directions"][n]["floor_size"] = fsize
            res["directions"][n]["j_floor"] = [float(np.sum(D.weighted_terms(run(D.axpy(base, d, e)), w)))
                                               for e in (fsize, 2.0 * fsize, -fsize, -2.0 * fsize)]
    loaded = sorted(m for m in sys.modules if m == "gpuwm" or m.startswith("gpuwm."))
    res["gpuwm_modules_loaded"] = loaded
    res["clean"] = not loaded
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
