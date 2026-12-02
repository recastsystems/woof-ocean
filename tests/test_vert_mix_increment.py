# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""ocean_tracer_vert_mix's tangent-linear and adjoint hold in a well-mixed column with steep mixing.

The real 1 degree case's 6-step whole-model dot test missed by 3.6e-10 to 5.8e-10, all of it in this
kernel: with the implicit step solved as A x = x_mid + rhs, the derivative carried Kt's tangent (KPP's
steep mixing gives 1e2 to 1e3 there) times the levels' whole values, which cancel between levels that
differ by 1e-6, and both sides kept that rounding. Solved for the increment, A (x - x_mid) = rhs -
(A - I) x_mid with (A - I) x_mid from level differences, the same columns meet the dot test to rounding.
Here: columns of 10 C and 35 psu varying by 1e-6 over 30 levels, Kt 0.05 m2/s with a tangent of 400. Solved
the old way, this tangent departed from its own linearity by 1.0e-11 of its largest value under a scaling
of the direction by 3 (RTX 4090); solved for the increment it holds to 1e-12."""
import numpy as np
import pytest

pytestmark = pytest.mark.gpu


def _arrays(cp, nz, ny, nx, rng):
    s3, s2 = (nz, ny, nx), (ny, nx)
    lev = np.arange(nz)[:, None, None] * np.ones(s3)
    f = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=np.float64))  # noqa: E731
    return {
        "T_mid": f(10.0 + 1e-6 * lev + 1e-7 * rng.standard_normal(s3)),
        "S_mid": f(35.0 - 1e-6 * lev + 1e-7 * rng.standard_normal(s3)),
        "w": f(1e-6 * rng.standard_normal(s3)), "eta": f(0.1 * rng.standard_normal(s2)),
        "Kt": f(0.05 + 0.01 * rng.random(s3)), "ghat_T": f(1e-9 * rng.standard_normal(s3)),
        "ghat_S": f(1e-10 * rng.standard_normal(s3)), "q_sw": f(100.0 + 0 * rng.random(s2)),
        "q_ns": f(-50.0 * np.ones(s2)), "fw": f(1e-5 * rng.standard_normal(s2)), "T_fw": f(10.0 * np.ones(s2)),
        "salt_flx": f(np.zeros(s2)), "H": f(100.0 * np.ones(s2)), "dz_frac": f(np.full(nz, 1.0 / nz)),
        "mask_t": f(np.ones(s2)),
    }


def test_vert_mix_dot_test_in_a_well_mixed_column():
    import cupy as cp
    from gpuwm_ocean.runtime import Runtime
    nz, ny, nx = 30, 8, 16
    rng = np.random.default_rng(5)
    rt = Runtime(nz)
    ins = _arrays(cp, nz, ny, nx, rng)
    outs = rt.call("ocean_tracer_vert_mix", ins, {"T_out": (nz, ny, nx), "S_out": (nz, ny, nx), "q_frazil": (ny, nx)},
                   {"nz": nz, "ny": ny, "nx": nx, "dt": 900.0, "rho0": 1025.0, "cp0": 3992.0})
    assert bool(cp.isfinite(outs["T_out"]).all())
    op_arrays = {**ins, **outs}
    dk = rt.derivative("ocean_tracer_vert_mix")
    grid, block = rt.launch_shape("ocean_tracer_vert_mix", {"ny": ny, "nx": nx, "j_offset": 0, "j_end": ny})
    sc = {"nz": nz, "ny": ny, "nx": nx, "dt": 900.0, "rho0": 1025.0, "cp0": 3992.0, "j_offset": 0, "j_end": ny}
    tan = {n: cp.asarray(rng.standard_normal(ins[n].shape)) * s for n, s in
           (("T_mid", 1e-3), ("S_mid", 1e-3), ("Kt", 400.0), ("w", 1e-7))}
    _, douts = dk.tangent("ocean_tracer_vert_mix", grid, block, op_arrays, tan, sc)
    lam = {}
    for n in ("T_out", "S_out", "q_frazil"):
        m = float(cp.abs(douts[n]).mean())
        lam[n] = douts[n] / (m * m) if m > 0 else cp.zeros_like(douts[n])
    from gpuwm_ocean.runtime import Op
    op = Op("kernel", name="ocean_tracer_vert_mix", arrays=op_arrays, outs=("T_out", "S_out", "q_frazil"), scalars=sc)
    grads = rt._adjoint_kernel(op, lam, "deterministic")
    lhs = sum(float(cp.sum(lam[n] * douts[n])) for n in lam)
    rhs = sum(float(cp.sum(grads[n] * tan[n])) for n in tan)
    rel = abs(lhs - rhs) / abs(lhs)
    assert rel < 1e-13, rel
    # and the tangent is linear to rounding: TL(3 d) / 3 = TL(d)
    _, d3 = dk.tangent("ocean_tracer_vert_mix", grid, block, op_arrays, {n: 3.0 * t for n, t in tan.items()}, sc)
    for n in ("T_out", "S_out"):
        a = cp.asnumpy(douts[n])
        b = cp.asnumpy(d3[n]) / 3.0
        assert float(np.abs(b - a).max()) <= 1e-12 * float(np.abs(a).max()), n
