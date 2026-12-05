# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The four checks at a small size on a card: the 5-degree test grid after a 2-day spin-up,
windows of 1 and 2 steps, group and sample field directions at 9 sizes."""
import pytest

pytestmark = pytest.mark.gpu


def test_forward_is_finite_and_recording_changes_nothing(tmp_path):
    from gpuwm_ocean.model import CoupledOceanIce, budgets
    m = CoupledOceanIce.idealized("idealized-5deg", data_dir=tmp_path)
    s0 = m.initial_state()
    # a recorded run takes the reference kernels: unrecorded, they give the same bytes
    a, _ = m.run(s0, 4, fast=False)
    b, rec = m.run(s0, 4, record=True)
    assert budgets(m, a)["finite"]
    ha, hb = m.to_host(a), m.to_host(b)
    for g in ("ocean", "ice", "air"):
        for k in ha[g]:
            assert ha[g][k].tobytes() == hb[g][k].tobytes(), (g, k)
    assert len(rec) > 0
    # the default forward (the fast path) is finite too
    f, _ = m.run(s0, 4)
    assert budgets(m, f)["finite"]


def test_gates_small(tmp_path):
    from gpuwm_ocean.ad.gates import adjoint_test
    r = adjoint_test({"grid": "idealized-5deg", "data_dir": str(tmp_path)}, spinup_steps=96,
                     windows=(1, 2), release=False, workdir=tmp_path / "w", log=lambda *a: None)
    v = r["verdict"]
    assert v["G1"], r["G1"]
    assert v["G2_whole_model"], r["G2_window"]
    # every kernel in the sum-of-squares form; the random-weight form is only recorded (its
    # sea-ice transport sum cancels heavily in float64: docs/adjoint.md)
    for name, k in r["per_kernel"].items():
        assert k["G2"]["form"] == "squared" and k["G2"]["both_nonzero"] and k["G2"]["relative"] <= 1e-12, (name, k["G2"])
    assert v["G2_per_kernel"], v["G2_per_kernel_over_tolerance"]
    assert v["G4"], r["G4"]
    assert v["checkpoints"], r["checkpoints"]
    for w in r["G3"].values():
        assert w["summary"].get("taylor", 0) + w["summary"].get("first-order", 0) >= 1, w["summary"]


def test_held_mixing_transpose_repeat_and_checkpoints(tmp_path):
    """mixing="held" (and frazil="held"): the adjoint is the transpose of the held
    tangent-linear, repeats to the byte, and the checkpointed adjoint equals the stored one."""
    import cupy as cp
    from gpuwm_ocean.ad import directions as D
    from gpuwm_ocean.model import CoupledOceanIce
    m = CoupledOceanIce.idealized("idealized-5deg", data_dir=tmp_path)
    base, _ = m.run(m.initial_state(), 24)
    st = m.copy_state(base)
    end, rec = m.run(st, 4, record=True)
    bh = m.to_host(base)
    mask = m.grid["mask_t"]
    dx = D.direction(bh, mask, D.GROUPS["all"], "random", seed=19)
    dev = lambda h: {g: ({k: cp.asarray(v) for k, v in h[g].items()} if g != "q_frazil" else cp.asarray(h[g]))  # noqa: E731
                     for g in ("ocean", "ice", "air", "q_frazil")}
    for frazil in ("exact", "held"):
        tl = m.to_host(m.tangent(rec, st, end, dev(dx), mixing="held", frazil=frazil))
        w = D.mul(tl, D.norm_weights(bh, mask))
        ad = m.to_host(m.adjoint(rec, st, end, dev(w), scatter="deterministic", mixing="held", frazil=frazil))
        lhs, rhs = D.dot(tl, w), D.dot(dx, ad)
        assert lhs > 0 and rhs != 0 and abs(lhs - rhs) / lhs <= 1e-12, (frazil, lhs, rhs)
        ad2 = m.to_host(m.adjoint(rec, st, end, dev(w), scatter="deterministic", mixing="held", frazil=frazil))
        ck, stats = m.adjoint_checkpointed(m.copy_state(base), 4, lambda s1: dev(w), slots=2,
                                           scatter="deterministic", mixing="held", frazil=frazil)
        ck = m.to_host(ck)
        for g in ("ocean", "ice", "air"):
            for k in ad[g]:
                assert ad[g][k].tobytes() == ad2[g][k].tobytes() == ck[g][k].tobytes(), (frazil, g, k)
        assert stats["forward_steps"] == stats["optimal"]
