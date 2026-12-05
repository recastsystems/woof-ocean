# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The runtime's lincomb in one launch gives the bits the array operations give (x0 * c0, then
out + x * c term by term, every operation rounded on its own): the means of the ice-ocean stress
over the EVP subcycles and of the barotropic transports over the substeps, the sign flips and
the sums of the coupling."""
import numpy as np
import pytest

from gpuwm_ocean.runtime import LINCOMB_MAX_TERMS, _one_pass, lincomb_source


def test_the_source_never_contracts():
    for carry in (False, True):
        src = lincomb_source(5, carry, "k")
        body = src.split("{", 1)[1]
        assert "__dmul_rn" in body and "__dadd_rn" in body
        assert " * " not in body.replace("(long long)blockIdx.x * blockDim.x", "")
        assert " + " not in body.replace("blockDim.x + threadIdx.x", "")


def test_host_arrays_and_mixed_shapes_take_the_array_operations():
    a = np.zeros(4)
    assert not _one_pass(((1.0, a), (2.0, a)))


@pytest.mark.gpu
@pytest.mark.parametrize("n_terms", [1, 2, 3, 17, 30, 51, LINCOMB_MAX_TERMS, LINCOMB_MAX_TERMS + 1, 130])
def test_one_pass_bits_equal_the_array_operations(n_terms):
    import cupy as cp
    from gpuwm_ocean.runtime import Runtime
    rt = Runtime(4)
    rng = np.random.default_rng(n_terms)
    shape = (37, 91)
    xs = []
    for t in range(n_terms):
        x = rng.standard_normal(shape) * 10.0 ** rng.integers(-300, 300, size=shape)
        x.flat[:8] = (0.0, -0.0, np.inf, -np.inf, np.nan, 5e-324, -2.2e-308, 1.7976931348623157e308)
        xs.append(cp.asarray(np.roll(x, t)))
    cs = [float(c) for c in rng.standard_normal(n_terms)]
    cs[0] = -1.0
    if n_terms > 2:
        cs[1] = 1.0 / 30.0
    terms = list(zip(cs, xs))
    assert _one_pass(tuple(terms))
    got = rt.lincomb(terms)
    ref = xs[0] * np.float64(cs[0])
    for c, x in terms[1:]:
        ref = ref + x * np.float64(c)
    assert got.get().tobytes() == ref.get().tobytes()


@pytest.mark.gpu
def test_recorded_lincomb_keeps_its_terms():
    import cupy as cp
    from gpuwm_ocean.runtime import Recording, Runtime
    rt = Runtime(4)
    rt.recording = Recording()
    x = cp.arange(12.0).reshape(3, 4)
    out = rt.lincomb([(0.5, x), (2.0, x)])
    op = rt.recording.ops[-1]
    assert op.kind == "lincomb" and op.out is out and op.terms[0][1] is x and op.terms[1][0] == 2.0
    assert out.get().tolist() == (x * 0.5 + x * 2.0).get().tolist()
