# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""Named parameters: every default is the value written in its kernel, a model at every default
passes no -D option (so it compiles the released tokens), unknown names and variants are refused."""
import re

import pytest

from gpuwm_ocean import params as P
from gpuwm_ocean.runtime import KERNEL_DIR


def test_kernel_defaults_equal_the_table():
    for p in P.PARAMETERS.values():
        for f in [KERNEL_DIR / p.kernel] + sorted((KERNEL_DIR / "smooth").glob(p.kernel)):
            text = f.read_text()
            m = re.search(rf"#ifndef {p.macro}\n#define {p.macro} (\S+)\n#endif", text)
            assert m, (f, p.macro)
            assert float(m.group(1)) == p.default, (f, p.name)
            assert f"(real){p.macro}" in text, (f, p.macro)


def test_defaults_pass_no_defines():
    assert P.defines(P.resolve(None)) == []
    assert P.defines(P.resolve({n: p.default for n, p in P.PARAMETERS.items()})) == []
    d = P.defines(P.resolve({"ice_strength_cp": 15}))
    assert d == ["-DOCN_ICE_CP=15.0"]
    assert len(P.defines(P.resolve(P.tuned_values()))) == sum(p.tuned != p.default for p in P.PARAMETERS.values())


def test_unknown_or_bad_values_are_refused():
    with pytest.raises(ValueError):
        P.resolve({"ice_strenght_cp": 15})
    with pytest.raises(ValueError):
        P.resolve({"visc_cfl": -1})
    with pytest.raises(ValueError):
        P.check_regularise(["kpp", "everything"])
    assert P.check_regularise(["ice-ramps", "kpp", "kpp"]) == ("ice_ramps", "kpp")


def test_cli_wires_the_opt_ins():
    from gpuwm_ocean.cli import _spec, build_parser
    a = build_parser().parse_args(["run", "--days", "1", "--out", "x"])
    assert _spec(a)["options"] == {}
    a = build_parser().parse_args(["run", "--days", "1", "--out", "x", "--tuned", "--param", "visc_cfl=0.05",
                                   "--regularise", "kpp,limiter", "--smooth-forward"])
    o = _spec(a)["options"]
    assert o["params"]["visc_cfl"] == 0.05 and o["params"]["ice_strength_cp"] == 15.0
    assert o["regularise"] == ["kpp", "limiter"] and o["smooth_forward"] is True
    a = build_parser().parse_args(["run", "--days", "1", "--out", "x", "--smooth-forward"])
    with pytest.raises(SystemExit):
        _spec(a)
    a = build_parser().parse_args(["run", "--days", "1", "--out", "x", "--regularise", "kpp,limiter"])
    with pytest.raises(SystemExit):
        _spec(a)
    a = build_parser().parse_args(["run", "--days", "1", "--out", "x", "--regularise", "limiter,ice_ramps"])
    assert _spec(a)["options"]["regularise"] == ["ice_ramps", "limiter"]


def test_kpp_derivative_alone_is_refused_by_name():
    with pytest.raises(ValueError, match="regularise='kpp' without smooth_forward is refused"):
        P.check_combination(["kpp"], False)
    P.check_combination(["kpp"], True)
    P.check_combination(["limiter", "ice_ramps"], False)


def test_float32_is_refused_by_name(capsys):
    from gpuwm_ocean.cli import main
    with pytest.raises(SystemExit) as e:
        main(["run", "--days", "1", "--out", "x", "--precision", "fp32"])
    assert e.value.code == 2
    assert "float32 is refused: its salt budget does not close" in capsys.readouterr().err
