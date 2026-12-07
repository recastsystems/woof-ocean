# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The fast forward path's switch (no card needed): on by default, GPUWM_OCEAN_FAST=0 the way back to
the reference kernels, strict numerics and the smoothed model selecting the reference kernels by
themselves and saying so in one line, an explicit request for the fast path with either refused by
name, and its kernels keeping the reference kernels' named parameters."""
import argparse
import re

import pytest

from gpuwm_ocean import cli
from gpuwm_ocean import fast_forward as F
from gpuwm_ocean import params as P
from gpuwm_ocean.cli import main


@pytest.mark.parametrize("value, asked, on", [(None, None, True), ("", None, True), (" ", None, True),
                                              ("0", False, False), ("off", False, False), ("no", False, False),
                                              ("FALSE", False, False), ("1", True, True), ("on", True, True),
                                              ("TRUE", True, True), (" yes ", True, True)])
def test_the_fast_path_is_the_default_and_zero_turns_it_off(monkeypatch, value, asked, on):
    if value is None:
        monkeypatch.delenv(F.ENV, raising=False)
    else:
        monkeypatch.setenv(F.ENV, value)
    assert F.asked() is asked
    assert F.requested() is on
    assert F.env_on() is on
    # an explicit argument wins over the environment
    assert F.requested(False) is False and F.requested(True) is True


@pytest.mark.parametrize("value", [None, "0"])
@pytest.mark.parametrize("strict, smooth", [(True, False), (False, True), (True, True)])
def test_strict_and_the_smoothed_model_select_the_reference_kernels(monkeypatch, value, strict, smooth):
    if value is None:
        monkeypatch.delenv(F.ENV, raising=False)
    else:
        monkeypatch.setenv(F.ENV, value)
    assert F.requested(strict=strict, smooth=smooth) is False
    assert F.requested(False, strict=strict, smooth=smooth) is False


def test_asking_for_the_fast_path_with_strict_or_smooth_is_refused(monkeypatch):
    monkeypatch.delenv(F.ENV, raising=False)
    with pytest.raises(ValueError, match="strict") as e:
        F.requested(True, strict=True)
    assert str(e.value) == F.STRICT_REFUSAL
    with pytest.raises(ValueError) as e:
        F.requested(True, smooth=True)
    assert str(e.value) == F.SMOOTH_REFUSAL
    monkeypatch.setenv(F.ENV, "1")
    with pytest.raises(ValueError) as e:
        F.requested(strict=True)
    assert str(e.value) == F.STRICT_REFUSAL


def test_an_unreadable_value_is_refused(monkeypatch, capsys):
    monkeypatch.setenv(F.ENV, "fast")
    with pytest.raises(ValueError, match=F.ENV):
        F.requested()
    with pytest.raises(SystemExit) as e:
        main(["run", "--grid", "idealized-5deg", "--days", "1", "--out", "x"])
    assert e.value.code == 2
    assert F.ENV in capsys.readouterr().err


@pytest.mark.parametrize("extra, refusal", [(["--strict"], F.STRICT_REFUSAL),
                                            (["--regularise", "limiter", "--smooth-forward"], F.SMOOTH_REFUSAL)])
@pytest.mark.parametrize("door", [["run", "--grid", "idealized-5deg", "--days", "1"],
                                  ["real", "--date", "2026-11-08"]])
def test_strict_and_the_smoothed_model_refuse_an_explicit_request_by_name(monkeypatch, capsys, tmp_path, door,
                                                                          extra, refusal):
    """GPUWM_OCEAN_FAST=1 with --strict or --smooth-forward: refused before any card work or
    download, one message that names the switch."""
    monkeypatch.setenv(F.ENV, "1")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as e:
        main(door + ["--out", "x"] + extra)
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert refusal in err and F.ENV in err
    assert not (tmp_path / "x").exists()


@pytest.mark.parametrize("value", [None, "0"])
@pytest.mark.parametrize("flags, note", [({"strict": True}, F.STRICT_NOTE),
                                         ({"smooth_forward": True}, F.SMOOTH_NOTE)])
def test_strict_and_the_smoothed_model_say_in_one_line_that_they_take_the_reference_kernels(
        monkeypatch, capsys, value, flags, note):
    """--strict and --smooth-forward are not refused with the switch unset or 0: they take the
    reference kernels, and the one line naming the forward says so. Without them the line names
    the default (the switch unset) or the reference kernels GPUWM_OCEAN_FAST=0 asked for. The
    check itself says nothing."""
    if value is None:
        monkeypatch.delenv(F.ENV, raising=False)
    else:
        monkeypatch.setenv(F.ENV, value)
    cli._check_fast(argparse.Namespace(**flags))
    assert capsys.readouterr().err == ""
    cli._say_forward(argparse.Namespace(**flags))
    assert capsys.readouterr().err == note + "\n"
    cli._say_forward(argparse.Namespace())          # neither
    assert capsys.readouterr().err == (F.DEFAULT_NOTE if value is None else F.OFF_NOTE) + "\n"


def test_the_model_refuses_an_explicit_request_with_strict_before_card_work():
    from gpuwm_ocean import grid as G
    from gpuwm_ocean.model import CoupledOceanIce
    grid = G.idealized(*G.GRIDS["idealized-5deg"][:3])
    with pytest.raises(ValueError, match="strict"):
        CoupledOceanIce(grid, {}, {}, strict=True, fast=True)
    with pytest.raises(ValueError, match="smooth"):
        CoupledOceanIce(grid, {}, {}, regularise=("limiter",), smooth_forward=True, fast=True)


def test_fast_kernels_keep_the_named_parameters_defaults():
    """A model at every default passes no -D option, so each kernel file's own default applies:
    the fast file's must be the table's (a different token would move a default run)."""
    text = F.KERNEL_FILE.read_text()
    used = 0
    for p in P.PARAMETERS.values():
        m = re.search(rf"#ifndef {p.macro}\n#define {p.macro} (\S+)\n#endif", text)
        if f"(real){p.macro}" not in text:
            assert m is None, p.macro           # a macro the fast file defines it also uses
            continue
        assert m, p.macro
        assert float(m.group(1)) == p.default, p.name
        used += 1
    # the three parameters of the kernels the fast file replaces (the others' kernels are reused)
    assert used == 3


def test_every_fast_kernel_is_in_the_file_once():
    text = F.KERNEL_FILE.read_text()
    names = re.findall(r'extern "C" __global__ (?:__launch_bounds__\(\d+\) )?void (\w+)\(', text)
    assert sorted(names) == sorted(F.FAST_KERNELS)


def test_polar_bands():
    assert F.polar_bands([0.0, 0.0]) == []
    assert F.polar_bands([0.1, 0.2, 0.0, 0.0, 0.3, 0.0, 0.1, 0.1]) == [(0, 2), (4, 1), (6, 2)]
