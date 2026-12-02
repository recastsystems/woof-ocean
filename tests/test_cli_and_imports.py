# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
import subprocess
import sys

import pytest

from gpuwm_ocean.cli import FP32_REFUSAL, build_parser, main


def test_parser_has_the_doors():
    text = build_parser().format_help()
    for door in ("run", "adjoint-test", "sensitivity", "fetch", "init"):
        assert door in text


def test_float32_is_refused_by_name(capsys):
    with pytest.raises(SystemExit) as e:
        main(["run", "--grid", "idealized-5deg", "--days", "1", "--out", "x", "--precision", "fp32"])
    assert e.value.code == 2
    assert FP32_REFUSAL in capsys.readouterr().err


def test_forward_imports_load_no_derivative_code():
    code = ("import sys, gpuwm_ocean, gpuwm_ocean.model, gpuwm_ocean.cli, gpuwm_ocean.runtime, "
            "gpuwm_ocean.ad.fd_worker\n"
            "print(sorted(m for m in sys.modules if m == 'gpuwm' or m.startswith('gpuwm.')))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"


def test_mixing_and_frazil_default_exact():
    ap = build_parser()
    for door in (["sensitivity", "--steps", "6", "--out", "x"], ["adjoint-test"]):
        a = ap.parse_args(door)
        assert a.mixing == "exact" and a.frazil == "exact"
        a = ap.parse_args(door + ["--mixing", "held", "--frazil", "held"])
        assert a.mixing == "held" and a.frazil == "held"
    from gpuwm_ocean.runtime import check_mode
    with pytest.raises(ValueError):
        check_mode("mixing", "frozen")


def _card():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@pytest.mark.skipif(_card(), reason="this machine has a card")
@pytest.mark.parametrize("door", [
    ["run", "--grid", "idealized-5deg", "--days", "1", "--out", "x"],
    ["adjoint-test", "--grid", "idealized-5deg"],
    ["sensitivity", "--grid", "idealized-5deg", "--steps", "6", "--out", "x"],
    ["real", "--date", "2026-11-08", "--out", "x"],
])
def test_without_a_card_each_door_stops_and_says_why(door, capsys, tmp_path, monkeypatch):
    """No traceback, no download, no output folder: one line that names what is missing."""
    from gpuwm_ocean.cli import NO_CARD, NO_CUPY
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as e:
        main(door)
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert NO_CUPY in err or NO_CARD in err
    assert not (tmp_path / "x").exists()
