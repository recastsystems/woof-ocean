# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The three Rust programs are named alike everywhere: the builder, setup.py (what a wheel must
carry) and the release build's wheel check, which refuses a wheel whose programs differ."""
import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _const(path, name):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{path}: no {name}")


def test_the_builder_setup_and_the_release_check_name_the_same_three_programs():
    if not (ROOT / "tools" / "build_programs.py").is_file() or not (ROOT / "setup.py").is_file():
        pytest.skip("needs a source checkout (tools/ and setup.py beside tests/)")
    crates = _const("tools/build_programs.py", "CRATES")
    setup = _const("setup.py", "PROGRAMS")
    release = _const("tools/build_release.py", "PROGRAMS")
    assert tuple(crates.values()) == tuple(setup) == tuple(release)
    assert set(release) == {"gpuwm-ocean-remap", "gpuwm-ocean-bathy", "gpuwm-ocean-zbins"}
    for crate in crates:
        assert (ROOT / "rust" / crate / "Cargo.lock").is_file()
