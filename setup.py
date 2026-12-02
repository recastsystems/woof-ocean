# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""Build details setuptools cannot say declaratively.

Every wheel carries the three programs in ``gpuwm_ocean/libexec`` (the remapping and bathymetry
builders, and the RTOFS depth-bin converter); without them no grid can be built and no run can start. So:

- a wheel is always a platform wheel (``py3-none-<platform>``);
- building a wheel from a tree that has no staged programs (a source distribution, or a fresh
  checkout) builds them first with ``tools/build_programs.py``, which needs Rust's ``cargo``;
  without cargo the build stops and says so, instead of making a wheel that cannot run;
- a wheel never carries a program built for another platform: a ``libexec`` that holds
  anything but this build's three programs stops the build;
- the wheel built here carries the builder's plain platform tag; the release build
  (``tools/build_release.py``) gives a Linux wheel its manylinux tag through
  ``auditwheel repair``, which first checks that the programs keep to that tag's C library;
- ``GPUWM_OCEAN_CARGO_TARGET`` (a Rust target triple) builds the programs, and tags the
  wheel, for that platform instead of the builder's (the Windows wheel can be built on
  Linux this way).
"""
import os
from pathlib import Path
import subprocess
import sys

from setuptools import setup
from setuptools.command.build_py import build_py as _BuildPy
from setuptools.dist import Distribution

try:
    from setuptools.command.bdist_wheel import bdist_wheel as _BdistWheel
except ImportError:  # pragma: no cover - older setuptools
    from wheel.bdist_wheel import bdist_wheel as _BdistWheel

HERE = Path(__file__).resolve().parent
LIBEXEC = HERE / "gpuwm_ocean" / "libexec"
PROGRAMS = ("gpuwm-ocean-remap", "gpuwm-ocean-bathy", "gpuwm-ocean-zbins")
TARGET = os.environ.get("GPUWM_OCEAN_CARGO_TARGET") or None
# Rust target triple -> wheel platform tag, for a wheel built on another platform
PLATFORM_OF_TARGET = {
    "x86_64-pc-windows-msvc": "win_amd64",
    "x86_64-pc-windows-gnullvm": "win_amd64",
}
# x86_64-pc-windows-gnu is left out on purpose: that target links parts of GCC's runtime
# library into the programs, which a published wheel must not carry (THIRD-PARTY-NOTICES.md).


def _names():
    windows = "windows" in TARGET if TARGET else os.name == "nt"
    return [p + (".exe" if windows else "") for p in PROGRAMS]


def _missing_programs():
    return [n for n in _names() if not (LIBEXEC / n).is_file()]


def _foreign_programs():
    if not LIBEXEC.is_dir():
        return []
    return sorted(p.name for p in LIBEXEC.iterdir() if p.name not in _names())


def _ensure_programs():
    foreign = _foreign_programs()
    if foreign:
        raise SystemExit(f"setup.py: gpuwm_ocean/libexec holds {foreign}, which this wheel must not carry "
                         f"(it carries {_names()}). Remove them and build again.")
    missing = _missing_programs()
    if not missing:
        return
    builder = HERE / "tools" / "build_programs.py"
    if not builder.is_file():
        raise SystemExit(f"setup.py: the programs {missing} are not staged and tools/build_programs.py "
                         "is not in this tree")
    print(f"setup.py: building the programs {missing} with tools/build_programs.py", flush=True)
    rc = subprocess.run([sys.executable, str(builder)], cwd=str(HERE)).returncode
    if rc != 0 or _missing_programs():
        raise SystemExit("setup.py: gpuwm-ocean needs its three Rust programs, and building them failed. "
                         "Install Rust (https://rustup.rs, which provides cargo) and build again, or "
                         "install a published wheel, which carries them.")


class BuildPy(_BuildPy):
    def run(self):
        _ensure_programs()
        super().run()


class BinaryDistribution(Distribution):
    """The programs make every wheel a platform wheel: its files go to platlib, the root of a
    wheel that is not pure (auditwheel refuses programs found under purelib)."""

    def has_ext_modules(self):
        return True


class BdistWheel(_BdistWheel):
    def get_tag(self):
        _py, _abi, plat = super().get_tag()
        if TARGET:
            if TARGET not in PLATFORM_OF_TARGET:
                raise SystemExit(f"setup.py: no wheel platform tag is known for GPUWM_OCEAN_CARGO_TARGET="
                                 f"{TARGET!r} (known: {sorted(PLATFORM_OF_TARGET)})")
            plat = PLATFORM_OF_TARGET[TARGET]
        return "py3", "none", plat


setup(distclass=BinaryDistribution, cmdclass={"build_py": BuildPy, "bdist_wheel": BdistWheel})
