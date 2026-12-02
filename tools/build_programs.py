# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""Build the package's programs (Rust, no external crates) into gpuwm_ocean/libexec.

    python tools/build_programs.py            cargo build --release each crate and copy it in
    python tools/build_programs.py --test     cargo test each crate
    python tools/build_programs.py --target x86_64-pc-windows-gnullvm     build for another platform

gpuwm-ocean-remap (rust/remap), gpuwm-ocean-bathy (rust/bathy) and gpuwm-ocean-zbins (rust/zbins). The release build runs
this before building the platform wheel; a source checkout runs it once.

``--target`` (or the environment variable ``GPUWM_OCEAN_CARGO_TARGET``, which setup.py also
reads) names a Rust target triple other than the builder's own; its standard library must be
installed (``rustup target add TRIPLE``) and a linker for it must be on PATH. On Windows the
programs are linked with the C runtime inside them, so they need no runtime installed beside
them.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
CRATES = {"remap": "gpuwm-ocean-remap", "bathy": "gpuwm-ocean-bathy", "zbins": "gpuwm-ocean-zbins"}
LIBEXEC = ROOT / "gpuwm_ocean" / "libexec"
TARGET_ENV = "GPUWM_OCEAN_CARGO_TARGET"


def is_windows(target: str | None) -> bool:
    """Whether the programs are built for Windows (by triple, or on Windows itself)."""
    return "windows" in target if target else os.name == "nt"


def program_names(target: str | None) -> list[str]:
    """The file names the programs have in gpuwm_ocean/libexec for this target."""
    return [exe + (".exe" if is_windows(target) else "") for exe in CRATES.values()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--test", action="store_true", help="run cargo test instead of building")
    ap.add_argument("--target", default=os.environ.get(TARGET_ENV) or None,
                    help=f"a Rust target triple to build for (default: the builder's own; ${TARGET_ENV})")
    args = ap.parse_args(argv)
    cargo = shutil.which("cargo")
    if cargo is None:
        raise SystemExit("build_programs: cargo is not on PATH")
    # Rust writes the source paths of the standard library and of the crate into the binary
    # (panic locations). Map the builder's home and this checkout to neutral names, so a
    # shipped program carries no account name or machine path; checked after each build.
    home = str(Path.home())
    flags = [f for f in os.environ.get("RUSTFLAGS", "").split() if f]
    flags += [f"--remap-path-prefix={home}=/build/home", f"--remap-path-prefix={ROOT}=/build/gpuwm-ocean"]
    if is_windows(args.target):
        # the C runtime goes inside the program: no Visual C++ runtime to install beside it
        flags += ["-C", "target-feature=+crt-static"]
        # no link time in the program's header, so two builds of one source give the same bytes
        gnu = "-gnu" in (args.target or "")
        flags += ["-C", "link-arg=-Wl,--no-insert-timestamp" if gnu else "link-arg=/Brepro"]
    target = ROOT / "rust" / "target"
    # CARGO_ENCODED_RUSTFLAGS keeps a flag whole when a path in it has a space
    env = {k: v for k, v in os.environ.items() if k != "RUSTFLAGS"}
    env.update(CARGO_TARGET_DIR=str(target), CARGO_ENCODED_RUSTFLAGS="\x1f".join(flags))
    triple = ["--target", args.target] if args.target else []
    built = target / args.target / "release" if args.target else target / "release"
    for (crate, _exe), name in zip(CRATES.items(), program_names(args.target)):
        manifest = ROOT / "rust" / crate / "Cargo.toml"
        if args.test:
            subprocess.run([cargo, "test", "--locked", "--offline", "--manifest-path", str(manifest)] + triple,
                           check=True, env=env)
            continue
        subprocess.run([cargo, "build", "--release", "--locked", "--offline", "--manifest-path", str(manifest)]
                       + triple, check=True, env=env)
        LIBEXEC.mkdir(parents=True, exist_ok=True)
        data = (built / name).read_bytes()
        for leak in {home, str(ROOT)}:
            if leak and leak.encode() in data:
                raise SystemExit(f"build_programs: {name} still carries the build path {leak!r}")
        shutil.copy2(built / name, LIBEXEC / name)
        print(f"build_programs: {LIBEXEC.relative_to(ROOT) / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
