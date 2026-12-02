# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""Regenerate the committed tangent-linear and adjoint kernels of gpuwm_ocean.

    python tools/regen.py --gpuwm-src PATH          write gpuwm_ocean/kernels/generated/
    python tools/regen.py --gpuwm-src PATH --check  regenerate into a temporary folder and
                                                    fail on any byte that differs
    python tools/regen.py --generator EXE [--check] use an already built cuda-ad-gen

The generator is gpuwm's ``cuda-ad-gen`` (``tools/ad/cuda-ad-gen`` in the gpuwm source tree,
Rust with no external crates, built here with cargo in about 2 s). This repository keeps no
copy of it: ``tools/GENERATOR.json`` names the gpuwm revision the committed files were made
with. The input of each entry is a forward kernel of this package
(``gpuwm_ocean/kernels/<file>.cu``); each generated header names that file, its sha256 and its
notice, and ``MANIFEST.json`` lists the entries.

A developer and CI tool. Users never need cargo, and nothing is generated at run time.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
KERNELS = ROOT / "gpuwm_ocean" / "kernels"
GENERATED = KERNELS / "generated"
MANIFEST = GENERATED / "MANIFEST.json"
SPEC = KERNELS / "spec.json"


def build_generator(gpuwm_src: Path, target_dir: Path) -> Path:
    crate = gpuwm_src / "tools" / "ad" / "cuda-ad-gen"
    if not (crate / "Cargo.toml").exists():
        raise SystemExit(f"regen: no cuda-ad-gen crate under {crate}")
    cargo = shutil.which("cargo")
    if cargo is None:
        raise SystemExit("regen: cargo is not on PATH; pass --generator PATH to a built cuda-ad-gen")
    subprocess.run([cargo, "build", "--release", "--locked", "--offline", "--quiet",
                    "--manifest-path", str(crate / "Cargo.toml")],
                   check=True, env={**os.environ, "CARGO_TARGET_DIR": str(target_dir)})
    exe = target_dir / "release" / ("cuda-ad-gen.exe" if os.name == "nt" else "cuda-ad-gen")
    if not exe.exists():
        raise SystemExit(f"regen: cargo built no {exe}")
    return exe


def entries() -> list[dict]:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))["entries"]


def generate(generator: Path, out_dir: Path) -> list[str]:
    written = []
    for e in entries():
        src = KERNELS / e["source"]
        data = src.read_bytes()
        cmd = [str(generator), "--input", str(src), "--out-dir", str(out_dir), "--stem", e["stem"],
               "--spec", str(SPEC),
               "--source-label", f"gpuwm_ocean/kernels/{e['source']}",
               "--source-sha256", hashlib.sha256(data).hexdigest(),
               "--notice", e["notice"], "--strip-comments"]
        for k in e["kernels"]:
            cmd += ["--kernel", k]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        written += [f"{e['stem']}_tl.cu", f"{e['stem']}_ad.cu", f"{e['stem']}_ad_meta.json"]
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="fail if regenerating changes any committed byte")
    ap.add_argument("--generator", type=Path, help="a built cuda-ad-gen")
    ap.add_argument("--gpuwm-src", type=Path, help="a gpuwm source checkout at the revision in tools/GENERATOR.json")
    args = ap.parse_args(argv)
    if args.generator is None and args.gpuwm_src is None:
        ap.error("give --gpuwm-src PATH (a gpuwm source checkout) or --generator EXE")
    with tempfile.TemporaryDirectory(prefix="gpuwm-ocean-regen-") as tmp:
        generator = args.generator or build_generator(args.gpuwm_src, Path(tmp) / "target")
        out = Path(tmp) / "out" if args.check else GENERATED
        out.mkdir(parents=True, exist_ok=True)
        names = generate(generator, out)
        if not args.check:
            print(f"regen: wrote {len(names)} files to {GENERATED.relative_to(ROOT)}")
            return 0
        bad = [n for n in names
               if not (GENERATED / n).exists() or (GENERATED / n).read_bytes() != (out / n).read_bytes()]
        stale = sorted(p.name for p in GENERATED.glob("*") if p.name != "MANIFEST.json" and p.name not in names)
        for n in bad:
            print(f"regen --check: {n} differs from what the generator writes now")
        for n in stale:
            print(f"regen --check: {n} is committed but no manifest entry writes it")
        if bad or stale:
            print("regen --check: run python tools/regen.py and commit the result")
            return 1
        print(f"regen --check: {len(names)} generated files match the committed bytes")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
