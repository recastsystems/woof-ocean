# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The release build: the source distribution and a platform wheel built from it.

    python tools/build_release.py --out dist-linux                       (in the manylinux image)
    python tools/build_release.py --out dist-windows --sdist dist-linux/NAME-VERSION.tar.gz
                                                                         (on Windows)
    python tools/build_release.py --out dist-windows --sdist ... --plat win_amd64 \
        --cargo-target x86_64-pc-windows-gnullvm                         (the Windows wheel, on Linux)

A release is three files: one source distribution and two wheels, Linux x86-64
(``manylinux_2_28_x86_64``) and Windows x86-64 (``win_amd64``). The Linux run makes the source
distribution; the Windows run takes that same file with ``--sdist``, so both wheels are
built from the bytes that are published. The ``wheel`` jobs of .github/workflows/ci.yml do
exactly this. Each run:

1. builds the wheel from the source distribution, so the wheel is what a user who builds
   from the source distribution gets; setup.py builds the three Rust programs into it;
2. on Linux, runs ``auditwheel repair --plat PLAT``, which refuses a wheel whose programs
   need a newer C library or other libraries than PLAT allows, and gives the wheel its
   manylinux tag (PyPI refuses a plain ``linux_x86_64`` wheel); on Windows, reads each
   program's import table and refuses one that needs a library Windows itself does not
   provide;
3. checks the result against the source distribution: the tag is PLAT; exactly the three
   programs are in it (executable on Linux); every package file of the source distribution
   is in the wheel (kernels, generated derivative kernels, the data pins); the command
   entry, the licence files and the name and version are right; nothing lies outside the
   package; and, when twine is installed, ``twine check`` passes on every file;
4. writes SHA256SUMS and build.json beside the files.

It publishes nothing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PROGRAMS = ("gpuwm-ocean-remap", "gpuwm-ocean-bathy", "gpuwm-ocean-zbins")
PACKAGE = "gpuwm_ocean"
LICENCE_FILES = ("LICENSE", "NOTICE", "THIRD-PARTY-NOTICES.md")
# Libraries every supported Windows provides. A program that imports anything else would need
# a file shipped beside it.
WINDOWS_SYSTEM_DLLS = ("kernel32.dll", "ntdll.dll", "advapi32.dll", "bcrypt.dll", "bcryptprimitives.dll",
                       "userenv.dll", "ws2_32.dll", "ole32.dll", "oleaut32.dll", "shell32.dll",
                       "user32.dll", "synchronization.dll", "msvcrt.dll", "ucrtbase.dll")


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def project_name() -> tuple[str, str]:
    """The distribution name and version, from pyproject.toml (the one place they are written)."""
    import tomllib
    proj = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    return proj["name"], proj["version"]


def file_stem(name: str) -> str:
    """The name as it appears in file names (PEP 427 / 625: runs of -_. become one underscore)."""
    import re
    return re.sub(r"[-_.]+", "_", name).lower()


def pe_imports(data: bytes) -> list[str]:
    """The libraries a Windows program imports (the names in its PE import table)."""
    if data[:2] != b"MZ":
        raise ValueError("not a Windows program (no MZ header)")
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe:pe + 4] != b"PE\0\0":
        raise ValueError("not a Windows program (no PE header)")
    nsec, = struct.unpack_from("<H", data, pe + 6)
    optsize, = struct.unpack_from("<H", data, pe + 20)
    opt = pe + 24
    magic, = struct.unpack_from("<H", data, opt)
    ddir = opt + (112 if magic == 0x20B else 96)     # PE32+ or PE32
    imp_rva, _imp_size = struct.unpack_from("<II", data, ddir + 8)
    secs = []
    for i in range(nsec):
        s = opt + optsize + 40 * i
        vsize, vaddr, rsize, raddr = struct.unpack_from("<IIII", data, s + 8)
        secs.append((vaddr, max(vsize, rsize), raddr))

    def off(rva):
        for vaddr, size, raddr in secs:
            if vaddr <= rva < vaddr + size:
                return rva - vaddr + raddr
        raise ValueError(f"address {rva:#x} is in no section")

    names = []
    if imp_rva:
        p = off(imp_rva)
        while True:
            name_rva, = struct.unpack_from("<I", data, p + 12)
            if not any(struct.unpack_from("<IIIII", data, p)):
                break
            q = off(name_rva)
            names.append(data[q:data.index(b"\0", q)].decode("ascii"))
            p += 20
    return names


def windows_program_problems(name: str, data: bytes) -> list[str]:
    try:
        imports = pe_imports(data)
    except (ValueError, struct.error) as exc:
        return [f"{name}: {exc}"]
    bad = sorted(d for d in imports
                 if d.lower() not in WINDOWS_SYSTEM_DLLS and not d.lower().startswith("api-ms-win-"))
    return [f"{name}: needs {bad}, which Windows does not provide"] if bad else []


def sdist_package_files(sdist: Path) -> set[str]:
    """Every file of the package in the source distribution, as wheel paths."""
    out = set()
    with tarfile.open(sdist) as t:
        for m in t.getmembers():
            parts = m.name.split("/", 1)
            if m.isfile() and len(parts) == 2 and parts[1].startswith(PACKAGE + "/"):
                out.add(parts[1])
    return out


def check_wheel(whl: Path, plat: str, sdist: Path) -> list[str]:
    """What is wrong with a release wheel (empty when nothing is)."""
    name, version = project_name()
    stem = file_stem(name)
    windows = plat.startswith("win")
    bad = []
    if whl.name != f"{stem}-{version}-py3-none-{plat}.whl":
        bad.append(f"{whl.name}: expected {stem}-{version}-py3-none-{plat}.whl")
    with zipfile.ZipFile(whl) as z:
        infos = {i.filename: i for i in z.infolist() if not i.is_dir()}
        progs = {n: z.read(n) for n in infos if n.startswith(f"{PACKAGE}/libexec/")}
        dist_info = f"{stem}-{version}.dist-info"
        meta = z.read(f"{dist_info}/METADATA").decode("utf-8") if f"{dist_info}/METADATA" in infos else ""
        entry = (z.read(f"{dist_info}/entry_points.txt").decode("utf-8")
                 if f"{dist_info}/entry_points.txt" in infos else "")
    want = {f"{PACKAGE}/libexec/{p}{'.exe' if windows else ''}" for p in PROGRAMS}
    if set(progs) != want:
        bad.append(f"{whl.name}: programs are {sorted(progs)}, expected {sorted(want)}")
    for n, data in progs.items():
        if windows:
            bad += windows_program_problems(n, data)
        else:
            if data[:4] != b"\x7fELF":
                bad.append(f"{whl.name}: {n} is not an ELF program")
            if not (infos[n].external_attr >> 16) & 0o111:
                bad.append(f"{whl.name}: {n} is not executable")
    missing = sorted(sdist_package_files(sdist) - set(infos))
    if missing:
        bad.append(f"{whl.name}: package files of the source distribution that the wheel lacks: {missing[:10]}"
                   f" ({len(missing)} in all)")
    if "gpuwm-ocean = gpuwm_ocean.cli:main" not in entry.replace('"', ""):
        bad.append(f"{whl.name}: no gpuwm-ocean command entry")
    for f in LICENCE_FILES:
        if not any(n.startswith(dist_info + "/") and n.endswith("/" + f) for n in infos):
            bad.append(f"{whl.name}: {f} is not among the licence files")
    if f"\nName: {name}\n" not in "\n" + meta or f"\nVersion: {version}\n" not in meta:
        bad.append(f"{whl.name}: METADATA does not name {name} {version}")
    if "License-Expression: Apache-2.0" not in meta:
        bad.append(f"{whl.name}: METADATA has no License-Expression: Apache-2.0")
    stray = sorted(n for n in infos if not n.startswith((PACKAGE + "/", dist_info + "/")))
    if stray:
        bad.append(f"{whl.name}: files outside the package: {stray[:10]}")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--plat", default="win_amd64" if os.name == "nt" else "manylinux_2_28_x86_64",
                    help="the wheel's platform tag (default: manylinux_2_28_x86_64, or win_amd64 on Windows)")
    ap.add_argument("--sdist", type=Path,
                    help="build the wheel from this source distribution (the Linux run's) and do not "
                         "make another")
    ap.add_argument("--cargo-target", help="a Rust target triple, to build the programs for another "
                                           "platform (for example x86_64-pc-windows-gnullvm on Linux)")
    args = ap.parse_args(argv)
    if args.cargo_target == "x86_64-pc-windows-gnu":
        raise SystemExit("build_release: x86_64-pc-windows-gnu is refused: it links parts of GCC's runtime "
                         "library into the programs. Use x86_64-pc-windows-gnullvm, or build on Windows.")
    name, version = project_name()
    windows = args.plat.startswith("win")
    out = Path(args.out).resolve()
    given = args.sdist.resolve() if args.sdist else None
    if given is not None and not given.is_file():
        raise SystemExit(f"build_release: no source distribution at {given}")
    if out.exists():
        shutil.rmtree(out)
    raw = out / "raw"
    raw.mkdir(parents=True)
    env = dict(os.environ)
    if args.cargo_target:
        env["GPUWM_OCEAN_CARGO_TARGET"] = args.cargo_target
    # 1. the source distribution (made here, or the one given), then the wheel built from it
    if given is None:
        subprocess.run([sys.executable, "-m", "build", "--sdist", "--outdir", str(raw), str(ROOT)], check=True)
        sdists = sorted(raw.glob("*.tar.gz"))
        if len(sdists) != 1:
            raise SystemExit(f"build_release: expected one source distribution, found {sdists}")
        sdist = out / sdists[0].name
        shutil.move(str(sdists[0]), sdist)
    else:
        sdist = given
    if sdist.name != f"{file_stem(name)}-{version}.tar.gz":
        raise SystemExit(f"build_release: {sdist.name} is not {file_stem(name)}-{version}.tar.gz "
                         "(pyproject.toml names the distribution)")
    with tempfile.TemporaryDirectory(prefix="gpuwm-ocean-release-") as td:
        with tarfile.open(sdist) as t:
            t.extractall(td, filter="data")
        tree = Path(td) / sdist.name[:-len(".tar.gz")]
        subprocess.run([sys.executable, "-m", "build", "--wheel", "--outdir", str(raw), str(tree)],
                       check=True, env=env)
    wheels = sorted(raw.glob("*.whl"))
    if len(wheels) != 1:
        raise SystemExit(f"build_release: expected one wheel, found {wheels}")
    # 2. the programs must run where the tag says the wheel installs
    if windows:
        shutil.copy2(wheels[0], out / wheels[0].name)
    else:
        subprocess.run([sys.executable, "-m", "auditwheel", "show", str(wheels[0])], check=True)
        subprocess.run([sys.executable, "-m", "auditwheel", "repair", "--plat", args.plat, "-w", str(out),
                        str(wheels[0])], check=True)
    shutil.rmtree(raw)
    # 3. checks and records
    final = sorted(out.glob("*.whl"))
    if len(final) != 1:
        raise SystemExit(f"build_release: expected one wheel, found {final}")
    bad = check_wheel(final[0], args.plat, sdist)
    if bad:
        raise SystemExit("build_release: " + "; ".join(bad))
    files = sorted(p for p in out.iterdir() if p.suffix in (".whl", ".gz"))
    twine = "not installed"
    try:
        import twine as _twine  # noqa: F401
    except ImportError:
        print("build_release: twine is not installed; 'twine check' not run")
    else:
        subprocess.run([sys.executable, "-m", "twine", "check", "--strict"] + [str(p) for p in files]
                       + ([str(sdist)] if given is not None else []), check=True)
        twine = "passed"
    (out / "SHA256SUMS").write_text("".join(f"{_sha256(p)}  {p.name}\n" for p in files))
    libc = platform.libc_ver()
    with zipfile.ZipFile(final[0]) as z:
        members = sum(1 for i in z.infolist() if not i.is_dir())
    rec = {"name": name, "version": version,
           "files": {p.name: {"sha256": _sha256(p), "bytes": p.stat().st_size} for p in files},
           "built_from_sdist": {"name": sdist.name, "sha256": _sha256(sdist)},
           "plat": args.plat, "cargo_target": args.cargo_target, "wheel_members": members,
           "twine_check": twine, "builder": platform.platform(), "builder_libc": list(libc),
           "python": platform.python_version()}
    (out / "build.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
