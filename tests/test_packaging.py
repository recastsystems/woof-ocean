# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""What a published package must hold: every kernel and data file, the programs under the
name each platform gives them, one place for the distribution's name, and the licence files.

The tree tests need the source tree (pyproject.toml beside tests/); from an installed wheel
with only tests/ copied they skip.
"""
import fnmatch
import importlib.util
from pathlib import Path
import struct

import pytest

import gpuwm_ocean
from gpuwm_ocean import remap as R

ROOT = Path(__file__).resolve().parents[1]
IN_TREE = (ROOT / "pyproject.toml").is_file() and (ROOT / "tools" / "build_release.py").is_file()
tree = pytest.mark.skipif(not IN_TREE, reason="needs the source tree (pyproject.toml, tools/)")


def _tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _project():
    import tomllib
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_program_file_names_by_platform():
    assert R.program_file("gpuwm-ocean-remap", windows=False) == "gpuwm-ocean-remap"
    assert R.program_file("gpuwm-ocean-remap", windows=True) == "gpuwm-ocean-remap.exe"
    assert R.program_file("gpuwm-ocean-bathy.exe", windows=True) == "gpuwm-ocean-bathy.exe"


def test_program_is_found_under_its_platform_name(tmp_path, monkeypatch):
    exe = tmp_path / R.program_file("gpuwm-ocean-remap")
    exe.write_bytes(b"")
    monkeypatch.setenv("GPUWM_OCEAN_LIBEXEC", str(tmp_path))
    assert R.program("gpuwm-ocean-remap") == exe


def test_a_missing_program_says_how_to_get_it(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "LIBEXEC", tmp_path / "nothing")
    monkeypatch.delenv("GPUWM_OCEAN_LIBEXEC", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="tools/build_programs.py"):
        R.program("gpuwm-ocean-remap")


def test_installed_package_has_its_kernels_and_pins():
    pkg = Path(gpuwm_ocean.__file__).resolve().parent
    assert len(list((pkg / "kernels").glob("*.cu"))) == 14
    assert len(list((pkg / "kernels" / "smooth").glob("*.cu"))) == 3
    assert len(list((pkg / "kernels" / "fast").glob("*.cu"))) == 1
    assert (pkg / "kernels" / "spec.json").is_file()
    assert (pkg / "kernels" / "generated" / "MANIFEST.json").is_file()
    assert len(list((pkg / "kernels" / "generated").glob("*_ad.cu"))) == 17
    assert len(list((pkg / "kernels" / "generated").glob("*_tl.cu"))) == 17
    assert (pkg / "data" / "pins.json").is_file()
    assert (pkg / "data" / "rivers-dai2017.tsv").is_file()


@tree
def test_every_package_file_is_declared_package_data():
    """A file under gpuwm_ocean/ that no package-data line matches is left out of the wheel."""
    cfg = _project()["tool"]["setuptools"]
    patterns = cfg["package-data"]
    pkg = ROOT / "gpuwm_ocean"
    missed = []
    for p in sorted(pkg.rglob("*")):
        rel = p.relative_to(pkg)
        if not p.is_file() or p.suffix == ".py" or {"__pycache__", "libexec"} & set(rel.parts):
            continue
        owners = [(name, pats) for name, pats in patterns.items()
                  if (rel_to := _under(name, rel)) is not None
                  and any(_glob(rel_to, pat) for pat in pats)]
        if not owners:
            missed.append(rel.as_posix())
    assert not missed, f"not in [tool.setuptools.package-data]: {missed}"
    listed = set(cfg["packages"])
    on_disk = {".".join(p.parent.relative_to(ROOT).parts) for p in pkg.rglob("__init__.py")}
    assert on_disk <= listed, f"packages on disk {sorted(on_disk)} not all listed in {sorted(listed)}"
    for name in listed:
        assert (ROOT / Path(*name.split("."))).is_dir(), f"listed package {name} has no folder"


def _glob(path: str, pattern: str) -> bool:
    """setuptools' package-data matching: a ``*`` does not cross a folder."""
    a, b = path.split("/"), pattern.split("/")
    return len(a) == len(b) and all(fnmatch.fnmatchcase(x, y) for x, y in zip(a, b))


def _under(package: str, rel: Path):
    """``rel`` (relative to gpuwm_ocean/) as a path relative to ``package``'s folder, or None."""
    sub = package.split(".")[1:]
    if list(rel.parts[:len(sub)]) != sub:
        return None
    return "/".join(rel.parts[len(sub):])


@tree
def test_the_name_is_written_in_one_place():
    sn = _tool("set_name")
    name = sn.current_name()
    assert _project()["project"]["name"] == name
    lines = sn.install_lines(name)
    assert lines, "README.md shows no pip install line of the distribution"
    import re
    for p in sn.doc_files():
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"\bpip install\b", line) and "gpuwm-ocean" in line.split("pip install", 1)[1]:
                assert sn.install_pattern(name).search(line), (
                    f"{p.name}:{i} installs under another name than pyproject.toml's {name!r}: {line.strip()}")


@tree
def test_no_message_of_the_package_spells_the_distribution_name(monkeypatch):
    """Messages that tell the user what to install ask the installed distribution for its name;
    a source checkout with no distribution of it installed reads pyproject.toml's name.

    Both follow whatever name pyproject.toml carries (``tools/set_name.py``). An environment
    that also has an installed wheel of the package under another name reports that wheel's
    name, which is what that wheel's user must give pip."""
    import importlib.metadata as md
    import re
    name = _tool("set_name").current_name()
    installed = md.packages_distributions().get("gpuwm_ocean") or []
    if installed:
        assert gpuwm_ocean.distribution_name() == installed[0]
    monkeypatch.setattr(md, "packages_distributions", lambda: {})
    assert gpuwm_ocean.distribution_name() == name
    bad = []
    for p in (ROOT / "gpuwm_ocean").rglob("*.py"):
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"pip install.*" + re.escape(name), line):
                bad.append(f"{p.relative_to(ROOT).as_posix()}:{i}")
    assert not bad, f"a pip install line in the package spells the name: {bad}"


@tree
def test_set_name_rewrites_the_name_line_and_the_install_lines(tmp_path, monkeypatch):
    sn = _tool("set_name")
    (tmp_path / "docs").mkdir()
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "gpuwm-ocean"\nversion = "0.1.0"\n')
    (tmp_path / "README.md").write_text('pip install "gpuwm-ocean[gpu-cu13,maps]"\ngpuwm-ocean run --days 2\n')
    (tmp_path / "docs" / "install.md").write_text("pip install --no-binary :all: gpuwm-ocean\n")
    monkeypatch.setattr(sn, "ROOT", tmp_path)
    assert sn.main(["some-other-name"]) == 0
    assert 'name = "some-other-name"' in (tmp_path / "pyproject.toml").read_text()
    assert (tmp_path / "README.md").read_text() == ('pip install "some-other-name[gpu-cu13,maps]"\n'
                                                    "gpuwm-ocean run --days 2\n")
    assert (tmp_path / "docs" / "install.md").read_text() == "pip install --no-binary :all: some-other-name\n"


@tree
def test_licence_files_exist_and_are_shipped():
    proj = _project()["project"]
    assert proj["license"] == "Apache-2.0"
    for f in ("LICENSE", "NOTICE", "THIRD-PARTY-NOTICES.md"):
        assert f in proj["license-files"] and (ROOT / f).is_file()
        assert f in (ROOT / "MANIFEST.in").read_text()
    assert "Apache License" in (ROOT / "LICENSE").read_text(encoding="utf-8")


@tree
def test_every_source_file_names_its_licence():
    """Each source file carries the SPDX line; generated kernels carry it from their source."""
    bad = []
    for pat in ("gpuwm_ocean/**/*.py", "gpuwm_ocean/**/*.cu", "tools/*.py", "tests/*.py", "rust/*/src/*.rs",
                "setup.py"):
        for p in ROOT.glob(pat):
            head = p.read_text(encoding="utf-8")[:600]
            if p.parent.name == "generated":
                # written by the generator: the notice line names the source file and its licence
                ok = "// Notice: generated from gpuwm_ocean/kernels/" in head and "(Apache-2.0, " in head
            else:
                ok = "SPDX-License-Identifier: Apache-2.0" in head and "Copyright 2026 ArWen contributors" in head
            if not ok:
                bad.append(p.relative_to(ROOT).as_posix())
    assert not bad, f"no licence line in the first lines of: {bad}"


def _pe(imports):
    """A minimal 64-bit Windows program image whose import table names ``imports``."""
    head = bytearray(0x400)
    head[:2] = b"MZ"
    struct.pack_into("<I", head, 0x3C, 0x80)
    head[0x80:0x84] = b"PE\0\0"
    struct.pack_into("<H", head, 0x80 + 6, 1)          # one section
    struct.pack_into("<H", head, 0x80 + 20, 240)       # optional header size
    opt = 0x80 + 24
    struct.pack_into("<H", head, opt, 0x20B)
    struct.pack_into("<II", head, opt + 112 + 8, 0x1000, 20 * (len(imports) + 1))
    sec = opt + 240
    body = bytearray(0x400)
    names_at = 20 * (len(imports) + 1)
    for i, name in enumerate(imports):
        struct.pack_into("<IIIII", body, 20 * i, 1, 0, 0, 0x1000 + names_at, 1)
        body[names_at:names_at + len(name) + 1] = name.encode() + b"\0"
        names_at += len(name) + 1
    struct.pack_into("<IIII", head, sec + 8, 0x400, 0x1000, 0x400, 0x400)
    return bytes(head + body)


@tree
def test_windows_programs_may_import_only_what_windows_provides():
    br = _tool("build_release")
    ok = _pe(["KERNEL32.dll", "ntdll.dll", "api-ms-win-core-synch-l1-2-0.dll", "bcryptprimitives.dll"])
    assert br.pe_imports(ok) == ["KERNEL32.dll", "ntdll.dll", "api-ms-win-core-synch-l1-2-0.dll",
                                 "bcryptprimitives.dll"]
    assert br.windows_program_problems("p.exe", ok) == []
    needs = br.windows_program_problems("p.exe", _pe(["KERNEL32.dll", "VCRUNTIME140.dll", "libgcc_s_seh-1.dll"]))
    assert needs and "VCRUNTIME140.dll" in needs[0] and "libgcc_s_seh-1.dll" in needs[0]
    assert br.windows_program_problems("p.exe", b"\x7fELF" + bytes(100))
