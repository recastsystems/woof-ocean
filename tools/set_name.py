# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""Give the distribution its public name.

    python tools/set_name.py NEW-NAME        rewrite the name
    python tools/set_name.py --check         list where the name is written, change nothing

The distribution is named on one line of pyproject.toml (``name = "..."``). The release build
reads that line. The only other places the name is written are the ``pip install`` lines of
README.md and docs/*.md, which this tool rewrites to match and tests/test_packaging.py checks.
The import package (``gpuwm_ocean``), the command (``gpuwm-ocean``) and the three programs keep
their names: they are not what a package index lists.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
NAME_LINE = re.compile(r'^name = "([A-Za-z0-9][A-Za-z0-9._-]*)"$', re.MULTILINE)
VALID = re.compile(r"^[A-Za-z0-9]([A-Za-z0-9._-]*[A-Za-z0-9])?$")


def current_name() -> str:
    m = NAME_LINE.search((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    if not m:
        raise SystemExit('set_name: pyproject.toml has no line of the form name = "..."')
    return m.group(1)


def install_pattern(name: str) -> re.Pattern:
    """A ``pip install`` of the distribution, with or without extras and quotes."""
    return re.compile(r'(\bpip install\b[^\n]*?[\s"])' + re.escape(name) + r'(?=[\["\s]|$)', re.MULTILINE)


def doc_files() -> list[Path]:
    return [ROOT / "README.md"] + sorted((ROOT / "docs").glob("*.md"))


def install_lines(name: str) -> list[tuple[Path, int, str]]:
    out = []
    for p in doc_files():
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if install_pattern(name).search(line):
                out.append((p, i, line.strip()))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("name", nargs="?")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    old = current_name()
    if args.check or not args.name:
        print(f"pyproject.toml: name = \"{old}\"")
        for p, i, line in install_lines(old):
            print(f"{p.relative_to(ROOT)}:{i}: {line}")
        return 0
    new = args.name
    if not VALID.match(new):
        raise SystemExit(f"set_name: {new!r} is not a valid distribution name")
    py = ROOT / "pyproject.toml"
    py.write_text(NAME_LINE.sub(f'name = "{new}"', py.read_text(encoding="utf-8"), count=1),
                  encoding="utf-8", newline="\n")
    n = 0
    for p in doc_files():
        text = p.read_text(encoding="utf-8")
        text2, k = install_pattern(old).subn(lambda m: m.group(1) + new, text)
        if k:
            p.write_text(text2, encoding="utf-8", newline="\n")
            n += k
    print(f"set_name: {old} -> {new} (pyproject.toml and {n} install lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
