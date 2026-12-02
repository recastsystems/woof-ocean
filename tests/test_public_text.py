# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""Words and paths that must not be in this repository's files.

Only patterns that may be spelled here are listed. Vocabulary that must not appear in this
repository at all is not listed here in any form: the release seal's private scan reads the
built source package and wheel for it, from a word list kept off this repository.
"""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
BANNED = [r"clean[- ]room", r"certif", r"ironclad", r"anti-?fake", r"/work/ad_fullphys",
          r"CUDA_VISIBLE_DEVICES", r"/usr/local/cuda", r"\bMOM_MAX_NZ\b", r"\baice\b",
          r"\bvice\b", r"\bvsno\b", r"verbatim",
          r"\bnode-\d", r"/home/"]
SKIP_DIRS = {".git", "target", "__pycache__", "libexec", ".pytest_cache", "build", "dist"}


def _files():
    for p in ROOT.rglob("*"):
        rel = p.relative_to(ROOT)
        if p.is_file() and not (set(rel.parts) & SKIP_DIRS):
            yield p


def _texts():
    for p in _files():
        try:
            yield p, p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue


def test_no_banned_words_or_box_paths():
    bad = []
    for p, text in _texts():
        if p.name == "test_public_text.py":
            continue
        for pat in BANNED:
            for m in re.finditer(pat, text, flags=re.IGNORECASE):
                bad.append(f"{p.relative_to(ROOT)}: {m.group(0)!r}")
    assert not bad, "\n".join(bad[:40])
