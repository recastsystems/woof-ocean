# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The shipped text names a card by its class and memory ("a 24 GB sm_89 card", "a 32 GB sm_120 card"), never by a
retail model name: every measurement scope in README.md, CHANGELOG.md and docs/ is stated that way."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RETAIL = re.compile(r"\b(RTX|GeForce|Quadro|Tesla)\b|\b(3080|4090|5070|5090)\b|\bPRO\s+(6000|4500)\b")


def shipped_text():
    files = [ROOT / "README.md", ROOT / "CHANGELOG.md"] + sorted((ROOT / "docs").glob("**/*.md"))
    return [f for f in files if f.is_file()]


def test_the_shipped_text_is_there():
    names = {f.name for f in shipped_text()}
    if "README.md" not in names:
        pytest.skip("no README.md beside the tests (an installed copy without the source text)")
    assert {"README.md", "CHANGELOG.md", "install.md", "adjoint.md"} <= names


def test_no_retail_card_name_in_the_shipped_text():
    hits = []
    for f in shipped_text():
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            m = RETAIL.search(line)
            if m:
                hits.append(f"{f.relative_to(ROOT)}:{n}: {m.group(0)!r}")
    assert not hits, "retail card names (name the class and memory instead):\n" + "\n".join(hits[:40])


def test_the_pattern_catches_each_family():
    for s in ("NVIDIA RTX 5090", "GeForce RTX 4090", "RTX PRO 6000 Blackwell", "an RTX 5070 Ti", "Quadro", "Tesla V100",
              "the 3080", "PRO 4500"):
        assert RETAIL.search(s), s
    for s in ("a 32 GB sm_120 card", "a 24 GB sm_89 card", "40,283 wet cells", "5,500 m", "50900 s"):
        assert not RETAIL.search(s), s
