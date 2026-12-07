# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""GFS GRIB2 fields read through gpuwm's own GRIB2 reader (``gpuwm.grib2_stack``, Rust), the decoder the
rest of the stack uses and a dependency already; no pygrib.

A field is named by its pygrib-style short name (the names the GFS inventory's users know) and taken
by its GRIB2 identifiers: discipline, parameter category and number, the level, and the product
template (0: the value at the time, 8: an average over a time range). GFS carries PRATE both ways at
a forecast hour, so the template is part of the key. Every field of a file is taken in one read.
"""
from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np

#: short name -> (discipline, category, parameter, level type, level or None for a level type with one
#: level, product template: 0 the value at the time, 8 a time average)
GFS_FIELDS = {
    "2t": (0, 0, 0, 103, 2.0, 0),
    "2sh": (0, 1, 0, 103, 2.0, 0),
    "10u": (0, 2, 2, 103, 10.0, 0),
    "10v": (0, 2, 3, 103, 10.0, 0),
    "sp": (0, 3, 0, 1, None, 0),
    "sdswrf": (0, 4, 192, 1, None, 8),
    "sdlwrf": (0, 5, 192, 1, None, 8),
    "prate": (0, 1, 7, 1, None, 8),
}


def _section4(msg: bytes) -> tuple[int, int, int] | None:
    """(product template, category, parameter) of one GRIB2 message; None for GRIB1 or no section 4."""
    if msg[7] != 2:
        return None
    total, pos = len(msg), 16
    while pos < total - 4:
        length, number = int.from_bytes(msg[pos:pos + 4], "big"), msg[pos + 4]
        if length <= 0:
            return None
        if number == 4:
            return int.from_bytes(msg[pos + 7:pos + 9], "big"), msg[pos + 9], msg[pos + 10]
        pos += length
    return None


def messages(blob: bytes, discipline: int, category: int, parameter: int, template: int) -> bytes:
    """The GRIB2 messages of ``blob`` carrying one parameter under one product template, whole and in
    their order (the reader takes one template per key)."""
    out, at = [], 0
    while True:
        at = blob.find(b"GRIB", at)
        if at < 0 or at + 16 > len(blob):
            return b"".join(out)
        total = int.from_bytes(blob[at + 8:at + 16], "big")
        if total < 16 or at + total > len(blob):     # not a message start (or a cut-off file): look further
            at += 4
            continue
        msg = blob[at:at + total]
        if msg[6] == discipline and _section4(msg) == (template, category, parameter):
            out.append(msg)
        at += total


def read(path, wanted) -> dict:
    """``{short name: field}`` for each short name of ``wanted`` that ``path`` holds (float64, rows 90N to
    90S, columns from 0E eastward, as the GFS grid is laid out); a short name the file lacks is left out.
    ``wanted`` is a list of short names of :data:`GFS_FIELDS`."""
    from gpuwm.grib2_stack import stack_grib2

    path = Path(path)
    blob = path.read_bytes()
    got = {}
    # scratch in the system temporary folder, not beside the file: a data folder may be read-only or shared
    with tempfile.TemporaryDirectory(prefix="gpuwm-ocean-gfs-") as tmp:
        for short in wanted:
            d, c, p, level_type, level, template = GFS_FIELDS[short]
            picked = Path(tmp) / f"{short}.grib2"
            picked.write_bytes(messages(blob, d, c, p, template))
            if picked.stat().st_size == 0:
                continue
            sel = {"key": short, "discipline": d, "category": c, "parameter": p, "constituent_type": None,
                   "aerosol_type": None, "level_type": level_type, "levels": None if level is None else [level]}
            (field,) = stack_grib2(picked, [sel], Path(tmp) / f"stack-{short}")
            # the reader decodes to float32: on GFS 1 degree files each field equals a float64 decode
            # rounded to float32, value for value (6e-8 of the value at most)
            values = np.array(field.array[0], dtype=np.float64)
            lat = np.asarray(field.latitude)
            got[short] = values if lat[0] > lat[-1] else values[::-1]
    return got


def field(path, short: str) -> np.ndarray:
    """One field of :data:`GFS_FIELDS` from ``path`` (see :func:`read`); KeyError naming it when the file
    lacks it."""
    got = read(path, [short])
    if short not in got:
        raise KeyError(f"{Path(path).name}: no {short}")
    return got[short]
