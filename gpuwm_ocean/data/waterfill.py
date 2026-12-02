# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""Filling a start's missing values through the model's own water, never across land.

A source (WOA23, RTOFS, OISST) has no value at some of the model's wet cells: where its coast is
not the model's, or where a model column is deeper than the source's water there. Those cells
take the mean of their already filled neighbours, front by front, and a front moves only across
the model's open faces between cells that hold water at that depth. So a sea the source holds as
land takes its value from its own water: from the source's points in the same sea, or through the
straits the model opens, and never from the far side of a coast.

(A fill by repeated neighbour means over every cell, land included, as the starts had before,
reaches a cell by the shortest path on the grid, over land as readily as over water: a shelf sea
that the source holds as land, or holds shallower than the model, took the water of the ocean
beyond its coast, and the seas behind a sill the water of the basin outside it.)
"""
from __future__ import annotations

import numpy as np


def faces(wet: np.ndarray, mask_u=None, mask_v=None):
    """The open faces between wet cells: ``east`` (between i and i + 1, periodic in longitude) and
    ``north`` (between j and j + 1). With the grid's ``mask_u`` and ``mask_v``, the model's own
    open faces; without them, every pair of wet neighbours."""
    wet = np.asarray(wet, dtype=bool)
    east = wet & np.roll(wet, -1, axis=1)
    north = np.zeros_like(wet)
    north[:-1] = wet[:-1] & wet[1:]
    if mask_u is not None:
        east &= np.asarray(mask_u) > 0.5
    if mask_v is not None:
        north &= np.asarray(mask_v) > 0.5
    return east, north


def fill(a: np.ndarray, valid: np.ndarray, need: np.ndarray, east: np.ndarray, north: np.ndarray,
         through: np.ndarray | None = None):
    """``a`` (fields, ny, nx; every field with the same ``valid`` cells) at the cells of ``need``
    that are not ``valid``: each pass fills the front, the unfilled cells of ``through`` (``need``
    if not given; the model's wet cells, for a value at one depth taken through water at any
    depth) that share an open face with a filled cell, with the mean of those filled neighbours
    (west, east, south, north, summed in that order) as they were before the pass, until every
    ``need`` cell is filled or no front is left. A valid cell is a source only across an open
    face. Cells no front reaches are NaN.

    Returns the filled fields (NaN outside ``valid | reached``) and the cells reached."""
    nf, ny, nx = a.shape
    N = ny * nx
    valid = np.asarray(valid, dtype=bool)
    need = np.asarray(need, dtype=bool)
    through = need if through is None else np.asarray(through, dtype=bool) | need
    A = np.where(valid[None], a, 0.0).reshape(nf, N).astype(np.float64)
    V = valid.reshape(N).copy()
    want = (need & ~valid).reshape(N)
    todo = (through & ~valid).reshape(N)
    E, Nf = np.asarray(east, dtype=bool).reshape(N), np.asarray(north, dtype=bool).reshape(N)

    def links(idx):
        """The four neighbours of ``idx`` and whether the face to each is open."""
        j, i = np.divmod(idx, nx)
        w = j * nx + (i - 1) % nx
        e = j * nx + (i + 1) % nx
        s = np.where(j > 0, idx - nx, idx)
        n = np.where(j < ny - 1, idx + nx, idx)
        return ((w, E[w]), (e, E[idx]), (s, (j > 0) & Nf[s]), (n, (j < ny - 1) & Nf[idx]))

    cand = np.flatnonzero(todo)
    front = cand[np.any([op & V[nb] for nb, op in links(cand)], axis=0)] if cand.size else cand
    reached = np.zeros(N, dtype=bool)
    left = int(want.sum())
    while front.size and left:
        s = np.zeros((nf, front.size))
        n = np.zeros(front.size, dtype=np.int64)
        for nb, op in links(front):
            use = op & V[nb]
            s += np.where(use[None], A[:, nb], 0.0)
            n += use
        A[:, front] = s / np.maximum(n, 1)[None]
        V[front] = True
        left -= int(want[front].sum())
        reached[front] = True
        nxt = np.concatenate([nb[op] for nb, op in links(front)])
        nxt = np.unique(nxt)
        front = nxt[todo[nxt] & ~V[nxt]]
    return np.where(V[None], A, np.nan).reshape(nf, ny, nx), reached.reshape(ny, nx)


def fill2(a: np.ndarray, valid: np.ndarray, need: np.ndarray, east: np.ndarray, north: np.ndarray,
          through: np.ndarray | None = None):
    """:func:`fill` of one 2-D field."""
    out, reached = fill(np.asarray(a, dtype=np.float64)[None], valid, need, east, north, through)
    return out[0], reached
