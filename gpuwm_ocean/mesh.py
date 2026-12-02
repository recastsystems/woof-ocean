# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The cell graph the single-level air slab lives on.

By default the package makes its own mesh: the vertices of an icosahedron whose faces are
split ``level`` times (10 * 4**level + 2 cells; level 4 gives 2,562 cells about 480 km
apart, level 5 gives 10,242 about 240 km apart), each vertex the centre of its Voronoi cell
on the unit sphere. Nothing is downloaded. An MPAS-format grid file can be given instead
(``from_mpas_file``), for example one gpuwm-hex has fetched; this package never downloads
one.

A mesh is a dict: ``lat``, ``lon`` (radians), ``area`` (unit sphere, sums to 4 pi),
``cells_on_cell`` (n_cells x max_edges, 0-based, -1 past ``n_edges_on_cell``),
``n_edges_on_cell`` and ``name``.
"""
from __future__ import annotations

import numpy as np


def _icosahedron():
    t = (1.0 + 5.0 ** 0.5) / 2.0
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
                  [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], dtype=np.float64)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
                  [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
                  [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
                  [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]], dtype=np.int64)
    return v / np.linalg.norm(v, axis=1, keepdims=True), f


def _subdivide(v, f):
    verts = list(map(tuple, v))
    cache: dict[tuple[int, int], int] = {}

    def mid(a, b):
        key = (a, b) if a < b else (b, a)
        i = cache.get(key)
        if i is None:
            m = np.asarray(verts[a]) + np.asarray(verts[b])
            m = m / np.linalg.norm(m)
            verts.append(tuple(m))
            i = len(verts) - 1
            cache[key] = i
        return i

    nf = []
    for a, b, c in f:
        ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
        nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
    return np.asarray(verts, dtype=np.float64), np.asarray(nf, dtype=np.int64)


def _tri_area(a, b, c):
    """Spherical triangle areas on the unit sphere (Van Oosterom and Strackee)."""
    num = np.abs(np.einsum("ij,ij->i", a, np.cross(b, c)))
    den = 1.0 + np.einsum("ij,ij->i", a, b) + np.einsum("ij,ij->i", b, c) + np.einsum("ij,ij->i", c, a)
    return 2.0 * np.arctan2(num, den)


def icosahedral(level: int) -> dict:
    """The level-``level`` icosahedral Voronoi mesh (10 * 4**level + 2 cells)."""
    if not 1 <= level <= 8:
        raise ValueError("level must be between 1 and 8")
    v, f = _icosahedron()
    for _ in range(level):
        v, f = _subdivide(v, f)
    n = len(v)
    # circumcentres of the faces (the Voronoi vertices), outward
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cc = np.cross(b - a, c - a)
    cc /= np.linalg.norm(cc, axis=1, keepdims=True)
    cc *= np.sign(np.einsum("ij,ij->i", cc, a))[:, None]
    # faces around each vertex, ordered by angle in the tangent plane
    faces_of = [[] for _ in range(n)]
    for fi, tri in enumerate(f):
        for vi in tri:
            faces_of[vi].append(fi)
    nbrs = [set() for _ in range(n)]
    for x, y, z in f:
        nbrs[x].update((y, z))
        nbrs[y].update((x, z))
        nbrs[z].update((x, y))
    max_edges = max(len(s) for s in nbrs)
    coc = -np.ones((n, max_edges), dtype=np.int32)
    ne = np.zeros(n, dtype=np.int32)
    area = np.zeros(n, dtype=np.float64)
    for i in range(n):
        p = v[i]
        e1 = np.cross(p, [0.0, 0.0, 1.0] if abs(p[2]) < 0.9 else [1.0, 0.0, 0.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(p, e1)
        fs = np.asarray(faces_of[i])
        q = cc[fs]
        order = np.argsort(np.arctan2(q @ e2, q @ e1))
        q = q[order]
        qn = np.roll(q, -1, axis=0)
        pp = np.broadcast_to(p, q.shape)
        area[i] = float(np.sum(_tri_area(pp, q, qn)))
        nb = np.asarray(sorted(nbrs[i]))
        w = v[nb]
        nb = nb[np.argsort(np.arctan2(w @ e2, w @ e1))]
        coc[i, :len(nb)] = nb
        ne[i] = len(nb)
    lat = np.arcsin(np.clip(v[:, 2], -1.0, 1.0))
    lon = np.mod(np.arctan2(v[:, 1], v[:, 0]), 2.0 * np.pi)
    return {"name": f"icosahedral level {level} ({n} cells)", "lat": lat, "lon": lon,
            "area": area, "cells_on_cell": coc, "n_edges_on_cell": ne}


def from_mpas_file(path) -> dict:
    """Cell centres, areas and neighbours from an MPAS-format grid file (needs netCDF4)."""
    try:
        import netCDF4
    except ImportError as exc:  # pragma: no cover - optional dependency
        from . import distribution_name
        raise SystemExit(f"reading an MPAS grid file needs netCDF4: pip install '{distribution_name()}[real]'") from exc
    with netCDF4.Dataset(str(path)) as ds:
        lat = np.asarray(ds.variables["latCell"][:], dtype=np.float64)
        lon = np.asarray(ds.variables["lonCell"][:], dtype=np.float64)
        area = np.asarray(ds.variables["areaCell"][:], dtype=np.float64)
        coc = np.asarray(ds.variables["cellsOnCell"][:], dtype=np.int64) - 1
        ne = np.asarray(ds.variables["nEdgesOnCell"][:], dtype=np.int32)
    if area.sum() > 100.0:  # metres squared: bring to the unit sphere
        area = area / area.sum() * 4.0 * np.pi
    return {"name": str(path), "lat": lat, "lon": np.mod(lon, 2.0 * np.pi), "area": area,
            "cells_on_cell": coc.astype(np.int32), "n_edges_on_cell": ne}
