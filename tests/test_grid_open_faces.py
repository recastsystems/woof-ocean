# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The grid loader reads each narrowed face's level shares and takes the face's share from them, and refuses a
grid with an open face of no share: the kernels divide by it (a grid program that left a face open with levels
of no water gave 0.5 and 0.25 degree runs that went non-finite on their first step)."""
import struct

import numpy as np
import pytest

from gpuwm_ocean import grid as G


def _write(path, levels_u):
    ny, nx, nz = 2, 3, 2
    f = lambda a: np.asarray(a, dtype="<f8").tobytes()  # noqa: E731
    ones = np.ones(ny * nx)
    with open(path, "wb") as w:
        w.write(G.GRID_MAGIC + struct.pack("<III", ny, nx, nz))   # this release's grid program
        w.write(f([-1, 1]) + f([0, 1, 2]) + f([-2, 0, 2]) + f([0, 1, 2, 3]))
        for _ in range(4):
            w.write(f(np.ones(ny)))                          # dx_t, dy_t, dx_v, f_cor
        for a in (ones, ones, ones, ones, 500 * ones, 500 * ones, -500 * ones):
            w.write(f(a))                                    # area, masks t/u/v, H, H_raw, elevation
        w.write(f([0.25, 0.75]) + f([1, 3]) + f([0.5, 2]) + f([0, 1, 4]))
        w.write(b"FACE0001" + f(ones) + f(ones))
        w.write(b"FDEP0001" + f(np.zeros(ny * nx)) + f(np.zeros(ny * nx)))
        w.write(b"FLEV0001" + struct.pack("<II", 1, 0) + struct.pack("<I", 4) + f(levels_u))


def test_a_narrowed_faces_share_is_its_levels_depth_mean(tmp_path):
    p = tmp_path / "grid.bin"
    _write(p, [0.4, 0.0])
    g = G.load_real(p)
    assert g["face_u"][1, 1] == pytest.approx(0.25 * 0.4)
    z = G.face_levels(g, "u")
    assert z[:, 1, 1].tolist() == [0.4, 0.0] and z[:, 0, 0].tolist() == [1.0, 1.0]


def test_an_open_face_with_no_share_is_refused_by_name(tmp_path):
    p = tmp_path / "grid.bin"
    _write(p, [0.0, 0.0])
    with pytest.raises(ValueError, match="open u faces have no open share"):
        G.load_real(p)
