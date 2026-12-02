// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 ArWen contributors
// Written from published papers; not bitwise to MOM6, CICE or any other ocean or sea-ice model.
// Sparse remapping y = W x (one row per thread). The weights come from a sampled overlap
// (equal-area sub-samples of each ocean cell assigned to the nearest atmosphere cell centre),
// normalised so constants and integrals are kept; see gpuwm_ocean/remap.py.
//   Jones, P. W. (1999). First- and second-order conservative remapping schemes for grids in
//     spherical coordinates. Mon. Wea. Rev., 127, 2204-2210 (the conservation conditions).

#ifndef REAL_T
#define REAL_T double
#endif
typedef REAL_T real;

extern "C" __global__ void coupler_remap_csr(
    const real* __restrict__ x_in,
    real* __restrict__ y_out,
    const real* __restrict__ weights,
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    int n_rows)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_rows) return;
    int p0 = row_ptr[row];
    int p1 = row_ptr[row + 1];
    real acc = (real)0.0;
    for (int k = p0; k < p1; ++k) {
        acc = acc + weights[k] * x_in[col_idx[k]];
    }
    y_out[row] = acc;
}
