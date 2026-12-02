// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 ArWen contributors
//
// gpuwm-ocean-remap: remapping weights between a latitude-longitude ocean grid and a Voronoi
// mesh of the air slab. Each wet ocean cell is cut into ns x ns equal-area sub-samples; each
// sub-sample goes to the nearest mesh cell centre (its Voronoi region). The counts give
// sampled overlap areas, from which it writes the ocean-from-air rows (area fractions, each
// row sums to 1), the air-from-ocean rows (shared area over the air cell's wet area), both
// transposes, and an audit of constant preservation, integral conservation and the transpose
// identity. The conservation conditions follow Jones, P. W. (1999), Mon. Wea. Rev., 127,
// 2204-2210; the overlap geometry is sampled, not Jones's exact polygon integrals.

use std::env;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::process;
use std::time::Instant;

const N_LAT_BANDS: usize = 72;

#[inline]
fn neumaier_sum(vals: &[f64]) -> f64 {
    let mut sum = 0.0f64;
    let mut c = 0.0f64;
    for &x in vals {
        let t = sum + x;
        if sum.abs() >= x.abs() {
            c += (sum - t) + x;
        } else {
            c += (x - t) + sum;
        }
        sum = t;
    }
    sum + c
}
 // 2.5 deg per band over [-pi/2, pi/2]

fn read_u32<R: Read>(r: &mut R) -> u32 {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).expect("read u32");
    u32::from_le_bytes(b)
}

fn read_f64<R: Read>(r: &mut R) -> f64 {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).expect("read f64");
    f64::from_le_bytes(b)
}

fn read_f64_vec<R: Read>(r: &mut R, n: usize) -> Vec<f64> {
    let mut buf = vec![0u8; n * 8];
    r.read_exact(&mut buf).expect("read f64 vec");
    let mut out = Vec::with_capacity(n);
    for chunk in buf.chunks_exact(8) {
        out.push(f64::from_le_bytes(chunk.try_into().unwrap()));
    }
    out
}

fn write_u32<W: Write>(w: &mut W, v: u32) {
    w.write_all(&v.to_le_bytes()).expect("write u32");
}

fn write_i32_slice<W: Write>(w: &mut W, s: &[i32]) {
    let mut buf = Vec::with_capacity(s.len() * 4);
    for &v in s {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    w.write_all(&buf).expect("write i32 slice");
}

fn write_f64_slice<W: Write>(w: &mut W, s: &[f64]) {
    let mut buf = Vec::with_capacity(s.len() * 8);
    for &v in s {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    w.write_all(&buf).expect("write f64 slice");
}

struct CsrMatrix {
    n_rows: usize,
    n_cols: usize,
    row_ptr: Vec<i32>,
    col_idx: Vec<i32>,
    weights: Vec<f64>,
}

impl CsrMatrix {
    fn spmv(&self, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0f64; self.n_rows];
        for r in 0..self.n_rows {
            let p0 = self.row_ptr[r] as usize;
            let p1 = self.row_ptr[r + 1] as usize;
            let mut acc = 0.0f64;
            for k in p0..p1 {
                acc += self.weights[k] * x[self.col_idx[k] as usize];
            }
            y[r] = acc;
        }
        y
    }

    fn transpose(&self) -> CsrMatrix {
        let n_rows_t = self.n_cols;
        let n_cols_t = self.n_rows;
        let nnz = self.weights.len();
        let mut counts = vec![0usize; n_rows_t];
        for &c in &self.col_idx {
            counts[c as usize] += 1;
        }
        let mut row_ptr = vec![0i32; n_rows_t + 1];
        for i in 0..n_rows_t {
            row_ptr[i + 1] = row_ptr[i] + counts[i] as i32;
        }
        let mut col_idx = vec![0i32; nnz];
        let mut weights = vec![0.0f64; nnz];
        let mut cursor: Vec<usize> = row_ptr[..n_rows_t].iter().map(|&p| p as usize).collect();
        // Iterating r in ascending order guarantees col_idx in each row of transpose is sorted ascending.
        for r in 0..self.n_rows {
            let p0 = self.row_ptr[r] as usize;
            let p1 = self.row_ptr[r + 1] as usize;
            for k in p0..p1 {
                let c = self.col_idx[k] as usize;
                let dst = cursor[c];
                col_idx[dst] = r as i32;
                weights[dst] = self.weights[k];
                cursor[c] += 1;
            }
        }
        CsrMatrix {
            n_rows: n_rows_t,
            n_cols: n_cols_t,
            row_ptr,
            col_idx,
            weights,
        }
    }

    fn write_bin<W: Write>(&self, w: &mut W) {
        write_u32(w, self.n_rows as u32);
        write_u32(w, self.n_cols as u32);
        write_u32(w, self.weights.len() as u32);
        write_i32_slice(w, &self.row_ptr);
        write_i32_slice(w, &self.col_idx);
        write_f64_slice(w, &self.weights);
    }
}

struct VoronoiIndex {
    ax: Vec<f64>,
    ay: Vec<f64>,
    az: Vec<f64>,
    band_cells: Vec<Vec<u32>>,
    band_width: f64,
}

impl VoronoiIndex {
    fn new(lat_cell: &[f64], lon_cell: &[f64]) -> Self {
        let n = lat_cell.len();
        let mut ax = Vec::with_capacity(n);
        let mut ay = Vec::with_capacity(n);
        let mut az = Vec::with_capacity(n);
        let mut band_cells: Vec<Vec<u32>> = vec![Vec::new(); N_LAT_BANDS];
        let half_pi = std::f64::consts::FRAC_PI_2;
        let band_width = std::f64::consts::PI / (N_LAT_BANDS as f64);

        for i in 0..n {
            let lat = lat_cell[i];
            let lon = lon_cell[i];
            let clat = lat.cos();
            ax.push(clat * lon.cos());
            ay.push(clat * lon.sin());
            az.push(lat.sin());
            let mut b = ((lat + half_pi) / band_width).floor() as isize;
            if b < 0 {
                b = 0;
            } else if b >= N_LAT_BANDS as isize {
                b = N_LAT_BANDS as isize - 1;
            }
            band_cells[b as usize].push(i as u32);
        }
        Self {
            ax,
            ay,
            az,
            band_cells,
            band_width,
        }
    }

    #[inline]
    fn nearest(&self, lat_sub: f64, rx: f64, ry: f64, rz: f64) -> usize {
        let half_pi = std::f64::consts::FRAC_PI_2;
        let mut b0 = ((lat_sub + half_pi) / self.band_width).floor() as isize;
        if b0 < 0 {
            b0 = 0;
        } else if b0 >= N_LAT_BANDS as isize {
            b0 = N_LAT_BANDS as isize - 1;
        }

        let mut best_idx = 0usize;
        let mut best_dot = -2.0f64;

        // First search center band and immediate +/-2 neighbors to obtain a tight angular upper bound.
        let lo_init = (b0 - 2).max(0) as usize;
        let hi_init = (b0 + 2).min(N_LAT_BANDS as isize - 1) as usize;
        for b in lo_init..=hi_init {
            for &ci in &self.band_cells[b] {
                let idx = ci as usize;
                let d = rx * self.ax[idx] + ry * self.ay[idx] + rz * self.az[idx];
                if d > best_dot {
                    best_dot = d;
                    best_idx = idx;
                }
            }
        }

        // Search bound: any Voronoi cell with angular distance < theta_best must have
        // |lat_cell - lat_sub| <= theta_best. Check any bands outside [lo_init, hi_init]
        // whose latitude interval intersects [lat_sub - theta_best, lat_sub + theta_best].
        let theta_best = best_dot.clamp(-1.0, 1.0).acos();
        let lo_req = (((lat_sub - theta_best + half_pi) / self.band_width).floor() as isize)
            .max(0) as usize;
        let hi_req = (((lat_sub + theta_best + half_pi) / self.band_width).floor() as isize)
            .min(N_LAT_BANDS as isize - 1) as usize;

        for b in lo_req..lo_init {
            for &ci in &self.band_cells[b] {
                let idx = ci as usize;
                let d = rx * self.ax[idx] + ry * self.ay[idx] + rz * self.az[idx];
                if d > best_dot {
                    best_dot = d;
                    best_idx = idx;
                }
            }
        }
        for b in (hi_init + 1)..=hi_req {
            for &ci in &self.band_cells[b] {
                let idx = ci as usize;
                let d = rx * self.ax[idx] + ry * self.ay[idx] + rz * self.az[idx];
                if d > best_dot {
                    best_dot = d;
                    best_idx = idx;
                }
            }
        }

        best_idx
    }
}

fn usage() {
    eprintln!(
        "gpuwm-ocean-remap -- sampled-overlap remapping weights between an ocean grid and a Voronoi mesh\n\
         USAGE:\n\
           gpuwm-ocean-remap --geom <geom.bin> --out-bin <remap.bin> [--audit-json <audit.json>]\n"
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut geom_path = String::new();
    let mut out_bin = String::new();
    let mut audit_json = String::new();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--geom" => {
                i += 1;
                geom_path = args[i].clone();
            }
            "--out-bin" => {
                i += 1;
                out_bin = args[i].clone();
            }
            "--audit-json" => {
                i += 1;
                audit_json = args[i].clone();
            }
            "-h" | "--help" => {
                usage();
                process::exit(0);
            }
            other => {
                eprintln!("Unknown arg: {}", other);
                usage();
                process::exit(2);
            }
        }
        i += 1;
    }

    if geom_path.is_empty() || out_bin.is_empty() {
        usage();
        process::exit(2);
    }

    let t0 = Instant::now();

    // Read binary geometry input
    let f = File::open(&geom_path).expect("open geom.bin");
    let mut r = BufReader::new(f);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic).expect("read magic");
    assert_eq!(&magic, b"CGEOM001", "Invalid geom.bin magic");

    let n_atm = read_u32(&mut r) as usize;
    let ny = read_u32(&mut r) as usize;
    let nx = read_u32(&mut r) as usize;
    let ns = read_u32(&mut r) as usize;
    let r_earth = read_f64(&mut r);

    let lat_cell = read_f64_vec(&mut r, n_atm);
    let lon_cell = read_f64_vec(&mut r, n_atm);
    let area_cell = read_f64_vec(&mut r, n_atm);
    let lat_edges_deg = read_f64_vec(&mut r, ny + 1);
    let lon_edges_deg = read_f64_vec(&mut r, nx + 1);
    let area_t = read_f64_vec(&mut r, ny * nx);
    let mask_t = read_f64_vec(&mut r, ny * nx);

    let n_ocn = ny * nx;
    let r2 = r_earth * r_earth;
    let a_atm_phys: Vec<f64> = area_cell.iter().map(|&a| r2 * a).collect();
    let a_ocn_wet: Vec<f64> = (0..n_ocn)
        .map(|o| if mask_t[o] > 0.5 { area_t[o] } else { 0.0 })
        .collect();

    let vindex = VoronoiIndex::new(&lat_cell, &lon_cell);

    // Precompute sin(lat_edges) and lon_edges in radians
    let deg2rad = std::f64::consts::PI / 180.0;
    let mu_edges: Vec<f64> = lat_edges_deg.iter().map(|&d| (d * deg2rad).sin()).collect();
    let lon_edges_rad: Vec<f64> = lon_edges_deg.iter().map(|&d| d * deg2rad).collect();

    // Parallel computation across latitude rows j = 0..ny using std::thread::scope (zero external crates!)
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(ny.max(1));

    // Each ocean cell o produces a small sorted Vec<(atm_idx, count)>
    let mut cell_overlaps: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_ocn];
    let rows_per_thread = (ny + n_threads - 1) / n_threads;

    std::thread::scope(|s| {
        let mut rem_slice = cell_overlaps.as_mut_slice();
        for t in 0..n_threads {
            let j_start = t * rows_per_thread;
            if j_start >= ny {
                break;
            }
            let j_end = (j_start + rows_per_thread).min(ny);
            let chunk_len = (j_end - j_start) * nx;
            let (chunk, rest) = rem_slice.split_at_mut(chunk_len);
            rem_slice = rest;

            let vindex_ref = &vindex;
            let mu_edges_ref = &mu_edges;
            let lon_edges_ref = &lon_edges_rad;
            let mask_ref = &mask_t;

            s.spawn(move || {
                let mut local_counts: Vec<(u32, u32)> = Vec::with_capacity(16);
                let mut cos_lon = vec![0.0f64; ns];
                let mut sin_lon = vec![0.0f64; ns];
                let mut lat_mid_y = vec![0.0f64; ns];
                let mut mu_mid_y = vec![0.0f64; ns];
                let mut cos_lat_y = vec![0.0f64; ns];

                for j in j_start..j_end {
                    let mu0 = mu_edges_ref[j];
                    let mu1 = mu_edges_ref[j + 1];
                    let dmu = (mu1 - mu0) / (ns as f64);
                    for sy in 0..ns {
                        let mu_mid = mu0 + (sy as f64 + 0.5) * dmu;
                        mu_mid_y[sy] = mu_mid;
                        lat_mid_y[sy] = mu_mid.clamp(-1.0, 1.0).asin();
                        cos_lat_y[sy] = (1.0 - mu_mid * mu_mid).max(0.0).sqrt();
                    }

                    for i in 0..nx {
                        let o = j * nx + i;
                        if mask_ref[o] <= 0.5 {
                            continue;
                        }
                        let lon0 = lon_edges_ref[i];
                        let lon1 = lon_edges_ref[i + 1];
                        let dlon = (lon1 - lon0) / (ns as f64);
                        for sx in 0..ns {
                            let lm = lon0 + (sx as f64 + 0.5) * dlon;
                            cos_lon[sx] = lm.cos();
                            sin_lon[sx] = lm.sin();
                        }

                        local_counts.clear();
                        for sy in 0..ns {
                            let lat_m = lat_mid_y[sy];
                            let clat = cos_lat_y[sy];
                            let rz = mu_mid_y[sy];
                            for sx in 0..ns {
                                let rx = clat * cos_lon[sx];
                                let ry = clat * sin_lon[sx];
                                let a = vindex_ref.nearest(lat_m, rx, ry, rz) as u32;
                                if let Some(entry) = local_counts.iter_mut().find(|e| e.0 == a) {
                                    entry.1 += 1;
                                } else {
                                    local_counts.push((a, 1));
                                }
                            }
                        }
                        local_counts.sort_unstable_by_key(|e| e.0);
                        let local_o = (j - j_start) * nx + i;
                        chunk[local_o] = local_counts.clone();
                    }
                }
            });
        }
    });

    // Build W_a2o CSR and accumulate A_atm_wet[a] = sum_{o wet} overlap[o, a]
    let ns2_f = (ns * ns) as f64;
    let mut a_atm_wet = vec![0.0f64; n_atm];
    let mut row_ptr_a2o = Vec::with_capacity(n_ocn + 1);
    let mut col_idx_a2o = Vec::new();
    let mut weights_a2o = Vec::new();
    let mut atm_buckets: Vec<Vec<(i32, f64)>> = vec![Vec::new(); n_atm];

    let mut n_wet_ocn = 0usize;
    row_ptr_a2o.push(0i32);
    for o in 0..n_ocn {
        if mask_t[o] > 0.5 {
            n_wet_ocn += 1;
            let ao = area_t[o];
            for &(a, cnt) in &cell_overlaps[o] {
                let frac = (cnt as f64) / ns2_f; // W_a2o[o, a] = sampled overlap[o, a] / A_o
                let ov = ao * frac;
                a_atm_wet[a as usize] += ov;
                col_idx_a2o.push(a as i32);
                weights_a2o.push(frac);
                atm_buckets[a as usize].push((o as i32, ov));
            }
        }
        row_ptr_a2o.push(col_idx_a2o.len() as i32);
    }

    let w_a2o = CsrMatrix {
        n_rows: n_ocn,
        n_cols: n_atm,
        row_ptr: row_ptr_a2o,
        col_idx: col_idx_a2o,
        weights: weights_a2o,
    };

    // Build W_o2a CSR: W_o2a[a, o] = overlap[o, a] / A_atm_wet[a]
    let mut row_ptr_o2a = Vec::with_capacity(n_atm + 1);
    let mut col_idx_o2a = Vec::new();
    let mut weights_o2a = Vec::new();
    let mut n_wet_atm = 0usize;
    row_ptr_o2a.push(0i32);
    for a in 0..n_atm {
        if !atm_buckets[a].is_empty() {
            let ovs: Vec<f64> = atm_buckets[a].iter().map(|&(_, ov)| ov).collect();
            let aa = neumaier_sum(&ovs);
            a_atm_wet[a] = aa;
            if aa > 0.0 {
                n_wet_atm += 1;
                for &(o_idx, ov) in &atm_buckets[a] {
                    col_idx_o2a.push(o_idx);
                    weights_o2a.push(ov / aa);
                }
            }
        }
        row_ptr_o2a.push(col_idx_o2a.len() as i32);
    }

    let w_o2a = CsrMatrix {
        n_rows: n_atm,
        n_cols: n_ocn,
        row_ptr: row_ptr_o2a,
        col_idx: col_idx_o2a,
        weights: weights_o2a,
    };

    // Build the CSR transposes
    let w_a2o_t = w_a2o.transpose();
    let w_o2a_t = w_o2a.transpose();

    // Conservation and transpose audit
    let total_area_ocn_wet: f64 = neumaier_sum(&a_ocn_wet);
    let total_area_atm_wet: f64 = neumaier_sum(&a_atm_wet);
    let area_rel_diff = (total_area_ocn_wet - total_area_atm_wet).abs() / total_area_ocn_wet;

    // 1. Constant preservation
    let ones_atm = vec![1.0f64; n_atm];
    let a2o_ones = w_a2o.spmv(&ones_atm);
    let mut a2o_const_max_err = 0.0f64;
    for o in 0..n_ocn {
        if mask_t[o] > 0.5 {
            a2o_const_max_err = a2o_const_max_err.max((a2o_ones[o] - 1.0).abs());
        } else {
            a2o_const_max_err = a2o_const_max_err.max(a2o_ones[o].abs());
        }
    }

    let ones_ocn: Vec<f64> = (0..n_ocn).map(|o| if mask_t[o] > 0.5 { 1.0 } else { 0.0 }).collect();
    let o2a_ones = w_o2a.spmv(&ones_ocn);
    let mut o2a_const_max_err = 0.0f64;
    for a in 0..n_atm {
        if a_atm_wet[a] > 0.0 {
            o2a_const_max_err = o2a_const_max_err.max((o2a_ones[a] - 1.0).abs());
        } else {
            o2a_const_max_err = o2a_const_max_err.max(o2a_ones[a].abs());
        }
    }

    // 2. Global integral conservation on spatially varying non-constant flux fields
    let f_atm: Vec<f64> = (0..n_atm)
        .map(|a| 120.0 + 85.0 * (2.0 * lat_cell[a]).cos() + 35.0 * (3.0 * lon_cell[a] - 0.7).sin())
        .collect();
    let f_ocn = w_a2o.spmv(&f_atm);
    let int_a2o_src: f64 = neumaier_sum(&(0..n_atm).map(|a| a_atm_wet[a] * f_atm[a]).collect::<Vec<_>>());
    let int_a2o_dst: f64 = neumaier_sum(&(0..n_ocn).map(|o| a_ocn_wet[o] * f_ocn[o]).collect::<Vec<_>>());
    let a2o_flux_rel_err = (int_a2o_src - int_a2o_dst).abs() / int_a2o_src.abs();

    let mut g_ocn = vec![0.0f64; n_ocn];
    for j in 0..ny {
        let lat_r = 0.5 * (lat_edges_deg[j] + lat_edges_deg[j + 1]) * deg2rad;
        for i in 0..nx {
            let lon_r = 0.5 * (lon_edges_deg[i] + lon_edges_deg[i + 1]) * deg2rad;
            let o = j * nx + i;
            if mask_t[o] > 0.5 {
                g_ocn[o] = 285.0 + 18.0 * lat_r.cos() - 7.5 * (2.0 * lon_r + 0.4).cos();
            }
        }
    }
    let g_atm = w_o2a.spmv(&g_ocn);
    let int_o2a_src: f64 = neumaier_sum(&(0..n_ocn).map(|o| a_ocn_wet[o] * g_ocn[o]).collect::<Vec<_>>());
    let int_o2a_dst: f64 = neumaier_sum(&(0..n_atm).map(|a| a_atm_wet[a] * g_atm[a]).collect::<Vec<_>>());
    let o2a_flux_rel_err = (int_o2a_src - int_o2a_dst).abs() / int_o2a_src.abs();

    // 3. Adjoint/transpose dot-product identity: <W x, y> == <x, W^T y>
    let w_a2o_t_g = w_a2o_t.spmv(&g_ocn);
    let lhs_a2o: f64 = neumaier_sum(&(0..n_ocn).map(|o| f_ocn[o] * g_ocn[o]).collect::<Vec<_>>());
    let rhs_a2o: f64 = neumaier_sum(&(0..n_atm).map(|a| f_atm[a] * w_a2o_t_g[a]).collect::<Vec<_>>());
    let a2o_transpose_rel_err = (lhs_a2o - rhs_a2o).abs() / lhs_a2o.abs().max(1e-30);

    let w_o2a_t_f = w_o2a_t.spmv(&f_atm);
    let lhs_o2a: f64 = neumaier_sum(&(0..n_atm).map(|a| g_atm[a] * f_atm[a]).collect::<Vec<_>>());
    let rhs_o2a: f64 = neumaier_sum(&(0..n_ocn).map(|o| g_ocn[o] * w_o2a_t_f[o]).collect::<Vec<_>>());
    let o2a_transpose_rel_err = (lhs_o2a - rhs_o2a).abs() / lhs_o2a.abs().max(1e-30);

    // Write binary CSR bundle
    let out_f = File::create(&out_bin).expect("create out_bin");
    let mut w = BufWriter::new(out_f);
    w.write_all(b"CRMP0001").expect("write magic");
    write_u32(&mut w, n_atm as u32);
    write_u32(&mut w, ny as u32);
    write_u32(&mut w, nx as u32);
    write_u32(&mut w, ns as u32);
    write_f64_slice(&mut w, &a_atm_phys);
    write_f64_slice(&mut w, &a_atm_wet);
    write_f64_slice(&mut w, &a_ocn_wet);
    w_a2o.write_bin(&mut w);
    w_o2a.write_bin(&mut w);
    w_a2o_t.write_bin(&mut w);
    w_o2a_t.write_bin(&mut w);
    w.flush().expect("flush out_bin");

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let audit = format!(
        "{{\n\
         \x20 \"n_atm\": {},\n\
         \x20 \"ny\": {},\n\
         \x20 \"nx\": {},\n\
         \x20 \"ns\": {},\n\
         \x20 \"n_wet_ocn\": {},\n\
         \x20 \"n_wet_atm\": {},\n\
         \x20 \"nnz_a2o\": {},\n\
         \x20 \"nnz_o2a\": {},\n\
         \x20 \"elapsed_ms\": {:.2},\n\
         \x20 \"total_area_ocn_wet_m2\": {:.15e},\n\
         \x20 \"total_area_atm_wet_m2\": {:.15e},\n\
         \x20 \"area_rel_diff\": {:.6e},\n\
         \x20 \"a2o_const_max_err\": {:.6e},\n\
         \x20 \"o2a_const_max_err\": {:.6e},\n\
         \x20 \"a2o_flux_rel_err\": {:.6e},\n\
         \x20 \"o2a_flux_rel_err\": {:.6e},\n\
         \x20 \"a2o_transpose_rel_err\": {:.6e},\n\
         \x20 \"o2a_transpose_rel_err\": {:.6e},\n\
         \x20 \"pass\": {}\n\
         }}\n",
        n_atm,
        ny,
        nx,
        ns,
        n_wet_ocn,
        n_wet_atm,
        w_a2o.weights.len(),
        w_o2a.weights.len(),
        elapsed_ms,
        total_area_ocn_wet,
        total_area_atm_wet,
        area_rel_diff,
        a2o_const_max_err,
        o2a_const_max_err,
        a2o_flux_rel_err,
        o2a_flux_rel_err,
        a2o_transpose_rel_err,
        o2a_transpose_rel_err,
        a2o_flux_rel_err < 1e-14
            && o2a_flux_rel_err < 1e-14
            && a2o_const_max_err < 1e-14
            && o2a_const_max_err < 1e-14
            && a2o_transpose_rel_err < 1e-14
            && o2a_transpose_rel_err < 1e-14
    );

    println!("{}", audit);
    if !audit_json.is_empty() {
        let mut af = File::create(&audit_json).expect("create audit_json");
        af.write_all(audit.as_bytes()).expect("write audit_json");
    }

    assert!(
        a2o_flux_rel_err < 1e-14 && o2a_flux_rel_err < 1e-14,
        "Conservation failed: a2o={:e}, o2a={:e}",
        a2o_flux_rel_err,
        o2a_flux_rel_err
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64) / ((1u64 << 53) as f64)
    }

    #[test]
    fn nearest_matches_brute_force() {
        let mut s = 7u64;
        let n = 400;
        let lat: Vec<f64> = (0..n).map(|_| (2.0 * lcg(&mut s) - 1.0).asin()).collect();
        let lon: Vec<f64> = (0..n).map(|_| 2.0 * std::f64::consts::PI * lcg(&mut s)).collect();
        let idx = VoronoiIndex::new(&lat, &lon);
        for _ in 0..2000 {
            let la = (2.0 * lcg(&mut s) - 1.0).asin();
            let lo = 2.0 * std::f64::consts::PI * lcg(&mut s);
            let (rx, ry, rz) = (la.cos() * lo.cos(), la.cos() * lo.sin(), la.sin());
            let got = idx.nearest(la, rx, ry, rz);
            let mut best = (0usize, -2.0f64);
            for i in 0..n {
                let d = rx * lat[i].cos() * lon[i].cos() + ry * lat[i].cos() * lon[i].sin() + rz * lat[i].sin();
                if d > best.1 { best = (i, d); }
            }
            assert_eq!(got, best.0);
        }
    }

    #[test]
    fn transpose_is_exact_and_keeps_the_dot_product() {
        let a = CsrMatrix { n_rows: 3, n_cols: 4, row_ptr: vec![0, 2, 3, 5],
                            col_idx: vec![0, 3, 1, 0, 2], weights: vec![0.5, 0.5, 1.0, 0.25, 0.75] };
        let t = a.transpose();
        assert_eq!(t.row_ptr, vec![0, 2, 3, 4, 5]);
        assert_eq!(t.col_idx, vec![0, 2, 1, 2, 0]);
        let tt = t.transpose();
        assert_eq!(tt.row_ptr, a.row_ptr);
        assert_eq!(tt.col_idx, a.col_idx);
        assert_eq!(tt.weights, a.weights);
        let x = [1.0, -2.0, 3.0, 0.5];
        let y = [2.0, 1.0, -1.0];
        let ax = a.spmv(&x);
        let ty = t.spmv(&y);
        let l: f64 = ax.iter().zip(y.iter()).map(|(p, q)| p * q).sum();
        let r: f64 = x.iter().zip(ty.iter()).map(|(p, q)| p * q).sum();
        assert_eq!(l, r);
    }

    #[test]
    fn neumaier_sum_recovers_cancelled_terms() {
        assert_eq!(neumaier_sum(&[1e16, 1.0, -1e16]), 1.0);
    }
}
