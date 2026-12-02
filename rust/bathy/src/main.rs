// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 ArWen contributors
//
// gpuwm-ocean-bathy: an ocean grid from ETOPO 2022 60 arc-second bed elevation (NOAA NCEI).
// Area-weighted averages of the 60 s cells onto a regular latitude-longitude grid of 1, 0.5 or
// 0.25 degrees (--res), a wet mask (ETOPO wet fraction, intersected with an OISST wet mask when
// given), the polar caps closed beyond --polar-cap-lat, Bering kept open where ETOPO is wet,
// every sea cut off from the central Pacific at the grid's resolution joined back when ETOPO joins
// it below sea level (through its deepest 60 s passage, opened at that passage's sill depth),
// the rest (lakes, the Caspian) removed, one-cell coastal spikes removed, the depth limited to
// [--h-min, --h-max] and smoothed only where the slope ratio rx0 = |dH| / (2 H_mean) exceeds
// --rx0-max (Beckmann and Haidvogel, 1993, J. Phys. Oceanogr., 23, 1736-1753) without deepening
// the sill of any enclosed basin. Levels are terrain-following: each layer is a fixed fraction of
// the local depth. Writes the grid file (RGRD and the grid program's number) and a JSON report (strait cell counts, the joined
// seas and the sills included).

#![allow(non_snake_case)]

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, VecDeque};
use std::env;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::time::Instant;

// The grid program's number, written into grid.bin's first 8 bytes ("RGRD" and four digits) and
// the report. Raise it with every change that changes a grid; gpuwm-ocean refuses a grid with an
// older number by name (gpuwm_ocean/grid.py GRID_PROGRAM must agree). 1: up to 409e5e6;
// 2: the seas ETOPO joins are kept at their sills and enclosed basins keep their sills (337c2d6);
// 3: each face carries the open share of its width at straits narrower than a cell (FACE0001, d082bb8);
// 4: the surveyed straits table (--straits) and each narrowed face's friction factor (FDEP0001, 05e972b);
// 5: each narrowed face's open share on each level (FLEV0001, 68affaa);
// 6: the shallowest column is H_MIN_M (was 100 m): shallow seas and shelves keep their own depth;
// 7: a pair of neighbours whose shallower column is under SHELF_M may have a slope ratio up to RX0_SHELF;
// 8: the slope limit off the shelves by resolution (RX0_DEEP_025 at 0.25 degree, RX0_DEEP at 1 and 0.5),
//    the smoothing to convergence, every basin the grid and the source both enclose keeps its sill, a sill
//    held on the shelf spreads the shelf limit, a joined strait section is open at least SECTION_MIN_M deep,
//    and a face with no 60 s water joining its two cells stays open only where a joined sea's passage
//    crosses it, and only down to that sea's sill (was: any face touching a joined sea's cell, to the
//    face's full depth: at 1 degree a 1.85 km channel 326 m deep beside Gibraltar, under its 283 m sill);
// 9: a strait's only passage (the one open face between two seas, `strait_bridges`) left open across its
//    width over a sill shallower than both its cells takes its joined water's width level by level and is
//    closed below the sill (`strait_faces`): at 0.25 degree Gibraltar's face over the Camarinal Sill (was
//    8.8 km2 wall to wall at 317 m, now 3.0 km2 and closed below 283 m), at 1 degree the Strait of Hormuz;
//    and the strait table's `faces` rows (the Dover Strait at 0.25 degree, its two faces round Cap Gris-Nez
//    open across their width: the strait's section 0.67 -> 1.09 km2, ETOPO's own 1.21);
// 10: a shallow sea behind its only connection keeps its own depth (`shallow_sea_steps`): where the only open
//    face into water whose mean depth is under SHALLOW_SEA_M steps down into it beyond the pair's limit, the
//    slope limit is not held across any face between that sea and the wet cells around it (its connection and
//    the faces the grid closes over the land round it), and the connection is open level by level only as deep
//    as its shallower column (was: the smoothing climbed the ladder from deep water up into the whole sea; at
//    1 degree the Sea of Azov, 8-11 m in ETOPO, was 338-566 m deep, pulled down across Kerch and the closed
//    faces over Crimea and Taman, and held as Black Sea water).
const GRID_PROGRAM: u32 = 10;
/// The mean depth (m) under which the water behind a face that is its only connection is a shallow sea that
/// keeps its own depth (`shallow_sea_steps`): the shelf depth, the depth the shelf slope limit also uses.
const SHALLOW_SEA_M: f64 = SHELF_M;
// The shallowest wet column (m), `--h-min`. Before grid program 6 it was 100 m, which put 86 % of the
// Persian Gulf's 1 degree cells (real mean depth about 35 m) and every shallow shelf at 100 m: three times
// the heat capacity, so a shallow sea cooled a third as fast. See docs/grids-and-start.md for why this
// number is what the model carries.
const H_MIN_M: f64 = 10.0;
// The slope limit on the shelves (`--shelf-depth`, `--rx0-shelf`): where the shallower of two neighbours is
// under SHELF_M the pair may reach a slope ratio of RX0_SHELF instead of `--rx0-max`. With one limit
// everywhere the ladder of 1.5x steps between a shallow sea and deep water two cells away (the Persian
// Gulf and the Gulf of Oman) climbs into the sea: at 1 degree the Gulf's mean depth was 52.9 m in the grid
// against 38 m in ETOPO's raw cell means, and the coupled Gulf stayed 0.66 K over OISST at day 10. With
// RX0_SHELF = 0.35 (the slope limit every grid had before 0.1.0's stability fixes) the Gulf is 43.9 m and
// no cell deeper than 500 m is shallower than before; docs/grids-and-start.md has the runs.
const SHELF_M: f64 = 200.0;
const RX0_SHELF: f64 = 0.35;
// The slope limit off the shelves (`--rx0-max` overrides): 0.20 at 1 and 0.5 degree, 0.10 at 0.25 degree.
// For the 30 stretched levels Haney's rx1 is rx0 times a fixed factor per level, 21.2 at the bottom level:
// at 0.25 degree rx0 0.20 (rx1 4.2) let a near-bottom current on the Sumatra slope grow past 3 m/s from
// day 10, rx0 0.10 (rx1 2.1) holds it under 0.8 m/s for 15 days; at 1 degree 0.10 shoals the deep basins
// behind held sills (the eastern Mediterranean to 909 m), and 0.20 has no slope current in 15 days.
const RX0_DEEP: f64 = 0.20;
const RX0_DEEP_025: f64 = 0.10;

/// The default slope limit off the shelves for a grid of `sub` 60 s cells per cell edge (15: 0.25 degree).
fn rx0_off_shelf(sub: usize) -> f64 { if sub <= 15 { RX0_DEEP_025 } else { RX0_DEEP } }
/// The default deep-water limit (`--deep-depth`, `--rx0-deep`): where the shallower of two neighbours is at
/// least that deep, the pair's limit; none (an infinite depth, the limit off the shelves) at every resolution.
fn deep_limit(_sub: usize, rx0_max: f64) -> (f64, f64) { (f64::INFINITY, rx0_max) }
const R_EARTH: f64 = 6_371_000.0;
/// The least area of water on each side of a strait's only passage (m2; `strait_bridges`): as for an enclosed
/// basin, a sea under 50,000 km2 holds no water mass of its own at the grid's resolution.
const STRAIT_SEA_M2: f64 = 50_000.0e6;
/// The shallowest a narrowed face's joined section is open (m); see `strait_faces`.
const SECTION_MIN_M: f64 = 10.0;
const OMEGA: f64 = 7.292115e-5;
const ETOPO_NY: usize = 10800; // 60 arcsec: 180 * 60
const ETOPO_NX: usize = 21600; // 60 arcsec: 360 * 60

fn write_f64_slice<W: Write>(w: &mut W, s: &[f64]) {
    let mut buf = Vec::with_capacity(s.len() * 8);
    for &v in s {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    w.write_all(&buf).expect("write f64");
}

fn read_f32_file(path: &str, expected: usize) -> Vec<f32> {
    let f = File::open(path).unwrap_or_else(|e| panic!("open {}: {}", path, e));
    let mut r = BufReader::with_capacity(8 * 1024 * 1024, f);
    let mut raw = vec![0u8; expected * 4];
    r.read_exact(&mut raw).expect("read f32 file");
    let mut out = Vec::with_capacity(expected);
    for c in raw.chunks_exact(4) {
        out.push(f32::from_le_bytes(c.try_into().unwrap()));
    }
    out
}

fn read_u8_file(path: &str, expected: usize) -> Vec<u8> {
    let f = File::open(path).unwrap_or_else(|e| panic!("open {}: {}", path, e));
    let mut r = BufReader::new(f);
    let mut raw = vec![0u8; expected];
    r.read_exact(&mut raw).expect("read u8 file");
    raw
}

/// A heap entry ordered by depth (deepest first), then by the smaller index (a fixed order).
#[derive(PartialEq)]
struct Deepest(f64, usize);
impl Eq for Deepest {}
impl PartialOrd for Deepest {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> { Some(self.cmp(o)) }
}
impl Ord for Deepest {
    fn cmp(&self, o: &Self) -> Ordering { self.0.total_cmp(&o.0).then_with(|| o.1.cmp(&self.1)) }
}

/// The four neighbours of cell (j, i), periodic in longitude, none beyond the first or last row.
fn neighbours(j: usize, i: usize, ny: usize, nx: usize) -> ([usize; 4], usize) {
    let mut out = [0usize; 4];
    let mut n = 0;
    out[n] = j * nx + if i == 0 { nx - 1 } else { i - 1 }; n += 1;
    out[n] = j * nx + if i + 1 == nx { 0 } else { i + 1 }; n += 1;
    if j > 0 { out[n] = (j - 1) * nx + i; n += 1; }
    if j + 1 < ny { out[n] = (j + 1) * nx + i; n += 1; }
    (out, n)
}

/// The spill depth of every wet cell: the largest, over the 4-connected wet paths from `seed`, of
/// the smallest depth along the path (a priority flood); -1 where no wet path reaches. A cell's
/// spill depth is below its own depth when it lies under a sill: it is the depth of the
/// shallowest point that water at the bottom of its basin must cross to reach `seed`.
/// `pred` is the previous cell on each cell's best path (usize::MAX at the seed).
fn spill_depths(h: &[f64], wet: &[bool], ny: usize, nx: usize, seed: usize) -> (Vec<f64>, Vec<usize>) {
    let n = ny * nx;
    let mut s = vec![-1.0f64; n];
    let mut pred = vec![usize::MAX; n];
    let mut done = vec![false; n];
    let mut heap = BinaryHeap::new();
    s[seed] = h[seed];
    heap.push(Deepest(h[seed], seed));
    while let Some(Deepest(v, c)) = heap.pop() {
        if done[c] { continue; }
        done[c] = true;
        let (nb, k) = neighbours(c / nx, c % nx, ny, nx);
        for &m in &nb[..k] {
            if !wet[m] || done[m] { continue; }
            let w = v.min(h[m]);
            if w > s[m] {
                s[m] = w;
                pred[m] = c;
                heap.push(Deepest(w, m));
            }
        }
    }
    (s, pred)
}

/// The slope limit of a pair of neighbours, by the depth of its shallower column: `rx0_shelf` on the shelves
/// (under `shelf_m`), `rx0_deep` in deep water (`deep_m` and deeper), `rx0` between.
#[derive(Clone, Copy, Debug)]
struct Limits { rx0: f64, shelf_m: f64, rx0_shelf: f64, deep_m: f64, rx0_deep: f64 }
impl Limits {
    /// One limit everywhere (the tests' smoothing).
    #[cfg(test)]
    fn one(rx0: f64) -> Self { Limits { rx0, shelf_m: 0.0, rx0_shelf: rx0, deep_m: f64::INFINITY, rx0_deep: rx0 } }
    fn of(&self, shallower: f64) -> f64 {
        if shallower < self.shelf_m { self.rx0_shelf } else if shallower >= self.deep_m { self.rx0_deep } else { self.rx0 }
    }
}

/// Beckmann-Haidvogel slope conditioning: only cells where rx0 = |dH| / (H1 + H2) exceeds
/// `rx0_max` move, a fraction of the way to the depth that meets it; no cell is made deeper than
/// its `cap`. A held cell cannot deepen to meet its neighbours, so the limit is spread first: no
/// cell may be deeper than (1 + r) / (1 - r) times a neighbour's limit, r the pair's own limit with
/// that neighbour's limit the shallower (else a cell between a held cell and deep water is pulled
/// both ways and the smoothing stalls above its limit). Each pair's limit is `lims.of` its shallower
/// column (the shelves, `Limits::one` for one limit everywhere). Returns the depths, the passes and the
/// largest rx0 of the last pass relative to its pair's limit, expressed at `lims.rx0` (so `lims.rx0`
/// means met).
#[cfg(test)]
fn smooth_rx0(h_raw: &[f64], wet: &[bool], cap: &[f64], ny: usize, nx: usize, lims: &Limits,
              h_min: f64, h_max: f64) -> (Vec<f64>, usize, f64) {
    smooth_rx0_with(h_raw, wet, cap, ny, nx, lims, h_min, h_max, &Steps::none())
}

/// The faces the slope limit does not hold across (`shallow_sea_steps`): `u[c]` the face between c and its
/// east neighbour, `v[c]` the face between c and its north neighbour (c + nx); empty for none.
struct Steps { u: Vec<bool>, v: Vec<bool> }
impl Steps {
    fn none() -> Self { Steps { u: Vec::new(), v: Vec::new() } }
    /// Whether the face between neighbours `a` and `b` is a step face.
    fn joins(&self, a: usize, b: usize, nx: usize) -> bool {
        if self.u.is_empty() { return false; }
        let east = |c: usize| (c / nx) * nx + (c % nx + 1) % nx;
        (east(a) == b && self.u[a]) || (east(b) == a && self.u[b]) || (b == a + nx && self.v[a]) || (a == b + nx && self.v[b])
    }
    fn count(&self) -> usize { self.u.iter().chain(self.v.iter()).filter(|&&s| s).count() }
}

/// The faces where a shallow sea behind its only connection keeps its own depth (grid program 10). A face that
/// is the only open way between the ocean (`seed`'s side) and some water (a bridge of the wet cells' face
/// graph) is a step face when that water's area-weighted mean depth `h` is under SHALLOW_SEA_M and the face
/// steps down into it beyond the pair's slope limit. Smoothing across such a face climbs the ladder from the
/// deep side up into the whole sea, since the sea has no other neighbour to hold it: at 1 degree the Sea of Azov
/// (8-11 m in ETOPO) came out 338-566 m deep behind the Kerch face. The slope limit is not held across a step
/// face; it is opened only as deep as its shallower column (main, after the strait faces). Iterative
/// depth-first search from the seed; returns the step faces and, for each, (ocean-side cell, sea-side cell,
/// the sea's area in m2, its mean depth).
fn shallow_sea_steps(wet: &[bool], open_u: &[bool], open_v: &[bool], area: &[f64], h: &[f64], ny: usize, nx: usize,
                     seed: usize, lims: &Limits) -> (Steps, Vec<(usize, usize, f64, f64)>) {
    let n = ny * nx;
    let nbrs = |c: usize| -> [(usize, usize); 4] {
        let (j, i) = (c / nx, c % nx);
        let w = j * nx + if i == 0 { nx - 1 } else { i - 1 };
        let e = j * nx + (i + 1) % nx;
        let mut out = [(usize::MAX, usize::MAX); 4];
        if open_u[c] { out[0] = (e, 2 * c); }
        if open_u[w] { out[1] = (w, 2 * w); }
        if j + 1 < ny && open_v[c] { out[2] = (c + nx, 2 * c + 1); }
        if j > 0 && open_v[c - nx] { out[3] = (c - nx, 2 * (c - nx) + 1); }
        out
    };
    let mut steps = Steps { u: vec![false; n], v: vec![false; n] };
    let mut list = Vec::new();
    if !wet[seed] { return (steps, list); }
    let (mut disc, mut low) = (vec![usize::MAX; n], vec![0usize; n]);
    let (mut sa, mut sah) = (vec![0.0f64; n], vec![0.0f64; n]);
    let mut tree: Vec<(usize, usize, usize)> = Vec::new();
    let mut t = 0usize;
    let mut stack: Vec<(usize, usize, usize)> = vec![(seed, usize::MAX, 0)];
    disc[seed] = t; low[seed] = t; t += 1; sa[seed] = area[seed]; sah[seed] = area[seed] * h[seed];
    loop {
        let top = match stack.last_mut() { Some(x) => x, None => break };
        let (c, pf) = (top.0, top.1);
        if top.2 < 4 {
            let (m, f) = nbrs(c)[top.2];
            top.2 += 1;
            if m == usize::MAX || f == pf || !wet[m] { continue; }
            if disc[m] == usize::MAX {
                disc[m] = t; low[m] = t; t += 1; sa[m] = area[m]; sah[m] = area[m] * h[m];
                tree.push((c, m, f));
                stack.push((m, f, 0));
            } else {
                low[c] = low[c].min(disc[m]);
            }
        } else {
            stack.pop();
            if let Some(&(p, _, _)) = stack.last() {
                low[p] = low[p].min(low[c]);
                sa[p] += sa[c];
                sah[p] += sah[c];
            }
        }
    }
    // each cell's subtree is a run of discovery times: [disc[c], disc[c] + size[c])
    let mut size = vec![1usize; n];
    let mut order = vec![usize::MAX; t];
    for c in 0..n { if disc[c] != usize::MAX { order[disc[c]] = c; } }
    // tree edges are in discovery order, so in reverse each child's subtree is complete before its parent's
    for &(p, c, _) in tree.iter().rev() { size[p] += size[c]; }
    let mark = |steps: &mut Steps, a: usize, b: usize| {
        let east = |x: usize| (x / nx) * nx + (x % nx + 1) % nx;
        if east(a) == b { steps.u[a] = true; } else if east(b) == a { steps.u[b] = true; }
        else if b == a + nx { steps.v[a] = true; } else if a == b + nx { steps.v[b] = true; }
    };
    for &(p, c, _) in &tree {
        if low[c] <= disc[p] || sa[c] <= 0.0 { continue; }
        let mean = sah[c] / sa[c];
        let (hp, hc) = (h[p], h[c]);
        let rx = (hp - hc) / (hp + hc);
        if mean < SHALLOW_SEA_M && hc < hp && rx > lims.of(hc) {
            // every face between the sea and wet cells outside it: its only connection, and the faces the grid
            // closes over the land around it (the slope limit pulled the Sea of Azov down across Crimea and Taman)
            let (lo, hi) = (disc[c], disc[c] + size[c]);
            for &x in &order[lo..hi] {
                let (nb, k) = neighbours(x / nx, x % nx, ny, nx);
                for &y in &nb[..k] {
                    if wet[y] && !(disc[y] != usize::MAX && disc[y] >= lo && disc[y] < hi) { mark(&mut steps, x, y); }
                }
            }
            list.push((p, c, sa[c], mean));
        }
    }
    (steps, list)
}

#[allow(clippy::too_many_arguments)]
fn smooth_rx0_with(h_raw: &[f64], wet: &[bool], cap: &[f64], ny: usize, nx: usize, lims: &Limits,
                   h_min: f64, h_max: f64, steps: &Steps) -> (Vec<f64>, usize, f64) {
    let rx0_max = lims.rx0;
    let mut lim: Vec<f64> = cap.iter().map(|&c| c.max(h_min)).collect();
    loop {
        let mut changed = false;
        for c in 0..(ny * nx) {
            // a held cell on the shelf spreads the shelf limit (grid program 7 spread rx0_max from every held
            // cell, so a shelf sill held at 130 m shoaled the deep water beside it at 1.5x a cell, not 2.1x)
            let r = lims.of(lim[c]);
            let grow = (1.0 + r) / (1.0 - r);
            if !wet[c] || lim[c] == f64::INFINITY || lim[c] * grow >= h_max { continue; }
            let (nb, k) = neighbours(c / nx, c % nx, ny, nx);
            for &m in &nb[..k] {
                if steps.joins(c, m, nx) { continue; }
                if wet[m] && lim[m] > lim[c] * grow * (1.0 + 1e-12) {
                    lim[m] = lim[c] * grow;
                    changed = true;
                }
            }
        }
        if !changed { break; }
    }
    let mut h_cond: Vec<f64> = h_raw.iter().zip(lim.iter()).map(|(&h, &l)| if h > l { l } else { h }).collect();
    let mut iters = 0usize;
    let mut max_rx0_final = 0.0f64;
    // To convergence (it stops once every pair meets its limit; a grid that met it sooner is unchanged).
    // Shallow shelves beside deep water take more passes: at 1 degree with the 10 m floor the Sunda Strait
    // and Lombok slopes need 890 (400, the cap before grid program 6, left 21 faces at up to 0.225), and
    // rx0 0.10 at 0.25 degree needs 1,600-2,500 (400 left 0.134).
    for it in 0..6000 {
        let mut max_rx0 = 0.0f64;
        let prev = h_cond.clone();
        for j in 1..(ny - 1) {
            for i in 0..nx {
                let idx = j * nx + i;
                if !wet[idx] { continue; }
                let h0 = prev[idx];
                let im = if i == 0 { nx - 1 } else { i - 1 };
                let ip = if i + 1 == nx { 0 } else { i + 1 };
                let nbs = [j * nx + im, j * nx + ip, (j - 1) * nx + i, (j + 1) * nx + i];
                let mut sum_corr = 0.0f64;
                let mut n_corr = 0.0f64;
                for &nidx in &nbs {
                    if !wet[nidx] || steps.joins(idx, nidx, nx) { continue; }
                    let hn = prev[nidx];
                    let rx = (hn - h0).abs() / (hn + h0);
                    let rl = lims.of(h0.min(hn));
                    if rx / rl * rx0_max > max_rx0 { max_rx0 = rx / rl * rx0_max; }
                    if rx > rl {
                        // Move gently toward the depth that meets the pair's limit
                        let target = if hn > h0 {
                            hn * (1.0 - rl) / (1.0 + rl)
                        } else {
                            hn * (1.0 + rl) / (1.0 - rl)
                        };
                        sum_corr += target - h0;
                        n_corr += 1.0;
                    }
                }
                if n_corr > 0.0 {
                    h_cond[idx] = (h0 + 0.35 * (sum_corr / n_corr)).clamp(h_min, h_max).min(lim[idx]);
                }
            }
        }
        iters = it + 1;
        max_rx0_final = max_rx0;
        if max_rx0 <= rx0_max * 1.02 {
            break;
        }
    }
    (h_cond, iters, max_rx0_final)
}

/// What the sill-keeping smoothing did.
struct Smoothed { h: Vec<f64>, iters: usize, rx0: f64, rounds: usize, pinned: usize, enclosed: usize,
                  worst_sill_gain_m: f64, worst_sill_at: usize }

/// Water this much deeper than its spill depth lies in an enclosed basin, under a sill.
fn is_enclosed(h: f64, spill: f64) -> bool { spill >= 0.0 && h > 1.25 * spill && h - spill > 50.0 }
/// The most an enclosed basin's sill may deepen in the smoothing (5 % and 10 m).
fn sill_allowance(spill: f64) -> f64 { 1.05 * spill + 10.0 }

/// rx0 smoothing that keeps the sill of every enclosed basin among the `keep` cells. Plain rx0 smoothing deepens a shallow
/// cell beside deep ones, so a narrow sill between two deep basins comes out much deeper than
/// the sea floor (the Sulu Sea's 260 m sill came out 512 m at 0.25 degree, the Celebes Sea's
/// 1,347 m 1,706 m): water from below the real sill then reaches the basin. Here, after each
/// smoothing, the spill depth of every enclosed cell (water under a sill, `is_enclosed` on the
/// unsmoothed depths) is measured again; where it deepened beyond `sill_allowance`, every cell of
/// its new best path that the smoothing took from at most the sill depth to beyond it is held at
/// most at the sill depth (or its own depth), and the smoothing is redone from the unsmoothed
/// depths, until no sill deepens. The held cells may still be made shallower.
#[cfg(test)]
fn smooth_keeping_sills(h_raw: &[f64], wet: &[bool], keep: &[bool], ny: usize, nx: usize, seed: usize, lims: &Limits,
                        h_min: f64, h_max: f64) -> Smoothed {
    smooth_keeping_sills_with(h_raw, wet, keep, ny, nx, seed, lims, h_min, h_max, &Steps::none())
}

/// `smooth_keeping_sills` with the slope limit not held across the `steps` faces (grid program 10).
#[allow(clippy::too_many_arguments)]
fn smooth_keeping_sills_with(h_raw: &[f64], wet: &[bool], keep: &[bool], ny: usize, nx: usize, seed: usize, lims: &Limits,
                             h_min: f64, h_max: f64, steps: &Steps) -> Smoothed {
    let n = ny * nx;
    let (s_raw, _) = spill_depths(h_raw, wet, ny, nx, seed);
    let enclosed: Vec<bool> = (0..n).map(|c| wet[c] && keep[c] && is_enclosed(h_raw[c], s_raw[c])).collect();
    let n_enclosed = enclosed.iter().filter(|&&e| e).count();
    let mut cap = vec![f64::INFINITY; n];
    let mut pinned = 0usize;
    let mut rounds = 0usize;
    loop {
        rounds += 1;
        let (h, iters, rx0) = smooth_rx0_with(h_raw, wet, &cap, ny, nx, lims, h_min, h_max, steps);
        let (s, pred) = spill_depths(&h, wet, ny, nx, seed);
        let mut viol: Vec<usize> = (0..n).filter(|&c| enclosed[c] && s[c] > sill_allowance(s_raw[c])).collect();
        let (mut worst, mut worst_at) = (0.0f64, usize::MAX);
        for c in 0..n {
            if enclosed[c] && s[c] - s_raw[c] > worst { worst = s[c] - s_raw[c]; worst_at = c; }
        }
        if viol.is_empty() || rounds >= 60 {
            return Smoothed { h, iters, rx0, rounds, pinned, enclosed: n_enclosed,
                              worst_sill_gain_m: worst, worst_sill_at: worst_at };
        }
        // shallowest sills first, so a path two basins share is held at the shallower sill
        viol.sort_by(|&a, &b| s_raw[a].total_cmp(&s_raw[b]).then(a.cmp(&b)));
        let mut seen = vec![false; n];
        let mut added = 0usize;
        for &c in &viol {
            let allow = sill_allowance(s_raw[c]);
            let mut x = c;
            while x != usize::MAX && !seen[x] {
                seen[x] = true;
                if h[x] > allow && h_raw[x] <= allow {
                    let lim = h_raw[x].max(s_raw[c]).max(h_min);
                    if lim < cap[x] {
                        if cap[x] == f64::INFINITY { pinned += 1; }
                        cap[x] = lim;
                        added += 1;
                    }
                }
                x = pred[x];
            }
        }
        if added == 0 {
            return Smoothed { h, iters, rx0, rounds, pinned, enclosed: n_enclosed,
                              worst_sill_gain_m: worst, worst_sill_at: worst_at };
        }
    }
}

/// Holds each joined sea's sill on the grid at most at the source's sill: while the grid's spill
/// depth of the sea's deepest cell exceeds `sill_allowance` of the source's sill, the grid's own
/// saddle on that best path (the shallowest cell of it) is set to the source's sill. A grid cell
/// across a strait averages water from both sides of the real sill, so it can be deeper than it.
fn hold_joined_sills(h: &mut [f64], wet: &[bool], ny: usize, nx: usize, seed: usize, seas: &[(usize, f64)],
                     h_min: f64) -> usize {
    let mut set = 0usize;
    for _ in 0..200 {
        let (s, pred) = spill_depths(h, wet, ny, nx, seed);
        let mut changed = false;
        for &(c, sill) in seas {
            let target = sill.max(h_min);
            if s[c] <= sill_allowance(target) { continue; }
            let (mut x, mut b) = (c, c);
            while x != usize::MAX {
                if h[x] < h[b] { b = x; }
                x = pred[x];
            }
            h[b] = target;
            set += 1;
            changed = true;
        }
        if !changed { break; }
    }
    set
}

/// The source's sill of a basin of grid cells (`cells`, `in_basin`): a priority flood over the 60 s
/// cells below sea level from the basin's 60 s cells, within its bounding box widened by `margin`
/// cells, until it reaches a 60 s point in a grid cell of the open deep ocean (`is_target`); the
/// shallowest depth on that best passage (the flood reaches the target it can reach deepest
/// first). None when the flood reaches none.
#[allow(clippy::too_many_arguments)]
fn source_sill(depth: &dyn Fn(usize, usize) -> f64, sub: usize, ny: usize, nx: usize, cells: &[usize],
               in_basin: &dyn Fn(usize) -> bool, is_target: &dyn Fn(usize) -> bool, margin: usize, j_lo: usize,
               j_hi: usize) -> Option<f64> {
    let mut colused = vec![false; nx];
    let (mut cj0, mut cj1) = (ny, 0usize);
    for &c in cells { colused[c % nx] = true; cj0 = cj0.min(c / nx); cj1 = cj1.max(c / nx); }
    let (mut gap, mut gap_end, mut run) = (0usize, 0usize, 0usize);
    for t in 0..(2 * nx) {
        if !colused[t % nx] { run += 1; if run > gap { gap = run; gap_end = t % nx; } } else { run = 0; }
    }
    let gap = gap.min(nx);
    let (i_start, width) = if gap == 0 { (0usize, nx) } else { ((gap_end + 1) % nx, nx - gap) };
    let wi0 = (i_start + nx - margin.min(nx)) % nx;
    let wcols = (width + 2 * margin).min(nx);
    let wj0 = cj0.saturating_sub(margin).max(j_lo);
    let wj1 = (cj1 + margin).min(j_hi);
    if wj1 < wj0 { return None; }
    let (fny, fnx, nfx_all) = ((wj1 + 1 - wj0) * sub, wcols * sub, nx * sub);
    let fine_cell = |a: usize| -> usize {
        let (fj, fo) = (a / fnx, a % fnx);
        (wj0 + fj / sub) * nx + (wi0 * sub + fo) % nfx_all / sub
    };
    let fdepth = |a: usize| -> f64 {
        let (fj, fo) = (a / fnx, a % fnx);
        depth(wj0 * sub + fj, (wi0 * sub + fo) % nfx_all)
    };
    let nf = fny * fnx;
    let mut best = vec![-1.0f32; nf];
    let mut done = vec![false; nf];
    let mut heap = BinaryHeap::new();
    for a in 0..nf {
        if in_basin(fine_cell(a)) {
            let d = fdepth(a);
            if d > 0.0 { best[a] = d as f32; heap.push(Deepest(d, a)); }
        }
    }
    let mut found = None;
    while let Some(Deepest(v, a)) = heap.pop() {
        if done[a] { continue; }
        done[a] = true;
        if is_target(fine_cell(a)) { found = Some(v); break; }
        let (fj, fo) = (a / fnx, a % fnx);
        let mut nbs = [usize::MAX; 4];
        if fo > 0 { nbs[0] = a - 1; } else if wcols == nx { nbs[0] = a + fnx - 1; }
        if fo + 1 < fnx { nbs[1] = a + 1; } else if wcols == nx { nbs[1] = a + 1 - fnx; }
        if fj > 0 { nbs[2] = a - fnx; }
        if fj + 1 < fny { nbs[3] = a + fnx; }
        for &b in &nbs {
            if b == usize::MAX || done[b] { continue; }
            let d = fdepth(b);
            if d <= 0.0 { continue; }
            let w = v.min(d);
            if w as f32 > best[b] { best[b] = w as f32; heap.push(Deepest(w, b)); }
        }
    }
    found
}

/// The grid's enclosed basins (water under a sill on the unsmoothed depths, `is_enclosed`) of at
/// least `min_km2`, each with its source sill (`source_sill`): returns, for each basin the source
/// also encloses, its deepest cell, its source sill and its cells. A basin the source does not
/// enclose (its grid sill is an artefact of the cell means, as the Bering Sea's at 1 degree,
/// joined at depth through Kamchatka Strait) is not returned.
#[allow(clippy::too_many_arguments)]
fn source_enclosed_basins(depth: &dyn Fn(usize, usize) -> f64, sub: usize, h: &[f64], wet: &[bool], skip: &[bool],
                          ny: usize, nx: usize, seed: usize, min_km2: f64, margin: usize, j_lo: usize, j_hi: usize,
                          area_row: &[f64]) -> Vec<(usize, f64, Vec<usize>)> {
    let (s, _) = spill_depths(h, wet, ny, nx, seed);
    let enc: Vec<bool> = (0..ny * nx).map(|c| wet[c] && !skip[c] && is_enclosed(h[c], s[c])).collect();
    let mut label = vec![usize::MAX; ny * nx];
    let mut out = Vec::new();
    let mut id = 0usize;
    for c0 in 0..(ny * nx) {
        if !enc[c0] || label[c0] != usize::MAX { continue; }
        let mut cells = vec![c0];
        label[c0] = id;
        let mut q = 0;
        while q < cells.len() {
            let c = cells[q];
            q += 1;
            let (nb, k) = neighbours(c / nx, c % nx, ny, nx);
            for &m in &nb[..k] {
                if enc[m] && label[m] == usize::MAX { label[m] = id; cells.push(m); }
            }
        }
        let this = id;
        id += 1;
        let area_km2: f64 = cells.iter().map(|&c| area_row[c / nx]).sum::<f64>() * 1e-6;
        if area_km2 < min_km2 { continue; }
        let deepest = *cells.iter().max_by(|&&a, &&b| h[a].total_cmp(&h[b]).then(b.cmp(&a))).unwrap();
        let lab = &label;
        // the open deep ocean: wet cells at least 1,000 m deep and under no sill on the grid
        let target = |c: usize| wet[c] && !skip[c] && h[c] >= 1000.0 && !is_enclosed(h[c], s[c]) && lab[c] != this;
        let Some(s60) = source_sill(depth, sub, ny, nx, &cells, &|c| lab[c] == this, &target, margin, j_lo, j_hi) else { continue };
        // kept whenever the source encloses it too, whichever sill is the shallower (the Sulu Sea at
        // 0.25 degree: the grid's cell means give 260 m, the source 282-453 m)
        if is_enclosed(h[deepest], s60) {
            out.push((deepest, s60, cells));
        }
    }
    out
}

/// The open share of each face's width where a strait is narrower than the face (a porous
/// face: the exchange through it is limited to the source's cross-section). Only "through" water
/// counts: 60 s water inside the two cells that joins one cell's water to the other's inside
/// them (a lake, a canal or a lagoon between them does not). Over the 60 s columns between the two
/// cell centres (rows, for a north-south face), each column's through water (its 60 s depths, each
/// at most the face's depth) over the face's full width at the face's depth; the face's share is
/// the smallest, when under half of that column is through water (a coast the cell masks already
/// draw is left alone). A face with no through water is closed: an isthmus narrower than a cell
/// (Panama at 1 degree, whose canal lakes are water in the 60 s source but join neither sea),
/// unless a joined sea's passage crosses the face itself (`passage_u`, `passage_v`: that sea's
/// sill depth on the faces between consecutive cells of its passage, 0 elsewhere): then it keeps
/// one 60 s cell down to the sill. A face that only touches a joined sea's cell is not kept open:
/// at 1 degree the face between 36.5 N 6.5 W and 5.5 W has Atlantic water in both cells (the coast
/// west of Tarifa) but none joining the Gulf of Cadiz to the Mediterranean north of 36 N, and kept
/// open at its full 326 m it was a second Gibraltar under the 283 m sill, through which the
/// Mediterranean drained 0.1 Sv. Returns (face_u, face_v): face_u[j, i] for the face between
/// (j, i) and (j, i + 1), face_v[j, i] for (j, i) and (j + 1, i); `fdepth(fj, fi)` is the 60 s
/// depth (positive below sea level).
///
/// A narrowed face also gets its open share level by level (`lev_u`, `lev_v`: face index -> one
/// share per level): on the face's terrain-following levels (`z_frac`, the level edges as
/// fractions of the face's depth), at each depth the water deeper than it that joins the two cells
/// and the narrowest section of that water, averaged over the level; zero below the deepest water
/// that joins them (the sill). The face's share is then the depth mean of its levels'. A face
/// without an entry is open at its share on every level.
#[allow(clippy::type_complexity)]
/// The wet cells no path of open faces joins to `seed` (a u face c joins c to its east neighbour, periodic;
/// a v face c joins c to the cell north of it). The wet-mask flood fill joins cells through any two wet
/// neighbours; a face closed afterwards (no water across it) can leave a pocket of wet cells with no open
/// face to the ocean: at 1 degree on 2026-11-08 eight (31.5 S 129.5/130.5 E, 59.5 N 143.5/144.5 E, 75.5 N
/// 249.5 E, 76.5 N 241.5 E, 79.5 N 19.5/20.5 E), seventeen at 0.5 degree. Their water never meets the
/// ocean's, so they are not ocean.
fn cut_off_cells(wet: &[bool], mask_u: &[f64], mask_v: &[f64], ny: usize, nx: usize, seed: usize) -> Vec<usize> {
    let mut seen = vec![false; ny * nx];
    let mut stack = vec![seed];
    seen[seed] = true;
    while let Some(c) = stack.pop() {
        let (j, i) = (c / nx, c % nx);
        let w = j * nx + if i == 0 { nx - 1 } else { i - 1 };
        let e = j * nx + (i + 1) % nx;
        let mut nb: Vec<usize> = Vec::with_capacity(4);
        if mask_u[c] > 0.5 { nb.push(e); }
        if mask_u[w] > 0.5 { nb.push(w); }
        if j + 1 < ny && mask_v[c] > 0.5 { nb.push(c + nx); }
        if j > 0 && mask_v[c - nx] > 0.5 { nb.push(c - nx); }
        for m in nb {
            if wet[m] && !seen[m] { seen[m] = true; stack.push(m); }
        }
    }
    (0..ny * nx).filter(|&c| wet[c] && !seen[c]).collect()
}

/// A strait's only passages: the open faces each of which is the only passage of open faces between two waters
/// of at least `min_m2` each (a bridge of the wet cells' graph through open faces, `open_u[c]` joining c to
/// its east neighbour, periodic, `open_v[c]` c to the cell north of it; `area` the cells' areas, m2). At 0.25
/// degree the faces at 5.75 W and 5.5 W of Gibraltar, the one-cell channel between the Atlantic and the
/// Mediterranean; not a face of the open ocean, where water can go round. Returns (bridge_u, bridge_v).
fn strait_bridges(wet: &[bool], open_u: &[bool], open_v: &[bool], area: &[f64], ny: usize, nx: usize, min_m2: f64)
                  -> (Vec<bool>, Vec<bool>) {
    let n = ny * nx;
    // the neighbours of c through open faces, each with its face (2 c for u faces, 2 c + 1 for v faces)
    let nbrs = |c: usize| -> [(usize, usize); 4] {
        let (j, i) = (c / nx, c % nx);
        let w = j * nx + if i == 0 { nx - 1 } else { i - 1 };
        let e = j * nx + (i + 1) % nx;
        let mut out = [(usize::MAX, usize::MAX); 4];
        if open_u[c] { out[0] = (e, 2 * c); }
        if open_u[w] { out[1] = (w, 2 * w); }
        if j + 1 < ny && open_v[c] { out[2] = (c + nx, 2 * c + 1); }
        if j > 0 && open_v[c - nx] { out[3] = (c - nx, 2 * (c - nx) + 1); }
        out
    };
    let (mut disc, mut low, mut sub) = (vec![usize::MAX; n], vec![0usize; n], vec![0.0f64; n]);
    let mut comp = vec![usize::MAX; n];
    let mut comp_area: Vec<f64> = Vec::new();
    let mut tree: Vec<(usize, usize, usize)> = Vec::new();   // (parent, child, face) of the search tree
    let mut t = 0usize;
    for s in 0..n {
        if !wet[s] || disc[s] != usize::MAX { continue; }
        let id = comp_area.len();
        comp_area.push(0.0);
        // iterative depth-first search: (cell, the face it was reached by, next neighbour to try)
        let mut stack: Vec<(usize, usize, usize)> = vec![(s, usize::MAX, 0)];
        disc[s] = t; low[s] = t; t += 1; sub[s] = area[s]; comp[s] = id;
        loop {
            let top = match stack.last_mut() { Some(x) => x, None => break };
            let (c, pf) = (top.0, top.1);
            if top.2 < 4 {
                let (m, f) = nbrs(c)[top.2];
                top.2 += 1;
                if m == usize::MAX || f == pf || !wet[m] { continue; }
                if disc[m] == usize::MAX {
                    disc[m] = t; low[m] = t; t += 1; sub[m] = area[m]; comp[m] = id;
                    tree.push((c, m, f));
                    stack.push((m, f, 0));
                } else {
                    low[c] = low[c].min(disc[m]);
                }
            } else {
                stack.pop();
                if let Some(&(p, _, _)) = stack.last() {
                    low[p] = low[p].min(low[c]);
                    sub[p] += sub[c];
                }
            }
        }
        comp_area[id] = sub[s];
    }
    let (mut bu, mut bv) = (vec![false; n], vec![false; n]);
    for &(p, c, f) in &tree {
        if low[c] > disc[p] {
            let (a, b) = (sub[c], comp_area[comp[c]] - sub[c]);
            if a >= min_m2 && b >= min_m2 {
                if f % 2 == 0 { bu[f / 2] = true; } else { bv[f / 2] = true; }
            }
        }
    }
    (bu, bv)
}

///
/// `only`: when given, (u faces, v faces) the only faces computed (the rest are left open at 1), and on
/// them the sill rule applies: a strait's only passage (see `strait_bridges`) that the rule above leaves
/// open across its width, over a sill, takes its joined water's width level by level.
fn strait_faces(fdepth: &dyn Fn(usize, usize) -> f64, sub: usize, ny: usize, nx: usize, h: &[f64],
                mask_u: &[f64], mask_v: &[f64], passage_u: &[f64], passage_v: &[f64], z_frac: &[f64],
                only: Option<(&[bool], &[bool])>)
                -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, BTreeMap<usize, Vec<f64>>, BTreeMap<usize, Vec<f64>>) {
    let nfx = nx * sub;
    let floor = 1.0 / sub as f64;
    let mut fu = vec![1.0f64; ny * nx];
    let mut fv = vec![1.0f64; ny * nx];
    let mut ku = vec![0.0f64; ny * nx];
    let mut kv = vec![0.0f64; ny * nx];
    let mut lu = BTreeMap::new();
    let mut lv = BTreeMap::new();
    // the face's share from a block of 60 s cells (rows x cols starting at (j0, i0)) that is the
    // union of the two cells; `east`: the two cells side by side (else one above the other)
    // returns (share, the strait's share of the face's length over its section's mean depth, 1/m,
    // the share on each level: empty when the face is open at its share on every level)
    let share = |j0: usize, i0: usize, east: bool, hf: f64, h_lo: f64, passage_sill: f64, strait: bool| -> (f64, f64, Vec<f64>, bool) {
        let (rows, cols) = if east { (sub, 2 * sub) } else { (2 * sub, sub) };
        let d: Vec<f64> = (0..rows * cols).map(|q| fdepth(j0 + q / cols, (i0 + q % cols) % nfx)).collect();
        let first = |q: usize| if east { q % cols < sub } else { q / cols < sub };
        // quick test on all water: a face whose narrowest column is at least half wet is open
        let column = |t: usize, keep: &dyn Fn(usize) -> bool| -> (f64, f64) {
            let (mut a, mut w) = (0.0f64, 0.0f64);
            for r in 0..sub {
                let q = if east { r * cols + sub / 2 + t } else { (sub / 2 + t) * cols + r };
                if d[q] > 0.0 && keep(q) { a += d[q].min(hf); w += 1.0; }
            }
            (a / (sub as f64 * hf), w / sub as f64)
        };
        // whether 60 s water deeper than z joins the two cells inside the block
        let joins_below = |z: f64| -> bool {
            let mut seen = vec![false; rows * cols];
            let mut stack: Vec<usize> = (0..rows * cols).filter(|&q| first(q) && d[q] > z).collect();
            for &q in &stack { seen[q] = true; }
            while let Some(q) = stack.pop() {
                if !first(q) { return true; }
                let (r, c) = (q / cols, q % cols);
                let mut nb = [usize::MAX; 4];
                if r > 0 { nb[0] = q - cols; }
                if r + 1 < rows { nb[1] = q + cols; }
                if c > 0 { nb[2] = q - 1; }
                if c + 1 < cols { nb[3] = q + 1; }
                for &m in &nb {
                    if m != usize::MAX && d[m] > z && !seen[m] { seen[m] = true; stack.push(m); }
                }
            }
            false
        };
        let all = |_q: usize| true;
        let wide = (0..sub).map(|t| column(t, &all).1).fold(f64::INFINITY, f64::min) >= 0.5;
        // a strait's only passage open across its width over a sill: its two cells' water joins at the
        // surface, but no 60 s water deeper than the shallower of the two columns joins them (the face crosses
        // a sill shallower than both cells' depths). Left open across its width it is a wall-to-wall section
        // at the cells' mean depth: at 0.25 degree the face at 5.75 W over Gibraltar's Camarinal Sill (283 m
        // in the 60 s source) between columns of 285 and 349 m was 27.8 km wide and 317 m deep, 8.8 km2,
        // where the 60 s water joining its cells is 3.0 km2 and none of it below 283 m, and the strait
        // carried twice the published exchange. It takes its joined water's width level by level, as a
        // narrowed face does, and is closed below the sill. Only on a strait's only passage: over the open
        // ocean's ridges and slopes the terrain-following faces keep their cells' depths (the same test there
        // would narrow 3,980 faces at 1 degree)
        let over_sill = strait && wide && h_lo > SECTION_MIN_M && joins_below(0.0) && !joins_below(h_lo * (1.0 - 1e-9));
        if wide && !over_sill { return (1.0, 0.0, Vec::new(), false); }
        // the through water: components of the block's water with cells in both cells
        let mut comp = vec![usize::MAX; rows * cols];
        let mut through = Vec::new();
        for q0 in 0..rows * cols {
            if d[q0] <= 0.0 || comp[q0] != usize::MAX { continue; }
            let id = through.len();
            let (mut in_a, mut in_b) = (false, false);
            let mut stack = vec![q0];
            comp[q0] = id;
            while let Some(q) = stack.pop() {
                if first(q) { in_a = true } else { in_b = true }
                let (r, c) = (q / cols, q % cols);
                let mut nb = [usize::MAX; 4];
                if r > 0 { nb[0] = q - cols; }
                if r + 1 < rows { nb[1] = q + cols; }
                if c > 0 { nb[2] = q - 1; }
                if c + 1 < cols { nb[3] = q + 1; }
                for &m in &nb {
                    if m != usize::MAX && d[m] > 0.0 && comp[m] == usize::MAX { comp[m] = id; stack.push(m); }
                }
            }
            through.push(in_a && in_b);
        }
        let keep = |q: usize| comp[q] != usize::MAX && through[comp[q]];
        let (mut amin, mut wmin) = (f64::INFINITY, f64::INFINITY);
        // the strait: the columns under half wet; its length share and its section's mean depth
        let (mut n_narrow, mut a_sum, mut w_sum) = (0usize, 0.0f64, 0.0f64);
        for t in 0..sub {
            let (a, w) = column(t, &keep);
            amin = amin.min(a);
            wmin = wmin.min(w);
            if w < 0.5 { n_narrow += 1; a_sum += a; w_sum += w; }
        }
        let kf = if n_narrow > 0 && w_sum > 0.0 { (n_narrow as f64 / sub as f64) / (hf * a_sum / w_sum) } else { 1.0 / (sub as f64 * hf) };
        if wmin >= 0.5 && !over_sill { (1.0, 0.0, Vec::new(), false) } else if amin > 0.0 {
            // level by level: at a depth z, the water deeper than z that joins the two cells inside
            // the block, and the narrowest section of it (the fewest of a column's rows it holds,
            // over the columns between the centres); a level's share is that averaged over four
            // depths inside the level. Below the deepest such water (the sill: Gibraltar's
            // Camarinal Sill, 283 m in the 60 s source, where every column across the strait holds
            // water below 350 m but those deep rows do not join) the level is closed
            let width_at = |z: f64| -> f64 {
                let mut lab = vec![usize::MAX; rows * cols];
                let mut spans = Vec::new();
                for q0 in 0..rows * cols {
                    if d[q0] <= z || lab[q0] != usize::MAX { continue; }
                    let id = spans.len();
                    let (mut in_a, mut in_b) = (false, false);
                    let mut stack = vec![q0];
                    lab[q0] = id;
                    while let Some(q) = stack.pop() {
                        if first(q) { in_a = true } else { in_b = true }
                        let (r, c) = (q / cols, q % cols);
                        let mut nb = [usize::MAX; 4];
                        if r > 0 { nb[0] = q - cols; }
                        if r + 1 < rows { nb[1] = q + cols; }
                        if c > 0 { nb[2] = q - 1; }
                        if c + 1 < cols { nb[3] = q + 1; }
                        for &m in &nb {
                            if m != usize::MAX && d[m] > z && lab[m] == usize::MAX { lab[m] = id; stack.push(m); }
                        }
                    }
                    spans.push(in_a && in_b);
                }
                (0..sub).map(|t| (0..sub).filter(|&r| {
                    let q = if east { r * cols + sub / 2 + t } else { (sub / 2 + t) * cols + r };
                    lab[q] != usize::MAX && spans[lab[q]]
                }).count() as f64 / sub as f64).fold(f64::INFINITY, f64::min)
            };
            let lev: Vec<f64> = (0..z_frac.len() - 1).map(|k| {
                let (top, dz) = (z_frac[k] * hf, (z_frac[k + 1] - z_frac[k]) * hf);
                (0..4).map(|m| width_at(top + (m as f64 + 0.5) * 0.25 * dz)).sum::<f64>() / 4.0
            }).collect();
            let mut f = (0..lev.len()).map(|k| (z_frac[k + 1] - z_frac[k]) * lev[k]).sum::<f64>();
            if f <= 0.0 {
                // water joins the cells only above the first depth sampled: the surface width over
                // that depth (the floor below then opens it to SECTION_MIN_M with that area)
                let z0 = 0.125 * (z_frac[1] - z_frac[0]) * hf;
                f = width_at(1e-6 * z0) * z0 / hf;
            }
            // the friction along the strait at the depth of that joined section (its area over its
            // width at the surface), not of the narrow columns' water: two cells joined only through
            // 0.2-1 m of coastal water at 60 s (the Kara Sea at 78.5 N 92.5 E, Sardinia's west coast)
            // kept the narrow columns' 120-1,300 m and their surface current reached 7-250 m/s
            // a joined section is open at least SECTION_MIN_M deep (its area kept, its width the area
            // over that depth): the 60 s source does not resolve a few metres of depth, and the surface
            // stress, applied explicitly, needs about cd |du| dt (5 m at 900 s) of water under it. A
            // face at 69.6 N 160.9 E whose joined water filled only its top level (0.125 m), under
            // full ice, ran at 5.7 m/s on day 15 of a 0.25 degree run
            // (water joining above the first depth sampled is a section of no depth: the floor opens it)
            // (a face no deeper than SECTION_MIN_M, between two columns on the 10 m floor, is open over its
            // whole depth: grid program 8 first left such faces as thin as their water, and at 0.25 degree a
            // face at 69.6 N 160.9 E between two 10 m columns, open over its top 7 cm under 0.9 ice, ran at
            // 4.9 m/s on day 9 of a coupled run)
            let hsec = if lev[0] > 0.0 { f * hf / lev[0] } else { 0.0 };
            let hs_min = SECTION_MIN_M.min(hf);
            let lev = if hsec < hs_min * (1.0 - 1e-9) && f > 0.0 {
                level_shares(&[hs_min], hs_min / (f * hf), hf, z_frac)
            } else { lev };
            let len_share = if n_narrow > 0 { n_narrow as f64 / sub as f64 } else { 1.0 / sub as f64 };
            let kf = if lev[0] > 0.0 { len_share * lev[0] / (f * hf) } else { kf };
            (f.min(1.0), kf, lev, over_sill)
        } else if passage_sill > 0.0 {
            // one 60 s cell of the face's width, open down to the sea's sill (no deeper: the sill
            // is the shallowest point of the passage, so water below it does not pass)
            // (and at least SECTION_MIN_M deep, as every joined section: the explicit surface stress needs it)
            let hs = passage_sill.max(SECTION_MIN_M).min(hf);
            let lev = level_shares(&[hs], sub as f64, hf, z_frac);
            let f = (0..lev.len()).map(|k| (z_frac[k + 1] - z_frac[k]) * lev[k]).sum::<f64>();
            (f.max(0.0).min(floor), floor / hs, lev, false)
        } else { (0.0, 0.0, Vec::new(), false) }
    };
    for j in 0..ny {
        for i in 0..nx {
            let c = j * nx + i;
            let (on_u, on_v) = match only { Some((a, b)) => (a[c], b[c]), None => (true, true) };
            if mask_u[c] > 0.5 && on_u {
                let e = j * nx + (i + 1) % nx;
                let (f, k, l, _) = share(j * sub, i * sub, true, 0.5 * (h[c] + h[e]), h[c].min(h[e]), passage_u[c], only.is_some());
                (fu[c], ku[c]) = (f, k);
                if !l.is_empty() { lu.insert(c, l); }
            }
            if mask_v[c] > 0.5 && j + 1 < ny && on_v {
                let n = (j + 1) * nx + i;
                let (f, k, l, _) = share(j * sub, i * sub, false, 0.5 * (h[c] + h[n]), h[c].min(h[n]), passage_v[c], only.is_some());
                (fv[c], kv[c]) = (f, k);
                if !l.is_empty() { lv.insert(c, l); }
            }
        }
    }
    (fu, fv, ku, kv, lu, lv)
}

/// The `nz` terrain-following levels' edges as fractions of the depth, stretched: thin at the surface, thick at
/// depth, z_frac(s) = 0.036 s + 0.964 s^2.85 (with nz = 30 the top layer is 0.125 % of the depth).
fn level_edges(nz: usize) -> Vec<f64> {
    let mut z_frac: Vec<f64> = (0..=nz).map(|k| { let s = (k as f64) / (nz as f64); 0.036 * s + 0.964 * s.powf(2.85) }).collect();
    let end = z_frac[nz];
    for v in &mut z_frac { *v /= end; }
    z_frac
}

/// The open share of a face's width on each of its levels: `depths` are the water depths (at most
/// the face's depth `hf`) of the section's wet columns, each `1 / n_cols` of the face's width;
/// `z_frac` the level edges as fractions of the face's depth. A level's share is the part of its
/// thickness each column's water reaches, summed over the columns, over n_cols: the section's
/// width at each depth averaged over the level, zero below the deepest column. The shares' depth
/// mean (weighted by the levels' thicknesses) is the section's area over n_cols x hf.
fn level_shares(depths: &[f64], n_cols: f64, hf: f64, z_frac: &[f64]) -> Vec<f64> {
    (0..z_frac.len() - 1).map(|k| {
        let (top, dz) = (z_frac[k] * hf, (z_frac[k + 1] - z_frac[k]) * hf);
        depths.iter().map(|&d| (d.min(hf) - top).clamp(0.0, dz)).sum::<f64>() / (n_cols * dz)
    }).collect()
}

/// The length of a strait's path (m).
fn path_length_m(s: &Strait) -> f64 {
    s.path.windows(2).map(|w| {
        let ((la0, lo0), (la1, lo1)) = (w[0], w[1]);
        let dlon = ((lo1 - lo0 + 540.0).rem_euclid(360.0) - 180.0).to_radians();
        let (p0, p1) = (la0.to_radians(), la1.to_radians());
        let a = ((p1 - p0) / 2.0).sin().powi(2) + p0.cos() * p1.cos() * (dlon / 2.0).sin().powi(2);
        2.0 * R_EARTH * a.sqrt().asin()
    }).sum()
}

/// A strait the 60 s source gets wrong, from the surveyed table (`--straits`).
/// `burn`: the row's kind (the seventh column): `channel` (the default) burns a channel of the strait's width
/// to its sill into the 60 s depths along the path, where the source is wrong (the Bosporus is land in
/// ETOPO 60 s); `faces` leaves the 60 s depths as they are and only gives the narrowed faces the path crosses
/// the strait's section, where the source is right and the face rule is not: at 0.25 degree the Dover Strait
/// crosses a cell corner aslant and Cap Gris-Nez, standing in the corner cell, narrowed both of that cell's
/// open faces (0.36 and 0.25 of their widths), so the strait's section in the grid was 0.67 km2 against the
/// 60 s source's 1.21 km2.
#[derive(Clone)]
struct Strait { name: String, sill_m: f64, width_m: f64, path: Vec<(f64, f64)>, burn: bool }

/// The table: tab-separated name, sill (m), narrowest width (m), path ("lat lon;lat lon;...", from
/// one sea to the other), source; lines starting with # are comments.
fn read_straits(path: &str) -> Vec<Strait> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {}", path, e));
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.trim_end();
        if line.is_empty() || line.starts_with('#') { continue; }
        let f: Vec<&str> = line.split('\t').collect();
        assert!(f.len() >= 5, "{}:{}: name, sill_m, width_m, path, source (tab-separated)", path, n + 1);
        let pts: Vec<(f64, f64)> = f[3].split(';').map(|p| {
            let v: Vec<f64> = p.split_whitespace().map(|x| x.parse().unwrap()).collect();
            assert!(v.len() == 2, "{}:{}: a path point is 'lat lon'", path, n + 1);
            (v[0], v[1].rem_euclid(360.0))
        }).collect();
        assert!(pts.len() >= 2, "{}:{}: a path needs two points", path, n + 1);
        let kind = f.get(6).map(|k| k.trim()).unwrap_or("channel");
        assert!(kind == "channel" || kind == "faces", "{}:{}: the kind is channel or faces, got {}", path, n + 1, kind);
        out.push(Strait { name: f[0].to_string(), sill_m: f[1].parse().unwrap(), width_m: f[2].parse().unwrap(), path: pts,
                          burn: kind == "channel" });
    }
    out
}

/// The 60 s cells along a strait's path, 4-connected (fine row, fine column), at `per_deg` cells
/// per degree; with the half-widths (rows, columns) the strait's width covers.
fn strait_cells(s: &Strait, per_deg: f64, nfy: usize, nfx: usize) -> Vec<(usize, usize)> {
    let mut cells: Vec<(usize, usize)> = Vec::new();
    let to = |lat: f64, lon: f64| -> (usize, usize) {
        (((lat + 90.0) * per_deg).floor().clamp(0.0, (nfy - 1) as f64) as usize, ((lon.rem_euclid(360.0)) * per_deg).floor() as usize % nfx)
    };
    for w in s.path.windows(2) {
        let ((la0, lo0), (la1, mut lo1)) = (w[0], w[1]);
        if lo1 - lo0 > 180.0 { lo1 -= 360.0 } else if lo0 - lo1 > 180.0 { lo1 += 360.0 }
        let n = ((((la1 - la0).abs()).max((lo1 - lo0).abs()) * per_deg * 4.0).ceil() as usize).max(1);
        for k in 0..=n {
            let t = k as f64 / n as f64;
            let p = to(la0 + t * (la1 - la0), lo0 + t * (lo1 - lo0));
            if let Some(&q) = cells.last() {
                if q == p { continue; }
                if q.0 != p.0 && q.1 != p.1 { cells.push((q.0, p.1)); }   // keep the path 4-connected
            }
            cells.push(p);
        }
    }
    cells
}

/// The 60 s depths the table overrides: along each strait's path, a channel of its width at least
/// its sill depth (deeper water kept).
fn burn_straits(straits: &[Strait], src: &dyn Fn(usize, usize) -> f64, nfy: usize, nfx: usize)
                -> std::collections::HashMap<usize, f64> {
    let per_deg = 60.0;
    let mut over = std::collections::HashMap::new();
    for s in straits.iter().filter(|s| s.burn) {
        for (fj, fi) in strait_cells(s, per_deg, nfy, nfx) {
            let lat = -90.0 + (fj as f64 + 0.5) / per_deg;
            let cell_m = 1852.0;
            let hr = ((0.5 * s.width_m / cell_m).floor() as usize).min(30);
            let hc = ((0.5 * s.width_m / (cell_m * lat.to_radians().cos().max(0.1))).floor() as usize).min(30);
            for dj in 0..=(2 * hr) {
                for di in 0..=(2 * hc) {
                    let (j, i) = ((fj + dj).saturating_sub(hr).min(nfy - 1), (fi + nfx + di - hc) % nfx);
                    let d = src(j, i).max(s.sill_m);
                    over.insert(j * nfx + i, d);
                }
            }
        }
    }
    over
}

/// A sea joined back to the ocean.
/// `path`: the grid cells its passage crosses, in order from the open ocean to the sea.
struct Joined { cells: usize, area_km2: f64, lat: f64, lon: f64, sill_m: f64, sill_lat: f64, sill_lon: f64,
                opened_cells: usize, deepest_cell: usize, path: Vec<usize> }

/// The faces a joined sea's passage crosses (between consecutive cells of its path), with the
/// sea's sill depth (the deepest when two passages cross one face): (passage_u, passage_v),
/// face-indexed as `strait_faces` reads them, 0 on every other face.
fn passage_faces(joined: &[Joined], ny: usize, nx: usize) -> (Vec<f64>, Vec<f64>) {
    let (mut pu, mut pv) = (vec![0.0f64; ny * nx], vec![0.0f64; ny * nx]);
    for s in joined {
        for w in s.path.windows(2) {
            let (a, b) = (w[0].min(w[1]), w[0].max(w[1]));
            let (ja, ia, jb, ib) = (a / nx, a % nx, b / nx, b % nx);
            if ja == jb {
                // the face east of the western cell (periodic in longitude)
                let c = if (ia + 1) % nx == ib { a } else if (ib + 1) % nx == ia { b } else { continue };
                pu[c] = pu[c].max(s.sill_m);
            } else if jb == ja + 1 && ia == ib {
                pv[a] = pv[a].max(s.sill_m);
            }
        }
    }
    (pu, pv)
}

/// Joins back every sea that the grid's own wet mask cuts off from the ocean but the 60 s source
/// joins below sea level. `depth(fj, fi)` is the 60 s depth (positive below sea level) at fine
/// row fj (south to north) and fine column fi (eastward from 0 E); a grid cell is `sub` by `sub`
/// fine cells. `open` is the cells joined to the ocean (updated); `wet` gains the cells of each
/// passage. For each cut-off sea of at least `min_km2`, a priority flood over the 60 s cells below
/// sea level, from the sea, within its bounding box widened by `margin` cells, finds the deepest
/// passage to an open cell: its shallowest point is the sea's sill. Every grid cell the passage
/// crosses is made wet, at least as deep as the sill (`h_floor`). Seas joined only through another
/// cut-off sea (the Black Sea through the Mediterranean) are found in a later pass. Cut-off water
/// with no passage below sea level (lakes, the Caspian) stays cut off. Rows outside
/// [j_lo, j_hi] are never opened.
#[allow(clippy::too_many_arguments)]
fn join_seas(depth: &dyn Fn(usize, usize) -> f64, depth_of_cell: &dyn Fn(usize) -> f64, sub: usize, ny: usize, nx: usize, wet: &mut [bool],
             open: &mut Vec<bool>, h_floor: &mut [f64], in_joined: &mut [bool], seed: usize, min_km2: f64, margin: usize,
             j_lo: usize, j_hi: usize, lat_t: &[f64], area_row: &[f64]) -> Vec<Joined> {
    let mut joined = Vec::new();
    let mut tried_lake: Vec<usize> = Vec::new(); // a cell of each sea found to have no passage
    let res = 180.0 / ny as f64;
    loop {
        // the cut-off seas
        let mut label = vec![usize::MAX; ny * nx];
        let mut seas: Vec<Vec<usize>> = Vec::new();
        for c0 in 0..(ny * nx) {
            if !wet[c0] || open[c0] || label[c0] != usize::MAX { continue; }
            let id = seas.len();
            let mut cells = vec![c0];
            label[c0] = id;
            let mut q = 0;
            while q < cells.len() {
                let c = cells[q];
                q += 1;
                let (nb, k) = neighbours(c / nx, c % nx, ny, nx);
                for &m in &nb[..k] {
                    if wet[m] && !open[m] && label[m] == usize::MAX { label[m] = id; cells.push(m); }
                }
            }
            seas.push(cells);
        }
        let mut order: Vec<usize> = (0..seas.len()).collect();
        order.sort_by(|&a, &b| seas[b].len().cmp(&seas[a].len()).then(seas[a][0].cmp(&seas[b][0])));
        let mut progressed = false;
        for &id in &order {
            let cells = &seas[id];
            if cells.iter().any(|c| tried_lake.contains(c)) { continue; }
            let area_km2: f64 = cells.iter().map(|&c| area_row[c / nx]).sum::<f64>() * 1e-6;
            if area_km2 < min_km2 { continue; }
            // the sea's bounding box, periodic in longitude: the complement of the widest empty gap
            let mut colused = vec![false; nx];
            let (mut cj0, mut cj1) = (ny, 0usize);
            for &c in cells.iter() { colused[c % nx] = true; cj0 = cj0.min(c / nx); cj1 = cj1.max(c / nx); }
            let (mut gap, mut gap_end, mut run) = (0usize, 0usize, 0usize);
            for t in 0..(2 * nx) {
                if !colused[t % nx] { run += 1; if run > gap { gap = run; gap_end = t % nx; } } else { run = 0; }
            }
            let gap = gap.min(nx);
            let (i_start, width) = if gap == 0 { (0usize, nx) } else { ((gap_end + 1) % nx, nx - gap) };
            let wi0 = (i_start + nx - margin.min(nx)) % nx;
            let wcols = (width + 2 * margin).min(nx);
            let wj0 = cj0.saturating_sub(margin).max(j_lo);
            let wj1 = (cj1 + margin).min(j_hi);
            let fny = (wj1 + 1 - wj0) * sub;
            let fnx = wcols * sub;
            let nfx_all = nx * sub;
            let fine_cell = |a: usize| -> usize {
                let (fj, fo) = (a / fnx, a % fnx);
                let j = wj0 + fj / sub;
                let i = (wi0 * sub + fo) % nfx_all / sub;
                j * nx + i
            };
            let fdepth = |a: usize| -> f64 {
                let (fj, fo) = (a / fnx, a % fnx);
                depth(wj0 * sub + fj, (wi0 * sub + fo) % nfx_all)
            };
            let nf = fny * fnx;
            let mut best = vec![-1.0f32; nf];
            let mut pred = vec![u32::MAX; nf];
            let mut done = vec![false; nf];
            let mut heap = BinaryHeap::new();
            for a in 0..nf {
                if label[fine_cell(a)] == id {
                    let d = fdepth(a);
                    if d > 0.0 { best[a] = d as f32; heap.push(Deepest(d, a)); }
                }
            }
            // the passage ends at the deepest 60 s point of the open ocean the flood reaches, not at
            // the first open cell: a grid cell across a strait can be open on the ocean side and
            // hold water from the sea's side of the sill (Gibraltar at 0.25 degree), which would
            // hide the sill
            let mut found: Option<(usize, f64)> = None;
            let mut found_d = 0.0f64;
            while let Some(Deepest(v, a)) = heap.pop() {
                if done[a] { continue; }
                done[a] = true;
                if open[fine_cell(a)] {
                    let d = fdepth(a);
                    if d > found_d { found_d = d; found = Some((a, v)); }
                }
                let (fj, fo) = (a / fnx, a % fnx);
                let mut nbs = [usize::MAX; 4];
                if fo > 0 { nbs[0] = a - 1; } else if wcols == nx { nbs[0] = a + fnx - 1; }
                if fo + 1 < fnx { nbs[1] = a + 1; } else if wcols == nx { nbs[1] = a + 1 - fnx; }
                if fj > 0 { nbs[2] = a - fnx; }
                if fj + 1 < fny { nbs[3] = a + fnx; }
                for &b in &nbs {
                    if b == usize::MAX || done[b] { continue; }
                    let d = fdepth(b);
                    if d <= 0.0 { continue; }
                    let w = v.min(d);
                    if w as f32 > best[b] { best[b] = w as f32; pred[b] = a as u32; heap.push(Deepest(w, b)); }
                }
            }
            let Some((target, sill)) = found else {
                tried_lake.push(cells[0]);
                continue;
            };
            // open the passage's grid cells, each at least as deep as the sill
            let mut path_cells: Vec<usize> = Vec::new();
            let (mut a, mut sill_pt, mut shallowest) = (target, target, f64::INFINITY);
            loop {
                let d = fdepth(a);
                if d < shallowest { shallowest = d; sill_pt = a; }
                let c = fine_cell(a);
                if path_cells.last() != Some(&c) { path_cells.push(c); }
                if pred[a] == u32::MAX { break; }
                a = pred[a] as usize;
            }
            for &c in cells.iter() { in_joined[c] = true; }
            let mut opened = 0usize;
            for &c in &path_cells {
                if !wet[c] { wet[c] = true; opened += 1; }
                in_joined[c] = true;
                if h_floor[c] < sill { h_floor[c] = sill; }
            }
            let (sfj, sfo) = (sill_pt / fnx, sill_pt % fnx);
            let sfi = (wi0 * sub + sfo) % nfx_all;
            let c0 = cells[cells.len() / 2];
            let mut deepest_cell = cells[0];
            for &c in cells.iter() {
                if depth_of_cell(c) > depth_of_cell(deepest_cell) { deepest_cell = c; }
            }
            joined.push(Joined { cells: cells.len(), area_km2, lat: lat_t[c0 / nx], lon: (c0 % nx) as f64 * res + 0.5 * res,
                                 sill_m: sill, sill_lat: -90.0 + ((wj0 * sub + sfj) as f64 + 0.5) / (sub as f64 / res),
                                 sill_lon: (sfi as f64 + 0.5) / (sub as f64 / res), opened_cells: opened, deepest_cell,
                                 path: path_cells });
            // what is joined now: a flood fill from the seed over the wet cells
            let mut vis = vec![false; ny * nx];
            let mut q = VecDeque::new();
            vis[seed] = true;
            q.push_back(seed);
            while let Some(c) = q.pop_front() {
                let (nb, k) = neighbours(c / nx, c % nx, ny, nx);
                for &m in &nb[..k] {
                    if wet[m] && !vis[m] { vis[m] = true; q.push_back(m); }
                }
            }
            *open = vis;
            progressed = true;
            break; // the seas are found again: one join can join others
        }
        if !progressed { return joined; }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut etopo_f32 = String::new();
    let mut oisst_mask_u8 = String::new();
    let mut out_bin = String::new();
    let mut out_json = String::new();
    let mut polar_cap_lat = 82.0f64;
    let mut h_min = H_MIN_M;
    let mut h_max = 5500.0f64;
    let mut rx0_given: Option<f64> = None;
    let mut shelf_m = SHELF_M;
    let mut rx0_shelf = RX0_SHELF;
    let mut deep_given: Option<f64> = None;
    let mut rx0_deep_given: Option<f64> = None;
    let mut min_sea_km2 = 10_000.0f64;
    let mut keep_sills = String::from("source");
    let mut straits_file = String::new();
    let mut res = String::from("0.25");
    let mut nz_arg: usize = 30;

    let mut a = 1;
    while a < args.len() {
        match args[a].as_str() {
            "--etopo-f32" => { a += 1; etopo_f32 = args[a].clone(); }
            "--oisst-mask" => { a += 1; oisst_mask_u8 = args[a].clone(); }
            "--out-bin" => { a += 1; out_bin = args[a].clone(); }
            "--out-json" => { a += 1; out_json = args[a].clone(); }
            "--polar-cap-lat" => { a += 1; polar_cap_lat = args[a].parse().unwrap(); }
            "--h-min" => { a += 1; h_min = args[a].parse().unwrap(); }
            "--h-max" => { a += 1; h_max = args[a].parse().unwrap(); }
            "--rx0-max" => { a += 1; rx0_given = Some(args[a].parse().unwrap()); }
            "--shelf-depth" => { a += 1; shelf_m = args[a].parse().unwrap(); }
            "--rx0-shelf" => { a += 1; rx0_shelf = args[a].parse().unwrap(); }
            "--deep-depth" => { a += 1; deep_given = Some(args[a].parse().unwrap()); }
            "--rx0-deep" => { a += 1; rx0_deep_given = Some(args[a].parse().unwrap()); }
            "--min-sea-km2" => { a += 1; min_sea_km2 = args[a].parse().unwrap(); }
            "--keep-sills" => { a += 1; keep_sills = args[a].clone(); }
            "--straits" => { a += 1; straits_file = args[a].clone(); }
            "--res" => { a += 1; res = args[a].clone(); }
            "--nz" => { a += 1; nz_arg = args[a].parse().unwrap(); }
            "--help" | "-h" => {
                println!(
                    "gpuwm-ocean-bathy -- an ocean grid, wet mask and terrain-following levels from ETOPO 2022\n\
                     USAGE:\n\
                     gpuwm-ocean-bathy --res <1|0.5|0.25> --etopo-f32 <etopo_ns.f32> --out-bin <grid.bin>\n\
                     \x20   [--out-json <report.json>] [--oisst-mask <mask.u8>] [--nz <levels, default 30>]\n\
                     \x20   [--polar-cap-lat <deg, default 82>] [--h-min <m, default 10>] [--h-max <m, default 5500>]\n\
                     \x20   [--rx0-max <slope ratio off the shelves, default 0.10 at 0.25 degree, else 0.20>]\n\
                     \x20   [--min-sea-km2 <smallest sea joined back, default 10000>]\n\
                     \x20   [--shelf-depth <m, default 200>] [--rx0-shelf <slope ratio where the shallower of two\n\
                     \x20   neighbours is under --shelf-depth, default 0.35; --shelf-depth 0: --rx0-max everywhere>]\n\
                     \x20   [--deep-depth <m: where the shallower of two neighbours is at least this deep the pair's\n\
                     \x20   limit is --rx0-deep (at most --rx0-max); default none>] [--rx0-deep <slope ratio>]\n\
                     \x20   [--keep-sills <source|joined|all: whose sills the smoothing keeps, default source>]\n\
                     \x20   [--straits <table of surveyed straits the 60 s source gets wrong>]\n\
                     The ETOPO file is the 60 arc-second bed elevation as raw little-endian float32,\n\
                     north to south, 10800 x 21600 ('gpuwm-ocean init' writes it from the NOAA file)."
                );
                return;
            }
            other => {
                eprintln!("gpuwm-ocean-bathy: unknown argument {} (--help lists them)", other);
                std::process::exit(2);
            }
        }
        a += 1;
    }

    // Grid spacing: SUB 60 s cells per grid cell edge.
    let SUB: usize = match res.as_str() {
        "1" => 60,
        "0.5" => 30,
        "0.25" => 15,
        other => panic!("--res must be 1, 0.5 or 0.25, got {}", other),
    };
    let NY: usize = ETOPO_NY / SUB;
    let NX: usize = ETOPO_NX / SUB;
    let NZ: usize = nz_arg;
    // the sea floor's slope limit off the shelves, by resolution: at 0.25 degree 0.10 (the deepest levels'
    // rx1 at most 2.1; at 0.20, rx1 4.2, a near-bottom current on the Sumatra slope grew past 3 m/s from
    // day 10); at 1 and 0.5 degree 0.20 (0.10 there shoals the deep basins behind held sills: the eastern
    // Mediterranean to 909 m at 1 degree). On the shelves (the shallower of a pair under SHELF_M) the
    // limit is RX0_SHELF at every resolution.
    let rx0_max = rx0_given.unwrap_or(rx0_off_shelf(SUB));
    assert!(NZ >= 2, "--nz must be at least 2");
    let t0 = Instant::now();
    eprintln!("[bathy-proc] Reading ETOPO 2022 60s raw float32 ({}x{})...", ETOPO_NY, ETOPO_NX);
    let etopo = read_f32_file(&etopo_f32, ETOPO_NY * ETOPO_NX);
    let oisst_wet = if !oisst_mask_u8.is_empty() {
        Some(read_u8_file(&oisst_mask_u8, NY * NX))
    } else {
        None
    };

    // ETOPO 2022 60s GeoTIFF row 0 = +90N -> +89.9833N (north-to-south), col 0 = -180 -> -179.9833 (west-to-east).
    // Target grid: j=0 is -90..-89.75 (south-to-north), i=0 is 0..0.25E (0..360E).
    let mut elev_mean = vec![0.0f64; NY * NX];
    let mut wet_frac = vec![0.0f64; NY * NX];
    let mut wet_depth_mean = vec![0.0f64; NY * NX];

    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(NY);
    let rows_per_t = (NY + n_threads - 1) / n_threads;

    std::thread::scope(|s| {
        let mut elev_rem = elev_mean.as_mut_slice();
        let mut wf_rem = wet_frac.as_mut_slice();
        let mut wd_rem = wet_depth_mean.as_mut_slice();
        let etopo_ref = &etopo;

        for t in 0..n_threads {
            let j0 = t * rows_per_t;
            if j0 >= NY { break; }
            let j1 = (j0 + rows_per_t).min(NY);
            let len = (j1 - j0) * NX;
            let (e_chunk, e_rest) = elev_rem.split_at_mut(len); elev_rem = e_rest;
            let (w_chunk, w_rest) = wf_rem.split_at_mut(len); wf_rem = w_rest;
            let (d_chunk, d_rest) = wd_rem.split_at_mut(len); wd_rem = d_rest;

            s.spawn(move || {
                let dlat_sub = (std::f64::consts::PI / 180.0) / 60.0;
                for j in j0..j1 {
                    // South-to-north row j covers SUB 60 s rows from -90 + j*SUB/60 degrees
                    // In ETOPO (north-to-south), row er = ETOPO_NY - 1 - (j*SUB + sy)
                    for i in 0..NX {
                        // column i starts at i*SUB/60 degrees east; ETOPO columns start at -180 (shift ETOPO_NX/2)
                        let lon_col_base = ((i * SUB) + (ETOPO_NX / 2)) % ETOPO_NX;
                        let mut sum_w = 0.0f64;
                        let mut sum_elev = 0.0f64;
                        let mut sum_wet_w = 0.0f64;
                        let mut sum_wet_d = 0.0f64;
                        for sy in 0..SUB {
                            let s_idx = j * SUB + sy; // 0 at -90, ETOPO_NY-1 at +90
                            let er = ETOPO_NY - 1 - s_idx;
                            let lat_s = -90.0 + (s_idx as f64 + 0.5) / 60.0;
                            let w_area = (lat_s * std::f64::consts::PI / 180.0).cos().max(1e-6) * dlat_sub;
                            let row_off = er * ETOPO_NX;
                            for sx in 0..SUB {
                                let ec = (lon_col_base + sx) % ETOPO_NX;
                                let z = etopo_ref[row_off + ec] as f64;
                                sum_w += w_area;
                                sum_elev += w_area * z;
                                if z < 0.0 {
                                    sum_wet_w += w_area;
                                    sum_wet_d += w_area * (-z);
                                }
                            }
                        }
                        let loc = (j - j0) * NX + i;
                        e_chunk[loc] = sum_elev / sum_w;
                        w_chunk[loc] = sum_wet_w / sum_w;
                        d_chunk[loc] = if sum_wet_w > 0.0 { sum_wet_d / sum_wet_w } else { 0.0 };
                    }
                }
            });
        }
    });

    // Coordinates & spherical C-grid metrics
    let dlat_deg = 180.0 / (NY as f64);
    let dlon_deg = 360.0 / (NX as f64);
    let dlat_rad = dlat_deg.to_radians();
    let dlon_rad = dlon_deg.to_radians();

    let mut lat_t = vec![0.0f64; NY];
    let mut lon_t = vec![0.0f64; NX];
    let mut lat_edges = vec![0.0f64; NY + 1];
    let mut lon_edges = vec![0.0f64; NX + 1];
    let mut dx_t = vec![0.0f64; NY];
    let mut dy_t = vec![0.0f64; NY];
    let mut dx_v = vec![0.0f64; NY];
    let mut f_cor = vec![0.0f64; NY];
    let mut area_t = vec![0.0f64; NY * NX];

    for j in 0..=NY {
        lat_edges[j] = -90.0 + (j as f64) * dlat_deg;
    }
    for i in 0..=NX {
        lon_edges[i] = (i as f64) * dlon_deg;
    }
    for i in 0..NX {
        lon_t[i] = (i as f64 + 0.5) * dlon_deg;
    }
    for j in 0..NY {
        lat_t[j] = -90.0 + (j as f64 + 0.5) * dlat_deg;
        let lr = lat_t[j].to_radians();
        dx_t[j] = (R_EARTH * lr.cos() * dlon_rad).max(500.0);
        dy_t[j] = R_EARTH * dlat_rad;
        let lvr = lat_edges[j + 1].to_radians();
        dx_v[j] = (R_EARTH * lvr.cos() * dlon_rad).max(500.0);
        f_cor[j] = 2.0 * OMEGA * lr.sin();
        let a_row = R_EARTH * R_EARTH * dlon_rad * (lat_edges[j + 1].to_radians().sin() - lat_edges[j].to_radians().sin());
        for i in 0..NX {
            area_t[j * NX + i] = a_row;
        }
    }

    // Build real ocean mask: ETOPO wet_frac >= 0.50 (intersected with OISST wet if provided),
    // with polar cap closed above polar_cap_lat and at j=0, j=NY-1.
    let mut wet = vec![false; NY * NX];
    for j in 1..(NY - 1) {
        if lat_t[j] > polar_cap_lat || lat_t[j] < -polar_cap_lat {
            continue;
        }
        for i in 0..NX {
            let idx = j * NX + i;
            let etopo_ocean = wet_frac[idx] >= 0.50 || (wet_frac[idx] >= 0.35 && wet_depth_mean[idx] > 40.0);
            let oisst_ok = match &oisst_wet {
                Some(om) => om[idx] != 0,
                None => true,
            };
            wet[idx] = etopo_ocean && oisst_ok;
        }
    }

    // Keep narrow straits open where ETOPO has wet sub-cells:
    // Bering Strait (~65.7N, 191.0E = 169W), Gibraltar (~35.9N, 354.5E = 5.5W)
    // Only open if ETOPO has any wet subcells there.
    let open_if_wet = |wet: &mut [bool], lat_deg: f64, lon_deg: f64, half_w: usize| {
        let jc = ((lat_deg + 90.0) / dlat_deg).floor() as usize;
        let ic = (lon_deg / dlon_deg).floor() as usize % NX;
        for dj in 0..=(2 * half_w) {
            let j = (jc + dj).saturating_sub(half_w).min(NY - 2).max(1);
            for di in 0..=(2 * half_w) {
                let i = (ic + NX + di - half_w) % NX;
                let idx = j * NX + i;
                if wet_frac[idx] > 0.15 {
                    wet[idx] = true;
                }
            }
        }
    };
    open_if_wet(&mut wet, 65.875, 191.125, 1); // Bering Strait

    // Connected-ocean BFS flood-fill starting from Central Pacific (0N, 180E) to remove landlocked lakes (Caspian, Great Lakes, etc.)
    let seed_j = ((0.0 + 90.0) / dlat_deg) as usize;
    let seed_i = (180.0 / dlon_deg) as usize;
    assert!(wet[seed_j * NX + seed_i], "Central Pacific seed must be wet!");
    let mut visited = vec![false; NY * NX];
    let mut q = VecDeque::new();
    visited[seed_j * NX + seed_i] = true;
    q.push_back((seed_j, seed_i));
    while let Some((j, i)) = q.pop_front() {
        let im = if i == 0 { NX - 1 } else { i - 1 };
        let ip = if i + 1 == NX { 0 } else { i + 1 };
        let nbs = [
            (j, im),
            (j, ip),
            (j.saturating_sub(1), i),
            ((j + 1).min(NY - 1), i),
        ];
        for &(nj, ni) in &nbs {
            let nidx = nj * NX + ni;
            if wet[nidx] && !visited[nidx] {
                visited[nidx] = true;
                q.push_back((nj, ni));
            }
        }
    }
    // Join back the seas the grid cuts off where ETOPO joins them below sea level (the
    // Mediterranean behind Gibraltar, the Black Sea behind the Bosporus, the Red Sea at 1 degree)
    let mut h_floor = vec![0.0f64; NY * NX];
    let mut in_joined = vec![false; NY * NX];
    let etopo_ref = &etopo;
    let source = move |fj: usize, fi: usize| -> f64 {
        let er = ETOPO_NY - 1 - fj;
        let ec = (fi + ETOPO_NX / 2) % ETOPO_NX;
        -(etopo_ref[er * ETOPO_NX + ec] as f64)
    };
    // the surveyed straits the source gets wrong, burnt into its depths
    let straits = if straits_file.is_empty() { Vec::new() } else { read_straits(&straits_file) };
    let overrides = burn_straits(&straits, &source, ETOPO_NY, ETOPO_NX);
    let depth = |fj: usize, fi: usize| -> f64 {
        match overrides.get(&(fj * ETOPO_NX + fi)) { Some(&d) => d, None => source(fj, fi) }
    };
    let j_lo = (0..NY).find(|&j| lat_t[j] >= -polar_cap_lat).unwrap_or(1).max(1);
    let j_hi = (0..NY).rev().find(|&j| lat_t[j] <= polar_cap_lat).unwrap_or(NY - 2).min(NY - 2);
    let area_row: Vec<f64> = (0..NY).map(|j| area_t[j * NX]).collect();
    let margin = ((3.0 / dlat_deg).ceil() as usize).max(2);
    let joined = {
        let wdm = &wet_depth_mean;
        let depth_of_cell = move |c: usize| -> f64 { wdm[c] };
        join_seas(&depth, &depth_of_cell, SUB, NY, NX, &mut wet, &mut visited, &mut h_floor, &mut in_joined, seed_j * NX + seed_i,
                  min_sea_km2, margin, j_lo, j_hi, &lat_t, &area_row)
    };
    for s in &joined {
        eprintln!("[bathy-proc] joined a sea of {} cells ({:.0} km2) at {:.2}N {:.2}E through a sill of {:.0} m at {:.3}N {:.3}E ({} cells opened)",
                  s.cells, s.area_km2, s.lat, s.lon, s.sill_m, s.sill_lat, s.sill_lon, s.opened_cells);
    }
    let lakes_removed: usize = wet.iter().zip(visited.iter()).filter(|(&w, &v)| w && !v).count();
    wet = visited;

    // Remove dead-end 1-cell coastal spikes (only 1 wet neighbor) for clean C-grid momentum stencils
    for _pass in 0..2 {
        let prev = wet.clone();
        for j in 1..(NY - 1) {
            for i in 0..NX {
                let idx = j * NX + i;
                if !prev[idx] { continue; }
                let im = if i == 0 { NX - 1 } else { i - 1 };
                let ip = if i + 1 == NX { 0 } else { i + 1 };
                let cnt = (prev[j * NX + im] as u8)
                    + (prev[j * NX + ip] as u8)
                    + (prev[(j - 1) * NX + i] as u8)
                    + (prev[(j + 1) * NX + i] as u8);
                if cnt <= 1 {
                    wet[idx] = false;
                }
            }
        }
    }

    // Build C-grid masks
    let mut mask_t = vec![0.0f64; NY * NX];
    let mut mask_u = vec![0.0f64; NY * NX];
    let mut mask_v = vec![0.0f64; NY * NX];
    for idx in 0..(NY * NX) {
        if wet[idx] { mask_t[idx] = 1.0; }
    }
    for j in 0..NY {
        for i in 0..NX {
            let ip = if i + 1 == NX { 0 } else { i + 1 };
            mask_u[j * NX + i] = mask_t[j * NX + i] * mask_t[j * NX + ip];
            if j + 1 < NY {
                mask_v[j * NX + i] = mask_t[j * NX + i] * mask_t[(j + 1) * NX + i];
            }
        }
    }

    // Raw & conditioned bathymetry H(j,i)
    let mut h_raw = vec![0.0f64; NY * NX];
    let mut h_cond = vec![0.0f64; NY * NX];
    for idx in 0..(NY * NX) {
        if wet[idx] {
            let d = wet_depth_mean[idx].max(h_floor[idx]).clamp(h_min, h_max);
            h_raw[idx] = d;
            h_cond[idx] = d;
        }
    }

    // the enclosed basins the source also encloses (the Sulu Sea, the Sea of Japan, ...): the cell
    // means of a ridge or an island chain can be much deeper than its real sill (the Sulu Sea's
    // 282 m sill is 687 m in the 1 degree cell means), joining water the real ocean keeps apart
    let basins = if keep_sills == "joined" { Vec::new() } else {
        // a basin of under 50,000 km2 (one 1 degree cell is 12,000) holds no water mass of its own
        // at the grid's resolution; keeping its sill only bends the slopes around it
        source_enclosed_basins(&depth, SUB, &h_raw, &wet, &in_joined, NY, NX, seed_j * NX + seed_i, 50_000.0,
                               margin, j_lo, j_hi, &area_row)
    };
    let mut in_basin = vec![false; NY * NX];
    for (c, s60, cells) in &basins {
        for &x in cells { in_basin[x] = true; }
        eprintln!("[bathy-proc] enclosed basin of {} cells, deepest {:.0} m at {:.2}N {:.2}E, source sill {:.0} m",
                  cells.len(), h_raw[*c], lat_t[c / NX], lon_t[c % NX], s60);
    }
    // the joined seas' sills on the grid no deeper than the source's. An enclosed basin keeps its
    // sill at the grid's own cell means (the smoothing below does not deepen it) but is not set
    // to the source's: at 1 degree the Sulu Sea's 453 m source sill held in one cell shoals the
    // Sulu and Celebes Seas to a few hundred metres to meet rx0
    let held_seas: Vec<(usize, f64)> = joined.iter().filter(|s| wet[s.deepest_cell]).map(|s| (s.deepest_cell, s.sill_m)).collect();
    let sill_cells_set = hold_joined_sills(&mut h_raw, &wet, NY, NX, seed_j * NX + seed_i, &held_seas, h_min);
    if sill_cells_set > 0 { eprintln!("[bathy-proc] {} strait cells set to their sea's source sill", sill_cells_set); }
    // Beckmann-Haidvogel rx0 <= rx0_max slope conditioning (only cells exceeding rx0_max move),
    // keeping the sills of the joined seas and of the basins the source encloses (`source`, the
    // default). `all` keeps every enclosed basin's sill on the grid's own cell means: at 1 degree
    // that holds island-arc ridges shallow and the trenches beside them shoal by thousands of
    // metres (Aleutian trench 4,538 -> 652 m) to meet rx0. `joined` keeps the joined seas' only.
    let keep: Vec<bool> = match keep_sills.as_str() {
        "joined" => in_joined.clone(),
        "source" => (0..NY * NX).map(|c| in_joined[c] || in_basin[c]).collect(),
        "all" => vec![true; NY * NX],
        other => { eprintln!("gpuwm-ocean-bathy: --keep-sills source, joined or all, got {}", other); std::process::exit(2); }
    };
    let rx0_shelf = rx0_shelf.max(rx0_max);   // the shelf allowance never tightens the limit
    let (deep_m, rx0_deep) = deep_limit(SUB, rx0_max);
    let deep_m = deep_given.unwrap_or(deep_m);
    let rx0_deep = rx0_deep_given.unwrap_or(rx0_deep).min(rx0_max);   // nor does the deep one loosen it
    let lims = Limits { rx0: rx0_max, shelf_m, rx0_shelf, deep_m, rx0_deep };
    // grid program 10: a shallow sea behind its only connection keeps its own depth (`shallow_sea_steps`). Its
    // only connection is found among the faces the grid opens (a face with water joining its two cells, or on a
    // surveyed strait's path; `strait_faces` closes the rest below, and whether a face has joined water does not
    // depend on the depths): at 1 degree the Sea of Azov touches Black Sea cells across Crimea and Taman too, by
    // faces the grid then closes, leaving Kerch its only face.
    let (open_u0, open_v0) = {
        let (pu, pv) = passage_faces(&joined, NY, NX);
        let (fu, fv, _, _, _, _) = strait_faces(&depth, SUB, NY, NX, &h_raw, &mask_u, &mask_v, &pu, &pv, &level_edges(NZ), None);
        let mut ou: Vec<bool> = (0..NY * NX).map(|c| mask_u[c] > 0.5 && fu[c] > 0.0).collect();
        let mut ov: Vec<bool> = (0..NY * NX).map(|c| mask_v[c] > 0.5 && fv[c] > 0.0).collect();
        for s in &straits {
            let cells: Vec<usize> = strait_cells(s, 60.0 / SUB as f64, NY, NX).iter().map(|&(j, i)| j * NX + i).collect();
            for w in cells.windows(2) {
                let (a, b) = (w[0], w[1]);
                if !(wet[a] && wet[b]) { continue; }
                let (ja, ia, jb, ib) = (a / NX, a % NX, b / NX, b % NX);
                if ja == jb { ou[if (ia + 1) % NX == ib { a } else { b }] = true; } else { ov[if ja + 1 == jb { a } else { b }] = true; }
            }
        }
        (ou, ov)
    };
    let (steps, step_list) = shallow_sea_steps(&wet, &open_u0, &open_v0, &area_t, &h_raw, NY, NX, seed_j * NX + seed_i, &lims);
    eprintln!("[bathy-proc] slope limit not held across {} faces round {} shallow seas", steps.count(), step_list.len());
    for &(p, c, a, mean) in &step_list {
        eprintln!("[bathy-proc] shallow sea behind its only connection: {:.2}N {:.2}E ({:.0} m) to {:.2}N {:.2}E ({:.0} m), \
                   {:.0} km2 of mean depth {:.1} m keeps its depth", lat_t[p / NX], lon_t[p % NX], h_raw[p],
                  lat_t[c / NX], lon_t[c % NX], h_raw[c], a / 1e6, mean);
    }
    let sm = smooth_keeping_sills_with(&h_raw, &wet, &keep, NY, NX, seed_j * NX + seed_i, &lims,
                                       h_min, h_max, &steps);
    h_cond = sm.h;
    let rx0_iters = sm.iters;
    let max_rx0_final = sm.rx0;
    let (sill_rounds, sill_pinned, n_enclosed, sill_gain) = (sm.rounds, sm.pinned, sm.enclosed, sm.worst_sill_gain_m);
    let sill_gain_at = if sm.worst_sill_at == usize::MAX { (0.0, 0.0) } else {
        (lat_t[sm.worst_sill_at / NX], lon_t[sm.worst_sill_at % NX]) };

    let z_frac = level_edges(NZ);

    // the open share of each face's width at sub-grid straits, and of a narrowed face's on each level
    // (a face with no water joining its cells stays open only on a joined sea's passage, to its sill)
    let (passage_u, passage_v) = passage_faces(&joined, NY, NX);
    let (mut face_u, mut face_v, mut kf_u, mut kf_v, mut lev_u, mut lev_v) =
        strait_faces(&depth, SUB, NY, NX, &h_cond, &mask_u, &mask_v, &passage_u, &passage_v, &z_frac, None);
    for (k, p, f) in [('u', &passage_u, &face_u), ('v', &passage_v, &face_v)] {
        for c in 0..(NY * NX) {
            if p[c] > 0.0 && f[c] < 1.0 {
                eprintln!("[bathy-proc] passage {}-face at {:.2}N {:.2}E (sill {:.0} m) share {:.4}", k, lat_t[c / NX], lon_t[c % NX], p[c], f[c]);
            }
        }
    }
    // the table's straits: the faces their paths cross where the grid sees a constriction (a share
    // under 1, or a closed face) take the surveyed cross-section, width x sill (at most the face's)
    let mut table_faces: Vec<(String, char, usize, f64)> = Vec::new();
    for s in &straits {
        let cells: Vec<usize> = strait_cells(s, 60.0 / SUB as f64, NY, NX).iter().map(|&(j, i)| j * NX + i).collect();
        for w in cells.windows(2) {
            let (a, b) = (w[0], w[1]);
            if !(wet[a] && wet[b]) { continue; }
            let (ja, ia, jb, ib) = (a / NX, a % NX, b / NX, b % NX);
            let (kind, c) = if ja == jb { ('u', if (ia + 1) % NX == ib { a } else { b }) } else { ('v', if ja + 1 == jb { a } else { b }) };
            let (n, len) = if kind == 'u' { ((c / NX) * NX + (c % NX + 1) % NX, dy_t[c / NX]) } else { (c + NX, dx_v[c / NX]) };
            let hf = 0.5 * (h_cond[c] + h_cond[n]);
            let cur = if kind == 'u' { face_u[c] } else { face_v[c] };
            let closed = if kind == 'u' { mask_u[c] < 0.5 } else { mask_v[c] < 0.5 };
            if cur < 1.0 || closed {
                // a channel of the surveyed width down to the sill (at most the face's depth): open at
                // width / face length on the levels above the sill, closed below it
                let lev = level_shares(&[s.sill_m.min(hf)], len / s.width_m.min(len), hf, &z_frac);
                let f = (0..NZ).map(|k| (z_frac[k + 1] - z_frac[k]) * lev[k]).sum::<f64>();
                // the strait's length share of the face (its path, at most the face's length) over its depth
                let normal = if kind == 'u' { dx_t[c / NX] } else { 0.5 * (dy_t[c / NX] + dy_t[(c / NX + 1).min(NY - 1)]) };
                let kf = (path_length_m(s) / normal).min(1.0) / s.sill_m.min(hf);
                if kind == 'u' { face_u[c] = f; mask_u[c] = 1.0; kf_u[c] = kf; lev_u.insert(c, lev); }
                else { face_v[c] = f; mask_v[c] = 1.0; kf_v[c] = kf; lev_v.insert(c, lev); }
                table_faces.push((s.name.clone(), kind, c, f));
            }
        }
    }
    for (nm, k, c, f) in &table_faces {
        eprintln!("[bathy-proc] strait table: {} {}-face at {:.2}N {:.2}E share {:.4}", nm, k, lat_t[c / NX], lon_t[c % NX], f);
    }
    // a face with no water across it (an isthmus narrower than a cell) is closed: left open with
    // no width, its velocity would feel the sea-level difference across it with nothing to even
    // it out, and grow without bound (at 1 degree, 18 m/s and a 28 m sea-level hole off the
    // Antarctic Peninsula by day 3)
    let mut faces_closed = 0usize;
    for c in 0..(NY * NX) {
        if mask_u[c] > 0.5 && face_u[c] == 0.0 { mask_u[c] = 0.0; faces_closed += 1; lev_u.remove(&c); }
        if mask_v[c] > 0.5 && face_v[c] == 0.0 { mask_v[c] = 0.0; faces_closed += 1; lev_v.remove(&c); }
    }
    // a strait's only passages (each the only open face between two waters of at least STRAIT_SEA_M2) left
    // open across their width over a sill take their joined water's width level by level (`strait_faces`,
    // the sill rule): at 0.25 degree Gibraltar's face over the Camarinal Sill
    let sill_faces = {
        let open_u: Vec<bool> = (0..NY * NX).map(|c| mask_u[c] > 0.5).collect();
        let open_v: Vec<bool> = (0..NY * NX).map(|c| mask_v[c] > 0.5).collect();
        let (bu, bv) = strait_bridges(&wet, &open_u, &open_v, &area_t, NY, NX, STRAIT_SEA_M2);
        let table: Vec<(char, usize)> = table_faces.iter().map(|t| (t.1, t.2)).collect();
        let cand_u: Vec<bool> = (0..NY * NX).map(|c| bu[c] && face_u[c] >= 1.0 && !table.contains(&('u', c))).collect();
        let cand_v: Vec<bool> = (0..NY * NX).map(|c| bv[c] && face_v[c] >= 1.0 && !table.contains(&('v', c))).collect();
        let n_bridges = bu.iter().chain(bv.iter()).filter(|&&b| b).count();
        let mut list: Vec<(char, usize, f64)> = Vec::new();
        if cand_u.iter().chain(cand_v.iter()).any(|&b| b) {
            let (fu2, fv2, ku2, kv2, lu2, lv2) = strait_faces(&depth, SUB, NY, NX, &h_cond, &mask_u, &mask_v, &passage_u,
                                                              &passage_v, &z_frac, Some((&cand_u, &cand_v)));
            for c in 0..(NY * NX) {
                if cand_u[c] && fu2[c] < 1.0 && fu2[c] > 0.0 {
                    face_u[c] = fu2[c]; kf_u[c] = ku2[c]; lev_u.insert(c, lu2[&c].clone()); list.push(('u', c, fu2[c]));
                }
                if cand_v[c] && fv2[c] < 1.0 && fv2[c] > 0.0 {
                    face_v[c] = fv2[c]; kf_v[c] = kv2[c]; lev_v.insert(c, lv2[&c].clone()); list.push(('v', c, fv2[c]));
                }
            }
        }
        eprintln!("[bathy-proc] {} strait bridge faces, {} over a sill", n_bridges, list.len());
        for (k, c, f) in &list {
            eprintln!("[bathy-proc] sill face {} at {:.3}N {:.3}E share {:.4}", k, lat_t[c / NX], lon_t[c % NX], f);
        }
        list.len()
    };
    // grid program 10: a step face (a shallow sea's only connection, kept off the slope limit) is open level by
    // level only as deep as its shallower column, so the deep side's water below the sea's floor neither
    // flows into it nor drives its current; a face the straits above already narrowed keeps their section
    let mut basin_steps = 0usize;
    for c in 0..(NY * NX) {
        for (kind, is_step) in [('u', steps.u[c]), ('v', steps.v[c])] {
            if !is_step { continue; }
            let (nb, open, share) = if kind == 'u' { ((c / NX) * NX + (c % NX + 1) % NX, mask_u[c] > 0.5, face_u[c]) }
                                    else { (c + NX, mask_v[c] > 0.5, face_v[c]) };
            if !open || share < 1.0 || !(wet[c] && wet[nb]) { continue; }
            let hf = 0.5 * (h_cond[c] + h_cond[nb]);
            let lev = level_shares(&[h_cond[c].min(h_cond[nb])], 1.0, hf, &z_frac);
            let f = (0..NZ).map(|k| (z_frac[k + 1] - z_frac[k]) * lev[k]).sum::<f64>();
            if kind == 'u' { face_u[c] = f; lev_u.insert(c, lev); } else { face_v[c] = f; lev_v.insert(c, lev); }
            basin_steps += 1;
            eprintln!("[bathy-proc] step face {} at {:.2}N {:.2}E: {:.0} m to {:.0} m, open to {:.0} m (share {:.4})", kind,
                      lat_t[c / NX], lon_t[c % NX], h_cond[c], h_cond[nb], h_cond[c].min(h_cond[nb]), f);
        }
    }
    // the wet cells no open face joins to the ocean are land (their faces closed)
    let cut_off = cut_off_cells(&wet, &mask_u, &mask_v, NY, NX, seed_j * NX + seed_i);
    for &c in &cut_off {
        eprintln!("[bathy-proc] cut off: no open face joins {:.2}N {:.2}E (H {:.0} m) to the ocean; removed",
                  lat_t[c / NX], lon_t[c % NX], h_cond[c]);
        let (j, i) = (c / NX, c % NX);
        let w = j * NX + if i == 0 { NX - 1 } else { i - 1 };
        wet[c] = false; mask_t[c] = 0.0; h_cond[c] = 0.0;
        for f in [c, w] { if mask_u[f] > 0.5 { mask_u[f] = 0.0; faces_closed += 1; } face_u[f] = 1.0; lev_u.remove(&f); }
        let mut vf = vec![c];
        if j > 0 { vf.push(c - NX); }
        for f in vf { if mask_v[f] > 0.5 { mask_v[f] = 0.0; faces_closed += 1; } face_v[f] = 1.0; lev_v.remove(&f); }
    }
    let narrowed: Vec<(usize, char, f64)> = face_u.iter().enumerate().filter(|(_, &f)| f < 1.0).map(|(c, &f)| (c, 'u', f))
        .chain(face_v.iter().enumerate().filter(|(_, &f)| f < 1.0).map(|(c, &f)| (c, 'v', f))).collect();
    let face_width_cut: f64 = narrowed.iter().map(|&(c, k, f)| (1.0 - f) * if k == 'u' { dy_t[c / NX] } else { dx_v[c / NX] }).sum();

    // the levels' thicknesses as fractions of the depth, and at a 4,000 m reference depth
    let mut dz_frac = vec![0.0f64; NZ];
    let mut z_edges_ref = vec![0.0f64; NZ + 1];
    let mut z_center_ref = vec![0.0f64; NZ];
    let mut dz_ref = vec![0.0f64; NZ];
    for k in 0..NZ {
        dz_frac[k] = z_frac[k + 1] - z_frac[k];
        z_edges_ref[k] = z_frac[k] * 4000.0;
        z_edges_ref[k + 1] = z_frac[k + 1] * 4000.0;
        dz_ref[k] = dz_frac[k] * 4000.0;
        z_center_ref[k] = 0.5 * (z_edges_ref[k] + z_edges_ref[k + 1]);
    }

    // Strait & ocean volume diagnostics
    let check_strait = |lat0: f64, lat1: f64, lon0: f64, lon1: f64| -> (usize, f64) {
        let mut n = 0usize;
        let mut hmax_s = 0.0f64;
        for j in 0..NY {
            if lat_t[j] < lat0 || lat_t[j] > lat1 { continue; }
            for i in 0..NX {
                if lon_t[i] < lon0 || lon_t[i] > lon1 { continue; }
                let idx = j * NX + i;
                if wet[idx] {
                    n += 1;
                    if h_cond[idx] > hmax_s { hmax_s = h_cond[idx]; }
                }
            }
        }
        (n, hmax_s)
    };
    let drake = check_strait(-63.0, -55.0, 290.0, 296.0);
    let bering = check_strait(65.0, 66.5, 190.0, 192.0);
    let itf = check_strait(-9.0, 1.0, 115.0, 128.0);
    let gibraltar = check_strait(35.5, 36.5, 353.5, 355.5);

    let mut wet_cells = 0usize;
    let mut total_ocean_area = 0.0f64;
    let mut total_ocean_vol = 0.0f64;
    let mut h_min_obs = f64::INFINITY;
    let mut h_max_obs = 0.0f64;
    let mut rms_cond_diff = 0.0f64;
    for idx in 0..(NY * NX) {
        if wet[idx] {
            wet_cells += 1;
            total_ocean_area += area_t[idx];
            total_ocean_vol += area_t[idx] * h_cond[idx];
            if h_cond[idx] < h_min_obs { h_min_obs = h_cond[idx]; }
            if h_cond[idx] > h_max_obs { h_max_obs = h_cond[idx]; }
            let d = h_cond[idx] - h_raw[idx];
            rms_cond_diff += d * d;
        }
    }
    rms_cond_diff = (rms_cond_diff / (wet_cells as f64)).sqrt();

    // Write compact binary grid format ("RGRD" and the grid program's number, 4 digits)
    {
        let mut w = BufWriter::new(File::create(&out_bin).expect("create out_bin"));
        w.write_all(format!("RGRD{:04}", GRID_PROGRAM).as_bytes()).unwrap();
        w.write_all(&(NY as u32).to_le_bytes()).unwrap();
        w.write_all(&(NX as u32).to_le_bytes()).unwrap();
        w.write_all(&(NZ as u32).to_le_bytes()).unwrap();
        write_f64_slice(&mut w, &lat_t);
        write_f64_slice(&mut w, &lon_t);
        write_f64_slice(&mut w, &lat_edges);
        write_f64_slice(&mut w, &lon_edges);
        write_f64_slice(&mut w, &dx_t);
        write_f64_slice(&mut w, &dy_t);
        write_f64_slice(&mut w, &dx_v);
        write_f64_slice(&mut w, &f_cor);
        write_f64_slice(&mut w, &area_t);
        write_f64_slice(&mut w, &mask_t);
        write_f64_slice(&mut w, &mask_u);
        write_f64_slice(&mut w, &mask_v);
        write_f64_slice(&mut w, &h_cond);
        write_f64_slice(&mut w, &h_raw);
        write_f64_slice(&mut w, &elev_mean);
        write_f64_slice(&mut w, &dz_frac);
        write_f64_slice(&mut w, &dz_ref);
        write_f64_slice(&mut w, &z_center_ref);
        write_f64_slice(&mut w, &z_edges_ref);
        // the open share of each face's width (an optional block; readers without it take 1)
        w.write_all(b"FACE0001").unwrap();
        write_f64_slice(&mut w, &face_u);
        write_f64_slice(&mut w, &face_v);
        // a narrowed face's strait: its share of the face's length over its section's mean depth (1/m)
        w.write_all(b"FDEP0001").unwrap();
        write_f64_slice(&mut w, &kf_u);
        write_f64_slice(&mut w, &kf_v);
        // a narrowed face's open share on each level: the u faces' and v faces' counts, their cell
        // indices (j * nx + i), then NZ shares per face (readers without it take the face's share
        // on every level)
        w.write_all(b"FLEV0001").unwrap();
        for m in [&lev_u, &lev_v] { w.write_all(&(m.len() as u32).to_le_bytes()).unwrap(); }
        for m in [&lev_u, &lev_v] { for &c in m.keys() { w.write_all(&(c as u32).to_le_bytes()).unwrap(); } }
        for m in [&lev_u, &lev_v] { for l in m.values() { write_f64_slice(&mut w, l); } }
        w.flush().unwrap();
    }

    let elapsed = t0.elapsed().as_secs_f64();
    let report = format!(
        "{{\n  \"grid_program\": {},\n  \"ny\": {}, \"nx\": {}, \"nz\": {},\n  \"build_sec\": {:.3},\n  \"wet_cells\": {}, \"wet_pct\": {:.3}, \"lakes_removed\": {}, \"cut_off_removed\": {}, \"shallow_seas_kept\": {}, \"basin_steps\": {},\n  \"ocean_area_1e14_m2\": {:.4}, \"ocean_vol_1e18_m3\": {:.4},\n  \"H_min_m\": {:.2}, \"H_max_m\": {:.2}, \"mean_depth_m\": {:.2},\n  \"rx0_iters\": {}, \"rx0_final\": {:.4}, \"rx0_max\": {:.4}, \"shelf_depth_m\": {:.1}, \"rx0_shelf\": {:.4}, \"deep_depth_m\": {:.1}, \"rx0_deep\": {:.4}, \"rms_slope_cond_m\": {:.2},\n  \"dz_top_at_4000m_m\": {:.3}, \"dz_bot_at_4000m_m\": {:.2}, \"dz_frac_sum\": {:.16},\n  \"sills\": {{\"kept\": \"{}\", \"enclosed_cells\": {}, \"held_cells\": {}, \"rounds\": {}, \"largest_deepening_m\": {:.1}, \"at\": [{:.2}, {:.2}]}},\n  \"seas_joined\": [{}],\n  \"strait_faces\": {{\"narrowed\": {}, \"with_level_shares\": {}, \"closed\": {}, \"sill_faces\": {}, \"width_removed_km\": {:.0}, \"faces\": [{}]}},\n  \"straits\": {{\n    \"drake_passage\": {{\"wet_cells\": {}, \"max_depth_m\": {:.1}}},\n    \"bering_strait\": {{\"wet_cells\": {}, \"max_depth_m\": {:.1}}},\n    \"indonesian_throughflow\": {{\"wet_cells\": {}, \"max_depth_m\": {:.1}}},\n    \"gibraltar\": {{\"wet_cells\": {}, \"max_depth_m\": {:.1}}}\n  }}\n}}\n",
        GRID_PROGRAM, NY, NX, NZ, elapsed,
        wet_cells, 100.0 * (wet_cells as f64) / ((NY * NX) as f64), lakes_removed, cut_off.len(), step_list.len(), basin_steps,
        total_ocean_area * 1e-14, total_ocean_vol * 1e-18,
        h_min_obs, h_max_obs, total_ocean_vol / total_ocean_area,
        rx0_iters, max_rx0_final, rx0_max, shelf_m, rx0_shelf, if deep_m.is_finite() { deep_m } else { -1.0 }, rx0_deep, rms_cond_diff,
        dz_ref[0], dz_ref[NZ - 1], dz_frac.iter().sum::<f64>(),
        keep_sills, n_enclosed, sill_pinned, sill_rounds, sill_gain, sill_gain_at.0, sill_gain_at.1,
        joined.iter().map(|s| format!("{{\"cells\": {}, \"area_km2\": {:.0}, \"lat\": {:.2}, \"lon\": {:.2}, \"sill_m\": {:.1}, \"sill_lat\": {:.3}, \"sill_lon\": {:.3}, \"opened_cells\": {}}}",
            s.cells, s.area_km2, s.lat, s.lon, s.sill_m, s.sill_lat, s.sill_lon, s.opened_cells)).collect::<Vec<_>>().join(", "),
        narrowed.len(), lev_u.len() + lev_v.len(), faces_closed, sill_faces, face_width_cut * 1e-3,
        narrowed.iter().map(|&(c, k, f)| format!("[\"{}\", {:.3}, {:.3}, {:.4}]", k, lat_t[c / NX], lon_t[c % NX], f)).collect::<Vec<_>>().join(", "),
        drake.0, drake.1, bering.0, bering.1, itf.0, itf.1, gibraltar.0, gibraltar.1,
    );
    if !out_json.is_empty() {
        let mut f = File::create(&out_json).expect("create out_json");
        f.write_all(report.as_bytes()).unwrap();
    }
    print!("{}", report);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deep ocean (west), a deep basin (east) and between them a ridge with one narrow notch.
    fn basin_grid(ny: usize, nx: usize) -> (Vec<f64>, Vec<bool>) {
        let mut h = vec![4000.0f64; ny * nx];
        let wet: Vec<bool> = (0..ny * nx).map(|c| { let j = c / nx; j >= 1 && j + 1 < ny }).collect();
        for j in 0..ny {
            let ridge = nx / 2;
            h[j * nx + ridge] = 150.0;
            h[j * nx + ridge - 1] = 150.0;
            if j == ny / 2 { h[j * nx + ridge] = 300.0; h[j * nx + ridge - 1] = 300.0; }
        }
        // the basin's floor is deep; the ridge is two cells thick, the notch 300 m
        (h, wet)
    }

    /// Deep water (columns 0-6, 1,000 m), a one-cell strait (row 2, column 7, 10 m) and behind it a shallow
    /// sea (columns 8-10, 10 m); rows 0 and 4, column 11 and the rest of column 7 are land.
    fn shallow_sea_grid() -> (usize, usize, Vec<f64>, Vec<bool>) {
        let (ny, nx) = (5usize, 12usize);
        let mut h = vec![0.0f64; ny * nx];
        let mut wet = vec![false; ny * nx];
        for j in 1..4 {
            for i in 0..7 { h[j * nx + i] = 1000.0; wet[j * nx + i] = true; }
            for i in 8..11 { h[j * nx + i] = 10.0; wet[j * nx + i] = true; }
        }
        h[2 * nx + 7] = 10.0;
        wet[2 * nx + 7] = true;
        (ny, nx, h, wet)
    }

    #[test]
    fn a_shallow_sea_behind_its_only_connection_keeps_its_depth() {
        let (ny, nx, h, wet) = shallow_sea_grid();
        let open_u: Vec<bool> = (0..ny * nx).map(|c| wet[c] && wet[(c / nx) * nx + (c % nx + 1) % nx]).collect();
        let open_v: Vec<bool> = (0..ny * nx).map(|c| c + nx < ny * nx && wet[c] && wet[c + nx]).collect();
        let area = vec![1.0e9f64; ny * nx];
        let shelf = Limits { rx0: 0.20, shelf_m: SHELF_M, rx0_shelf: RX0_SHELF, deep_m: f64::INFINITY, rx0_deep: 0.20 };
        let seed = 2 * nx;
        let sea: Vec<usize> = (1..4).flat_map(|j| (8..11).map(move |i| j * nx + i)).chain([2 * nx + 7]).collect();
        // grid program 9: the smoothing climbs from the deep water up into the whole sea
        let s9 = smooth_keeping_sills(&h, &wet, &vec![true; ny * nx], ny, nx, seed, &shelf, 10.0, 5500.0);
        let deepest9 = sea.iter().map(|&c| s9.h[c]).fold(0.0f64, f64::max);
        assert!(deepest9 > 100.0, "program 9 left the sea at {} m", deepest9);
        // grid program 10: the one face into the sea is a step face and the sea keeps its 10 m
        let (steps, list) = shallow_sea_steps(&wet, &open_u, &open_v, &area, &h, ny, nx, seed, &shelf);
        assert_eq!(steps.count(), 1);
        assert!(steps.u[2 * nx + 6], "the step is the face from the deep water into the strait");
        assert_eq!(list[0].1, 2 * nx + 7);
        assert!((list[0].3 - 10.0).abs() < 1e-9);
        let s10 = smooth_keeping_sills_with(&h, &wet, &vec![true; ny * nx], ny, nx, seed, &shelf, 10.0, 5500.0, &steps);
        for &c in &sea { assert!((s10.h[c] - 10.0).abs() < 1e-9, "cell {} at {} m", c, s10.h[c]); }
        for j in 1..4 { for i in 0..7 { assert!((s10.h[j * nx + i] - 1000.0).abs() < 1e-9); } }
        // the Sea of Azov's case: the sea also touches deep cells across faces the grid closes (land between them
        // at 60 s). Only the open faces find its connection, and the closed ones do not pull it down either.
        let (mut h2, mut wet2) = (h.clone(), wet.clone());
        for j in [1usize, 3] { h2[j * nx + 7] = 1000.0; wet2[j * nx + 7] = true; }
        let mut ou2: Vec<bool> = (0..ny * nx).map(|c| wet2[c] && wet2[(c / nx) * nx + (c % nx + 1) % nx]).collect();
        let mut ov2: Vec<bool> = (0..ny * nx).map(|c| c + nx < ny * nx && wet2[c] && wet2[c + nx]).collect();
        for j in [1usize, 3] { ou2[j * nx + 7] = false; }        // (j, 7) to (j, 8): closed
        ov2[nx + 7] = false; ov2[2 * nx + 7] = false;           // (1, 7) to (2, 7) and (2, 7) to (3, 7): closed
        let s9b = smooth_keeping_sills(&h2, &wet2, &vec![true; ny * nx], ny, nx, seed, &shelf, 10.0, 5500.0);
        assert!(sea.iter().map(|&c| s9b.h[c]).fold(0.0f64, f64::max) > 100.0);
        let (st2, l2) = shallow_sea_steps(&wet2, &ou2, &ov2, &area, &h2, ny, nx, seed, &shelf);
        assert_eq!(l2.len(), 1);
        assert_eq!(st2.count(), 5, "the connection and the four closed faces round the sea");
        let s10b = smooth_keeping_sills_with(&h2, &wet2, &vec![true; ny * nx], ny, nx, seed, &shelf, 10.0, 5500.0, &st2);
        for &c in &sea { assert!((s10b.h[c] - 10.0).abs() < 1e-9, "cell {} at {} m", c, s10b.h[c]); }
        // a deep basin behind its only connection is not a shallow sea: no step, the program-9 smoothing
        let deep: Vec<f64> = h.iter().enumerate().map(|(c, &x)| if (c % nx) >= 8 { if wet[c] { 900.0 } else { 0.0 } } else { x }).collect();
        let (none, _) = shallow_sea_steps(&wet, &open_u, &open_v, &area, &deep, ny, nx, seed, &shelf);
        assert_eq!(none.count(), 0);
        // nor is a sea whose connection does not break the slope limit
        let gentle: Vec<f64> = h.iter().map(|&x| if x == 1000.0 { 12.0 } else { x }).collect();
        let (none, _) = shallow_sea_steps(&wet, &open_u, &open_v, &area, &gentle, ny, nx, seed, &shelf);
        assert_eq!(none.count(), 0);
    }

    #[test]
    fn smoothing_keeps_an_enclosed_basins_sill() {
        let (ny, nx) = (16usize, 40usize);
        let (h, wet) = basin_grid(ny, nx);
        // the ocean side is joined to the seed through the west; the ridge splits west from east
        // except through the periodic edge, so close that
        let mut wet = wet;
        for j in 0..ny { wet[j * nx] = false; }
        let seed = (ny / 2) * nx + 5;
        let (s_raw, _) = spill_depths(&h, &wet, ny, nx, seed);
        let basin = (ny / 2) * nx + 30;
        assert!((s_raw[basin] - 300.0).abs() < 1e-9, "raw sill {}", s_raw[basin]);
        // plain smoothing deepens the sill well beyond 300 m (the defect)
        let open = vec![f64::INFINITY; ny * nx];
        let (hp, _, _) = smooth_rx0(&h, &wet, &open, ny, nx, &Limits::one(0.20), 100.0, 5500.0);
        let (sp, _) = spill_depths(&hp, &wet, ny, nx, seed);
        assert!(sp[basin] > sill_allowance(300.0), "plain smoothing sill {}", sp[basin]);
        // the sill-keeping smoothing meets rx0 and keeps the sill
        let sm = smooth_keeping_sills(&h, &wet, &vec![true; ny * nx], ny, nx, seed, &Limits::one(0.20), 100.0, 5500.0);
        let (ss, _) = spill_depths(&sm.h, &wet, ny, nx, seed);
        assert!(ss[basin] <= sill_allowance(300.0), "kept sill {}", ss[basin]);
        assert!(sm.rx0 <= 0.20 * 1.02, "rx0 {}", sm.rx0);
        assert!(sm.pinned > 0);
    }

    #[test]
    fn a_sea_behind_a_strait_narrower_than_a_cell_is_joined_at_its_sill() {
        // grid 12 x 16 cells of 4 x 4 fine cells; ocean x < 7, land x 7..9, sea x >= 9;
        // a one-fine-cell channel 280 m deep (sill 250 m in its middle) crosses the land
        let (ny, nx, sub) = (12usize, 16usize, 4usize);
        let fdepth = move |fj: usize, fi: usize| -> f64 {
            let x = fi / sub;
            if !(1..ny - 1).contains(&(fj / sub)) { return -10.0; }
            if x == 15 { -50.0 } else if x < 7 { 3000.0 } else if x >= 9 { 2000.0 } else if fj == 6 * sub + 1 {
                if fi == 8 * sub { 250.0 } else { 280.0 }
            } else { -50.0 }
        };
        let mut wet = vec![false; ny * nx];
        for j in 1..ny - 1 { for i in 0..nx { wet[j * nx + i] = !(7..9).contains(&i) && i != 15; } }
        let seed = 6 * nx + 3;
        let mut open = vec![false; ny * nx];
        for j in 1..ny - 1 { for i in 0..7 { open[j * nx + i] = true; } }
        let mut floor = vec![0.0f64; ny * nx];
        let lat_t: Vec<f64> = (0..ny).map(|j| -90.0 + 15.0 * (j as f64 + 0.5)).collect();
        let area_row = vec![1e12f64; ny];
        let joined = join_seas(&fdepth, &|_c: usize| 1000.0, sub, ny, nx, &mut wet, &mut open, &mut floor, &mut vec![false; ny * nx], seed, 1.0, 3, 1, ny - 2,
                               &lat_t, &area_row);
        assert_eq!(joined.len(), 1);
        assert!((joined[0].sill_m - 250.0).abs() < 1e-9, "sill {}", joined[0].sill_m);
        assert_eq!(joined[0].opened_cells, 2);
        assert!(open[6 * nx + 12], "the sea is joined");
        assert!(wet[6 * nx + 7] && wet[6 * nx + 8]);
        assert!(floor[6 * nx + 7] >= 250.0 && floor[6 * nx + 8] >= 250.0);
        // the model's own sill is the source's
        let h: Vec<f64> = (0..ny * nx).map(|c| {
            let i = c % nx;
            if !wet[c] { 0.0 } else if (7..9).contains(&i) { floor[c] } else if i < 7 { 3000.0 } else { 2000.0 }
        }).collect();
        let (s, _) = spill_depths(&h, &wet, ny, nx, seed);
        assert!((s[6 * nx + 12] - 250.0).abs() < 1e-9, "model sill {}", s[6 * nx + 12]);
    }

    #[test]
    fn a_basin_the_source_encloses_is_found_and_its_sill_kept() {
        // grid: ocean x < 7 (3000 m), a ridge x 7..9 whose cell means are 1,500 m, a basin x >= 9
        // (2,000 m); the source: the ridge is land but for one channel row 250 m deep
        let (ny, nx, sub) = (12usize, 16usize, 4usize);
        let fdepth = move |fj: usize, fi: usize| -> f64 {
            let x = fi / sub;
            if !(1..ny - 1).contains(&(fj / sub)) || x == 15 { return -10.0; }
            if x < 7 { 3000.0 } else if x >= 9 { 2000.0 } else if fj == 6 * sub + 1 { 250.0 } else { -50.0 }
        };
        let wet: Vec<bool> = (0..ny * nx).map(|c| (1..ny - 1).contains(&(c / nx)) && c % nx != 15).collect();
        let mut h: Vec<f64> = (0..ny * nx).map(|c| {
            let i = c % nx;
            if !wet[c] { 0.0 } else if i < 7 { 3000.0 } else if i < 9 { 1500.0 } else { 2000.0 }
        }).collect();
        let seed = 6 * nx + 3;
        let none = vec![false; ny * nx];
        let b = source_enclosed_basins(&fdepth, sub, &h, &wet, &none, ny, nx, seed, 1.0, 3, 1, ny - 2, &vec![1e12f64; ny]);
        assert_eq!(b.len(), 1);
        assert!((b[0].1 - 250.0).abs() < 1e-9, "source sill {}", b[0].1);
        // the smoothing keeps the grid's sill (1,500 m) for the basin's cells
        let mut keep = vec![false; ny * nx];
        for &c in &b[0].2 { keep[c] = true; }
        let sm = smooth_keeping_sills(&h, &wet, &keep, ny, nx, seed, &Limits::one(0.20), 100.0, 5500.0);
        let (s, _) = spill_depths(&sm.h, &wet, ny, nx, seed);
        assert!(s[b[0].0] <= sill_allowance(1500.0), "grid sill {}", s[b[0].0]);
        h[0] += 0.0;
    }

    #[test]
    fn a_basin_is_kept_when_the_grids_sill_is_shallower_than_the_sources() {
        // the same, but the ridge's cell means (200 m) are shallower than the source's channel
        // (250 m): both enclose the basin, so it is kept (the Sulu Sea at 0.25 degree: grid 260 m,
        // source 282-453 m; dropped before, and the smoothing deepened its sill to 512 m)
        let (ny, nx, sub) = (12usize, 16usize, 4usize);
        let fdepth = move |fj: usize, fi: usize| -> f64 {
            let x = fi / sub;
            if !(1..ny - 1).contains(&(fj / sub)) || x == 15 { return -10.0; }
            if x < 7 { 3000.0 } else if x >= 9 { 2000.0 } else if fj == 6 * sub + 1 { 250.0 } else { -50.0 }
        };
        let wet: Vec<bool> = (0..ny * nx).map(|c| (1..ny - 1).contains(&(c / nx)) && c % nx != 15).collect();
        let h: Vec<f64> = (0..ny * nx).map(|c| {
            let i = c % nx;
            if !wet[c] { 0.0 } else if i < 7 { 3000.0 } else if i < 9 { 200.0 } else { 2000.0 }
        }).collect();
        let seed = 6 * nx + 3;
        let none = vec![false; ny * nx];
        let b = source_enclosed_basins(&fdepth, sub, &h, &wet, &none, ny, nx, seed, 1.0, 3, 1, ny - 2, &vec![1e12f64; ny]);
        assert_eq!(b.len(), 1);
        let mut keep = vec![false; ny * nx];
        for &c in &b[0].2 { keep[c] = true; }
        let sm = smooth_keeping_sills(&h, &wet, &keep, ny, nx, seed, &Limits::one(0.10), 100.0, 5500.0);
        let (s, _) = spill_depths(&sm.h, &wet, ny, nx, seed);
        assert!(s[b[0].0] <= sill_allowance(200.0), "grid sill {}", s[b[0].0]);
    }

    #[test]
    fn the_slope_limit_is_by_resolution_off_the_shelves_and_the_shelf_limit_on_them() {
        // grid program 8: off the shelves 0.10 at 0.25 degree, 0.20 at 1 and 0.5; on them 0.35 at every one
        assert_eq!(rx0_off_shelf(15), 0.10);
        assert_eq!(rx0_off_shelf(30), 0.20);
        assert_eq!(rx0_off_shelf(60), 0.20);
        // a shelf (columns 0-4, 50 and 93 m: rx0 0.30) and a deep slope (columns 6-10, 2,000 and 3,000 m:
        // rx0 0.20), apart (columns 5 and 11 and rows 0 and 4 are land)
        let (ny, nx) = (5usize, 12usize);
        let col = [50.0, 50.0, 93.0, 93.0, 50.0, 0.0, 2000.0, 2000.0, 3000.0, 3000.0, 2000.0, 0.0];
        let wet: Vec<bool> = (0..ny * nx).map(|c| (1..ny - 1).contains(&(c / nx)) && col[c % nx] > 0.0).collect();
        let h: Vec<f64> = (0..ny * nx).map(|c| if wet[c] { col[c % nx] } else { 0.0 }).collect();
        let open = vec![f64::INFINITY; ny * nx];
        let rx = |d: &[f64], a: usize, b: usize| (d[a] - d[b]).abs() / (d[a] + d[b]);
        let (hs, _, r) = smooth_rx0(&h, &wet, &open, ny, nx, &Limits { rx0: rx0_off_shelf(15), shelf_m: SHELF_M, rx0_shelf: RX0_SHELF, deep_m: f64::INFINITY, rx0_deep: 0.10 }, 10.0, 5500.0);
        assert!(r <= 0.10 * 1.02, "{}", r);
        for j in 1..ny - 1 {
            // the shelf keeps its depths (its pairs are under the shelf limit) ...
            for i in 0..5 { assert_eq!(hs[j * nx + i], col[i], "shelf cell {} {}", j, i); }
            // ... and the deep slope meets 0.10
            for i in 6..10 { assert!(rx(&hs, j * nx + i, j * nx + i + 1) <= 0.10 * 1.02 + 1e-12, "{} {}", j, i); }
        }
        // one limit everywhere (no shelf) smooths the shelf too
        let (h1, _, _) = smooth_rx0(&h, &wet, &open, ny, nx, &Limits::one(0.10), 10.0, 5500.0);
        assert!(rx(&h1, nx + 1, nx + 2) <= 0.10 * 1.02 + 1e-12 && h1[nx + 2] < 93.0, "{:?}", &h1[nx..nx + 5]);
    }

    #[test]
    fn a_held_shelf_cell_spreads_the_shelf_limit() {
        // a sill held at 100 m beside 3,000 m water: its neighbour may be 2.08 times as deep (rx0 0.35, the
        // pair's shallower column is on the shelf), not 1.5 times (grid program 7 spread 0.20 from every held
        // cell: at 1 degree a Japan Sea sill held near 130 m took the open Pacific beside it to 974 m)
        let (ny, nx) = (3usize, 8usize);
        let wet: Vec<bool> = (0..ny * nx).map(|c| c / nx == 1 && c % nx != 7).collect();
        let h: Vec<f64> = (0..ny * nx).map(|c| if !wet[c] { 0.0 } else if c % nx == 0 { 100.0 } else { 3000.0 }).collect();
        let mut cap = vec![f64::INFINITY; ny * nx];
        cap[nx] = 100.0;
        let shelf = Limits { rx0: 0.20, shelf_m: SHELF_M, rx0_shelf: RX0_SHELF, deep_m: f64::INFINITY, rx0_deep: 0.20 };
        let (hs, _, _) = smooth_rx0(&h, &wet, &cap, ny, nx, &shelf, 10.0, 5500.0);
        assert!(hs[nx] <= 100.0 && (hs[nx + 1] - 100.0 * 1.35 / 0.65).abs() < 1.0, "{:?}", &hs[nx..nx + 7]);
        assert!((hs[nx + 2] - 100.0 * 1.35 / 0.65 * 1.2 / 0.8).abs() < 1.0, "{:?}", &hs[nx..nx + 7]);
        let (h1, _, _) = smooth_rx0(&h, &wet, &cap, ny, nx, &Limits::one(0.20), 10.0, 5500.0);
        assert!((h1[nx + 1] - 150.0).abs() < 1.0, "{:?}", &h1[nx..nx + 7]);
        // a deep-water limit (a pair whose shallower column is at least deep_m deep) applies from that depth
        let deep = Limits { deep_m: 1000.0, rx0_deep: 0.10, ..shelf };
        assert_eq!((deep.of(150.0), deep.of(500.0), deep.of(1000.0)), (0.35, 0.20, 0.10));
    }

    #[test]
    fn a_wet_pocket_no_open_face_joins_to_the_ocean_is_found() {
        // one row of five wet cells and a land column; the face between cells 2 and 3 is closed (no water
        // across it), so cells 3 and 4 are joined to each other but not to the seed
        let (ny, nx) = (3usize, 6usize);
        let wet: Vec<bool> = (0..ny * nx).map(|c| c / nx == 1 && c % nx != 5).collect();
        let mut mu: Vec<f64> = (0..ny * nx).map(|c| if wet[c] && wet[(c / nx) * nx + (c % nx + 1) % nx] { 1.0 } else { 0.0 }).collect();
        let mv = vec![0.0f64; ny * nx];
        assert!(cut_off_cells(&wet, &mu, &mv, ny, nx, nx).is_empty());
        mu[nx + 2] = 0.0;
        assert_eq!(cut_off_cells(&wet, &mu, &mv, ny, nx, nx), vec![nx + 3, nx + 4]);
    }

    #[test]
    fn a_strait_bridge_is_the_only_passage_between_two_seas() {
        // two seas of 3 x 3 cells (rows 0-2, columns 0-2 and 4-6) joined by one channel cell (1, 3), with a
        // one-cell bay (3, 0) north of the first sea; no face across the date line
        let (ny, nx) = (4usize, 7usize);
        let wet: Vec<bool> = (0..ny * nx).map(|c| (c / nx < 3 && c % nx != 3) || c == nx + 3 || c == 3 * nx).collect();
        let open_u: Vec<bool> = (0..ny * nx).map(|c| c % nx != nx - 1 && wet[c] && wet[c + 1]).collect();
        let open_v: Vec<bool> = (0..ny * nx).map(|c| c / nx + 1 < ny && wet[c] && wet[c + nx]).collect();
        let area = vec![1.0f64; ny * nx];
        let (bu, bv) = strait_bridges(&wet, &open_u, &open_v, &area, ny, nx, 5.0);
        let us: Vec<usize> = (0..ny * nx).filter(|&c| bu[c]).collect();
        assert_eq!(us, vec![nx + 2, nx + 3]);                 // into and out of the channel
        assert!(!bv.iter().any(|&b| b));                       // the bay's face: one cell on its side
        assert!(!bu[0] && !bu[nx]);                            // inside a sea water goes round
        let (_, bv1) = strait_bridges(&wet, &open_u, &open_v, &area, ny, nx, 1.0);
        let vs: Vec<usize> = (0..ny * nx).filter(|&c| bv1[c]).collect();
        assert_eq!(vs, vec![2 * nx]);                          // the bay counts once a cell is a sea
    }

    #[test]
    fn a_strait_passage_open_across_its_width_over_a_sill_is_closed_below_it() {
        // two 8 x 8 cells 1,000 m deep joined east-west across a ridge 400 m deep in the two 60 s columns at
        // their shared edge: every column between the centres is wet, so the face is open across its width,
        // but no water deeper than 400 m joins the cells. As a strait's only passage it takes its joined
        // water's width level by level: open over the top 400 m, closed below
        let (ny, nx, sub) = (3usize, 4usize, 8usize);
        let fdepth = move |fj: usize, fi: usize| -> f64 {
            if fj / sub != 1 { return -10.0; }
            if fi == 15 || fi == 16 { 400.0 } else { 1000.0 }
        };
        let h = vec![1000.0f64; ny * nx];
        let mut mu = vec![0.0f64; ny * nx];
        mu[nx + 1] = 1.0;
        let mv = vec![0.0f64; ny * nx];
        let none = vec![0.0f64; ny * nx];
        let zf: Vec<f64> = (0..=10).map(|k| k as f64 / 10.0).collect();
        // not a strait's passage (or the rule not asked): open across its width at the cells' depth, as before
        let (fu0, _, _, _, lu0, _) = strait_faces(&fdepth, sub, ny, nx, &h, &mu, &mv, &none, &none, &zf, None);
        assert_eq!(fu0[nx + 1], 1.0);
        assert!(lu0.is_empty());
        let only_u: Vec<bool> = (0..ny * nx).map(|c| c == nx + 1).collect();
        let only_v = vec![false; ny * nx];
        let (fu, _, ku, _, lu, _) = strait_faces(&fdepth, sub, ny, nx, &h, &mu, &mv, &none, &none, &zf,
                                                 Some((&only_u, &only_v)));
        assert!((fu[nx + 1] - 0.4).abs() < 1e-12, "{}", fu[nx + 1]);
        let l = &lu[&(nx + 1)];
        for (k, s) in l.iter().enumerate() {
            assert!((s - if k < 4 { 1.0 } else { 0.0 }).abs() < 1e-15, "level {} share {}", k, s);
        }
        assert!(ku[nx + 1] > 0.0);
        // a face whose water deeper than the shallower column joins its cells is no sill: left open
        let flat = move |fj: usize, _fi: usize| -> f64 { if fj / sub != 1 { -10.0 } else { 1000.0 } };
        let h2 = vec![900.0f64; ny * nx];
        let (fu2, _, _, _, lu2, _) = strait_faces(&flat, sub, ny, nx, &h2, &mu, &mv, &none, &none, &zf,
                                                  Some((&only_u, &only_v)));
        assert_eq!(fu2[nx + 1], 1.0);
        assert!(lu2.is_empty());
    }

    #[test]
    fn a_strait_narrower_than_its_face_gets_its_cross_section() {
        // two 8 x 8 cells joined east-west; between their centres the water narrows to three rows
        // 600 m deep (of 8), elsewhere it fills the band at 1,000 m
        let (ny, nx, sub) = (3usize, 4usize, 8usize);
        let fdepth = move |fj: usize, fi: usize| -> f64 {
            if fj / sub != 1 { return -10.0; }
            if fi == 15 || fi == 16 { if (2..5).contains(&(fj % sub)) { 600.0 } else { -5.0 } } else { 1000.0 }
        };
        let h = vec![1000.0f64; ny * nx];
        let mut mu = vec![0.0f64; ny * nx];
        mu[nx + 1] = 1.0;                                  // the face between (1, 1) and (1, 2)
        mu[nx] = 1.0;                                      // an open face: (1, 0) and (1, 1)
        let mv = vec![0.0f64; ny * nx];
        let none = vec![0.0f64; ny * nx];
        let zf: Vec<f64> = (0..=10).map(|k| k as f64 / 10.0).collect();   // ten 100 m levels
        let (fu, _, ku, _, lu, _) = strait_faces(&fdepth, sub, ny, nx, &h, &mu, &mv, &none, &none, &zf, None);
        // the strait is two of the eight columns, 600 m deep: kf = (2 / 8) / 600
        assert!((ku[nx + 1] - 0.25 / 600.0).abs() < 1e-15, "{}", ku[nx + 1]);
        assert!((fu[nx + 1] - 0.225).abs() < 1e-12, "{}", fu[nx + 1]);   // 600 m x 3 rows / (1,000 m x 8 rows)
        assert_eq!(fu[nx], 1.0);
        // level by level: 3 of 8 rows open down to 600 m, nothing below the sill; the depth mean
        // is the face's share; an open face has no entry
        let l = &lu[&(nx + 1)];
        for (k, s) in l.iter().enumerate() {
            assert!((s - if k < 6 { 0.375 } else { 0.0 }).abs() < 1e-15, "level {} share {}", k, s);
        }
        assert!((l.iter().map(|s| 0.1 * s).sum::<f64>() - fu[nx + 1]).abs() < 1e-15);
        assert!(!lu.contains_key(&nx));
        // a level the sill cuts takes the part of its thickness above the sill: a V-shaped section
        let v = level_shares(&[50.0, 150.0, 250.0, 0.0], 4.0, 300.0, &[0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0]);
        let want = [(50.0 + 100.0 + 100.0) / 400.0, (50.0 + 100.0) / 400.0, 50.0 / 400.0];
        for k in 0..3 { assert!((v[k] - want[k]).abs() < 1e-15, "{:?}", v); }
        // an isthmus: the narrow columns dry, no water joining the two cells: closed
        let isthmus = move |fj: usize, fi: usize| -> f64 {
            if fj / sub != 1 { return -10.0; }
            if fi == 15 || fi == 16 { -5.0 } else { 1000.0 }
        };
        let (fu2, _, _, _, _, _) = strait_faces(&isthmus, sub, ny, nx, &h, &mu, &mv, &none, &none, &zf, None);
        assert_eq!(fu2[nx + 1], 0.0);
        // a lake on the isthmus (water, but joined to neither cell's sea) leaves it closed
        let lake = move |fj: usize, fi: usize| -> f64 {
            if fj / sub != 1 { return -10.0; }
            if fi == 14 || fi == 17 { -5.0 } else if fi == 15 || fi == 16 { 20.0 } else { 1000.0 }
        };
        let (fu3, _, _, _, _, _) = strait_faces(&lake, sub, ny, nx, &h, &mu, &mv, &none, &none, &zf, None);
        assert_eq!(fu3[nx + 1], 0.0);
    }

    #[test]
    fn a_face_with_no_water_joining_its_cells_is_open_only_on_a_passage_and_only_to_its_sill() {
        // the 36.5 N Gibraltar face at 1 degree in small: ocean water fills the west cell and runs
        // along the coast into the east cell (rows 6-7, columns 8-10) but stops before the east
        // centre; the east cell's own sea water (columns 13-15) is not joined to it inside the two
        // cells. Water touches both cells, but none joins one cell's water to the other's
        let (ny, nx, sub) = (3usize, 4usize, 8usize);
        let coast = move |fj: usize, fi: usize| -> f64 {
            if fj / sub != 1 { return -10.0; }
            let r = fj % sub;
            if fi < 8 { 400.0 } else if fi < 11 { if r >= 6 { 100.0 } else { -5.0 } }
            else if fi < 13 { -5.0 } else { 600.0 }
        };
        let h = vec![400.0f64; ny * nx];
        let mut mu = vec![0.0f64; ny * nx];
        mu[nx] = 1.0;                                      // the face between (1, 0) and (1, 1)
        let mv = vec![0.0f64; ny * nx];
        let zf: Vec<f64> = (0..=10).map(|k| k as f64 / 10.0).collect();
        let none = vec![0.0f64; ny * nx];
        // the face only touches a joined sea's cell: closed (grid program 7 kept it open, one
        // fine cell at the full 400 m)
        let (f0, _, _, _, l0, _) = strait_faces(&coast, sub, ny, nx, &h, &mu, &mv, &none, &none, &zf, None);
        assert_eq!(f0[nx], 0.0);
        assert!(!l0.contains_key(&nx));
        // a joined sea's passage crosses the face: one fine cell, open down to the 250 m sill only
        let mut pu = vec![0.0f64; ny * nx];
        pu[nx] = 250.0;
        let (f1, _, k1, _, l1, _) = strait_faces(&coast, sub, ny, nx, &h, &mu, &mv, &pu, &none, &zf, None);
        let l = &l1[&nx];
        for (k, s) in l.iter().enumerate() {
            let want = if k < 6 { 0.125 } else if k == 6 { 0.125 * 0.25 } else { 0.0 };
            assert!((s - want).abs() < 1e-15, "level {} share {}", k, s);
        }
        assert!((f1[nx] - 0.125 * 250.0 / 400.0).abs() < 1e-15, "{}", f1[nx]);
        assert!((k1[nx] - 0.125 / 250.0).abs() < 1e-15, "{}", k1[nx]);
        // the passage's faces from its path: consecutive cells, east-west across the date line too
        let j = Joined { cells: 1, area_km2: 1.0, lat: 0.0, lon: 0.0, sill_m: 250.0, sill_lat: 0.0, sill_lon: 0.0,
                         opened_cells: 0, deepest_cell: 0, path: vec![nx + 3, nx, 2 * nx] };
        let (pu2, pv2) = passage_faces(&[j], ny, nx);
        assert_eq!(pu2[nx + 3], 250.0);                     // (1, 3) -> (1, 0) through the periodic edge
        assert_eq!(pv2[nx], 250.0);                         // (1, 0) -> (2, 0)
        assert_eq!(pu2.iter().filter(|&&x| x > 0.0).count() + pv2.iter().filter(|&&x| x > 0.0).count(), 2);
    }

    #[test]
    fn a_strait_whose_sill_is_not_its_narrows_is_open_to_the_sill_at_the_narrows_width() {
        // a wide shallow sill (6 of 8 rows, 300 m) and, beside it, deep narrows (2 of 8 rows,
        // 1,000 m). The water on each level passes both: 2 rows wide down to 300 m, nothing below.
        // The narrowest column alone (the sill's, by area) gives 6 rows to 300 m
        let (ny, nx, sub) = (3usize, 4usize, 8usize);
        let fdepth = move |fj: usize, fi: usize| -> f64 {
            if fj / sub != 1 { return -10.0; }
            let r = fj % sub;
            if fi == 15 { if (1..7).contains(&r) { 300.0 } else { -5.0 } }
            else if fi == 16 { if (3..5).contains(&r) { 1000.0 } else { -5.0 } } else { 1000.0 }
        };
        let h = vec![1000.0f64; ny * nx];
        let mut mu = vec![0.0f64; ny * nx];
        mu[nx + 1] = 1.0;
        let mv = vec![0.0f64; ny * nx];
        let zf: Vec<f64> = (0..=10).map(|k| k as f64 / 10.0).collect();
        let (fu, _, _, _, lu, _) = strait_faces(&fdepth, sub, ny, nx, &h, &mu, &mv, &vec![0.0f64; ny * nx], &vec![0.0f64; ny * nx], &zf, None);
        let l = &lu[&(nx + 1)];
        for (k, s) in l.iter().enumerate() {
            assert!((s - if k < 3 { 0.25 } else { 0.0 }).abs() < 1e-15, "level {} share {}", k, s);
        }
        assert!((fu[nx + 1] - 0.075).abs() < 1e-15, "{}", fu[nx + 1]);
    }

    #[test]
    fn a_level_is_closed_below_the_deepest_water_that_joins_the_two_cells() {
        // every column holds water to 800 m, but the deep rows of the two narrow columns lie apart
        // (rows 1-2 in one, 5-6 in the other); only the 200 m water of row 3 joins them: the sill
        // is 200 m, as a 60 s priority flood finds it (Gibraltar's Camarinal Sill)
        let (ny, nx, sub) = (3usize, 4usize, 8usize);
        let fdepth = move |fj: usize, fi: usize| -> f64 {
            if fj / sub != 1 { return -10.0; }
            let r = fj % sub;
            match (fi, r) {
                (15, 1..=2) | (16, 5..=6) => 800.0,
                (15, 3) | (16, 3) => 200.0,
                (15, _) | (16, _) => -5.0,
                _ => 1000.0,
            }
        };
        let h = vec![1000.0f64; ny * nx];
        let mut mu = vec![0.0f64; ny * nx];
        mu[nx + 1] = 1.0;
        let mv = vec![0.0f64; ny * nx];
        let zf: Vec<f64> = (0..=10).map(|k| k as f64 / 10.0).collect();
        let (fu, _, ku, _, lu, _) = strait_faces(&fdepth, sub, ny, nx, &h, &mu, &mv, &vec![0.0f64; ny * nx], &vec![0.0f64; ny * nx], &zf, None);
        let l = &lu[&(nx + 1)];
        for (k, s) in l.iter().enumerate() {
            assert!((s - if k < 2 { 0.375 } else { 0.0 }).abs() < 1e-15, "level {} share {}", k, s);
        }
        assert!((fu[nx + 1] - 0.075).abs() < 1e-15, "{}", fu[nx + 1]);
        // the friction at the joined section's own depth, 200 m (its area over its surface width),
        // over the two narrow columns of eight: kf = (2 / 8) / 200
        assert!((ku[nx + 1] - 0.25 / 200.0).abs() < 1e-15, "{}", ku[nx + 1]);
    }

    #[test]
    fn a_joined_section_is_open_at_least_ten_metres_deep() {
        // the two cells join only through three rows of 0.5 m water: kept as 10 m of the same area
        let (ny, nx, sub) = (3usize, 4usize, 8usize);
        let fdepth = move |fj: usize, fi: usize| -> f64 {
            if fj / sub != 1 { return -10.0; }
            if fi == 15 || fi == 16 { if (2..5).contains(&(fj % sub)) { 0.5 } else { -5.0 } } else { 1000.0 }
        };
        let h = vec![1000.0f64; ny * nx];
        let mut mu = vec![0.0f64; ny * nx];
        mu[nx + 1] = 1.0;
        let mv = vec![0.0f64; ny * nx];
        // a 1 m top level, then ten of about 100 m (the real levels are thin at the top too)
        let zf: Vec<f64> = std::iter::once(0.0).chain((0..=10).map(|k| 0.001 + 0.0999 * k as f64)).collect();
        let (fu, _, ku, _, lu, _) = strait_faces(&fdepth, sub, ny, nx, &h, &mu, &mv, &vec![0.0f64; ny * nx], &vec![0.0f64; ny * nx], &zf, None);
        let l = &lu[&(nx + 1)];
        let f = 3.0 * 0.5 / (8.0 * 1000.0);
        assert!((fu[nx + 1] - f).abs() < 1e-15, "{}", fu[nx + 1]);
        // 10 m of the same area: the whole 1 m top level and 9 m of the next
        let w = f * 1000.0 / 10.0;
        assert!((l[0] - w).abs() < 1e-14 && (l[1] - w * 9.0 / 99.9).abs() < 1e-14, "{:?}", l);
        assert!(l[2..].iter().all(|&s| s == 0.0), "{:?}", l);
        assert!((ku[nx + 1] - 0.25 / 10.0).abs() < 1e-15, "{}", ku[nx + 1]);
        // water joining only above the first depth sampled keeps the face open
        let skin = move |fj: usize, fi: usize| -> f64 {
            if fj / sub != 1 { return -10.0; }
            if fi == 15 || fi == 16 { if (2..5).contains(&(fj % sub)) { 0.0001 } else { -5.0 } } else { 1000.0 }
        };
        let (fu2, _, _, _, lu2, _) = strait_faces(&skin, sub, ny, nx, &h, &mu, &mv, &vec![0.0f64; ny * nx], &vec![0.0f64; ny * nx], &zf, None);
        assert!(fu2[nx + 1] > 0.0, "{}", fu2[nx + 1]);
        // and its levels carry that share (the model takes the face's share from its levels: an open
        // face whose levels were all 0 divided by zero and both 0.5 and 0.25 degree runs went
        // non-finite on their first step)
        let s: f64 = (0..zf.len() - 1).map(|k| (zf[k + 1] - zf[k]) * lu2[&(nx + 1)][k]).sum();
        assert!((s - fu2[nx + 1]).abs() < 1e-12 * fu2[nx + 1], "{} {}", s, fu2[nx + 1]);
    }

    #[test]
    fn a_face_on_the_depth_floor_is_open_over_its_whole_depth() {
        // two 10 m cells joined only through three rows of 0.05 m water: open over the face's whole 10 m at
        // the same area (not over the top few centimetres)
        let (ny, nx, sub) = (3usize, 4usize, 8usize);
        let fdepth = move |fj: usize, fi: usize| -> f64 {
            if fj / sub != 1 { return -10.0; }
            if fi == 15 || fi == 16 { if (2..5).contains(&(fj % sub)) { 0.05 } else { -5.0 } } else { 10.0 }
        };
        let h = vec![10.0f64; ny * nx];
        let mut mu = vec![0.0f64; ny * nx];
        mu[nx + 1] = 1.0;
        let mv = vec![0.0f64; ny * nx];
        let zf: Vec<f64> = std::iter::once(0.0).chain((0..=10).map(|k| 0.001 + 0.0999 * k as f64)).collect();
        let none = vec![0.0f64; ny * nx];
        let (fu, _, _, _, lu, _) = strait_faces(&fdepth, sub, ny, nx, &h, &mu, &mv, &none, &none, &zf, None);
        let l = &lu[&(nx + 1)];
        let f = fu[nx + 1];
        assert!(f > 0.0 && f < 0.01, "{}", f);
        // every level open at the face's share: the section is the face's whole depth
        assert!(l.iter().all(|&s| (s - f).abs() < 1e-12), "{:?} {}", l, f);
    }

    #[test]
    fn the_strait_table_reads_and_its_path_is_4_connected() {
        let dir = std::env::temp_dir().join(format!("bathy-straits-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.tsv");
        std::fs::write(&p, "# comment
S	35	700	41.24 29.13;41.00 28.98	some paper
F	40	33000	50.85 1.30;51.30 1.70	a section	a note	faces
").unwrap();
        let t = read_straits(p.to_str().unwrap());
        assert_eq!(t.len(), 2);
        assert_eq!((t[0].sill_m, t[0].width_m, t[0].burn), (35.0, 700.0, true));
        assert!(!t[1].burn);
        // a faces row burns nothing: the 60 s source is kept along its path
        let src0 = |_fj: usize, _fi: usize| -5.0;
        assert!(burn_straits(&t[1..], &src0, 10800, 21600).is_empty());
        let t = t[..1].to_vec();
        let cells = strait_cells(&t[0], 60.0, 10800, 21600);
        for w in cells.windows(2) {
            let (a, b) = (w[0], w[1]);
            assert_eq!(a.0.abs_diff(b.0) + a.1.abs_diff(b.1), 1, "{:?} {:?}", a, b);
        }
        // a burnt channel: every path cell at least the sill deep, deeper water kept
        let src = |fj: usize, _fi: usize| if fj % 2 == 0 { -40.0 } else { 80.0 };
        let over = burn_straits(&t, &src, 10800, 21600);
        for (fj, fi) in cells { let d = over[&(fj * 21600 + fi)]; assert!(d == 35.0 || d == 80.0, "{}", d); }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn water_with_no_passage_below_sea_level_stays_cut_off() {
        let (ny, nx, sub) = (12usize, 16usize, 4usize);
        let fdepth = move |fj: usize, fi: usize| -> f64 {
            let x = fi / sub;
            if !(1..ny - 1).contains(&(fj / sub)) { return -10.0; }
            if x == 15 { -50.0 } else if x < 7 { 3000.0 } else if x >= 9 { 500.0 } else { -20.0 }
        };
        let mut wet = vec![false; ny * nx];
        for j in 1..ny - 1 { for i in 0..nx { wet[j * nx + i] = !(7..9).contains(&i) && i != 15; } }
        let mut open = vec![false; ny * nx];
        for j in 1..ny - 1 { for i in 0..7 { open[j * nx + i] = true; } }
        let mut floor = vec![0.0f64; ny * nx];
        let lat_t: Vec<f64> = (0..ny).map(|j| -90.0 + 15.0 * (j as f64 + 0.5)).collect();
        let joined = join_seas(&fdepth, &|_c: usize| 1000.0, sub, ny, nx, &mut wet, &mut open, &mut floor, &mut vec![false; ny * nx], 6 * nx + 3, 1.0, 3, 1, ny - 2,
                               &lat_t, &vec![1e12f64; ny]);
        assert!(joined.is_empty());
        assert!(!open[6 * nx + 12]);
    }
    #[test]
    fn level_fractions_sum_to_one_and_grow_with_depth() {
        let nz = 30;
        let mut z = vec![0.0f64; nz + 1];
        for k in 0..=nz {
            let s = k as f64 / nz as f64;
            z[k] = 0.036 * s + 0.964 * s.powf(2.85);
        }
        let end = z[nz];
        let dz: Vec<f64> = (0..nz).map(|k| (z[k + 1] - z[k]) / end).collect();
        assert!((dz.iter().sum::<f64>() - 1.0).abs() < 1e-14);
        for k in 1..nz {
            assert!(dz[k] > dz[k - 1]);
        }
    }

    #[test]
    fn rx0_smoothing_converges_below_0_20() {
        let ny = 6usize;
        let nx = 8usize;
        let mut h = vec![100.0f64; ny * nx];
        for j in 2..4 {
            for i in 3..5 {
                h[j * nx + i] = 4500.0;
            }
        }
        let rx0_max = 0.20f64;
        let mut max_rx0 = 1.0f64;
        for _ in 0..400 {
            let prev = h.clone();
            max_rx0 = 0.0;
            for j in 1..(ny - 1) {
                for i in 0..nx {
                    let idx = j * nx + i;
                    let h0 = prev[idx];
                    let im = if i == 0 { nx - 1 } else { i - 1 };
                    let ip = if i + 1 == nx { 0 } else { i + 1 };
                    let nbs = [j * nx + im, j * nx + ip, (j - 1) * nx + i, (j + 1) * nx + i];
                    let mut sc = 0.0;
                    let mut nc = 0.0;
                    for &nidx in &nbs {
                        let hn = prev[nidx];
                        let rx = (hn - h0).abs() / (hn + h0);
                        if rx > max_rx0 { max_rx0 = rx; }
                        if rx > rx0_max {
                            let target = if hn > h0 {
                                hn * (1.0 - rx0_max) / (1.0 + rx0_max)
                            } else {
                                hn * (1.0 + rx0_max) / (1.0 - rx0_max)
                            };
                            sc += target - h0;
                            nc += 1.0;
                        }
                    }
                    if nc > 0.0 {
                        h[idx] = (h0 + 0.35 * (sc / nc)).clamp(100.0, 5500.0);
                    }
                }
            }
            if max_rx0 <= rx0_max * 1.02 { break; }
        }
        assert!(max_rx0 <= rx0_max * 1.02, "max_rx0={}", max_rx0);
    }
}
