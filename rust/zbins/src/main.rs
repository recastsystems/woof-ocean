// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 ArWen contributors
//
// gpuwm-ocean-zbins: an RTOFS nowcast archive's hybrid layers onto fixed depth bins, summed into
// target cells (the 0.25 degree OISST cells). Reads the archive's `.a` records from standard
// input (big-endian float32, each record padded to a multiple of 4096 words, land marked with
// 2^100), in the order the `.b` file lists them (--recs: one "name k" line per record). For every
// layer and source cell, the layer's water [top, top + thickness) is shared between the bins it
// overlaps by the overlap (first-order conservative in the vertical), and summed into the cell's
// target with weight area x overlap: per bin, the water volume and the volume-weighted
// temperature, salinity and east and north velocity (layer plus barotropic velocity, turned from
// the grid's directions by --angle). Water below the last edge is not used. The same sums as the
// Python reference `gpuwm_ocean.data.rtofs.ZBins`, in one pass over the stream.
//
// Writes into --out: vol.f64 (bins x targets, m3), T.f32, S.f32, u.f32, v.f32 (volume means, NaN
// where a bin has no water), wet.u8 (source cells with a sea level), area_wet.f64 (targets).

use std::env;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};

const HUGE: f32 = 1.0e20;
const ONEM: f64 = 9806.0;

fn arg(args: &[String], name: &str) -> String {
    let i = args.iter().position(|a| a == name).unwrap_or_else(|| panic!("missing {}", name));
    args.get(i + 1).cloned().unwrap_or_else(|| panic!("{} needs a value", name))
}

fn read_bytes(path: &str) -> Vec<u8> {
    let mut v = Vec::new();
    File::open(path).unwrap_or_else(|e| panic!("open {}: {}", path, e)).read_to_end(&mut v).expect("read");
    v
}

fn le_i64(b: &[u8]) -> Vec<i64> {
    b.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect()
}

fn le_f64(b: &[u8]) -> Vec<f64> {
    b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
}

fn write_f64<W: Write>(w: &mut W, s: &[f64]) {
    let mut buf = Vec::with_capacity(s.len() * 8);
    for &v in s {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    w.write_all(&buf).expect("write");
}

fn write_f32<W: Write>(w: &mut W, s: &[f32]) {
    let mut buf = Vec::with_capacity(s.len() * 4);
    for &v in s {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    w.write_all(&buf).expect("write");
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let n: usize = arg(&args, "--n").parse().expect("--n");
    let nt: usize = arg(&args, "--targets").parse().expect("--targets");
    let idx = le_i64(&read_bytes(&arg(&args, "--idx")));
    let area = le_f64(&read_bytes(&arg(&args, "--area")));
    let angle = le_f64(&read_bytes(&arg(&args, "--angle")));
    let edges = le_f64(&read_bytes(&arg(&args, "--edges")));
    let recs: Vec<(String, i64)> = std::fs::read_to_string(arg(&args, "--recs"))
        .expect("--recs")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let mut it = l.split_whitespace();
            (it.next().unwrap().to_string(), it.next().unwrap().parse().unwrap())
        })
        .collect();
    let out = arg(&args, "--out");
    assert!(idx.len() == n && area.len() == n && angle.len() == n, "--idx, --area, --angle need --n values");
    assert!(idx.iter().all(|&t| t >= 0 && (t as usize) < nt), "a target index is out of range");
    let nb = edges.len() - 1;
    let ebot = edges[nb];
    let (cosa, sina): (Vec<f64>, Vec<f64>) = angle.iter().map(|a| (a.cos(), a.sin())).unzip();

    let npad = ((n + 4095) / 4096) * 4096;
    let mut input = BufReader::with_capacity(64 << 20, std::io::stdin().lock());
    let mut raw = vec![0u8; npad * 4];
    let mut read_record = |dst: &mut Vec<f32>| -> bool {
        match input.read_exact(&mut raw) {
            Ok(()) => {}
            Err(_) => return false,
        }
        dst.clear();
        dst.extend(raw[..n * 4].chunks_exact(4).map(|c| {
            let v = f32::from_be_bytes(c.try_into().unwrap());
            if v.abs() > HUGE { f32::NAN } else { v }
        }));
        true
    };

    let mut wet: Vec<bool> = Vec::new();
    let mut ub = vec![0f32; n];
    let mut vb = vec![0f32; n];
    let mut top = vec![0f64; n];
    let mut vol = vec![0f64; nb * nt];
    let mut acc = vec![vec![0f64; nb * nt]; 4];
    let names = ["u-vel.", "v-vel.", "thknss", "temp", "salin"];
    let mut held: Vec<Option<Vec<f32>>> = vec![None; 5];
    let mut buf = Vec::with_capacity(n);
    let mut layers = 0usize;
    for (name, k) in recs.iter() {
        if !read_record(&mut buf) {
            panic!("the archive ended before record {} {}", name, k);
        }
        if name == "srfhgt" && wet.is_empty() {
            wet = buf.iter().map(|v| v.is_finite()).collect();
        } else if name == "u_btrop" {
            ub.copy_from_slice(&buf);
        } else if name == "v_btrop" {
            vb.copy_from_slice(&buf);
        } else if *k >= 1 {
            if let Some(p) = names.iter().position(|x| x == name) {
                held[p] = Some(buf.clone());
                if held.iter().all(|h| h.is_some()) {
                    let h: Vec<Vec<f32>> = held.iter_mut().map(|x| x.take().unwrap()).collect();
                    let (u, v, thk, t, s) = (&h[0], &h[1], &h[2], &h[3], &h[4]);
                    for c in 0..n {
                        let ok = !wet.is_empty() && wet[c] && t[c].is_finite() && s[c].is_finite();
                        let th = if ok && thk[c].is_finite() { thk[c] as f64 / ONEM } else { 0.0 };
                        let t0 = top[c];
                        let b0f = t0 + th;
                        top[c] = b0f;
                        if th <= 0.0 || t0 >= ebot {
                            continue;
                        }
                        let bt = b0f.min(ebot);
                        let nz = |x: f32| if x.is_finite() { x as f64 } else { 0.0 };
                        let ut = nz(u[c]) + nz(ub[c]);
                        let vt = nz(v[c]) + nz(vb[c]);
                        let ue = ut * cosa[c] - vt * sina[c];
                        let vn = ut * sina[c] + vt * cosa[c];
                        let vals = [t[c] as f64, s[c] as f64, ue, vn];
                        // first bin holding t0 and last bin below bt (edges ascending)
                        let mut b = edges.partition_point(|&e| e <= t0).saturating_sub(1).min(nb - 1);
                        let tg = idx[c] as usize;
                        while b < nb && edges[b] < bt {
                            let ov = bt.min(edges[b + 1]) - t0.max(edges[b]);
                            if ov > 0.0 {
                                let w = area[c] * ov;
                                let o = b * nt + tg;
                                vol[o] += w;
                                for (a, x) in acc.iter_mut().zip(vals.iter()) {
                                    a[o] += w * x;
                                }
                            }
                            b += 1;
                        }
                    }
                    layers += 1;
                }
            }
        }
    }
    let mut area_wet = vec![0f64; nt];
    for c in 0..n {
        if !wet.is_empty() && wet[c] {
            area_wet[idx[c] as usize] += area[c];
        }
    }
    let p = |f: &str| format!("{}/{}", out, f);
    write_f64(&mut BufWriter::new(File::create(p("vol.f64")).expect("create")), &vol);
    for (k, name) in ["T", "S", "u", "v"].iter().enumerate() {
        let m: Vec<f32> = acc[k].iter().zip(vol.iter())
            .map(|(a, w)| if *w > 0.0 { (a / w) as f32 } else { f32::NAN }).collect();
        write_f32(&mut BufWriter::new(File::create(p(&format!("{}.f32", name))).expect("create")), &m);
    }
    let w8: Vec<u8> = wet.iter().map(|&x| x as u8).collect();
    File::create(p("wet.u8")).expect("create").write_all(&w8).expect("write");
    write_f64(&mut BufWriter::new(File::create(p("area_wet.f64")).expect("create")), &area_wet);
    println!("{{\"layers\": {}, \"cells\": {}, \"targets\": {}, \"bins\": {}}}", layers, n, nt, nb);
}
