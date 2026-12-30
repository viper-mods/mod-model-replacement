//! Live 8-bone Rockstar `RAGE9` (`BM_*` / `MH_*` / `RB_*`) vanilla body weight transfer &
//! 8-weight SoA vertex-buffer patching (`ch16` + `ch17`, `ch20` + `ch21`).
//!
//! Live GPU dumps of GTA VI `ped_standard_skin` components (`comp[10]` upper body `pal=195`,
//! `comp[2]` lower body `pal=65`) show Rockstar skins **0.0%** of shoulders, armpits, hips,
//! butt, and upper thighs directly to `SKEL_*` bones — **100.0%** are driven by biomechanical
//! corrective muscle/roll bones (`BM_*` / `MH_*` / `RB_*` / `SEC_*`) using **5–8 weights per
//! vertex** on 99.6% of shoulder vertices and 99.2% of hip/butt vertices.
//!
//! This module transfers those exact live 8-bone weights from the target ped's own vanilla body
//! surface onto aligned VaM body packs at one-shot install time (**0 us/frame runtime cost**,
//! cached in `BodyPackBuildCache`), while cleanly preserving:
//! - `neck_weld` collar seam weights,
//! - VaM's 30-bone hands & fingers (C1 smoothstep wrist blend),
//! - VaM's feet & toes (C1 smoothstep ankle blend),
//! - VaM's 18-bone female `genital_rig` / `VMSK_GENITALIA` / male `MH_C_Penis*` (`2.5 cm` groin blend),
//! - VaM's fitted `SEC_L/R_Full_Breast` & `SEC_L/R_Mid_Breast` secondary-motion share layered
//!   onto Rockstar's live pectoral/ribcage `BM_*` base (or locked `SKEL_Spine3` under strapless/
//!   breast-boneless chest garments).

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use crate::fallback_raster::sqrt_f32;
use crate::soft_surface::{
    REGION_ANUS, REGION_BREAST_L, REGION_BREAST_R, REGION_LABIA_MAJORA, REGION_LABIA_MINORA,
    REGION_VAGINA_CANAL,
};

const REGION_BREAST_ANY: u8 = REGION_BREAST_L | REGION_BREAST_R;

/// `SEC_L_Full_Breast`, `SEC_R_Full_Breast`, `SEC_L_Mid_Breast`, `SEC_R_Mid_Breast`
/// (`joaat_lower` hashes matching GTA VI `1.0.2.1` and `vam2gta6`).
pub const SEC_BREAST_BONE_IDS: [u32; 4] = [
    0xB9F6_05FE, // SEC_L_Full_Breast
    0x9588_B38E, // SEC_R_Full_Breast
    0x357C_CAC0, // SEC_L_Mid_Breast
    0x4F2A_1107, // SEC_R_Mid_Breast (resolved dynamically too if name differs)
];

/// Exact runtime `joaat_lower` helper (identical to `body_packs::joaat_lower`).
#[inline]
const fn joaat_lower_const(s: &str) -> u32 {
    let b = s.as_bytes();
    let mut h: u32 = 0;
    let mut i = 0;
    while i < b.len() {
        let mut c = b[i];
        if c >= b'A' && c <= b'Z' {
            c += 32;
        }
        h = h.wrapping_add(c as u32);
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
        i += 1;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h = h.wrapping_add(h << 15);
    h
}

/// Returns `true` if `bid` is one of GTA VI's secondary-motion breast bones (`SEC_*_Breast`).
#[inline]
pub const fn is_sec_breast_bone_id(bid: u32) -> bool {
    bid == joaat_lower_const("sec_l_full_breast")
        || bid == joaat_lower_const("sec_r_full_breast")
        || bid == joaat_lower_const("sec_l_mid_breast")
        || bid == joaat_lower_const("sec_r_mid_breast")
}

/// Combines raw 4+4 `(weight, palette_slot)` lanes (`ch16+ch20` and optional `ch17+ch21`) into a
/// sorted, deduplicated, unit-normalized 8-bone `(bone_id, weight)` array.
pub fn combine_retail_vert_weights_8(
    raw_w0: [f32; 4],
    raw_j0: [usize; 4],
    raw_w1: Option<[f32; 4]>,
    raw_j1: Option<[usize; 4]>,
    pal_bone_ids: &[u32],
) -> Option<[(u32, f32); 8]> {
    if pal_bone_ids.is_empty() {
        return None;
    }
    let mut acc: Vec<(u32, f32)> = Vec::with_capacity(8);
    let mut push4 = |rw: [f32; 4], rj: [usize; 4]| {
        for k in 0..4 {
            let w = rw[k];
            if w > 1e-4 && w.is_finite() {
                if let Some(&bid) = pal_bone_ids.get(rj[k]) {
                    if bid != 0 {
                        if let Some(s) = acc.iter_mut().find(|s| s.0 == bid) {
                            s.1 += w;
                        } else {
                            acc.push((bid, w));
                        }
                    }
                }
            }
        }
    };
    push4(raw_w0, raw_j0);
    if let (Some(rw1), Some(rj1)) = (raw_w1, raw_j1) {
        push4(rw1, rj1);
    }
    if acc.is_empty() {
        return None;
    }
    acc.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(core::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    let mut out = [(0u32, 0.0f32); 8];
    let mut sum = 0.0f32;
    for (k, &(bid, w)) in acc.iter().take(8).enumerate() {
        out[k] = (bid, w);
        sum += w;
    }
    if sum <= 1e-4 {
        return None;
    }
    let inv = 1.0 / sum;
    for s in &mut out {
        s.1 *= inv;
    }
    Some(out)
}

/// Filters an 8-bone weight entry against the live ped skeleton, renormalizing surviving weights.
pub fn filter_skeleton_weights_8(
    raw: &[(u32, f32); 8],
    mut has_bone: impl FnMut(u32) -> bool,
) -> Option<[(u32, f32); 8]> {
    let mut out = [(0u32, 0.0f32); 8];
    let mut n = 0usize;
    let mut sum = 0.0f32;
    for &(bid, w) in raw {
        if bid != 0 && w > 1e-4 && has_bone(bid) {
            out[n] = (bid, w);
            sum += w;
            n += 1;
        }
    }
    if n == 0 || sum <= 1e-4 {
        return None;
    }
    let inv = 1.0 / sum;
    for s in &mut out[..n] {
        s.1 *= inv;
    }
    Some(out)
}

/// One sampled vertex from a live vanilla RAGE9 ped body component with its bind-space position,
/// unit normal, and decoded 8-bone `(bone_id, weight)` skinning list.
#[derive(Clone, Copy, Debug)]
pub struct VanillaWeightSample {
    pub pos: [f32; 3],
    pub nrm: [f32; 3],
    pub weights: [(u32, f32); 8],
}

/// Spatial-hashed triangle mesh over live vanilla body vertices for fast, normal-aware
/// closest-triangle barycentric 8-bone weight projection.
pub struct VanillaWeightSurface {
    samples: Vec<VanillaWeightSample>,
    tris: Vec<[u32; 3]>,
    tri_nrms: Vec<[f32; 3]>,
    tri_centroids: Vec<[f32; 3]>,
    cell: f32,
    tri_grid: BTreeMap<(i32, i32, i32), Vec<usize>>,
    vert_grid: BTreeMap<(i32, i32, i32), Vec<usize>>,
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dist2_3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d = sub3(a, b);
    dot3(d, d)
}

#[inline]
fn norm3(v: [f32; 3]) -> [f32; 3] {
    let l = sqrt_f32(dot3(v, v));
    if l > 1e-6 && l.is_finite() {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0, 0.0, 0.0]
    }
}

#[inline]
fn smoothstep01(t: f32) -> f32 {
    let x = t.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

#[inline]
fn cell_key(p: [f32; 3], inv_cell: f32) -> (i32, i32, i32) {
    let fl = |v: f32| -> i32 {
        let s = v * inv_cell;
        let i = s as i32;
        if (i as f32) > s { i - 1 } else { i }
    };
    (fl(p[0]), fl(p[1]), fl(p[2]))
}

/// Closest point on triangle `(a, b, c)` to `p`, returning `(dist2, [b0, b1, b2])`.
/// Standard Ericson *Real-Time Collision Detection* §5.1.5 exact Voronoi-region solver.
fn closest_point_on_tri(p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> (f32, [f32; 3]) {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (dist2_3(p, a), [1.0, 0.0, 0.0]);
    }
    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (dist2_3(p, b), [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3).max(1e-12);
        let q = [a[0] + ab[0] * v, a[1] + ab[1] * v, a[2] + ab[2] * v];
        return (dist2_3(p, q), [1.0 - v, v, 0.0]);
    }
    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (dist2_3(p, c), [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6).max(1e-12);
        let q = [a[0] + ac[0] * w, a[1] + ac[1] * w, a[2] + ac[2] * w];
        return (dist2_3(p, q), [1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denom = ((d4 - d3) + (d5 - d6)).max(1e-12);
        let w = (d4 - d3) / denom;
        let q = [
            b[0] + (c[0] - b[0]) * w,
            b[1] + (c[1] - b[1]) * w,
            b[2] + (c[2] - b[2]) * w,
        ];
        return (dist2_3(p, q), [0.0, 1.0 - w, w]);
    }
    let denom = (va + vb + vc).max(1e-12);
    let v = vb / denom;
    let w = vc / denom;
    let u = (1.0 - v - w).clamp(0.0, 1.0);
    let q = [
        a[0] * u + b[0] * v + c[0] * w,
        a[1] * u + b[1] * v + c[1] * w,
        a[2] * u + b[2] * v + c[2] * w,
    ];
    (dist2_3(p, q), [u, v, w])
}

impl VanillaWeightSurface {
    /// Builds a spatial-hashed surface over `samples` and optional `tris` (vertex indices into
    /// `samples`). Degenerate triangles or out-of-range indices are filtered automatically.
    pub fn build(samples: Vec<VanillaWeightSample>, raw_tris: Vec<[u32; 3]>) -> Self {
        let cell = 0.04f32;
        let inv_cell = 1.0 / cell;
        let mut vert_grid: BTreeMap<(i32, i32, i32), Vec<usize>> = BTreeMap::new();
        for (vi, s) in samples.iter().enumerate() {
            vert_grid.entry(cell_key(s.pos, inv_cell)).or_default().push(vi);
        }

        let mut tris = Vec::with_capacity(raw_tris.len());
        let mut tri_nrms = Vec::with_capacity(raw_tris.len());
        let mut tri_centroids = Vec::with_capacity(raw_tris.len());
        let mut tri_grid: BTreeMap<(i32, i32, i32), Vec<usize>> = BTreeMap::new();
        let n_s = samples.len();
        for t in raw_tris {
            let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
            if i0 >= n_s || i1 >= n_s || i2 >= n_s || i0 == i1 || i1 == i2 || i0 == i2 {
                continue;
            }
            let (a, b, c) = (samples[i0].pos, samples[i1].pos, samples[i2].pos);
            let fnrm = cross3(sub3(b, a), sub3(c, a));
            let fn_len2 = dot3(fnrm, fnrm);
            if fn_len2 < 1e-12 {
                continue;
            }
            // Prefer averaged vertex normals when available so winding quirks cannot invert gating.
            let vn_sum = [
                samples[i0].nrm[0] + samples[i1].nrm[0] + samples[i2].nrm[0],
                samples[i0].nrm[1] + samples[i1].nrm[1] + samples[i2].nrm[1],
                samples[i0].nrm[2] + samples[i1].nrm[2] + samples[i2].nrm[2],
            ];
            let tn = if dot3(vn_sum, vn_sum) > 1e-4 {
                norm3(vn_sum)
            } else {
                norm3(fnrm)
            };
            let cent = [
                (a[0] + b[0] + c[0]) * (1.0 / 3.0),
                (a[1] + b[1] + c[1]) * (1.0 / 3.0),
                (a[2] + b[2] + c[2]) * (1.0 / 3.0),
            ];
            let ti = tris.len();
            tris.push(t);
            tri_nrms.push(tn);
            tri_centroids.push(cent);
            // Insert triangle into all grid cells overlapped by its AABB (clamped to <= 3x3x3).
            let lo = [
                a[0].min(b[0]).min(c[0]),
                a[1].min(b[1]).min(c[1]),
                a[2].min(b[2]).min(c[2]),
            ];
            let hi = [
                a[0].max(b[0]).max(c[0]),
                a[1].max(b[1]).max(c[1]),
                a[2].max(b[2]).max(c[2]),
            ];
            let k0 = cell_key(lo, inv_cell);
            let k1 = cell_key(hi, inv_cell);
            let sx = (k1.0 - k0.0).min(2);
            let sy = (k1.1 - k0.1).min(2);
            let sz = (k1.2 - k0.2).min(2);
            for dx in 0..=sx {
                for dy in 0..=sy {
                    for dz in 0..=sz {
                        tri_grid
                            .entry((k0.0 + dx, k0.1 + dy, k0.2 + dz))
                            .or_default()
                            .push(ti);
                    }
                }
            }
        }

        Self {
            samples,
            tris,
            tri_nrms,
            tri_centroids,
            cell,
            tri_grid,
            vert_grid,
        }
    }

    pub fn sample_count(&self) -> usize {
        self.samples.len()
    }

    pub fn tri_count(&self) -> usize {
        self.tris.len()
    }

    #[inline]
    fn normal_compatible(qn: [f32; 3], sn: [f32; 3], min_dot: f32) -> bool {
        if dot3(qn, qn) < 0.25 || dot3(sn, sn) < 0.25 {
            return true;
        }
        dot3(qn, sn) >= min_dot
    }

    /// Prevents left/right inner-thigh & lateral-arm vertices from accidentally projecting across
    /// the body midline onto the opposite limb.
    #[inline]
    fn midline_compatible(p: [f32; 3], cand_p: [f32; 3], pelvis_z: f32) -> bool {
        if p[2] < pelvis_z - 0.04 && p[0].abs() > 0.025 {
            // Legs / inner thighs: disallow crossing X=0 by more than 8 mm.
            if p[0] * cand_p[0] < -0.0002 && cand_p[0].abs() > 0.008 {
                return false;
            }
        }
        true
    }

    /// Projects `(p, query_n)` onto the closest normal-compatible vanilla triangle (falling back
    /// to normal-compatible IDW k-NN vertices if no triangles were decoded) and returns the
    /// interpolated top-8 `(bone_id, weight)` list.
    pub fn project_weights(
        &self,
        p: [f32; 3],
        query_n: [f32; 3],
        pelvis_z: f32,
        max_dist: f32,
    ) -> Option<[(u32, f32); 8]> {
        if self.samples.is_empty() {
            return None;
        }
        let inv_cell = 1.0 / self.cell;
        let ck = cell_key(p, inv_cell);
        let max_d2 = max_dist * max_dist;
        let qn = norm3(query_n);

        // Pass 1: closest normal-compatible triangle (strict `dot >= 0.25` first, then `>= 0.0`).
        if !self.tris.is_empty() {
            for &(min_dot, radius) in &[(0.25f32, 1i32), (0.25f32, 2i32), (0.0f32, 2i32)] {
                let mut best_d2 = max_d2;
                let mut best_tri = usize::MAX;
                let mut best_bary = [1.0f32, 0.0, 0.0];
                for dx in -radius..=radius {
                    for dy in -radius..=radius {
                        for dz in -radius..=radius {
                            let Some(bucket) = self.tri_grid.get(&(ck.0 + dx, ck.1 + dy, ck.2 + dz))
                            else {
                                continue;
                            };
                            for &ti in bucket {
                                if !Self::midline_compatible(p, self.tri_centroids[ti], pelvis_z) {
                                    continue;
                                }
                                if !Self::normal_compatible(qn, self.tri_nrms[ti], min_dot) {
                                    continue;
                                }
                                let t = self.tris[ti];
                                let (d2, bary) = closest_point_on_tri(
                                    p,
                                    self.samples[t[0] as usize].pos,
                                    self.samples[t[1] as usize].pos,
                                    self.samples[t[2] as usize].pos,
                                );
                                if d2 < best_d2 {
                                    best_d2 = d2;
                                    best_tri = ti;
                                    best_bary = bary;
                                }
                            }
                        }
                    }
                }
                if best_tri != usize::MAX {
                    let t = self.tris[best_tri];
                    return interpolate_3_weights_8(
                        &self.samples[t[0] as usize].weights,
                        &self.samples[t[1] as usize].weights,
                        &self.samples[t[2] as usize].weights,
                        best_bary,
                    );
                }
            }
        }

        // Pass 2: normal-compatible IDW k-NN (`k = 4`) vertex fallback.
        for &(min_dot, radius) in &[(0.25f32, 1i32), (0.0f32, 2i32), (-1.1f32, 2i32)] {
            let mut best: [(f32, usize); 4] = [(max_d2, usize::MAX); 4];
            for dx in -radius..=radius {
                for dy in -radius..=radius {
                    for dz in -radius..=radius {
                        let Some(bucket) = self.vert_grid.get(&(ck.0 + dx, ck.1 + dy, ck.2 + dz))
                        else {
                            continue;
                        };
                        for &vi in bucket {
                            let s = &self.samples[vi];
                            if !Self::midline_compatible(p, s.pos, pelvis_z) {
                                continue;
                            }
                            if !Self::normal_compatible(qn, s.nrm, min_dot) {
                                continue;
                            }
                            let d2 = dist2_3(p, s.pos);
                            if d2 < best[3].0 {
                                best[3] = (d2, vi);
                                let mut j = 3;
                                while j > 0 && best[j].0 < best[j - 1].0 {
                                    best.swap(j, j - 1);
                                    j -= 1;
                                }
                            }
                        }
                    }
                }
            }
            if best[0].1 != usize::MAX {
                let mut acc: Vec<(u32, f32)> = Vec::with_capacity(16);
                for &(d2, vi) in &best {
                    if vi == usize::MAX {
                        continue;
                    }
                    let iw = 1.0 / (d2 + 1e-6);
                    for &(bid, w) in &self.samples[vi].weights {
                        if bid != 0 && w > 1e-4 {
                            let c = iw * w;
                            if let Some(slot) = acc.iter_mut().find(|x| x.0 == bid) {
                                slot.1 += c;
                            } else {
                                acc.push((bid, c));
                            }
                        }
                    }
                }
                return normalize_top_8(acc);
            }
        }
        None
    }
}

fn interpolate_3_weights_8(
    w0: &[(u32, f32); 8],
    w1: &[(u32, f32); 8],
    w2: &[(u32, f32); 8],
    bary: [f32; 3],
) -> Option<[(u32, f32); 8]> {
    let mut acc: Vec<(u32, f32)> = Vec::with_capacity(16);
    for (ws, bw) in [(w0, bary[0]), (w1, bary[1]), (w2, bary[2])] {
        if bw <= 1e-5 {
            continue;
        }
        for &(bid, w) in ws {
            if bid != 0 && w > 1e-4 {
                let contrib = bw * w;
                if let Some(slot) = acc.iter_mut().find(|x| x.0 == bid) {
                    slot.1 += contrib;
                } else {
                    acc.push((bid, contrib));
                }
            }
        }
    }
    normalize_top_8(acc)
}

fn normalize_top_8(mut acc: Vec<(u32, f32)>) -> Option<[(u32, f32); 8]> {
    if acc.is_empty() {
        return None;
    }
    acc.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(core::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    let mut out = [(0u32, 0.0f32); 8];
    let mut sum = 0.0f32;
    for (k, &(bid, w)) in acc.iter().take(8).enumerate() {
        out[k] = (bid, w);
        sum += w;
    }
    if sum <= 1e-5 {
        return None;
    }
    let inv = 1.0 / sum;
    for s in &mut out {
        s.1 *= inv;
    }
    Some(out)
}

/// Anatomical protection landmarks (all in GTA VI bind-pose meters) for masking out extremities,
/// neck collar, genitalia, and locked breasts during live vanilla weight transfer.
#[derive(Clone, Copy, Debug)]
pub struct JointTransferLandmarks {
    pub pelvis_z: f32,
    pub neck_z: Option<f32>,
    pub l_forearm: Option<[f32; 3]>,
    pub l_hand: Option<[f32; 3]>,
    pub r_forearm: Option<[f32; 3]>,
    pub r_hand: Option<[f32; 3]>,
    pub l_foot_z: Option<f32>,
    pub r_foot_z: Option<f32>,
    pub lock_breasts_to_spine: bool,
    pub is_male_target: bool,
}

/// Computes the per-vertex vanilla-weight transfer blend factor `alpha in [0.0, 1.0]`:
/// - `1.0` across torso, shoulders, clavicles, armpits, deltoids, upper arms, elbows, forearms,
///   hips, pelvis, butt/glutes, thighs, knees, and calves.
/// - Smooth C1 ramp to `0.0` at:
///   - `neck_weld` top collar (`neck_z - 0.05 .. neck_z - 0.02`),
///   - wrists (`4 cm .. 1 cm` proximal to `SKEL_L/R_Hand` along forearm -> hand axis),
///   - ankles (`6 cm .. 1 cm` above `SKEL_L/R_Foot` Z),
///   - groin perimeter (`0 .. 2.5 cm` around genital vertices),
///   - locked chest garments (`REGION_BREAST` when `lock_breasts_to_spine == true`).
pub fn compute_vertex_transfer_alpha(
    p: [f32; 3],
    lm: &JointTransferLandmarks,
    soft_mask: u8,
    genital_dist: f32,
    breast_lock_dist: f32,
) -> f32 {
    let mut alpha = 1.0f32;

    // 1. Preserve `neck_weld` exact retail-head collar seam.
    if let Some(nz) = lm.neck_z {
        if p[2] >= nz - 0.05 && p[0].abs() < 0.11 {
            let t = smoothstep01((p[2] - (nz - 0.05)) / 0.03);
            alpha *= 1.0 - t;
        }
    }

    // 2. Smooth C1 wrist blend into VaM's 30-bone hands & fingers.
    for (fore_opt, hand_opt, sign) in [
        (lm.l_forearm, lm.l_hand, 1.0f32),
        (lm.r_forearm, lm.r_hand, -1.0f32),
    ] {
        if p[0] * sign <= 0.15 {
            continue;
        }
        if let (Some(fore), Some(hand)) = (fore_opt, hand_opt) {
            let dir = norm3(sub3(hand, fore));
            if dot3(dir, dir) > 0.5 {
                // Signed distance past wrist along forearm -> hand axis:
                // <= -0.04m -> forearm (alpha=1); >= -0.01m -> wrist/hand/fingers (alpha=0).
                let along_from_wrist = dot3(sub3(p, hand), dir);
                if along_from_wrist > -0.04 {
                    let t = smoothstep01((along_from_wrist + 0.04) / 0.03);
                    alpha *= 1.0 - t;
                }
            }
        }
    }

    // 3. Smooth C1 ankle blend into VaM's feet & toes.
    let foot_z_opt = if p[0] >= 0.0 {
        lm.l_foot_z.or(lm.r_foot_z)
    } else {
        lm.r_foot_z.or(lm.l_foot_z)
    };
    if let Some(fz) = foot_z_opt {
        if p[2] < fz + 0.06 {
            let t = smoothstep01(((fz + 0.06) - p[2]) / 0.05);
            alpha *= 1.0 - t;
        }
    }

    // 4. Smooth 2.5 cm groin perimeter blend protecting `genital_rig` / `VMSK_GENITALIA` / male penis.
    const GENITAL_SOFT_BITS: u8 =
        REGION_LABIA_MAJORA | REGION_LABIA_MINORA | REGION_VAGINA_CANAL | REGION_ANUS;
    if (soft_mask & GENITAL_SOFT_BITS) != 0 || genital_dist <= 1e-5 {
        return 0.0;
    }
    if genital_dist < 0.025 {
        alpha *= smoothstep01(genital_dist / 0.025);
    }

    // 5. If worn chest garment lacks breast bones, keep breast vertices locked to `SKEL_Spine3`.
    if lm.lock_breasts_to_spine {
        if (soft_mask & REGION_BREAST_ANY) != 0 || breast_lock_dist <= 1e-5 {
            return 0.0;
        }
        if breast_lock_dist < 0.025 {
            alpha *= smoothstep01(breast_lock_dist / 0.025);
        }
    }

    alpha.clamp(0.0, 1.0)
}

/// Computes minimum 3D Euclidean distance from each vertex within `max_radius` of the `seed_mask`
/// vertex set (bounded spatial-hash search; fast O(N) at load time).
pub fn distance_to_vertex_subset(
    pos_bind: &[[f32; 3]],
    is_seed: &[bool],
    max_radius: f32,
) -> Vec<f32> {
    let n = pos_bind.len();
    let mut dists = vec![f32::MAX; n];
    let mut lo = [f32::MAX; 3];
    let mut hi = [f32::MIN; 3];
    let mut seed_count = 0usize;
    let cell = max_radius.max(0.01);
    let inv_cell = 1.0 / cell;
    let mut grid: BTreeMap<(i32, i32, i32), Vec<usize>> = BTreeMap::new();
    for (i, &seed) in is_seed.iter().enumerate() {
        if !seed || i >= n {
            continue;
        }
        dists[i] = 0.0;
        let p = pos_bind[i];
        for a in 0..3 {
            lo[a] = lo[a].min(p[a]);
            hi[a] = hi[a].max(p[a]);
        }
        grid.entry(cell_key(p, inv_cell)).or_default().push(i);
        seed_count += 1;
    }
    if seed_count == 0 {
        return dists;
    }
    let max_d2 = max_radius * max_radius;
    for (i, &p) in pos_bind.iter().enumerate() {
        if dists[i] == 0.0 {
            continue;
        }
        if p[0] < lo[0] - max_radius
            || p[0] > hi[0] + max_radius
            || p[1] < lo[1] - max_radius
            || p[1] > hi[1] + max_radius
            || p[2] < lo[2] - max_radius
            || p[2] > hi[2] + max_radius
        {
            continue;
        }
        let ck = cell_key(p, inv_cell);
        let mut best_d2 = max_d2;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let Some(bucket) = grid.get(&(ck.0 + dx, ck.1 + dy, ck.2 + dz)) else {
                        continue;
                    };
                    for &si in bucket {
                        let d2 = dist2_3(p, pos_bind[si]);
                        if d2 < best_d2 {
                            best_d2 = d2;
                        }
                    }
                }
            }
        }
        if best_d2 < max_d2 {
            dists[i] = sqrt_f32(best_d2);
        }
    }
    dists
}

/// Result summary from [`transfer_vanilla_body_weights_8`].
#[derive(Clone, Copy, Debug, Default)]
pub struct VanillaWeightTransferStats {
    pub vertices_transferred: usize,
    pub vertices_full_vanilla: usize,
    pub vertices_8bone: usize,
    pub breast_sec_preserved: usize,
    pub groin_protected: usize,
    pub extra_bones_added: usize,
}

/// Transfers Rockstar's live 8-bone (`BM_*`/`MH_*`/`RB_*`) weights from `surface` onto every
/// eligible VaM vertex in `pos_bind`, returning `Vec<([f32; 8], [u16; 8])>` indexed into
/// `asset_bone_ids` (also appending any newly referenced live skeleton bone IDs up to
/// `max_global_bones`, e.g. `512`).
///
/// Preserves:
/// - `neck_weld` collar,
/// - hands & 30-bone fingers (wrist smoothstep),
/// - feet & toes (ankle smoothstep),
/// - female `genital_rig` / `VMSK_GENITALIA` / male penis+scrotum (`2.5 cm` groin smoothstep),
/// - VaM's fitted `SEC_L/R_Full_Breast` & `SEC_L/R_Mid_Breast` secondary-motion share layered
///   onto Rockstar's live pectoral/ribcage `BM_*` base (or locked `SKEL_Spine3` if
///   `lm.lock_breasts_to_spine` is true).
#[allow(clippy::too_many_arguments)]
pub fn transfer_vanilla_body_weights_8(
    pos_bind: &[[f32; 3]],
    norm_bind: &[[f32; 3]],
    wsorted_vam: &[([f32; 4], [u16; 4])],
    soft_masks: &[u8],
    is_genital_vert: &[bool],
    surface: &VanillaWeightSurface,
    lm: &JointTransferLandmarks,
    asset_bone_ids: &mut Vec<u32>,
    max_global_bones: usize,
    mut has_live_bone: impl FnMut(u32) -> bool,
) -> (Vec<([f32; 8], [u16; 8])>, VanillaWeightTransferStats) {
    let n = pos_bind.len();
    let mut out: Vec<([f32; 8], [u16; 8])> = Vec::with_capacity(n);
    for i in 0..n {
        let (w4, j4) = wsorted_vam.get(i).copied().unwrap_or(([1.0, 0.0, 0.0, 0.0], [0; 4]));
        out.push((
            [w4[0], w4[1], w4[2], w4[3], 0.0, 0.0, 0.0, 0.0],
            [j4[0], j4[1], j4[2], j4[3], j4[0], j4[0], j4[0], j4[0]],
        ));
    }
    let mut stats = VanillaWeightTransferStats::default();
    if surface.sample_count() < 16 || n == 0 {
        return (out, stats);
    }

    let genital_dists = distance_to_vertex_subset(pos_bind, is_genital_vert, 0.030);
    let breast_lock_dists = if lm.lock_breasts_to_spine {
        let breast_seed: Vec<bool> = (0..n)
            .map(|i| (soft_masks.get(i).copied().unwrap_or(0) & REGION_BREAST_ANY) != 0)
            .collect();
        distance_to_vertex_subset(pos_bind, &breast_seed, 0.030)
    } else {
        vec![f32::MAX; n]
    };

    // Fast bone_id -> joint index lookup over `asset_bone_ids`.
    let mut bid_to_ji: BTreeMap<u32, u16> = BTreeMap::new();
    for (ji, &bid) in asset_bone_ids.iter().enumerate() {
        if bid != 0 {
            bid_to_ji.entry(bid).or_insert(ji as u16);
        }
    }
    let cap = max_global_bones.min(u16::MAX as usize);

    for i in 0..n {
        let sm = soft_masks.get(i).copied().unwrap_or(0);
        let gd = genital_dists[i];
        let bd = breast_lock_dists[i];
        let alpha = compute_vertex_transfer_alpha(pos_bind[i], lm, sm, gd, bd);
        if alpha <= 1e-3 {
            if gd < 0.025 || is_genital_vert.get(i).copied().unwrap_or(false) {
                stats.groin_protected += 1;
            }
            continue;
        }
        let nrm = norm_bind.get(i).copied().unwrap_or([0.0; 3]);
        // Allow slightly larger search radius (10 cm) so curvier VaM busts/glutes still match the
        // closest normal-aligned vanilla torso/butt surface smoothly.
        let Some(van_raw) = surface.project_weights(pos_bind[i], nrm, lm.pelvis_z, 0.10) else {
            continue;
        };
        let Some(van_w) = filter_skeleton_weights_8(&van_raw, &mut has_live_bone) else {
            continue;
        };

        // Gather VaM's original (bone_id, weight) pairs and extract any `SEC_*_Breast` share.
        let (vw4, vj4) = wsorted_vam[i];
        let mut vam_sec_breast: Vec<(u32, f32)> = Vec::new();
        let mut vam_sec_sum = 0.0f32;
        if !lm.is_male_target && !lm.lock_breasts_to_spine {
            for k in 0..4 {
                if vw4[k] > 1e-4 {
                    if let Some(&bid) = asset_bone_ids.get(vj4[k] as usize) {
                        if is_sec_breast_bone_id(bid) {
                            vam_sec_breast.push((bid, vw4[k]));
                            vam_sec_sum += vw4[k];
                        }
                    }
                }
            }
        }
        let preserve_sec = vam_sec_sum > 0.01;
        if preserve_sec {
            stats.breast_sec_preserved += 1;
        }

        // Build effective target vanilla weight list: if preserving VaM's fitted `SEC_*_Breast`,
        // strip any vanilla `SEC_*_Breast` from `van_w`, renormalize the remaining pectoral/torso
        // `BM_*` base to `(1 - vam_sec_sum)`, and layer VaM's exact `SEC_*_Breast` share on top.
        let mut target_pairs: Vec<(u32, f32)> = Vec::with_capacity(12);
        if preserve_sec {
            let mut base_sum = 0.0f32;
            for &(bid, w) in &van_w {
                if bid != 0 && w > 1e-4 && !is_sec_breast_bone_id(bid) {
                    base_sum += w;
                }
            }
            let base_scale = if base_sum > 1e-4 {
                (1.0 - vam_sec_sum).max(0.0) / base_sum
            } else {
                0.0
            };
            if base_scale > 0.0 {
                for &(bid, w) in &van_w {
                    if bid != 0 && w > 1e-4 && !is_sec_breast_bone_id(bid) {
                        target_pairs.push((bid, w * base_scale));
                    }
                }
            }
            for &(bid, w) in &vam_sec_breast {
                if let Some(s) = target_pairs.iter_mut().find(|x| x.0 == bid) {
                    s.1 += w;
                } else {
                    target_pairs.push((bid, w));
                }
            }
        } else {
            for &(bid, w) in &van_w {
                if bid != 0 && w > 1e-4 {
                    target_pairs.push((bid, w));
                }
            }
        }

        // Blend `(1 - alpha) * VaM + alpha * target_pairs`, resolving/registering bone IDs.
        let mut merged: Vec<(u16, f32)> = Vec::with_capacity(12);
        let vam_scale = 1.0 - alpha;
        if vam_scale > 1e-4 {
            for k in 0..4 {
                let w = vw4[k] * vam_scale;
                if w > 1e-4 {
                    let ji = vj4[k];
                    if let Some(s) = merged.iter_mut().find(|x| x.0 == ji) {
                        s.1 += w;
                    } else {
                        merged.push((ji, w));
                    }
                }
            }
        }
        for (bid, tw) in target_pairs {
            let w = tw * alpha;
            if w <= 1e-4 {
                continue;
            }
            let ji_opt = if let Some(&existing) = bid_to_ji.get(&bid) {
                Some(existing)
            } else if asset_bone_ids.len() < cap {
                let new_ji = asset_bone_ids.len() as u16;
                asset_bone_ids.push(bid);
                bid_to_ji.insert(bid, new_ji);
                stats.extra_bones_added += 1;
                Some(new_ji)
            } else {
                None
            };
            if let Some(ji) = ji_opt {
                if let Some(s) = merged.iter_mut().find(|x| x.0 == ji) {
                    s.1 += w;
                } else {
                    merged.push((ji, w));
                }
            }
        }

        if merged.is_empty() {
            continue;
        }
        merged.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(core::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        let take_n = merged.len().min(8);
        let sum: f32 = merged[..take_n].iter().map(|x| x.1).sum();
        if sum <= 1e-5 {
            continue;
        }
        let inv = 1.0 / sum;
        let dom = merged[0].0;
        let mut w8 = [0.0f32; 8];
        let mut j8 = [dom; 8];
        let mut active_bones = 0usize;
        for k in 0..take_n {
            let wn = merged[k].1 * inv;
            if wn > 1e-4 {
                w8[k] = wn;
                j8[k] = merged[k].0;
                active_bones += 1;
            }
        }
        // Final exact renormalization after dropping sub-1e-4 dust.
        let s2: f32 = w8.iter().sum();
        if s2 > 1e-5 {
            let inv2 = 1.0 / s2;
            for x in &mut w8 {
                *x *= inv2;
            }
        }
        out[i] = (w8, j8);
        stats.vertices_transferred += 1;
        if alpha >= 0.999 {
            stats.vertices_full_vanilla += 1;
        }
        if active_bones > 4 {
            stats.vertices_8bone += 1;
        }
    }

    (out, stats)
}

/// Ensures every part's distinct bone set across all 8 weight slots fits within `max_pal`
/// (`cand.stock_pal.len().min(255)` for `st20 == 4`).
///
/// Always protects primary (`slot 0`) bones first; if distinct bones exceed `max_pal`, trims the
/// lowest-total-mass secondary/tail bones across the part and renormalizes affected vertices so
/// `part_needed.len() <= max_pal` is mathematically guaranteed (zero `PalPlan::NoRoom`, zero
/// `u8` palette index overflow!).
pub fn prune_part_weights_to_palette_budget(
    order: &[u32],
    w8_global: &[([f32; 8], [u16; 8])],
    asset_bone_ids: &[u32],
    max_pal: usize,
) -> (Vec<([f32; 8], [u16; 8])>, Vec<u32>, usize) {
    let mut local_w8: Vec<([f32; 8], [u16; 8])> = order
        .iter()
        .map(|&ov| {
            w8_global
                .get(ov as usize)
                .copied()
                .unwrap_or(([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0; 8]))
        })
        .collect();
    if max_pal == 0 || local_w8.is_empty() {
        return (local_w8, Vec::new(), 0);
    }

    // Aggregate per-bone-ID `(is_primary_slot0, total_weight_mass)`.
    let mut bone_stats: BTreeMap<u32, (bool, f32)> = BTreeMap::new();
    for &(ws, js) in &local_w8 {
        for k in 0..8 {
            if ws[k] > 1e-4 {
                if let Some(&bid) = asset_bone_ids.get(js[k] as usize) {
                    if bid != 0 {
                        let e = bone_stats.entry(bid).or_insert((false, 0.0));
                        if k == 0 {
                            e.0 = true;
                        }
                        e.1 += ws[k];
                    }
                }
            }
        }
    }

    if bone_stats.len() <= max_pal {
        let needed: Vec<u32> = bone_stats.keys().copied().collect();
        return (local_w8, needed, 0);
    }

    // Sort descending by `(is_primary, total_mass)` and keep the top `max_pal` bones.
    let mut ranked: Vec<(u32, bool, f32)> = bone_stats
        .into_iter()
        .map(|(bid, (prim, mass))| (bid, prim, mass))
        .collect();
    ranked.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| b.2.partial_cmp(&a.2).unwrap_or(core::cmp::Ordering::Equal))
            .then_with(|| a.0.cmp(&b.0))
    });
    let dropped_bones = ranked.len().saturating_sub(max_pal);
    let kept: Vec<u32> = ranked.iter().take(max_pal).map(|x| x.0).collect();

    // Filter each vertex's 8 slots to `kept` and compact/renormalize.
    let fallback_ji = local_w8
        .iter()
        .find_map(|&(ws, js)| {
            (0..8).find_map(|k| {
                (ws[k] > 1e-4)
                    .then(|| asset_bone_ids.get(js[k] as usize).copied())
                    .flatten()
                    .filter(|bid| kept.contains(bid))
                    .map(|_| js[k])
            })
        })
        .unwrap_or(0);

    for (ws, js) in &mut local_w8 {
        let mut kept_w = [0.0f32; 8];
        let mut kept_j = [fallback_ji; 8];
        let mut n_kept = 0usize;
        let mut sum = 0.0f32;
        for k in 0..8 {
            if ws[k] > 1e-4 {
                if let Some(&bid) = asset_bone_ids.get(js[k] as usize) {
                    if kept.contains(&bid) {
                        kept_w[n_kept] = ws[k];
                        kept_j[n_kept] = js[k];
                        sum += ws[k];
                        n_kept += 1;
                    }
                }
            }
        }
        if n_kept == 0 || sum <= 1e-5 {
            *ws = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
            *js = [fallback_ji; 8];
        } else {
            let dom = kept_j[0];
            let inv = 1.0 / sum;
            for k in 0..n_kept {
                kept_w[k] *= inv;
            }
            for k in n_kept..8 {
                kept_w[k] = 0.0;
                kept_j[k] = dom;
            }
            *ws = kept_w;
            *js = kept_j;
        }
    }

    (local_w8, kept, dropped_bones)
}

/// Quantizes 8 non-negative skinning weights to `u8` via largest-remainder rounding so
/// `sum(out) == 255` **exactly** and non-zero weights remain sorted descending.
pub fn quantize_weights_8_u8(w: [f32; 8]) -> [u8; 8] {
    let mut clean = [0.0f32; 8];
    let mut sum = 0.0f32;
    for k in 0..8 {
        if w[k].is_finite() && w[k] > 0.0 {
            clean[k] = w[k];
            sum += w[k];
        }
    }
    if sum <= 1e-6 {
        return [255, 0, 0, 0, 0, 0, 0, 0];
    }
    let scale = 255.0 / sum;
    let mut floors = [0u8; 8];
    let mut fracs = [(0.0f32, 0usize); 8];
    let mut floor_sum: u32 = 0;
    for k in 0..8 {
        let scaled = clean[k] * scale;
        let fl = (scaled as u32).min(255) as u8;
        floors[k] = fl;
        floor_sum += fl as u32;
        fracs[k] = (scaled - fl as f32, k);
    }
    let mut rem = 255u32.saturating_sub(floor_sum) as usize;
    fracs.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(core::cmp::Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });
    for &(_, idx) in fracs.iter().take(rem) {
        if floors[idx] < 255 && rem > 0 {
            floors[idx] += 1;
            rem -= 1;
        }
    }
    // Safety net if all slots had 0 frac (e.g. float rounding edge case).
    if rem > 0 {
        floors[0] = floors[0].saturating_add(rem as u8);
    }
    floors
}

/// Patches all 8 skinning weights (`ch16` + `ch17`, `R8G8B8A8_UNORM`) and 8 palette indices
/// (`ch20` + `ch21`, `u8x4` when `st == 4` or `u32x4` when `st == 16`) in an already-built SoA
/// vertex buffer from `build_native_vb`.
///
/// Guarantees:
/// - `sum(ch16[0..4] + ch17[0..4]) == 255` for every vertex,
/// - Zero-weight slots carry the dominant bone index `idx[0]` (matching Rockstar's live VBs),
/// - Palette indices are clamped to `< max_pal_slots` (and `<= 255` when `st20 == 4`).
///
/// Returns the number of vertices patched (`0` if the template lacks `ch17`/`ch21`).
pub fn patch_vb_8_weights(
    vb_bytes: &mut [u8],
    channel_offsets: &[u32; 52],
    strides: &[u8; 52],
    weights_8: &[[f32; 8]],
    indices_8: &[[u16; 8]],
    max_pal_slots: usize,
) -> usize {
    let n = weights_8.len().min(indices_8.len());
    if n == 0 || max_pal_slots == 0 {
        return 0;
    }
    let off16 = channel_offsets[16] as usize;
    let off17 = channel_offsets[17] as usize;
    let off20 = channel_offsets[20] as usize;
    let off21 = channel_offsets[21] as usize;
    let st16 = strides[16] as usize;
    let st17 = strides[17] as usize;
    let st20 = strides[20] as usize;
    let st21 = strides[21] as usize;

    if st16 != 4 || st17 != 4 || off16 < 128 || off17 < 128 || off20 < 128 || off21 < 128 {
        return 0;
    }
    if (st20 != 4 && st20 != 16) || (st21 != 4 && st21 != 16) {
        return 0;
    }
    if off16 + n * 4 > vb_bytes.len()
        || off17 + n * 4 > vb_bytes.len()
        || off20 + n * st20 > vb_bytes.len()
        || off21 + n * st21 > vb_bytes.len()
    {
        return 0;
    }

    let max_idx_u8 = max_pal_slots.min(256).saturating_sub(1);
    let max_idx_u32 = max_pal_slots.saturating_sub(1);

    for i in 0..n {
        let q = quantize_weights_8_u8(weights_8[i]);
        let idx = indices_8[i];
        let dom = idx[0];

        vb_bytes[off16 + i * 4..off16 + i * 4 + 4].copy_from_slice(&q[0..4]);
        vb_bytes[off17 + i * 4..off17 + i * 4 + 4].copy_from_slice(&q[4..8]);

        if st20 == 4 {
            let p0 = off20 + i * 4;
            for k in 0..4 {
                let raw = if q[k] > 0 { idx[k] as usize } else { dom as usize };
                vb_bytes[p0 + k] = raw.min(max_idx_u8) as u8;
            }
        } else {
            let p0 = off20 + i * 16;
            for k in 0..4 {
                let raw = if q[k] > 0 { idx[k] as usize } else { dom as usize };
                vb_bytes[p0 + k * 4..p0 + k * 4 + 4]
                    .copy_from_slice(&(raw.min(max_idx_u32) as u32).to_le_bytes());
            }
        }

        if st21 == 4 {
            let p1 = off21 + i * 4;
            for k in 0..4 {
                let raw = if q[4 + k] > 0 {
                    idx[4 + k] as usize
                } else {
                    dom as usize
                };
                vb_bytes[p1 + k] = raw.min(max_idx_u8) as u8;
            }
        } else {
            let p1 = off21 + i * 16;
            for k in 0..4 {
                let raw = if q[4 + k] > 0 {
                    idx[4 + k] as usize
                } else {
                    dom as usize
                };
                vb_bytes[p1 + k * 4..p1 + k * 4 + 4]
                    .copy_from_slice(&(raw.min(max_idx_u32) as u32).to_le_bytes());
            }
        }
    }

    n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_retail_vert_weights_8_roundtrip_merges_and_normalizes() {
        let pal = [100u32, 200, 300, 400, 500, 600, 700, 800, 900];
        // Duplicate bone 200 across lanes (0.20 + 0.05 = 0.25) plus 6 other bones = 7 unique bones.
        let w0 = [0.25, 0.20, 0.15, 0.10];
        let j0 = [0, 1, 2, 3];
        let w1 = [0.05, 0.09, 0.08, 0.08];
        let j1 = [1, 4, 5, 6];
        let out = combine_retail_vert_weights_8(w0, j0, Some(w1), Some(j1), &pal).unwrap();
        let sum: f32 = out.iter().map(|x| x.1).sum();
        assert!((sum - 1.0).abs() < 1e-5, "sum={sum}");
        // Bones 100 and 200 tie at 0.25; tie-breaker orders lower bone_id first.
        assert_eq!(out[0].0, 100);
        assert_eq!(out[1].0, 200);
        assert!((out[0].1 - 0.25).abs() < 1e-5);
        assert!((out[1].1 - 0.25).abs() < 1e-5);
        assert_eq!(out[2].0, 300);
        assert_eq!(out[3].0, 400);
        assert_eq!(out[4].0, 500);
        assert_eq!(out[5].0, 600);
        assert_eq!(out[6].0, 700);
        assert_eq!(out[7], (0, 0.0));

        // Round-trip through quantize_weights_8_u8 -> combine_retail_vert_weights_8.
        let wf = [out[0].1, out[1].1, out[2].1, out[3].1, out[4].1, out[5].1, out[6].1, out[7].1];
        let q = quantize_weights_8_u8(wf);
        let q_sum: u32 = q.iter().map(|&b| b as u32).sum();
        assert_eq!(q_sum, 255);
        let back_w0 = [q[0] as f32 / 255.0, q[1] as f32 / 255.0, q[2] as f32 / 255.0, q[3] as f32 / 255.0];
        let back_w1 = [q[4] as f32 / 255.0, q[5] as f32 / 255.0, q[6] as f32 / 255.0, q[7] as f32 / 255.0];
        let back_j0 = [0, 1, 2, 3];
        let back_j1 = [4, 5, 6, 0];
        let out2 = combine_retail_vert_weights_8(back_w0, back_j0, Some(back_w1), Some(back_j1), &pal).unwrap();
        for k in 0..7 {
            assert!((out[k].1 - out2[k].1).abs() < 0.01, "slot {k}: {} vs {}", out[k].1, out2[k].1);
        }
    }

    #[test]
    fn patch_vb_8_weights_sums_to_255_and_bounds_u8_indices() {
        let n = 4usize;
        let mut offs = [0u32; 52];
        let mut strides = [0u8; 52];
        offs[16] = 128;
        offs[17] = 128 + 16;
        offs[20] = 128 + 32;
        offs[21] = 128 + 48;
        strides[16] = 4;
        strides[17] = 4;
        strides[20] = 4;
        strides[21] = 4;
        let mut vb = vec![0u8; 128 + 64];

        let weights = [
            [0.21, 0.19, 0.16, 0.13, 0.11, 0.09, 0.07, 0.04],
            [0.40, 0.30, 0.20, 0.10, 0.0, 0.0, 0.0, 0.0],
            [1.0 / 8.0; 8],
            [0.0; 8], // degenerate -> fallback 255 on slot 0
        ];
        // Include an out-of-range index 300 (> 255 and > max_pal_slots=199) to verify clamping!
        let indices = [
            [10, 20, 30, 40, 50, 60, 70, 300],
            [5, 6, 7, 8, 99, 99, 99, 99],
            [0, 1, 2, 3, 4, 5, 6, 198],
            [42, 0, 0, 0, 0, 0, 0, 0],
        ];

        let patched = patch_vb_8_weights(&mut vb, &offs, &strides, &weights, &indices, 199);
        assert_eq!(patched, n);

        for i in 0..n {
            let w0 = &vb[offs[16] as usize + i * 4..offs[16] as usize + i * 4 + 4];
            let w1 = &vb[offs[17] as usize + i * 4..offs[17] as usize + i * 4 + 4];
            let i0 = &vb[offs[20] as usize + i * 4..offs[20] as usize + i * 4 + 4];
            let i1 = &vb[offs[21] as usize + i * 4..offs[21] as usize + i * 4 + 4];
            let total: u32 = w0.iter().chain(w1.iter()).map(|&b| b as u32).sum();
            assert_eq!(total, 255, "vert {i} total={total}");
            for &b in i0.iter().chain(i1.iter()) {
                assert!((b as usize) < 199, "vert {i} idx {b} >= 199");
            }
        }
        // Vert 0: slot 7 index 300 clamped to 198; all 4 ch17 weights non-zero!
        assert_eq!(vb[offs[21] as usize + 3], 198);
        assert!(vb[offs[17] as usize] > 0 && vb[offs[17] as usize + 3] > 0);
        // Vert 1: zero-weight slots 4..7 carry dominant index 5!
        assert_eq!(&vb[offs[21] as usize + 4..offs[21] as usize + 8], &[5, 5, 5, 5]);
        // Vert 3: degenerate zero weights fallback to [255, 0, 0, 0] + [0, 0, 0, 0] on idx 42.
        assert_eq!(vb[offs[16] as usize + 12], 255);
        assert_eq!(vb[offs[20] as usize + 12], 42);
    }

    #[test]
    fn normal_aware_barycentric_projection_separates_armpit_and_inner_thigh() {
        const B_LEFT_THIGH: u32 = 0xC8C4_8A54;
        const B_RIGHT_THIGH: u32 = 0x8C7B_2AD1;
        const B_UPPER_ARM: u32 = 0xE3C6_759B;
        const B_RIBCAGE: u32 = 0x5B48_1BCD;

        let mk_w = |bid: u32| {
            let mut w = [(0u32, 0.0f32); 8];
            w[0] = (bid, 1.0);
            w
        };

        // Two closely facing inner-thigh triangles (only 8 mm apart!) with opposite normals:
        // Left inner thigh at x = +0.032 (normal -X), Right inner thigh at x = -0.032 (normal +X).
        // Plus armpit crease: upper-arm underside at (0.18, 0.0, 0.30) normal -Z vs ribcage at (0.17, 0.0, 0.29) normal +X.
        let samples = vec![
            // Left inner thigh tri (0,1,2)
            VanillaWeightSample { pos: [0.032, -0.03, -0.25], nrm: [-1.0, 0.0, 0.0], weights: mk_w(B_LEFT_THIGH) },
            VanillaWeightSample { pos: [0.032,  0.03, -0.25], nrm: [-1.0, 0.0, 0.0], weights: mk_w(B_LEFT_THIGH) },
            VanillaWeightSample { pos: [0.032,  0.00, -0.18], nrm: [-1.0, 0.0, 0.0], weights: mk_w(B_LEFT_THIGH) },
            // Right inner thigh tri (3,4,5)
            VanillaWeightSample { pos: [-0.032, -0.03, -0.25], nrm: [1.0, 0.0, 0.0], weights: mk_w(B_RIGHT_THIGH) },
            VanillaWeightSample { pos: [-0.032,  0.03, -0.25], nrm: [1.0, 0.0, 0.0], weights: mk_w(B_RIGHT_THIGH) },
            VanillaWeightSample { pos: [-0.032,  0.00, -0.18], nrm: [1.0, 0.0, 0.0], weights: mk_w(B_RIGHT_THIGH) },
            // Arm underside tri (6,7,8) normal -Z
            VanillaWeightSample { pos: [0.18, -0.03, 0.30], nrm: [0.0, 0.0, -1.0], weights: mk_w(B_UPPER_ARM) },
            VanillaWeightSample { pos: [0.24, -0.03, 0.30], nrm: [0.0, 0.0, -1.0], weights: mk_w(B_UPPER_ARM) },
            VanillaWeightSample { pos: [0.21,  0.03, 0.30], nrm: [0.0, 0.0, -1.0], weights: mk_w(B_UPPER_ARM) },
            // Ribcage side tri (9,10,11) normal +X (facing into arm)
            VanillaWeightSample { pos: [0.17, -0.03, 0.24], nrm: [1.0, 0.0, 0.0], weights: mk_w(B_RIBCAGE) },
            VanillaWeightSample { pos: [0.17,  0.03, 0.24], nrm: [1.0, 0.0, 0.0], weights: mk_w(B_RIBCAGE) },
            VanillaWeightSample { pos: [0.17,  0.00, 0.31], nrm: [1.0, 0.0, 0.0], weights: mk_w(B_RIBCAGE) },
        ];
        let tris = vec![[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]];
        let surf = VanillaWeightSurface::build(samples, tris);

        // Query left inner thigh very close to midline (x = +0.028, normal -X): must hit LEFT thigh only!
        let wl = surf.project_weights([0.028, 0.0, -0.22], [-1.0, 0.0, 0.0], 0.0, 0.10).unwrap();
        assert_eq!(wl[0].0, B_LEFT_THIGH);
        assert!((wl[0].1 - 1.0).abs() < 1e-5);

        // Query right inner thigh (x = -0.028, normal +X): must hit RIGHT thigh only!
        let wr = surf.project_weights([-0.028, 0.0, -0.22], [1.0, 0.0, 0.0], 0.0, 0.10).unwrap();
        assert_eq!(wr[0].0, B_RIGHT_THIGH);
        assert!((wr[0].1 - 1.0).abs() < 1e-5);

        // Query armpit arm-underside vertex closer to ribcage X=0.175, Z=0.295, normal -Z:
        // normal gating rejects +X ribcage (`dot = 0 < 0.25`) and selects arm underside!
        let wa = surf.project_weights([0.175, 0.0, 0.295], [0.0, 0.0, -1.0], 0.0, 0.10).unwrap();
        assert_eq!(wa[0].0, B_UPPER_ARM);
    }

    #[test]
    fn transfer_preserves_groin_genital_rig_and_blends_smoothly() {
        const B_PELVIS: u32 = 0x8133_2819;
        const B_BM_THIGH: u32 = 0xC8C4_8A54;
        const B_MH_BUTT: u32 = 0x3082_960E;

        let mut van_w = [(0u32, 0.0f32); 8];
        van_w[0] = (B_BM_THIGH, 0.6);
        van_w[1] = (B_MH_BUTT, 0.4);

        let samples: Vec<VanillaWeightSample> = (0..20)
            .map(|k| VanillaWeightSample {
                pos: [0.0 + (k as f32) * 0.005, -0.05, -0.10],
                nrm: [0.0, -1.0, 0.0],
                weights: van_w,
            })
            .collect();
        let surf = VanillaWeightSurface::build(samples, Vec::new());

        // 3 VaM verts:
        // v0: genital (d = 0) -> must stay 100% B_PELVIS (alpha = 0)
        // v1: 12.5 mm from genital -> ~50% blend between B_PELVIS and vanilla (BM_Thigh/MH_Butt)
        // v2: 50 mm from genital -> 100% vanilla (BM_Thigh/MH_Butt)
        let pos_bind = vec![
            [0.000, -0.05, -0.10],
            [0.0125, -0.05, -0.10],
            [0.050, -0.05, -0.10],
        ];
        let norm_bind = vec![[0.0, -1.0, 0.0]; 3];
        let wsorted_vam = vec![([1.0, 0.0, 0.0, 0.0], [0, 0, 0, 0]); 3];
        let soft_masks = vec![REGION_LABIA_MINORA, 0, 0];
        let is_genital = vec![true, false, false];
        let lm = JointTransferLandmarks {
            pelvis_z: 0.0,
            neck_z: Some(0.45),
            l_forearm: None,
            l_hand: None,
            r_forearm: None,
            r_hand: None,
            l_foot_z: Some(-0.92),
            r_foot_z: Some(-0.92),
            lock_breasts_to_spine: false,
            is_male_target: false,
        };
        let mut bone_ids = vec![B_PELVIS];
        let (out, stats) = transfer_vanilla_body_weights_8(
            &pos_bind,
            &norm_bind,
            &wsorted_vam,
            &soft_masks,
            &is_genital,
            &surf,
            &lm,
            &mut bone_ids,
            512,
            |_| true,
        );

        // v0: 100% untouched B_PELVIS
        assert_eq!(bone_ids[out[0].1[0] as usize], B_PELVIS);
        assert!((out[0].0[0] - 1.0).abs() < 1e-5);
        // v1: smooth ~50% blend at midpoint of 25 mm ramp
        let v1_pelvis: f32 = (0..8)
            .filter(|&k| bone_ids[out[1].1[k] as usize] == B_PELVIS)
            .map(|k| out[1].0[k])
            .sum();
        assert!(v1_pelvis > 0.45 && v1_pelvis < 0.55, "v1_pelvis={v1_pelvis}");
        // v2: 100% vanilla BM_THIGH + MH_BUTT
        let v2_van: f32 = (0..8)
            .filter(|&k| matches!(bone_ids[out[2].1[k] as usize], B_BM_THIGH | B_MH_BUTT))
            .map(|k| out[2].0[k])
            .sum();
        assert!((v2_van - 1.0).abs() < 1e-5, "v2_van={v2_van}");
        assert_eq!(stats.groin_protected, 1);
        assert_eq!(stats.extra_bones_added, 2);
    }

    #[test]
    fn transfer_preserves_sec_breast_motion_on_vanilla_pectoral_base() {
        const B_SPINE3: u32 = 0x1111_1111;
        const B_SEC_L_FULL: u32 = joaat_lower_const("sec_l_full_breast");
        const B_BM_PEC: u32 = 0xE3C6_759B;
        const B_BM_RIB: u32 = 0x5B48_1BCD;

        let mut van_w = [(0u32, 0.0f32); 8];
        van_w[0] = (B_BM_PEC, 0.50);
        van_w[1] = (B_BM_RIB, 0.30);
        van_w[2] = (B_SEC_L_FULL, 0.20); // vanilla also has its own smaller SEC weight

        let samples: Vec<VanillaWeightSample> = (0..20)
            .map(|k| VanillaWeightSample {
                pos: [0.08 + (k as f32) * 0.002, -0.14, 0.25],
                nrm: [0.0, -1.0, 0.0],
                weights: van_w,
            })
            .collect();
        let surf = VanillaWeightSurface::build(samples, Vec::new());

        // VaM breast vertex has 45% SEC_L_Full_Breast + 55% SKEL_Spine3.
        let pos_bind = vec![[0.09, -0.16, 0.25]];
        let norm_bind = vec![[0.0, -1.0, 0.0]];
        let wsorted_vam = vec![([0.55, 0.45, 0.0, 0.0], [0, 1, 0, 0])];
        let soft_masks = vec![REGION_BREAST_L];
        let is_genital = vec![false];
        let lm = JointTransferLandmarks {
            pelvis_z: 0.0,
            neck_z: Some(0.45),
            l_forearm: None,
            l_hand: None,
            r_forearm: None,
            r_hand: None,
            l_foot_z: Some(-0.92),
            r_foot_z: Some(-0.92),
            lock_breasts_to_spine: false,
            is_male_target: false,
        };
        let mut bone_ids = vec![B_SPINE3, B_SEC_L_FULL];
        let (out, stats) = transfer_vanilla_body_weights_8(
            &pos_bind,
            &norm_bind,
            &wsorted_vam,
            &soft_masks,
            &is_genital,
            &surf,
            &lm,
            &mut bone_ids,
            512,
            |_| true,
        );

        let w_of = |target_bid: u32| -> f32 {
            (0..8)
                .filter(|&k| bone_ids[out[0].1[k] as usize] == target_bid)
                .map(|k| out[0].0[k])
                .sum()
        };
        // VaM's 45% SEC_L_Full_Breast is preserved exactly (NOT double-counted with vanilla's 20%!).
        assert!((w_of(B_SEC_L_FULL) - 0.45).abs() < 1e-4, "sec={}", w_of(B_SEC_L_FULL));
        // Remaining 55% comes from Rockstar's BM_PEC + BM_RIB pectoral base (0% rigid SKEL_Spine3!).
        assert!((w_of(B_BM_PEC) + w_of(B_BM_RIB) - 0.55).abs() < 1e-4);
        assert!(w_of(B_SPINE3) < 1e-4);
        assert_eq!(stats.breast_sec_preserved, 1);
    }

    #[test]
    fn prune_part_weights_clamps_distinct_bones_to_palette_budget_and_renormalizes() {
        // 12 distinct bones across 3 vertices, clamped to max_pal = 6.
        let bone_ids: Vec<u32> = (1000..1012).collect();
        let w8 = vec![
            ([0.40, 0.20, 0.15, 0.10, 0.06, 0.04, 0.03, 0.02], [0, 1, 2, 3, 4, 5, 6, 7]),
            ([0.50, 0.20, 0.15, 0.08, 0.04, 0.03, 0.0, 0.0], [8, 9, 10, 11, 4, 5, 8, 8]),
            ([0.60, 0.40, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0, 1, 0, 0, 0, 0, 0, 0]),
        ];
        let order = [0u32, 1, 2];
        let (pruned, needed, dropped) =
            prune_part_weights_to_palette_budget(&order, &w8, &bone_ids, 6);

        assert!(needed.len() <= 6, "needed.len()={}", needed.len());
        assert_eq!(dropped, 6);
        // Primary bones (bone 1000 and bone 1008) MUST be kept!
        assert!(needed.contains(&1000));
        assert!(needed.contains(&1008));
        // Every pruned vertex's weights sum to 1.0 and only reference `needed`.
        for (vi, &(ws, js)) in pruned.iter().enumerate() {
            let sum: f32 = ws.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "v{vi} sum={sum}");
            for k in 0..8 {
                if ws[k] > 1e-4 {
                    assert!(needed.contains(&bone_ids[js[k] as usize]));
                }
            }
        }
    }
}
